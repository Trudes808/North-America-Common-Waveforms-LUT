"""APCO P25 phase 1 C4FM: NID BCH(63,16) -> NAC / DUID, then per data unit: TSBKs (trellis 1/2 + CRC-16) -> WACN /
system / RFSS / site / channels, PDU header (trellis 1/2 + CRC-16), HDU (Golay(18,6) + RS(36,20,17)) and LDU2 encryption
sync (Hamming(10,6) + RS(24,16,9)) -> MI / ALGID / KID, LDU1 / TDULC link control (RS(24,12,13)) -> talkgroup, source,
service options.

Stage-3 demodulator. It takes the frame syncs the verifier found (stage2_verify/waveforms/p25_phase1.py: front end,
hard-decision 48-bit sync search) and, without searching again, slices each frame at the hit's sampling phase: the
24 sync symbols give the frame's own level scale and DC (least squares on +-3), status dibits (every 36th) are
removed, the 64-bit NID is BCH-decoded and the data unit it announces is decoded at its fixed layout. Without a
verifier result it runs the stage-2 front end and search itself.

Checks, per frame, each counted net of the corrections it made:
  * NID: BCH(63,16,23) + the DUID parity bit = a (64,16) code with 48 check bits; e <= 6 errors corrected (the
    parity bit included): 48 - log2 V(64, e) bits (nacw.core.fec.p25_fec.nid_decode_bits; 21.7 at e = 6).
  * TSBK and PDU header: CRC-16, 16 bits per block (the trellis is decoded by Viterbi; its own redundancy is not
    counted).
  * HDU RS(36,20,17), LDU2 RS(24,16,9), LDU1 / TDULC RS(24,12,13): (n - k) 6 - log2 V_64(n, e) bits after e symbol
    corrections (nacw.core.fec.rs.decode_bits); the inner Golay / Hamming words are decoded but not counted.
  Each is tried once on its frame (the hit's phase and polarity, the fixed layout of the data unit the NID names; the
  TSBKs block by block until a CRC fails or the last-block flag): m = 1. Every check attempted is counted in n_tried.
Integrity (phase 6B round 2, the joint form of nacw/stage3_demod/base.py per frame, nacw/core/lmr_joint.py): every check
is tied to the frame the verifier LOCATED by its frame sync (<= 4 of 48 bits, both polarities), whose per-window term
is the verifier event's log10_p, 2 p with p = window_log10_p(q_eff, r_eff) at the band's slicer statistics (stage2
band_log10_p; the microslot-grid factor of the verifier's bound is not used): s = -log2 (2 p) = 29.3 bits at q, r <= 1/2
(p = V(48, 4) / 2^48: equiprobable C4FM, noise), 26-28 bits on the test transmitter at 22 dB (outer fraction q a
little above 1/2), down to 9.3 for 2-level FSK (sign bits only). The checks of one frame are one joint event: C = the
sum of its passed checks' bits, and k such frames among the N windows of the verifier's whole search (24-symbol windows
inside the bursts x 10 phases, search()'s second value) are worth sum (C + s) - log2 C(N, k). The NID alone is >= 21.7
bits, as a BLE CRC-24 at 3 phases (22.4), so every frame with a passed NID carries its sync term (above the floor
JOINT_MIN_CHECK_BITS = 16 of stage3_demod.base: random content passes a NID with 2^-22.9 per frame). One frame of the test transmitter (N about 23000 windows in its 0.5 s, s = 27.0) whose only check is
a clean NID is worth 48 + 27.0 - 14.5 = 60.5 bits (before: 48 - log2 7 = 45.2 among its 7 checks); a NID with 6
corrections 21.7 + 27.0 - 14.5 = 34.2, where the integrity form gave 21.7 - log2(tried), never 24; a control-channel
TSDU with its NID and one TSBK 76.4 (before 55.8 among 25 checks).
  Events (phase 5F): one per check that passed, in the order counted (NID, each TSBK, PDU header, RS word), over its
  frame (the sync to the end of the data unit its DUID names) on the burst's carrier, with its bits; the NID carries the
  NAC, a network / RFSS status TSBK its WACN / system / RFSS / site as identity. stats["frame"] = the hit's sample,
  stats["check_tries"] = 1; the NID event carries the frame's sync term (log10_p = the verifier event's: handoff
  "hit_log10_p", or band_log10_p + log10 2 of the own search), the others None. search = {"tried": the checks tried,
  "windows": N}; check_events: the figure above, ok with one NID among the events.
Payload: ALGID of the HDU / LDU2 (0x80 clear, anything else encrypted: 0x81 DES-OFB, 0x84 AES-256, 0xAA ADP), else the
P (protected) bit of the service options of an LDU1 / TDULC link control, else on a control channel the protected bit
of the TSBKs (the signalling itself; a grant's service options are reported as the granted call's protection); "not
read" when none of these was decoded.
Legacy defects fixed: the NID was accepted only with an exact BCH remainder and with an even-parity 64th bit, which
is not the standard's bit (TIA Table 19: XOR of the two low DUID bits), so every NID of a NAC / DUID pair whose
codeword parity differs was rejected (on air, 2026-11 sweep: the 11 TSDUs of the NAC 910 control channel at 464.550
MHz, the 9 TSDUs of the NAC 137 control channel at 851.3875 MHz, the 22 TDULCs at 852.4125 MHz); its integrity was
counted net of the bursts with a sync, not of the frames tried.
Sources: TIA-102.BAAA-A (CAI: 5-9), TIA-102.AABB / AABC (TSBK formats and opcodes); op25 p25p1_fdma.cc, p25_framer.cc,
op25_imbe_frame.h; MMDVMHost P25Data.cpp, P25Trellis.cpp, RS634717.cpp; sdrtrunk tsbk/standard/osp/*.java,
LDU2Message.java, HDUMessage.java, CRCP25CCITTTest.java (see nacw/core/fec/p25_fec.py for the code tables).
"""
from __future__ import annotations

import time

import numpy as np

from ...core import lmr_joint
from ...core.backend import to_host, xp_of
from ...core.dsp import fsk_rows as fr
from ...core.fec import golay, hamming
from ...core.fec import p25_fec as pf
from ...core.fec.rs import decode_bits as rs_decode_bits
from ...core.events import span_event
from ...core.types import DemodResult, Payload
from ...stage2_verify.waveforms import p25_phase1 as s2
from ..base import JOINT_MIN_CHECK_BITS, Demodulator, integrity_bits, integrity_from, usable_handoff  # noqa: F401

WAVEFORM_ID = s2.WAVEFORM_ID
P25_FS = s2.P25_FS
P25_BCH_GEN = pf.NID_BCH_GEN       # BCH(63,16,23) generator (degree 47), primitive x^6 + x + 1
P25_DUID = {0: "HDU", 3: "TDU", 5: "LDU1", 7: "TSDU", 10: "LDU2", 12: "PDU", 15: "TDULC"}
ALGIDS = {0x80: "unencrypted", 0x81: "DES-OFB", 0x84: "AES-256", 0xAA: "ADP (RC4)"}   # op25 op25_crypt.h, catalog
TSBK_NAMES = {0x00: "GRP_V_CH_GRANT", 0x02: "GRP_V_CH_GRANT_UPDT", 0x03: "GRP_V_CH_GRANT_UPDT_EXP", 0x04: "UU_V_CH_GRANT",
              0x06: "UU_V_CH_GRANT_UPDT", 0x14: "SN_DATA_CHN_GNT", 0x16: "SN_DATA_CHN_ANN_EXP", 0x18: "STS_UPDT",
              0x1F: "CALL_ALRT", 0x20: "ACK_RSP_FNE", 0x21: "QUE_RSP", 0x27: "DENY_RSP", 0x28: "GRP_AFF_RSP",
              0x29: "SCCB_EXP", 0x2B: "LOC_REG_RSP", 0x2C: "U_REG_RSP", 0x2D: "U_REG_CMD", 0x2F: "U_DE_REG_ACK",
              0x30: "SYNC_BCST", 0x33: "IDEN_UP_TDMA", 0x34: "IDEN_UP_VU", 0x35: "TIME_DATE_ANN", 0x38: "SYS_SRV_BCST",
              0x39: "SCCB", 0x3A: "RFSS_STS_BCST", 0x3B: "NET_STS_BCST", 0x3C: "ADJ_STS_BCST", 0x3D: "IDEN_UP"}
FRAME_SYM = 864                    # longest data unit (LDU), dibits with status
ES_STARTS = (288, 472, 656, 840, 1024, 1208)        # LDU link-control / encryption-sync words, bits after the NID
DU_SPAN_DIBITS = {0: 396, 3: 72, 5: 864, 10: 864, 12: 180, 15: 216}  # a data unit's length (TSDU: 180 / 288 / 360 by blocks)
TSDU_DIBITS = (180, 288, 360)
STATUS_IDENTITY = ("wacn", "system_id", "rfss_id", "site_id")         # network / RFSS status TSBKs (3B / 3A)
RS_MAX = {(36, 20): 6, (24, 12): 5, (24, 16): 3}     # corrections accepted (t = 8 / 6 / 4; op25 accepts 7 / 5 / 3)


def p25_strip_status(sym: np.ndarray) -> np.ndarray:
    """Remove status symbols (every 36th symbol counting from the frame sync start)."""
    return np.array([s for i, s in enumerate(sym) if (i + 1) % 36 != 0])


# ------------------------------------------------------------------------------------------ frame slicing
def _frames(soft, hits: list[dict]) -> np.ndarray:
    """(hits, FRAME_SYM) soft symbols (Hz) from each hit's sync start at its phase, NaN past the record (one host copy)."""
    xp = xp_of(soft)
    n_sym = int(soft.shape[1])
    ph = xp.asarray(np.array([h["phase"] for h in hits]))
    sy = xp.asarray(np.array([h["sym"] for h in hits]))
    idx = sy[:, None] + xp.arange(FRAME_SYM)[None, :]
    vals = to_host(soft[ph[:, None], xp.minimum(idx, n_sym - 1)]).astype(np.float64)
    vals[to_host(idx >= n_sym)] = np.nan
    return vals


def normalise(frame: np.ndarray) -> np.ndarray | None:
    """Scale and offset of one frame from its sync (least squares s = a FS + b), returned as ideal levels +-1 / +-3
    (the polarity is in the sign of a)."""
    s = frame[: s2.SYNC_LEN]
    x = s2.FS_SYMBOLS
    if np.isnan(s).any():
        return None
    a = float(np.dot(s - s.mean(), x - x.mean()) / np.dot(x - x.mean(), x - x.mean()))
    if abs(a) < 1e-6:
        return None
    return (frame - (s.mean() - a * x.mean())) / a


def data_symbols(z: np.ndarray) -> np.ndarray:
    """Frame symbols without the status dibits (position 35 of every 36), NaN-terminated."""
    keep = (np.arange(len(z)) % s2.STATUS_PERIOD) != s2.STATUS_PERIOD - 1
    d = z[keep]
    bad = np.flatnonzero(np.isnan(d))
    return d[: bad[0]] if len(bad) else d


def hard_dibits(z: np.ndarray) -> np.ndarray:
    return np.argmin(np.abs(np.asarray(z)[:, None] - pf.DIBIT_LEVEL[None, :]), axis=1)


def dibits_to_bits(d) -> np.ndarray:
    d = np.asarray(d, dtype=np.int64)
    return np.stack([(d >> 1) & 1, d & 1], axis=1).reshape(-1).astype(np.uint8)


# ------------------------------------------------------------------------------------------ data units
def parse_tsbk(b: bytes) -> dict:
    """Fields of one TSBK (12 octets, CRC passed): LB, P, opcode, MFID and, for the standard OSPs used here, their
    arguments (TIA-102.AABC; bit positions as in sdrtrunk tsbk/standard/osp). Channels are "band id-number" until
    resolve_channels() knows the band's IDEN_UP."""
    v = int.from_bytes(b[2:10], "big")                         # bits 16..79 of the TSBK

    def f(start: int, length: int) -> int:                     # TSBK bit numbering (octet 0 MSB = bit 0)
        return (v >> (80 - start - length)) & ((1 << length) - 1)

    def chan(c: int) -> str:
        return f"{c >> 12}-{c & 0xFFF}"

    op, mfid = b[0] & 0x3F, b[1]
    t = {"lb": b[0] >> 7, "protected": (b[0] >> 6) & 1, "opcode": f"{op:02X}", "mfid": f"{mfid:02X}",
         "name": TSBK_NAMES.get(op, "?") if mfid == 0 else f"MFID {mfid:02X} op {op:02X}"}
    if mfid != 0:
        t["raw"] = b[:10].hex().upper()
        return t
    if op == 0x3B:
        t.update(lra=f(16, 8), wacn=f"{f(24, 20):05X}", system_id=f"{f(44, 12):03X}", channel=chan(f(56, 16)),
                 service_class=f"{f(72, 8):02X}")
    elif op in (0x3A, 0x3C):
        t.update(lra=f(16, 8), system_id=f"{f(28, 12):03X}", rfss_id=f(40, 8), site_id=f(48, 8), channel=chan(f(56, 16)),
                 service_class=f"{f(72, 8):02X}")
        if op == 0x3C:
            t["flags_cfva"] = f"{f(24, 4):04b}"
    elif op == 0x3D:                                           # IDEN_UP (bands above 700 MHz)
        t.update(iden=f(16, 4), bw_hz=f(20, 9) * 125, tx_offset_hz=(1 if f(29, 1) else -1) * f(30, 8) * 250000,
                 spacing_hz=f(38, 10) * 125, base_hz=f(48, 32) * 5)
    elif op in (0x34, 0x33):                                   # IDEN_UP_VU (VHF / UHF), IDEN_UP_TDMA
        sp = f(38, 10) * 125
        t.update(iden=f(16, 4), spacing_hz=sp, base_hz=f(48, 32) * 5, tx_offset_hz=(1 if f(24, 1) else -1) * f(25, 13) * sp)
        t["bw_code" if op == 0x34 else "channel_type"] = f(20, 4)
    elif op == 0x00:
        so = f(16, 8)
        t.update(service_options=f"{so:02X}", call_encrypted=bool(so & 0x40), emergency=bool(so & 0x80),
                 channel=chan(f(24, 16)), group=f(40, 16), source=f(56, 24))
    elif op == 0x02:
        t.update(channel_a=chan(f(16, 16)), group_a=f(32, 16), channel_b=chan(f(48, 16)), group_b=f(64, 16))
    else:
        t["raw"] = b[:10].hex().upper()
    return t


def resolve_channel(ch: str, idens: dict) -> str:
    """"band-number" -> "band-number (downlink MHz)" when that band's FDMA IDEN_UP / IDEN_UP_VU was decoded:
    base + number x spacing (TIA-102.AABC; TDMA bands are left as they are)."""
    iden, num = (int(x) for x in ch.split("-"))
    i = idens.get(iden)
    if not i or i.get("opcode") == "33" or not i.get("spacing_hz"):
        return ch
    return f"{ch} ({(i['base_hz'] + num * i['spacing_hz']) / 1e6:.5f} MHz)"


def decode_tsdu(data: np.ndarray, trellis=pf.trellis12_decode) -> tuple[list[dict], int, int]:
    """Up to three TSBKs after the NID (98 dibits each), until the last-block flag or a failed CRC.
    Returns (TSBK field dicts, blocks tried, blocks passed). `trellis`: the block decoder (Decoded.trellis: read ahead)."""
    out, tried = [], 0
    for k in range(3):
        a0 = 56 + 98 * k
        if a0 + 98 > len(data):
            break
        blk, ndiff = trellis(data[a0: a0 + 98])
        tried += 1
        if not pf.crc16_ok(blk):
            break
        t = parse_tsbk(blk)
        t["trellis_diff"] = ndiff
        out.append(t)
        if blk[0] & 0x80:
            break
    return out, tried, len(out)


def decode_pdu_header(data: np.ndarray, trellis=pf.trellis12_decode) -> tuple[dict | None, int]:
    """The PDU header block (rate-1/2 trellis, CRC-16). Returns (fields or None, blocks tried)."""
    if 56 + 98 > len(data):
        return None, 0
    blk, ndiff = trellis(data[56: 56 + 98])
    if not pf.crc16_ok(blk):
        return None, 1
    fmt = blk[0] & 0x1F
    h = {"format": f"{fmt:02X}", "an": (blk[0] >> 6) & 1, "io": (blk[0] >> 5) & 1, "sap": blk[1] & 0x3F, "mfid": f"{blk[2]:02X}",
         "llid": int.from_bytes(blk[3:6], "big"), "blocks_to_follow": blk[6] & 0x7F, "trellis_diff": ndiff}
    if fmt == 0x17:
        h["ambt_opcode"] = f"{blk[7] & 0x3F:02X}"
    return h, 1


def _rs(hexbits: list[int], n: int, k: int) -> tuple[list[int] | None, int]:
    """RS decode of one P25 word; a constant result (all hexbits 0 or 63: what a dead carrier or a zero-filled
    stretch slices to, and a codeword of every linear code) is never accepted."""
    word = [int(x) & 63 for x in hexbits[:n]]
    if len(word) < n:
        return None, -1
    cw, e = pf.rs_code(n, k).decode(word, max_errors=RS_MAX[(n, k)])
    if cw is not None and len(set(cw)) == 1 and cw[0] in (0, 63):
        return None, -1
    return cw, e


def decode_hdu(data: np.ndarray) -> tuple[dict | None, int, float]:
    """HDU: 36 Golay(18,6,8) words -> RS(36,20,17) -> MI, MFID, ALGID, KID, TGID. Returns (fields, RS errors, bits)."""
    if 56 + 324 > len(data):
        return None, -1, 0.0
    bits = dibits_to_bits(hard_dibits(data[56: 56 + 324]))
    hb = []
    for i in range(36):
        w = pf.bits_to_int(bits[18 * i: 18 * i + 18])
        d, _ = golay.decode_short(w, 6)
        hb.append(d if d is not None else w >> 12)
    cw, e = _rs(hb, 36, 20)
    if cw is None:
        return None, -1, 0.0
    by = pf.hexbits_to_bytes(cw[:20])
    return ({"mi": by[:9].hex().upper(), "mfid": f"{by[9]:02X}", "algid": by[10], "kid": int.from_bytes(by[11:13], "big"),
             "tgid": int.from_bytes(by[13:15], "big")}, e, rs_decode_bits(36, 20, 6, e))


def _ldu_hexbits(data: np.ndarray) -> list[int] | None:
    """The 24 Hamming(10,6,3)-protected hexbits of an LDU (link control in LDU1, encryption sync in LDU2)."""
    end = 112 + ES_STARTS[-1] + 40
    if (end + 1) // 2 > len(data):
        return None
    bits = dibits_to_bits(hard_dibits(data[: (end + 1) // 2]))
    hb = []
    for s in ES_STARTS:
        for w in range(4):
            word = bits[112 + s + 10 * w: 112 + s + 10 * w + 10]
            c, _ = hamming.H1063.decode(word)
            hb.append(pf.bits_to_int((c if c is not None else word)[:6]))
    return hb


def parse_lc(by: bytes) -> dict:
    """Link control word (9 octets): LCF (P, SF, LCO), MFID, and for group / unit-to-unit voice the service options,
    talkgroup / target and source."""
    lco, mfid = by[0] & 0x3F, by[1]
    lc = {"lco": f"{lco:02X}", "protected_lc": by[0] >> 7, "mfid": f"{mfid:02X}"}
    if mfid in (0x00, 0x01) and lco in (0x00, 0x03):
        so = by[2]
        lc.update(service_options=f"{so:02X}", encrypted=bool(so & 0x40), emergency=bool(so & 0x80),
                  source=int.from_bytes(by[6:9], "big"))
        if lco == 0x00:
            lc["tgid"] = int.from_bytes(by[4:6], "big")
        else:
            lc["target"] = int.from_bytes(by[3:6], "big")
    else:
        lc["raw"] = by.hex().upper()
    return lc


def decode_ldu(data: np.ndarray, duid: int) -> tuple[dict | None, int, float]:
    """LDU1 link control (RS(24,12,13)) or LDU2 encryption sync (RS(24,16,9) -> MI, ALGID, KID)."""
    hb = _ldu_hexbits(data)
    if hb is None:
        return None, -1, 0.0
    k = 12 if duid == 5 else 16
    cw, e = _rs(hb, 24, k)
    if cw is None:
        return None, -1, 0.0
    by = pf.hexbits_to_bytes(cw[:k])
    bits = rs_decode_bits(24, k, 6, e)
    if duid == 5:
        return parse_lc(by), e, bits
    return {"mi": by[:9].hex().upper(), "algid": by[9], "kid": int.from_bytes(by[10:12], "big")}, e, bits


def decode_tdulc(data: np.ndarray) -> tuple[dict | None, int, float]:
    """TDULC: 12 Golay(24,12,8) words -> RS(24,12,13) -> link control."""
    if 56 + 144 > len(data):
        return None, -1, 0.0
    bits = dibits_to_bits(hard_dibits(data[56: 56 + 144]))
    hb = []
    for i in range(12):
        w = pf.bits_to_int(bits[24 * i: 24 * i + 24])
        c, _ = golay.decode24(w)
        d = (c if c is not None else w) >> 12
        hb += [d >> 6, d & 63]
    cw, e = _rs(hb, 24, 12)
    if cw is None:
        return None, -1, 0.0
    return parse_lc(pf.hexbits_to_bytes(cw[:12])), e, rs_decode_bits(24, 12, 6, e)


# ------------------------------------------------------------------------------------------ frames of many rows
class Decoded:
    """The frames of every row of a device call, normalised and with their NIDs and trellis blocks decoded together
    (p25_fec.nid_decode_batch / trellis12_decode_batch: the scalar decoders' results), so that decode_p25 of each row
    reads them instead of decoding one by one. `data(k)`: data_symbols(normalise(frame k)), None where it has no scale."""

    def __init__(self, frames: np.ndarray):
        F = len(frames)
        x = s2.FS_SYMBOLS - s2.FS_SYMBOLS.mean()
        s = frames[:, : s2.SYNC_LEN]
        m = s.mean(axis=1)
        a = ((s - m[:, None]) * x[None, :]).sum(axis=1) / float(np.dot(x, x))
        ok = np.isfinite(a) & (np.abs(a) >= 1e-6)
        z = (frames - (m - a * s2.FS_SYMBOLS.mean())[:, None]) / np.where(ok, a, 1.0)[:, None]
        z = z[:, (np.arange(z.shape[1]) % s2.STATUS_PERIOD) != s2.STATUS_PERIOD - 1]
        bad = np.isnan(z)
        n = np.where(bad.any(axis=1), bad.argmax(axis=1), z.shape[1])
        self._data = [z[i, : n[i]] if ok[i] else None for i in range(F)]
        self.nids: dict = {}
        self.blocks: dict = {}
        use = np.flatnonzero(ok & (n >= 56))
        if not len(use):
            return
        nb = dibits_to_bits(np.argmin(np.abs(z[use, 24:56, None] - pf.DIBIT_LEVEL), axis=2).reshape(-1)).reshape(-1, 64)
        res = pf.nid_decode_batch(nb)
        self.nids = {b.tobytes(): r for b, r in zip(nb, res)}
        seg = [self._data[i][a0: a0 + 98] for i, (nac, duid, _) in zip(use, res) if nac is not None and duid in (7, 12)
               for a0 in (56, 154, 252)[: 3 if duid == 7 else 1] if a0 + 98 <= n[i]]
        if seg:
            self.blocks = {b.tobytes(): r for b, r in zip(seg, pf.trellis12_decode_batch(np.stack(seg)))}

    def data(self, k: int):
        return self._data[k]

    def nid(self, bits):
        return self.nids.get(bits.tobytes()) or pf.nid_decode(bits)

    def trellis(self, soft):
        return self.blocks.get(soft.tobytes()) or pf.trellis12_decode(soft)


# ------------------------------------------------------------------------------------------ the demodulator
def decode_p25(y, fs: float, handoff: dict | None = None, fc: float = 0.0,
               ahead: tuple[Decoded, int] | None = None, stage: "P25Phase1 | None" = None) -> DemodResult:
    """P25 frames of one band: from the verifier's sync hits (handoff) or a fresh stage-2 search. Every check that
    passes is one event (its frame, the burst's carrier at fc + the measured offset, its bits, the frame's hit sample);
    the NID event carries the frame's sync term. search["windows"] = the windows of the stage-2 search.
    `ahead`: the frames of every row of the call, read and decoded together, and this row's first (demod_rows).
    `stage`: the demodulator this is for (p25_phase1_lsm: the same frames behind another detector)."""
    t0 = time.time()
    stage = stage or DEMODULATOR
    d = DemodResult(stage.waveform_id)
    if handoff is None or "_front_end" not in handoff:       # a search of its own: the verifier's, whatever it concluded
        handoff = stage.stage2.verify_iq(y, fs, fc).handoff
    fe, hits, soft = handoff["_front_end"], handoff.get("hits", []), handoff.get("_soft")
    if soft is None:
        soft = s2.phases_soft(fe.f, s2.P25_SPS)
    n_win, hit_lp = handoff.get("windows"), handoff.get("hit_log10_p")
    if n_win is None or hit_lp is None:                  # a handoff without them: the stage-2 search's own figures
        _, n_win, st = s2.search(fe, soft)
        hit_lp = s2.band_log10_p(st) + s2.LOG10_2
    d.fields["carrier_offset_hz"] = round(fe.f_off)
    if ahead is None:
        zs = [normalise(fr) for fr in (_frames(soft, hits) if hits else [])]
        frames = [None if z is None else data_symbols(z) for z in zs]
        nid_decode, trellis = pf.nid_decode, pf.trellis12_decode
    else:
        frames = [ahead[0].data(ahead[1] + i) for i in range(len(hits))]
        nid_decode, trellis = ahead[0].nid, ahead[0].trellis
    nids, duids, tsbks, pdus, hdus, ess, lcs = {}, {}, [], [], [], [], []
    n_tried = n_ok = n_nid = 0
    check_bits = 0.0
    events = []

    def add(h: dict, duid: int, kind: str, bits: float, identity: dict | None = None, n_blocks: int = 1) -> None:
        a = int(h["sample"])
        du = TSDU_DIBITS[min(max(n_blocks, 1), 3) - 1] if duid == 7 else DU_SPAN_DIBITS.get(duid, 72)
        b = max(min(a + du * s2.P25_SPS, int(fe.n)), a + 1)
        events.append(span_event(a / fe.fs, b / fe.fs, fc + s2.burst_offset_hz(fe, a), stage.stage2.occupied_hz or s2.OCCUPIED_HZ, kind, bits=float(bits),
                                 identity=dict(identity or {}), log10_p=(float(hit_lp) if kind == "NID" else None),
                                 stats={"frame": a, "check_tries": 1}))

    for h, data in zip(hits, frames):
        if data is None or len(data) < 56:
            continue
        n_tried += 1
        nid_bits = dibits_to_bits(hard_dibits(data[24:56]))
        if nid_bits.min() == nid_bits.max():               # a constant NID (dead carrier) is a BCH codeword: never counted
            continue
        nac, duid, e = nid_decode(nid_bits)
        if nac is None:
            continue
        n_ok += 1
        n_nid += 1
        check_bits += pf.nid_decode_bits(e)
        nids[(nac, duid)] = nids.get((nac, duid), 0) + 1
        name = P25_DUID[duid]
        duids[name] = duids.get(name, 0) + 1
        if duid == 7:
            ts, tr, ok = decode_tsdu(data, trellis)
            add(h, duid, "NID", pf.nid_decode_bits(e), {"nac": f"{nac:03X}"}, n_blocks=tr)
            n_tried += tr
            n_ok += ok
            check_bits += 16.0 * ok
            tsbks += ts
            for t in ts:
                idn = {k: t[k] for k in STATUS_IDENTITY if k in t} if t.get("mfid") == "00" and t.get("opcode") in ("3B", "3A") else {}
                add(h, duid, "TSBK", 16.0, idn, n_blocks=tr)
        elif duid == 12:
            add(h, duid, "NID", pf.nid_decode_bits(e), {"nac": f"{nac:03X}"})
            ph, tr = decode_pdu_header(data, trellis)
            n_tried += tr
            if ph is not None:
                n_ok += 1
                check_bits += 16.0
                pdus.append(ph)
                add(h, duid, "PDU header", 16.0)
        elif duid in (0, 5, 10, 15) and _long_enough(data, duid):
            add(h, duid, "NID", pf.nid_decode_bits(e), {"nac": f"{nac:03X}"})
            fn = {0: decode_hdu, 15: decode_tdulc}.get(duid)
            res, e_rs, bits = fn(data) if fn else decode_ldu(data, duid)
            n_tried += 1
            if res is not None:
                n_ok += 1
                check_bits += bits
                res["rs_errors"] = e_rs
                (hdus if duid == 0 else ess if duid == 10 else lcs).append(res)
                add(h, duid, {0: "HDU", 10: "LDU2", 5: "LDU1", 15: "TDULC"}[duid] + " RS", bits)
        else:
            add(h, duid, "NID", pf.nid_decode_bits(e), {"nac": f"{nac:03X}"})
    d.n_tried, d.n_ok = n_tried, n_ok
    d.events, d.search = events, {"tried": n_tried, "windows": max(int(n_win or 0), 1)}
    # the joint form per frame (module docstring), ok with one NID: the band and a track's own checks count alike
    d.integrity_bits, ok, d.weak = stage.check_events(events, d.search)
    _fields(d, hits, nids, duids, tsbks, pdus, hdus, ess, lcs, n_nid)
    _payload(d, tsbks, hdus, ess, lcs)
    if ok:
        d.ok = True
        d.variant = stage.modulation_name + (" control channel" if tsbks else "")
        nac = d.fields["nac"]
        parts = [f"{k} x{v}" for k, v in sorted(duids.items())]
        ev = f"{len(hits)} frame syncs, {n_nid} NIDs pass BCH(63,16): NAC {nac} ({', '.join(parts)})"
        if tsbks:
            ev += f"; {len(tsbks)} TSBKs pass CRC-16"
            if d.fields.get("wacn"):
                ev += f", WACN {d.fields['wacn']} system {d.fields.get('system_id')}"
            if d.fields.get("site_id") is not None:
                ev += f" RFSS {d.fields.get('rfss_id')} site {d.fields.get('site_id')}"
        if pdus:
            ev += f"; {len(pdus)} PDU headers pass CRC-16"
        if hdus or ess:
            ev += f"; ALGID {d.fields.get('algid')} from {'HDU' if hdus else ''}{' + ' if hdus and ess else ''}{'LDU2' if ess else ''}"
        if lcs:
            ev += f"; {len(lcs)} link control words pass RS"
        d.evidence = ev
        d.depth = "D4" if d.payload in (Payload.CLEAR, Payload.ENCRYPTED) else ("D3" if (tsbks or pdus or lcs) else "D2")
    elif len(hits) >= 2:
        # frame syncs without one passing NID are reported but do not count as a decode (a statement about the whole
        # band's syncs: no passed check, so no event, carries it)
        d.ok, d.weak = False, True
        d.evidence = f"P25 frame sync x{len(hits)} but no NID passes BCH(63,16): not accepted"
        d.depth = "D1"
    else:
        d.evidence = f"{len(hits)} frame syncs, no NID"
        d.depth = "D1" if hits else ""
    d.seconds = time.time() - t0
    return d


def _long_enough(data: np.ndarray, duid: int) -> bool:
    need = {0: 56 + 324, 15: 56 + 144}.get(duid, (112 + ES_STARTS[-1] + 41) // 2)
    return len(data) >= need


def _fields(d, hits, nids, duids, tsbks, pdus, hdus, ess, lcs, n_nid) -> None:
    f = d.fields
    f.update({"frame_syncs": len(hits), "nid_ok": n_nid,
              "nids": [{"nac": f"{k[0]:03X}", "duid": P25_DUID.get(k[1], str(k[1])), "n": v}
                       for k, v in sorted(nids.items(), key=lambda kv: -kv[1])[:8]],
              "duids": duids})
    if nids:
        by_nac = {}
        for (nac, _), v in nids.items():
            by_nac[nac] = by_nac.get(nac, 0) + v
        f["nac"] = f"{max(by_nac.items(), key=lambda kv: kv[1])[0]:03X}"
    if tsbks:
        std = [t for t in tsbks if t.get("mfid") == "00"]
        idens = {t["iden"]: t for t in std if t.get("opcode") in ("3D", "34", "33")}
        for t in std:
            for key in ("channel", "channel_a", "channel_b"):
                if key in t:
                    t[key] = resolve_channel(t[key].split(" ")[0], idens)
        f["tsbks"] = [{k: v for k, v in t.items() if k != "trellis_diff"} for t in tsbks[:16]]
        f["tsbk_ok"] = len(tsbks)
        for key in ("wacn", "system_id", "rfss_id", "site_id"):
            vals = [t[key] for t in std if key in t and t.get("opcode") in ("3B", "3A")]
            if vals:
                f[key] = max(set(vals), key=vals.count)
        adj = sorted({(t["rfss_id"], t["site_id"]) for t in std if t.get("opcode") == "3C"})
        if adj:
            f["adjacent_sites"] = [f"{r}-{s}" for r, s in adj]
        ch = sorted({t["channel"] for t in std if t.get("opcode") in ("3A", "3B")})
        if ch:
            f["control_channels"] = ch
        if idens:
            f["iden_up"] = {i: {k: t[k] for k in ("base_hz", "spacing_hz", "bw_hz", "tx_offset_hz", "channel_type") if k in t}
                            for i, t in sorted(idens.items())}
        grants = [t for t in std if t.get("opcode") == "00"]
        if grants:
            f["grants"] = [{k: g[k] for k in ("group", "source", "channel", "call_encrypted")} for g in grants[:8]]
    if pdus:
        f["pdu_headers"] = pdus[:8]
    if hdus:
        f["hdu"] = hdus[-1]
    if ess:
        f["ess"] = ess[-1]
    if hdus or ess:
        last = (ess or hdus)[-1]
        f["algid"] = f"{last['algid']:02X}"
        f["kid"] = f"{last['kid']:04X}"
        f["mi"] = last["mi"]
    if lcs:
        f["link_control"] = lcs[-1]
        tg = [lc["tgid"] for lc in lcs if "tgid" in lc]
        if tg:
            f["tgid"] = max(set(tg), key=tg.count)
        src = [lc["source"] for lc in lcs if "source" in lc]
        if src:
            f["source_id"] = max(set(src), key=src.count)
    if hdus and "tgid" not in f:
        f["tgid"] = hdus[-1]["tgid"]


def _payload(d, tsbks, hdus, ess, lcs) -> None:
    alg = [x["algid"] for x in hdus + ess]
    if alg:
        a = alg[-1]
        name = ALGIDS.get(a, "unknown algorithm")
        if a == 0x80:
            d.payload = Payload.CLEAR
            d.encryption = f"ALGID 0x80 ({name}) in {len(alg)} HDU / LDU2 words"
        else:
            d.payload = Payload.ENCRYPTED
            kid = (ess or hdus)[-1]["kid"]
            d.encryption = f"ALGID 0x{a:02X} ({name}), key id 0x{kid:04X}, from {len(alg)} HDU / LDU2 words"
        return
    so = [lc["encrypted"] for lc in lcs if "encrypted" in lc]
    if so:
        enc = so[-1]
        d.payload = Payload.ENCRYPTED if enc else Payload.CLEAR
        d.encryption = f"link-control service options: protected bit {int(enc)} (ALGID not read)"
        return
    if tsbks:
        prot = sum(t["protected"] for t in tsbks)
        d.payload = Payload.ENCRYPTED if prot else Payload.CLEAR
        d.encryption = (f"TSBK protected flag set on {prot} of {len(tsbks)} blocks" if prot else
                        f"TSBK protected flag 0 on {len(tsbks)} blocks: control signalling in the clear")
        enc_grants = sum(1 for t in tsbks if t.get("call_encrypted"))
        if enc_grants:
            d.encryption += f"; {enc_grants} grants announce encrypted calls"
        return
    d.payload = Payload.UNKNOWN
    d.encryption = "not read (no HDU / LDU2 encryption sync, link control or TSBK decoded)"


class P25Phase1(fr.DeviceDemodRows, Demodulator):
    """P25 phase 1 C4FM: NID, TSBKs of a control channel, PDU headers, HDU / LDU encryption sync and link control."""

    waveform_id = WAVEFORM_ID
    name = "APCO P25 phase 1 (C4FM)"
    bandwidth_hz = s2.VERIFIER.bandwidth_hz
    oversample = s2.VERIFIER.oversample
    centre_rule = s2.VERIFIER.centre_rule
    min_snr_db = 6.0
    integrity = ("NID BCH(63,16,23) + DUID parity bit (48 check bits, <= 6 corrections), CRC-16 per TSBK / PDU header, "
                 "RS(36,20,17) HDU, RS(24,16,9) LDU2, RS(24,12,13) LDU1 / TDULC; net of corrections; each frame's checks "
                 "count with its 48-bit frame sync (29.3 bits for C4FM) net of the windows of the sync search")
    open_fields = ("carrier_offset_hz", "frame_syncs", "nid_ok", "nids", "nac", "duids", "tsbks", "wacn", "system_id",
                   "rfss_id", "site_id", "adjacent_sites", "control_channels", "iden_up", "grants", "pdu_headers", "hdu",
                   "ess", "algid", "kid", "mi", "link_control", "tgid", "source_id")
    encryption = ("ALGID (0x80 clear; 0x81 DES-OFB, 0x84 AES-256, 0xAA ADP, ...) and key id of the HDU / LDU2 encryption "
                  "sync; else the protected bit of the link-control service options; on a control channel the TSBK "
                  "protected flag; 'not read' otherwise")
    sources = ("TIA-102.BAAA-A", "TIA-102.AABB / AABC", "op25 p25p1_fdma.cc", "MMDVMHost P25Data.cpp / P25Trellis.cpp",
               "sdrtrunk module/decode/p25/phase1")
    evidence_form = "events"            # one event per check that passed (NID, TSBK, PDU header, RS word) with its bits
    joint_form = True                   # per frame: the NID event carries the frame's sync term (module docstring)

    def check_events(self, events, search):
        """The joint form per frame (nacw/core/lmr_joint.py: each frame's checks with its sync term, net of log2 C(N
        windows, frames)); ok when one of them is a NID (BCH(63,16) passed on a frame of this subset)."""
        if not events:
            return 0.0, False, False
        bits = lmr_joint.packet_joint_bits(events, search, "frame", JOINT_MIN_CHECK_BITS)
        return bits, any(e.kind == "NID" for e in events), False

    stage2 = s2.VERIFIER
    modulation_name = "P25 phase 1 C4FM"

    def frames_of(self, batch, hs):
        s, rows = batch.memo["soft"], [(h["_row"], x) for h in hs for x in h.get("hits", [])]
        v = np.zeros((0, FRAME_SYM))
        if rows:
            v = fr.fetch(s.windows([r for r, _ in rows], [x["phase"] for _, x in rows], [x["sym"] for _, x in rows], FRAME_SYM))[0]
        dec = Decoded(v.astype(np.float64))
        first = np.cumsum([0] + [len(h.get("hits", [])) for h in hs])
        return [(dec, int(first[i])) for i in range(len(hs))]

    def decode(self, iq, fs, handoff, fc, data):
        return decode_p25(iq, fs, handoff, fc=fc, ahead=data, stage=self)

    def demod_iq(self, iq, fs, fc, ver=None):
        return self.demod_row(iq, fs, fc, ver)


DEMODULATOR = P25Phase1()
