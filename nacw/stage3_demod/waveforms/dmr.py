"""ETSI DMR bursts: slot type Golay(20,8), CACH TACT Hamming(7,4), BPTC(196,96) blocks with their CRC-CCITT / RS(12,9)
checks -> colour code, data types, timeslot, CSBK / voice LC / PI header / data header fields, privacy state.

Stage-3 demodulator (conventions in nacw/stage3_demod/base.py). It takes the bursts the verifier found
(stage2_verify/waveforms/dmr.py: front end, sync hits with phase and symbol index) and, without searching again,
slices every burst at its hit's phase with the level and DC measured on its own 24 sync symbols:

  CACH (BS outbound, the 12 symbols before the burst): TACT = AT, TC, LCSS(1:0) + 3 Hamming(7,4) parity bits at CACH
      bit positions 0, 4, 8, 12, 14, 18, 22; h0 = AT ^ TC ^ LS1, h1 = TC ^ LS1 ^ LS0, h2 = AT ^ TC ^ LS0 (MMDVM
      firmware DMRTX.cpp createCACH; the same positions and equations in sdrtrunk CACH.java; ok-dmrlib
      Hamming743 valid words in tests/test_wf_dmr.py). TC = timeslot of the following burst (0 = TS1).
  slot type (data / control bursts): burst bits 98-107 and 156-165, Golay(20,8) of colour code (4) | data type (4)
      (MMDVMHost DMRSlotType.cpp; nacw.core.fec.golay.decode2087).
  BPTC(196,96): burst bits 0-97 and 166-263 (MMDVMHost BPTC19696.cpp; nacw.core.fec.bptc) -> 12 octets:
      CSBK (data type 3), MBC header (4), data header (6), PI header (0), USBD (11): octets 0-9 + CRC-CCITT
          (x^16 + x^12 + x^5 + 1, register 0, MSB first, result inverted, high octet first: MMDVMHost CRC.cpp
          addCCITT162 / checkCCITT162, the catalogue CRC-16/GSM) XOR the data-type mask A5A5 / AAAA / CCCC / 6969 /
          3333 (MMDVMHost DMRDefines.h, the catalog record for 3333);
      voice LC header (1), terminator with LC (2): octets 0-8 full LC + RS(12,9) over GF(256) (0x11D, roots
          alpha^1..3, nacw.core.fec.rs) XOR 969696 / 999999 (MMDVMHost DMRFullLC.cpp, RS129.cpp).
  Full LC (MMDVMHost DMRLC.cpp): PF | R | FLCO(6), FID, service options (0x40 privacy: ETSI TS 102 361-2 table 7.11,
      the catalog record; the octet is also reported raw), destination (24), source (24).
  CSBK (MMDVMHost DMRCSBK.cpp, FID 0): LB | PF | CSBKO(6), FID; destination octets 4-6 and source 7-9 for
      UU_V_Req, UU_Ans_Rsp, preamble, call alert (+ack), emergency, ACKU, maintenance, radio check request (reversed
      for NACK and the radio-check answer); BS_Dwn_Act carries the BS id then the source.
  data header (MMDVMHost DMRDataHeader.cpp): G/I 0x80, A 0x40, DPF low nibble of octet 0, destination 2-4, source 5-7.
  PI header (dsd-fme dmr_pi.c; ok-dmrlib test vector 211002177afc730000090dda): ALGID, FID, key id, 32-bit MI,
      destination 7-9. ALGID named per the catalog: low 3 bits 1 ARC4, 2 DES, 4 AES-128, 5 AES-256; 0x20 set = the
      DMRA values 0x21 / 0x22 / 0x24 / 0x25 (Motorola).

Checks: every check attempted is counted in n_tried (one Golay per data burst, one TACT per BS burst, one CRC / RS
per BPTC block of a checked data type); a pass is worth golay.decode_bits(20, 8, e) (12 bits clean, 7.6 / 4.3 / 1.6
after 1 / 2 / 3 corrections), 3 for a clean TACT (a corrected one adds nothing and does not count as passed), 16 for a
CRC-CCITT, rs.decode_bits(12, 9, 8, e) (24 clean, 12.4 after one correction) for an RS(12,9). Each check is tried once
on its burst, at the hit's phase and the fixed layout (the data type the slot type names picks the block's mask): m = 1.
Words without information (2026-12-27): the slot type of zeros (colour code 0, PI header) counts only with its block's CRC, a CACH that repeats itself after
8 bits is not tried. Copies: a TACT, a slot type (as decoded) or a block that comes again is one check (stats["word"], core.events.distinct_checks), and
search["tried"] counts the different words tried: a repeater's idle bursts are worth 12 bits and 3 for every different TACT, however many there are.
Integrity (phase 6B round 2, the joint form of nacw/stage3_demod/base.py per burst, nacw/core/lmr_joint.py): every
check is tied to the burst the verifier LOCATED by its 48-bit sync (<= 5 errors, any of the 9 patterns: p =
9 V(48, 5) / 2^48 per window, s = -log2 p = 23.95 bits, the verifier event's log10_p, stage2 HIT_LOG10_P; the grid
statistic of the verifier's bound is not used). The checks of one burst are one joint event: C = the sum of its passed
checks' bits; a burst whose own checks reach the floor JOINT_MIN_CHECK_BITS (16, stage3_demod.base: a CRC-CCITT, or
an RS(12,9) with a slot type of <= 2 corrections or a clean TACT) carries its sync term, and k such bursts among the N windows of the verifier's whole search (every symbol position x 10 phases,
stage2 record_windows) are worth sum (C + 23.95) - log2 C(N, k); the checks of the other bursts (an idle burst's slot
type and TACT, 15 bits; a lone TACT) are counted as before, sum - log2 C(n_tried, n), and added. Why a floor: a burst with
a genuine sync and random content (the scenes' bursts) passes the slot type a third of the time; credited with its
sync, a record of such bursts would confirm (41 to 106 bits on the random-payload records of
tests/test_joint_payload_g3.py); at the floor random content is credited with 2^-18.1 per burst (2^-26.3 at the 24 of
round 2), and a slot type with one to three corrections and a CRC (17.6 to 23.6 check bits) is credited (28.4 to 34.4
bits in 0.2 s), where round 2 counted it alone (13.7 to 19.7). One CSBK burst of a repeater (slot type 12 + CRC 16 + TACT 3 = 31)
is worth 31 + 23.95 - log2 N: 40.5 bits at N = 22000 (the test transmitter's 0.45 s), 39.4 at N = 47760 (1 s, the
on-air base below); before, 31 - log2 C(n_tried, 3): 18.5 among the test transmitter's 34 checks, 21.3 among the 18 of
the on-air second. `ok` needs at least OK_MIN_BITS = 16 of that figure. A sync alone is never `ok` (the legacy defect:
3+ syncs came back `ok`, not weak, with no check). On air (2026-11 sweep, 463.9125 MHz) a Motorola base gave six CSBKs
(FID 0x10, CSBKO 0x3E) with valid slot types, TACT and CRCs: 186 check bits.
Events (phase 5F): one per check that passed, in the order counted: a TACT over its CACH (the 12 symbols before the
burst), a slot type or a CRC / RS block over its 27.5 ms burst, on the burst's carrier, with its bits and the colour
code read; stats["burst"] = the sample of the burst's sync hit, stats["check_tries"] = 1, and the slot type event
carries the burst's sync term (log10_p = stage2 HIT_LOG10_P; the TACT and block events None); search = {"tried": the
checks tried, "windows": N}; check_events (the figure above, ok >= OK_MIN_BITS) gives the figure of the band and of
any subset.

Payload / encryption, only from the clear-text indicators: a PI header with a valid CRC -> encrypted (ALGID, key id);
else a voice LC (header or terminator) with a valid RS -> its privacy bit (encrypted / clear voice); else "not read"
(payload unknown). Depth: D2 slot types / CRCs pass, D3 ids decoded (LC, CSBK, data header, PI), D4 payload state
read (PI header or voice LC). Not decoded: EMB / embedded LC of voice bursts B-F, the short LC of the CACH, MBC
continuation, data blocks after a data header, vendor CSBKs (FID != 0: opcode and FID only).
"""
from __future__ import annotations

import time

import numpy as np

from ...core import lmr_joint
from ...core.backend import to_host
from ...core.dsp import fsk_rows as fr
from ...core.fec import bptc, golay, rs
from ...core.fec.crc import crc16_poly
from ...core.fec.hamming import HammingCode
from ...core.events import distinct_checks, span_event
from ...core.types import DemodResult, Payload
from ...stage2_verify.waveforms import dmr as s2
from ..base import CONFIRM_BITS, JOINT_MIN_CHECK_BITS, Demodulator, integrity_bits, integrity_from, usable_handoff  # noqa: F401

WAVEFORM_ID = s2.WAVEFORM_ID
DMR_SYNCS = s2.DMR_SYNCS                        # re-exported: nacw/synth/waveforms/dmr.py and the scenes import it here

# ------------------------------------------------------------------------------------------ layouts and codes
TACT_CODE = HammingCode(7, 4, [[0, 1, 2], [1, 2, 3], [0, 1, 3]], "Hamming(7,4) TACT")   # data AT, TC, LS1, LS0
TACT_POS = np.array([0, 4, 8, 12, 14, 18, 22])                                         # AT TC LS1 LS0 H0 H1 H2
CACH_PAYLOAD_POS = np.array([1, 2, 3, 5, 6, 7, 9, 10, 11, 13, 15, 16, 17, 19, 20, 21, 23])
LCSS_NAMES = {0: "single", 1: "first", 2: "last", 3: "continuation"}
SLOT_TYPE_POS = np.r_[98:108, 156:166]                                                  # burst bits of the slot type
INFO_POS = np.r_[0:98, 166:264]                                                         # the 196 BPTC bits
DATA_TYPES = {0: "PI header", 1: "voice LC header", 2: "terminator with LC", 3: "CSBK", 4: "MBC header",
              5: "MBC continuation", 6: "data header", 7: "rate 1/2 data", 8: "rate 3/4 data", 9: "idle",
              10: "rate 1 data", 11: "USBD"}
CRC_MASKS = {0: 0x6969, 3: 0xA5A5, 4: 0xAAAA, 6: 0xCCCC, 11: 0x3333}
RS_MASKS = {1: 0x969696, 2: 0x999999}
RS129 = rs.ReedSolomon(8, 0x11D, 1, 1, 3)
CSBKO_NAMES = {0x04: "UU_V_Req", 0x05: "UU_Ans_Rsp", 0x07: "CT_CSBK", 0x1C: "AHOY", 0x1F: "call alert",
               0x20: "call alert ack", 0x21: "ACKU", 0x24: "radio check", 0x26: "NACK_Rsp", 0x27: "call emergency",
               0x28: "C_BCAST", 0x2A: "MAINT", 0x2E: "P_CLEAR", 0x30: "PV_GRANT", 0x31: "TV_GRANT",
               0x38: "BS_Dwn_Act", 0x3D: "preamble"}
CSBK_DST_SRC = {0x04, 0x05, 0x1F, 0x20, 0x21, 0x27, 0x2A, 0x3D}
FLCO_NAMES = {0: "group voice", 3: "unit-to-unit voice", 4: "talker alias header", 5: "talker alias 1", 6: "talker alias 2",
              7: "talker alias 3", 8: "GPS"}
DPF_NAMES = {0: "UDT", 1: "response", 2: "unconfirmed", 3: "confirmed", 13: "defined short", 14: "raw short", 15: "proprietary"}
ALG_NAMES = {1: "ARC4", 2: "DES", 4: "AES-128", 5: "AES-256"}
OK_MIN_BITS = 16.0                     # an `ok` decode: at least this many check bits net of everything tried
TACT_BITS = 3.0


def crc_ccitt(data: bytes) -> int:
    """DMR CRC-CCITT: x^16 + x^12 + x^5 + 1, register 0, MSB first, inverted (CRC-16/GSM; MMDVMHost addCCITT162)."""
    return crc16_poly(bytes(data), 0x1021, 0) ^ 0xFFFF


def crc_block(octets10: bytes, data_type: int) -> bytes:
    """The 12 octets of a CRC-protected block: 10 octets + (CRC XOR the data-type mask), high octet first."""
    c = crc_ccitt(octets10[:10]) ^ CRC_MASKS[data_type]
    return bytes(octets10[:10]) + bytes([c >> 8, c & 0xFF])


def crc_block_ok(block12: bytes, data_type: int) -> bool:
    return (crc_ccitt(block12[:10]) ^ CRC_MASKS[data_type]) == (block12[10] << 8 | block12[11])


def rs_block(lc9: bytes, data_type: int) -> bytes:
    """Full LC + RS(12,9) parity XOR the voice LC header / terminator mask."""
    par = RS129.parity(list(lc9[:9]))
    m = RS_MASKS[data_type]
    return bytes(lc9[:9]) + bytes([par[0] ^ (m >> 16), par[1] ^ ((m >> 8) & 0xFF), par[2] ^ (m & 0xFF)])


def rs_block_decode(block12: bytes, data_type: int) -> tuple[bytes | None, int]:
    m = RS_MASKS[data_type]
    w = list(block12[:9]) + [block12[9] ^ (m >> 16), block12[10] ^ ((m >> 8) & 0xFF), block12[11] ^ (m & 0xFF)]
    fixed, e = RS129.decode(w)
    return (None, -1) if fixed is None else (bytes(fixed[:9]), e)


def tact_encode(at: int, tc: int, lcss: int) -> np.ndarray:
    return TACT_CODE.encode([at & 1, tc & 1, (lcss >> 1) & 1, lcss & 1])


def cach_bits(at: int, tc: int, lcss: int, payload17) -> np.ndarray:
    """24 CACH bits: TACT at TACT_POS, the 17 short-LC payload bits at the other positions (MMDVM DMRTX.cpp)."""
    out = np.zeros(24, dtype=np.uint8)
    out[TACT_POS] = tact_encode(at, tc, lcss)
    out[CACH_PAYLOAD_POS] = np.asarray(payload17, dtype=np.uint8)[:17]
    return out


def tact_decode(cach24) -> tuple[dict | None, int]:
    w, e = TACT_CODE.decode(np.asarray(cach24, dtype=np.uint8)[TACT_POS])
    if w is None:
        return None, -1
    return {"at": int(w[0]), "tc": int(w[1]), "lcss": int(w[2]) << 1 | int(w[3])}, e


def bits_to_bytes(bits) -> bytes:
    return np.packbits(np.asarray(bits, dtype=np.uint8)).tobytes()


def bytes_to_bits(data: bytes) -> np.ndarray:
    return np.unpackbits(np.frombuffer(bytes(data), dtype=np.uint8))


def _id(b: bytes, i: int) -> int:
    return b[i] << 16 | b[i + 1] << 8 | b[i + 2]


def parse_lc(lc: bytes) -> dict:
    flco, fid, opt = lc[0] & 0x3F, lc[1], lc[2]
    out = {"flco": flco, "flco_name": FLCO_NAMES.get(flco, f"FLCO {flco}"), "fid": fid, "options": opt,
           "privacy": bool(opt & 0x40), "pf": bool(lc[0] & 0x80)}
    if flco in (0, 3):
        out.update(dst=_id(lc, 3), src=_id(lc, 6), group=flco == 0)
    return out


def parse_csbk(b: bytes) -> dict:
    op, fid = b[0] & 0x3F, b[1]
    out = {"csbko": op, "name": CSBKO_NAMES.get(op, f"CSBKO 0x{op:02X}") if fid == 0 else f"FID 0x{fid:02X} CSBKO 0x{op:02X}",
           "fid": fid, "lb": bool(b[0] & 0x80)}
    if fid == 0:
        if op in CSBK_DST_SRC or (op == 0x24 and b[3] == 0x80):
            out.update(dst=_id(b, 4), src=_id(b, 7))
        elif op == 0x26 or op == 0x24:
            out.update(src=_id(b, 4), dst=_id(b, 7))
        elif op == 0x38:
            out.update(bs_id=_id(b, 4), src=_id(b, 7))
        if op == 0x3D:
            out.update(group=bool(b[2] & 0x40), data=bool(b[2] & 0x80), blocks_to_follow=b[3])
    return out


def parse_data_header(b: bytes) -> dict:
    dpf = b[0] & 0x0F
    out = {"dpf": dpf, "dpf_name": DPF_NAMES.get(dpf, f"DPF {dpf}"), "group": bool(b[0] & 0x80), "ack": bool(b[0] & 0x40)}
    if dpf != 15:
        out.update(dst=_id(b, 2), src=_id(b, 5))
    return out


def algorithm_name(algid: int) -> str:
    base = ALG_NAMES.get(algid & 0x07, f"ALGID 0x{algid:02X}")
    return f"{base} (DMRA 0x{algid:02X})" if algid & 0x20 else base


def parse_pi(b: bytes) -> dict:
    return {"algid": b[0], "algorithm": algorithm_name(b[0]), "fid": b[1], "key_id": b[2],
            "mi": f"{b[3]:02X}{b[4]:02X}{b[5]:02X}{b[6]:02X}", "dst": _id(b, 7)}


# ------------------------------------------------------------------------------------------ symbols -> bits
_LV = {(0, 1): 3, (0, 0): 1, (1, 0): -1, (1, 1): -3}


def decide(sym, level: float, dc: float) -> np.ndarray:
    """Soft symbols -> dibit bits (2 per symbol): +3 01, +1 00, -1 10, -3 11 with thresholds 0, +-2/3 level."""
    x = np.asarray(sym, dtype=np.float64) - dc
    out = np.empty(2 * len(x), dtype=np.uint8)
    out[0::2] = x < 0
    out[1::2] = np.abs(x) > (2.0 / 3.0) * level
    return out


SEG_BEFORE = s2.SYNC_START_SYM + s2.CACH_SYMBOLS          # a burst's segment: the CACH and the burst, from 66 symbols before its
SEG_SYMBOLS = s2.CACH_SYMBOLS + s2.BURST_SYMBOLS          # sync, 144 symbols


def _segment(row: np.ndarray, hit: dict, n_sym: int) -> np.ndarray:
    """The SEG_SYMBOLS soft symbols of a hit's CACH and burst (float64, NaN outside the record) from its phase row."""
    lo = hit["sym"] - SEG_BEFORE
    seg = np.full(SEG_SYMBOLS, np.nan)
    a, b = max(lo, 0), min(lo + SEG_SYMBOLS, n_sym)
    seg[a - lo: b - lo] = row[a:b]
    return seg


def _burst_bits(seg: np.ndarray, hit: dict) -> tuple[np.ndarray, np.ndarray, int]:
    """(264 burst bits, 24 CACH bits, number of valid symbols): the hit's segment sliced with the level and DC of its own
    sync symbols. Symbols outside the record are marked 2."""
    pat = s2.SYNC_SYMS[s2.SYNC_NAMES.index(hit["sync"])].astype(np.float64)
    sy = seg[SEG_BEFORE: SEG_BEFORE + s2.SYNC_SYMBOLS]
    level = float(np.mean(sy * np.sign(pat)))
    dc = float(np.mean(sy - level * pat / 3.0))
    valid = ~np.isnan(seg)
    bits = decide(np.where(valid, seg, 0.0), max(level, 1e-9), dc)
    bits[np.repeat(~valid, 2)] = 2
    return bits[2 * s2.CACH_SYMBOLS:], bits[: 2 * s2.CACH_SYMBOLS], int(valid.sum())


# ------------------------------------------------------------------------------------------ the decoder
def decode_dmr(y, fs: float, handoff: dict | None = None, fc: float = 0.0, segs: np.ndarray | None = None) -> DemodResult:
    """DMR bursts of one band: from the verifier's hits (handoff) or a fresh stage-2 search. Every check that passes is
    one event (its CACH or burst, the burst's carrier at fc + the measured offset, its bits, the burst's hit sample);
    the slot type event carries the burst's sync term. search["windows"] = the windows of the stage-2 search.
    `segs`: the hits' segments (_segment) when the caller has read them (demod_rows, one transfer for every row)."""
    t0 = time.time()
    d = DemodResult(WAVEFORM_ID)
    if handoff is not None and "_front_end" in handoff:
        fe, hits, soft = handoff["_front_end"], handoff.get("hits", []), handoff.get("_soft")
    else:
        fe = s2.front_end(y, fs)
        hits, info = s2.search(fe)
        hits = [h for h in hits if s2.DEV_RANGE_HZ[0] <= h.get("dev_hz", 0.0) <= s2.DEV_RANGE_HZ[1]]
        soft = info["_soft"]
    if segs is None:
        soft_h = to_host(soft if soft is not None else s2.phases_soft(fe.f, s2.DMR_SPS))
        segs = [_segment(soft_h[h["phase"]], h, soft_h.shape[1]) for h in hits]
    n_win = max(int(s2.record_windows(fe)), 1)          # the verifier's N (search()'s info["windows"] of this front end)
    d.fields["carrier_offset_hz"] = round(fe.f_off)
    bits_ok = 0.0
    n_tried = n_ok = 0
    ccs: dict[int, int] = {}
    dts: dict[str, int] = {}
    slots: dict[str, int] = {}
    syncs: dict[str, int] = {}
    csbks, lcs, pis, dhs, tacts = [], [], [], [], []
    golay_e, n_golay, n_golay_ok, n_crc, n_crc_ok, n_tact_ok = [], 0, 0, 0, 0, 0
    events, tried = [], set()                                          # tried: the different words the checks were tried on
    for h, seg in zip(hits, segs):
        syncs[h["sync"]] = syncs.get(h["sync"], 0) + 1
        burst, cach, _ = _burst_bits(seg, h)
        a, b = s2.burst_span(fe, h["sample"])
        f_burst = fc + s2.burst_offset_hz(fe, h["sample"])
        joint = {"burst": int(h["sample"]), "check_tries": 1}          # the located burst; each check tried once on it
        slot = None
        if h["family"] == "BS" and not np.any(cach == 2) and (cach[8:] != cach[:-8]).sum() > 2:  # a constant or repeating CACH holds valid TACTs
            n_tried += 1
            t, e = tact_decode(cach)
            word = hash(("TACT", cach[TACT_POS].tobytes()))
            tried.add(word)
            if t is not None and e == 0:
                n_ok += 1
                n_tact_ok += 1
                bits_ok += TACT_BITS
                slot = t["tc"] + 1
                tacts.append(t)
                c0 = max(int(h["sample"]) - (s2.SYNC_START_SYM + s2.CACH_SYMBOLS) * s2.DMR_SPS, 0)
                events.append(span_event(c0 / fe.fs, max(a, c0 + 1) / fe.fs, f_burst, s2.OCCUPIED_HZ, "TACT", bits=TACT_BITS,
                                         stats=dict(joint, word=word)))
        elif h["family"] == "DM":
            slot = 1 if "TS1" in h["sync"] else 2
        if slot is not None:
            slots[f"TS{slot}"] = slots.get(f"TS{slot}", 0) + 1
        if h["sync"] not in s2.DATA_SYNCS or np.any(burst[SLOT_TYPE_POS] == 2):
            continue
        n_tried += 1
        n_golay += 1
        st = int("".join(str(int(b)) for b in burst[SLOT_TYPE_POS]), 2)
        v, e = golay.decode2087(st)
        word = hash(("slot type", st if v is None else ("read", v)))
        tried.add(word)
        if v is None or (v == 0 and (np.any(burst[INFO_POS] == 2) or not crc_block_ok(bits_to_bytes(bptc.bptc_decode(burst[INFO_POS])[0]), 0))):
            continue                                                   # the zero word (colour code 0, PI header) counts with its block's CRC only
        n_ok += 1
        n_golay_ok += 1
        golay_e.append(e)
        bits_ok += golay.decode_bits(20, 8, e)
        cc, dt = v >> 4, v & 0xF
        events.append(span_event(a / fe.fs, b / fe.fs, f_burst, s2.OCCUPIED_HZ, "slot type", bits=float(golay.decode_bits(20, 8, e)),
                                 log10_p=s2.HIT_LOG10_P, identity={"colour_code": int(cc)}, stats=dict(joint, word=word)))
        ccs[cc] = ccs.get(cc, 0) + 1
        dname = DATA_TYPES.get(dt, f"reserved {dt}")
        dts[dname] = dts.get(dname, 0) + 1
        if (dt not in CRC_MASKS and dt not in RS_MASKS) or np.any(burst[INFO_POS] == 2):
            continue
        n_tried += 1
        n_crc += 1
        data96, _, _ = bptc.bptc_decode(burst[INFO_POS])
        blk = bits_to_bytes(data96)
        word = hash((dt, blk))
        tried.add(word)
        rec = {"slot": slot, "cc": cc, "t_s": round(h["sample"] / fe.fs, 4)}
        if dt in RS_MASKS:
            lc, e = rs_block_decode(blk, dt)
            if lc is None:
                continue
            bits_ok += rs.decode_bits(12, 9, 8, e)
            blk_bits = float(rs.decode_bits(12, 9, 8, e))
            lcs.append(dict(rec, kind=dname, rs_corrected=e, **parse_lc(lc)))
        else:
            if not crc_block_ok(blk, dt):
                continue
            bits_ok += 16.0
            blk_bits = 16.0
            if dt == 0:
                pis.append(dict(rec, **parse_pi(blk)))
            elif dt in (3, 4):
                csbks.append(dict(rec, kind=dname, **parse_csbk(blk)))
            elif dt == 6:
                dhs.append(dict(rec, **parse_data_header(blk)))
            else:
                dhs.append(dict(rec, kind=dname, octets=blk[:10].hex()))
        n_ok += 1
        n_crc_ok += 1
        events.append(span_event(a / fe.fs, b / fe.fs, f_burst, s2.OCCUPIED_HZ, dname, bits=blk_bits,
                                 identity={"colour_code": int(cc)}, stats=dict(joint, word=word)))
    d.n_tried, d.n_ok = n_tried, n_ok
    d.events, d.search = events, {"tried": len(tried), "windows": n_win}
    # the joint form per burst (module docstring), ok >= OK_MIN_BITS: the band and a track's own checks count alike
    d.integrity_bits, ok, d.weak = DEMODULATOR.check_events(events, d.search)
    ids = sorted({r[k] for r in lcs + csbks + dhs + pis for k in ("src", "dst") if k in r})
    cc_main = max(ccs, key=ccs.get) if ccs else None
    fams = sorted({h["family"] for h in hits})
    d.fields.update({"colour_code": cc_main, "colour_codes": ccs, "data_types": dts, "slots": slots, "syncs": syncs,
                     "bursts": len(hits), "slot_types_ok": f"{n_golay_ok}/{n_golay}", "blocks_ok": f"{n_crc_ok}/{n_crc}",
                     "tact_ok": n_tact_ok, "cach": {"inbound_busy": sum(t["at"] for t in tacts),
                                                    "lcss": {LCSS_NAMES[t["lcss"]]: sum(1 for u in tacts if u["lcss"] == t["lcss"]) for t in tacts}},
                     "csbk": csbks[:12], "lc": lcs[:12], "pi_header": pis[:6], "data_header": dhs[:12],
                     "ids": ids[:24], "family": "/".join(fams)})
    d.ok = ok
    if not d.ok:
        d.payload, d.encryption = Payload.NOT_ATTEMPTED, "not read (no check passed)"
        depth = "D1" if hits else ""
    elif pis:
        p = pis[-1]
        d.payload = Payload.ENCRYPTED
        d.encryption = f"PI header: {p['algorithm']}, key id 0x{p['key_id']:02X}, MI {p['mi']} (FID 0x{p['fid']:02X})"
        depth = "D4"
    elif lcs:
        priv = [lc for lc in lcs if lc["privacy"]]
        if priv:
            d.payload = Payload.ENCRYPTED
            d.encryption = f"privacy bit (0x40) set in the voice LC service options (FID 0x{priv[-1]['fid']:02X})"
        else:
            d.payload = Payload.CLEAR
            d.encryption = "none: privacy bit clear in the voice LC service options (voice AMBE+2 not decoded)"
        depth = "D4"
    else:
        d.payload = Payload.UNKNOWN
        d.encryption = "not read (no voice LC or PI header decoded)"
        depth = "D3" if ids else "D2"
    d.depth = depth
    variant = {"BS": "BS outbound (repeater)", "MS": "MS inbound", "DM": "direct mode"}
    d.variant = "DMR " + " + ".join(variant[f] for f in fams) if fams else ""
    if d.ok:
        parts = [f"{n_golay_ok}/{n_golay} slot types (Golay 20,8)"]
        if n_tact_ok:
            parts.append(f"{n_tact_ok} TACT")
        if n_crc:
            parts.append(f"{n_crc_ok}/{n_crc} CRC / RS blocks")
        dtxt = ", ".join(f"{k} x{v}" for k, v in sorted(dts.items(), key=lambda kv: -kv[1]))
        d.evidence = (f"DMR {', '.join(parts)} pass; colour code {cc_main}; {dtxt}" + (f"; ids {ids[:4]}" if ids else "")
                      + f" ({d.integrity_bits:.0f} integrity bits)")
    else:
        d.evidence = (f"{len(hits)} DMR syncs, checks {n_ok}/{n_tried} ({d.integrity_bits:.1f} bits, below {OK_MIN_BITS:.0f})"
                      if hits else "no DMR sync")
    d.fields["burst_spacing_s"] = (round(float(np.median(np.diff(sorted(h["sample"] for h in hits)))) / fe.fs, 4)
                                   if len(hits) >= 3 else None)
    d.seconds = time.time() - t0
    return d


class Dmr(fr.DeviceDemodRows, Demodulator):
    """ETSI DMR (tier II / III): slot type, CACH TACT, CSBK / LC / PI / data header blocks."""

    waveform_id = WAVEFORM_ID
    name = "ETSI DMR"
    bandwidth_hz = s2.VERIFIER.bandwidth_hz
    oversample = s2.VERIFIER.oversample
    centre_rule = s2.VERIFIER.centre_rule
    min_snr_db = s2.VERIFIER.min_snr_db
    integrity = ("slot type Golay(20,8) per data burst (12 bits clean), CACH TACT Hamming(7,4) (3), CRC-CCITT of CSBK / data / "
                 "PI / MBC headers (16, masks A5A5 / CCCC / 6969 / AAAA) and RS(12,9) of the voice LC header / terminator "
                 "(24, masks 969696 / 999999) after BPTC(196,96); net of corrections; a burst whose checks reach 16 bits "
                 "counts with its 48-bit sync (23.95 bits) net of the windows of the sync search, the others net of every "
                 "check attempted")
    open_fields = ("carrier_offset_hz", "colour_code", "colour_codes", "data_types", "slots", "syncs", "csbk", "lc",
                   "pi_header", "data_header", "ids", "family", "burst_spacing_s")
    encryption = ("PI header ALGID / key id (ARC4, DES, AES-128, AES-256; 0x2x DMRA / Motorola) or the privacy bit (0x40) of "
                  "the voice LC service options, when those blocks decode; otherwise not read")
    sources = ("ETSI TS 102 361-1 V2.5.1", "ETSI TS 102 361-2", "MMDVMHost (G4KLX) DMR*.cpp, CRC.cpp, RS129.cpp",
               "MMDVM firmware DMRTX.cpp (CACH)", "sdrtrunk CACH.java", "dsd-fme dmr_pi.c", "ok-dmrlib test vectors")
    evidence_form = "events"            # one event per check that passed (TACT, slot type, CRC / RS block) with its bits
    joint_form = True                   # per burst: the slot type event carries the burst's sync term (module docstring)

    def check_events(self, events, search):
        """The joint form per burst (nacw/core/lmr_joint.py: the bursts whose own checks reach JOINT_MIN_CHECK_BITS with their
        sync term, net of log2 C(N windows, bursts); the other bursts' checks net of log2 C(checks tried, passed));
        ok when that is at least OK_MIN_BITS (a sync alone, or one TACT, never is)."""
        if not events:
            return 0.0, False, False
        events = distinct_checks(events, lambda e: e.stats.get("burst"))
        bits = lmr_joint.packet_joint_bits(events, search, "burst", JOINT_MIN_CHECK_BITS)
        return bits, bits >= OK_MIN_BITS, False

    stage2 = s2.VERIFIER

    def frames_of(self, batch, hs):
        s, rows = batch.memo["soft"], [(h["_row"], x) for h in hs for x in h.get("hits", [])]
        if not rows:
            return [np.zeros((0, SEG_SYMBOLS)) for _ in hs]
        v = fr.fetch(s.windows([r for r, _ in rows], [x["phase"] for _, x in rows], [x["sym"] - SEG_BEFORE for _, x in rows],
                               SEG_SYMBOLS))[0]
        return np.split(v.astype(np.float64), np.cumsum([len(h.get("hits", [])) for h in hs])[:-1])

    def decode(self, iq, fs, handoff, fc, data):
        return decode_dmr(iq, fs, handoff, fc=fc, segs=data)

    def demod_iq(self, iq, fs, fc, ver=None):
        return self.demod_row(iq, fs, fc, ver)


DEMODULATOR = Dmr()
