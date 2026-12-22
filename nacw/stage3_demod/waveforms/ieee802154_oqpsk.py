"""IEEE 802.15.4 O-QPSK 2 Mchip/s: PHR, PSDU, FCS CRC-16 -> frame type, PAN, addresses, MAC security state.

Stage-3 demodulator of 2.4 GHz 802.15.4 (Zigbee, Thread). It takes the frames the verifier found (stage2_verify/
waveforms/ieee802154_oqpsk.py: front end, preamble + SFD hits with chip phase and polarity) and, without searching
again, despreads the PHR and the PSDU at that chip phase and polarity (nearest of the 16 differential chip sequences,
ignoring each symbol's first chip, which depends on the previous symbol), reads the 7-bit length and checks the FCS
(CRC-16/KERMIT, x^16 + x^12 + x^5 + 1, reflected, init 0). The MAC header of a passing frame gives frame type,
sequence number, PAN and addresses (frame versions 2003 / 2006 and the 2015 PAN-ID rules), and the payload state
from the protocol's own clear-text indicator: the Frame Control's Security Enabled bit (b3, 0x0008) and, when set, the
auxiliary security header after the addressing fields (Security Control: level bits 0-2 - 0 none, 1-3 MIC-32/64/128,
4 ENC, 5-7 ENC-MIC-32/64/128 -, key identifier mode bits 3-4, frame-counter suppression bit 5; 4-byte frame counter;
key identifier of 0 / 1 / 5 / 9 bytes). Without a verifier result it runs the stage-2 front end and search itself.

Integrity (phase 6B round 2, the joint form of nacw/stage3_demod/base.py): every frame whose FCS passes was located by
the verifier's preamble + SFD (319 differential chips within 80 errors, 2 polarities: p = 2 ball(319, 80) / 2^319 =
10^-18.8 per window, -log2 p = 62.5 bits: s2.HIT_LOG10_P) and its FCS (c = 16) was checked at m = 1 hypothesis there
(the hit's chip phase and polarity, the length its PHR gives: FCS_TRIES); k such frames among the N windows of the
verifier's search (319-chip windows x 4 chip phases, s2.search) are worth sum (16 + 62.5) - log2 C(N, k) bits. One
frame: 78.5 - log2 N, 60.6 bits in the 30 ms test record (N = 2.4e5), about 55.6 in 1 s (N = 7.6e6): one frame
confirms. Before: 16 n_ok - log2 C(n_tried, n_ok), so one frame stayed VERIFIED (12.4 bits for 12 frames tried).
A PSDU of zeros passes a zero-init CRC whatever its length, so all-zero PSDUs are tried but never pass.
Events (phase 5F): one per frame whose FCS passes, 16 bits with its hit's sync term (log10_p, stats["check_tries"]),
over its PPDU (its PHR length) on its own carrier, with its PAN id as identity; search = the frames tried ("tried")
and the verifier's windows ("windows"). check_events is the base joint form (one frame is ok).
Payload: ENCRYPTED (level named) when a passing frame's Security Enabled bit is set with a level that includes
encryption (4-7); CLEAR otherwise: MAC payload not MAC-encrypted (MIC-only levels authenticate in the clear).
Upper-layer security (Zigbee NWK frame control 0x0200, Thread MLE) is not read and is said so.
Legacy defect fixed here: the old decoder netted 16 n_ok bits against log2 of the number of bursts (not of the frames
tried, and as if one frame had passed), so a single CRC-16 frame in a capture of a few bursts confirmed.

Sources: IEEE 802.15.4-2020 clause 12 (PHY), 7.2 (MAC frame format: Frame Control bits, PAN ID compression,
7.2.10 FCS), 9.4 (auxiliary security header, security levels); Linux include/net/ieee802154_netdev.h (aux security
header: level 3 bits, key id mode 2 bits); gr-ieee802-15-4 (a210b11) lib/packet_sink.cc - the catalog record
ieee802154_oqpsk_2g4.
"""
from __future__ import annotations

import time

import numpy as np

from ...core.backend import to_host, xp_of
from ...core.dsp import fsk_rows as fr
from ...core.fec.crc import crc16_kermit
from ...core.types import DemodResult, Payload
from ...stage2_verify.waveforms import ieee802154_oqpsk as s2
from ..base import Demodulator, usable_handoff

WAVEFORM_ID = s2.WAVEFORM_ID

# moved to stage 2 (the verifier builds its template from them); re-exported for the encoders and the scenes
ZB_CHIP_RATE = s2.ZB_CHIP_RATE
ZB_FS = s2.ZB_FS
ZB_C0 = s2.ZB_C0
zigbee_chip_table = s2.zigbee_chip_table
ZB_CHIPS = s2.ZB_CHIPS
oqpsk_chips_waveform = s2.oqpsk_chips_waveform
_zb_diff_chips = s2._zb_diff_chips
_zb_diff_table = s2._zb_diff_table
zb_diff_table = s2.zb_diff_table
ZB_DIFF = s2.ZB_DIFF_TABLE

FRAME_TYPES = {0: "beacon", 1: "data", 2: "ack", 3: "cmd", 4: "reserved", 5: "multipurpose", 6: "fragment", 7: "extended"}
SEC_LEVELS = {0: "none", 1: "MIC-32", 2: "MIC-64", 3: "MIC-128", 4: "ENC", 5: "ENC-MIC-32", 6: "ENC-MIC-64", 7: "ENC-MIC-128"}
KEY_ID_LEN = {0: 0, 1: 1, 2: 5, 3: 9}
MAX_SYMBOLS = 2 + 2 * 127
FCS_TRIES = 1                      # FCS hypotheses per located frame (the joint form's m): its hit's phase and polarity


def _zb_symbols_from_diff(dc: np.ndarray, start: int, n_sym: int) -> tuple[np.ndarray, np.ndarray]:
    """Nearest-symbol decisions (ignoring the first chip of every symbol, which depends on the previous symbol)."""
    T = zb_diff_table()
    seg = dc[start: start + 32 * n_sym]
    n = len(seg) // 32
    if n == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    S = seg[: 32 * n].reshape(n, 32)
    e = (S[:, None, 1:] != T[None, :, 1:]).sum(axis=2)
    return np.argmin(e, axis=1).astype(np.int64), e.min(axis=1).astype(np.int64)


def _pan_presence(fcf: int) -> tuple[bool, bool]:
    """(destination PAN present, source PAN present) from the Frame Control (802.15.4-2020 7.2.2.6 / table 7-2)."""
    dam, sam, comp, ver = (fcf >> 10) & 3, (fcf >> 14) & 3, (fcf >> 6) & 1, (fcf >> 12) & 3
    if ver < 2:
        return dam != 0, sam != 0 and not comp
    if dam == 0 and sam == 0:
        return bool(comp), False
    if dam and not sam:
        return not comp, False
    if sam and not dam:
        return False, not comp
    if dam == 3 and sam == 3:
        return not comp, False
    return True, not comp


def parse_mac(psdu: bytes) -> dict:
    """MAC header fields of a passing PSDU: type, sequence, PAN, addresses, and the security state."""
    fcf = int.from_bytes(psdu[:2], "little")
    ftype = fcf & 7
    fr: dict = {"len": len(psdu), "type": FRAME_TYPES.get(ftype, str(ftype)), "version": (fcf >> 12) & 3}
    i = 2
    if not ((fcf >> 8) & 1 and fr["version"] == 2):
        fr["seq"] = psdu[2] if len(psdu) > 4 else None
        i = 3
    dam, sam = (fcf >> 10) & 3, (fcf >> 14) & 3
    dpan, span = _pan_presence(fcf)
    body = psdu[:-2]
    try:
        if dpan:
            fr["pan"] = f"{int.from_bytes(body[i: i + 2], 'little'):04X}"
            i += 2
        if dam in (2, 3):
            n = 2 if dam == 2 else 8
            fr["dst"] = body[i: i + n][::-1].hex().upper()
            i += n
        if span:
            fr["src_pan"] = f"{int.from_bytes(body[i: i + 2], 'little'):04X}"
            fr.setdefault("pan", fr["src_pan"])
            i += 2
        if sam in (2, 3):
            n = 2 if sam == 2 else 8
            fr["src"] = body[i: i + n][::-1].hex().upper()
            i += n
    except IndexError:
        pass
    sec = {"enabled": bool((fcf >> 3) & 1)}
    if sec["enabled"]:
        if i < len(body):
            sc = body[i]
            lvl, kim, fcs_supp = sc & 7, (sc >> 3) & 3, (sc >> 5) & 1
            sec.update({"level": lvl, "level_name": SEC_LEVELS[lvl], "key_id_mode": kim})
            j = i + 1
            if not fcs_supp and j + 4 <= len(body):
                sec["frame_counter"] = int.from_bytes(body[j: j + 4], "little")
                j += 4
            kl = KEY_ID_LEN[kim]
            if kl and j + kl <= len(body):
                sec["key_index"] = body[j + kl - 1]
                if kl > 1:
                    sec["key_source"] = body[j: j + kl - 1][::-1].hex().upper()
        else:
            sec["level"] = None                                   # header cut short: the level was not read
    fr["security"] = sec
    return fr


def _gather_chips(chips, hits: list[dict]) -> np.ndarray:
    """(n_hits, 32 x MAX_SYMBOLS) differential chips after each preamble + SFD (polarity applied), 2 past the end."""
    xp = xp_of(chips)
    if not hits:
        return np.zeros((0, 32 * MAX_SYMBOLS), dtype=np.uint8)
    P, n = chips.shape
    rows = xp.asarray(np.array([h["row"] for h in hits], dtype=np.int64))
    st = xp.asarray(np.array([h["chip"] + s2.PHR_OFFSET for h in hits], dtype=np.int64))
    idx = st[:, None] + xp.arange(32 * MAX_SYMBOLS)[None, :]
    v = chips[rows[:, None], xp.clip(idx, 0, n - 1)].astype(xp.uint8)
    inv = xp.asarray(np.array([h["inverted"] for h in hits], dtype=bool))
    v = xp.where(inv[:, None], 1 - v, v)
    v = xp.where(idx < n, v, 2)
    return to_host(v).astype(np.uint8)


def _psdu_of_chips(row: np.ndarray) -> tuple[bytes, np.ndarray] | None:
    """(PSDU, chip errors per symbol) of one frame from its chips (_gather_chips), None when its PHR or PSDU is cut short,
    its length is below 5 or its FCS fails (an all-zero PSDU never passes)."""
    hdr, _ = _zb_symbols_from_diff(row, 0, 2)
    if len(hdr) < 2 or (row[:64] == 2).any():
        return None
    length = int(hdr[0] | (hdr[1] << 4)) & 0x7F
    if length < 5 or (row[64: 64 + 64 * length] == 2).any():
        return None
    body, errs = _zb_symbols_from_diff(row, 64, 2 * length)
    psdu = bytes(int(body[2 * i] | (body[2 * i + 1] << 4)) for i in range(length))
    if not any(psdu) or crc16_kermit(psdu[:-2]) != int.from_bytes(psdu[-2:], "little"):
        return None
    return psdu, errs


def _psdus_rows(W, nc, P: int, hits: list[tuple[int, dict]]) -> list:
    """_psdu_of_chips of every (row, hit) of a device batch from its packed chips W (rows x phases, words): the symbol
    decisions in one kernel, length and FCS in another, one transfer of the decisions of the frames."""
    import cupy as cp
    H = len(hits)
    row = np.array([i for i, _ in hits], dtype=np.int64)
    t = fr._i64(row * P + [h["row"] for _, h in hits], [h["chip"] + s2.PHR_OFFSET for _, h in hits], nc[row], [int(h["inverted"]) for _, h in hits])
    table = fr.device_const(("zb table",), lambda: fr._pack_host(ZB_DIFF)[:, 0], 128)
    sym = cp.empty((H, MAX_SYMBOLS), dtype=cp.uint16)
    fr.kernel("zb_symbols", "raw uint32 W, raw uint32 tab, raw int64 t, int64 H, int64 M, int64 Wd", "uint16 s", """
        long long h = i / M, c = t[H + h] + 32 * (i - h * M);
        s = 0xffff;                                       /* a symbol past the record */
        if (c + 32 <= t[2 * H + h]) {
            const long long w = t[h] * Wd + (c >> 5);
            const int sh = (int)(c & 31);
            unsigned int x = W[w] >> sh;
            if (sh) x |= W[w + 1] << (32 - sh);
            if (t[3 * H + h]) x = ~x;
            int best = 99, at = 0;                        /* the first chip depends on the symbol before: not compared */
            for (int k = 0; k < 16; ++k) { const int e = __popc((x ^ tab[k]) & 0xfffffffeu); if (e < best) { best = e; at = k; } }
            s = (unsigned short)(at | best << 4);
        }""")(W, table, t, H, MAX_SYMBOLS, int(W.shape[1]), sym)
    ok = cp.empty(H, dtype=cp.int32)
    fr.kernel("zb_fcs", "raw uint16 s, int64 M", "int32 n", """
        const long long b = i * M;
        n = 0;
        if (s[b] != 0xffff && s[b + 1] != 0xffff) {
            const int len = ((s[b] & 15) | (s[b + 1] & 15) << 4) & 0x7f;
            unsigned int crc = 0, any = 0;
            bool full = len >= 5;
            for (int j = 0; j < len && full; ++j) {
                const unsigned int a = s[b + 2 + 2 * j], c = s[b + 3 + 2 * j];
                if (a == 0xffff || c == 0xffff) { full = false; break; }
                const unsigned int v = (a & 15) | (c & 15) << 4;
                any |= v;
                crc ^= v;                                 /* CRC-16/KERMIT over the PSDU and its FCS: 0 when it holds */
                for (int k = 0; k < 8; ++k) crc = crc & 1 ? (crc >> 1) ^ 0x8408u : crc >> 1;
            }
            if (full && any && crc == 0) n = len;
        }""")(sym, MAX_SYMBOLS, ok)
    sym, ok = fr.fetch(sym, ok)
    out: list = [None] * H
    for h in np.flatnonzero(ok):
        q = sym[h, 2: 2 + 2 * int(ok[h])]
        out[h] = (((q[0::2] & 15) | (q[1::2] & 15) << 4).astype(np.uint8).tobytes(), (q >> 4).astype(np.int64))
    return out


def decode_zigbee(y, fs: float, handoff: dict | None = None, fc: float = 0.0, psdus: list | None = None) -> DemodResult:
    """802.15.4 frames: from the verifier's preamble + SFD hits (handoff) or a fresh stage-2 search. Every frame whose
    FCS passes is one event (16 bits with its hit's sync term, its PPDU, its carrier at fc + the measured offset). `psdus`:
    _psdu_of_chips of every hit when they were decoded for every row of a call together (demod_rows)."""
    t0 = time.time()
    d = DemodResult(WAVEFORM_ID)
    if handoff is not None and "_front_end" in handoff:
        fe, hits = handoff["_front_end"], handoff.get("hits", [])
        n_win = int(handoff["windows"]) if "windows" in handoff else s2.search_windows(fe)
    else:
        fe = s2.front_end(y, fs)
        hits, n_win = s2.search(fe)
    if psdus is None:
        psdus = [_psdu_of_chips(row) for row in _gather_chips(s2.diff_chips(fe.y), hits)]
    frames, n_ok = [], 0
    passed, spans, idents = [], [], []
    for h, got in zip(hits, psdus):
        d.n_tried += 1
        if got is None:
            continue
        psdu, errs = got
        n_ok += 1
        fr = parse_mac(psdu)
        fr["chip_err_mean"] = round(float(np.mean(errs)), 2)
        fr["t_s"] = round(h["sample"] / fe.fs, 6)
        frames.append(fr)
        passed.append(h)
        spans.append(32 * (12 + 2 * len(psdu)))
        idents.append({"pans": [fr["pan"]]} if fr.get("pan") else {})
    d.n_ok = n_ok
    d.events = s2.hit_events(fe, passed, fc, kind="frame", log10_p=s2.HIT_LOG10_P, bits=16.0, spans=spans, identities=idents)
    for e in d.events:
        e.stats["check_tries"] = FCS_TRIES
    d.search = {"tried": d.n_tried, "windows": max(int(n_win), 1)}
    # the joint form: sum (16 + 62.5) - log2 C(N, n_ok), ok with one frame: the band and a track's own frames alike
    d.integrity_bits, ok, d.weak = DEMODULATOR.check_events(d.events, d.search)
    pans = sorted({fr["pan"] for fr in frames if fr.get("pan")})
    secured = [fr for fr in frames if fr["security"]["enabled"]]
    levels = sorted({fr["security"].get("level") for fr in secured if fr["security"].get("level") is not None})
    d.fields = {"carrier_offset_hz": round(fe.f_off), "bursts": int(len(fe.start)), "frames": frames[:12], "pans": pans,
                "frames_secured": len(secured), "security_levels": [SEC_LEVELS[v] for v in levels]}
    if ok:
        d.ok = True
        kinds = {}
        for fr in frames:
            kinds[fr["type"]] = kinds.get(fr["type"], 0) + 1
        enc = [v for v in levels if v >= 4]
        if enc:
            d.payload = Payload.ENCRYPTED
            kim = sorted({fr["security"].get("key_id_mode") for fr in secured if fr["security"].get("level") in enc})
            d.encryption = (f"MAC Security Enabled with level {', '.join(f'{v} ({SEC_LEVELS[v]})' for v in enc)}, key id mode "
                            f"{', '.join(str(k) for k in kim)} on {len(secured)} of {n_ok} frames")
        else:
            d.payload = Payload.CLEAR
            d.encryption = ((f"MAC security level {', '.join(f'{v} ({SEC_LEVELS[v]})' for v in levels)} on {len(secured)} of "
                             f"{n_ok} frames: authenticated, not encrypted") if secured else
                            f"MAC Security Enabled = 0 on all {n_ok} frames (upper-layer security, e.g. Zigbee NWK, not read)")
        d.depth = "D4"
        d.variant = "O-QPSK 2.4 GHz"
        d.evidence = (f"{n_ok} 802.15.4 frame(s) pass the FCS of {d.n_tried} tried ("
                      + ", ".join(f"{k} x{v}" for k, v in kinds.items()) + ")" + (f", PAN {', '.join(pans[:2])}" if pans else "")
                      + f"; {d.payload.value}; {d.integrity_bits:.0f} integrity bits")
    else:
        d.depth = "D1" if hits else ""
        d.evidence = f"{len(hits)} preamble + SFD, no frame passes the FCS" if hits else "no preamble + SFD"
    d.seconds = time.time() - t0
    return d


class Ieee802154Oqpsk(fr.DeviceDemodRows, Demodulator):
    """IEEE 802.15.4 O-QPSK frames at 2.4 GHz (channels 11-26)."""

    waveform_id = WAVEFORM_ID
    name = "IEEE 802.15.4 O-QPSK 2.4 GHz (Zigbee / Thread)"
    bandwidth_hz = s2.VERIFIER.bandwidth_hz
    oversample = s2.VERIFIER.oversample
    centre_rule = s2.VERIFIER.centre_rule
    min_snr_db = 4.0
    integrity = ("FCS (CRC-16/KERMIT) over the PSDU after preamble + SFD, in the joint form: 16 bits per passing frame plus its "
                 "preamble + SFD term (62.5 bits), net of log2 C(N, k) over the verifier's windows")
    open_fields = ("carrier_offset_hz", "bursts", "frames", "pans", "frames_secured", "security_levels")
    encryption = ("MAC Frame Control Security Enabled bit (0x0008) and the auxiliary security header's level (4-7 include "
                  "encryption) and key identifier mode; upper-layer (Zigbee NWK / Thread MLE) security is not read")
    sources = ("IEEE 802.15.4-2020 clauses 7, 9, 12", "gr-ieee802-15-4 lib/packet_sink.cc (a210b11)")
    evidence_form = "events"            # one event per frame whose FCS passes (16 bits); the base check_events
    joint_form = True                   # each frame event carries its hit's sync term (s2.HIT_LOG10_P, FCS_TRIES)

    stage2 = s2.VERIFIER

    def frames_of(self, batch, hs):
        hits = [(h["_row"], x) for h in hs for x in h.get("hits", [])]
        got = _psdus_rows(*batch.memo["chips"], s2.ZB_SPS, hits) if hits else []
        out = []
        for h in hs:
            n = len(h.get("hits", []))
            out.append(got[:n])
            got = got[n:]
        return out

    def decode(self, iq, fs, handoff, fc, data):
        return decode_zigbee(iq, fs, handoff, fc=fc, psdus=data)

    def demod_iq(self, iq, fs, fc, ver=None):
        return self.demod_row(iq, fs, fc, ver)


DEMODULATOR = Ieee802154Oqpsk()
