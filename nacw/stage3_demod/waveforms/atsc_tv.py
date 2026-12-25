"""ATSC 1.0 (8-VSB): equaliser -> 12-way trellis decoder -> de-interleaver -> RS(207,187) -> de-randomiser -> MPEG-2 TS
-> PAT and PSIP (TSID, virtual channels and short names, system time); payload state from transport_scrambling_control.

Stage-3 demodulator (conventions in nacw/stage3_demod/base.py). The verifier (stage2_verify/waveforms/atsc_tv.py)
hands over its front end (pilot-locked, segment-timed symbol stream of the whole window) and the field phase and
parity; without it the stage-2 front end and search run here. Chain (nacw/core/dsp/vsb_eq.py, nacw/core/fec/atsc.py,
nacw/core/fec/rs_batch.py):
  * equaliser: block least squares per field, trained on the field sync and the segment syncs, then decision directed
    with a per-segment carrier phase; every block of the window in one batch;
  * trellis: the 12 interleaved 4-state decoders (post-coder for the precoded X2), all streams in one batch;
  * de-interleaver: the 52-branch byte interleaver as an index map, synchronised to the field (the field sync fixes
    the data-segment count from the field start, which also fixes the trellis-to-byte map and the randomiser);
  * RS(207,187) over GF(256) (t = 10), errors only, every packet of the window in one batch;
  * de-randomiser (reset every field) and the 0x47 sync byte restored;
  * TS: header fields of every packet that passed RS (PID, scrambling control, continuity); sections of PID 0x0000
    (PAT) and 0x1FFB (PSIP base: MGT 0xC7, TVCT 0xC8, STT 0xCD) assembled across packets and checked with their
    CRC-32 (ISO/IEC 13818-1, poly 0x04C11DB7). Layouts: ATSC A/65 as tsduck reads them (tsVCT.cpp, tsSTT.cpp,
    tsMGT.cpp; PID_PSIP = 0x1FFB in tsduck tsTS.h, which settles the catalog's unverified PSIP PID).
Integrity: every packet that RS-decodes with e corrections is worth rs.decode_bits(207, 187, 8, e) bits (160 when
clean, about 26 at e = 10); the sum is taken net of log2 C(packets tried, packets passed); packets with any byte from
outside the window, or whose 207 bytes are all equal (the all-zero codeword), never count. Two passing packets are
needed (`weak` otherwise). PSIP section CRCs are reported, not added (they sit on RS-checked bytes).
Encryption / payload: transport_scrambling_control of every RS-checked packet (00 = clear; anything else on a
programme PID = scrambled, with the PIDs), the TVCT access_controlled flags. Only identities are kept: PAT / PSIP
fields and per-PID packet counts; no programme payload.
"""
from __future__ import annotations

import datetime as _dt
import time

import numpy as np

from ...core.backend import to_host, xp_of
from ...core.dsp import vsb_eq
from ...core.fec import atsc as fec_atsc
from ...core.fec.rs import decode_bits
from ...core.fec.rs_batch import RsBatch
from ...core.types import DemodResult, Payload
from ...stage2_verify.waveforms import atsc_tv as s2
from ..base import Demodulator, integrity_bits, usable_handoff

WAVEFORM_ID = s2.WAVEFORM_ID
PSIP_PID = 0x1FFB
NULL_PID = 0x1FFF
GPS_EPOCH = _dt.datetime(1980, 1, 6, tzinfo=_dt.timezone.utc)
SERVICE_TYPES = {1: "analog", 2: "ATSC digital TV", 3: "ATSC audio", 4: "ATSC data", 5: "ATSC software download",
                 6: "unassociated small screen", 7: "parameterized", 8: "ATSC NRT", 9: "extended parameterized"}
_RS = RsBatch(fec_atsc.RS_POLY, fec_atsc.RS_FCR, fec_atsc.RS_NROOTS)
_RS_BITS = [decode_bits(207, 187, 8, e) for e in range(11)]


# ============================================================================================ chain
def data_segment_numbers(field_phase: int, n_segments: int):
    """(segment indices of the data segments (n,), their data-segment number from the start of the field of the first
    field sync (n,); negative = the field before)."""
    s = np.arange(int(n_segments))
    f0 = int(field_phase)
    is_fs = (s >= f0) & ((s - f0) % 313 == 0)
    d = np.where(s < f0, s - f0, (s - f0 - 1) - (s - f0 - 1) // 313)
    keep = ~is_fs
    return s[keep], d[keep]


def decode_window(fe, field_phase: int, parity0: int, row: int = 0) -> dict:
    """The receive chain on one row of a front end: equalised symbols -> TS packets. Returns a dict with the packets
    that passed RS (host (n, 188) uint8), their corrections, the packet numbers, and the counts."""
    xp = xp_of(fe.symbols)
    S = int(fe.n_segments)
    ys = fe.symbols[row: row + 1]
    eq = vsb_eq.equalize(ys, S, xp.asarray([field_phase]), np.array([parity0]))
    segs, dnum = data_segment_numbers(field_phase, S)
    sym = eq.symbols[:, xp.asarray(segs), 4:]                                         # (1, n, 828)
    val = xp.broadcast_to(eq.valid[:, xp.asarray(segs)][:, :, None], sym.shape)
    by, okb = fec_atsc.trellis_decode(sym, int(dnum[0]), valid=val)
    words, comp, ks = fec_atsc.deinterleave(by, okb, int(dnum[0]))
    words, comp = words[0], comp[0]
    const = (words == words[:, :1]).all(axis=1)
    tried = comp & ~const
    idx = xp.nonzero(tried)[0]
    fixed, nerr = _RS.decode(words[idx], fused=True)          # phase 8F3: one kernel on the device
    ok = (nerr >= 0) & ~(fixed == fixed[:, :1]).all(axis=1)  # a word that is constant but for a few bytes corrects to a constant one (wave 3E: 47 of 5,178 on AIS bursts)
    pk_ok = fixed[ok]
    k_ok = xp.asarray(ks)[idx][ok]
    ts = fec_atsc.derandomize(pk_ok[:, :187][None], to_host(k_ok))[0] if int(ok.sum()) else xp.zeros((0, 188), dtype=xp.uint8)
    mer = to_host(eq.mer_db[0])
    merk = to_host(eq.mer_known_db[0])
    return {"mer_known_db_median": float(np.median(merk[merk > -90])) if (merk > -90).any() else None,
            "ts": to_host(ts), "n_err": to_host(nerr[ok]).astype(int), "packet": to_host(k_ok).astype(int),
            "n_complete": int(to_host(comp.sum())), "n_const": int(to_host((comp & const).sum())), "n_tried": int(idx.size),
            "n_ok": int(to_host(ok.sum())), "n_failed": int(idx.size - int(to_host(ok.sum()))),
            "mer_db_median": float(np.median(mer[np.isfinite(mer) & (mer > -90)])) if (mer > -90).any() else None,
            "eq_blocks": int(eq.n_blocks), "eq_taps": int(eq.n_taps), "n_data_segments": int(len(segs))}


# ============================================================================================ TS / PSIP
def crc32_mpeg_table():
    t = np.zeros(256, dtype=np.uint32)
    for i in range(256):
        c = i << 24
        for _ in range(8):
            c = ((c << 1) ^ 0x04C11DB7) if c & 0x80000000 else (c << 1)
        t[i] = c & 0xFFFFFFFF
    return t


_CRC_T = crc32_mpeg_table()


def crc32_mpeg(data: bytes) -> int:
    c = 0xFFFFFFFF
    for b in data:
        c = ((c << 8) & 0xFFFFFFFF) ^ int(_CRC_T[((c >> 24) ^ b) & 0xFF])
    return c


def ts_headers(ts: np.ndarray) -> dict:
    """Header fields of (n, 188) packets: pid, tei, pusi, scrambling, afc, cc (arrays)."""
    b1, b2, b3 = ts[:, 1].astype(int), ts[:, 2].astype(int), ts[:, 3].astype(int)
    return {"pid": ((b1 & 0x1F) << 8) | b2, "tei": (b1 >> 7) & 1, "pusi": (b1 >> 6) & 1, "scr": (b3 >> 6) & 3,
            "afc": (b3 >> 4) & 3, "cc": b3 & 0xF}


def sections(ts: np.ndarray, packet_no: np.ndarray, pid: int) -> list[bytes]:
    """Complete sections of one PID, assembled in packet order from consecutive packets (a gap in the packet numbers
    or the continuity counter drops the section being assembled)."""
    h = ts_headers(ts)
    sel = np.nonzero(h["pid"] == pid)[0]
    sel = sel[np.argsort(packet_no[sel], kind="stable")]
    out, buf, last_no, last_cc = [], None, None, None
    for i in sel:
        if h["afc"][i] not in (1, 3):
            continue
        p = 4
        if h["afc"][i] == 3:
            p += 1 + int(ts[i, 4])
        if p >= 188:
            continue
        payload = bytes(ts[i, p:188])
        cont = last_no is not None and packet_no[i] > last_no and (last_cc + 1) % 16 == h["cc"][i]
        if h["pusi"][i]:
            ptr = payload[0]
            if buf is not None and cont:
                buf += payload[1: 1 + ptr]
                out += _split_sections(buf)
            buf = payload[1 + ptr:]
        elif buf is not None and cont:
            buf += payload
        else:
            buf = None
        last_no, last_cc = packet_no[i], h["cc"][i]
        if buf is not None:
            done = _split_sections(buf, complete_only=True)
            if done:
                out += done
                used = sum(len(s) for s in done)
                buf = buf[used:]
                if not buf or buf[0] == 0xFF:
                    buf = None
    return out


def _split_sections(buf: bytes, complete_only: bool = False) -> list[bytes]:
    out = []
    i = 0
    while i + 3 <= len(buf) and buf[i] != 0xFF:
        ln = ((buf[i + 1] & 0x0F) << 8) | buf[i + 2]
        if i + 3 + ln > len(buf):
            break
        out.append(bytes(buf[i: i + 3 + ln]))
        i += 3 + ln
    return out


def parse_pat(sec: bytes) -> dict:
    tsid = (sec[3] << 8) | sec[4]
    progs = []
    body = sec[8:-4]
    for j in range(0, len(body) - 3, 4):
        pn = (body[j] << 8) | body[j + 1]
        pid = ((body[j + 2] & 0x1F) << 8) | body[j + 3]
        progs.append((pn, pid))
    return {"tsid": tsid, "programs": progs}


def parse_tvct(sec: bytes) -> dict:
    """A/65 TVCT (tsduck VCT::deserializePayload): TSID, channels (short name UTF-16, major.minor, modulation, TSID,
    program number, access_controlled, hidden, service type, source id)."""
    tsid = (sec[3] << 8) | sec[4]
    p = 8
    n = sec[p + 1]
    p += 2
    chans = []
    for _ in range(n):
        if p + 32 > len(sec) - 4:
            break
        name = "".join(chr((sec[p + 2 * i] << 8) | sec[p + 2 * i + 1]) for i in range(7)).rstrip("\x00").strip()
        v = int.from_bytes(sec[p + 14: p + 18], "big")
        major, minor, mod = (v >> 18) & 0x3FF, (v >> 8) & 0x3FF, v & 0xFF
        ch_tsid = int.from_bytes(sec[p + 22: p + 24], "big")
        prog = int.from_bytes(sec[p + 24: p + 26], "big")
        fl = int.from_bytes(sec[p + 26: p + 28], "big")
        src = int.from_bytes(sec[p + 28: p + 30], "big")
        dl = int.from_bytes(sec[p + 30: p + 32], "big") & 0x3FF
        chans.append({"short_name": "".join(c if c.isprintable() else "?" for c in name), "major": major, "minor": minor,
                      "modulation_mode": mod, "channel_tsid": ch_tsid, "program_number": prog,
                      "access_controlled": bool((fl >> 13) & 1), "hidden": bool((fl >> 12) & 1),
                      "service_type": fl & 0x3F, "service": SERVICE_TYPES.get(fl & 0x3F, "reserved"), "source_id": src})
        p += 32 + dl
    return {"tsid": tsid, "channels": chans}


def parse_stt(sec: bytes) -> dict:
    t = int.from_bytes(sec[9:13], "big")
    off = sec[13]
    utc = GPS_EPOCH + _dt.timedelta(seconds=t - off)
    return {"gps_seconds": t, "gps_utc_offset": off, "utc": utc.isoformat().replace("+00:00", "Z")}


def read_psip(ts: np.ndarray, packet_no: np.ndarray) -> dict:
    out = {"sections_crc_ok": 0, "sections_crc_bad": 0, "tables": {}}
    pat, tvct, stt = None, None, None
    for pid in (0x0000, PSIP_PID):
        for sec in sections(ts, packet_no, pid):
            if len(sec) < 12 or crc32_mpeg(sec) != 0:
                out["sections_crc_bad"] += 1
                continue
            out["sections_crc_ok"] += 1
            tid = sec[0]
            out["tables"][f"0x{tid:02X}"] = out["tables"].get(f"0x{tid:02X}", 0) + 1
            if pid == 0 and tid == 0x00 and pat is None:
                pat = parse_pat(sec)
            elif pid == PSIP_PID and tid == 0xC8 and tvct is None:
                tvct = parse_tvct(sec)
            elif pid == PSIP_PID and tid == 0xCD and stt is None:
                stt = parse_stt(sec)
    out["pat"], out["tvct"], out["stt"] = pat, tvct, stt
    return out


# ============================================================================================ demodulator
def packet_events(fe, fs: float, fc: float, phase: int, packets, n_err, row: int = 0, clock=None) -> list:
    """One Event per TS packet that passed RS(207,187) (phase 5F): the data segments it was interleaved over (packet k
    of a field count: data segments k .. k + 52 from that field start, A/53 52-way byte interleaver), the 6 MHz channel,
    bits = rs.decode_bits for its corrections. `clock`: the row's (segment start, clock ppm) when known (the verifier's
    handoff), else read from the front end once (phase 8F3: never per packet)."""
    def seg(d: int) -> int:
        return int(phase) + (d // 312) * 313 + 1 + d % 312
    t_seg = vsb_seg_s()
    tt = s2.segment_clock(fe, row, *(clock if clock is not None else (None, None)))
    out = []
    for k, e in zip(packets, n_err):
        a = tt(seg(int(k)), fs)
        b = tt(seg(int(k) + 52), fs) + t_seg
        out.append(s2.span_event(a, b, fc, s2.CHANNEL_HZ, "TS packet", bits=float(_RS_BITS[int(e)])))
    return out


def vsb_seg_s() -> float:
    from ...core.dsp import vsb
    return vsb.SEGMENT_SYMBOLS / vsb.SYMBOL_RATE


def demod_front_end(fe, handoff: dict | None, row: int = 0, fs: float | None = None, fc: float = 0.0) -> DemodResult:
    t0 = time.time()
    d = DemodResult(WAVEFORM_ID)
    if handoff is None or "field_phase" not in handoff:
        r = s2.search(fe)[row]
        if r["compared"] == 0:
            d.evidence = "no field sync in the window"
            return d
        phase, par0 = r["field_phase"], r["parity0"]
    else:
        phase, par0 = int(handoff["field_phase"]), int(handoff["parity0"])
    clock = handoff.get("_seg_clock") if handoff is not None else None
    w = decode_window(fe, phase, par0, row)
    n_ok, n_tried = w["n_ok"], w["n_tried"]
    bits = float(sum(_RS_BITS[int(e)] for e in w["n_err"]))
    d.n_ok, d.n_tried = n_ok, max(n_tried, 1)
    d.integrity_bits = integrity_bits(bits, d.n_tried, n_ok) if n_ok else 0.0
    d.events = packet_events(fe, fs or 2 * s2.vsb.SYMBOL_RATE, fc, phase, w["packet"], w["n_err"], row, clock)
    d.search = {"tried": d.n_tried}
    f = {"packets_complete": w["n_complete"], "packets_tried": n_tried, "packets_rs_ok": n_ok, "packets_rs_failed": w["n_failed"],
         "packets_corrected": int((w["n_err"] > 0).sum()), "bytes_corrected": int(w["n_err"].sum()),
         "constant_words": w["n_const"], "mer_equalised_db": (round(w["mer_known_db_median"], 1) if w["mer_known_db_median"] is not None else None),
         "mer_decision_db": (round(w["mer_db_median"], 1) if w["mer_db_median"] is not None else None),
         "eq_blocks": w["eq_blocks"], "eq_taps": w["eq_taps"], "field_phase": phase, "parity0": par0}
    d.fields = f
    if n_ok == 0:
        d.depth = "D1"
        d.evidence = (f"equalised MER {f['mer_equalised_db']} dB on the known sync symbols, 0 of {n_tried} RS(207,187) "
                      f"packets decode")
        d.seconds = time.time() - t0
        return d
    ts = w["ts"]
    h = ts_headers(ts)
    pids, cnt = np.unique(h["pid"], return_counts=True)
    f["pids"] = {f"0x{int(p):04X}": int(c) for p, c in zip(pids, cnt)}
    f["transport_error_flags"] = int(h["tei"].sum())
    prog = (h["pid"] != NULL_PID) & (h["pid"] != 0) & (h["pid"] != PSIP_PID)
    scr = prog & (h["scr"] != 0)
    ps = read_psip(ts, w["packet"])
    f.update({"psip_sections_crc_ok": ps["sections_crc_ok"], "psip_sections_crc_bad": ps["sections_crc_bad"],
              "tables": ps["tables"]})
    if ps["pat"] is not None:
        f["tsid"] = ps["pat"]["tsid"]
        f["pat_programs"] = [{"program": p, "pmt_pid": f"0x{q:04X}"} for p, q in ps["pat"]["programs"]]
    if ps["tvct"] is not None:
        f.setdefault("tsid", ps["tvct"]["tsid"])
        f["tvct_tsid"] = ps["tvct"]["tsid"]
        f["virtual_channels"] = ps["tvct"]["channels"]
    if ps["stt"] is not None:
        f["system_time_utc"] = ps["stt"]["utc"]
        f["gps_utc_offset_s"] = ps["stt"]["gps_utc_offset"]
    ac = [c for c in f.get("virtual_channels", []) if c["access_controlled"]]
    d.ok = True
    d.weak = n_ok < 2
    d.depth = "D4"
    if int(scr.sum()):
        d.payload = Payload.SCRAMBLED
        sp = sorted({int(p) for p in h["pid"][scr]})
        d.encryption = (f"transport_scrambling_control != 00 on {int(scr.sum())} of {int(prog.sum())} programme packets "
                        f"(PIDs {', '.join(f'0x{p:04X}' for p in sp[:8])})")
    else:
        d.payload = Payload.CLEAR
        d.encryption = (f"clear: transport_scrambling_control 00 on all {int(prog.sum())} programme packets"
                        + (f"; TVCT marks {len(ac)} channel(s) access-controlled" if ac else ""))
    names = ", ".join(f"{c['major']}.{c['minor']} {c['short_name']}" for c in f.get("virtual_channels", [])[:6])
    d.evidence = (f"{n_ok}/{n_tried} RS(207,187) packets ({f['packets_corrected']} corrected, {f['bytes_corrected']} bytes), "
                  f"MER {f['mer_equalised_db']} dB" + (f", TSID 0x{f['tsid']:04X}" if "tsid" in f else "")
                  + (f", {names}" if names else "") + (" (one packet: not confirmed)" if d.weak else ""))
    d.variant = "8vsb"
    d.seconds = time.time() - t0
    return d


class AtscTv(Demodulator):
    """ATSC 1.0 8-VSB: RS(207,187) packets, PAT / PSIP identities, scrambling state."""

    waveform_id = WAVEFORM_ID
    name = "ATSC 1.0 television (8-VSB, RS / TS / PSIP)"
    bandwidth_hz = s2.VERIFIER.bandwidth_hz
    oversample = s2.VERIFIER.oversample
    centre_rule = s2.VERIFIER.centre_rule
    min_snr_db = -10.0
    cost = 60.0
    integrity = ("RS(207,187) over GF(256) per TS packet: 160 bits clean, rs.decode_bits(207, 187, 8, e) after e corrections, "
                 "net of log2 C(packets tried, passed); constant words and packets reaching outside the window excluded; "
                 "two packets needed")
    open_fields = ("tsid", "tvct_tsid", "virtual_channels", "system_time_utc", "gps_utc_offset_s", "pat_programs", "pids",
                   "tables", "psip_sections_crc_ok", "packets_rs_ok", "packets_corrected", "bytes_corrected",
                   "mer_equalised_db", "mer_decision_db", "transport_error_flags")
    encryption = "transport_scrambling_control of every RS-checked TS packet (00 = clear) and the TVCT access_controlled flag"
    sources = ("ATSC A/53 Part 2 via GNU Radio gr-dtv (trellis, interleaver, RS, randomiser)", "ATSC A/65 via tsduck (VCT, STT, MGT)",
               "ISO/IEC 13818-1 (TS, PAT, CRC-32)")

    evidence_form = "events"            # one event per RS-checked TS packet (its decode bits); two needed to confirm
    all_channels = True                 # every station a merged verification found is decoded on its own channel

    def centres(self, em, ver=None):
        ch = self.verified_channels(ver)
        return ch if ch is not None else s2.VERIFIER.centres(em)

    def channel_summary(self, r):
        return {k: r.fields.get(k) for k in ("mer_equalised_db", "mer_decision_db")}

    def check_events(self, events, search):
        """The integrity form over these packets net of the packets tried in the window; one packet alone is weak."""
        bits, ok, _ = super().check_events(events, search)
        return bits, ok, len(events) < 2

    def demod_iq(self, iq, fs, fc, ver=None):
        h = usable_handoff(ver, fc, fs)
        fe = h.get("_front_end") if h is not None else None
        if fe is None:
            fe = s2.front_end(iq, fs)
            h = None
        return demod_front_end(fe, h, row=int(h.get("_fe_row", 0)) if h is not None else 0, fs=fs, fc=fc)   # phase 8P: a batched front end's row


DEMODULATOR = AtscTv()
