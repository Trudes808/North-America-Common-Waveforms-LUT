"""ATSC 3.0 television: L1-Basic (32-bit check) behind the bootstrap, then L1-Detail (its own 32-bit check).

Stage-3 demodulator (conventions in nacw/stage3_demod/base.py). The verifier hands over its bootstraps; without them the same search runs here. For every
bootstrap, in one batch over the rows and frames of a call (nacw/core/atsc3/preamble.py): the first preamble symbol, channel from its pilots, frequency
de-interleaver, soft bits, 16200-bit LDPC code of rate 3/15, check. When no frame of a station passes by itself, L1-Basic is decoded from all of them together.

Integrity: the CRC-32 alone, 32 bits for each block that passes, net of log2 C(words given to the decoder, words passed). BCH parity and LDPC parity checks are
reported and count nothing: a decoder can turn noise into a code word. A block of equal bits is refused whatever its check says.
Fields: versions, frame timing, transform, guard interval and pilots of preamble and subframes, coding of every PLP, the flags, the broadcast stream id and the
station's clock. It stops there: no PLP is decoded, so no service list, no programme.
Encryption: L1 is always in the clear; protection of a service is signalled above the physical layer and is not read.
"""
from __future__ import annotations

import datetime as _dt
import time

import numpy as np

from ...core.atsc3 import bootstrap as boot, l1, preamble as pre
from ...core.atsc3.tables import FFTS, FS, GUARDS
from ...core.backend import xp_of
from ...core.events import span_event
from ...core.types import DemodResult, Payload
from ...stage2_verify.waveforms import atsc3_tv as s2
from ..base import Demodulator, integrity_from, usable_handoff

WAVEFORM_ID = s2.WAVEFORM_ID
MAX_FRAMES = 12                       # frames of a station that are decoded
DETAIL_FRAMES = 2                     # frames L1-Detail is tried on
TAI_EPOCH = _dt.datetime(1970, 1, 1, tzinfo=_dt.timezone.utc)
TAI_UTC_S = 37                        # since 2017


def stations(marks: list, span_s: float) -> dict | None:
    """One station of a cut from its bootstraps [(t s, cfo Hz, preamble structure, log10 p)]: {"ps", "cfo", "frames" [(t, index)], "period"}. With two or more on one
    grid, the times come from the grid and its missing places inside the cut are filled in."""
    if not marks:
        return None
    marks = sorted(marks)
    ps = min(marks, key=lambda m: m[3])[2]
    marks = [m for m in marks if m[2] == ps]
    cfo = float(np.median([m[1] for m in marks]))
    t = np.array([m[0] for m in marks])
    p = boot.period_of([boot.Bootstrap(m[0], m[1], (), (), m[3], 0.0) for m in marks])
    if p is None or not p["on_grid"]:
        return {"ps": ps, "cfo": cfo, "frames": [(float(v), k) for k, v in enumerate(t)], "period": None}
    T, k = p["period_s"], np.array(p["index"])
    t0 = float(np.mean(t - T * k))
    lo, hi = int(np.ceil(-t0 / T)), int((span_s - t0) / T)
    return {"ps": ps, "cfo": cfo, "frames": [(t0 + T * i, i) for i in range(lo, hi + 1)][:MAX_FRAMES], "period": T}


def expected_samples(basic: dict, detail: dict | None, st: dict) -> int | None:
    """Samples at 6.912 MSps of a frame with these fields: bootstrap, preamble, every subframe (symbol-aligned frames)."""
    subs = detail["subframes"] if detail else [basic["first_subframe"]] if basic["num_subframes"] == 0 else None
    if subs is None or basic["frame_length_mode"] != 1:
        return None
    n = 13824 + (basic["preamble_num_symbols"] + 1) * (FFTS[st["fft"]] + GUARDS[st["guard"] - 1]) + basic["additional_samples"]
    for s in subs:
        if s.get("multiplex"):
            continue
        n += (s["num_ofdm_symbols"] + 1) * (FFTS[s["fft_size"]] + GUARDS[s["guard_interval"] - 1])
    return n


def fields_of(basic: dict, detail: dict | None, sta: dict, st: dict) -> dict:
    f = {"preamble": st["text"], "l1_version": basic["version"], "lls_flag": bool(basic["lls_flag"]), "return_channel": bool(basic["return_channel_flag"]),
         "papr_reduction": ("none", "tone reservation", "ACE", "tone reservation and ACE")[basic["papr_reduction"]],
         "frame_mode": "symbol-aligned" if basic["frame_length_mode"] else "time-aligned", "preamble_symbols": basic["preamble_num_symbols"] + 1,
         "subframes": basic["num_subframes"] + 1, "l1_detail_mode": basic["detail_fec_type"] + 1, "l1_detail_bytes": basic["detail_size_bytes"],
         "first_subframe": l1.subframe_text(basic["first_subframe"])}
    if basic["frame_length_mode"]:
        f["time_offset_samples"] = basic["time_offset"]
    else:
        f["frame_ms_signalled"] = 5 * basic["frame_length"]
    if sta["period"]:
        f["frame_ms"] = round(sta["period"] * 1e3, 4)
    n = expected_samples(basic, detail, st)
    if n is not None:
        f["frame_ms_from_fields"] = round(n / FS * 1e3, 4)
        if sta["period"]:
            f["frame_length_fits"] = bool(abs(sta["period"] * FS - n) < 8)
    if detail:
        f["subframe_list"] = [dict(l1.subframe_text(s), plps=[l1.plp_text(p) for p in s["plps"]]) for s in detail["subframes"]]
        f["plps"] = sum(len(s["plps"]) for s in detail["subframes"])
        if "bsid" in detail:
            f["bsid"] = detail["bsid"]
        if "time_s" in detail:
            t = TAI_EPOCH + _dt.timedelta(seconds=detail["time_s"] - TAI_UTC_S, milliseconds=detail["time_ms"])
            f["system_time_utc"] = t.isoformat(timespec="milliseconds").replace("+00:00", "Z")
    return f


def decode(x, fs: float, stas: list) -> list[dict]:
    """L1 of every row of (B, N) with its station (or None): {"tried", "blocks": [(t, kind, bits)], "basic", "detail", "frames", "snr_db", "combined"}."""
    xp = xp_of(x)
    out = [{"tried": 0, "blocks": [], "basic": None, "detail": None, "frames": 0, "snr_db": None, "combined": 0, "why": ""} for _ in stas]
    groups: dict = {}
    for b, s in enumerate(stas):
        if s is not None and pre.structure(s["ps"]):
            groups.setdefault(s["ps"], []).append(b)
        elif s is not None:
            out[b]["why"] = "a preamble structure the standard does not define"
    for ps, rows in groups.items():
        st = pre.structure(ps)
        frames = [(b, t, stas[b]["cfo"]) for b in rows for t, _ in stas[b]["frames"]]
        index = [i for b in rows for _, i in stas[b]["frames"]]
        c, kept = pre.symbols(x, fs, frames, st)
        if c is None:
            continue
        frames, index = [f for f, k in zip(frames, kept) if k], np.array([i for i, k in zip(index, kept) if k])
        who = np.array([f[0] for f in frames])
        H, nv = pre.channel(c, st, share=who)
        e, v = pre.cells(c, H, nv, st)
        w, _ = pre.basic_words(e, v, st)
        got = l1.decode_words(w, False, st["mode"], l1.BASIC_BITS)
        from ...core.backend import to_host
        snr = to_host(10 * xp.log10((xp.abs(H) ** 2).mean(axis=1) / xp.median(nv, axis=1)))
        for b in rows:
            r, own = out[b], np.nonzero(who == b)[0]
            if not len(own):
                continue
            r["frames"], r["tried"], r["snr_db"] = len(own), len(own), float(np.median(snr[own]))
            r["bch"], good = int(got["bch"][own].sum()), []
            for i in own:
                f = l1.parse_basic(got["bits"][i]) if got["crc"][i] else None
                if f is not None and l1.plausible(f):
                    good.append((i, f))
                    r["blocks"].append((frames[i][1], "L1-Basic", 32.0))
            if not good and len(own) > 1 and stas[b]["period"]:
                q = pre.combine(w[xp.asarray(own)], index[own], stas[b]["period"], st["mode"])
                r["tried"] += q["tried"]
                f = l1.parse_basic(q["bits"]) if q["ok"] else None
                if f is not None and l1.plausible(f):
                    good.append((own[0], f))
                    r["combined"] = len(own)
                    r["blocks"].append((frames[own[0]][1], "L1-Basic", 32.0))
            if not good:
                continue
            r["basic"] = good[0][1]
            for i, f in good[:DETAIL_FRAMES]:
                d = pre.detail(x, fs, frames[i], st, f, (e[i], v[i]))
                if "cells" not in d:
                    r["why"] = d["why"]
                    break
                r["tried"] += 1
                if d["ok"]:
                    try:
                        r["detail"] = l1.parse_detail(d["bits"], f)
                    except ValueError as ex:
                        r["why"] = f"L1-Detail: {ex}"
                    r["blocks"].append((frames[i][1], "L1-Detail", 32.0))
                    r["basic"] = f
                    break
    return out


class Atsc3Tv(Demodulator):
    """ATSC 3.0: L1-Basic and L1-Detail."""

    waveform_id = WAVEFORM_ID
    name = "ATSC 3.0 television (L1-Basic, L1-Detail)"
    bandwidth_hz = s2.VERIFIER.bandwidth_hz
    oversample = s2.VERIFIER.oversample
    centre_rule = s2.VERIFIER.centre_rule
    min_snr_db = -20.0
    min_duration_s = s2.MIN_WINDOW_S
    occupied_hz = s2.CHANNEL_HZ
    cost = 20.0
    integrity = ("CRC-32 of L1-Basic (168 bits) in each frame, or once over all frames together, and of L1-Detail; net of log2 C(words decoded, passed); BCH and LDPC "
                 "parity not counted, blocks of equal bits refused")
    open_fields = ("preamble", "l1_version", "lls_flag", "frame_mode", "frame_ms", "frame_ms_from_fields", "preamble_symbols", "subframes", "first_subframe", "subframe_list",
                   "plps", "bsid", "system_time_utc", "papr_reduction", "return_channel", "l1_detail_mode")
    encryption = "not read: L1 is always clear, protection of a service is signalled above the physical layer"
    sources = ("ATSC A/322 via gr-atsc3", "US 10,554,222, 11,239,861 (L1 coding)")
    evidence_form = "events"
    all_channels = True
    rows_native = True
    max_rows = 16
    row_bytes_factor = 12.0

    def centres(self, em, ver=None):
        ch = self.verified_channels(ver)
        return ch if ch is not None else s2.VERIFIER.centres(em)

    def channel_summary(self, r):
        return {k: r.fields.get(k) for k in ("bsid", "frame_ms", "preamble", "snr_db")}

    def check_events(self, events, search):
        return integrity_from([e.bits for e in events], search.get("tried", len(events))), len(events) > 0, False

    def demod_rows(self, X, fs, rows):
        out = [None] * len(rows)
        groups: dict = {}
        nmax = int(s2.MAX_WINDOW_S * fs)
        for i, row in enumerate(rows):
            groups.setdefault(min(int(row.n_valid or len(X[i])), nmax), []).append(i)
        for n, ids in groups.items():
            xp = xp_of(X[ids[0]])
            for i, r in zip(ids, self._decode(xp.stack([X[i][:n] for i in ids]), fs, [rows[i].fc for i in ids], [rows[i].ver for i in ids])):
                out[i] = r
        return out

    def demod_iq(self, iq, fs, fc, ver=None):
        return self._decode(iq[None, : int(s2.MAX_WINDOW_S * fs)], fs, [fc], [ver])[0]

    def _decode(self, x, fs, fcs, vers):
        t0 = time.time()
        marks = []
        for b, (fc, ver) in enumerate(zip(fcs, vers)):
            h = usable_handoff(ver, fc, fs)
            if h is not None and "bootstraps" in h:
                marks.append(list(h["bootstraps"]))
            else:
                r = s2.search(x[b: b + 1], fs)[0]
                marks.append([(u.t, u.cfo_hz, u.fields["preamble_structure"], u.log10_p) for u in r["found"]])
        stas = [stations(m, x.shape[1] / fs) for m in marks]
        res = decode(x, fs, stas)
        out = [self._result(r, s, fc) for r, s, fc in zip(res, stas, fcs)]
        for d in out:
            d.seconds = (time.time() - t0) / len(out)
        return out

    def _result(self, r, sta, fc):
        d = DemodResult(WAVEFORM_ID)
        if sta is None:
            d.evidence = "no bootstrap in the cut: nothing to decode"
            return d
        st = pre.structure(sta["ps"])
        d.n_tried, d.n_ok, d.search = r["tried"], len(r["blocks"]), {"tried": r["tried"]}
        d.fields = {"frames": r["frames"], "words_tried": r["tried"], "snr_db": None if r["snr_db"] is None else round(r["snr_db"], 1)}
        if st:
            d.fields["preamble"] = st["text"]
            sym = (FFTS[st["fft"]] + GUARDS[st["guard"] - 1]) / FS
        if not r["blocks"]:
            d.depth = "D1"
            d.evidence = r["why"] or (f"{r['frames']} preamble(s) at {d.fields['snr_db']} dB, no L1-Basic passes its check" if r["frames"] else "no whole preamble behind a bootstrap in the cut")
            return d
        d.events = [span_event(t, t + boot.LENGTH_S + sym, fc, s2.CHANNEL_HZ, kind, bits=bits) for t, kind, bits in r["blocks"]]
        d.integrity_bits, d.ok, d.weak = self.check_events(d.events, d.search)
        d.fields.update(fields_of(r["basic"], r["detail"], sta, st))
        d.fields["l1_basic_frames"] = sum(k == "L1-Basic" for _, k, _ in r["blocks"]) if not r["combined"] else 0
        if r["combined"]:
            d.fields["frames_combined"] = r["combined"]
        d.depth, d.payload = "D2", Payload.UNKNOWN                    # no PLP is decoded
        d.encryption = "not read (signalled above the physical layer)"
        f = d.fields
        s = f["first_subframe"]
        d.evidence = (f"L1-Basic CRC-32 in " + (f"{r['combined']} frames together" if r["combined"] else f"{f['l1_basic_frames']} of {r['frames']} frames")
                      + (", L1-Detail CRC-32" if r["detail"] else "") + f", {d.fields['snr_db']} dB; {f['subframes']} subframe(s), first {s['fft']} {s['guard']} {s['pilots']} x {s['symbols']}"
                      + (f", {f['plps']} PLP(s), BSID {f.get('bsid', '-')}" if r["detail"] else "")
                      + (f", frame {f['frame_ms']} ms" + (" as its fields give" if f.get("frame_length_fits") else "") if "frame_ms" in f else ""))
        return d


DEMODULATOR = Atsc3Tv()
