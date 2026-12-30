"""Stage 1, descriptor score: match a measured SDW against one library descriptor, field by field.

Fifteen field tests (modulation class, symbol-rate lines, OFDM numerology, chirp slope, deviation, pulse width, burst
length, intervals, periods, pulse pairs, duty, carrier line, demodulated tones, HD sidebands; gaps and hopping at band
level). Each field is measured-and-matching (verified), measured-and-contradicting (a membership < 1) or unmeasured
(neutral); descriptor_score() turns them into a factor and a verified support, combine() merges that with the band
score. Moved unchanged from lut_classify.py.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from ..core.library import DESCRIPTOR_WEIGHTS, descriptor_fields


# measured class -> membership of each library class
MOD_COMPAT = {
    "fm": {"fm": 1.0, "fsk": 0.7, "cw": 0.5, "ssb": 0.4, "css": 0.3, "am": 0.3, "pulse": 0.3, "noise": 0.3, "psk": 0.25, "ofdm": 0.2, "vsb": 0.2},
    "fsk": {"fsk": 1.0, "fm": 0.7, "css": 0.4, "psk": 0.4, "cw": 0.3, "am": 0.3, "pulse": 0.3, "noise": 0.3, "ssb": 0.3, "ofdm": 0.2, "vsb": 0.2},
    "psk": {"psk": 1.0, "vsb": 0.8, "ssb": 0.6, "ofdm": 0.5, "fsk": 0.5, "am": 0.5, "noise": 0.5, "pulse": 0.4, "fm": 0.3, "cw": 0.3, "css": 0.3},
    "ofdm": {"ofdm": 1.0, "noise": 0.5, "psk": 0.3, "vsb": 0.3, "fsk": 0.15, "fm": 0.15, "am": 0.15, "cw": 0.15, "css": 0.15, "pulse": 0.2, "ssb": 0.15},
    "vsb": {"vsb": 1.0, "psk": 0.8, "am": 0.7, "ofdm": 0.3, "fsk": 0.2, "fm": 0.2, "cw": 0.3, "css": 0.2, "pulse": 0.2, "noise": 0.3, "ssb": 0.3},
    "am": {"am": 1.0, "vsb": 0.8, "pulse": 0.7, "cw": 0.6, "ssb": 0.5, "psk": 0.4, "fm": 0.3, "fsk": 0.3, "noise": 0.3, "ofdm": 0.2, "css": 0.2},
    "pulse": {"pulse": 1.0, "am": 0.6, "css": 0.4, "fsk": 0.3, "psk": 0.3, "noise": 0.3, "fm": 0.2, "ofdm": 0.2, "vsb": 0.2, "cw": 0.2, "ssb": 0.2},
    "css": {"css": 1.0, "fm": 0.4, "fsk": 0.4, "pulse": 0.3, "psk": 0.2, "ofdm": 0.2, "am": 0.2, "vsb": 0.2, "cw": 0.2, "noise": 0.2, "ssb": 0.2},
    "cw": {"cw": 1.0, "am": 0.6, "fm": 0.4, "fsk": 0.3, "noise": 0.2, "psk": 0.3, "vsb": 0.3, "ofdm": 0.2, "css": 0.2, "pulse": 0.3, "ssb": 0.3},
    "noise": {"noise": 1.0, "ofdm": 0.7, "psk": 0.5, "fsk": 0.3, "fm": 0.3, "am": 0.3, "cw": 0.2, "vsb": 0.4, "css": 0.3, "pulse": 0.3, "ssb": 0.3},
}


def _gauss(err: float, tol: float, floor: float = 0.0) -> float:
    return max(floor, math.exp(-(err / max(tol, 1e-9)) ** 2))


def _fold(f: float, fs: float) -> float:
    """Where a real-spectrum line at f lands after sampling at fs."""
    return abs(((f + fs / 2) % fs) - fs / 2)


def _vals(items) -> list[tuple[float, float, float, str]]:
    """Library timing items -> [(lo, hi, tol, note)]."""
    out = []
    for it in items or []:
        if isinstance(it, dict):
            if "value" in it:
                v, tol = float(it["value"]), float(it.get("tol", 0.03))
                out.append((v, v, tol, str(it.get("note", ""))))
            elif "min" in it and "max" in it:
                out.append((float(it["min"]), float(it["max"]), float(it.get("tol", 0.0)), str(it.get("note", ""))))
        else:
            v = float(it)
            out.append((v, v, 0.03, ""))
    return out


def _match_value(x: float, lo: float, hi: float, tol: float) -> float:
    """Membership of x in [lo, hi] with relative tolerance tol outside the interval."""
    if lo <= x <= hi:
        return 1.0
    ref = lo if x < lo else hi
    err = abs(x - ref) / max(ref, 1e-12)
    return _gauss(err, max(tol, 1e-3))


@dataclass
class FieldResult:
    name: str
    weight: float
    membership: float = 1.0
    verified: bool = False
    evidence: str = ""


# =========================================================================================== field tests
def t_modulation(d: dict, s: dict) -> FieldResult:
    allowed = [str(x) for x in d.get("modulation", [])]
    m = s["mod"]
    cls, conf = m.get("class", "unknown"), float(m.get("class_conf", 0.0))
    r = FieldResult("modulation", 0)
    if not allowed or cls == "unknown" or conf <= 0:
        return r
    comp = MOD_COMPAT.get(cls, {})
    best = max(comp.get(c, 0.2) for c in allowed)
    r.membership = 1.0 - conf * (1.0 - best)
    if best >= 0.99 and conf >= 0.6:
        r.verified = True
        r.evidence = f"class {cls} ({conf:.1f})"
    elif best < 0.5:
        r.evidence = f"class {cls} ({conf:.1f}) vs {'/'.join(allowed)}"
    return r


def t_symbol_rate(d: dict, s: dict) -> FieldResult:
    r = FieldResult("symbol_rate", 0)
    rates = _vals(d.get("symbol_rate_hz"))
    if not rates:
        return r
    L, fs = s.get("lines", {}), float(s["fs_hz"])
    mods = set(str(x) for x in d.get("modulation", []))
    cands: list[tuple[float, float, str, float]] = []
    if mods & {"psk", "vsb", "pulse", "am", "ofdm", "ssb", "noise"}:
        cands += [(f, snr, "|y|^2 line", 1.0) for f, snr in L.get("abs2", [])]
    if mods & {"fsk", "fm", "css"}:
        cands += [(f, snr, "f_inst transitions line", 1.0) for f, snr in L.get("finst", [])]
    sq, sql = L.get("sq_spacing_hz"), L.get("sq", [])
    if sq and len(sql) >= 2:
        snr_sq = min(sql[0][1], sql[1][1])
        if mods & {"fsk"}:
            hs = [float(h) for h in d.get("mod_index", [])] or [0.5, 1.0]
            for h in hs:
                cands.append((sq / (2 * h), snr_sq, f"y^2 line spacing / 2h (h={h:g})", 0.9 if d.get("mod_index") else 0.7))
        if mods & {"vsb", "psk"}:
            cands.append((sq, snr_sq, "y^2 line spacing", 0.9))
    if not cands:
        return r
    best = None
    for lo, hi, tol, note in rates:
        v = lo
        for f, snr, kind, credit in cands:
            for k, kc in ((1.0, 1.0), (2.0, 0.8), (3.0, 0.7), (0.5, 0.7)):
                target = v * k
                tf = _fold(target, fs) if kind.startswith("|y|^2") else target
                if tf <= 0:
                    continue
                err = abs(f - tf) / tf
                if err <= 4 * tol:
                    mem = _gauss(err, tol) * credit * kc
                    cand = (mem, snr, kind, v, f, k, note)
                    if best is None or cand[0] > best[0]:
                        best = cand
    if best and best[0] >= 0.75 and best[1] >= 8.0:          # a half-rate or weak harmonic match never verifies on its own
        mem, snr, kind, v, f, k, note = best
        r.membership = 1.0 if mem >= 0.8 else mem
        r.verified = True
        r.evidence = f"rate {v / 1e3:g} kHz{(' ' + note) if note else ''} via {kind} at {f / 1e3:.4g} kHz" + (f" (x{k:g})" if k != 1 else "") + f", {snr:.0f} dB"
        return r
    if sq and len(sql) >= 2 and d.get("mod_index") and "fsk" in mods and min(sql[0][1], sql[1][1]) >= 10.0:
        # a measured y^2 line pair fixes 2 h Rs: wrong for this entry's modulation index
        exp = [2 * float(h) * lo for lo, _, _, _ in rates for h in d["mod_index"]]
        if not any(abs(sq - x) / x <= 0.15 for x in exp):
            r.membership = 0.7
            r.evidence = f"y^2 line spacing {sq / 1e3:.4g} kHz = 2 h Rs does not fit h {d['mod_index']}"
            return r
    strong = [c for c in cands if c[1] >= 15.0]
    if strong and not (mods & {"ofdm", "noise", "pulse"}):
        r.membership = 0.7
        r.evidence = f"strong {strong[0][2]} at {strong[0][0] / 1e3:.4g} kHz matches no library rate"
    return r


CP_MARGIN = 2.0         # a peak at the useful symbol length may be this many times what the record's longest cyclic prefix gives (preambles repeat their symbols too)


def cp_ceiling(scs: float, cps: list) -> float:
    """How high the correlation at the useful symbol length 1 / scs can be for a record with the cyclic prefixes `cps` (s): the prefix is all that repeats after that time, and it
    is cp / (Tu + cp) of the signal (LTE 0.07, Wi-Fi 0.2), less with noise. Higher, and something else repeats: a longer prefix than the record's, or the content itself."""
    return CP_MARGIN * max((c * scs / (1.0 + c * scs) for c in cps), default=math.inf)


def t_ofdm(d: dict, s: dict) -> FieldResult:
    """The strongest peaks of the correlation against the record's subcarrier spacings. Not the strongest alone: under a real carrier a frame sent again and again repeats at a
    longer lag, and the band's shape gives peaks at shorter ones. So a peak at a spacing of the record agrees, whichever of the three it is, if a cyclic prefix can have made it."""
    r = FieldResult("ofdm", 0)
    o = s.get("ofdm", {})
    scs_list = [float(x) for x in d.get("ofdm", {}).get("scs_hz", [])]
    if not scs_list:
        return r
    peaks = o.get("peaks", [])
    measured = bool(peaks) and peaks[0].get("ratio", 0) >= 6 and peaks[0].get("excess", 0) >= 0.02
    if measured:
        best, other = None, None
        cps = [float(x) for x in d.get("ofdm", {}).get("cp_s", [])]
        for pk in peaks[:3]:
            if pk.get("ratio", 0) < 4:
                continue
            for scs in scs_list:
                err = abs(pk["scs_hz"] - scs) / scs
                mem = _gauss(err, 0.03)
                if mem >= 0.6 and pk.get("height", 0.0) > cp_ceiling(scs, cps):
                    other = (pk, scs)
                    continue
                if best is None or mem > best[0]:
                    best = (mem, pk, scs)
        if best and best[0] >= 0.6:
            mem, pk, scs = best
            ev = f"OFDM Tu {pk['tu_s'] * 1e6:.2f} us = {pk['scs_hz'] / 1e3:.4g} kHz subcarriers (library {scs / 1e3:g} kHz)"
            if o.get("cp_s") and cps:
                cp_mem = max(_gauss(abs(o["cp_s"] - c) / c, 0.3) for c in cps)
                ev += f", CP {o['cp_s'] * 1e6:.2f} us" + ("" if cp_mem >= 0.4 else f" (library {', '.join(f'{c * 1e6:.2f}' for c in cps)} us)")
                if cp_mem < 0.3:
                    mem *= 0.8
            r.membership = 1.0 if mem >= 0.8 else mem
            r.verified = True
            r.evidence = ev
            return r
        r.membership = 0.25
        if other:
            pk, scs = other
            r.evidence = (f"repeats after {pk['tu_s'] * 1e6:.2f} us (library {scs / 1e3:g} kHz) at {pk['height']:.2f} of its power: more than a cyclic prefix of "
                          f"{', '.join(f'{c * 1e6:.2f}' for c in cps)} us gives")
            return r
        r.evidence = f"OFDM with {peaks[0]['scs_hz'] / 1e3:.4g} kHz subcarriers, library expects {', '.join(f'{x / 1e3:g}' for x in scs_list)} kHz"
        return r
    m = s["mod"]
    if m.get("snr_db", 0) >= 12 and m.get("class") in ("fsk", "fm", "am", "css", "pulse", "cw") and m.get("class_conf", 0) >= 0.7:
        r.membership = 0.6
        r.evidence = f"no OFDM structure (class {m.get('class')}) at {m.get('snr_db')} dB"
    return r


def t_chirp(d: dict, s: dict) -> FieldResult:
    r = FieldResult("chirp", 0)
    spec = d.get("chirp") or []
    if not spec:
        return r
    expected = []
    for c in spec:
        bw = float(c["bw_hz"])
        for sf in c.get("sf", []):
            expected.append((bw * bw / (2 ** int(sf)), f"BW {bw / 1e3:g} kHz SF{sf}"))
    m = s["mod"]
    rate, cons = m.get("chirp_rate_hz_s"), m.get("chirp_consistency", 0)
    if rate and cons >= 0.7 and abs(rate) > 1e6:
        best = max(((_gauss(abs(abs(rate) - e) / e, 0.15), e, note) for e, note in expected), key=lambda x: x[0])
        if best[0] >= 0.5:
            r.membership = 1.0 if best[0] >= 0.8 else best[0]
            r.verified = True
            r.evidence = f"chirp {abs(rate) / 1e6:.3g} MHz/s = {best[2]}"
        else:
            r.membership = 0.3
            r.evidence = f"chirp {abs(rate) / 1e6:.3g} MHz/s matches no SF/BW"
        return r
    if m.get("snr_db", 0) >= 12 and m.get("class_conf", 0) >= 0.7 and m.get("class") != "css":
        r.membership = 0.6
        r.evidence = "no chirp structure at high SNR"
    return r


def t_deviation(d: dict, s: dict) -> FieldResult:
    r = FieldResult("deviation", 0)
    dv = d.get("deviation_hz")
    m = s["mod"]
    if not dv or m.get("class") not in ("fm", "fsk", "css") or m.get("snr_db", 0) < 6 or not m.get("dev_est_hz"):
        return r
    lo, hi = float(dv.get("peak_min", 0)), float(dv.get("peak_max", 1e12))
    dev = float(m["dev_est_hz"])
    if 0.5 * lo <= dev <= 1.3 * hi:
        r.verified = True
        r.evidence = f"deviation {dev / 1e3:.3g} kHz in {lo / 1e3:g}-{hi / 1e3:g}"
    else:
        r.membership = 0.7
        r.evidence = f"deviation {dev / 1e3:.3g} kHz outside {lo / 1e3:g}-{hi / 1e3:g}"
    return r


def t_pulse(d: dict, s: dict) -> FieldResult:
    r = FieldResult("pulse", 0)
    rng = d.get("timing", {}).get("pulse_s")
    if not rng:
        return r
    f = s["fine"]
    m = s["mod"]
    if f.get("is_pulse_structure"):
        p50 = f.get("dur_p50", 0)
        if 0.7 * float(rng["min"]) <= p50 <= 1.4 * float(rng["max"]):
            r.verified = True
            r.evidence = f"pulses {p50 * 1e6:.2f} us"
        else:
            r.membership = 0.5
            r.evidence = f"pulses {p50 * 1e6:.2f} us outside {float(rng['min']) * 1e6:g}-{float(rng['max']) * 1e6:g} us"
    elif m.get("snr_db", 0) >= 10 and m.get("class_conf", 0) >= 0.6 and m.get("class") != "pulse":
        r.membership = 0.6
        r.evidence = "not pulsed"
    return r


def t_burst(d: dict, s: dict) -> FieldResult:
    r = FieldResult("burst", 0)
    rng = d.get("timing", {}).get("burst_s")
    if not rng:
        return r
    lo_lib = float(rng["min"])
    c = s["frame"] if (lo_lib >= 2e-3 and s.get("frame")) else (s["packet"] if (lo_lib >= 300e-6 and s.get("packet")) else s["coarse"])
    if c.get("n", 0) < 2:
        return r
    lo, hi = 0.7 * float(rng["min"]), 1.4 * float(rng["max"])
    p50 = c["dur_p50"]
    if lo <= p50 <= hi:
        r.verified = True
        r.evidence = f"bursts {p50 * 1e3:.3g} ms"
    elif c["dur_p10"] <= hi and c["dur_p90"] >= lo:
        r.membership = 0.8
        r.evidence = f"bursts p50 {p50 * 1e3:.3g} ms, p10-p90 overlaps {float(rng['min']) * 1e3:g}-{float(rng['max']) * 1e3:g} ms"
    else:
        r.membership = 0.5
        r.evidence = f"bursts {p50 * 1e3:.3g} ms outside {float(rng['min']) * 1e3:g}-{float(rng['max']) * 1e3:g} ms"
    return r


def _interval_candidates(s: dict, fine_too: bool) -> list[tuple[float, float, str]]:
    """(value_s, share, source) from the coarse PRI peaks, duration-class PRIs, envelope periods and fine PRIs."""
    out = []
    c, f = s["coarse"], s["fine"]
    out += [(p["value"], p["share"], "interval") for p in c.get("pri", [])]
    out += [(p["value"], p["share"], "interval (packets)") for p in s.get("packet", {}).get("pri", [])]
    out += [(p["value"], p["share"], f"interval of {p['dur'] * 1e3:.3g} ms packets") for p in s.get("packet", {}).get("pri_by_dur", [])]
    out += [(p["value"], p["share"], "interval (frames)") for p in s.get("frame", {}).get("pri", [])]
    out += [(p["value"], 0.8 * p["share"], "interval (multi)") for p in c.get("pri_multi", [])]
    out += [(p["value"], p["share"], f"interval of {p['dur'] * 1e3:.3g} ms bursts") for p in c.get("pri_by_dur", [])]
    out += [(p, h, "envelope period") for p, h in s.get("periods", [])]
    if fine_too:
        out += [(p["value"], p["share"], "pulse interval") for p in f.get("pri", [])]
    return out


def _test_intervals(name: str, items, cands, min_share: float = 0.08) -> FieldResult:
    r = FieldResult(name, 0)
    vals = _vals(items)
    if not vals or not cands:
        return r
    best = None
    for lo, hi, tol, note in vals:
        for v, share, src in cands:
            for k, kc in ((1.0, 1.0), (2.0, 0.8), (3.0, 0.7), (0.5, 0.75)):
                mem = _match_value(v / k, lo, hi, max(tol, 0.03)) * kc
                if best is None or mem * (0.5 + 0.5 * min(share, 1.0)) > best[0]:
                    best = (mem * (0.5 + 0.5 * min(share, 1.0)), mem, v, share, src, lo, hi, k, note)
    if best and best[1] >= 0.6 and best[3] >= min_share:
        _, mem, v, share, src, lo, hi, k, note = best
        r.membership = 1.0 if mem >= 0.8 else mem
        r.verified = True
        unit = (f"{v * 1e6:.3g} us" if v < 1e-3 else f"{v * 1e3:.4g} ms")
        r.evidence = f"{name} {unit} ({src}, share {share:.2f})" + (f" = {k:g}x {note or 'library'}" if k != 1 else (f" {note}" if note else ""))
        return r
    dominant = [c for c in cands if c[1] >= 0.5 and c[2] == "interval"]
    if dominant:
        v = dominant[0][0]
        if not any(_match_value(v / k, lo, hi, max(tol, 0.03) * 3) >= 0.5 for lo, hi, tol, _ in vals for k in (1.0, 2.0, 3.0, 0.5)):
            r.membership = 0.7
            r.evidence = f"dominant {name} {v * 1e3:.4g} ms matches none"
    return r


def t_pri(d: dict, s: dict) -> FieldResult:
    items = d.get("timing", {}).get("pri_s")
    fine_too = s["fine"].get("is_pulse_structure", False) or any(_vals(items) and lo < 50e-6 for lo, _, _, _ in _vals(items))
    return _test_intervals("pri", items, _interval_candidates(s, fine_too))


def t_period(d: dict, s: dict) -> FieldResult:
    items = d.get("timing", {}).get("period_s")
    return _test_intervals("period", items, _interval_candidates(s, False), min_share=0.05)


def t_pulse_pair(d: dict, s: dict) -> FieldResult:
    items = d.get("timing", {}).get("pulse_pair_s")
    r = FieldResult("pulse_pair", 0)
    if not items:
        return r
    f = s["fine"]
    cands = [(p["value"], p["share"], "pulse pair") for p in f.get("pri", [])]
    res = _test_intervals("pulse_pair", items, cands, min_share=0.1)
    if not res.verified and f.get("is_pulse_structure") and f.get("n", 0) >= 10:
        res.membership = min(res.membership, 0.6)
        res.evidence = res.evidence or "pulsed but no pair spacing"
    return res


def t_gap(d: dict, s: dict, band: dict) -> FieldResult:
    r = FieldResult("gap", 0)
    vals = _vals(d.get("timing", {}).get("gap_s"))
    if not vals:
        return r
    cands = [(g["value"], g["share"], "gap") for g in s["coarse"].get("gap", [])]
    best = None
    for lo, hi, tol, note in vals:
        for v, share, _ in cands:
            mem = _match_value(v, lo, hi, max(tol, 0.1))
            if best is None or mem > best[0]:
                best = (mem, v, share, note)
    if best and best[0] >= 0.6 and best[2] >= 0.08:
        r.verified = True
        r.evidence = f"gap {best[1] * 1e6:.3g} us (share {best[2]:.2f}){(' ' + best[3]) if best[3] else ''}"
        return r
    if any(hi <= 30e-6 for _, hi, _, _ in vals) and band.get("ack_pair_fraction", 0) >= 0.15:
        r.verified = True
        r.evidence = f"SIFS+ACK pairs in band ({band['ack_pair_fraction']:.2f} of long bursts)"
    return r


def t_duty(d: dict, s: dict) -> FieldResult:
    r = FieldResult("duty", 0)
    rng = d.get("timing", {}).get("duty")
    c = s["coarse"]
    if not rng or c.get("n", 0) < 1:
        return r
    duty = c.get("duty", 0)
    lo, hi = float(rng["min"]), float(rng["max"])
    if lo - 0.15 <= duty <= hi + 0.15:
        r.verified = True
        r.evidence = f"duty {duty:.2f}"
    else:
        r.membership = 0.75
        r.evidence = f"duty {duty:.2f} outside {lo:g}-{hi:g}"
    return r


def t_carrier_line(d: dict, s: dict) -> FieldResult:
    r = FieldResult("carrier_line", 0)
    sp = d.get("spectral", {})
    if "carrier_line" not in sp:
        return r
    cl = s["mod"].get("carrier_line_db", 0)
    snr = s["mod"].get("snr_db", 0)
    if sp["carrier_line"]:
        if cl >= 8:
            r.verified = True
            r.evidence = f"carrier line {cl:.0f} dB"
        elif cl < 4 and snr >= 10:
            r.membership = 0.6
            r.evidence = f"no carrier line ({cl:.0f} dB) at {snr:.0f} dB"
    elif cl >= 15:
        f_line = float(s.get("fc_hz", 0)) + float(s["mod"].get("carrier_offset_hz", 0))
        if s.get("fc_cap_hz") and abs(f_line - float(s["fc_cap_hz"])) <= 3.0 * float(s.get("rate_hz", 1e9)) / 1024:
            r.evidence = f"line at the capture centre ({cl:.0f} dB): receiver DC, ignored"
        else:
            r.membership = 0.8
            r.evidence = f"unexpected carrier line {cl:.0f} dB"
    return r


def _tone_test(name: str, tones, lines, tol_rel: float, tol_abs: float) -> FieldResult:
    r = FieldResult(name, 0)
    tones = [float(x) for x in tones or []]
    if not tones or not lines:
        return r
    hits = []
    for t in tones:
        for f, snr in lines:
            if abs(f - t) <= max(tol_rel * t, tol_abs) and snr >= 10:
                hits.append(f"{t:g} Hz ({snr:.0f} dB)")
                break
    if hits:
        r.verified = True
        r.evidence = f"{name.replace('_', ' ')} " + ", ".join(hits)
    return r


def t_fm_tones(d: dict, s: dict) -> FieldResult:
    return _tone_test("fm_tones", d.get("spectral", {}).get("fm_tones_hz"), s.get("fm", {}).get("lines", []), 0.01, 20.0)


def t_am_tones(d: dict, s: dict) -> FieldResult:
    return _tone_test("am_tones", d.get("spectral", {}).get("am_tones_hz"), s.get("am", {}).get("lines", []), 0.02, 5.0)


def t_hd(d: dict, s: dict) -> FieldResult:
    r = FieldResult("hd_sidebands", 0)
    if not d.get("spectral", {}).get("hd_sidebands"):
        return r
    h = s.get("hd", {})
    if h.get("measured") and h.get("sideband_db", -99) >= 6 and h.get("sideband_flatness_db", 99) <= 4:
        r.verified = True
        r.evidence = f"HD sidebands {h['sideband_db']:.0f} dB above the floor"
    return r


def t_hop(d: dict, s: dict, band: dict) -> FieldResult:
    r = FieldResult("hop", 0)
    hop = d.get("hop")
    if not hop or not band:
        return r
    if hop.get("rate_hz") and band.get("hops_per_s", 0) >= 0.25 * float(hop["rate_hz"]) and band.get("hop_fraction", 0) >= 0.4:
        r.verified = True
        r.evidence = f"band hops {band['hops_per_s']:.0f}/s"
    elif hop.get("set_hz") and band.get("ble_adv_triplets", 0) >= 1:
        r.verified = True
        r.evidence = f"{band['ble_adv_triplets']} advertising-channel triplets in band"
    return r


WEAK_FIELDS = {"modulation", "duty", "burst", "deviation", "carrier_line"}
TESTS = [t_modulation, t_symbol_rate, t_ofdm, t_chirp, t_deviation, t_pulse, t_burst, t_pri, t_period, t_pulse_pair, t_duty,
         t_carrier_line, t_fm_tones, t_am_tones, t_hd]


def descriptor_score(d: dict, s: dict, band: dict, weights: dict) -> tuple[float, float, list[FieldResult], list[FieldResult]]:
    """-> (factor, support, verified results, contradicting results)."""
    if not d or not s.get("measured"):
        return 1.0, 0.0, [], []
    results = [t(d, s) for t in TESTS] + [t_gap(d, s, band), t_hop(d, s, band)]
    # contradictions from a weak or cut emission are unreliable: scale them towards neutral
    m = s.get("mod", {})
    snr = max(m.get("snr_db", 0.0) or 0.0, m.get("snr_tight_db", 0.0) or 0.0)
    rel = max(0.0, min(1.0, (snr - 6.0) / 8.0))
    if s.get("cut"):
        rel = min(rel, 0.3)
    for r in results:
        if not r.verified and r.membership < 0.999:
            r.membership = 1.0 - rel * (1.0 - r.membership)
    fields = set(descriptor_fields({"descriptor": d}))
    tested, verified, contra = [], [], []
    w_all = 0.0
    for r in results:
        r.weight = float(weights.get(r.name, DESCRIPTOR_WEIGHTS.get(r.name, 1.0)))
        if r.name in fields:
            w_all += r.weight
        if r.verified:
            verified.append(r)
            tested.append(r)
        elif r.membership < 0.999:
            contra.append(r)
            tested.append(r)
    if tested:
        wsum = sum(r.weight for r in tested)
        penalty = math.exp(sum(r.weight * math.log(max(r.membership, 1e-3)) for r in tested) / wsum)
    else:
        penalty = 1.0
    support = sum(r.weight for r in verified) / w_all if w_all > 0 else 0.0
    return penalty * (1.0 + 0.5 * support), support, verified, contra


# =========================================================================================== decision
def combine(v1_conf: float, factor: float, support: float) -> float:
    """v1 confidence x descriptor penalty, then lifted towards 1 by the verified share of the descriptor:
    conf = 1 - (1 - v1 * penalty) * (1 - support). A fully verified descriptor nearly settles it; weak fields
    (duty, burst length) carry little weight so they lift little."""
    penalty = factor / (1.0 + 0.5 * support) if support > 0 else factor
    base = max(0.0, min(1.0, v1_conf * penalty))
    return max(0.0, min(1.0, 1.0 - (1.0 - base) * (1.0 - min(support, 0.85))))
