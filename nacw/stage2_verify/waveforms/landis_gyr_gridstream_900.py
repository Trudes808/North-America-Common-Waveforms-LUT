"""Landis+Gyr Gridstream (electric and gas meters, their routers, load switches), signature: alternating preamble, the characters 0x00 and 0xFF (or an idle line), the type 0x2A with a
published subtype, and a length that ends with the packet, every octet framed by a start and a stop bit; 2-FSK of modulation index 1 at 9600, 19200 or 38400 bit/s.

Stage-2 verifier (conventions in nacw/stage2_verify/base.py) on the packet engine nacw/core/dsp/fsk_packets.py.

  search(st)     windows of SYNC = 40 bits inside the bursts within MAX_ERR of one of PATTERNS (the end of the preamble, 0x00, then 0xFF or 10 or 11 bits of idle line, then 0x2A); the subtype exact; the
                 length puts the end within END_SLACK of the burst's; at most a tenth of the start and stop bits of the whole frame wrong
  VERIFIER       the weaker of two bounds, k frames of different content:
    random bits            (N p)^k / k!, N windows x places x rates; p = (MAX_ERR + 1) 3 V(40, e) / 2^40 x 3 / 2^8 x H x V(2n, f) / 2^2n, e and f the frame's own errors, n its octets
    another 8N1 2-FSK      its preamble and every start and stop bit fit for free, its header is the same in every packet: (MAX_ERR + 1) 3 V(24, e) / 2^24 x 3 / 2^8 once, H for every frame
H = 6 / 2^8: six lengths are allowed and the length is read as one octet of chance (it has two in most frames).

The meters hop on a 100 kHz raster and no box need be drawn on a burst, so file mode also runs this over every channel of the raster (pipeline/emitters._hopped).
Sources: rtl_433 src/devices/gridstream.c (rates, sync, framing, layouts, check). Index 1 and the idle line of 10 bits: measured on received frames (docs/dev/reports, wave 3G).
"""
from __future__ import annotations

import math

import numpy as np

from ...core.backend import on_gpu
from ...core.dsp import fsk_packets as pk
from ...core.dsp import fsk_rows as fr
from ...core.events import span_event
from ...core.fec import gridstream as gs
from ..base import LOG10_2, Verifier, poisson_bound

WAVEFORM_ID = "landis_gyr_gridstream_900"
RATES = {"9.6k": 9600.0, "19.2k": 19200.0, "38.4k": 38400.0}
PLAN = pk.Plan(307200.0, (pk.Mode("9.6k", 32, 8, 8.5e3), pk.Mode("19.2k", 16, 8, 17e3), pk.Mode("38.4k", 8, 8, 34e3)), pre_cut=36e3, smooth_s=0.4e-3, min_len_s=5e-3, gap_s=2e-3, margin_db=3.0)
WIDTH_HZ = {"9.6k": 20e3, "19.2k": 40e3, "38.4k": 80e3}
RASTER_HZ, FIRST_HZ, LAST_HZ = 100e3, 902.1e6, 927.9e6
SYNC, MAX_ERR = 40, 4
_AFTER = {"v4": gs.char(0xFF), "idle 10": [1] * 10, "v5": [1] * 11}
PATTERNS = np.array([([1, 0] * 10 + gs.char(0x00) + m + gs.char(0x2A))[-SYNC:] for m in _AFTER.values()], dtype=np.uint8)
SENT = 24                                  # bits of a pattern another 8N1 sender does not give for free: 0x00, 0xFF, 0x2A
END_SLACK = (-3, 2)                        # octets the burst may end before / after the frame
LOG10_H = math.log10(6) - 8 * LOG10_2
LOG10_SUB = math.log10(3) - 8 * LOG10_2
MIN_COUNTED, MAX_COUNTED = 5, 1024


def _tail(n: int, e: int) -> float:
    return math.log10(sum(math.comb(n, i) for i in range(e + 1))) - n * LOG10_2


def random_log10_p(e: int, n: int, f: int) -> float:
    return math.log10((MAX_ERR + 1) * len(PATTERNS)) + _tail(SYNC, e) + LOG10_SUB + LOG10_H + _tail(2 * n, f)


def other_log10_p(e: int) -> float:
    return math.log10((MAX_ERR + 1) * len(PATTERNS)) + _tail(SENT, e) + LOG10_SUB


def search(st: pk.State) -> list[list[dict]]:
    """Per row, the frames: {mode, sample (of the pattern), n_err, burst, pat, octets, before, bad (framing errors), n (octets of the frame), dev_hz}."""
    hits = [(r, h) for r, hs in enumerate(pk.find(st, {m.name: (PATTERNS, MAX_ERR) for m in st.plan.modes})) for h in hs]
    out: list[list[dict]] = [[] for _ in st.n]
    good = []
    for (r, h), v in zip(hits, pk.read(st, [(r, h["mode"], h["sample"] + (SYNC - 10) * st.plan.mode(h["mode"]).sps, 40) for r, h in hits])):
        if np.isnan(v).any():
            continue
        head = bytes([0x2A]) + gs.octets(v[10:] > 0)[0]                 # the type's own errors are the pattern's
        lay = gs.layout(head)
        if lay is None or not MIN_COUNTED <= lay[1] <= MAX_COUNTED:
            continue
        m, n = st.plan.mode(h["mode"]), sum(lay)
        start = h["sample"] + (SYNC - 10) * m.sps
        left = (int(st.end[r][h["burst"]]) - start) / m.sps / 10 - n
        if END_SLACK[0] <= left <= END_SLACK[1]:
            h.update(start=start, before=lay[0], n=n)
            good.append((r, h))
    for (r, h), v in zip(good, pk.read(st, [(r, h["mode"], h["start"], 10 * h["n"]) for r, h in good])):
        d, bad = gs.octets(np.nan_to_num(v) > 0)
        h.update(octets=d, bad=int(bad.sum()), dev_hz=float(np.percentile(np.abs(np.nan_to_num(v)), 80.0)))
        same = [x for x in out[r] if x["burst"] == h["burst"] and abs(x["start"] - h["start"]) < 20 * st.plan.mode(h["mode"]).sps]
        # a constant word is no frame, whatever its framing says
        if h["bad"] <= max(1, h["n"] // 5) and len(set(d[h["before"]:])) > 2 and not same:
            out[r].append(h)
    return out


def frame_event(st: pk.State, r: int, h: dict, fc: float, **kw):
    m = st.plan.mode(h["mode"])
    return span_event(h["sample"] / st.fs, (h["start"] + 10 * h["n"] * m.sps) / st.fs, fc + st.carrier(r, h["mode"], h["burst"]), WIDTH_HZ[h["mode"]], kw.pop("kind", "frame"),
                      log10_p=random_log10_p(h["n_err"], h["n"], h["bad"]), group=hash(h["octets"]), stats={"n_err": h["n_err"], **kw.pop("stats", {})}, **kw)


def distinct(events: list) -> list:
    return list({e.group if e.group is not None else id(e): e for e in events}.values())


def bound_of(events: list, size: dict) -> float | None:
    es = distinct(events)
    if not es:
        return None
    return max(poisson_bound([e.log10_p for e in es], float(size.get("n", 1))), other_log10_p(min(int(e.stats.get("n_err", MAX_ERR)) for e in es)) + len(es) * LOG10_H)


class GridstreamVerifier(fr.DeviceRows, Verifier):
    """Gridstream frames: preamble, sync, type and subtype, length at the packet's end, start and stop bits."""

    waveform_id = WAVEFORM_ID
    name = "Landis+Gyr Gridstream"
    bandwidth_hz = 100e3
    oversample = 1.6
    centre_rule = "box"
    min_snr_db = 0.0
    min_duration_s = 0.0
    signature = (f"the 40 bits before a Gridstream frame's subtype (preamble, 0x00, 0xFF or idle line, 0x2A; <= {MAX_ERR} wrong), a published subtype, a length that ends with the packet and the start "
                 "and stop bits of every octet (<= 10 % wrong), 2-FSK at 9600, 19200 or 38400 bit/s")
    false_alarm = ("the weaker of (N p)^k / k! for random bits and, for another radio that sends 8N1 characters after an alternating preamble, the 24 + 6.4 header bits once and 6 / 2^8 for each "
                   "frame's length; frames of equal content count once")
    sources = ("rtl_433 src/devices/gridstream.c", "measured on received frames: docs/dev/reports, wave 3G")
    evidence_form = "events"
    occupied_hz = 40e3
    row_bytes_factor = 45.0
    extra_try = True                   # it shares the ISM 900 record with Itron ERT: pipeline.cascade.uses_try

    def bound_events(self, events, search):
        return bound_of(events, search) if events else None

    def rows_on_device(self, X, nv, fs, rows):
        st = pk.state(X, nv, fs, PLAN)
        return [self._result(st, r, hs, rows[r].fc) for r, hs in enumerate(search(st))]

    def verify_iq(self, iq, fs, fc):
        if on_gpu(iq):
            return self.one_row(iq, fs, fc)
        st = pk.state([iq], [len(iq)], fs, PLAN)
        return self._result(st, 0, search(st)[0], fc)

    def _result(self, st, r, hits, fc):
        size = {"n": int(sum(st.windows(r, m, SYNC) for m in st.plan.modes))}
        events = [frame_event(st, r, h, fc) for h in hits]
        pfa = self.bound_events(events, size)
        meas = {"frames": len(hits), "windows": size["n"], "bursts": len(st.start[r]), "rates": {k: c for k in RATES if (c := sum(h["mode"] == k for h in hits))}}
        if hits:
            meas["deviation_hz"] = round(float(np.median([h["dev_hz"] for h in hits])))
            bits, bad = 2 * sum(h["n"] for h in hits), sum(h["bad"] for h in hits)
            ev = (f"{len(hits)} Gridstream frames (" + ", ".join(f"{k} x{c}" for k, c in meas["rates"].items()) + f"): sync, type and subtype, length at the packet's end, {bits - bad} of {bits} "
                  f"start and stop bits right, {size['n']} windows, log10 Pfa {pfa:.1f}")
        else:
            ev = f"no Gridstream frame in {len(st.start[r])} bursts"
        return self.result(pfa, score=float(len(hits)), evidence=ev, measurements=meas, handoff={"windows": size["n"], "_packets": hits, "_state": st, "_row_of": r}, events=events, search=size)


VERIFIER = GridstreamVerifier()
