"""Z-Wave classic (ITU-T G.9959), signature: the preamble 0x55.. with the start of frame 0xF0 and a header whose length byte ends where the packet
ends, 2-FSK at 9.6 kbit/s (Manchester, 19.2 kbaud) and 40 kbit/s on 908.4 MHz, 100 kbit/s on 916.0 MHz.

Stage-2 verifier (conventions in nacw/stage2_verify/base.py) on the packet engine nacw/core/dsp/fsk_packets.py: every burst on its own carrier, the
rates of the channel in question (PLANS), soft bits at 5 to 8 places a symbol.

  search(st)     windows inside the bursts with the last 23 preamble bits (at most PRE_MAX_ERR wrong) and "1" + 0xF0 exactly (R1: the last 7 preamble bits, in chips, and
                 0xF0); then the 8 header bytes after each. A hit counts as a frame when its length byte (bytes of the MPDU) puts the end of the frame at the end of
                 the burst (-1 to +1.5 bytes; R1 frames end with 8 code violations), its header type is 1, 2 or 3 and its source node 1 .. 232 (8.1.3); as a beam
                 when the byte after 0xF0 is the beam tag 0x55. The frames' bits are read in one more transfer (stage 3 uses them)
  VERIFIER       verified when frames or beams of different content are too many for both alternatives below

False alarm, the weaker of two bounds, k events of different content (a repeated frame counts once):
  random bits    (N p)^k / k!, N = windows of 32 symbols inside the bursts x places, p = 3 V(23, a) / 2^32 x h for a frame with a errors in the preamble (3: the
                 numbers allowed; h = 3/256 x 3/16 x 232/256: length, type, source), 3 V(23, a) / 2^40 for a beam
  another 2-FSK transmitter of the same rate with an alternating preamble (every packet radio has one). Its sync word is the same in every packet, so 0xF0 after the
                 alternation is worth 2^-8 once, whatever the number of packets; the header terms count for every frame: 2^-8 h^k. A beam: 2^-16 once
One frame: 10^-5.1 (second bound).
Limits: a transmitter that also puts a length byte in the eighth place would pass; no such format was found in the catalog.

Sources: ITU-T G.9959 (01/2015) 7.1.2 (rates, separation 40 / 58 kHz, symbol mapping: 1 = the lower tone), 7.1.3 (preamble, SOF, EOF), 8.1.3 (MPDU, beam tag);
baol/waving-z wavingz.h (0x55, 0xF0, MSB first, field order); andersesbensen/rtl-zwave rtl_zwave.cpp (Manchester below 15 kbit/s, logic = below the carrier). The US channel
frequencies: the stage-1 record's.
"""
from __future__ import annotations

import math
from dataclasses import replace

import numpy as np

from ...core.backend import on_gpu
from ...core.dsp import fsk_packets as pk
from ...core.dsp import fsk_rows as fr
from ...core.events import alike, span_event
from ...core.extent import BURST, DECODED, Extent
from ..base import LOG10_2, Verifier, poisson_bound

WAVEFORM_ID = "zwave_908"

PLANS = {908.41e6: pk.Plan(480e3, (pk.Mode("R1", 25, 5, 40e3), pk.Mode("R2", 12, 6, 42e3)), pre_cut=75e3, min_len_s=2e-3),
         916.0e6: pk.Plan(800e3, (pk.Mode("R3", 8, 8, 85e3),), pre_cut=110e3, min_len_s=2e-3)}
RATES = {"R1": 9600.0, "R2": 40000.0, "R3": 100000.0}                 # bits per second
WIDTH_HZ = {"R1": 80e3, "R2": 80e3, "R3": 160e3}
OBW_HZ = {"R1": 80e3, "R2": 94e3, "R3": 118e3}      # occupied: 99 % of the power of frames built to the standard
MAX_LEN = {"R1": 64, "R2": 64, "R3": 170}                              # bytes of an MPDU
MIN_LEN = 9
PRE_BITS, PRE_MAX_ERR = 23, 2
HEAD_BYTES = 8                                                         # home id 4, source 1, frame control 2, length 1
END_SLACK = (-8, 12)                                                   # bits the burst may end before / after the frame
N_LENGTHS = 3                                                          # length bytes that fit END_SLACK
LOG10_H = math.log10(N_LENGTHS / 256 * 3 / 16 * 232 / 256)
SOF = np.array([1, 1, 1, 1, 0, 0, 0, 0], dtype=np.uint8)


def _nrz_pattern() -> np.ndarray:
    pre = np.resize(np.array([0, 1], dtype=np.uint8), 24)
    return 1 - np.concatenate([pre, SOF])                              # 1 is the lower tone


def _chips(bits) -> np.ndarray:
    """Manchester chips as tones (1: the upper): a 1 falls, a 0 rises."""
    b = np.asarray(bits, dtype=np.uint8)
    return np.stack([b, 1 - b], axis=1).reshape(-1)


PATTERNS = {"R1": _chips(np.concatenate([np.resize(np.array([0, 1], dtype=np.uint8), 8), SOF])), "R2": _nrz_pattern(), "R3": _nrz_pattern()}
EXACT = {"R1": 16, "R2": 9, "R3": 9}                                   # symbols at the pattern's end without an error


def pre_log10_p(n_err: int) -> float:
    """log10 P(32 random bits are as near to the pattern, the last 9 of them exact), times the numbers of errors allowed."""
    return math.log10((PRE_MAX_ERR + 1) * sum(math.comb(PRE_BITS, i) for i in range(n_err + 1))) - 32 * LOG10_2


def plan_of(fc: float) -> tuple[float, pk.Plan]:
    f = min(PLANS, key=lambda c: abs(c - fc))
    return f, PLANS[f]


def per_bit(mode: str) -> int:
    """Symbols of a bit."""
    return 2 if mode == "R1" else 1


def bits_of(mode: str, soft: np.ndarray) -> np.ndarray:
    """Soft symbols -> bits (NaN: 0)."""
    x = np.nan_to_num(soft)
    if mode == "R1":
        return (x[0::2] > x[1::2]).astype(np.uint8)
    return (x < 0).astype(np.uint8)


def search(st: pk.State) -> list[list[dict]]:
    """Per row, the frames and beams: {mode, sample (of the pattern), n_err, burst, kind, start (sample of the first byte), len, bits, dev_hz}."""
    pats = {m.name: (PATTERNS[m.name][None], PRE_MAX_ERR) for m in st.plan.modes}
    hits = [(r, h) for r, hs in enumerate(pk.find(st, pats)) for h in hs]
    asks = [(r, h["mode"], h["sample"], 32 + 8 * HEAD_BYTES * per_bit(h["mode"])) for r, h in hits]
    out: list[list[dict]] = [[] for _ in st.n]
    good = []
    for (r, h), v in zip(hits, pk.read(st, asks)):
        name, pat, L = h["mode"], PATTERNS[h["mode"]], len(PATTERNS[h["mode"]])
        if ((v[L - EXACT[name]: L] > 0) != (pat[L - EXACT[name]: L] > 0)).any() or np.isnan(v[: L + 8 * per_bit(name)]).any():
            continue
        m = st.plan.mode(name)
        b = np.packbits(bits_of(name, v[L:]))
        h["start"] = h["sample"] + L * m.sps
        h["dev_hz"] = float(np.nanpercentile(np.abs(v), 80.0))         # (a run of equal bits reaches the tone)
        left = (int(st.end[r][h["burst"]]) - h["start"]) / (m.sps * per_bit(name))      # bits to the end of the burst
        n, tail = int(b[7]), 8 if name == "R1" else 0
        if name != "R1" and b[0] == 0x55:
            h.update(kind="beam", len=3)
        elif not np.isnan(v).any() and MIN_LEN <= n <= MAX_LEN[name] and END_SLACK[0] <= left - 8 * n - tail <= END_SLACK[1] and (b[5] & 15) in (1, 2, 3) and 1 <= b[4] <= 232:
            h.update(kind="frame", len=n)
        else:
            continue
        good.append((r, h))
    asks = [(r, h["mode"], h["start"], 8 * h["len"] * per_bit(h["mode"])) for r, h in good]
    for (r, h), v in zip(good, pk.read(st, asks)):
        h["bits"] = bits_of(h["mode"], v)
        out[r].append(h)
    return out


def frame_event(st: pk.State, r: int, h: dict, fc: float, **kw):
    """The event of one frame or beam: from its first known preamble bit to its last byte, on its own carrier."""
    m = st.plan.mode(h["mode"])
    b = h["start"] + 8 * h["len"] * per_bit(h["mode"]) * m.sps
    lp = pre_log10_p(h["n_err"]) + (LOG10_H if h["kind"] == "frame" else -8 * LOG10_2)
    t0, t1, f = h["sample"] / st.fs, b / st.fs, fc + st.carrier(r, h["mode"], h["burst"])
    return span_event(t0, t1, f, WIDTH_HZ[h["mode"]], kw.pop("kind", h["kind"]), emission=st.on_air(r, h["burst"], t0, t1, f, OBW_HZ[h["mode"]]), log10_p=lp,
                      group=hash(h["bits"].tobytes()), stats={"mode": h["mode"], "beam": h["kind"] == "beam", "n_err": h["n_err"]}, **kw)


def bound_of(events: list, search: dict) -> float | None:
    """The weaker of the two bounds of the module docstring, over the events of different content."""
    es = list({e.group if e.group is not None else id(e): e for e in events}.values())
    if not es:
        return None
    k = sum(1 for e in es if not e.stats.get("beam"))
    other = -8 * LOG10_2 + k * LOG10_H if k else -16 * LOG10_2
    return max(poisson_bound([e.log10_p for e in es], float(search.get("n", 1))), other)


class ZwaveVerifier(fr.DeviceRows, Verifier):
    """Z-Wave R1, R2 (908.4 MHz) and R3 (916 MHz): preamble, start of frame, a header that fits the packet."""

    waveform_id = WAVEFORM_ID
    name = "Z-Wave (ITU-T G.9959)"
    bandwidth_hz = 250e3
    oversample = 2.0
    centre_rule = "set:908.41e6,916.0e6:0.3e6"
    min_snr_db = 0.0
    min_duration_s = 0.0
    signature = (f"preamble 0x55 (23 bits, <= {PRE_MAX_ERR} wrong) and start of frame 0xF0 at 9.6 (Manchester), 40 or 100 kbit/s 2-FSK, followed by a header whose length byte ends "
                 "at the end of the packet, or by the beam tag")
    false_alarm = ("the weaker of (N p)^k / k! for random bits (N windows inside the bursts x places, 10^-11.9 a window without an error and with a fitting header) and 2^-8 h^k for another packet radio "
                   "with an alternating preamble (h = 2.0e-3: length, header type, source node); frames of equal content, but for a fifth of their bits, count once")
    sources = ("ITU-T G.9959 (01/2015) 7.1.2, 7.1.3, 8.1.3", "baol/waving-z wavingz.h", "andersesbensen/rtl-zwave rtl_zwave.cpp")
    evidence_form = "events"
    extent = Extent(DECODED, 0.0, "the data rate: 99 % of the power at 9.6, 40 or 100 kbit/s", BURST, "the burst its frame lies in, preamble included")
    occupied_hz = 160e3
    row_bytes_factor = 14.0

    def bound_events(self, events, search):
        return bound_of(events, search) if events else None

    def rows_on_device(self, X, nv, fs, rows):
        out: list = [None] * len(rows)
        for f in PLANS:
            ids = [i for i, r in enumerate(rows) if plan_of(r.fc)[0] == f]
            if ids:
                st = pk.state([X[i] for i in ids], np.asarray(nv)[ids], fs, PLANS[f])
                for j, (i, hs) in enumerate(zip(ids, search(st))):
                    out[i] = self._result(st, j, hs, rows[i].fc)
        return out

    def verify_iq(self, iq, fs, fc):
        if on_gpu(iq):
            return self.one_row(iq, fs, fc)
        st = pk.state([iq], [len(iq)], fs, plan_of(fc)[1])
        return self._result(st, 0, search(st)[0], fc)

    def _result(self, st, r, hits, fc):
        n = sum(st.windows(r, m, 32) for m in st.plan.modes)
        events = [replace(frame_event(st, r, h, fc), group=k) for h, k in zip(hits, alike([h["bits"] for h in hits]))]
        size = {"n": int(n)}
        pfa = self.bound_events(events, size)
        by: dict = {}
        for h in hits:
            by[(h["mode"], h["kind"])] = by.get((h["mode"], h["kind"]), 0) + 1
        meas = {"frames": sum(1 for h in hits if h["kind"] == "frame"), "beams": sum(1 for h in hits if h["kind"] == "beam"), "windows": int(n), "bursts": len(st.start[r]),
                "rates": {f"{RATES[k] / 1e3:g} kbit/s": sum(v for (q, _), v in by.items() if q == k) for k in sorted({q for q, _ in by})}}
        if hits:
            meas["deviation_hz"] = round(float(np.median([h["dev_hz"] for h in hits])))
            meas["carrier_offset_hz"] = round(float(np.median([st.carrier(r, h["mode"], h["burst"]) for h in hits])))
            ev = (f"{meas['frames']} Z-Wave frames and {meas['beams']} beams (" + ", ".join(f"{k} x{v}" for k, v in meas["rates"].items()) + f"): start of frame after the preamble, "
                  f"length byte at the packet's end, deviation {meas['deviation_hz']} Hz, {n} windows, log10 Pfa {pfa:.1f}")
        else:
            ev = f"no Z-Wave frame in {len(st.start[r])} bursts"
        return self.result(pfa, score=float(len(hits)), evidence=ev, measurements=meas, handoff={"windows": int(n), "_packets": hits, "_state": st, "_row_of": r}, events=events, search=size)


VERIFIER = ZwaveVerifier()
