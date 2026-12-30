"""IEEE 802.15.4 SUN FSK (802.15.4g) as Wi-SUN FAN meter and street-light meshes send it in 902-928 MHz, signature: the preamble 0x55.., the start of frame delimiter 0x904E or 0x7A0E, and
a PHY header whose length ends where the packet ends, 2-FSK at 50, 100, 150, 200 or 300 kbit/s.

Stage-2 verifier (conventions in nacw/stage2_verify/base.py) on the packet engine nacw/core/dsp/fsk_packets.py: every burst on its own carrier, soft bits at the five rates of the North
American operating modes (1b, 2a, 3, 4a, 5) from one front end at 1.2 MHz.

  search(st)     windows inside the bursts with 16 preamble bits (at most PRE_MAX_ERR wrong) and one of the two delimiters of uncoded frames (at most SFD_MAX_ERR); then the 16 bits of
                 the PHY header. A hit counts when no mode switch is announced, the reserved bits are 0 and the length (2 to 2047 octets) puts the end of the frame at the end of the burst
                 (-1.5 to +1.5 octets). The frame's bits are read in one more transfer (stage 3 uses them)
  VERIFIER       verified when frames of different content are too many for both alternatives below

False alarm, the weaker of two bounds, k frames of different content:
  random bits    (N p)^k / k!, N = windows of 32 symbols inside the bursts x places over the five rates, p = 6 x 2 V(16, a) V(16, b) / 2^32 x h with the frame's own a and b errors in preamble and
                 delimiter (6: the pairs allowed), h = 2^-3 x 3 / 2048 (header bits, length)
  another 2-FSK transmitter with an alternating preamble, its own sync word the same in every packet: 2 x 2 V(16, b) / 2^16 once, h for every frame
One frame: 10^-8.0 by the second bound, about as much by the first in a burst of its own length.
What it names is the PHY. Every user of it verifies: Wi-SUN FAN, a meter network's own MAC on it, Amazon Sidewalk's FSK. Stage 3 says whether a frame carries Wi-SUN's elements.
Not searched: coded frames (delimiters 0x6F4E, 0x632D; no North American Wi-SUN mode uses them), 4-FSK, the OFDM modes, mode-switch packets.

Sources: IEEE 802.15.4-2020 19.2 by RIOT ieee802154.h (delimiters), contiki-ng prop-mode.c, zephyr ieee802154_cc13xx_cc26xx_subg.c, the Sidewalk specification; modes and channel
plans: SiliconLabs wisun-br-linux ws_regdb.c. See nacw/core/fec/sunfsk.py.
"""
from __future__ import annotations

import math
from dataclasses import replace

import numpy as np

from ...core.backend import on_gpu
from ...core.bits import int_to_bits
from ...core.dsp import fsk_packets as pk
from ...core.dsp import fsk_rows as fr
from ...core.events import alike, span_event
from ...core.extent import BURST, DECODED, Extent
from ...core.fec import sunfsk as fec
from ..base import LOG10_2, Verifier, poisson_bound

WAVEFORM_ID = "wisun_sun_fsk_900"

RATES = {"50k": 50e3, "100k": 100e3, "150k": 150e3, "200k": 200e3, "300k": 300e3}
PLAN = pk.Plan(1.2e6, (pk.Mode("50k", 24, 6, 55e3), pk.Mode("100k", 12, 6, 80e3), pk.Mode("150k", 8, 8, 115e3), pk.Mode("200k", 6, 6, 150e3), pk.Mode("300k", 4, 4, 210e3)),
               pre_cut=230e3, smooth_s=0.05e-3, min_len_s=0.8e-3)
WIDTH_HZ = {"50k": 100e3, "100k": 150e3, "150k": 225e3, "200k": 300e3, "300k": 450e3}
OBW_HZ = {"50k": 91e3, "100k": 116e3, "150k": 165e3, "200k": 218e3, "300k": 320e3}      # occupied: 99 % of the power of frames built to the standard
SFDS = (0x904E, 0x7A0E)
PRE_MAX_ERR, SFD_MAX_ERR = 2, 1
PATTERNS = np.stack([np.concatenate([np.resize(np.array([0, 1], dtype=np.uint8), 16), int_to_bits(s, 16)]) for s in SFDS])
SYNC, PHR = 32, 16
END_SLACK = (-12, 12)                          # bits the burst may end before / after the frame
N_LENGTHS = 3
LOG10_H = math.log10(N_LENGTHS / 2048) - 3 * LOG10_2
_v = lambda n, e: sum(math.comb(n, i) for i in range(e + 1))  # noqa: E731


def sync_log10_p(pre_err: int, sfd_err: int) -> float:
    """log10 P(32 random bits are as near to one of the two patterns), times the pairs of errors allowed."""
    return math.log10((PRE_MAX_ERR + 1) * (SFD_MAX_ERR + 1) * 2 * _v(16, pre_err) * _v(16, sfd_err)) - 32 * LOG10_2


def other_log10_p(sfd_err: int) -> float:
    """log10 P(another transmitter's sync word is as near to one of the two delimiters)."""
    return math.log10((SFD_MAX_ERR + 1) * 2 * _v(16, sfd_err)) - 16 * LOG10_2


def search(st: pk.State) -> list[list[dict]]:
    """Per row, the frames: {mode, sample (of the pattern), n_err, burst, sfd, start (sample of the PSDU), phr, bits (as sent), dev_hz}."""
    hits = [(r, h) for r, hs in enumerate(pk.find(st, {m.name: (PATTERNS, PRE_MAX_ERR + SFD_MAX_ERR) for m in st.plan.modes})) for h in hs]
    out: list[list[dict]] = [[] for _ in st.n]
    good = []
    for (r, h), v in zip(hits, pk.read(st, [(r, h["mode"], h["sample"], SYNC + PHR) for r, h in hits])):
        if np.isnan(v).any():
            continue
        b = (v > 0).astype(np.uint8)
        e = b[:SYNC] != PATTERNS[h["pat"]]
        p = fec.phr(b[SYNC:])
        m = st.plan.mode(h["mode"])
        start = h["sample"] + (SYNC + PHR) * m.sps
        left = (int(st.end[r][h["burst"]]) - start) / m.sps - 8 * p["length"]
        if (e[:16].sum() > PRE_MAX_ERR or e[16:].sum() > SFD_MAX_ERR or p["mode_switch"] or p["reserved"] or p["length"] < 3
                or not END_SLACK[0] <= left <= END_SLACK[1]):
            continue
        h.update(start=start, phr=p, errs=(int(e[:16].sum()), int(e[16:].sum())), sfd=f"{SFDS[h['pat']]:04X}", dev_hz=float(np.percentile(np.abs(v), 80.0)))
        good.append((r, h))
    # one frame may pass at two rates with a common divisor: the wider eye relative to its own rate is the frame's
    for (r, h), v in zip(good, pk.read(st, [(r, h["mode"], h["start"], 8 * h["phr"]["length"]) for r, h in good])):
        h["bits"] = (np.nan_to_num(v) > 0).astype(np.uint8)
        same = [x for x in out[r] if x["burst"] == h["burst"] and abs(x["start"] - h["start"]) < 2 * st.plan.mode(h["mode"]).sps]
        if not same:
            out[r].append(h)
    return out


def frame_event(st: pk.State, r: int, h: dict, fc: float, **kw):
    """The event of one frame: from its last 16 preamble bits to its FCS, on its own carrier."""
    m = st.plan.mode(h["mode"])
    b = h["start"] + 8 * h["phr"]["length"] * m.sps
    t0, t1, f = h["sample"] / st.fs, b / st.fs, fc + st.carrier(r, h["mode"], h["burst"])
    return span_event(t0, t1, f, WIDTH_HZ[h["mode"]], kw.pop("kind", "frame"), emission=st.on_air(r, h["burst"], t0, t1, f, OBW_HZ[h["mode"]]), log10_p=sync_log10_p(*h["errs"]) + LOG10_H,
                      group=hash(h["bits"].tobytes()), stats={"mode": h["mode"], "n_err": h["n_err"], "sfd_err": h["errs"][1]}, **kw)


def bound_of(events: list, search: dict) -> float | None:
    """The weaker of the two bounds of the module docstring, over the events of different content."""
    es = list({e.group if e.group is not None else id(e): e for e in events}.values())
    if not es:
        return None
    return max(poisson_bound([e.log10_p for e in es], float(search.get("n", 1))), other_log10_p(min(int(e.stats.get("sfd_err", SFD_MAX_ERR)) for e in es)) + len(es) * LOG10_H)


class SunFskVerifier(fr.DeviceRows, Verifier):
    """802.15.4 SUN FSK: preamble, start of frame delimiter and a PHY header that fits the packet, at five rates."""

    waveform_id = WAVEFORM_ID
    name = "IEEE 802.15.4 SUN FSK (Wi-SUN)"
    bandwidth_hz = 500e3
    oversample = 1.6
    centre_rule = "box"
    min_snr_db = 0.0
    min_duration_s = 0.0
    signature = (f"16 preamble bits 0x5555 (<= {PRE_MAX_ERR} wrong) and the delimiter 0x904E or 0x7A0E (<= {SFD_MAX_ERR}) at 50, 100, 150, 200 or 300 kbit/s 2-FSK, followed by a PHY header "
                 "whose length ends at the end of the packet")
    false_alarm = ("the weaker of (N p)^k / k! for random bits (N windows inside the bursts x places over five rates, 10^-12.3 a window without an error and with a fitting header) and 10^-4.2 h^k for another "
                   "packet radio with an alternating preamble (h = 1.8e-4: header bits, length); frames of equal content, but for a fifth of their bits, count once")
    sources = ("IEEE 802.15.4-2020 19.2 (through RIOT ieee802154.h, contiki-ng and zephyr CC13xx drivers)", "Amazon Sidewalk specification 1.0 rev A.2 (SubG-FSK)",
               "SiliconLabs wisun-br-linux ws_regdb.c")
    evidence_form = "events"
    extent = Extent(DECODED, 0.0, "the data rate: 99 % of the power at 50 to 300 kbit/s", BURST, "the burst its frame lies in, preamble included")
    occupied_hz = 450e3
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
        n = sum(st.windows(r, m, SYNC) for m in st.plan.modes)
        events = [replace(frame_event(st, r, h, fc), group=k) for h, k in zip(hits, alike([h["bits"] for h in hits]))]
        size = {"n": int(n)}
        pfa = self.bound_events(events, size)
        rates = {k: sum(1 for h in hits if h["mode"] == k) for k in RATES if any(h["mode"] == k for h in hits)}
        meas = {"frames": len(hits), "windows": int(n), "bursts": len(st.start[r]), "rates": {f"{RATES[k] / 1e3:g} kbit/s": c for k, c in rates.items()}}
        if hits:
            meas["deviation_hz"] = round(float(np.median([h["dev_hz"] for h in hits])))
            meas["carrier_offset_hz"] = round(float(np.median([st.carrier(r, h["mode"], h["burst"]) for h in hits])))
            ev = (f"{len(hits)} SUN FSK frames (" + ", ".join(f"{k} x{c}" for k, c in meas["rates"].items()) + "): delimiter " + " / ".join(sorted({h["sfd"] for h in hits}))
                  + f" after the preamble, PHY header length at the packet's end, deviation {meas['deviation_hz']} Hz, {n} windows, log10 Pfa {pfa:.1f}")
        else:
            ev = f"no SUN FSK frame in {len(st.start[r])} bursts"
        return self.result(pfa, score=float(len(hits)), evidence=ev, measurements=meas, handoff={"windows": int(n), "_packets": hits, "_state": st, "_row_of": r}, events=events, search=size)


VERIFIER = SunFskVerifier()
