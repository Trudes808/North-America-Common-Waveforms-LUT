"""Enhanced ShockBurst and ShockBurst (Nordic nRF24, nRF5 and compatible chips: wireless mice, keyboards, presenters, development kits, toys), signature: several frames that carry one address and
whose CRC holds over address, control field and payload, each with a length field that ends the frame where its burst ends; GFSK at 2 Mbit/s, 1 Mbit/s or 250 kbit/s.

Stage-2 verifier (conventions in nacw/stage2_verify/base.py) on nacw/core/dsp/esb.py. There is no sync word, and the address is the link's own, so the check is the search: this verifier needs what a
demodulator needs, and stage 3 reads what it found.

False alarm: `tried` checks are made (every preamble-like place in a burst, 4 phases, 3 rates, address of 3, 4 or 5 octets, 2 lengths of CRC, with and without a control field); a check passes on random
bits with 2^-16 (2^-8), so
    P(k frames of one address) <= 3 tried 2^-c C(same - 1, k - 1) 2^-c(k - 1),      `same` the bursts in which that address was checked, 3 for the kinds of frame,
where k counts only what passes independently: the check is linear, so frames of one length count by the rank of their differences (esb.independent). A sender with a constant header and a check of its
own gets the address for nothing and still pays 2^-c for every frame of new content; that is why the address is not counted.
What the bound does not exclude: a sender with the same polynomial, start value, bit order and extent of the check. That is this format. Three senders in the stored recordings have the control field and
the polynomial and another start value; they do not verify (tests).
Sources: Nordic nRF24L01+ product specification v1.0, 6.1 and 7.3 (format, CRC, rates, deviation). The start values and the order of the bits are confirmed on received frames of two devices
(docs/dev/reports, wave 3H).
"""
from __future__ import annotations

import numpy as np

from ...core.backend import on_gpu
from ...core.dsp import esb
from ...core.dsp import fsk_rows as fr
from ...core.events import span_event
from ...core.extent import BURST, DECODED, Extent
from ..base import LOG10_2, VERIFY_MAX_LOG10_PFA, Verifier

WAVEFORM_ID = "nordic_esb_2g4_gfsk"
FIRST_HZ, LAST_HZ, RASTER_HZ = 2401e6, 2482e6, 1e6        # 2400 + n MHz; 2 Mbit/s fills 2 MHz: what 47 CFR 15.247 leaves of the 126 channels
MAX_CHANNELS = 5
KINDS = 3                                                 # ESB with CRC-16, with CRC-8, ShockBurst


def search(sts: list) -> list[esb.Found]:
    return esb.search(sts)


def group_of(f: esb.Frame) -> tuple:
    """In memory only (core.types.Event.group)."""
    return f.layout, f.mode, f.crc, f.address, f.key


def by_group(events: list) -> dict:
    out: dict = {}
    for e in events:
        out.setdefault(e.group, []).append(e)
    return out


def log2_group(events: list, size: dict, known: int = 0) -> tuple[float, int]:
    """(log2 of the chance of these frames of one address, how many count). `known`: the address is one of so many confirmed elsewhere, and its 24 bits or more are worth something."""
    fs = [e.stats["_frame"] for e in events]
    f = fs[0]
    k = esb.independent(fs)
    v = np.log2(KINDS) + esb.log2_chance(k, f.crc, int(size.get(f"tried_{f.layout}_{f.crc}", 1)), int(size.get("same", {}).get(group_of(f), len(fs))))
    if known:
        v += np.log2(known) - 8 * len(f.key)
    return min(float(v), 0.0), k


def frame_event(st, r: int, f: esb.Frame, fc: float, bits: float = 0.0, kind: str = "frame"):
    a, b = st.start[r][f.burst] / st.fs, max(st.end[r][f.burst] / st.fs, f.end / esb.FS)
    return span_event(a, b, fc + st.carrier(r, f.mode, f.burst), esb.WIDTH_HZ[f.mode], kind, log10_p=-f.crc * LOG10_2, bits=bits, group=group_of(f), stats={"_frame": f})


class NordicEsbVerifier(fr.DeviceRows, Verifier):
    """Frames of one address whose CRC holds."""

    waveform_id = WAVEFORM_ID
    name = "Enhanced ShockBurst / ShockBurst (nRF24 family)"
    bandwidth_hz = 2.6e6
    oversample = 1.6
    centre_rule = f"raster:{RASTER_HZ}:{FIRST_HZ}"
    min_snr_db = 0.0
    signature = "frames of one address (3 to 5 octets) whose CRC-16 or CRC-8 holds over address, control field and payload and whose length field ends them with their burst; GFSK at 2 Mbit/s, 1 Mbit/s or 250 kbit/s"
    false_alarm = "3 tried 2^-c C(same - 1, k - 1) 2^-c(k - 1): every check made for the first frame, every check at its address for each further frame of independent content"
    sources = ("Nordic nRF24L01+ product specification v1.0, 7.3", "received frames: docs/dev/reports, wave 3H")
    extent = Extent(DECODED, 0.0, "the rate of each frame: 2.0 MHz at 2 Mbit/s, 1.0 at 1 Mbit/s, 0.8 at 250 kbit/s (largest 20 dB bandwidth, radio table of the nRF24L01+ product specification; no 99 % figure)",
                    BURST, "from the measured rise of the burst, its 13 to 50 us of plain carrier included, to its measured end, which the length field confirms")
    evidence_form = "events"
    occupied_hz = 2e6
    row_bytes_factor = 12.0
    extra_try = True                   # its record is tied with Bluetooth, Wi-Fi and 802.15.4 records, whose verifiers must not lose their try to it: pipeline.cascade.uses_try
    search_constants = ("same",)

    def centres(self, em, cand=None):
        """The channels of the raster inside the box, at most five: a box over more of the band is the channel search's (pipeline.emitters._pulsed)."""
        half = 0.5 * (em.bw + RASTER_HZ)
        lo, hi = max(em.fc - half, FIRST_HZ), min(em.fc + half, LAST_HZ)
        cs = [RASTER_HZ * k for k in range(int(np.ceil(lo / RASTER_HZ)), int(np.floor(hi / RASTER_HZ)) + 1)]
        cs = [f for f in cs if abs(f - em.source.fc) + 0.5 * self.bandwidth_hz <= 0.5 * em.source.rate]
        return sorted(cs, key=lambda f: abs(f - em.fc))[:MAX_CHANNELS]

    def bound_events(self, events, search):
        return min((log2_group(es, search)[0] for es in by_group(events).values()), default=None) * LOG10_2 if events else None

    def bound_linked(self, events, search, known, n_known):
        v = [log2_group(es, search, max(int(n_known), 1))[0] for g, es in by_group(events).items() if g in known]
        return min(v) * LOG10_2 if v else None

    def rows_on_device(self, X, nv, fs, rows):
        sts = esb.states(X, nv, fs)
        return [self._result(sts, r, f, rows[r].fc) for r, f in enumerate(search(sts))]

    def verify_iq(self, iq, fs, fc):
        if on_gpu(iq):
            return self.one_row(iq, fs, fc)
        sts = esb.states([iq], [len(iq)], fs)
        return self._result(sts, 0, search(sts)[0], fc)

    def _result(self, sts, r, found, fc):
        st_of = {m.name: st for st in sts for m in st.plan.modes}
        size = {f"tried_{a}_{c}": int(v) for (a, c), v in found.tried.items()}
        size["same"] = {group_of(g[0]): max(int(found.same[i]), len(g)) for i, g in enumerate(found.groups)}
        per = [[frame_event(st_of[f.mode], r, f, fc) for f in g] for g in found.groups]
        good = [es for es in per if log2_group(es, size)[0] * LOG10_2 <= VERIFY_MAX_LOG10_PFA]      # the others are what so many checks pass by chance
        events = sorted((e for es in good for e in es), key=lambda e: e.t0) if good else min(per, key=lambda es: log2_group(es, size)[0], default=[])
        pfa = self.bound_events(events, size)
        bursts, tried = max(len(st.start[r]) for st in sts), sum(found.tried.values())
        fs_ = [e.stats["_frame"] for e in events]
        meas = {"frames": len(fs_) if good else 0, "addresses": len(good), "bursts": bursts, "checks": tried}
        if good:
            meas["rates"] = {m: k for m in esb.RATE if (k := sum(f.mode == m for f in fs_))}
            meas["deviation_hz"] = round(float(np.median([f.dev_hz for f in fs_])))
            ev = (f"{len(fs_)} {'Enhanced ShockBurst' if fs_[0].layout == 'ESB' else 'ShockBurst'} frames (" + ", ".join(f"{m} x{k}" for m, k in meas["rates"].items())
                  + f") of {len(good)} address{'es' if len(good) > 1 else ''}, contents that count {max(log2_group(es, size)[1] for es in good)}, CRC-{fs_[0].crc} holds; {tried} checks in {bursts} bursts, log10 Pfa {pfa:.1f}")
        else:
            ev = f"no address with frames whose check holds; {tried} checks in {bursts} bursts"
        return self.result(pfa, score=float(meas["frames"]), evidence=ev, measurements=meas, handoff={"_events": events, "_size": size, "checks": tried}, events=events, search=size)


VERIFIER = NordicEsbVerifier()
