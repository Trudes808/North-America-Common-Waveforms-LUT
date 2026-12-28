"""The OFDM PHY of IEEE 802.11-2020 clause 17 at 10 MHz channel spacing (half clock): what `dsrc_80211p` (5.9 GHz) and `public_safety_4940` (4.9 GHz) share.

Every time of the 20 MHz PHY is doubled and every frequency halved, and nothing else changes: symbols of 8 us, guard interval 1.6 us, sub-carriers 156.25 kHz apart, 3 to 27 Mbit/s under
the same eight RATE codes. So the band is cut 10 MHz wide and handed to the shared Wi-Fi front end (`ppdu`) as if it had been sampled SLOW times as fast, and the events are put back, as
`wifi_ofdm_5mhz` does for the quarter clock. Nothing of the shared engine is changed for it.

    fe = search(iq, fs)                    # the frames of one 10 MHz cut, in the time of a 20 MHz channel
    HalfClockVerifierPart, HalfClockDecodePart      mixed in before Verifier / Demodulator; the waveform's file gives the channels

**The bound** (`bound`), over the k frames that pass, each with L-SIG (parity 1, RATE valid 1, reserved 1, tail 6: 9 bits) and the 9 reserved SERVICE bits zero behind the descrambler:
  A  noise, or an emission that is not of this PHY and clock (a 20 MHz frame is one): (N_lsig 2^-18)^k / k!, N_lsig the L-SIG decoded in the whole search.
  B  a later format at half clock with a right L-SIG (HT, NGV): only the SERVICE bits stand against it, (N_low 2^-9)^k / k!. Every later format sends the lowest RATE code in its L-SIG
     (802.11-2020 19.3.9.3.5, 21.3.8.2.4), so B is about the frames at that code alone, N_low of them.
  All frames together are bounded by max(A(k), B(k)); the k' frames at the other seven codes alone by A(k'). The better of the two is stated, doubled for having two.
One frame at 3 Mbit/s therefore verifies nothing; one at 6 Mbit/s, the usual rate of vehicles, verifies alone (10^-5.1 for one L-SIG decoded).

**Confirmed**: the CRC-32 of a whole frame, 32 bits net of log2 C(frames tried, passed). A frame of one repeated octet never counts (`psdu._constant`), nor a scrambler state of zero.

**What leaves**: channel width, rates, lengths, counts, the carrier offset. A decoded frame stays in memory until its check is done; its header is not parsed, and no address, no position
and no body is read, returned or written: vehicles' messages carry where they are.
"""
from __future__ import annotations

import math
import time
from collections import Counter
from dataclasses import replace

import numpy as np

from ..backend import xp_of
from ..events import constant, copies, distinct
from ..types import DemodResult, Payload
from . import ofdm_demod, ofdm_verify, ppdu, psdu

GROUP = "non_ht"
SLOW = 2
WIDTH_MHZ = 10.0
OCCUPIED_HZ = 2 * ofdm_verify.OCCUPIED_HALF_HZ / SLOW
LOWEST = 6                             # the RATE code every later format sends (its rate at the 20 MHz clock)
MAX_CENTRES, MAX_PSDUS = 16, 256
CONFIRM_BITS = 24.0
LOG10_2 = math.log10(2.0)
A_BITS, B_BITS = ofdm_verify.BITS_A[GROUP], ofdm_verify.BITS_B[GROUP]


def centres(channels: tuple, step_hz: float, fc: float, bw: float) -> list:
    """The channels a box may hold: inside it less half a channel's occupied width, and at least the nearest; nearest first."""
    tol = max(0.5 * bw - 4e6, 0.5 * step_hz + 1.0)
    return sorted((c for c in channels if abs(c - fc) <= tol), key=lambda c: (abs(c - fc), c))[:MAX_CENTRES]


def search(iq, fs: float) -> ppdu.Ppdus:
    """The frames of one 10 MHz cut, in the time of a 20 MHz channel (kept per array)."""
    return ofdm_verify.cached_front_end(iq, fs * SLOW)


def put_back(events: list, fc: float) -> list:
    """Events of the front end in the signal's own time and frequency."""
    f = lambda x: None if x is None else fc + (x - fc) / SLOW                                    # noqa: E731
    return [replace(e, t0=e.t0 * SLOW, t1=e.t1 * SLOW, f_lo=f(e.f_lo), f_hi=f(e.f_hi),
                    emission=None if e.emission is None else (e.emission[0] * SLOW, e.emission[1] * SLOW, f(e.emission[2]), f(e.emission[3]))) for e in events]


def front_ends(X, fs: float, rows: list) -> list:
    """`search` of every row of a stage call: on the device engine one front end call over the rows of one length, on the host each row alone (the exact reference)."""
    from ..lte.rows import device_engine
    xs = [x if not r.n_valid or len(x) == r.n_valid else x[: r.n_valid] for x, r in zip(X, rows)]
    if not device_engine() or len(xs) == 1:
        return [search(x, fs) for x in xs]
    out: list = [None] * len(xs)
    lens: dict = {}
    for i, x in enumerate(xs):
        lens.setdefault(len(x), []).append(i)
    for ids in lens.values():                                    # (run_rows keeps a call within MAX_BATCH_BYTES by row_bytes_factor)
        for i, fe in zip(ids, ppdu.front_end(xp_of(xs[ids[0]]).stack([xs[i] for i in ids]), fs * SLOW).split()):
            out[i] = fe
    return out


# ------------------------------------------------------------------------------------------ stage 2
def bound(k: int, k_high: int, n_lsig: int, n_low: int) -> float | None:
    """log10 of the false-alarm bound of k frames, k_high of them above the lowest rate (module docstring). None for none."""
    if k <= 0:
        return None
    tail = ofdm_verify.log10_poisson_tail
    noise = math.log10(max(n_lsig, 1)) - A_BITS * LOG10_2
    every = tail(noise, k)
    if k > k_high:
        every = max(every, tail(math.log10(max(n_low, 1)) - B_BITS * LOG10_2, k - k_high))
    return min(0.0, min(every, tail(noise, k_high) if k_high else 0.0) + LOG10_2)


def bound_events(events: list, search: dict) -> float | None:
    return bound(len(events), sum(1 for e in events if e.stats.get("code", LOWEST) != LOWEST), int(search["n_lsig"]), int(search["n_low"]))


def lengths_of(v) -> dict:
    v = np.asarray(v)
    return {"min": int(v.min()), "median": int(np.median(v)), "max": int(v.max())} if v.size else {}


class HalfClockVerifierPart:
    bandwidth_hz = 1e6 * WIDTH_MHZ
    oversample = 1.0
    min_snr_db = 0.0
    centre_rule = "box"                # centres() below
    channels_hz: tuple = ()
    step_hz = 10e6
    occupied_hz = OCCUPIED_HZ
    evidence_form = "events"
    all_channels = True
    rows_native = True
    row_bytes_factor = ofdm_verify.FE_ROW_BYTES_FACTOR

    def centres(self, em, cand=None):
        return centres(self.channels_hz, self.step_hz, em.fc, em.bw)

    def bound_events(self, events, search):
        return bound_events(events, search)

    def verify_rows(self, X, fs, rows):
        return [self.judge(fe, r.fc) for fe, r in zip(front_ends(X, fs, rows), rows)]

    def judge(self, fe, fc: float):
        """One cut's result from its front end (host work)."""
        ev = ofdm_verify.format_evidence(fe, GROUP)
        events = put_back(ofdm_verify.ppdu_events(fe, ev["idx"], fc, log10_p=-A_BITS * LOG10_2), fc)
        code = fe.hval("lsig", "rate_mbps") if fe.n else np.zeros(0, int)
        for e, i in zip(events, ev["idx"]):
            e.stats["code"] = int(code[i])
        search = {"n_lsig": ev["n_lsig"], "n_class": ev["n_class"], "n_low": int((code[ev["idx_class"]] == LOWEST).sum()) if ev["idx_class"] else 0}
        pfa = bound_events(events, search)
        meas = {"ppdus": int(fe.n), "plateaus": int(fe.n_candidates), "lsig_decodes": ev["n_lsig"], "in_class": ev["n_class"], "passed": ev["k"]}
        if events:
            i = np.asarray(ev["idx"])
            rates = Counter(float(r) / SLOW for r in code[i].tolist())
            meas.update(width_mhz=WIDTH_MHZ, rates_mbps=dict(sorted(rates.items())), octets=lengths_of(fe.hval("lsig", "length")[i]),
                        snr_db_median=round(float(np.median(fe.host("snr_db")[i])), 1), cfo_hz_median=round(float(np.median(fe.host("cfo_hz")[i])) / SLOW))
            evid = (f"{ev['k']} frames of 10 MHz channel spacing at {', '.join(f'{r:g}' for r in sorted(rates))} Mbit/s (L-SIG and SERVICE reserved bits) of {ev['n_class']} non-HT, "
                    f"{ev['n_lsig']} L-SIG decoded; log10 Pfa {pfa:.1f}")
        else:
            evid = f"no frame of 10 MHz channel spacing ({fe.n_candidates} L-STF plateaus, {ev['n_lsig']} passed the L-LTF tests, {ev['n_class']} non-HT L-SIG)"
        return self.result(pfa, score=float(ev["k"]), evidence=evid, measurements=meas, handoff={"_fe": fe, "channel_mhz": round(fc / 1e6, 3)}, events=events, search=search)


# ------------------------------------------------------------------------------------------ stage 3
class HalfClockDecodePart:
    bandwidth_hz = HalfClockVerifierPart.bandwidth_hz
    oversample = 1.0
    min_snr_db = 0.0
    centre_rule = "box"
    channels_hz: tuple = ()
    step_hz = 10e6
    evidence_form = "events"
    all_channels = True
    rows_native = True
    row_bytes_factor = ofdm_demod.DecodeRows.row_bytes_factor

    def centres(self, em, ver=None):
        ch = self.verified_channels(ver)
        return ch if ch is not None else centres(self.channels_hz, self.step_hz, em.fc, em.bw)

    def check_events(self, events, search):
        """The frames' check, a frame sent again once (2026-12-28)."""
        return ofdm_demod.check_events([replace(e, group="fcs") for e in distinct(events)], search, CONFIRM_BITS)

    @staticmethod
    def handed(ver, fc: float, fs: float):
        """The verifier's front end of this very cut, or None."""
        from ...stage3_demod.base import usable_handoff
        return (usable_handoff(ver, fc, fs) or {}).get("_fe")

    def demod_rows(self, X, fs, rows):
        t0 = time.time()
        fes = [self.handed(r.ver, r.fc, fs) for r in rows]
        need = [i for i, fe in enumerate(fes) if fe is None]
        if need:
            for i, fe in zip(need, front_ends([X[i] for i in need], fs, [rows[i] for i in need])):
                fes[i] = fe
        return self.read(fes, [r.fc for r in rows], t0)

    def read(self, fes: list, fcs: list, t0: float) -> list:
        """The check of every frame of every front end, in one decode."""
        idx = [ofdm_verify.format_evidence(fe, GROUP)["idx"][:MAX_PSDUS] for fe in fes]
        return [self.judge(fe, fc, res, t0) for fe, fc, res in zip(fes, fcs, psdu.decode_many(list(zip(fes, idx))))]

    def judge(self, fe, fc: float, res: list, t0: float) -> DemodResult:
        d = DemodResult(self.waveform_id)
        ok = [r for r in res if any(not constant(m) for m in r.mpdus)]                # (a frame of one repeated octet does not count, 2026-12-28: whether its check does or not)
        d.n_ok, d.n_tried = len(ok), sum(r.n_fcs_tried for r in res)
        d.events = put_back(ofdm_verify.ppdu_events(fe, [r.index for r in ok], fc, kind="frame", bits=32.0), fc)
        for e, r in zip(d.events, ok):
            e.group = hash(tuple(r.mpdus))                         # tells copies apart, in memory only
        d.search = dict.fromkeys(("fcs_tried", "tried"), d.n_tried - copies(d.events))
        d.integrity_bits, d.ok, d.weak = self.check_events(d.events, d.search)
        d.fields = {"channel_mhz": round(fc / 1e6, 3)}
        d.encryption = "not read: neither the header nor the body of a frame is looked at"
        if d.ok:
            tried, passed = Counter(float(r.rate.split()[0]) / SLOW for r in res), Counter(float(r.rate.split()[0]) / SLOW for r in ok)
            table = {f"{r:g} Mbit/s": f"{passed[r]}/{n}" for r, n in sorted(tried.items())}
            d.fields.update(width_mhz=WIDTH_MHZ, frames_ok=d.n_ok, frames_tried=d.n_tried, fcs_per_rate=table, octets=lengths_of([r.psdu_len for r in ok]))
            d.payload, d.variant, d.depth = Payload.UNKNOWN, "10MHz", "D2"
            d.evidence = f"frame check sequence CRC-32 right on {d.n_ok} of {d.n_tried} frames of 10 MHz channel spacing ({d.integrity_bits:.0f} bits net): " + ", ".join(f"{k} {v}" for k, v in table.items())
        else:
            d.payload, d.depth = Payload.NOT_ATTEMPTED, "D1" if res else ""
            d.evidence = f"no frame check sequence right among {d.n_tried} frames"
        d.seconds = time.time() - t0
        return d


__all__ = ["SLOW", "GROUP", "CONFIRM_BITS", "centres", "search", "put_back", "front_ends", "bound", "bound_events", "HalfClockVerifierPart", "HalfClockDecodePart"]
