"""Wi-Fi HaLow (IEEE 802.11ah, the S1G PHY, 902 to 928 MHz), signature: the S1G preamble at 31.25 kHz spacing and its SIG field.

Stage-2 verifier (conventions in nacw/stage2_verify/base.py) on the front end nacw/core/wifi/s1g.py, which runs the library's Wi-Fi engine at a tenth of its clock.

  search(X, fs)  per 2 MHz channel of the US raster: short and long PPDUs of 2 MHz and wider on it, 1 MHz PPDUs on either half; STF plateau, LTF1 that repeats over a compact channel, the constellation
                 of the format (QBPSK QBPSK / QBPSK BPSK / BPSK), then SIG: CRC-4, six tail bits, the bits the standard fixes, no value outside the tables, few corrected decisions
  VERIFIER       the weaker of two bounds, k PPDUs with different SIG fields (one content counts once) among N SIG fields decoded:
    random bits          (N p)^k / k!, p = the code words that would pass, each with the ball of the errors found, over all words of the field's 96 or 144 coded bits: 10^-14 where nothing was corrected
    another OFDM sender  (N p)^k / k!, for one that uses this clock, code, interleaver and constellation order with other contents: p = 2^-(10 + fixed bits), times the share of LENGTH values that end
                         where the power falls, when it does
A CRC-4 alone cannot confirm; stage 3 confirms by the frame check sequence of a decoded frame.

Sources: nacw.core.wifi.s1g; US channel plan: IEEE 802.11-2020 annex E (centre = 902 MHz + 0.5 MHz x channel number: 1 MHz channels odd, 2 MHz 2, 6, .. 50, 4 MHz 8, 16, .. 48, 8 MHz 12, 28, 44).
"""
from __future__ import annotations

from collections import Counter

import numpy as np

from ...core.backend import xp_of
from ...core.extent import BURST, DECODED, Extent
from ...core.events import span_event
from ...core.wifi import s1g
from ..base import Verifier, poisson_bound

WAVEFORM_ID = "wifi_halow_80211ah"
FIRST_HZ, STEP_HZ, N_CHANNELS = 903e6, 2e6, 13
CHANNELS = tuple(FIRST_HZ + STEP_HZ * k for k in range(N_CHANNELS))
SLACK_HZ = 0.2e6                       # of a channel must lie in the box


def wide_centre(fc: float, mhz: int) -> float | None:
    """The centre of the 4, 8 or 16 MHz channel that holds the 2 MHz channel at fc; None off the raster and for the channel at 903 MHz, which lies in none."""
    j = (fc - FIRST_HZ) / STEP_HZ
    if mhz == 2:
        return fc
    if abs(j - round(j)) > 1e-3 or not 1 <= round(j) < N_CHANNELS:
        return None
    n = mhz // 2
    c = FIRST_HZ + STEP_HZ * (1 + (round(j) - 1) // n * n + (n - 1) / 2)
    return c if c + 0.5e6 * mhz <= 928e6 + 1 else None


def search(X, fs: float) -> list[s1g.Found]:
    return s1g.front_end(X, fs)


def ppdu_event(p: s1g.Ppdu, fc: float, **kw):
    c = fc + p.offset_hz if p.mhz == 1 else wide_centre(fc, p.mhz)
    t0, t1 = p.start / s1g.FS, max(p.end, p.start + 400) / s1g.FS
    stats = {"other": s1g.log10_other_ofdm(p), **kw.pop("stats", {})}
    lo_hi = {} if c is not None and (p.mhz == 1 or not (p.ndp or p.sig.get("mu"))) else {"emission": (t0, t1, None, None)}      # an NDP of 2 MHz or more does not state its width here
    return span_event(max(t0, 0.0), t1, (fc if c is None else c) + p.cfo_hz, s1g.OCCUPIED_HZ[p.mhz if c is not None else 2], kw.pop("kind", "PPDU"), log10_p=s1g.log10_random_sig(p),
                      group=kw.pop("group", (p.fmt, p.bits)), stats=stats, **lo_hi, **kw)


def bound_of(events: list, size: dict) -> float | None:
    es = list({e.group: e for e in events}.values())
    if not es:
        return None
    n = float(size.get("n", 1))
    return max(poisson_bound([e.log10_p for e in es], n), poisson_bound([e.stats["other"] for e in es], n))


def measurements(f: s1g.Found) -> dict:
    ps, count = f.ppdus, lambda v: {k: int(n) for k, n in sorted(Counter(v).items())}  # noqa: E731
    m = {"ppdus": len(ps), "sig_decodes": f.n_sigs, "plateaus": f.n_plateaus}
    if ps:
        users = [p for p in ps if not p.ndp and not p.sig.get("mu")]
        m.update(formats=count(p.fmt for p in ps), bw_mhz=count(p.mhz for p in ps if p.mhz == 1 or p in users), mcs=count(p.sig["mcs"] for p in users), ndp=sum(p.ndp for p in ps), aggregated=sum(p.sig["aggregation"] for p in users),
                 short_gi=sum(p.sig["short_gi"] for p in users), ldpc=sum(p.sig["ldpc"] for p in users), streams=count(p.sig["nsts"] + 1 for p in users), travelling_pilots=sum(p.sig["travelling"] for p in users),
                 ends_as_stated=sum(p.ends for p in ps), snr_db_median=round(float(np.median([p.snr_db for p in ps])), 1), cfo_hz_median=round(float(np.median([p.cfo_hz for p in ps]))))
    return m


class HalowVerifier(Verifier):
    """S1G PPDUs of 1 MHz and wider on one 2 MHz channel."""

    waveform_id = WAVEFORM_ID
    name = "Wi-Fi HaLow (IEEE 802.11ah, S1G)"
    bandwidth_hz = 2e6
    oversample = 1.25
    centre_rule = "box"
    min_snr_db = 0.0
    signature = ("S1G preamble (STF, LTF1 at 31.25 kHz spacing) and SIG field: constellation of the format (1 MHz, short, long), CRC-4, tail and fixed bits, at most 14 of 96 (36 of 144) coded bits "
                 "corrected, LENGTH against the packet's end")
    false_alarm = ("the weaker of (N p)^k / k! for random bits (p: the passing code words with the errors found, over all words) and for an OFDM sender of the same clock and code with other contents "
                   "(2^-10 and the fixed bits, times the LENGTH values that fit the end of the packet); N = SIG fields decoded; equal SIG fields count once")
    sources = ("IEEE 802.11-2020 clause 23 (S1G PHY) by its public draft IEEE 802.11-13/0500r0 (P802.11ah/D0.1 clause 24)", '"Decoding IEEE 802.11ah", destevez.net, 2025 (SIG flags as published)', "IEEE 802.11-2020 annex E (US channels)")
    evidence_form = "events"
    extent = Extent(DECODED, 0.0, "the width its preamble and BW field state, on the US channel raster (tones of 31.25 kHz)", BURST, "STF to the end its SIG states")
    all_channels = True
    extra_try = True                   # rare beside the other devices of 902-928 MHz: pipeline.cascade.uses_try
    rows_native = True
    row_bytes_factor = 45.0            # three searches of ppdu.front_end's kind (15 each) a row; to be measured on the device

    def centres(self, em, cand=None):
        """The 2 MHz channels the box reaches into, nearest first."""
        tol = 0.5 * em.bw + 1e6 - SLACK_HZ
        return sorted((c for c in CHANNELS if abs(c - em.fc) <= tol), key=lambda c: abs(c - em.fc))

    def bound_events(self, events, search):
        return bound_of(events, search) if events else None

    def verify_iq(self, iq, fs, fc):
        return self._result(search(iq, fs)[0], fc)

    def row_result(self, x, fs, row):
        return self._with_source(super().row_result(x, fs, row), row)

    def verify_rows(self, X, fs, rows):
        """Rows of one length in one call of the front end (it takes many)."""
        out, groups = [None] * len(rows), {}
        for i, row in enumerate(rows):
            groups.setdefault(int(row.n_valid or len(X[i])), []).append(i)
        for n, ids in groups.items():
            xp = xp_of(X[ids[0]])
            for i, f in zip(ids, search(xp.stack([X[i][:n] for i in ids]), fs)):
                out[i] = self._with_source(self._result(f, rows[i].fc), rows[i])
        return out

    @staticmethod
    def _with_source(r, row):
        if "_found" in r.handoff:                                      # a PPDU of 4 MHz is decoded from a cut of its own channel
            r.handoff.update(_em=row.em, _t_start=float(row.t_start or 0.0))
        return r

    def _result(self, f, fc):
        size = {"n": max(f.n_sigs, 1)}
        events = [ppdu_event(p, fc) for p in f.ppdus]
        pfa, m = self.bound_events(events, size), measurements(f)
        m["channel_mhz"] = round(fc / 1e6, 3)
        if events:
            ev = (f"{len(events)} S1G PPDUs (" + ", ".join(f"{k} x{v}" for k, v in m["formats"].items()) + "; " + ", ".join(f"{k} MHz x{v}" for k, v in m["bw_mhz"].items())
                  + f"), SIG CRC-4, tail and fixed bits right, {m['ends_as_stated']} end where SIG says, of {f.n_sigs} SIG fields decoded; log10 Pfa {pfa:.1f}")
        else:
            ev = f"no S1G PPDU ({f.n_plateaus} STF plateaus, {f.n_sigs} SIG fields decoded)"
        return self.result(pfa, score=float(len(events)), evidence=ev, measurements=m, handoff={"_found": f}, events=events, search=size)


VERIFIER = HalowVerifier()
