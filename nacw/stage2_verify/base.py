"""Stage 2, signature verification: is this emission really the waveform stage 1 thinks it could be?

A verifier tests what only that waveform has: its sync word or preamble (by correlation against the
modulated template), its pilot or reference structure, its exact symbol or chip rate, its frame, slot and
turnaround timing, its deviation or constellation. It does not decode. It answers with a `VerifyResult`
that carries a false-alarm bound and hands stage 3 what it measured (carrier offset, symbol timing, where
the frames start), so the demodulator does not search again.

One file per waveform in `waveforms/`, named by the waveform id, each with a module-level `VERIFIER`.

Conventions every verifier follows (the reference implementation is `waveforms/bluetooth_le.py`):

  * `verify_iq(iq, fs, fc)` works on one band cut around a carrier candidate, NumPy or CuPy (the batched
    primitives of nacw.core.dsp); `verify(em, cand)` (here) loops over the carrier candidates, cutting each band
    once through `Emission.extract_cached` with the demodulator's own band and oversampling, so stage 3 reuses it.
  * `verified` is True only when `log10_pfa <= VERIFY_MAX_LOG10_PFA`. `log10_pfa` bounds the probability that
    noise or another waveform produces the result: pattern length, errors allowed, every position, phase,
    polarity and template searched (`log10_pattern_pfa`); where a threshold is empirical the class states the
    rate measured on noise and on the other waveforms.
  * `handoff`: `fc_hz`, `fs_hz` and what stage 3 needs to decode without searching again (sync positions, bit
    phase, polarity, rate, carrier offset). Keys starting with `_` are in-process only (front-end arrays) and are
    dropped by the cascade once stage 3 has run.
  * `evidence_form` (phase 5F): "events" when the result lists what it found (`VerifyResult.events`: one
    `core.types.Event` per packet / frame / field sync, its time span in the cut, its frequency span, its own
    false-alarm term `log10_p`) and the bound is computed by `bound_events(events, search)` from the events and the
    size of the whole search (`VerifyResult.search`); "window" when the test is a statement about the whole analysed
    window. The file pipeline (nacw.pipeline.attribution) labels a track only from the events inside its own regions,
    with the bound recomputed by the same `bound_events`. Helpers: `poisson_bound` (the (N p)^k / k! form) here,
    `integrity_from` (sum of bits - log2 C(tried, passed)) in the stage-3 base.
"""
from __future__ import annotations

import math
import time

from ..core.channels import centres_for
from ..core.types import Candidate, Emission, Event, Level, OutOfSpan, VerifyResult

VERIFY_MAX_LOG10_PFA = -4.0           # a verifier claims "verified" only below this false-alarm bound
LOG10_2 = math.log10(2.0)


# ------------------------------------------------------------------------------------------ false-alarm bounds
def log10_ball(n: int, e: int) -> float:
    """log10 of the number of n-bit words within Hamming distance e of a given word."""
    return math.log10(sum(math.comb(int(n), i) for i in range(int(e) + 1)))


def log10_pattern_p(n_bits: int, max_err: int) -> float:
    """log10 P(one window of random bits matches an n-bit pattern with at most max_err errors)."""
    return log10_ball(n_bits, max_err) - n_bits * LOG10_2


def log10_poisson_tail(log10_lam: float, k: int) -> float:
    """log10 of the union bound on P(at least k chance events) given log10 of their expected number:
    C(N, k) p^k <= (N p)^k / k!. Capped at 0 (a bound above 1 says nothing)."""
    k = max(int(k), 1)
    return min(0.0, k * log10_lam - math.lgamma(k + 1) / math.log(10))


def log10_pattern_pfa(n_bits: int, max_err: int, n_positions: float, n_hits: int = 1, n_patterns: int = 1) -> float:
    """Bound on P(at least n_hits distinct, non-overlapping windows match one of n_patterns n-bit patterns with at
    most max_err errors) when n_positions windows (every position x phase x polarity) of random bits are searched."""
    lam = math.log10(max(float(n_positions) * n_patterns, 1.0)) + log10_pattern_p(n_bits, max_err)
    return log10_poisson_tail(lam, n_hits)


def poisson_bound(log10_ps, n_positions: float) -> float | None:
    """The Poisson / union form most burst verifiers use, over a set of events: k distinct events among n_positions
    windows searched, event i alone passing with p_i, are bounded by C(N, k) prod p_i <= prod_i (N p_i) / k!
    (log10, capped at 0; None for no event). With one p for every event this is log10_poisson_tail(log10(N p), k),
    i.e. log10_pattern_pfa. A waveform computes its whole-band bound and any track's own subset through it, with the
    N of the whole search, so restricting the events to a track never makes the bound better than the search allows."""
    ps = [float(p) for p in log10_ps if p is not None]
    if not ps:
        return None
    ln = math.log10(max(float(n_positions), 1.0))
    k = len(ps)
    return min(0.0, k * ln + sum(ps) - math.lgamma(k + 1) / math.log(10))


def log10_gauss_q(z: float) -> float:
    """log10 Q(z), the upper tail of a standard normal (asymptotic form for large z)."""
    if z < 5:
        return math.log10(max(0.5 * math.erfc(z / math.sqrt(2)), 1e-300))
    return -0.5 * z * z / math.log(10) - math.log10(z * math.sqrt(2 * math.pi))


def log10_exp_tail(ratio: float) -> float:
    """log10 P(X > ratio * mean) for an exponential (chi-square, 2 degrees of freedom) power bin: -ratio / ln 10."""
    return -float(ratio) / math.log(10)


def log10_gamma_tail(k: int, x: float) -> float:
    """log10 P(sum of k unit-mean exponentials > x) = log10 of the Erlang tail e^-x sum_{i<k} x^i / i!."""
    k = int(k)
    terms = [i * math.log(x) - math.lgamma(i + 1) for i in range(k)] if x > 0 else [0.0]
    mx = max(terms)
    lse = mx + math.log(sum(math.exp(t - mx) for t in terms))
    return min(0.0, (-x + lse) / math.log(10))


# ------------------------------------------------------------------------------------------ base class
class Verifier:
    """Base class. Subclasses set the class attributes and implement `verify_iq` (or `verify` when the default
    carrier-candidate loop does not fit)."""

    waveform_id: str = ""
    name: str = ""

    # what to cut from the source for one carrier candidate (the demodulator's values, so the cut is shared)
    bandwidth_hz: float = 0.0
    oversample: float = 2.0
    centre_rule: str = "box"          # see core.channels.centres_for
    min_snr_db: float = 0.0           # below this the signature cannot be found: skip, do not fail
    min_duration_s: float = 0.0
    cost: float = 1.0                 # relative GPU cost, used to order work inside a time budget
    ceiling: Level | None = None      # the best level this waveform can reach by design (None: derived, see pipeline.ledger)

    # what the catalog table says about this verifier
    signature: str = ""               # the thing that is correlated or measured, in words
    false_alarm: str = ""             # how log10_pfa is bounded (and what was measured, where empirical)
    sources: tuple[str, ...] = ()     # standards the constants come from

    # what the result says about time (phase 5F: the file pipeline labels a track only from its own evidence).
    # "events": verify_iq lists what it found (VerifyResult.events, times relative to its cut, absolute frequencies)
    # and its bound goes through bound_events, so a track's own subset is bounded by the same code; "window": the
    # test is a statement about the whole analysed window (a pilot line, a PSS fold): a track owns it only when it
    # covers most of that window. Every waveform declares one (tests/test_own_evidence.py).
    evidence_form: str = ""
    occupied_hz: float = 0.0          # where one event's energy lies (default bandwidth_hz): the window event's band

    def centres(self, em: Emission, cand: Candidate | None = None) -> list[float]:
        """Carrier centres worth trying for this detector box."""
        return centres_for(self.centre_rule, em.fc, em.bw, em.source.rate)

    def verify_iq(self, iq, fs: float, fc: float) -> VerifyResult:
        """Test the signature in one band (complex baseband at `fs`, carrier nominally at 0 Hz)."""
        raise NotImplementedError

    def bound_events(self, events: list[Event], search: dict) -> float | None:
        """log10 Pfa of a set of this waveform's events found by a search of size `search` (VerifyResult.search). The
        whole-band result and a track's own subset both come from here, with the whole search's penalty. Default: the
        Poisson form over the events' log10_p terms, N = search["n"] (poisson_bound). Waveforms whose bound has another
        form (groups, a binomial tail, extra conditions) override it; None = the subset cannot verify."""
        if self.evidence_form == "window":            # a window result: its window event carries the whole bound
            ps = [e.log10_p for e in events if e.window and e.log10_p is not None]
            return min(ps) if ps else None
        return poisson_bound([e.log10_p for e in events], search.get("n", 1.0)) if events else None

    def bound_linked(self, events: list[Event], search: dict, known: dict, n_known: int) -> float | None:
        """Identity-linked evidence (phase 6B, the file pipeline's box labels; see nacw/pipeline/boxes.py): log10 Pfa of
        these events re-scored against identities (Event.group: a LAP, an access address) confirmed elsewhere in the
        recording, `known` {identity: what the waveform needs to check it} of `n_known` in all; only the events whose
        identity is known count. A packet that must carry one of n_known known identities is far less likely by chance
        than one with any identity. Default: no identity-linked scoring (None)."""
        return None

    def window_event(self, fc: float, t0: float, t1: float, **kw) -> Event:
        """The one event of a "window" result: the analysed window [t0, t1) on the channel at fc."""
        w = self.occupied_hz or self.bandwidth_hz
        return Event(t0, t1, fc - 0.5 * w, fc + 0.5 * w, kind="window", window=True, **kw)

    def place(self, r: VerifyResult, fc: float, t_start: float, n: int, fs: float) -> VerifyResult:
        """Put a verify_iq result into the source: event times move by the cut's start time; a "window" verifier that
        listed none gets one window event over the cut (or over r.search["window_s"] when it analysed less)."""
        if r.events is not None:
            r.events = [e.shifted(t_start) for e in r.events]
        elif self.evidence_form == "window" and r.attempted:
            dur = min(float(r.search.get("window_s", n / fs)), n / fs) if fs else 0.0
            r.events = [self.window_event(fc, t_start, t_start + dur, log10_p=r.log10_pfa)]
        return r

    def verify(self, em: Emission, cand: Candidate | None = None) -> VerifyResult:
        """Try each carrier candidate; return the first verified result, else the one with the lowest bound."""
        t_start = time.time()
        if em.snr_db is not None and em.snr_db < self.min_snr_db:
            r = self.skipped(f"SNR {em.snr_db:.0f} dB")
            r.seconds = time.time() - t_start
            return r
        best: VerifyResult | None = None
        for fc in self.centres(em, cand):
            try:
                iq, fs, ts = em.extract_cached(fc, self.bandwidth_hz, self.oversample)
            except OutOfSpan:
                continue
            if len(iq) < 256 or len(iq) < self.min_duration_s * fs:
                continue
            try:
                r = self.verify_iq(iq, fs, fc)
            except Exception as ex:  # noqa: BLE001  one bad emission must not stop a capture
                r = VerifyResult(self.waveform_id, attempted=True, evidence=f"error {type(ex).__name__}: {str(ex)[:80]}")
            r.attempted = True
            r.handoff.setdefault("fc_hz", fc)
            r.handoff.setdefault("fs_hz", fs)
            self.place(r, fc, float(ts or 0.0), len(iq), fs)
            if best is None or _better(r, best):
                best = r
            if r.verified:
                break
        if best is None:
            best = self.skipped("box centre not on a channel of this waveform")
        best.seconds = time.time() - t_start
        return best

    def result(self, log10_pfa: float | None, score: float = 0.0, evidence: str = "", measurements: dict | None = None,
               handoff: dict | None = None, events: list[Event] | None = None, search: dict | None = None) -> VerifyResult:
        """A VerifyResult whose `verified` follows the bound: log10_pfa <= VERIFY_MAX_LOG10_PFA. `events` (times relative
        to the cut) and `search` are what bound_events needs to bound any subset of them."""
        ok = log10_pfa is not None and log10_pfa <= VERIFY_MAX_LOG10_PFA
        return VerifyResult(self.waveform_id, attempted=True, verified=bool(ok), score=float(score),
                            log10_pfa=None if log10_pfa is None else float(log10_pfa), measurements=measurements or {},
                            handoff=handoff or {}, evidence=evidence, events=events, search=dict(search or {}))

    def skipped(self, why: str) -> VerifyResult:
        return VerifyResult(self.waveform_id, attempted=False, evidence=f"skipped ({why})")


def _better(a: VerifyResult, b: VerifyResult) -> bool:
    if a.verified != b.verified:
        return a.verified
    pa = 0.0 if a.log10_pfa is None else a.log10_pfa
    pb = 0.0 if b.log10_pfa is None else b.log10_pfa
    return pa < pb or (pa == pb and a.score > b.score)
