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
"""
from __future__ import annotations

import math
import time

from ..core.channels import centres_for
from ..core.types import Candidate, Emission, Level, OutOfSpan, VerifyResult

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

    def centres(self, em: Emission, cand: Candidate | None = None) -> list[float]:
        """Carrier centres worth trying for this detector box."""
        return centres_for(self.centre_rule, em.fc, em.bw, em.source.rate)

    def verify_iq(self, iq, fs: float, fc: float) -> VerifyResult:
        """Test the signature in one band (complex baseband at `fs`, carrier nominally at 0 Hz)."""
        raise NotImplementedError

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
                iq, fs, _ = em.extract_cached(fc, self.bandwidth_hz, self.oversample)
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
            if best is None or _better(r, best):
                best = r
            if r.verified:
                break
        if best is None:
            best = self.skipped("box centre not on a channel of this waveform")
        best.seconds = time.time() - t_start
        return best

    def result(self, log10_pfa: float | None, score: float = 0.0, evidence: str = "", measurements: dict | None = None,
               handoff: dict | None = None) -> VerifyResult:
        """A VerifyResult whose `verified` follows the bound: log10_pfa <= VERIFY_MAX_LOG10_PFA."""
        ok = log10_pfa is not None and log10_pfa <= VERIFY_MAX_LOG10_PFA
        return VerifyResult(self.waveform_id, attempted=True, verified=bool(ok), score=float(score),
                            log10_pfa=None if log10_pfa is None else float(log10_pfa), measurements=measurements or {},
                            handoff=handoff or {}, evidence=evidence)

    def skipped(self, why: str) -> VerifyResult:
        return VerifyResult(self.waveform_id, attempted=False, evidence=f"skipped ({why})")


def _better(a: VerifyResult, b: VerifyResult) -> bool:
    if a.verified != b.verified:
        return a.verified
    pa = 0.0 if a.log10_pfa is None else a.log10_pfa
    pb = 0.0 if b.log10_pfa is None else b.log10_pfa
    return pa < pb or (pa == pb and a.score > b.score)
