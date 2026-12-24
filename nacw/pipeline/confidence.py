"""The evidence ladder: how far the evidence for a label goes, and the confidence each level carries.

    CANDIDATE   stage 1 matched the measured parameters      the matcher's confidence, capped at CANDIDATE_CONF_CAP
    VERIFIED    stage 2 found the waveform's signature        from the verifier's false-alarm bound (log10_pfa),
                (or a stage-3 check passed that is too weak   VERIFIED_CONF_FLOOR .. VERIFIED_CONF_CAP
                to confirm)
    CONFIRMED   stage 3: ok, not weak, and at least           CONFIRMED_CONF (1.0); the label is written bare
                CONFIRM_MIN_INTEGRITY_BITS check bits net
                of the search

A sync word alone, a repeated identity without a check, or a CRC-16 found among thousands of alignments is
VERIFIED, never CONFIRMED: `integrity_bits` already counts the alignments tried (stage3_demod.base.integrity_bits).
Stage-1 labels still need the tier thresholds THRESH and, below LOW_SNR_DB, a verified descriptor field (both
defined in stage 1, which uses them, and re-exported here).
"""
from __future__ import annotations

import math

from ..core.types import DemodResult, Level, VerifyResult
from ..stage1_lut.band_score import THRESH  # noqa: F401  (re-export)
from ..stage1_lut.decide import LOW_SNR_DB  # noqa: F401  (re-export)
from ..stage2_verify.base import VERIFY_MAX_LOG10_PFA

CONFIRM_MIN_INTEGRITY_BITS = 24.0        # check bits, net of the search, a decode needs to confirm
CANDIDATE_CONF_CAP = 0.95                # a stage-1 match never reads as more than this
VERIFIED_CONF_FLOOR = 0.95               # verified confidences lie above every candidate's ...
VERIFIED_CONF_CAP = 0.99                 # ... and never reach certainty
VERIFIED_LOG10_PFA_FULL = -12.0          # a false-alarm bound this small (or smaller) earns the cap
CONFIRMED_CONF = 1.0
LOG10_2 = math.log10(2.0)

# the legacy constants (lut_classify.py): a passing decode used to set 0.97, a sync-only one 0.86
DECODE_CONF, DECODE_WEAK_CONF = 0.97, 0.86


def candidate_confidence(conf: float) -> float:
    return min(float(conf), CANDIDATE_CONF_CAP)


def verified_confidence(log10_pfa: float) -> float:
    """VERIFIED_CONF_FLOOR + (cap - floor) x min(1, -log10_pfa / 12): 0.963 at the verification threshold
    (1e-4), 0.97 at 1e-6, 0.99 at 1e-12 and below."""
    x = min(1.0, max(0.0, -float(log10_pfa)) / -VERIFIED_LOG10_PFA_FULL)
    return round(VERIFIED_CONF_FLOOR + (VERIFIED_CONF_CAP - VERIFIED_CONF_FLOOR) * x, 4)


def is_confirmed(d: DemodResult | None) -> bool:
    return d is not None and d.ok and not d.weak and d.integrity_bits >= CONFIRM_MIN_INTEGRITY_BITS


def demod_log10_pfa(d: DemodResult | None) -> float | None:
    """A passed check that cannot confirm is still evidence: 2^-integrity_bits bounds its false-pass probability."""
    if d is None or not d.ok or d.integrity_bits <= 0:
        return None
    return -d.integrity_bits * LOG10_2


def ladder(candidate_conf: float, ver: VerifyResult | None, dem: DemodResult | None) -> tuple[Level, float, str]:
    """(level, confidence, why) of one waveform hypothesis for one emission."""
    if is_confirmed(dem):
        return Level.CONFIRMED, CONFIRMED_CONF, f"confirmed: {dem.integrity_bits:.0f} integrity bits"
    bounds = []
    if ver is not None and ver.verified and ver.log10_pfa is not None:
        bounds.append((ver.log10_pfa, "signature"))
    p = demod_log10_pfa(dem)
    if p is not None and p <= VERIFY_MAX_LOG10_PFA:
        bounds.append((p, f"check passed ({dem.integrity_bits:.0f} bits, below {CONFIRM_MIN_INTEGRITY_BITS:.0f})"))
    if bounds:
        lp, why = min(bounds)
        return Level.VERIFIED, verified_confidence(lp), f"verified by {why}, log10 Pfa {lp:.1f}"
    return Level.CANDIDATE, candidate_confidence(candidate_conf), "candidate"


def bound(ver: VerifyResult | None, dem: DemodResult | None) -> float | None:
    """The false-alarm bound behind a level the ladder gave: the signature's; where nothing confirmed, that of a weak check when it is the smaller
    one (as `ladder` takes it for the confidence)."""
    ps = [ver.log10_pfa] if ver is not None and ver.verified and ver.log10_pfa is not None else []
    if not is_confirmed(dem) and (p := demod_log10_pfa(dem)) is not None and p <= VERIFY_MAX_LOG10_PFA:
        ps.append(p)
    return min(ps, default=None)
