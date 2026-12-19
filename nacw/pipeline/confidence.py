"""The constants that turn evidence into confidence (values unchanged from lut_classify.py in this phase).

A passing decode sets a label's confidence to DECODE_CONF (DECODE_WEAK_CONF for a sync-only result); stage-1 labels
need the tier thresholds THRESH, and below LOW_SNR_DB a verified descriptor field (both defined in stage 1, which
uses them, and re-exported here).
"""
from __future__ import annotations

from ..stage1_lut.band_score import THRESH  # noqa: F401  (re-export)
from ..stage1_lut.decide import LOW_SNR_DB  # noqa: F401  (re-export)

DECODE_CONF, DECODE_WEAK_CONF = 0.97, 0.86
