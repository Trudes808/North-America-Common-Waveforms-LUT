"""tests/dsp/make_refs.py still regenerates every frozen legacy reference (tests/data/dsp_ref_*.npz) bit for bit from
the legacy functions where they now live (nacw.stage1_lut.measure, nacw.core.dsp.basic, ...). `slow` (about a minute)."""
from __future__ import annotations

import pytest


@pytest.mark.slow
def test_make_refs_regenerates_the_frozen_references():
    import make_refs
    assert make_refs.check() == 0
