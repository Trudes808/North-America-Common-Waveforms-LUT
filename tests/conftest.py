"""Shared test configuration.

The default run (`python -m pytest -q`) is the fast set: pyproject.toml deselects `slow` and `data`. Select them
explicitly: `-m slow` (end-to-end synthetic run, measurement at 30 / 12 dB), `-m data` (real captures under
/srv/shared/Datasets/ARGUS/OOD_captures or the folders of $NACW_DATA), `-m "slow or data"` for everything.
The 100 MSps real capture also needs NACW_SLOW_REAL=1. NACW_SYNTH_DIR reuses an existing 189-capture synthetic
generation (seed 1, 3 draws) instead of generating 22 GB under the pytest temporary folder.

Expected values come from the unmodified code of commit f60ea81 (tests/data/*_f60ea81.*) and, for the tests that
classify with the waveform library, from the corrected library (tests/data/*_corrected.*, docs/catalog/
CORRECTIONS_APPLIED.md; the f60ea81 files there describe the uncorrected library and are kept for comparison).
tests/_helpers.py holds the comparison helpers.
"""
from __future__ import annotations

import pytest

from tests._helpers import ota_root


@pytest.fixture(scope="session")
def ota():
    """The N320 OTA stress captures, or skip."""
    root = ota_root()
    if root is None:
        pytest.skip("OOD_captures/OTA not found (/srv/shared/Datasets/ARGUS/OOD_captures or $NACW_DATA)")
    return root
