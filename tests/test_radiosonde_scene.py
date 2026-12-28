"""Four radiosondes and a land-mobile carrier in one recording at 8 MSps, off its centre, through file mode: each sonde is confirmed at its own frequency, from a box on it and from one much too wide."""
from __future__ import annotations

import pytest

from nacw.core.library import load_library
from nacw.core.types import Level
from tests.test_emitters import capture, classify, recording

SONDES = {"radiosonde_rs41": 402.31e6, "radiosonde_imet4": 403.0e6, "radiosonde_lms6": 403.625e6, "radiosonde_dfm": 404.62e6}
NAME = {"radiosonde_rs41": "RS41", "radiosonde_imet4": "iMet", "radiosonde_lms6": "LMS-6", "radiosonde_dfm": "DFM"}


def test_four_sondes(tmp_path):
    lib, fc = load_library(), 405.0e6
    p = recording(tmp_path, "sondes", fc, [(w, f, 10e3) for w, f in SONDES.items()] + [("dmr", 406.3e6, 12.5e3)], snr_db=20.0, dur=2.0)
    _, rows, _ = classify(capture(p, fc, [(f - 12e3, f + 12e3) for f in (*SONDES.values(), 406.3e6)], dur=2.0), lib)
    named = {w: r for r in rows for w in SONDES if f"{w}:confirmed" in (r["decode_attempts"] or "")}
    assert set(named) == set(SONDES) and all(r["entry"] == "radiosonde_403" and r["level"] == "confirmed" for r in named.values())
    assert all(r["entry"] != "radiosonde_403" for r in rows if r not in named.values())
    _, rows, found = classify(capture(p, fc, [(f - 0.1e6, f + 0.12e6) for f in (*SONDES.values(), 406.3e6)], dur=2.0), lib)
    got = {e.waveform: e for e in found if e.level >= Level.VERIFIED}
    assert set(SONDES) <= set(got) and sum(e.waveform in SONDES for e in found if e.level >= Level.VERIFIED) == 4
    assert all(got[w].level == Level.CONFIRMED and got[w].fc == pytest.approx(f, abs=1.5e3) for w, f in SONDES.items())
    assert {w: got[w].variant for w in SONDES} == NAME
