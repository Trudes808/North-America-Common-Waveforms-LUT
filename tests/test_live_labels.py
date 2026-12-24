"""Phase 19L: what the live loop's verified and confirmed labels may claim. A result counts for an entry only when it was found in its boxes; a box beside a carrier is not the
carrier's."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from nacw.core import registry
from nacw.core.library import load_library
from nacw.core.types import Classification, Event, Level
from nacw.pipeline.ledger import Entry, Footprint, Params
from nacw.pipeline.scheduler import LiveClassifier, LiveConfig
from nacw.synth.waveforms._base import emission


@pytest.fixture(autouse=True)
def numpy_engine(monkeypatch):
    monkeypatch.setenv("NACW_BACKEND", "numpy")


@pytest.fixture()
def live():
    return LiveClassifier(load_library(), config=LiveConfig())


def entry(live, eid, lo, hi, w="", level=Level.DETECTED, channel=None, carrier=None, label="signal", state="settled"):
    return live.ledger.add(Entry(eid, [Footprint(lo, hi, 50e3)], Params(0.5 * (lo + hi), hi - lo), state=state, waveform_id=w, level=level, channel=channel, carrier=carrier, label=label,
                                 confidence=0.9, look="x"))


# ------------------------------------------------------------------------------------------------ found in the box, or beside it
@pytest.mark.parametrize("w", ["nr_ul", "lte_ul"])
def test_an_uplink_beside_the_box_is_not_the_box_s(live, w):
    case = registry.synth(w).case(np.random.default_rng(1), 25.0)
    v = registry.verifier(w).verify(emission(case))
    assert v.verified and v.events
    lo, hi = min(x.f_lo for x in v.events), max(x.f_hi for x in v.events)

    def read(*box):
        cl = Classification(label="up", level=Level.VERIFIED, confidence=0.9, entry_id="r", waveform_id=w, attempts=[(w, Level.VERIFIED)], evidence="found")
        cl.verify.append(v)
        live._in_its_box(entry(live, "E", *box), cl)
        return cl
    assert read(lo, hi).level == Level.VERIFIED and read(lo - 1e6, hi + 1e6).level == Level.VERIFIED and live.stats["found_beside_box"] == 0
    out = read(hi + 0.2e6, hi + 20e6)
    assert out.level == Level.DETECTED and "beside the box" in out.evidence and live.stats["found_beside_box"] == 1


def test_a_cell_s_block_may_lie_beside_a_piece_of_its_carrier(live):
    cl = Classification(label="cell", level=Level.VERIFIED, confidence=0.9, entry_id="r", waveform_id="nr_fr1_dl", attempts=[], evidence="found")
    cl.verify.append(SimpleNamespace(waveform_id="nr_fr1_dl", events=[Event(0.0, 0.1, 3805e6, 3812e6, "SSB")]))
    live._in_its_box(entry(live, "E", 3820e6, 3830e6), cl)
    assert cl.level == Level.VERIFIED


def test_a_box_that_begins_past_a_carrier_s_edge_is_none_of_its_pieces(live):
    e = entry(live, "E", 868.99e6, 883.6e6, "nr_fr1_dl", Level.CONFIRMED, (874.85e6, 3.6e6), (876.3e6, 14.6e6))
    lo, hi = 869.0e6, 883.6e6
    assert e.in_carrier(870e6, 870.2e6, 50e3) and e.in_carrier(lo - 0.1e6, lo + 0.1e6, 50e3) and e.in_carrier(hi - 0.1e6, hi + 0.3e6, 50e3)
    assert not e.in_carrier(lo - 0.15e6, lo, 50e3) and not e.in_carrier(hi, hi + 0.15e6, 50e3) and not e.in_carrier(hi + 0.1e6, hi + 0.2e6, 50e3)
