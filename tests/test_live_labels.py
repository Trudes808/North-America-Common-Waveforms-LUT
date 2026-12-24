"""Phase 19L: what the live loop's verified and confirmed labels may claim. A result counts for an entry only when it was found in its boxes; a box beside a carrier is not the
carrier's, and each box says what its label rests on
(nacw.pipeline.live_basis)."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from nacw.core import registry
from nacw.core.library import load_library
from nacw.core.types import Classification, Event, Level
from nacw.pipeline import live_basis as lb
from nacw.pipeline.ledger import Entry, Footprint, Params
from nacw.pipeline.scheduler import Detection, DetectionLabel, LiveClassifier, LiveConfig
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


# ------------------------------------------------------------------------------------------------ what a box's label rests on
def box(live, i, t0, dur, lo, hi, eid, label="~A", level="confirmed", status="explained"):
    d = Detection(lo, hi, t0, dur, object(), 0.0, bin_hz=50e3, row_s=1e-4, look="x", det_id=i)
    live.labels[i] = DetectionLabel(i, label, status, level, 0.9, [eid])
    return d


def test_basis_of_a_box(live):
    a = entry(live, "A", 2424e6, 2426e6, "bluetooth_classic", Level.CONFIRMED, (2425e6, 2e6), label="A")
    b = entry(live, "B", 2424.5e6, 2427.5e6, "bluetooth_le_data", Level.CONFIRMED, (2426e6, 3e6), label="B")
    cell = entry(live, "C", 2130e6, 2144e6, "lte_downlink", Level.CONFIRMED, (2137.5e6, 1.08e6), (2137.5e6, 13.5e6), label="C")
    entry(live, "G", 100e6, 101e6, "", Level.CANDIDATE, label="G")
    ds = [box(live, 1, 0.010, 1e-3, 2424.4e6, 2425.6e6, "A"),            # holds a packet of A
          box(live, 2, 0.020, 1e-3, 2424.4e6, 2425.6e6, "A"),            # nothing found in it
          box(live, 3, 0.030, 1e-3, 2425.2e6, 2426.8e6, "A"),            # holds a packet of B: it is B's
          box(live, 4, 0.040, 1e-3, 2415.0e6, 2435.0e6, "A"),            # a wide box that a packet of B crosses: contents, not its label
          box(live, 5, 0.050, 5e-3, 2425.2e6, 2426.8e6, "A")]            # a long one with a short packet in it
    live.now = 0.06
    live._basis_frame(ds)
    chan = lambda e, fc: SimpleNamespace(eid=e.eid, fc=fc, last=ds[-1])                                                          # noqa: E731
    pk = lambda t, fc, w: Event(t - 0.005, t + 0.0009 - 0.005, fc - w, fc + w, "packet")                                         # noqa: E731
    view = SimpleNamespace(w0=0.005)
    live._basis_packets("bluetooth_classic", [(chan(a, 2425e6), view, 0.0, [pk(0.010, 2425e6, 0.5e6)])])
    le = [pk(t, 2426e6, 0.6e6) for t in (0.030, 0.040, 0.050)]
    for i, x in enumerate(le):
        x.group, x.stats = 0x12345678, {"packet": SimpleNamespace(crc_init=7, extra={"pdu": i})}
    live._basis_packets("bluetooth_le_data", [(chan(b, 2426e6), view, 0.0, le)])
    say = {d.det_id: (live.labels[d.det_id].label, live.basis(d.det_id, d.f_lo, d.f_hi)) for d in ds}
    assert say == {1: ("~A", lb.PACKET), 2: ("~A", lb.CHANNEL), 3: ("~B", lb.PACKET), 4: ("~A", lb.CHANNEL), 5: ("~A", lb.CHANNEL)}
    assert live.stats["boxes_moved"] == 1 and live.labels[3].explained_by == ["B"] and set(live.pop_guessed()) == {1, 3}
    box(live, 6, 0.05, 1e-3, 2136e6, 2137e6, "C", "~C")
    box(live, 7, 0.05, 1e-3, 2143e6, 2147e6, "C", "~C")
    box(live, 8, 0.05, 1e-3, 100e6, 101e6, "G", "~G", "candidate")
    box(live, 9, 0.05, 1e-3, 2136e6, 2137e6, "C", "C", status="own_decode")
    assert [live.basis(6, 2136e6, 2137e6), live.basis(7, 2143e6, 2147e6), live.basis(8, 100e6, 101e6), live.basis(9, 2136e6, 2137e6)] == [lb.CARRIER, lb.CHANNEL, "", lb.SAMPLES]
    assert cell.eid == "C"


def test_whose_packet_it_is(live):
    """LE data lists advertising packets at 1 Msym/s, which are bluetooth_le's; and a narrow box during a Wi-Fi frame may be anybody's."""
    from nacw.core.ble.le_phy import ADV_AA
    entry(live, "A", 2479e6, 2481e6, "bluetooth_le", Level.CONFIRMED, (2480e6, 2e6), label="A")
    b = entry(live, "B", 2478.5e6, 2481.5e6, "bluetooth_le_data", Level.CONFIRMED, (2480e6, 3e6), label="B")
    w = entry(live, "W", 2470e6, 2490e6, "wifi_ofdm_80211ag", Level.CONFIRMED, (2480e6, 20e6), label="W")
    ds = [box(live, 1, 0.0, 1e-3, 2479.4e6, 2480.6e6, "A"), box(live, 2, 0.01, 1e-3, 2479.4e6, 2480.6e6, "A")]
    live._basis_frame(ds)
    chan = lambda e: SimpleNamespace(eid=e.eid, fc=2480e6, last=ds[-1])                                                          # noqa: E731
    view = SimpleNamespace(w0=0.0)

    def pk(t, aa, init, pdu):
        return Event(t, t + 1e-3, 2479.5e6, 2480.5e6, "LE 1M packet", group=aa, stats={"packet": SimpleNamespace(crc_init=init, extra={"pdu": pdu})})
    live._basis_packets("bluetooth_le_data", [(chan(b), view, 0.0, [pk(0.0, ADV_AA, 1, i) for i in (1, 2)])])
    live._basis_packets("bluetooth_le_data", [(chan(b), view, 0.0, [pk(0.0, 0x12345678, i, i) for i in (1, 2)])])       # a chance address: its PDUs do not agree
    live._basis_packets("wifi_ofdm_80211ag", [(chan(w), view, 0.0, [Event(0.0, 2e-3, 2471e6, 2489e6, "PPDU")])])
    assert live.labels[1].explained_by == ["A"] and not live._held_in
    live._basis_packets("bluetooth_le_data", [(chan(b), view, 0.0, [pk(0.01, 0x12345678, 7, 1), pk(0.02, 0x12345678, 7, 2)])])
    assert live.labels[2].explained_by == ["B"]


def test_the_box_with_more_of_a_packet_decides_and_old_frames_are_let_go(live):
    a = entry(live, "A", 2424e6, 2426e6, "bluetooth_classic", Level.CONFIRMED, (2425e6, 2e6), label="A")
    b = entry(live, "B", 2424.5e6, 2427.5e6, "bluetooth_le_data", Level.CONFIRMED, (2426e6, 3e6), label="B")
    d = box(live, 1, 0.0, 1e-3, 2425e6, 2426e6, "A")
    live._basis_frame([d])
    live._basis_holds(1, a, 0.9)
    live._basis_holds(1, b, 0.4)
    assert live.labels[1].explained_by == ["A"]
    live._basis_holds(1, b, 0.95)
    assert live.labels[1].explained_by == ["B"]
    m = box(live, 3, 0.0, 1e-3, 2425e6, 2426e6, "A")
    m.meta["times_measured"] = True
    live._basis_frame([m])
    assert len(live._frames["x"]) == 1                             # ARGUS's time-only mode: whose burst a measured time is is not certain
    live.now = 100.0
    live._basis_frame([box(live, 2, 99.9, 1e-3, 2425e6, 2426e6, "A")])
    assert len(live._frames["x"]) == 1
