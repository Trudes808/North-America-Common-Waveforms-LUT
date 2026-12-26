"""Phase 19N: the rule that names a box of the live loop (nacw.pipeline.live_names). It reads the box and what is held now, so whatever came first, and whatever else was looked for, the name is the same."""
from __future__ import annotations

import itertools

import pytest

from nacw.core.library import load_library
from nacw.core.types import Level
from nacw.pipeline.ledger import Entry, Footprint, Params
from nacw.pipeline.live_names import band_of
from nacw.pipeline.scheduler import Detection, LiveClassifier, LiveConfig

C, V = Level.CONFIRMED, Level.VERIFIED
COL = 97656.25


@pytest.fixture(scope="module")
def library():
    return load_library()


def held(live, eid, w, record, label, fc, bw, level=C, carrier=None, **k):
    return live.ledger.add(Entry(eid, [Footprint(fc - 0.5 * bw, fc + 0.5 * bw, COL)], Params(fc, bw), state="settled", level=level, waveform_id=w, label=label, library_entry=record,
                                 channel=(fc, bw), carrier=carrier, confidence=0.99, look="x", **k))


BR = ("bluetooth_classic", "bluetooth_classic", "Bluetooth_BR_EDR/EDR")
LE = ("bluetooth_le_data", "bluetooth_le", "Bluetooth_LE/2M")


def box(lo, hi, t=0.1, dur=1e-3, fc=2437e6, rate=100e6):
    return Detection(lo * 1e6, hi * 1e6, t, dur, None, 0.0, bin_hz=rate / 1024, row_s=1e-5, frame_s=0.02, look="x", rate=rate, fc_cap=fc)


def names(live, ds):
    return [(x.label, x.entry_level, x.explained_by if x.label != "signal" else [], x.contains) for x in (live.label_of(d.det_id) for d in ds)]


def test_two_entries_that_explain_a_box_equally_both_name_it_whichever_came_first(library):
    boxes = [(2445.3, 2446.7), (2445.6, 2446.4), (2445.0, 2447.0), (2444.0, 2448.0), (2449.3, 2450.7)]
    out = []
    for order in itertools.permutations(("BR", "LE", "boxes")):
        live = LiveClassifier(library, config=LiveConfig())
        for what in order:
            if what == "BR":
                held(live, "A", *BR, 2446e6, 2e6)
            elif what == "LE":
                held(live, "B", *LE, 2446e6, 3e6)
            else:
                ds = [box(*b) for b in boxes]
                live.submit(ds, 0.2, "x")
        live.step(0.0)
        out.append(names(live, ds))
    assert all(x == out[0] for x in out)
    assert out[0][0][0] == "~Bluetooth_BR_EDR/EDR|Bluetooth_LE/2M" and sorted(out[0][0][2]) == ["A", "B"] and out[0][0][1] == "confirmed"
    assert out[0][4][0] == "signal"                                                # the next channel


def test_what_was_not_found_does_not_stand_in_the_way(library):
    """A box that fits 802.15.4 best, on a channel where only BR/EDR is held."""
    import copy
    ds = []
    for drop in (False, True):
        lib = copy.deepcopy(library)
        for e in lib["entries"] if drop else ():
            e["waveforms"] = [w for w in e.get("waveforms") or [] if w != "ieee802154_oqpsk"]
        live = LiveClassifier(lib, config=LiveConfig())
        held(live, "A", *BR, 2455e6, 2e6)
        d = box(2453.8, 2456.2)
        live.submit([d], 0.2, "x")
        ds.append(names(live, [d]))
        assert ("ieee802154_oqpsk" in live.sight(d).waveforms) != drop
    assert ds[0] == ds[1] and ds[0][0][0] == "~Bluetooth_BR_EDR/EDR"


def test_packets_in_a_box_decide_and_two_that_fill_it_alike_are_both_named(library):
    live = LiveClassifier(library, config=LiveConfig())
    a, b = held(live, "A", *BR, 2446e6, 2e6), held(live, "B", *LE, 2446e6, 3e6)
    ds = [box(2445.3, 2446.7, 0.1 + 0.01 * i) for i in range(3)]
    live.submit(ds, 0.2, "x")
    for i, e, share in ((0, a, 1.0), (1, a, 1.0), (1, b, 0.97), (2, a, 0.5), (2, b, 1.0)):
        live._basis_holds(ds[i].det_id, e, share)
    live.step(0.0)
    assert [x[2] for x in names(live, ds)] == [["A"], ["A", "B"], ["B"]]
    assert {live.basis(d.det_id, d.f_lo, d.f_hi) for d in ds} == {"packet_here"}


def test_a_box_far_wider_than_what_it_holds_lists_it(library):
    """354 to 846 MHz: a 144 MHz box over one television station, a 2.9 MHz one over a DMR channel; and what fills most of a box names it."""
    at = dict(fc=600e6, rate=491.52e6)
    live = LiveClassifier(library, config=LiveConfig())
    tv = ("atsc_tv", "atsc_tv_uhf", "ATSC_TV")
    held(live, "T", *tv, 587e6, 6e6, V, carrier=(587e6, 6e6))
    held(live, "U", *tv, 593e6, 6e6, V, carrier=(593e6, 6e6))
    ds = [box(515, 659, **at), box(583.5, 596.5, **at), box(584.2, 589.8, **at), box(578, 600, **at), box(574, 600, **at)]
    live.submit(ds, 0.2, "x")
    got = names(live, ds)
    assert got[0] == ("signal", "detected", [], [("atsc_tv", "verified", 2)]) and got[4][3] == [("atsc_tv", "verified", 2)]
    assert got[2][:3] == ("~ATSC_TV", "verified", ["T"]) and not got[2][3]
    # the same as the level its own entry has: a best guess at the kind that is inside it goes, another one stays
    for d, rec, want in ((ds[0], "atsc_tv_uhf", "signal"), (ds[4], "cell_600_dl", "~x")):
        e = next(e for e in live.ledger.entries.values() if e.same_footprint(d.f_lo, d.f_hi, d.bin_hz) and e.level < V)
        e.level, e.label, e.library_entry = Level.CANDIDATE, "x", rec
        live._relabel_members(e)
        assert live.label_of(d.det_id).label == want


def test_a_box_in_one_carrier_names_that_one(library):
    """3700 to 3900 MHz: a box wholly in the carrier of 3809.28 MHz said 3851.04 MHz, whose band had been drawn over it before the first was found."""
    from nacw.pipeline.emitters import Emitter
    from nacw.pipeline.live_emitters import Band, LiveCover
    live = LiveClassifier(library, config=LiveConfig())
    rec = live._records["cell_cband_tdd"]
    n = ("nr_fr1_dl", "cell_cband_tdd", "cellular_TDD_C-band")
    held(live, "N1", *n, 3851.04e6, 7.2e6, V, carrier=(3830e6, 100e6))
    b = live._ebands["x"] = Band("x", {}, LiveCover(3800e6, 200e6, 195e3))
    wide = Emitter("nr_fr1_dl", rec, 3851.04e6, 3780e6, 3880e6, V, 0.9, -9.0, 0.0, "search")
    b.emitters = [(wide, "N1")]
    ds = [box(3805, 3815, fc=3800e6, rate=200e6), box(3845, 3850, fc=3800e6, rate=200e6), box(3830, 3850, fc=3800e6, rate=200e6), box(3836, 3850, fc=3800e6, rate=200e6)]
    live.submit(ds, 0.2, "x")
    assert [x[2] for x in names(live, ds)] == [["N1"]] * 4
    held(live, "N2", *n, 3809.28e6, 7.2e6, C, carrier=(3819.9e6, 39.8e6))
    wide.f_lo = 3839.8e6
    live.ledger.entries["N1"].carrier = (0.5 * (3839.8e6 + 3880e6), 40.2e6)
    b.emitters.append((Emitter("nr_fr1_dl", rec, 3809.28e6, 3800e6, 3839.8e6, C, 0.99, -50.0, 80.0, "search"), "N2"))
    b.version += 1
    live.step(0.0)
    assert [x[2] for x in names(live, ds)] == [["N2"], ["N1"], ["N1"], ["N1"]]


def test_a_box_about_a_narrow_channel_is_its_and_one_beside_it_is_not(library):
    """P25 at 852.1869 MHz is held, its neighbour at 852.0871 MHz is not: a box over both is P25, one over the neighbour alone, and one far too wide, are open."""
    at = dict(fc=875e6, rate=50e6)
    live = LiveClassifier(library, config=LiveConfig())
    held(live, "P", "p25_phase1_lsm", "lmr_800_trunked", "LMR_800MHz_trunked/P25", 852.1869e6, 12.5e3)
    ds = [box(852.0, 852.25, **at), box(852.05, 852.10, **at), box(851.7, 852.9, **at)]
    live.submit(ds, 0.2, "x")
    assert [x[0] for x in names(live, ds)] == ["~LMR_800MHz_trunked/P25", "signal", "signal"]


def test_labels_of_an_older_box_stay_when_its_samples_are_gone(library):
    live = LiveClassifier(library, config=LiveConfig(iq_horizon_s=1.0))
    d, late = box(2445.3, 2446.7), box(2445.3, 2446.7, 4.9)
    live.submit([d], 0.2, "x")
    live.submit([late], 5.0, "x")
    e = held(live, "A", *BR, 2446e6, 2e6)
    live.step(0.0)
    assert live.label_of(d.det_id).label == "signal" and live.label_of(late.det_id).label == "~Bluetooth_BR_EDR/EDR"
    assert band_of(e) == (2445e6, 2447e6)
    assert [x.label for x in live.pop_labels()] == ["signal", "~Bluetooth_BR_EDR/EDR"] and not live._boxes


def test_where_the_plug_in_puts_the_guard_between_two_carriers():
    """Frequency-mode cut-outs hold nothing of the guard band; the boxes stop at it."""
    import numpy as np
    from types import SimpleNamespace

    from nacw.pipeline.live_emitters import BoxGuard
    rng = np.random.default_rng(1)
    rows = [(3700e6, 3900e6, 0.02)] * 5
    for lo, hi in ((3800.2e6, 3839.6e6), (3840.6e6, 3899e6)):
        for _ in range(200):
            a, b = np.sort(rng.uniform(lo, hi, 2))
            rows.append((a, b, 0.002))
    sp = SimpleNamespace(df=1.5e3, quietest=lambda lo, hi: -1.0)
    assert abs(BoxGuard(sp, np.array(rows), 195e3).quietest(3812.9e6, 3847.4e6) - 3840.1e6) < 0.7e6
    assert BoxGuard(sp, np.array(rows[:5]), 195e3).quietest(3812.9e6, 3847.4e6) == -1.0 and BoxGuard(sp, np.zeros((0, 3)), 195e3).quietest(3812.9e6, 3847.4e6) == -1.0
