"""System Fusion: the FICH decoder against MMDVMHost's encoder, how far the family's frames stay from its sync, the grid bound, copies."""
from __future__ import annotations

import numpy as np
import pytest

from nacw.core import registry
from nacw.core.dsp import fm_sync
from nacw.core.dsp.sync_grid import grid_bound, on_grid
from nacw.core.fec import ysf as fec
from nacw.stage2_verify.waveforms import ysf_c4fm as s2
from nacw.synth.waveforms import ysf_c4fm as tx
from nacw.synth.waveforms._base import emission

from tests._stages import foreign_case

V, D = registry.verifier("ysf_c4fm"), registry.demodulator("ysf_c4fm")


def test_fich_round_trip_with_errors():
    rng = np.random.default_rng(0)
    lv = np.array([1.0, 3.0, -1.0, -3.0])
    for i in range(30):
        a = [int(rng.integers(n)) for n in (4, 4, 4, 4, 8, 8, 2, 3, 2, 4, 256)]
        b = np.array(tx.fich_bits(*a))
        z = lv[2 * b[::2] + b[1::2]] + rng.normal(0, 0.5, 100)
        bits, ok, _ = fec.decode(z[None].astype(np.float32))
        p = fec.parse(bits[0])
        assert ok[0] and p["frame"] == fec.FRAME[a[0]] and p["call"] == fec.CALL[a[1]] and (p["number"], p["last"]) == (a[4], a[5]) and p["narrow"] == bool(a[6]) and p["data"] == fec.DATA[a[9]]
    for const in (3.0, -3.0, 1.0, 0.0):
        assert not fec.decode(np.full((1, 100), const, np.float32))[1][0]


def test_random_fichs_do_not_pass():
    z = np.random.default_rng(1).choice([-3.0, -1.0, 1.0, 3.0], (4000, 100)).astype(np.float32)
    assert not fec.decode(z)[1].any()


@pytest.mark.parametrize("src", ("p25_phase1", "p25_phase1_lsm", "dmr", "nxdn", "dstar"))
def test_the_family_stays_away(src):
    """No window of 20 records comes within MAX_ERR + 2 of the sync's 40 bits."""
    best = 40
    for seed in range(20):
        c = foreign_case("ysf_c4fm", src, np.random.default_rng(seed), 25.0)
        b = fm_sync.symbols(c.iq[None, :], c.fs, s2.BAUD, s2.HALF_HZ, pulse="rrc")
        h = fm_sync.find(b, s2.SYNC, 0.5, 30, s2.UNIT_HZ)
        if len(h):
            v = fm_sync.read(b, h.row, h.sample, h.dc, h.unit, 0, 20)
            best = min(best, int((((v < 0) != s2.SYNC_BITS[0::2]).sum(axis=1) + ((np.abs(v) > 2) != s2.SYNC_BITS[1::2]).sum(axis=1)).min()))
    assert best >= s2.MAX_ERR + 2


def test_grid_bound():
    assert on_grid([0.0, 480.2, 700.0, 960.1], 480, 0.4) == [0, 1, 3]
    one = grid_bound([10.0], [-10.0], 480, 0.4, 4e4, 4800)
    two = grid_bound([10.0, 490.0], [-10.0, -10.0], 480, 0.4, 4e4, 4800)
    assert one == pytest.approx(-10 + np.log10(4e4)) and two < one - 7
    assert grid_bound([10.0, 300.0], [-10.0, -10.0], 480, 0.4, 4e4, 4800) == pytest.approx(one)      # off the grid: no help
    assert grid_bound([], [], 480, 0.4, 1, 1) is None


def test_repeated_frames_count_once():
    x = np.tile(np.random.default_rng(5).integers(0, 4, 480), (4, 1)).astype(np.int8)
    assert s2.drop_copies(x, 20) == [False, True, True, True]
    y = np.random.default_rng(6).integers(0, 4, (4, 480)).astype(np.int8)
    assert s2.drop_copies(y, 20) == [False] * 4


def test_deviation_modes():
    for seed in range(12):
        c = tx.SYNTH.case(np.random.default_rng(seed), 15.0)
        v = V.verify(emission(c))
        d = D.demod(emission(c), v)
        assert v.verified and tx.SYNTH.check(c.truth, d) and v.measurements["deviation"] == ("narrow" if c.truth["narrow"] else "wide")
        assert "squelch" not in str(d.fields) and set(d.fields) <= {*D.open_fields, "fc_hz"}
