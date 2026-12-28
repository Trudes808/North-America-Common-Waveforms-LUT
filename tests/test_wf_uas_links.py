"""The links of small unmanned aircraft (wave 3J): known symbols, the turbo code, DroneID's checks, what does not verify, and what is not returned. Recordings of DroneDetect V2 are used where that public
dataset is on the machine ($NACW_DRONEDETECT or /srv/shared/Datasets/DroneDetect_V2), else those tests are skipped."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from nacw.core import registry
from nacw.core.dsp import known_symbol as ks
from nacw.core.fec import lte_turbo
from nacw.core.types import Level, Payload
from nacw.core.uas import droneid as di
from nacw.core.uas import lightbridge as lb
from nacw.core.uas import ocusync as oc
from nacw.core.uas import wifi_link as wl
from nacw.synth.waveforms import dji_droneid_ocusync as sd
from nacw.synth.waveforms._base import Case, add_noise, emission, noise_only

from tests._stages import run_stages

DATA = Path(os.environ.get("NACW_DRONEDETECT", "/srv/shared/Datasets/DroneDetect_V2"))
IDS = ("dji_ocusync_link", "dji_ocusync_uplink", "dji_droneid_ocusync", "dji_lightbridge_link", "dji_lightbridge_uplink")


# ------------------------------------------------------------------------------------------------ the engine
@pytest.mark.parametrize("bank", [oc.downlink_bank, oc.uplink_bank, di.bank, lb.downlink_bank], ids=["ocusync downlink", "ocusync uplink", "droneid", "lightbridge"])
def test_a_symbol_is_found_where_it_is(bank):
    b = bank()
    rng = np.random.default_rng(1)
    for k in range(len(b.symbols)):
        s = b.symbols[k] / np.sqrt(np.mean(np.abs(b.symbols[k]) ** 2))
        x = 0.1 * noise_only(20 * b.n, rng)
        x[7 * b.n + 13: 8 * b.n + 13] += s
        hits = ks.search_rows([x.astype(np.complex64)], [len(x)], b.fs, b)[0]
        assert hits and b.names[hits[0].k] == b.names[k] and abs(hits[0].pos - 7 * b.n - 13) <= 1 and hits[0].rho > 0.75
        assert ks.log10_p(hits[0], b) < -25


def test_the_chance_of_a_symbol_is_not_smaller_than_what_noise_does():
    """(1 - rho)^(D - 1) against white noise: of a thousand windows a point, no more fit than it says."""
    b = oc.uplink_bank()
    x = noise_only(1 << 20, np.random.default_rng(3))
    lim = b.min_rho
    n = sum(h.rho >= lim for h in ks.search_rows([x], [len(x)], b.fs, b, max_hits=100000)[0])
    assert n <= 3 * ks.trials(len(x), b.fs, b) * (1 - lim) ** (2 * b.half - 1) + 5
    ps = [ks.log10_p(h, b) for h in ks.search_rows([x], [len(x)], b.fs, b, max_hits=100000)[0]]
    assert min(ps, default=0.0) + np.log10(ks.trials(len(x), b.fs, b)) > -2.5


def test_a_window_that_fills_a_part_of_the_band_counts_for_that_part():
    assert ks.effective(np.ones(600)) > 550
    p = np.zeros(600)
    p[100: 160] = 1.0
    assert ks.effective(p) < 75


# ------------------------------------------------------------------------------------------------ coding
def test_turbo_code_round_trip_and_below_the_noise():
    rng = np.random.default_rng(5)
    u = rng.integers(0, 2, 1408)
    e = lte_turbo.encode(u, 7200)
    assert len(set(lte_turbo.matching(1408, 7200).tolist())) == 3 * 1412                       # every coded bit is sent
    llr = (1 - 2.0 * e) + 1.4 * rng.standard_normal(7200)                                      # -2.9 dB a bit: most blocks have wrong bits without the decoder
    bits, ok = lte_turbo.decode(llr[None], 1408, lambda b: (b == u).all(axis=1))
    assert ok[0] and (llr[:100] < 0).any() and (bits[0] == u).all()
    _, ok = lte_turbo.decode(rng.standard_normal((4, 7200)), 1408, lambda b: di.crc24a(b) == 0)
    assert not ok.any()


def test_the_two_checks_agree_between_encoder_and_decoder():
    octets = bytes(range(60))
    v = sd.message_check(octets)
    assert di.crc16(octets) == v[0] | v[1] << 8
    bits = [int(c) for o in octets for c in format(o, "08b")]
    c = sd._crc(bits, 0x864CFB, 24)
    assert di.crc24a(np.array([bits + [int(x) for x in format(c, "024b")]]))[0] == 0


def _droneid(burst: np.ndarray, snr=20.0, copies=1):
    s = registry.synth("dji_droneid_ocusync")
    x = np.concatenate([np.zeros(20000)] + [np.concatenate([burst, np.zeros(40000)])] * copies).astype(np.complex64)
    return run_stages("dji_droneid_ocusync", Case(add_noise(x, s.fs, s.bw_hz, snr, np.random.default_rng(2)), s.fs, s.fc_hz, s.bw_hz))


def test_one_burst_confirms_and_the_same_message_counts_once():
    b = sd.SYNTH.burst(np.random.default_rng(1))
    v, d, level, _ = _droneid(b)
    assert level == Level.CONFIRMED and d.integrity_bits == 38 and d.payload == Payload.CLEAR
    v, d, level, _ = _droneid(b, copies=3)
    assert d.fields["messages_checked"] == 3 and d.integrity_bits < 38


def test_a_constant_word_is_no_message():
    """An empty block has a CRC-24A of zero: it is refused, and so is a message of zeros."""
    b = di.decode([(np.zeros(12000, complex), di.bank().pre, 0.0)])
    assert not b[0].ok and not b[0].block_ok
    bits, ok = lte_turbo.decode(np.ones((1, 7200)), 1408, lambda b: (di.crc24a(b) == 0) & b.any(axis=1))
    assert not ok[0]


def test_nothing_of_the_message_comes_out():
    content = b"SERIAL-NUMBER-0001" + bytes(range(68))
    _, d, _, _ = _droneid(sd.SYNTH.burst(np.random.default_rng(1), content))
    assert d.ok and set(d.fields) - {"fc_hz"} <= {"bursts", "messages_checked", "blocks_with_crc24", "message_types", "message_lengths", "versions", "shortest_interval_s", "snr_db_median"}
    said = repr(d.fields) + d.evidence + d.encryption + repr([e.stats for e in d.events]) + repr(d.search)
    assert "SERIAL" not in said and "5345" not in said
    assert "same" not in repr(di.decode([(np.zeros(12000, complex), di.bank().pre, 0.0)])[0])


# ------------------------------------------------------------------------------------------------ what is not this
@pytest.mark.parametrize("wid", IDS)
def test_noise_repeated_at_the_symbol_does_not_verify(wid):
    s = registry.synth(wid)
    rng = np.random.default_rng(11)
    for period_us in (1e3 / 15, 1e3 / 10.9375, 2 * 1096 / 15.36, 102.857):
        n = int(period_us * 1e-6 * s.fs)
        x = np.tile(noise_only(n, rng), int(s.duration_s * s.fs) // n)
        v = registry.verifier(wid).verify(emission(Case(add_noise(x, s.fs, s.fs, 20.0, rng), s.fs, s.fc_hz, s.bw_hz)))
        assert v.attempted and not v.verified, (wid, period_us, v.evidence)


def test_another_root_beside_it_is_refused():
    """LTE's uplink reference symbols of six blocks: length 71, one root 0.1 beside OcuSync 1's in the units of its own length."""
    s = registry.synth("dji_ocusync_uplink")
    for u in range(1, 71):
        z = np.exp(-1j * np.pi * u * np.arange(72) * (np.arange(72) % 71 + 1) / 71)
        sym = oc.symbol_of(np.r_[np.arange(-36, 0), np.arange(1, 37)], z, 256) * 256
        x = np.concatenate([np.zeros(9000), sym[-18:], sym, np.zeros(9000)])
        v = registry.verifier("dji_ocusync_uplink").verify(emission(Case(add_noise(x, s.fs, s.bw_hz, 30.0, np.random.default_rng(u)), s.fs, s.fc_hz, s.bw_hz)))
        assert not v.verified, (u, v.evidence)


def test_one_repetition_is_no_lightbridge_hop():
    """A hop of another link, shorter than four Lightbridge symbols and far above the noise, lies in one of the four prefixes; there a chance likeness is all it takes (OcuSync 3 hops of 0.5 ms did this on
    DroneDetect V2). Here: 1.1 MHz wide noise that repeats once after 91.43 us."""
    from scipy import signal as sps
    rng = np.random.default_rng(5)
    fs = 2.8e6
    burst = sps.fftconvolve(noise_only(700, rng), sps.firwin(65, 0.55e6, fs=fs), "same")
    burst[300: 340] = burst[300 + 256: 340 + 256]
    x = np.zeros(int(0.02 * fs), dtype=complex)
    x[20000: 20700] = burst
    v = registry.verifier("dji_lightbridge_uplink").verify_iq(add_noise(x, fs, 1.1e6, 40.0, rng), fs, 2430e6)
    assert v.attempted is not None and not v.verified, v.evidence


def test_generations_are_told_apart():
    for wid in ("dji_ocusync_link", "dji_ocusync_uplink"):
        s = type(registry.synth(wid))()
        for g in (1, 2, 3):
            s.generation = g
            v, d, level, _ = run_stages(wid, s.case(np.random.default_rng(g), 12.0))
            assert level == Level.VERIFIED and d.fields["generation"] == g and d.payload == Payload.PROPRIETARY and not d.ok


def test_makers_addresses():
    dji, other = bytes.fromhex("60601f010203"), bytes.fromhex("0050f2010203")
    assert wl.maker(b"\xb4\x00\x00\x00" + dji + other) == "DJI" and wl.maker(b"\xb4\x00\x00\x00" + other + dji) == "DJI"
    assert wl.maker(b"\xd4\x00\x00\x00" + other + dji) is None                                    # an acknowledgement has one address
    assert wl.maker(b"\x08\x00\x00\x00" + other * 3) is None
    assert set(wl.summary([b"\xb4\x00\x00\x00" + dji + other + b"\0" * 4])) == {"frame_kinds", "makers"}


# ------------------------------------------------------------------------------------------------ the recordings
CASES = [("CLEAN/AIR_HO", 1, "dji_ocusync_uplink", 3), ("CLEAN/MP2_HO", 1, "dji_ocusync_uplink", 2), ("CLEAN/MP1_FY", 1, "dji_ocusync_uplink", 1)]


@pytest.mark.data
@pytest.mark.slow
@pytest.mark.skipif(not DATA.is_dir(), reason="DroneDetect V2 is not on this machine")
@pytest.mark.parametrize("folder,index,wid,generation", CASES)
def test_dronedetect_uplinks(folder, index, wid, generation):
    from nacw.core.capture import CaptureIQ
    from nacw.core.types import Emission
    cap = CaptureIQ(sorted((DATA / folder).glob("*.dat"))[index], "cf32_le", 60e6, 2437.5e6, backend="numpy")
    seen = []
    for fc in (2425.5e6, 2431.5e6, 2443.5e6, 2447.5e6):
        v = registry.verifier(wid).verify(Emission(source=cap, f_lo=fc - 5e5, f_hi=fc + 5e5))
        if v.verified:
            seen.append(v.measurements["generation"])
    assert seen and set(seen) == {generation}


def test_expresslrs_packets_lie_on_their_channel():
    """The band estimate of the LoRa search can be a third of the band off (the ripple of a chirp's spectrum); a link's packets lie on its raster, so its boxes hold them."""
    from nacw.core.types import Emission
    from tools import wave3j_scene
    import tempfile
    from pathlib import Path
    from nacw.core import registry
    from nacw.core.capture import CaptureIQ
    with tempfile.TemporaryDirectory() as d:
        wave3j_scene.build(Path(d), scene=[("expresslrs_2g4", 2436.4e6, "250")], rate=20e6, fc=2440e6, seconds=0.05)
        cap = CaptureIQ(next(Path(d).rglob("*.sigmf-data")), "ci16_le", 20e6, 2440e6, backend="numpy")
        v = registry.verifier("expresslrs_2g4").verify(Emission(source=cap, f_lo=2435.87e6, f_hi=2436.85e6))
    assert v.events and not v.verified      # (whose LoRa packets they are has no bound: a best guess)
    assert all(abs(0.5 * (e.f_lo + e.f_hi) - 2436.4e6) < 50e3 for e in v.events)
