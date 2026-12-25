"""UAT ground uplink: apart from aircraft's messages, the station's header, constant words refused, and `uat_978` still reads the same frames."""
from __future__ import annotations

import numpy as np

from nacw.core import registry
from nacw.core.types import Level
from nacw.pipeline.confidence import ladder
from nacw.synth.waveforms import uat_978 as adsb
from nacw.synth.waveforms import uat_978_ground_uplink as sy
from nacw.synth.waveforms._base import Case, add_noise, emission

V, D = registry.verifier("uat_978_ground_uplink"), registry.demodulator("uat_978_ground_uplink")


def _run(x, fs, snr=20.0, seed=0):
    c = Case(add_noise(x.astype(np.complex64), fs, 1.3e6, snr, np.random.default_rng(seed), 1.0), fs, 978e6, 1.3e6)
    v = V.verify(emission(c))
    d = D.demod(emission(c), v)
    return c, v, d, ladder(0.5, v, d)[0]


def test_aircraft_messages_are_no_uplink():
    for k in range(6):
        rng = np.random.default_rng(k)
        x = np.zeros(int(0.03 * adsb.SYNTH.fs), dtype=np.complex64)
        for i in range(8):
            y = adsb.uat_modulate(adsb.uat_adsb_frame_bits(adsb.uat_adsb_payload(int(rng.integers(1 << 24)), int(rng.integers(0, 4)), 0, 40.0, -100.0)), adsb.SYNTH.fs)
            a = int((1e-3 + 3e-3 * i) * adsb.SYNTH.fs)
            x[a: a + len(y)] = y
        _, v, d, lvl = _run(x, adsb.SYNTH.fs, seed=k)
        assert v.attempted and lvl < Level.VERIFIED and v.measurements["syncs"] == 0 and not D.demod(emission(_run(x, adsb.SYNTH.fs)[0])).ok


def test_the_other_id_s_uplink_and_ours_read_the_same():
    """Frames of either transmitter in either receiver."""
    b = adsb.uat_uplink_frame_bits(adsb.uat_uplink_payload(30.0, -100.0, 11, 7, adsb.uat_info_frame(bytes(range(50)))))
    x = np.concatenate([np.zeros(4000), adsb.uat_modulate(b, adsb.SYNTH.fs), np.zeros(4000)])
    _, v, d, lvl = _run(x, adsb.SYNTH.fs)
    assert lvl == Level.CONFIRMED and d.fields["stations"] == [{"slot_id": 11, "tisb_site_id": 7, "utc_coupled": True}] and d.fields["information_frames"] == {"FIS-B": 1}
    assert not {"lat", "lon"} & set(str(d.fields).split("'"))
    c = sy.SYNTH.case(np.random.default_rng(1), 20.0)
    o = registry.demodulator("uat_978").demod(emission(c), registry.verifier("uat_978").verify(emission(c)))
    assert {(s["tisb_site_id"], s["slot_id"]) for s in o.fields["uplink_stations"]} == set(c.truth["stations"])


def test_a_dead_frame_is_refused():
    from nacw.core.bits import int_to_bits
    b = np.concatenate([int_to_bits(0x153225B1D, 36), np.zeros(4416, dtype=np.uint8)])
    x = np.concatenate([np.zeros(4000), adsb.uat_modulate(b, adsb.SYNTH.fs), np.zeros(4000)])
    _, v, d, lvl = _run(x, adsb.SYNTH.fs)
    assert not d.ok and lvl < Level.CONFIRMED
