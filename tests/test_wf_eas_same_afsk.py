"""EAS / SAME: the three hosts (AM, NBFM, mono WFM), the 2-of-3 vote with bit errors in one copy, EOM-only and single
random-content bursts (never confirmed), the sync bound, and the encoder's tables against the decoder's.

    python -m pytest -q tests/test_wf_eas_same_afsk.py
"""
from __future__ import annotations

import numpy as np
import pytest

from nacw.core.dsp import same
from nacw.core.types import Level, Payload
from nacw.pipeline.confidence import ladder
from nacw.stage2_verify.base import log10_pattern_pfa
from nacw.stage2_verify.waveforms import eas_same_afsk as s2
from nacw.stage2_verify.waveforms import fm_broadcast as fm2
from nacw.stage2_verify.waveforms import noaa_weather_radio as nwr2
from nacw.stage3_demod.waveforms import eas_same_afsk as s3
from nacw.synth.waveforms import eas_same_afsk as enc
from nacw.synth.waveforms._base import Case, add_noise, emission

NWSI_TOR = "ZCZC-WXR-TOR-039173-039051-139069+0030-1591829-KCLE/NWS-"


def _host_case(rng, audio: np.ndarray, host: str, snr: float, fs: float) -> Case:
    if host == "am":
        x, bw, fc = enc.am(audio, 0.8), 10e3, 1000e3
    elif host == "nbfm":
        x, bw, fc = enc.nbfm(audio, fs, 4500.0), 16e3, 162.55e6
    else:
        x, bw, fc = enc.wfm_mono(audio, fs, 60e3), 200e3, 101.1e6
    x = (x * np.exp(2j * np.pi * (rng.uniform(-20, 20) if host == "am" else rng.uniform(-1500, 1500)) * np.arange(len(x)) / fs)).astype(np.complex64)
    return Case(add_noise(x, fs, bw, snr, rng), fs, fc, bw, {}, snr)


def _run(case: Case):
    em = emission(case)
    v = s2.VERIFIER.verify(em)
    d = s3.DEMODULATOR.demod(em, v if v.verified else None)
    return v, d, ladder(0.5, v, d if v.verified else None)[0]


def test_encoder_tables_are_inside_the_decoder_tables():
    """The encoder's event / state lists were typed separately from the decoder's tables (from the same documents):
    every code it sends must be one the decoder accepts, and every random header must parse."""
    assert set(enc.EVENTS) <= set(same.EVENT_CODES) and set(enc.ORGS) == set(same.ORIGINATORS)
    assert set(enc.STATES) <= set(same.STATE_CODES)
    rng = np.random.default_rng(0)
    for _ in range(200):
        h, truth = enc.random_header(rng)
        f = same.parse_header(h[4:])
        assert f is not None and f["header"] == h and f["locations"] == truth["locations"]
    assert enc.F_MARK == pytest.approx(same.MARK_HZ, abs=0.05) and enc.F_SPACE == same.SPACE_HZ
    assert enc.BIT_SEC == pytest.approx(same.BIT_S)


@pytest.mark.parametrize("host,fs", [("am", 50e3), ("nbfm", 50e3), ("wfm", 480e3)])
def test_full_sequence_on_each_host(host, fs):
    rng = np.random.default_rng({"am": 1, "nbfm": 2, "wfm": 3}[host])
    a, ev = enc.transmission(rng, fs, NWSI_TOR, copies=3, eom=True, attention="eas" if host != "nbfm" else "wat")
    v, d, lvl = _run(_host_case(rng, a, host, 15.0, fs))
    assert v.verified and lvl == Level.CONFIRMED
    assert v.measurements["host"] == {"am": "am", "nbfm": "fm", "wfm": "wfm"}[host]
    assert v.measurements["header_syncs"] >= 3 and v.measurements["eom_syncs"] >= 3
    pauses = v.measurements["burst_pauses_s"]
    assert pauses[0] == pytest.approx(1.0, abs=0.07) and pauses[1] == pytest.approx(1.0, abs=0.07)   # 1 s +- 5 %
    assert d.fields["header"] == NWSI_TOR and d.fields["event_name"] == "Tornado Warning" and d.fields["sender"] == "KCLE/NWS"
    assert d.fields["issue_day"] == 159 and d.fields["issue_hhmm"] == "1829" and d.fields["valid_minutes"] == 30
    assert d.fields["locations"] == ["039173", "039051", "139069"] and d.fields["copies"] == 3 and d.fields["eom_bursts"] == 3
    assert d.integrity_bits == pytest.approx(same.GRAMMAR_ANY_BITS + 2 * 8 * (len(NWSI_TOR) - 4), abs=0.5)
    assert d.payload == Payload.CLEAR and d.encryption.startswith("none") and d.depth == "D3"


def test_bit_errors_in_one_copy_are_outvoted():
    """Copy 2 is hit by a strong interfering tone over half its header: it does not parse on its own, the bitwise
    vote of the three copies does, and the repetition bits shrink by the positions copy 2 got wrong."""
    rng = np.random.default_rng(4)
    fs = 50e3
    a, ev = enc.transmission(rng, fs, NWSI_TOR, copies=3)
    h2 = [e for e in ev if e[0] == "header"][1]
    i0, i1 = int((h2[1] + 0.5) * fs), int((h2[1] + 0.75) * fs)
    t = np.arange(i1 - i0) / fs
    a = a.copy()
    a[i0:i1] += 1.2 * np.sin(2 * np.pi * 1800.0 * t)
    v, d, lvl = _run(_host_case(rng, a / np.max(np.abs(a)), "am", 25.0, fs))
    assert lvl == Level.CONFIRMED and d.fields["header"] == NWSI_TOR
    assert d.fields["copy_parsed"] == [True, False, True] and d.fields["copy_errors"][1] > 0
    assert d.fields["copy_errors"][0] == d.fields["copy_errors"][2] == 0
    full = 2 * 8 * (len(NWSI_TOR) - 4)
    assert 24 < d.fields["repetition_bits"] < full


def test_eom_only_verifies_and_never_confirms():
    rng = np.random.default_rng(5)
    fs = 50e3
    parts = [np.zeros(int(0.2 * fs))]
    for _ in range(3):
        parts += [enc.afsk(enc.burst_bytes("NNNN"), fs), np.zeros(int(1.0 * fs))]
    v, d, lvl = _run(_host_case(rng, np.concatenate(parts), "am", 20.0, fs))
    assert v.verified and v.measurements["eom_syncs"] == 3 and v.measurements["header_syncs"] == 0
    assert not d.ok and d.variant == "eom" and lvl == Level.VERIFIED and d.fields["eom_bursts"] == 3


def test_single_random_content_burst_never_confirms():
    """Preamble + 'ZCZC' + random 7-bit ASCII: the sync verifies (it is the sync), the content never parses."""
    fs = 50e3
    for seed in range(8):
        rng = np.random.default_rng(100 + seed)
        junk = "ZCZC" + "".join(chr(int(c)) for c in rng.integers(32, 127, 60))
        a = np.concatenate([np.zeros(int(0.2 * fs)), enc.afsk(enc.burst_bytes(junk), fs), np.zeros(int(0.2 * fs))])
        v, d, lvl = _run(_host_case(rng, a, "am", 25.0, fs))
        assert v.verified and not d.ok and lvl == Level.VERIFIED


def test_random_afsk_without_sync_is_not_verified():
    fs = 50e3
    rng = np.random.default_rng(6)
    a = np.concatenate([np.zeros(int(0.2 * fs)), enc.afsk(bytes(int(c) for c in rng.integers(0, 256, 200)), fs),
                        np.zeros(int(0.2 * fs))])
    v, d, lvl = _run(_host_case(rng, a, "am", 25.0, fs))
    assert not v.verified and not s3.DEMODULATOR.demod(emission(_host_case(rng, a, "am", 25.0, fs)), None).ok


def test_the_bound_is_the_sync_pattern_bound():
    rng = np.random.default_rng(7)
    a, _ = enc.transmission(rng, 50e3, NWSI_TOR, copies=3)
    v, _, _ = _run(_host_case(rng, a, "am", 20.0, 50e3))
    k = v.measurements["header_syncs"]
    assert v.log10_pfa == pytest.approx(log10_pattern_pfa(60, 4, v.measurements["sync_windows"], 3, n_patterns=2))
    assert k >= 3 and v.log10_pfa < -20


def test_eighth_bit_one_still_decodes():
    """47 CFR 11.31(a)(1): 'an eighth null bit (either 0 or 1)'; NWSI says 0. Both decode; the state is reported."""
    rng = np.random.default_rng(8)
    a, _ = enc.transmission(rng, 50e3, NWSI_TOR, copies=3, eighth_bit=1)
    v, d, lvl = _run(_host_case(rng, a, "am", 20.0, 50e3))
    assert lvl == Level.CONFIRMED and d.fields["eighth_bits"] == "1" and d.fields["header"] == NWSI_TOR


def test_hosts_are_not_claimed_by_nwr_or_fm_broadcast():
    """The synthetic host (AM at 1000 kHz) and mono WFM without pilot / RDS are not verified by the two verifiers that
    could claim SAME hosts; SAME on NWR NBFM is (correctly) verified by noaa_weather_radio."""
    rng = np.random.default_rng(9)
    a, _ = enc.transmission(rng, 480e3, NWSI_TOR, copies=1)
    wfm = _host_case(rng, a, "wfm", 25.0, 480e3)
    wfm.fc_hz = 98.1e6
    assert not fm2.VERIFIER.verify(emission(wfm)).verified
    a50, _ = enc.transmission(rng, 50e3, NWSI_TOR, copies=1)
    c = _host_case(rng, a50, "am", 25.0, 50e3)
    c.fc_hz = 162.475e6
    assert not nwr2.VERIFIER.verify(emission(c)).verified
    n = _host_case(rng, a50, "nbfm", 25.0, 50e3)
    assert nwr2.VERIFIER.verify(emission(n)).verified


def test_programme_audio_never_verifies():
    """Speech-like programme audio on AM and NBFM hosts (the NWR test transmitter's voice): no SAME sync."""
    from nacw.synth.waveforms.noaa_weather_radio import speech_like
    for seed in range(6):
        rng = np.random.default_rng(200 + seed)
        a = speech_like(rng, 50e3, 3.0)
        for host in ("am", "nbfm"):
            v, d, lvl = _run(_host_case(rng, a, host, 25.0, 50e3))
            assert not v.verified and not d.ok


def test_batched_emissions_match_one_by_one():
    rng = np.random.default_rng(10)
    cases = []
    for k in range(3):
        a, _ = enc.transmission(rng, 50e3, enc.random_header(rng)[0], copies=3 if k != 1 else 0)
        cases.append(_host_case(rng, a, "am", 20.0, 50e3))
    n = min(len(c.iq) for c in cases)
    fe = s2.front_end(np.stack([c.iq[:n] for c in cases]), 50e3)
    ss = s2.search(fe)
    for b, c in enumerate(cases):
        rb = s2.VERIFIER.result_of(fe, ss, b, "narrow")
        r1 = s2.VERIFIER.verify_iq(c.iq[:n], 50e3, c.fc_hz)
        assert rb.verified == r1.verified and rb.measurements["header_syncs"] == r1.measurements["header_syncs"]
        d = s3.decode_search(fe, ss, b)
        assert d.ok == r1.verified
