"""Negative sets: no verifier verifies and no demodulator passes on noise, on another waveform's frames, or on the
signals that are neither.

For every waveform with a SYNTH test transmitter: its verifier, and its demodulator run on its own (no verifier
result, the full search), against
  * noise only: NOISE_FAST seeds in the quick set, NOISE_SLOW seeds with `-m slow`;
  * the synthetic frames of each of the other waveforms at 20 dB, centred on this waveform's channel (`-m slow`;
    one sample pair per source in the quick set);
  * the hard sources of the audit of false positives (tools/audit_false_positives.py OTHER: clocks, combs, chirps,
    analogue FM, random FSK and PSK, noise repeated periodically ...), through the pipeline's own entry point: the
    cases that verified before phase 17V in the quick set (HARD_FAST), every target x source with `-m slow`.
Zero false verifications, zero false demodulator passes (ok), zero confirmations. A failure here is a bug in the
verifier or demodulator, not a test to loosen. The exceptions are declared: by the source's transmitter, frames that
ARE emissions of the target as well (`SYNTH.also_valid_as`: NAN and AWDL action frames are 802.11 non-HT PPDUs, which
the non-HT verifier rightly verifies); and by HARD_LIMITS below, a pair no measurement tells apart, with its reason.

"Not verified" is a pass only for a verifier that ran (phase 17V): a stage that raises fails the test (strict mode, and
an "error ..." result), and so does one that was never tried because the signal is too short for it (foreign_case makes
it long enough). On the CuPy backend the stages run on the device engine inside a stage scope, as in the pipeline, and
the module checks that every cut they were handed was a device array.

    python -m pytest -m slow tests/test_negative_sets.py [-k dmr]
"""
from __future__ import annotations

import zlib

import numpy as np
import pytest

from nacw.core import registry, stage_engine
from nacw.core.capture import SnippetSource
from nacw.core.types import Level
from nacw.pipeline.confidence import ladder
from nacw.synth.waveforms._base import emission
from tools.audit_false_positives import NO_NOISE, OTHER, judge, other_trial

from tests._stages import WAVEFORMS, foreign_case, noise_case, rides_on

NOISE_FAST, NOISE_SLOW = 3, 25


@pytest.fixture(scope="module", autouse=True)
def device_arrays_are_used():
    """Counts the cuts the stages are handed: on the device engine every one must be a CuPy array."""
    from nacw.core.backend import on_gpu
    n, real = {"device": 0, "host": 0}, SnippetSource.extract

    def extract(self, *a, **k):
        y = real(self, *a, **k)
        if stage_engine.in_scope():
            n["device" if on_gpu(y[0]) else "host"] += 1
        return y
    SnippetSource.extract = extract
    try:
        yield n
    finally:
        SnippetSource.extract = real
    want, other = ("device", "host") if stage_engine.current_engine() == "device" else ("host", "device")
    assert n[other] == 0 and n[want] > 0, f"the {stage_engine.current_engine()} engine handed out {n}"


def _ran(wid: str, r, what: str) -> None:
    """A result is evidence only when the stage ran to its end: neither a crash nor a signal it could not test."""
    assert not stage_engine.is_error(r), f"{wid} crashed on {what}: {r.evidence}"
    assert r.attempted, f"{wid} was not tried on {what}: {r.evidence}"


def _assert_negative(wid: str, case, what: str, signature_shared: bool = False):
    with stage_engine.stage_scope(), stage_engine.strict():
        v = registry.verifier(wid).verify(emission(case))
        _ran(wid, v, what)
        assert signature_shared or not v.verified, f"{wid} verified {what}: {v.evidence} (log10 Pfa {v.log10_pfa})"
        d = registry.demodulator(wid).demod(emission(case), None)
    assert not stage_engine.is_error(d), f"{wid} demodulator crashed on {what}: {d.evidence}"
    assert not d.ok, f"{wid} demodulator passed on {what}: {d.evidence} ({d.integrity_bits:.1f} bits)"
    lvl, _, _ = ladder(0.5, v, d)
    assert lvl < (Level.CONFIRMED if signature_shared else Level.VERIFIED)


@pytest.mark.parametrize("wid", WAVEFORMS)
def test_noise_fast(wid):
    for i in range(NOISE_FAST):
        _assert_negative(wid, noise_case(wid, np.random.default_rng(500 + i)), f"noise seed {500 + i}")


@pytest.mark.slow
@pytest.mark.parametrize("wid", WAVEFORMS)
def test_noise_many_seeds(wid):
    for i in range(NOISE_SLOW):
        _assert_negative(wid, noise_case(wid, np.random.default_rng(900 + i)), f"noise seed {900 + i}")


def overlap(target: str, source: str) -> bool:
    """A pair whose frames legitimately belong to both waveforms (an LTE-M cell is an LTE cell): declared by either
    test transmitter's `overlaps` tuple. Such a pair is not a negative; each declaring waveform tests the real
    boundary in its own tests/test_wf_<id>.py (e.g. lte_m must not confirm an LTE cell whose MIB names no SIB1-BR)."""
    return (target in getattr(registry.synth(source), "overlaps", ())) or (source in getattr(registry.synth(target), "overlaps", ()))


def _also(source: str) -> tuple:
    return tuple(getattr(registry.synth(source), "also_valid_as", ()))


def _pairs():
    return [pytest.param(t, s, marks=pytest.mark.xfail(strict=True, reason=FOUND[t, s])) if (t, s) in FOUND else (t, s)
            for t in WAVEFORMS for s in WAVEFORMS if s != t and not overlap(t, s) and t not in _also(s)]


# (target, source): a false verification found and not repaired (strict: a repair must take its line out)
FOUND: dict = {}


@pytest.mark.slow
@pytest.mark.parametrize("target,source", _pairs())
def test_other_waveforms(target, source):
    if rides_on(source, target):
        pytest.skip(f"{source} frames are {target} packets")
    rng = np.random.default_rng(zlib.crc32(f"{target}<{source}".encode()))
    _assert_negative(target, foreign_case(target, source, rng, 20.0), f"{source} frames at 20 dB", rides_on(target, source) or (target, source) in HARD_LIMITS)


@pytest.mark.parametrize("wid", WAVEFORMS)
def test_other_waveforms_fast(wid):
    """One foreign source per target in the quick set (the next waveform in the list)."""
    others = [w for w in WAVEFORMS if w != wid and not overlap(wid, w) and wid not in _also(w)]
    if not others:
        pytest.skip("only one waveform has a test transmitter")
    src = others[WAVEFORMS.index(wid) % len(others)]
    if rides_on(src, wid):
        pytest.skip(f"{src} frames are {wid} packets")
    _assert_negative(wid, foreign_case(wid, src, np.random.default_rng(77), 20.0), f"{src} frames at 20 dB", rides_on(wid, src))


# ------------------------------------------------------------------------------------------ neither noise nor a waveform of the library (phase 17V)
# Pairs that verify because nothing in the signal tells them apart, each with its reason. Nothing here may confirm.
HARD_LIMITS = {
    ("microwave_oven", "mains-clocked sweep"): "the carrier of a device that sweeps a megahertz or more in 2 to 9 ms, once in every frame of 60 or 120 a second, meets every condition a magnetron does; "
                                               "no measurement at hand tells them apart (audit of 2026-12-28; the level stops at verified)",
    ("air_band_voice", "AM"): "speech-like double-sideband AM on an air-band channel is what the waveform is; speech carries no check",
    ("noaa_weather_radio", "analogue FM"): "continuous FM voice on a weather channel is all a weather station sends between its alarms",
    ("noaa_weather_radio", "chirp"): "a slow sweep passes for voice under the discriminator (1 of 84)",
    ("noaa_weather_radio", "4-FSK"): "another constant-envelope FM emission on a weather channel (1 scene of the live audit of phase 19L)",
    ("noaa_weather_radio", "edacs_control"): "an EDACS carrier placed on a 162 MHz weather channel, which no band plan allows: constant-envelope FM again (4 of 20 pieces verified, none confirmed)",
    ("iem_ifb_fm_stereo", "stereo studio link at low deviation"): "a station's multiplex on a 944 to 952 MHz link set to a monitor's deviation: the same pilot, subcarrier and level; its RDS, where it has any, is not read here (tests/test_wf_iem_ifb_fm_stereo.py)",
    ("pocsag", "periodic noise"): "noise repeated at the batch period of 544 bits: one chance match of the sync word (2 errors) comes back in every batch",
}
# (target, source, SNR, trials of the audit): the first ones that verified before phase 17V, with bounds down to 10^-24053
HARD_FAST = [
    # digital selective calling: tones, sweeps and voice under the discriminator, and noise repeated every 20 bits, as the phasing's own first character is
    ("vhf_dsc_ch70", "periodic noise", 10.0, (0, 1, 2, 3)), ("vhf_dsc_ch70", "analogue FM", 30.0, (0, 1, 2)), ("vhf_dsc_ch70", "chirp", 30.0, (0, 1)), ("vhf_dsc_ch70", "GFSK", 30.0, (0, 1)),
    ("nr_ul", "spread-spectrum clock", 30.0, (8, 15, 16)), ("nr_ul", "spread-spectrum clock", 10.0, (1, 3, 4)), ("nr_ul", "spur comb", 30.0, (4, 15, 19)),
    ("nr_ul", "constant", 10.0, (5, 10)), ("fm_broadcast", "periodic noise", 10.0, (0, 2, 3, 9)), ("fm_broadcast", "chirp", 10.0, (34,)),
    ("fm_broadcast", "spread-spectrum clock", 30.0, (37,)), ("dmr", "GFSK", 30.0, (7, 12, 19, 38, 39)), ("dmr", "GFSK", 10.0, (4, 34, 43)),
    ("p25_phase1", "GFSK", 30.0, (0, 9, 47)), ("hd_radio_fm", "periodic noise", 10.0, (0, 1, 5, 7)), ("lte_ul", "analogue FM", 10.0, (2, 4, 14, 38)),
    ("lte_ul", "chirp", 10.0, (6, 25)), ("lte_ul", "spur comb", 30.0, (2, 17)), ("lora_us915", "chirp", 10.0, (11, 15, 21, 32)),
    ("lora_us915", "chirp", 30.0, (13, 17)),
    # wave 3C: two that verified as the first form of the phase 2 verifier had it, and the kinds nearest to each new waveform
    ("p25_phase2_tdma_outbound", "chirp", 0.0, (15, 35)), ("p25_phase2_tdma_outbound", "chirp", 10.0, (192,)), ("p25_phase2_tdma_outbound", "chirp", 30.0, (123,)),
    ("p25_phase2_tdma_outbound", "pi/4-DQPSK", 30.0, (0, 1, 2)), ("p25_phase2_tdma_outbound", "periodic noise", 10.0, (0, 1, 2, 3)),
    ("nxdn", "4-FSK", 30.0, (0, 1, 2, 3)), ("nxdn", "GFSK", 30.0, (0, 1, 2, 3)), ("nxdn", "periodic noise", 10.0, (0, 1, 2, 3)),
    ("zwave_908", "GFSK", 30.0, (0, 1, 2)), ("zwave_908", "OOK", 30.0, (0, 1)), ("wisun_sun_fsk_900", "GFSK", 30.0, (0, 1, 2)), ("wisun_sun_fsk_900", "4-FSK", 30.0, (0, 1)),
    # wave 3D: what each new waveform's first form took for itself (a sweeping clock and a pulse train at 36 us for DME), and the kinds nearest to it
    ("dme", "spread-spectrum clock", 10.0, (6, 11, 16)), ("dme", "pulses", 10.0, (2, 9, 28)), ("dme", "chirp", 10.0, (36,)), ("dme", "OOK", 30.0, (0, 1)), ("dme", "periodic noise", 10.0, (0, 1, 2, 3)),
    ("ssr_mode_ac_reply_1090", "pulses", 30.0, (0, 1, 2)), ("ssr_mode_ac_reply_1090", "OOK", 30.0, (0, 1, 2)), ("ssr_mode_ac_reply_1090", "periodic noise", 10.0, (0, 1, 2, 3)),
    ("ssr_interrogation_1030", "pulses", 30.0, (0, 1, 2)), ("ssr_interrogation_1030", "OOK", 30.0, (0, 1, 2)), ("ssr_interrogation_1030", "QPSK", 30.0, (0, 1)),
    ("air_band_voice", "OOK", 30.0, (0, 1, 2)), ("air_band_voice", "analogue FM", 30.0, (0, 1, 2)), ("air_band_voice", "tone", 30.0, (0, 1)), ("air_band_voice", "spur comb", 30.0, (0, 1, 2)),
    ("acars_vhf", "AM", 30.0, (0, 1)), ("acars_vhf", "GFSK", 30.0, (0, 1)), ("vdl2_136975", "pi/4-DQPSK", 30.0, (0, 1, 2)), ("vdl2_136975", "periodic noise", 10.0, (0, 1, 2)),
    ("uat_978_ground_uplink", "GFSK", 30.0, (0, 1, 2)), ("uat_978", "GFSK", 30.0, (0, 1)),
    # wave 3E: the kinds nearest to each new waveform
    ("p25_phase1_lsm", "pi/4-DQPSK", 30.0, (0, 1, 2)), ("p25_phase1_lsm", "4-FSK", 30.0, (0, 1)), ("p25_phase1_lsm", "GFSK", 30.0, (0, 1)),
    ("lmr_analog_nbfm", "analogue FM", 30.0, (0, 1, 2)), ("lmr_analog_nbfm", "spread-spectrum clock", 30.0, (0, 1, 2)), ("lmr_analog_nbfm", "chirp", 30.0, (0, 1, 2)), ("lmr_analog_nbfm", "spur comb", 30.0, (0, 1, 2)),
    ("lmr_analog_nbfm", "periodic noise", 10.0, (0, 1, 2)), ("lmr_analog_nbfm", "AM", 30.0, (0, 1)), ("aprs_ax25_1200", "analogue FM", 30.0, (0, 1)), ("aprs_ax25_1200", "periodic noise", 10.0, (0, 1)),
    ("mdc1200", "analogue FM", 30.0, (0, 1)), ("mdc1200", "periodic noise", 10.0, (0, 1, 2)), ("ais", "GFSK", 30.0, (0, 1, 2)), ("ais", "chirp", 30.0, (0, 1)), ("ais", "periodic noise", 10.0, (0, 1)),
    ("ysf_c4fm", "4-FSK", 30.0, (0, 1, 2)), ("ysf_c4fm", "periodic noise", 10.0, (0, 1, 2)), ("dstar", "GFSK", 30.0, (0, 1, 2)), ("dstar", "periodic noise", 10.0, (0, 1, 2)),
    ("packet_9600_g3ruh", "GFSK", 30.0, (0, 1, 2)), ("packet_9600_g3ruh", "tone", 30.0, (0, 1)), ("packet_9600_g3ruh", "analogue FM", 30.0, (0, 1)), ("packet_9600_g3ruh", "periodic noise", 10.0, (0, 1, 2)),
    # wave 3F: noise repeated after ATSC 3.0's own 16K symbol, sweeps (a Zadoff-Chu sequence is one) and lines in its channel
    ("atsc3_tv", "periodic noise", 10.0, (0, 1, 2, 3)), ("atsc3_tv", "chirp", 30.0, (0, 1, 2)), ("atsc3_tv", "spur comb", 30.0, (0, 1, 2)), ("atsc3_tv", "spread-spectrum clock", 30.0, (0, 1)),
    ("atsc3_tv", "tone", 30.0, (0, 1)), ("atsc3_tv", "pulses", 30.0, (0, 1)),
    # burst sdars: noise repeated after the format's own symbol or frame, other single and multicarrier signals
    ("sirius_xm_terrestrial", "periodic noise", 10.0, (0, 1, 2, 3)), ("sirius_xm_terrestrial", "OFDM", 30.0, (0, 1)), ("sirius_xm_terrestrial", "pulses", 30.0, (0, 1)), ("sirius_xm_terrestrial", "tone", 30.0, (0,)),
    ("sirius_xm", "periodic noise", 10.0, (0, 1, 2, 3)), ("sirius_xm", "QPSK", 30.0, (0, 1, 2)), ("sirius_xm", "pulses", 30.0, (0, 1)), ("sirius_xm", "tone", 30.0, (0,)), ("sirius_xm", "spur comb", 30.0, (0, 1)),
    # wave 3G: two-level FSK, repetition and lines beside Gridstream's
    ("landis_gyr_gridstream_900", "GFSK", 30.0, (0, 1, 2)), ("landis_gyr_gridstream_900", "4-FSK", 30.0, (0, 1)), ("landis_gyr_gridstream_900", "periodic noise", 10.0, (0, 1, 2)), ("landis_gyr_gridstream_900", "OOK", 30.0, (0, 1)),
    ("landis_gyr_gridstream_900", "spur comb", 30.0, (0, 1)), ("landis_gyr_gridstream_900", "chirp", 30.0, (0, 1)),
    ("itron_idm", "OOK", 30.0, (0, 1, 2)), ("itron_idm", "pulses", 30.0, (0, 1)), ("itron_idm", "periodic noise", 10.0, (0, 1, 2)), ("itron_idm", "AM", 30.0, (0, 1)),
    ("neptune_r900", "OOK", 30.0, (0, 1, 2)), ("neptune_r900", "pulses", 30.0, (0, 1, 2)), ("neptune_r900", "periodic noise", 10.0, (0, 1, 2)), ("neptune_r900", "AM", 30.0, (0, 1)), ("neptune_r900", "spur comb", 30.0, (0, 1)),
    ("uhf_rfid_gen2_reader_900", "OOK", 30.0, (0, 1, 2)), ("uhf_rfid_gen2_reader_900", "pulses", 30.0, (0, 1, 2)), ("uhf_rfid_gen2_reader_900", "tone", 30.0, (0, 1)), ("uhf_rfid_gen2_reader_900", "spur comb", 30.0, (0, 1)), ("uhf_rfid_gen2_reader_900", "AM", 30.0, (0, 1)),
    ("uhf_rfid_gen2_reader_900", "periodic noise", 10.0, (0, 1)),
    # wave 3H: two-level FSK with no address of its own, repetition; what is switched, swept or steady beside a magnetron
    ("nordic_esb_2g4_gfsk", "GFSK", 30.0, (0, 1, 2)), ("nordic_esb_2g4_gfsk", "4-FSK", 30.0, (0, 1)), ("nordic_esb_2g4_gfsk", "periodic noise", 10.0, (0, 1, 2)), ("nordic_esb_2g4_gfsk", "OOK", 30.0, (0, 1)),
    ("bluetooth_le_ext_adv", "GFSK", 30.0, (0, 1, 2)), ("bluetooth_le_ext_adv", "periodic noise", 10.0, (0, 1, 2)), ("bluetooth_le_ext_adv", "chirp", 30.0, (0, 1)),
    ("microwave_oven", "mains-clocked sweep", 30.0, (0, 1, 2, 3)), ("microwave_oven", "chirp", 30.0, (0, 1, 2)), ("microwave_oven", "spread-spectrum clock", 30.0, (0, 1, 2)), ("microwave_oven", "OOK", 30.0, (0, 1)), ("microwave_oven", "pulses", 30.0, (0, 1)), ("microwave_oven", "tone", 30.0, (0,)),
    # wave 3J: sweeps (a Zadoff-Chu sequence is one), repetition, lines and other carriers beside the aircraft links
    ("dji_ocusync_link", "chirp", 30.0, (0, 1, 2)), ("dji_ocusync_link", "periodic noise", 10.0, (0, 1, 2)), ("dji_ocusync_link", "spur comb", 30.0, (0, 1)),
    ("dji_ocusync_uplink", "chirp", 30.0, (0, 1, 2)), ("dji_ocusync_uplink", "periodic noise", 10.0, (0, 1, 2)), ("dji_ocusync_uplink", "spread-spectrum clock", 30.0, (0, 1)), ("dji_ocusync_uplink", "GFSK", 30.0, (0, 1)),
    ("dji_droneid_ocusync", "chirp", 30.0, (0, 1, 2)), ("dji_droneid_ocusync", "periodic noise", 10.0, (0, 1)),
    ("dji_lightbridge_link", "periodic noise", 10.0, (0, 1, 2)), ("dji_lightbridge_link", "GFSK", 30.0, (0, 1)), ("dji_lightbridge_link", "spur comb", 30.0, (0, 1)),
    ("dji_lightbridge_uplink", "GFSK", 30.0, (0, 1, 2)), ("dji_lightbridge_uplink", "periodic noise", 10.0, (0, 1, 2)), ("dji_lightbridge_uplink", "tone", 30.0, (0, 1)), ("dji_lightbridge_uplink", "spur comb", 30.0, (0, 1)),
    ("dji_lightbridge_uplink", "constant", 10.0, (0, 1)), ("expresslrs_2g4", "chirp", 30.0, (0, 1, 2)), ("analog_video_fpv", "chirp", 30.0, (0, 1, 7)), ("analog_video_fpv", "chirp", 20.0, (7, 11)), ("expresslrs_900", "chirp", 30.0, (0, 1, 2)), ("expresslrs_2g4", "periodic noise", 10.0, (0, 1)),
    # navigation aids of 108 to 118 MHz: other amplitude modulation, lines, repetition
    ("vor", "AM", 30.0, (0, 1, 2)), ("vor", "tone", 30.0, (0, 1, 2)), ("vor", "spur comb", 30.0, (0, 1, 2)), ("vor", "chirp", 30.0, (0, 1, 2)), ("vor", "OOK", 30.0, (0, 1, 2)), ("vor", "analogue FM", 30.0, (0, 1, 2)), ("vor", "periodic noise", 10.0, (0, 1, 2)),
    ("ils_localizer", "AM", 30.0, (0, 1, 2)), ("ils_localizer", "tone", 30.0, (0, 1, 2)), ("ils_localizer", "spur comb", 30.0, (0, 1, 2)), ("ils_localizer", "chirp", 30.0, (0, 1, 2)), ("ils_localizer", "OOK", 30.0, (0, 1, 2)), ("ils_localizer", "analogue FM", 30.0, (0, 1, 2)), ("ils_localizer", "periodic noise", 10.0, (0, 1, 2)),
    ("radiosonde_rs41", "GFSK", 30.0, (0, 1, 2)), ("radiosonde_rs41", "tone", 30.0, (0, 1)), ("radiosonde_rs41", "periodic noise", 10.0, (0, 1)),
    ("radiosonde_dfm", "GFSK", 30.0, (0, 1, 2)), ("radiosonde_dfm", "tone", 30.0, (0, 1)), ("radiosonde_dfm", "periodic noise", 10.0, (0, 1)),
    ("radiosonde_imet4", "analogue FM", 30.0, (0, 1, 2)), ("radiosonde_imet4", "tone", 30.0, (0, 1)), ("radiosonde_imet4", "periodic noise", 10.0, (0, 1)),
    ("radiosonde_lms6", "GFSK", 30.0, (0, 1, 2)), ("radiosonde_lms6", "tone", 30.0, (0, 1)), ("radiosonde_lms6", "periodic noise", 10.0, (0, 1)),
    # burst of 2026-12-27: sweeps, repetition (at its subframe and at three symbols) and OFDM beside the sidelink's fixed sequence
    ("cv2x_pc5", "periodic noise", 10.0, (0, 1, 2, 3)), ("cv2x_pc5", "chirp", 30.0, (0, 1, 2)), ("cv2x_pc5", "OFDM", 30.0, (0, 1, 2)), ("cv2x_pc5", "spread-spectrum clock", 30.0, (0, 1)),
    ("zwave_lr_912", "GFSK", 30.0, (0, 1)), ("zwave_lr_912", "periodic noise", 10.0, (0, 1)), ("zwave_lr_912", "chirp", 30.0, (0, 1)), ("zwave_lr_912", "OOK", 30.0, (0,)), ("zwave_lr_912", "spur comb", 30.0, (0,)),
    # Wi-Fi HaLow: repetition and lines at the spacing of its training field
    ("wifi_halow_80211ah", "periodic noise", 10.0, (0, 1, 2, 3)), ("wifi_halow_80211ah", "spur comb", 30.0, (0, 1, 2)), ("wifi_halow_80211ah", "chirp", 30.0, (0, 1)), ("wifi_halow_80211ah", "tone", 30.0, (0, 1)),
    ("lte_laa_b46", "periodic noise", 10.0, (0, 1)), ("lte_laa_b46", "chirp", 30.0, (0, 1)), ("lte_laa_b46", "spur comb", 30.0, (0, 1)), ("lte_laa_b46", "QPSK", 30.0, (0,)),      # burst of 2026-12-27
    # GPS L1 C/A: what repeats every millisecond or stands in lines (a code does both), and its own modulation with other data
    ("gps_l1_ca", "periodic noise", 10.0, (0, 1)), ("gps_l1_ca", "spur comb", 30.0, (0, 1)), ("gps_l1_ca", "tone", 30.0, (0,)), ("gps_l1_ca", "chirp", 30.0, (0,)), ("gps_l1_ca", "QPSK", 30.0, (0,)),
    ("glonass_l1of", "periodic noise", 10.0, (0,)), ("glonass_l1of", "spur comb", 30.0, (0,)), ("glonass_l1of", "tone", 30.0, (0,)), ("glonass_l1of", "chirp", 30.0, (0,)), ("glonass_l1of", "QPSK", 30.0, (0,)),
    ("galileo_e1_os", "periodic noise", 10.0, (0,)), ("galileo_e1_os", "spur comb", 30.0, (0,)), ("galileo_e1_os", "tone", 30.0, (0,)), ("galileo_e1_os", "chirp", 30.0, (0,)), ("galileo_e1_os", "QPSK", 30.0, (0,)),
    ("sensor_telemetry_433", "OOK", 30.0, (0, 1, 2)), ("sensor_telemetry_433", "pulses", 30.0, (0, 1, 2)), ("sensor_telemetry_433", "periodic noise", 10.0, (0, 1, 2)),
]
# signals that come back (tools/audit_false_positives.py REPEATING): the draws that verified before 2026-12-28, down to 10^-44, where a bound counted samples, symbols or subcarriers as independent
HARD_FAST += [("atsc3_tv", "keyed train", 10.0, (107,)), ("atsc3_tv", "keyed train", 25.0, (96,)), ("atsc3_tv", "frame without gaps", 25.0, (84, 124)), ("atsc3_tv", "repeated band noise", 10.0, (112, 179)),
              ("atsc3_tv", "repeated band noise", 25.0, (1, 105, 128)),
              ("sirius_xm_terrestrial", "frame without gaps", 10.0, (100, 159)), ("sirius_xm_terrestrial", "repeated band noise", 10.0, (40,)), ("sirius_xm_terrestrial", "stepped carrier", 10.0, (37,)),
              ("sirius_xm_terrestrial", "repeated band noise", 25.0, (145, 198)),
              ("sirius_xm", "repeated band noise", 10.0, (36,)), ("sirius_xm", "frame without gaps", 25.0, (11, 133)), ("sirius_xm", "repeated band noise", 25.0, (77, 118)),
              ("nr_ul", "keyed train", 10.0, (103, 130)), ("nr_ul", "frame without gaps", 10.0, (78, 126, 163, 270)), ("nr_ul", "keyed train", 10.0, (547,)), ("fm_broadcast", "periodic noise", 10.0, (159, 378)), ("lora_us915", "stepped carrier", 10.0, (55,)), ("lora_us915", "keyed train", 25.0, (119,)), ("nr_fr1_dl", "periodic noise", 10.0, (19,)), ("sirius_xm", "periodic noise", 10.0, (194,)), ("sirius_xm", "keyed train", 10.0, (231,)),
              *[(w, "periodic noise", 10.0, k) for w, k in (('cv2x_pc5', (17, 99, 129, 157)), ('atsc3_tv', (47, 65, 194)), ('sirius_xm_terrestrial', (13, 21, 33)))],      # (one of cv2x_pc5's confirmed)
              ("noaa_weather_radio", "frame without gaps", 10.0, (0, 10, 38)), ("noaa_weather_radio", "stepped carrier", 10.0, (2, 19, 22)), ("noaa_weather_radio", "stepped carrier", 25.0, (94,)), ("noaa_weather_radio", "repeated band noise", 25.0, (26, 52, 67))]
# (target, source waveform, seeds): the family of each wave-3C waveform. DMR verified on NXDN control channels in 21 of 400 records (their post field and sync word are 5 bits
# from MS_data), P25 phase 1 in 5 of 400 (one sync-like stretch of the noise beside the signal)
FAMILY_FAST = [("vhf_dsc_ch70", "ais", (0, 1)), ("ais", "vhf_dsc_ch70", (0, 1)), ("vhf_dsc_ch70", "lmr_analog_nbfm", (0, 1, 2)), ("lmr_analog_nbfm", "vhf_dsc_ch70", (0, 1, 2)), ("vhf_dsc_ch70", "aprs_ax25_1200", (0, 1)),
               ("aprs_ax25_1200", "vhf_dsc_ch70", (0, 1)), ("vhf_dsc_ch70", "mdc1200", (0, 1)), ("mdc1200", "vhf_dsc_ch70", (0, 1)), ("noaa_weather_radio", "vhf_dsc_ch70", (0, 1)),      # marine channel 70
               ("dmr", "nxdn", (7, 28, 41, 50, 109)), ("p25_phase1", "nxdn", (81, 168, 325)), ("nxdn", "dmr", (0, 1, 2)), ("nxdn", "p25_phase1", (0, 1, 2)),
               ("nxdn", "p25_phase2_tdma_outbound", (0, 1)), ("p25_phase2_tdma_outbound", "p25_phase1", (0, 1, 2)), ("p25_phase2_tdma_outbound", "nxdn", (0, 1)),
               ("p25_phase1", "p25_phase2_tdma_outbound", (0, 1)), ("dmr", "p25_phase2_tdma_outbound", (0, 1)), ("zwave_908", "wisun_sun_fsk_900", (0, 1)),
               ("wisun_sun_fsk_900", "zwave_908", (0, 1)), ("zwave_908", "ism900_fhss_beacon_a", (0,)), ("wisun_sun_fsk_900", "ism900_fhss_beacon_a", (0,)),
               ("zwave_908", "itron_ert", (0, 1)), ("wisun_sun_fsk_900", "itron_ert", (0, 1)), ("itron_ert", "wisun_sun_fsk_900", (0,)), ("lora_us915", "wisun_sun_fsk_900", (0,)),
               # wave 3D: voice, ACARS and VDL2 among themselves and beside FM voice; the pulses of 960-1215 MHz among themselves. 1030 MHz verified on 802.11b (seeds 0 to 4) before it asked for silence
               ("air_band_voice", "acars_vhf", (0, 1, 2, 3)), ("air_band_voice", "vdl2_136975", (0, 1)), ("air_band_voice", "noaa_weather_radio", (0, 1, 2)), ("air_band_voice", "eas_same_afsk", (0, 1)),
               ("acars_vhf", "air_band_voice", (0, 1)), ("acars_vhf", "vdl2_136975", (0, 1)), ("acars_vhf", "eas_same_afsk", (0, 1)), ("vdl2_136975", "acars_vhf", (0, 1)),
               ("vdl2_136975", "air_band_voice", (0, 1)), ("vdl2_136975", "p25_phase2_tdma_outbound", (0, 1)), ("noaa_weather_radio", "air_band_voice", (0, 1)), ("eas_same_afsk", "acars_vhf", (0, 1)),
               ("ssr_mode_ac_reply_1090", "mode_s_adsb_1090", (0, 1, 2)), ("ssr_mode_ac_reply_1090", "dme", (0, 1)), ("ssr_mode_ac_reply_1090", "ssr_interrogation_1030", (0, 1)),
               ("mode_s_adsb_1090", "ssr_mode_ac_reply_1090", (0, 1, 2)), ("mode_s_adsb_1090", "dme", (0,)), ("mode_s_adsb_1090", "ssr_interrogation_1030", (0, 1)),
               ("dme", "ssr_mode_ac_reply_1090", (0, 1, 2)), ("dme", "mode_s_adsb_1090", (0, 1)), ("dme", "ssr_interrogation_1030", (0, 1, 2)), ("dme", "uat_978_ground_uplink", (0,)),
               ("ssr_interrogation_1030", "dme", (0, 1)), ("ssr_interrogation_1030", "ssr_mode_ac_reply_1090", (0, 1)), ("ssr_interrogation_1030", "mode_s_adsb_1090", (0, 1)),
               ("ssr_interrogation_1030", "wifi_80211b_dsss", (0, 1, 2)), ("uat_978_ground_uplink", "dme", (0,)), ("uat_978", "dme", (0,)),
               # wave 3E: the 4800 sym/s family, tones and data at audio rate, voice. AIS took voiced speech for its training sequence (seeds 3, 15, 34); ATSC's decoder alone passed
               # words that are constant but for a few bytes on AIS (seeds 0 to 4)
               ("p25_phase1", "p25_phase1_lsm", (0, 1, 2)), ("p25_phase1_lsm", "p25_phase1", (0, 1, 2)), ("p25_phase1_lsm", "p25_phase2_tdma_outbound", (0, 1)), ("p25_phase2_tdma_outbound", "p25_phase1_lsm", (0, 1)),
               ("dmr", "p25_phase1_lsm", (0, 1)), ("nxdn", "p25_phase1_lsm", (0, 1)), ("dmr", "ysf_c4fm", (0, 1, 2)), ("nxdn", "ysf_c4fm", (0, 1, 2)), ("p25_phase1", "ysf_c4fm", (0, 1)),
               ("ysf_c4fm", "dmr", (0, 1)), ("ysf_c4fm", "nxdn", (0, 1)), ("ysf_c4fm", "p25_phase1", (0, 1)), ("ysf_c4fm", "dstar", (0, 1)), ("dstar", "ysf_c4fm", (0, 1)), ("dstar", "dmr", (0, 1)),
               ("aprs_ax25_1200", "mdc1200", (0, 1)), ("aprs_ax25_1200", "acars_vhf", (0,)), ("aprs_ax25_1200", "eas_same_afsk", (0,)), ("mdc1200", "aprs_ax25_1200", (0, 1)), ("mdc1200", "acars_vhf", (0,)),
               ("mdc1200", "pocsag", (0,)), ("pocsag", "mdc1200", (0, 1)), ("flex", "aprs_ax25_1200", (0,)), ("eas_same_afsk", "aprs_ax25_1200", (0,)), ("acars_vhf", "aprs_ax25_1200", (0,)),
               ("ais", "lmr_analog_nbfm", (3, 15, 34)), ("atsc_tv", "ais", (0, 1, 2)), ("lmr_analog_nbfm", "flex", (0, 1, 4)), ("lmr_analog_nbfm", "pocsag", (0, 1)), ("lmr_analog_nbfm", "aprs_ax25_1200", (0, 1)),
               ("lmr_analog_nbfm", "air_band_voice", (0, 1)), ("lmr_analog_nbfm", "fm_broadcast", (0, 1)), ("air_band_voice", "lmr_analog_nbfm", (0, 1)), ("fm_broadcast", "lmr_analog_nbfm", (0,)),
               # 9600 bit/s packets beside the FSK of the same bands, both ways
               *[(a, b, (0, 1)) for o in ("aprs_ax25_1200", "ais", "lmr_analog_nbfm", "dmr", "nxdn", "p25_phase1", "ysf_c4fm", "dstar", "pocsag", "flex") for a, b in (("packet_9600_g3ruh", o), (o, "packet_9600_g3ruh"))],
               # wave 3F: the other station of a television channel, and the OFDM waveforms, both ways
               ("atsc3_tv", "atsc_tv", (0, 1, 2)), ("atsc_tv", "atsc3_tv", (0, 1, 2)), ("atsc3_tv", "lte_downlink", (0, 1)), ("atsc3_tv", "nr_fr1_dl", (0, 1)), ("atsc3_tv", "hd_radio_fm", (0, 1)),
               ("atsc3_tv", "wifi_ofdm_80211ag", (0,)), ("lte_downlink", "atsc3_tv", (0, 1)), ("nr_fr1_dl", "atsc3_tv", (0, 1)), ("hd_radio_fm", "atsc3_tv", (0, 1)), ("nr_ul", "atsc3_tv", (0, 1)),
               ("lte_ul", "atsc3_tv", (0, 1)),
               # burst of 2026-12-27: the LTE / NR uplinks (the sidelink's own waveform family) and Wi-Fi of the 5 GHz channels below it, both ways
               ("cv2x_pc5", "lte_ul", (0, 1, 2, 3)), ("lte_ul", "cv2x_pc5", (0, 1, 2, 3)), ("cv2x_pc5", "nr_ul", (0, 1, 2)), ("nr_ul", "cv2x_pc5", (0, 1, 2, 3)),
               ("cv2x_pc5", "wifi_ofdm_80211ag", (0, 1)), ("wifi_ofdm_80211ag", "cv2x_pc5", (0, 1)), ("cv2x_pc5", "wifi_ht_80211n", (0,)), ("wifi_ht_80211n", "cv2x_pc5", (0,)),
               ("cv2x_pc5", "wifi_he_80211ax", (0,)), ("wifi_he_80211ax", "cv2x_pc5", (0,)),
               # burst sdars: the wireless communications service on both sides of satellite radio, both ways
               ("sirius_xm_terrestrial", "lte_downlink", (0, 1)), ("sirius_xm_terrestrial", "nr_fr1_dl", (0, 1)), ("sirius_xm_terrestrial", "atsc3_tv", (0,)), ("sirius_xm_terrestrial", "sirius_xm", (0, 1)),
               ("sirius_xm", "lte_downlink", (0, 1)), ("sirius_xm", "nr_fr1_dl", (0, 1)), ("sirius_xm", "sirius_xm_terrestrial", (0, 1)), ("lte_downlink", "sirius_xm_terrestrial", (0,)),
               ("nr_fr1_dl", "sirius_xm_terrestrial", (0,)), ("atsc3_tv", "sirius_xm_terrestrial", (0,)),
               # wave 3G: the narrow FSK and OOK packets of ISM 900 and paging beside it, both ways
               ("landis_gyr_gridstream_900", "ism900_fhss_beacon_a", (0, 1)), ("ism900_fhss_beacon_a", "landis_gyr_gridstream_900", (0, 1)),
               ("landis_gyr_gridstream_900", "wisun_sun_fsk_900", (0, 1)), ("wisun_sun_fsk_900", "landis_gyr_gridstream_900", (0, 1)),
               ("landis_gyr_gridstream_900", "zwave_908", (0, 1)), ("zwave_908", "landis_gyr_gridstream_900", (0, 1)),
               ("landis_gyr_gridstream_900", "itron_ert", (0, 1)), ("itron_ert", "landis_gyr_gridstream_900", (0, 1)),
               ("landis_gyr_gridstream_900", "lora_us915", (0, 1)), ("lora_us915", "landis_gyr_gridstream_900", (0, 1)),
               ("landis_gyr_gridstream_900", "pocsag", (0, 1)), ("pocsag", "landis_gyr_gridstream_900", (0, 1)),
               ("landis_gyr_gridstream_900", "flex", (0, 1)), ("flex", "landis_gyr_gridstream_900", (0, 1)),
               # the same day: ERT's interval packets
               ("itron_idm", "itron_ert", (0, 1)), ("itron_ert", "itron_idm", (0, 1)), ("itron_idm", "neptune_r900", (0, 1)), ("neptune_r900", "itron_idm", (0, 1)), ("itron_idm", "landis_gyr_gridstream_900", (0, 1)), ("landis_gyr_gridstream_900", "itron_idm", (0, 1)), ("itron_idm", "wisun_sun_fsk_900", (0, 1)), ("wisun_sun_fsk_900", "itron_idm", (0, 1)), ("itron_idm", "lora_us915", (0, 1)), ("lora_us915", "itron_idm", (0, 1)), ("itron_idm", "zwave_908", (0, 1)), ("zwave_908", "itron_idm", (0, 1)), ("itron_idm", "ism900_fhss_beacon_a", (0, 1)), ("ism900_fhss_beacon_a", "itron_idm", (0, 1)), ("itron_idm", "uhf_rfid_gen2_reader_900", (0, 1)), ("uhf_rfid_gen2_reader_900", "itron_idm", (0, 1)),
               # burst of 2026-12-27: the R900 water meter and its neighbours of 902-928 MHz, both ways
               ("neptune_r900", "itron_ert", (0, 1)), ("itron_ert", "neptune_r900", (0, 1)), ("neptune_r900", "landis_gyr_gridstream_900", (0, 1)), ("landis_gyr_gridstream_900", "neptune_r900", (0, 1)), ("neptune_r900", "wisun_sun_fsk_900", (0, 1)), ("wisun_sun_fsk_900", "neptune_r900", (0, 1)), ("neptune_r900", "lora_us915", (0, 1)), ("lora_us915", "neptune_r900", (0, 1)), ("neptune_r900", "zwave_908", (0, 1)), ("zwave_908", "neptune_r900", (0, 1)), ("neptune_r900", "ism900_fhss_beacon_a", (0, 1)), ("ism900_fhss_beacon_a", "neptune_r900", (0, 1)), ("neptune_r900", "uhf_rfid_gen2_reader_900", (0, 1)), ("uhf_rfid_gen2_reader_900", "neptune_r900", (0, 1)),
               ("uhf_rfid_gen2_reader_900", "itron_ert", (0, 1, 2)), ("itron_ert", "uhf_rfid_gen2_reader_900", (0, 1, 2)), ("uhf_rfid_gen2_reader_900", "lora_us915", (0,)), ("lora_us915", "uhf_rfid_gen2_reader_900", (0, 1)), ("uhf_rfid_gen2_reader_900", "landis_gyr_gridstream_900", (0,)),
               ("landis_gyr_gridstream_900", "uhf_rfid_gen2_reader_900", (0, 1)), ("zwave_908", "uhf_rfid_gen2_reader_900", (0,)), ("wisun_sun_fsk_900", "uhf_rfid_gen2_reader_900", (0,)), ("ism900_fhss_beacon_a", "uhf_rfid_gen2_reader_900", (0,)), ("ssr_mode_ac_reply_1090", "uhf_rfid_gen2_reader_900", (0, 1)), ("dme", "uhf_rfid_gen2_reader_900", (0,)),
               # 2026-12-29: a reader verified on recordings of utility meters (it was one): the meters and the other packet radios of the band as its negatives
               ("uhf_rfid_gen2_reader_900", "wisun_sun_fsk_900", (0, 1)), ("uhf_rfid_gen2_reader_900", "zwave_908", (0, 1)), ("uhf_rfid_gen2_reader_900", "zwave_lr_912", (0, 1)), ("uhf_rfid_gen2_reader_900", "ism900_fhss_beacon_a", (0, 1)), ("uhf_rfid_gen2_reader_900", "expresslrs_900", (0, 1)),
               # wave 3H: the FSK packets of 2.4 GHz, both ways; an oven beside what is on for milliseconds
               *[(t, s, (0, 1)) for a in ("nordic_esb_2g4_gfsk", "bluetooth_le_ext_adv") for b in ("bluetooth_classic", "bluetooth_le", "bluetooth_le_data", "ble_beacons_trackers", "ieee802154_oqpsk") for t, s in ((a, b), (b, a)) if (t, s) != ("bluetooth_le", "bluetooth_le_ext_adv")],
               ("nordic_esb_2g4_gfsk", "bluetooth_le_ext_adv", (0, 1, 2)), ("bluetooth_le_ext_adv", "nordic_esb_2g4_gfsk", (0, 1, 2)), ("nordic_esb_2g4_gfsk", "wifi_80211b_dsss", (0,)), ("bluetooth_le_ext_adv", "wifi_ofdm_80211ag", (0,)),
               ("wifi_80211b_dsss", "microwave_oven", (0,)), ("wifi_ofdm_80211ag", "microwave_oven", (0,)), ("bluetooth_classic", "microwave_oven", (0,)), ("ieee802154_oqpsk", "microwave_oven", (0,)), ("lora_us915", "microwave_oven", (0, 1)),
               ("microwave_oven", "wifi_ofdm_80211ag", (0,)), ("microwave_oven", "bluetooth_classic", (0,)), ("microwave_oven", "lora_us915", (0,)), ("microwave_oven", "ieee802154_oqpsk", (0,)),
               # wave 3J: the OFDM families of the same numerology or clock, Wi-Fi, Bluetooth, LoRa and the new ids among themselves, both ways
               ("dji_ocusync_link", "lte_downlink", (0, 1)), ("dji_ocusync_link", "nr_fr1_dl", (0, 1)), ("dji_ocusync_link", "wifi_ofdm_80211ag", (0, 1)), ("dji_ocusync_link", "dji_droneid_ocusync", (0, 1)), ("dji_ocusync_link", "dji_lightbridge_link", (0,)),
               ("dji_ocusync_uplink", "lte_ul", (0, 1, 2)), ("dji_ocusync_uplink", "lte_downlink", (0, 1)), ("dji_ocusync_uplink", "nr_ul", (0, 1)), ("dji_ocusync_uplink", "bluetooth_classic", (0, 1)), ("dji_ocusync_uplink", "dji_lightbridge_uplink", (0, 1)),
               ("dji_ocusync_uplink", "dji_ocusync_link", (0, 1)), ("dji_droneid_ocusync", "lte_downlink", (0, 1)), ("dji_droneid_ocusync", "dji_ocusync_link", (0, 1)), ("dji_droneid_ocusync", "wifi_ofdm_80211ag", (0,)),
               ("dji_lightbridge_link", "lte_downlink", (0,)), ("dji_lightbridge_link", "dji_ocusync_link", (0, 1)), ("dji_lightbridge_uplink", "bluetooth_classic", (0, 1, 2)), ("dji_lightbridge_uplink", "bluetooth_le", (0, 1)),
               ("dji_lightbridge_uplink", "dji_lightbridge_link", (0, 1, 2)), ("dji_lightbridge_uplink", "dji_ocusync_uplink", (0, 1)), ("dji_lightbridge_uplink", "ieee802154_oqpsk", (0, 1)), ("dji_lightbridge_uplink", "lte_ul", (0,)),
               ("wifi_ofdm_5mhz", "wifi_ofdm_80211ag", (0, 1)), ("wifi_ofdm_80211ag", "wifi_ofdm_5mhz", (0, 1)), ("wifi_ofdm_5mhz", "dji_ocusync_uplink", (0,)), ("expresslrs_2g4", "bluetooth_classic", (0,)), ("expresslrs_2g4", "lora_us915", (0, 1)),
               ("expresslrs_900", "lora_us915", (0, 1, 2)), ("lora_us915", "expresslrs_2g4", (0, 1)), ("lte_downlink", "dji_ocusync_link", (0, 1)), ("lte_ul", "dji_ocusync_uplink", (0, 1)), ("nr_fr1_dl", "dji_ocusync_link", (0,)), ("nr_ul", "dji_ocusync_uplink", (0,)),
               ("wifi_ofdm_80211ag", "dji_ocusync_link", (0,)), ("bluetooth_classic", "dji_ocusync_uplink", (0,)), ("ieee802154_oqpsk", "dji_lightbridge_uplink", (0,)), ("bluetooth_le", "dji_lightbridge_uplink", (0,)), ("nbiot", "dji_ocusync_uplink", (0,)),
               # the navigation aids of 108 to 118 MHz between themselves and beside their neighbours, both ways. A third of both carry speech: seeds 1, 3, 6, 7 of the VOR and 0, 1, 5, 6, 7 of the
               # localizer verified as air-band voice before it asked whose navigation tones are on the carrier
               ("vor", "ils_localizer", (0, 1, 2)), ("vor", "air_band_voice", (0, 1)), ("air_band_voice", "vor", (0, 1, 3, 6, 7)), ("vor", "fm_broadcast", (0, 1)),
               ("fm_broadcast", "vor", (0, 1)), ("vor", "hd_radio_fm", (0, 1)), ("hd_radio_fm", "vor", (0, 1)), ("vor", "noaa_weather_radio", (0, 1)),
               ("noaa_weather_radio", "vor", (0, 1)), ("vor", "acars_vhf", (0, 1)), ("acars_vhf", "vor", (0, 1)), ("vor", "vdl2_136975", (0, 1)),
               ("vdl2_136975", "vor", (0, 1)), ("ils_localizer", "vor", (0, 1, 2)), ("ils_localizer", "air_band_voice", (0, 1)), ("air_band_voice", "ils_localizer", (0, 1, 5, 6, 7)),
               ("ils_localizer", "fm_broadcast", (0, 1)), ("fm_broadcast", "ils_localizer", (0, 1)), ("ils_localizer", "hd_radio_fm", (0, 1)), ("hd_radio_fm", "ils_localizer", (0, 1)),
               ("ils_localizer", "noaa_weather_radio", (0, 1)), ("noaa_weather_radio", "ils_localizer", (0, 1)), ("ils_localizer", "acars_vhf", (0, 1)), ("acars_vhf", "ils_localizer", (0, 1)),
               ("ils_localizer", "vdl2_136975", (0, 1)), ("vdl2_136975", "ils_localizer", (0, 1)),
               ("radiosonde_rs41", "lmr_analog_nbfm", (0, 1)), ("lmr_analog_nbfm", "radiosonde_rs41", (0, 1)), ("radiosonde_rs41", "p25_phase1", (0, 1)), ("p25_phase1", "radiosonde_rs41", (0, 1)), ("radiosonde_rs41", "dmr", (0, 1)), ("dmr", "radiosonde_rs41", (0, 1)), ("radiosonde_rs41", "nxdn", (0, 1)), ("nxdn", "radiosonde_rs41", (0, 1)), ("radiosonde_rs41", "pocsag", (0, 1)), ("pocsag", "radiosonde_rs41", (0, 1)), ("radiosonde_rs41", "flex", (0, 1)), ("flex", "radiosonde_rs41", (0, 1)),
               ("radiosonde_dfm", "radiosonde_rs41", (0, 1)), ("radiosonde_rs41", "radiosonde_dfm", (0, 1)), ("radiosonde_dfm", "lmr_analog_nbfm", (0, 1)), ("lmr_analog_nbfm", "radiosonde_dfm", (0, 1)), ("radiosonde_dfm", "p25_phase1", (0, 1)), ("p25_phase1", "radiosonde_dfm", (0, 1)), ("radiosonde_dfm", "dmr", (0, 1)), ("dmr", "radiosonde_dfm", (0, 1)), ("radiosonde_dfm", "nxdn", (0, 1)), ("nxdn", "radiosonde_dfm", (0, 1)), ("radiosonde_dfm", "pocsag", (0, 1)), ("pocsag", "radiosonde_dfm", (0, 1)), ("radiosonde_dfm", "flex", (0, 1)), ("flex", "radiosonde_dfm", (0, 1)),
               ("radiosonde_imet4", "lmr_analog_nbfm", (0, 1)), ("lmr_analog_nbfm", "radiosonde_imet4", (0, 1)), ("radiosonde_imet4", "p25_phase1", (0, 1)), ("p25_phase1", "radiosonde_imet4", (0, 1)), ("radiosonde_imet4", "dmr", (0, 1)), ("dmr", "radiosonde_imet4", (0, 1)), ("radiosonde_imet4", "nxdn", (0, 1)), ("nxdn", "radiosonde_imet4", (0, 1)), ("radiosonde_imet4", "pocsag", (0, 1)), ("pocsag", "radiosonde_imet4", (0, 1)), ("radiosonde_imet4", "flex", (0, 1)), ("flex", "radiosonde_imet4", (0, 1)), ("radiosonde_imet4", "aprs_ax25_1200", (0, 1)), ("aprs_ax25_1200", "radiosonde_imet4", (0, 1)), ("radiosonde_imet4", "mdc1200", (0, 1)), ("mdc1200", "radiosonde_imet4", (0, 1)), ("radiosonde_imet4", "radiosonde_rs41", (0, 1)), ("radiosonde_rs41", "radiosonde_imet4", (0, 1)), ("radiosonde_imet4", "radiosonde_dfm", (0, 1)), ("radiosonde_dfm", "radiosonde_imet4", (0, 1)),
               ("radiosonde_lms6", "lmr_analog_nbfm", (0, 1)), ("lmr_analog_nbfm", "radiosonde_lms6", (0, 1)), ("radiosonde_lms6", "p25_phase1", (0, 1)), ("p25_phase1", "radiosonde_lms6", (0, 1)), ("radiosonde_lms6", "dmr", (0, 1)), ("dmr", "radiosonde_lms6", (0, 1)), ("radiosonde_lms6", "nxdn", (0, 1)), ("nxdn", "radiosonde_lms6", (0, 1)), ("radiosonde_lms6", "pocsag", (0, 1)), ("pocsag", "radiosonde_lms6", (0, 1)), ("radiosonde_lms6", "flex", (0, 1)), ("flex", "radiosonde_lms6", (0, 1)), ("radiosonde_lms6", "radiosonde_rs41", (0, 1)), ("radiosonde_rs41", "radiosonde_lms6", (0, 1)), ("radiosonde_lms6", "radiosonde_dfm", (0, 1)), ("radiosonde_dfm", "radiosonde_lms6", (0, 1)), ("radiosonde_lms6", "radiosonde_imet4", (0, 1)), ("radiosonde_imet4", "radiosonde_lms6", (0, 1))]
# Meteor-M LRPT: what lies beside 137-138 MHz, both ways
FAMILY_FAST += [p for w in ("noaa_weather_radio", "lmr_analog_nbfm", "air_band_voice", "acars_vhf", "vdl2_136975", "ais") for p in (("meteor_m_lrpt", w, (0, 1)), (w, "meteor_m_lrpt", (0, 1)))]
HARD_FAST += [("meteor_m_lrpt", k, 30.0, (0, 1, 2)) for k in ("tone", "constant", "QPSK", "pi/4-DQPSK", "GFSK", "OFDM", "analogue FM", "periodic noise", "zeros")]
ZWAVE_LR_NEAR = ("zwave_908", "lora_us915", "wisun_sun_fsk_900", "landis_gyr_gridstream_900", "itron_ert", "ism900_fhss_beacon_a", "uhf_rfid_gen2_reader_900", "ieee802154_oqpsk")
FAMILY_FAST += [p for w in ZWAVE_LR_NEAR for p in (("zwave_lr_912", w, (0, 1)), (w, "zwave_lr_912", (0, 1)))]      # the neighbours of Z-Wave Long Range, both directions
HARD_FAST += [(w, s, 30.0 if s != "periodic noise" else 10.0, (0, 1, 2)) for w in ("motorola_type2_control", "edacs_control") for s in ("GFSK", "4-FSK", "periodic noise", "chirp", "analogue FM")]      # trunked control channels
FAMILY_FAST += [p for w in ("motorola_type2_control", "edacs_control") for o in ("p25_phase1", "p25_phase1_lsm", "dmr", "nxdn", "flex", "pocsag", "ais", "dstar") for p in ((w, o, (0, 1)), (o, w, (0, 1)))]
FAMILY_FAST += [("noaa_weather_radio", "edacs_control", tuple(range(8))),      # a limit: verified in some, confirmed in none
               # burst of 2026-12-27: Wi-Fi on the channel of a licensed-assisted carrier, both ways
               *((a, b, (0,)) for w in ("wifi_ofdm_80211ag", "wifi_ht_80211n", "wifi_vht_80211ac", "wifi_he_80211ax", "nr_fr1_dl", "lte_ul") for a, b in (("lte_laa_b46", w), (w, "lte_laa_b46"))),
               # GPS L1 C/A: the other direct-sequence format, both ways
               ("gps_l1_ca", "wifi_80211b_dsss", (0,)), ("wifi_80211b_dsss", "gps_l1_ca", (0,)),
               # GLONASS L1: the other navigation signal, both ways
               ("glonass_l1of", "gps_l1_ca", (0,)), ("gps_l1_ca", "glonass_l1of", (0,)),
               # Galileo E1: the same carrier as GPS L1, both ways; GLONASS
               ("galileo_e1_os", "gps_l1_ca", (0,)), ("gps_l1_ca", "galileo_e1_os", (0,)), ("galileo_e1_os", "glonass_l1of", (0,)), ("glonass_l1of", "galileo_e1_os", (0,)),
               # burst of 2026-12-27: keyed sensor telemetry at 433.92 MHz beside the other keyed telemetry and the 70 cm band, both ways
               ("sensor_telemetry_433", "itron_ert", (0, 1)), ("itron_ert", "sensor_telemetry_433", (0, 1)), ("sensor_telemetry_433", "lmr_analog_nbfm", (0,)), ("lmr_analog_nbfm", "sensor_telemetry_433", (0, 1)), ("uhf_rfid_gen2_reader_900", "sensor_telemetry_433", (0, 1)),
]
# 802.11p (OFDM at half the clock of Wi-Fi) beside the sidelink that shares 5.9 GHz with it and beside Wi-Fi at a quarter of the clock, both ways, at 25 dB and at 10 dB (the least SNR at which these
# formats' own frames must verify)
HALF_CLOCK_PAIRS = [p for w in ("cv2x_pc5", "wifi_ofdm_5mhz") for p in ((w, "dsrc_80211p"), ("dsrc_80211p", w))]
FAMILY_FAST += [(t, s, tuple(range(6))) for t, s in HALF_CLOCK_PAIRS]
# the ids the audit of 2026-12-28 found in no pair (finding 10), each beside its nearest neighbour in the library, both ways where the neighbour's frames are not the id's by construction (frames of drone_wifi_link, of
# remote_id_* and of wfb_broadcast_video are Wi-Fi's and Bluetooth's own); dsrc_80211p has its pairs above
FAMILY_FAST += [("iridium", "p25_phase2_tdma_outbound", (0, 1, 2)), ("p25_phase2_tdma_outbound", "iridium", (0, 1, 2)),      # differential QPSK in short bursts of a TDMA frame
                ("wireless_mic_uhf", "iem_ifb_fm_stereo", (0, 1, 2)), ("iem_ifb_fm_stereo", "wireless_mic_uhf", (0, 1, 2)),      # the two wide FM carriers of 470 to 608 MHz: tone or pilot
                ("wifi_halow_80211ah", "zwave_lr_912", (0, 1, 2)), ("zwave_lr_912", "wifi_halow_80211ah", (0, 1, 2)), ("wifi_halow_80211ah", "wifi_ofdm_5mhz", (0, 1, 2)), ("wifi_ofdm_5mhz", "wifi_halow_80211ah", (0, 1, 2)),
                ("public_safety_4940", "wifi_ofdm_80211ag", (0, 1, 2)), ("wifi_ofdm_80211ag", "public_safety_4940", (0, 1, 2)), ("public_safety_4940", "wifi_ofdm_5mhz", (0, 1, 2)),      # the same PHY at other clocks
                ("drone_wifi_link", "wifi_ofdm_80211ag", (0, 1, 2)), ("drone_wifi_link", "remote_id_wifi", (0, 1, 2)), ("remote_id_wifi", "wifi_ofdm_80211ag", (0, 1, 2)), ("remote_id_wifi", "drone_wifi_link", (0, 1, 2)),
                ("remote_id_astm_f3411", "bluetooth_le", (0, 1, 2)), ("wfb_broadcast_video", "wifi_ht_80211n", (0, 1, 2)),
                ("analog_video_fpv", "dji_ocusync_link", (0, 1, 2)), ("dji_ocusync_link", "analog_video_fpv", (0, 1, 2))]
FAMILY_WEAK = [(t, s, 10.0, tuple(range(6))) for t, s in HALF_CLOCK_PAIRS]
HARD_TRIALS = {10.0: 3, 30.0: 3}


def _assert_hard(target: str, source: str, trials: list) -> None:
    trials = [other_trial(target, source, snr, k) for snr, k in trials]
    with stage_engine.strict():
        out = judge(target, [em for _, em in trials])
    for (meta, _), r in zip(trials, out):
        what = f"{target} on {source}, {meta['snr_db']:g} dB, {meta['where']}: {r['why'][:300]} (log10 Pfa {r['log10_pfa']})"
        assert not r["why"].startswith("error "), what
        assert r["attempted"], what
        assert r["level"] != "confirmed", what
        assert r["level"] != "verified" or (target, source) in HARD_LIMITS, what


@pytest.mark.parametrize("target,source,snr,trials", HARD_FAST)
def test_hard_sources_fast(target, source, snr, trials):
    _assert_hard(target, source, [(snr, k) for k in trials])


@pytest.mark.parametrize("target,source,seeds", FAMILY_FAST)
def test_family_fast(target, source, seeds):
    for k in seeds:
        _assert_negative(target, foreign_case(target, source, np.random.default_rng(k), 25.0), f"{source} frames, seed {k}, at 25 dB", (target, source) in HARD_LIMITS)


@pytest.mark.parametrize("target,source,snr,seeds", FAMILY_WEAK)
def test_family_weak(target, source, snr, seeds):
    for k in seeds:
        _assert_negative(target, foreign_case(target, source, np.random.default_rng(k), snr), f"{source} frames, seed {k}, at {snr:g} dB", (target, source) in HARD_LIMITS)


@pytest.mark.slow
@pytest.mark.parametrize("target,source", [(t, s) for t in WAVEFORMS for s in OTHER])
def test_hard_sources(target, source):
    """Every waveform against every source of the audit, HARD_TRIALS pieces a level (sources that are noise themselves: one level)."""
    _assert_hard(target, source, [(snr, k) for snr, n in HARD_TRIALS.items() for k in range(n) if source not in NO_NOISE or snr == 10.0])
