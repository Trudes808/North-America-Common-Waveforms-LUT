"""atsc_tv specifics: the field-sync bound, what must not verify, the channel rule, the decode on synthetic stations and on
the real K32OJ-D look (`data`)."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from nacw.core.capture import SnippetSource
from nacw.core.types import Emission, Level
from nacw.pipeline.confidence import ladder
from nacw.stage2_verify.waveforms import atsc_tv as s2
from nacw.stage3_demod.waveforms import atsc_tv as s3
from nacw.synth.waveforms import atsc_tv as tx
from nacw.synth.waveforms._base import add_noise, emission, noise_only

SY = tx.SYNTH


def _em(x, fs=SY.fs, fc=SY.fc_hz, bw=SY.bw_hz):
    return Emission(source=SnippetSource(x, fs, fc), f_lo=fc - bw / 2, f_hi=fc + bw / 2)


def test_constants_match_the_catalog_and_the_engines():
    assert tx.FSYM == pytest.approx(10762237.76, abs=0.01)
    assert tx.PILOT_FROM_EDGE == pytest.approx(309440.56, abs=0.01)
    assert len(s2.CHANNEL_CENTRES_HZ) == 35 and 473e6 in s2.CHANNEL_CENTRES_HZ and 605e6 in s2.CHANNEL_CENTRES_HZ
    assert 611e6 not in s2.CHANNEL_CENTRES_HZ                       # channel 37: radio astronomy
    assert s3.crc32_mpeg(b"123456789") == 0x0376E6E7                 # CRC-32/MPEG-2 check value


def test_centres_need_half_a_channel():
    v = s2.VERIFIER
    assert v.centres(_em(np.zeros(4, np.complex64), bw=5.4e6)) == [527e6]
    assert v.centres(_em(np.zeros(4, np.complex64), bw=200e3)) == []                     # a pilot or a microphone alone
    merged = Emission(source=None, f_lo=518e6, f_hi=530e6)                               # two channels merged
    assert v.centres(merged) == [521e6, 527e6] or v.centres(merged) == [527e6, 521e6]


def test_bound_counts_the_hypotheses():
    h1 = s2.hypotheses(2 * 832 * 300)
    assert math.log10(h1) == pytest.approx(math.log10(313 * 1664 * 2 * 200e-6 * 2 * 832 * 300), abs=1e-6)
    assert s2.hypotheses(10) == 313 * 1664


@pytest.mark.parametrize("seed", range(3))
def test_noise_and_short_windows_do_not_verify(seed):
    rng = np.random.default_rng(seed)
    v = s2.VERIFIER.verify(_em(noise_only(int(0.05 * SY.fs), rng)))
    assert not v.verified and (v.log10_pfa is None or v.log10_pfa > -4)
    x, _ = SY.frames(rng)
    short = x[: int(0.02 * SY.fs)]                                   # 20 ms: may hold no whole field sync
    v = s2.VERIFIER.verify(_em(add_noise(short, SY.fs, SY.bw_hz, 20.0, rng)))
    assert v.verified == (v.measurements.get("compared", 0) > 0 and v.log10_pfa <= -4)


@pytest.mark.parametrize("seed", range(6))
def test_noise_that_repeats_with_the_field_is_one_field(seed):
    """0.5 s of noise repeated every 313 segments: a chance match with the PN511 comes back in each of the 20 fields and used to count 20 times (8 of 12 verified, to 10^-21)."""
    rng = np.random.default_rng([28, seed])
    fs = 7.5e6
    one = noise_only(int(round(313 * 832 / tx.FSYM * fs)), rng)
    v = s2.VERIFIER.verify_iq(np.resize(one, int(0.5 * fs)), fs, 575e6)
    assert v.measurements["n_fields"] >= 20 and all(e.stats["alike"] > 10 for e in v.events) and not v.verified, v.evidence
    v = s2.VERIFIER.verify(emission(SY.case(rng, 0.0)))                                  # a station's fields are different ones
    assert v.verified and all(e.stats["alike"] == 1.0 for e in v.events)


def test_vsb_without_field_sync_does_not_verify():
    """8-level data with segment syncs and pilot but the field-sync segments replaced by data: the comb is there, the
    signature is not."""
    rng = np.random.default_rng(2)
    n_seg = 420
    lev = (2.0 * rng.integers(0, 8, (n_seg, 832)) - 7.0).astype(np.float32)
    lev[:, :4] = [5, -5, -5, 5]
    x = tx.modulate(lev.reshape(-1), SY.fs)
    v = s2.VERIFIER.verify(_em(add_noise(x, SY.fs, SY.bw_hz, 25.0, rng)))
    assert v.measurements["comb_z"] > 5
    assert not v.verified, v.evidence
    d = s3.DEMODULATOR.demod(_em(add_noise(x, SY.fs, SY.bw_hz, 25.0, rng)), None)
    assert not d.ok


def test_synthetic_station_decodes_with_identities_and_payload_state():
    rng = np.random.default_rng(21)
    case = SY.case(rng, 25.0)
    em = emission(case)
    v = s2.VERIFIER.verify(em)
    assert v.verified and v.log10_pfa < -100
    assert v.measurements["parity_alternates"] in (True, None)
    d = s3.DEMODULATOR.demod(em, v)
    lvl, _, _ = ladder(0.5, v, d)
    assert lvl == Level.CONFIRMED and SY.check(case.truth, d)
    assert d.fields["packets_rs_ok"] >= 0.95 * d.fields["packets_tried"]
    assert d.payload.value == "clear" and d.encryption.startswith("clear")
    assert d.fields["tsid"] == case.truth["tsid"] and d.fields["psip_sections_crc_bad"] == 0
    assert d.integrity_bits > 1000 and d.depth == "D4"


def test_decode_ignores_constant_and_outside_words():
    rng = np.random.default_rng(22)
    case = SY.case(rng, 30.0)
    v = s2.VERIFIER.verify(emission(case))
    fe = v.handoff["_front_end"]
    w = s3.decode_window(fe, v.handoff["field_phase"], v.handoff["parity0"])
    assert w["n_tried"] <= w["n_complete"] and w["n_complete"] < fe.n_segments


ROOT = Path("/srv/shared/Datasets/ARGUS/OOD_captures/lut_sweep_2026-11-10/n320_atsc_tv_uhf_upper_edgecut_565-585MHz_c575M_r20M_g55_ch1")


@pytest.mark.data
def test_real_k32oj_is_confirmed():
    """The 581 MHz station of the 2026-11-10 sweep: every RS packet of 0.3 s decodes, PSIP names it."""
    if not ROOT.exists():
        pytest.skip("real capture not found")
    from nacw.core.capture import CaptureIQ
    meta = json.loads(next(ROOT.glob("*.sigmf-meta")).read_text())
    g = meta["global"]
    cap = CaptureIQ(next(ROOT.glob("*.sigmf-data")), g["core:datatype"], g["core:sample_rate"], meta["captures"][0]["core:frequency"])
    em = Emission(source=cap, f_lo=578.3e6, f_hi=583.7e6, t0=0.0, t1=0.5)
    v = s2.VERIFIER.verify(em)
    assert v.verified and v.log10_pfa < -1000
    d = s3.DEMODULATOR.demod(em, v)
    assert d.ok and not d.weak and d.fields["packets_rs_ok"] >= 0.99 * d.fields["packets_tried"]
    assert d.fields["tsid"] == 1
    assert {c["short_name"] for c in d.fields["virtual_channels"]} == {"K32OJ-D"}
    assert sorted(f"{c['major']}.{c['minor']}" for c in d.fields["virtual_channels"]) == ["32.1", "32.2", "32.3"]
    assert d.payload.value == "clear"
