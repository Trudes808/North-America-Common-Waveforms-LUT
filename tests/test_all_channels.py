"""A detector box over several channels of one waveform: every channel that verifies is reported (phase 6G, items 4
and 8).

Adjacent ATSC stations merge into one n x 6 MHz detector box, and a box can span two Wi-Fi networks. The verifier used
to stop at the first channel that verified, so the box was credited with one station or network, and under own-evidence
attribution a box whose own bursts were on another channel lost its label (2.4 GHz 100 MSps track 157). A verifier with
`all_channels` now tries every channel of the box and merges the distinct ones that verify (Verifier.merge_channels):
the events of each, the search of every channel tried (so any subset is bounded with the whole search's penalty), each
channel listed with its own bound; stage 3 decodes each verified channel and merges the checks.

    python -m pytest -q tests/test_all_channels.py
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from nacw.core.capture import SnippetSource
from nacw.core.types import Emission, Event, VerifyResult
from nacw.pipeline import cascade
from nacw.stage2_verify.base import Verifier, merge_search
from nacw.stage2_verify.waveforms import atsc_tv as atsc2
from nacw.stage2_verify.waveforms import wifi_ofdm_80211ag as wifi2
from nacw.stage3_demod.waveforms import atsc_tv as atsc3
from nacw.synth.waveforms import atsc_tv as atsc_tx
from nacw.synth.waveforms import wifi_ofdm_80211ag as wifi_tx
from nacw.synth.waveforms._base import add_noise, resample_complex


def _mix(parts, fs_in: float, fs: float, n: int, rng, noise_bw: float, snr: float = 25.0):
    """Clean signals (x at fs_in, offset Hz) resampled to fs, moved to their offsets, summed, noise added per signal."""
    y = np.zeros(n, dtype=np.complex64)
    for x, off in parts:
        z = resample_complex(x, fs_in, fs)[:n]
        z = np.pad(z, (0, n - len(z)))
        y += (z * np.exp(2j * np.pi * off * np.arange(n) / fs)).astype(np.complex64)
    p = float(np.mean(np.abs(resample_complex(parts[0][0], fs_in, fs)) ** 2))
    n0 = p / 10 ** (snr / 10) * fs / noise_bw
    y += (rng.normal(0, math.sqrt(n0 / 2), n) + 1j * rng.normal(0, math.sqrt(n0 / 2), n)).astype(np.complex64)
    return y


# ------------------------------------------------------------------------------------------ the merge itself
def _vr(fc, lp, events=()):
    return VerifyResult("x", attempted=True, verified=lp <= -4, log10_pfa=lp, handoff={"fc_hz": fc}, events=list(events))


def _ev(t0, fc, half=8.3e6):
    return Event(t0, t0 + 1e-3, fc - half, fc + half)


def test_merge_search_adds_sizes_and_keeps_constants():
    s = merge_search([{"n_lsig": 3, "bits_a": 18, "log10_hyp": 9.5}, {"n_lsig": 5, "bits_a": 18, "log10_hyp": 9.5}], ("bits_a",))
    assert s == {"n_lsig": 8, "bits_a": 18, "log10_hyp": 19.0}


def test_an_emission_seen_in_two_cuts_counts_once():
    """Overlapping cuts (the 5 MHz raster of 2.4 GHz under 20 MHz cuts): a PPDU found in both is counted in the better
    channel only; PPDUs of their own at other times keep a channel (a device using both channels)."""
    v = Verifier()
    a = _vr(2442e6, -5.0, [_ev(0.10, 2442e6), _ev(0.30, 2442e6)])
    b = _vr(2447e6, -9.0, [_ev(0.10, 2447e6), _ev(0.20, 2447e6)])
    c = _vr(2452e6, -4.5, [_ev(0.20, 2452e6)])
    kept = v.distinct_channels([a, b, c])
    assert [r for r, _ in kept] == [a, b]                           # c's only PPDU is b's; centre order kept
    assert [round(e.t0, 2) for e in kept[0][1]] == [0.30] and len(kept[1][1]) == 2


# ------------------------------------------------------------------------------------------ ATSC (item 4)
@pytest.fixture(scope="module")
def two_stations():
    """Stations on 521 and 527 MHz (different timing and data), 25 dB, in one 12 MHz box centred on 524 MHz."""
    rng = np.random.default_rng(64)
    fs_in, fs = atsc_tx.SYNTH.fs, 4 * atsc_tx.SYNTH.fs
    xa, _ = atsc_tx.SYNTH.frames(np.random.default_rng(1))
    xb, _ = atsc_tx.SYNTH.frames(np.random.default_rng(2))
    xb = np.roll(xb, 4321)
    n = 4 * min(len(xa), len(xb))
    y = _mix([(xa, -3e6), (xb, 3e6)], fs_in, fs, n, rng, atsc_tx.SYNTH.bw_hz)
    return SnippetSource(y, fs, 524e6)


def test_atsc_box_over_two_stations_reports_each_on_its_own_channel(two_stations):
    em = Emission(source=two_stations, f_lo=518.2e6, f_hi=529.8e6)
    v, d = cascade.run_stages("atsc_tv", em)
    assert v.verified, v.evidence
    chans = v.measurements["channels"]
    assert sorted(c["fc_hz"] for c in chans) == [521e6, 527e6]
    assert all(c["log10_pfa"] < -10 for c in chans)
    assert {round(0.5 * (e.f_lo + e.f_hi)) for e in v.events} == {521e6, 527e6}
    one = [atsc2.VERIFIER.verify(Emission(source=two_stations, f_lo=f - 3e6, f_hi=f + 3e6)) for f in (521e6, 527e6)]
    assert v.search["log10_hyp"] == pytest.approx(sum(r.search["log10_hyp"] for r in one))
    # any subset carries the whole search's penalty: one station's own field syncs bound no better than alone
    sub = [e for e in v.events if round(0.5 * (e.f_lo + e.f_hi)) == 521e6]
    assert atsc2.VERIFIER.bound_events(sub, v.search) >= one[0].log10_pfa
    assert "2 channels verified" in v.evidence
    assert d is not None and [c["fc_hz"] for c in d.fields["channels"]] == [c["fc_hz"] for c in chans]
    assert d.n_tried == sum(c["n_tried"] for c in d.fields["channels"])


def test_atsc_one_station_in_a_two_channel_box_is_as_before(two_stations):
    """Only 521 MHz on the air: the box over 518-530 MHz gives exactly that channel's result."""
    rng = np.random.default_rng(65)
    fs_in, fs = atsc_tx.SYNTH.fs, 4 * atsc_tx.SYNTH.fs
    xa, _ = atsc_tx.SYNTH.frames(np.random.default_rng(1))
    y = _mix([(xa, -3e6)], fs_in, fs, 4 * len(xa), rng, atsc_tx.SYNTH.bw_hz)
    src = SnippetSource(y, fs, 524e6)
    v = atsc2.VERIFIER.verify(Emission(source=src, f_lo=518.2e6, f_hi=529.8e6))
    alone = atsc2.VERIFIER.verify(Emission(source=src, f_lo=518e6, f_hi=524e6))
    assert v.verified and "channels" not in v.measurements
    assert v.log10_pfa == alone.log10_pfa and v.handoff["fc_hz"] == 521e6


def test_first_channel_only_without_all_channels(two_stations, monkeypatch):
    monkeypatch.setattr(atsc2.VERIFIER, "all_channels", False)
    monkeypatch.setattr(atsc3.DEMODULATOR, "all_channels", False)
    v = atsc2.VERIFIER.verify(Emission(source=two_stations, f_lo=518.2e6, f_hi=529.8e6))
    assert v.verified and "channels" not in v.measurements


# ------------------------------------------------------------------------------------------ Wi-Fi (item 8)
def test_wifi_box_over_two_networks_reports_both():
    """Non-HT PPDUs on 2437 and on 2462 MHz (channels 6 and 11) in one 45 MHz box: both networks are reported; the
    overlapping cuts between them (2442-2457 MHz) are not separate channels."""
    rng = np.random.default_rng(66)
    sy = wifi_tx.SYNTH
    xa, _ = sy.frames(np.random.default_rng(3))
    xb, _ = sy.frames(np.random.default_rng(4))
    fs = 80e6
    n = int(min(len(xa), len(xb)) * fs / sy.fs)
    y = _mix([(xa, -12.5e6), (xb, 12.5e6)], sy.fs, fs, n, rng, sy.bw_hz)
    src = SnippetSource(y, fs, 2449.5e6)
    em = Emission(source=src, f_lo=2427.3e6, f_hi=2471.7e6)
    assert len(wifi2.VERIFIER.centres(em)) == 6                      # every channel of the box, not the 4 nearest
    v, d = cascade.run_stages("wifi_ofdm_80211ag", em)
    assert v.verified, v.evidence
    assert sorted(c["fc_hz"] for c in v.measurements["channels"]) == [2437e6, 2462e6]
    assert {round(0.5 * (e.f_lo + e.f_hi), -6) for e in v.events} == {2437e6, 2462e6}
    assert v.search["bits_a"] == 18 and v.search["n_lsig"] >= sum(c["score"] for c in v.measurements["channels"])
    assert d is not None and d.ok and len(d.fields["channels"]) == 2
