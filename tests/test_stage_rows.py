"""The batched contract of stages 2 and 3 (phase 8P item 4): StageRow, Verifier.verify_rows / Demodulator.demod_rows return
one result per row, equal to verify_iq / demod_iq on that row alone; the default is that loop; a waveform that declares
a native batched implementation (rows_native: ATSC's front end and search) is checked here against verify_iq row by row;
run_rows uses native batches on the device engine only and re-runs a failed batch row by row on the host; and a row's
`search` is that row's own, so a track's own bound (pipeline.attribution) is the same from a batched row as from a call
on the row alone.

    python -m pytest -q tests/test_stage_rows.py
"""
from __future__ import annotations

import numpy as np
import pytest

from nacw.core import registry, stage_engine
from nacw.core.backend import gpu_available, to_host
from nacw.core.capture import SnippetSource
from nacw.core.events import span_event
from nacw.core.types import Emission, StageRow
from nacw.pipeline.attribution import Support, attribute
from nacw.stage2_verify.base import Verifier
from tests._stages import shows

XPS = [pytest.param(np, id="numpy"), pytest.param("cupy", id="cupy", marks=pytest.mark.gpu)]


def _xp(x):
    if x == "cupy":
        if not gpu_available():
            pytest.skip("no GPU")
        import cupy
        return cupy
    return x


def _cuts(wid: str, n: int, snr: float = 20.0, seed: int = 40, frac=None, duration_s: float | None = None):
    """n test-transmitter cases of `wid`, each cut like its verifier cuts (band, oversampling): [(iq, fs, fc)]."""
    import copy
    sy, ver = registry.synth(wid), registry.verifier(wid)
    if duration_s is not None:
        sy = copy.copy(sy)
        sy.duration_s = duration_s
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        c = sy.case(rng, snr if i % 3 != 2 else -30.0)                  # every third row: noise in effect
        y, fs, _ = SnippetSource(c.iq, c.fs, c.fc_hz).extract(c.fc_hz, ver.bandwidth_hz, ver.oversample)
        if frac is not None:
            y = y[: int(len(y) * frac[i % len(frac)])]
        out.append((y, fs, c.fc_hz))
    return out


def _rows(cuts):
    return [StageRow(em=None, fc=fc, n_valid=len(y)) for y, fs, fc in cuts]


def _same(a, b, tol: float = 0.0):
    """Two verify results agree: verified, events (count, times, bands, kinds), score, search, and log10 Pfa within tol."""
    assert a.verified == b.verified and a.attempted == b.attempted
    assert (a.log10_pfa is None) == (b.log10_pfa is None)
    if a.log10_pfa is not None:
        assert abs(a.log10_pfa - b.log10_pfa) <= tol
    ea, eb = a.events or [], b.events or []
    assert len(ea) == len(eb)
    for x, y in zip(ea, eb):
        assert x.kind == y.kind and abs(x.t0 - y.t0) <= 1e-6 and abs(x.f_lo - y.f_lo) <= 1e-3 and x.stats == y.stats
    assert set(a.search) == set(b.search)
    for k in a.search:
        assert a.search[k] == pytest.approx(b.search[k], abs=tol, rel=1e-9)


class _LoopVerifier(Verifier):
    """A verifier without a batched implementation (every narrowband waveform has one since phase 8F5/6): bursts over the
    row's own median power, one event each, and a row that raises."""
    waveform_id = "test_loop"
    evidence_form = "events"

    def verify_iq(self, iq, fs, fc):
        p = np.abs(iq) ** 2
        if not len(p) or np.isnan(p).any():
            raise ValueError("bad row")
        on = np.flatnonzero(p.reshape(-1, 64).mean(axis=1) > 4 * np.median(p))
        ev = [span_event(i * 64 / fs, (i + 1) * 64 / fs, fc, 1e3, "block", log10_p=-3.0, stats={"i": int(i)}) for i in on]
        n = {"n": len(p) // 64}
        return self.result(self.bound_events(ev, n), float(len(ev)), f"{len(ev)} blocks", events=ev, search=n)


def test_default_verify_rows_is_the_per_row_loop():
    ver = _LoopVerifier()
    assert not ver.rows_native
    rng = np.random.default_rng(3)
    rows = []
    for i, n in enumerate((6400, 12800, 3200, 6400)):
        y = (rng.normal(size=n) + 1j * rng.normal(size=n)).astype(np.complex64)
        y[640: 640 * (i + 2)] *= 5 if i != 2 else 1
        rows.append(y)
    rows[3][5] = np.nan
    srow = [StageRow(em=None, fc=1e6 * (i + 1), n_valid=len(y) - (640 if i == 1 else 0)) for i, y in enumerate(rows)]
    got = ver.verify_rows(rows, 48e3, srow)
    for y, row, r in zip(rows[:3], srow, got):
        _same(ver.verify_iq(y[: row.n_valid], 48e3, row.fc), r)
    assert [r.verified for r in got] == [True, True, False, False] and got[3].evidence.startswith("error ValueError")
    with stage_engine.engine("device"):                    # not native: the same loop on the device engine
        for a, b in zip(got, ver.run_rows(rows, 48e3, srow)):
            _same(a, b)
    stage_engine.reset_fallbacks()


BLUETOOTH = ["ble_beacons_trackers", "bluetooth_classic", "bluetooth_le", "bluetooth_le_data"]
# the waveforms with a native verify_rows / demod_rows, by the package that converted them: phase 8P (ATSC's verifier),
# phase 8F1 (the four Bluetooth waveforms, both stages), phase 8F2 (the cellular family), phase 8F3 (broadcast), wave 3B
# (the ISM 900 beacon), phase 8F4 (Wi-Fi). A waveform joins these lists in the commit that makes it native, so the lists
# are the record of what is batched.
BROADCAST_V = ["eas_same_afsk", "fm_broadcast", "hd_radio_fm", "noaa_weather_radio"]
BROADCAST_D = ["hd_radio_fm"]
WIFI_FRONT_END = ["wifi_awdl_apple", "wifi_direct_nan", "wifi_eht_80211be", "wifi_he_80211ax", "wifi_ht_80211n",
                  "wifi_ofdm_80211ag", "wifi_vht_80211ac"]                     # phase 8F4: the shared OFDM front end
WIFI_FRONT_END += ["dsrc_80211p", "public_safety_4940"]                         # 2026-12-27: the same front end at half clock
NARROWBAND = ["dect", "dmr", "flex", "ieee802154_oqpsk", "itron_ert", "lora_us915", "mode_s_adsb_1090", "nxdn",
              "p25_phase1", "p25_phase2_tdma_outbound", "pocsag", "uat_978", "wisun_sun_fsk_900", "zwave_908"]                                                       # phase 8F5/6, both stages
AVIATION = ["acars_vhf", "air_band_voice", "dme", "ssr_interrogation_1030", "ssr_mode_ac_reply_1090", "vdl2_136975"]      # wave 3D: their decode is host work on what the verifier hands over
AVIATION += ["meteor_m_lrpt"]
AVIATION += ["ils_localizer", "vor"]                                             # 2026-12-27, the same
ZWAVE_LR = ["zwave_lr_912"]                                                             # both stages
WAVE_3G = ZWAVE_LR + ["landis_gyr_gridstream_900", "uhf_rfid_gen2_reader_900", "neptune_r900", "itron_idm"]                                                             # both stages
WAVE_3H = ["bluetooth_le_ext_adv", "nordic_esb_2g4_gfsk"]                                                                      # both stages
WAVE_3J_V = ["dji_droneid_ocusync", "dji_lightbridge_link", "dji_lightbridge_uplink", "dji_ocusync_link", "dji_ocusync_uplink", "drone_wifi_link", "remote_id_astm_f3411", "remote_id_wifi", "wfb_broadcast_video"]
WAVE_3J_D = ["dji_droneid_ocusync", "drone_wifi_link", "remote_id_astm_f3411", "remote_id_wifi", "wfb_broadcast_video"]
LAND_MOBILE = ["ais", "aprs_ax25_1200", "dstar", "lmr_analog_nbfm", "mdc1200", "p25_phase1_lsm", "ysf_c4fm", "vhf_dsc_ch70", "packet_9600_g3ruh"]       # wave 3E, both stages
NATIVE_VERIFY = sorted(["atsc3_tv", "atsc_tv"] + BLUETOOTH + ["cv2x_pc5", "lte_downlink", "lte_ul", "nbiot", "nr_fr1_dl", "nr_ul"] + BROADCAST_V
                       + ["ism900_fhss_beacon_a"] + WIFI_FRONT_END + NARROWBAND + AVIATION + LAND_MOBILE + WAVE_3G + WAVE_3H + WAVE_3J_V + ["microwave_oven", "uat_978_ground_uplink", "wifi_halow_80211ah"] + ["radiosonde_dfm", "radiosonde_imet4", "radiosonde_lms6", "radiosonde_rs41"]
                       + ["iem_ifb_fm_stereo", "wireless_mic_uhf"] + ["sirius_xm", "sirius_xm_terrestrial"])
NATIVE_DEMOD = sorted(["atsc3_tv"] + BLUETOOTH + ["cv2x_pc5", "lte_downlink", "nbiot", "nr_fr1_dl"] + BROADCAST_D + ["ism900_fhss_beacon_a"]
                      + WIFI_FRONT_END + NARROWBAND + LAND_MOBILE + WAVE_3G + WAVE_3H + WAVE_3J_D + ["radiosonde_dfm", "radiosonde_imet4", "radiosonde_lms6", "radiosonde_rs41"])
NATIVE_VERIFY = sorted(NATIVE_VERIFY + ["iridium"])                    # its decode is host work on what the verifier hands over


def test_native_declarations():
    """The waveforms that declare a native verify_rows / demod_rows."""
    native_v = sorted(w for w in registry.available("verify") if registry.verifier(w).rows_native)
    native_d = sorted(w for w in registry.available("demod") if registry.demodulator(w).rows_native)
    assert native_v == NATIVE_VERIFY and native_d == NATIVE_DEMOD


@pytest.mark.parametrize("xp", XPS)
def test_native_rows_equal_each_row_alone(xp):
    """Every rows_native verifier: one verify_rows call over rows of two lengths (two front ends) equals verify_iq on each
    row alone (NumPy: to rounding; CuPy: the device rule, log10 Pfa within 0.1)."""
    xp = _xp(xp)
    for wid in [w for w in registry.available("verify") if registry.verifier(w).rows_native]:
        ver = registry.verifier(wid)
        cuts = _cuts(wid, 5, frac=(1.0, 0.8))
        fs = cuts[0][1]
        X = [xp.asarray(y) for y, _, _ in cuts]
        got = ver.verify_rows(X, fs, _rows(cuts))
        assert any(shows(wid, r) for r in got) and not all(shows(wid, r) for r in got)
        for x, (_, _, fc), r in zip(X, cuts, got):
            _same(ver.verify_iq(x, fs, fc), r, tol=1e-6 if xp is np else 0.1)


def test_a_row_carries_its_own_search_and_attribution_is_unchanged():
    """A row's `search` is the size of that row's search, not the batch's (ATSC: the hypotheses grow with the window, and
    the rows here have two lengths), so the bound of a track's own events (pipeline.attribution.attribute) is the same
    from the batched row as from the row alone."""
    ver = registry.verifier("atsc_tv")
    cuts = _cuts("atsc_tv", 4, frac=(1.0, 0.8), duration_s=0.12)
    fs = cuts[0][1]
    got = ver.verify_rows([y for y, _, _ in cuts], fs, _rows(cuts))
    hyp = {round(r.search["log10_hyp"], 9) for r in got}
    assert len(hyp) > 1                                                   # rows of other lengths: other search sizes
    n_checked = 0
    for (y, _, fc), r in zip(cuts, got):
        alone = ver.verify_iq(y, fs, fc)
        assert r.search == pytest.approx(alone.search)
        if not alone.verified or len(alone.events) < 3:
            continue
        n_checked += 1
        # a track that owns the first half of the row's field syncs (time) on the row's channel
        from types import SimpleNamespace
        half = alone.events[len(alone.events) // 2].t0
        reg = SimpleNamespace(t0=0.0, dur=half, f_lo=fc - 3e6, f_hi=fc + 3e6, row_s=1e-4, bin_hz=1e3, frame=0, frame_s=1.0)
        sup = Support.of(SimpleNamespace(regions=[reg], core=[reg], f_lo=reg.f_lo, f_hi=reg.f_hi), [(0.0, 10.0)])   # not always-on
        a, b = attribute(sup, alone, None), attribute(sup, r, None)
        assert 0 < len(a.v.events) < len(alone.events) and len(a.v.events) == len(b.v.events)
        assert a.v.log10_pfa == pytest.approx(b.v.log10_pfa, abs=1e-6) and a.v.verified == b.v.verified
        assert a.v.log10_pfa > alone.log10_pfa                         # a subset, with the whole row's penalty
    assert n_checked >= 2


def test_default_demod_rows_is_the_per_row_loop():
    ver, dem = registry.verifier("fm_broadcast"), registry.demodulator("fm_broadcast")
    cuts = _cuts("fm_broadcast", 2)
    fs = cuts[0][1]
    rows = [StageRow(em=None, fc=fc, n_valid=len(y), ver=ver.verify_iq(y, fs, fc)) for y, _, fc in cuts]
    for r in rows:
        r.ver.handoff.setdefault("fc_hz", r.fc)
        r.ver.handoff.setdefault("fs_hz", fs)
    got = dem.demod_rows([y for y, _, _ in cuts], fs, rows)
    for (y, _, fc), row, d in zip(cuts, rows, got):
        alone = dem.demod_iq(y, fs, fc, row.ver)
        assert (d.ok, d.weak, d.n_ok, d.n_tried, d.integrity_bits, d.payload, d.evidence) == \
               (alone.ok, alone.weak, alone.n_ok, alone.n_tried, alone.integrity_bits, alone.payload, alone.evidence)
    assert any(d.ok for d in got)


class _Spy:
    """Counts verify_rows calls and their sizes."""

    def __init__(self, ver):
        self.ver, self.calls = ver, []
        self.orig = ver.verify_rows

    def __call__(self, X, fs, rows):
        self.calls.append(len(rows))
        return self.orig(X, fs, rows)


def test_run_rows_uses_native_batches_on_the_device_engine_only(monkeypatch):
    ver = registry.verifier("atsc_tv")
    cuts = _cuts("atsc_tv", 5)
    fs = cuts[0][1]
    spy = _Spy(ver)
    monkeypatch.setattr(ver, "verify_rows", spy)
    with stage_engine.engine("host"):
        host = ver.run_rows([y for y, _, _ in cuts], fs, _rows(cuts))
    assert spy.calls == []                                                # host engine: verify_iq row by row
    monkeypatch.setattr(ver, "max_rows", 2)
    with stage_engine.engine("device"):
        dev = ver.run_rows([y for y, _, _ in cuts], fs, _rows(cuts))
    assert spy.calls == [2, 2, 1]                                         # at most max_rows per call
    for a, b in zip(host, dev):
        _same(a, b, tol=1e-6)
    monkeypatch.setattr(ver, "max_rows", 64)
    monkeypatch.setattr(ver, "row_bytes_factor", 1e6)                    # the byte cap: one row per call
    spy.calls.clear()
    with stage_engine.engine("device"):
        ver.run_rows([y for y, _, _ in cuts], fs, _rows(cuts))
    assert spy.calls == [1] * 5


def test_a_failed_batch_is_rerun_row_by_row_and_recorded(monkeypatch):
    ver = registry.verifier("atsc_tv")
    cuts = _cuts("atsc_tv", 3)
    fs = cuts[0][1]

    def broken(X, fs, rows):
        raise MemoryError("out of device memory (test)")
    monkeypatch.setattr(ver, "verify_rows", broken)
    stage_engine.reset_fallbacks()
    with stage_engine.engine("device"):
        got = ver.run_rows([y for y, _, _ in cuts], fs, _rows(cuts))
    ev = stage_engine.fallback_events()
    assert stage_engine.fallback_count() == 3 and {e["site"] for e in ev} == {"verify_rows"} and all(e["rerun"] == "host ok" for e in ev)
    for (y, _, fc), r in zip(cuts, got):
        _same(ver.verify_iq(to_host(y), fs, fc), r)
    with stage_engine.engine("device"), stage_engine.strict(), pytest.raises(stage_engine.StageFailure):
        ver.run_rows([y for y, _, _ in cuts], fs, _rows(cuts))
    stage_engine.reset_fallbacks()


def test_stage_row_fields():
    em = Emission(source=None, f_lo=1.0, f_hi=2.0)
    r = StageRow(em=em, fc=1.5, t_start=0.25, n_valid=100)
    assert (r.cand, r.ver) == (None, None) and r.em is em


# ------------------------------------------------------------------------------------------------ the entry points wave 3A added
def _batch_vs_alone(wid: str, frac=(1.0, 0.55, 0.8)):
    """A waveform's own verify_batch(x, fs, fcs, n_valid) over rows of different lengths, zero-padded to the longest,
    against verify_iq on each row alone: [(alone, batched)]."""
    ver = registry.verifier(wid)
    cuts = _cuts(wid, 3, frac=frac)
    fs = cuts[0][1]
    n = max(len(y) for y, _, _ in cuts)
    X = np.zeros((len(cuts), n), dtype=np.complex64)
    for r, (y, _, _) in enumerate(cuts):
        X[r, : len(y)] = y
    got = ver.verify_batch(X, fs, [fc for _, _, fc in cuts], n_valid=[len(y) for y, _, _ in cuts])
    return [(ver.verify_iq(y, fs, fc), g) for (y, _, fc), g in zip(cuts, got)]


def test_lora_batch_rows_are_row_independent():
    """lora_us915's verify_batch (written to the rows-with-valid-lengths convention): each row as alone."""
    pairs = _batch_vs_alone("lora_us915")
    assert any(alone.verified for alone, _ in pairs)
    for alone, got in pairs:
        assert alone.verified == got.verified and len(alone.events or []) == len(got.events or [])
        assert (alone.log10_pfa is None) == (got.log10_pfa is None)
        if alone.log10_pfa is not None:
            assert abs(alone.log10_pfa - got.log10_pfa) <= 1e-6


@pytest.mark.parametrize("frac", [pytest.param((1.0, 0.4, 0.7), id="three-lengths"),
                                  pytest.param((1.0, 1.0, 0.7), id="two-share-a-length")])
def test_nbiot_batch_rows_are_row_independent(frac):
    """nbiot's verify_batch (phase 8F2: every row analysed over its own frames, nb.receive_batch / row_frames; rows of
    one length share a batch) and demod_batch over the verified rows: each row as alone."""
    from nacw.stage3_demod.waveforms import nbiot as d3
    pairs = _batch_vs_alone("nbiot", frac=frac)
    assert any(alone.verified for alone, _ in pairs)
    for alone, got in pairs:
        assert alone.verified == got.verified and len(alone.events or []) == len(got.events or [])
        assert alone.measurements.get("frames") == got.measurements.get("frames")
        assert (alone.log10_pfa is None) == (got.log10_pfa is None)
        if alone.log10_pfa is not None and got.log10_pfa is not None:
            assert abs(alone.log10_pfa - got.log10_pfa) <= 1e-6
    ver = [got for _, got in pairs if got.verified]
    for v in ver:                                          # decode from the batch's state = decode alone
        d_b = d3.demod_batch(None, 0.0, [v.handoff["fc_hz"] if "fc_hz" in v.handoff else 0.0], [v])[0]
        alone = next(a for a, g in pairs if g is v)
        d_a = d3.demod_batch(None, 0.0, [0.0], [alone])[0]
        assert (d_b.ok, d_b.n_ok, d_b.n_tried, d_b.integrity_bits) == (d_a.ok, d_a.n_ok, d_a.n_tried, d_a.integrity_bits)
