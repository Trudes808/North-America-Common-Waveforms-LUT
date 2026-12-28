"""Phase 10W: the channels inside a merged detector box (nacw.pipeline.emitters), on recordings with known contents.

Two FM stations 800 kHz apart, or three P25 channels, under ONE detector box as the detector draws it at 50 MSps and above:
file mode finds each on its own channel, and the box takes the record's label at their level. A box over noise, and a box
over noise-like flat signal in the same bands, finds nothing and stays unlabelled; without the search (--no-emitters) the
merged boxes stay `signal`, which is what the search is for. The search over channels is paid for in every bound."""
from __future__ import annotations

import math

import numpy as np
import pytest

from nacw.core import registry
from nacw.core.capture import CaptureIQ
from nacw.core.library import load_library
from nacw.core.tracks import Region, Track
from nacw.core.types import DemodResult, Level, VerifyResult
from nacw.pipeline import cascade
from nacw.pipeline import emitters as em
from nacw.synth.waveforms._base import on_power, resample_complex

FS, DUR = 8e6, 0.5
FRAME = 0.02
BIN = 48.8e3


@pytest.fixture(scope="module")
def library():
    return load_library()


def recording(tmp_path, name, fc, parts, snr_db=25.0, seed=5, dur=DUR):
    """parts: [(waveform, f, bandwidth)] or [("flat", f, bandwidth)], each at snr_db over its own band, in white noise."""
    rng = np.random.default_rng(seed)
    n = int(dur * FS)
    x = ((rng.standard_normal(n) + 1j * rng.standard_normal(n)) * math.sqrt(0.5)).astype(np.complex64)
    t = np.arange(n) / FS
    for w, f, bw in parts:
        if w == "flat":
            y = np.fft.fft(rng.standard_normal(n) + 1j * rng.standard_normal(n))
            y[np.abs(np.fft.fftfreq(n, 1 / FS)) > 0.5 * bw] = 0
            y = np.fft.ifft(y)
        else:
            sy = registry.synth(w)
            chunks, m = [], 0
            while m < n:
                y, _ = sy.frames(rng)
                y = resample_complex(np.asarray(y, dtype=np.complex64), sy.fs, FS)
                chunks.append(y)
                m += len(y)
            y = np.concatenate(chunks)[:n]
        y = y * math.sqrt(10 ** (snr_db / 10) * bw / FS / on_power(np.asarray(y)))
        x += (y * np.exp(2j * np.pi * (f - fc) * t)).astype(np.complex64)
    p = tmp_path / f"{name}.sigmf-data"
    (x * 0.01).astype(np.complex64).tofile(p)
    return p


def capture(path, fc, boxes, dur=DUR):
    """What the loader hands run_capture: one detector box per frame for every (f_lo, f_hi)."""
    k = int(dur / FRAME)
    regs = [Region("scene", lo, hi, i * FRAME, FRAME, i, FS, fc, BIN, FRAME / 512, FRAME) for i in range(k) for lo, hi in boxes]
    return {"regions": regs, "n_frames": k, "data_path": path, "dtype": "cf32_le", "rate": FS, "fc": fc, "observed": [(0.0, k * FRAME)]}


def classify(cap, library, **kw):
    tracks, rows, _, _ = cascade.run_capture("scene", cap, library, 0.10, quiet=True, attempt_decode=True, **kw)
    return tracks, rows, cap["emitters"]


def test_two_stations_under_one_box(tmp_path, library):
    fc = 95.0e6
    p = recording(tmp_path, "fm", fc, [("fm_broadcast", 94.7e6, 200e3), ("fm_broadcast", 95.5e6, 200e3)])
    box = [(94.45e6, 95.75e6)]
    _, rows, _ = classify(capture(p, fc, box), library, emitters=False)
    assert rows[0]["level"] == "detected"                          # the merged box alone: no record fits it
    _, rows, found = classify(capture(p, fc, box), library)
    fm = {round(e.fc / 1e6, 1): e for e in found if e.waveform == "fm_broadcast"}
    assert set(fm) == {94.7, 95.5} and all(e.level >= Level.VERIFIED and e.source == "search" for e in fm.values())
    r = rows[0]
    assert r["entry"] == "fm_broadcast" and r["label_source"] == "emitters" and r["level"] in ("verified", "confirmed")
    assert r["boxes_detected"] == 0
    ann = r["_emitters_of"][id(r["_boxes"][0].region)]
    assert {round(0.5e-6 * (a["f_lo"] + a["f_hi"]), 1) for a in ann if a["waveform"] == "fm_broadcast"} == {94.7, 95.5}


def test_three_p25_channels_under_one_box(tmp_path, library):
    fc = 853.0e6
    want = [852.9375e6, 853.1e6, 853.275e6]
    p = recording(tmp_path, "p25", fc, [("p25_phase1", f, 12.5e3) for f in want])
    _, rows, found = classify(capture(p, fc, [(852.8e6, 853.4e6)]), library)
    got = sorted(e.fc for e in found if e.waveform == "p25_phase1")
    assert len(got) == 3 and all(abs(a - b) < 2e3 for a, b in zip(got, want))
    assert rows[0]["entry"] == "lmr_800_trunked" and rows[0]["level"] == "confirmed"


@pytest.mark.parametrize("fc,box,parts", [(95.0e6, (93.5e6, 96.5e6), []), (853.0e6, (851.2e6, 854.8e6), []),
                                          (95.0e6, (93.5e6, 96.5e6), [("flat", 95.0e6, 2.4e6)]), (853.0e6, (851.5e6, 854.5e6), [("flat", 853.0e6, 2.4e6)]),
                                          (1952.5e6, (1949.5e6, 1955.5e6), [("flat", 1952.5e6, 4.5e6)]), (1952.5e6, (1949.5e6, 1955.5e6), [])])
def test_noise_and_flat_signals_give_no_emitter(tmp_path, library, fc, box, parts):
    p = recording(tmp_path, "none", fc, parts, seed=11)
    _, rows, found = classify(capture(p, fc, [box]), library)
    assert found == []
    assert rows[0]["label_source"] == "" and rows[0]["level"] in ("detected", "candidate")


def test_the_search_is_paid_for():
    v = VerifyResult("p25_phase1", attempted=True, verified=True, log10_pfa=-4.5)
    d = DemodResult("p25_phase1", attempted=True, ok=True, integrity_bits=26.0)
    assert em._judge("p25_phase1", v, d, 1, {"id": "x", "label": "X"}, 853e6).level == Level.CONFIRMED
    e = em._judge("p25_phase1", v, d, 2, {"id": "x", "label": "X"}, 853e6)
    assert e.level == Level.CONFIRMED and abs(e.log10_pfa - (-4.5 + math.log10(2))) < 1e-9 and e.bits == 25.0
    assert em._judge("p25_phase1", v, d, 8, {"id": "x", "label": "X"}, 853e6) is None          # -4.5 + 0.9 is above 1e-4


def test_cover_and_spectrum():
    class Cap:
        rate, fc, n = 8e6, 100e6, 1 << 20

        def read(self, a, k):
            t = np.arange(a, a + k) / self.rate
            return np.exp(2j * np.pi * 1e6 * t).astype(np.complex64) + 1e-3 * np.random.default_rng(1).standard_normal(k).astype(np.complex64)
    sp = em.Spectrum(Cap())
    assert abs(sp.f0 + int(np.argmax(sp.P)) * sp.df - 101e6) <= sp.df
    assert sp.share(100.5e6, 101.5e6, [(100.99e6, 101.01e6)]) > 0.9
    assert sp.share(100.5e6, 101.5e6, [(100.6e6, 100.8e6)]) < 0.1
    t = Track(0, [Region("c", 100.0e6, 100.5e6, 0.0, 0.3, 0, 8e6, 100e6, 50e3, 1e-4, 1.0)])
    t.f_lo, t.f_hi = 100.0e6, 100.5e6
    c = em.Cover([t], Cap(), 1.0)
    assert c.fraction(100.1e6, 100.3e6) == pytest.approx(1.0) and c.fraction(100.6e6, 100.9e6) == 0.0
    assert not em.Cover([t], Cap(), 2.0).on.any()                       # 0.15 of the time is under MIN_ON


def test_no_box_label_is_taken_away(tmp_path, library):
    """The emitters' box labels come after every other rule. A bursty track the ladder left unlabelled takes its label from
    its own boxes (follow_boxes) and hands it to its other boxes as an estimate; a carrier whose measured band covers those
    boxes must not get there first (on the 200 MSps 2.4 GHz looks an NR carrier took 141 Bluetooth and Wi-Fi boxes)."""
    fc = 2426.0e6
    p = recording(tmp_path, "ble", fc, [("bluetooth_le", 2426.0e6, 1.0e6)])
    k = int(DUR / FRAME)
    # long boxes that hold whole packets in the first frames, slivers that hold none in the others
    regs = [Region("scene", 2425.4e6, 2426.6e6, i * FRAME, FRAME if i < k // 3 else FRAME / 500, i, FS, fc, BIN, FRAME / 512, FRAME) for i in range(k)]
    cap = {"regions": regs, "n_frames": k, "data_path": p, "dtype": "cf32_le", "rate": FS, "fc": fc, "observed": [(0.0, k * FRAME)]}
    entry = next(e for e in library["entries"] if e["id"] == "cell_2500_tdd")
    wide = em.Emitter("nr_fr1_dl", entry, 2430e6, 2420e6, 2440e6, Level.CONFIRMED, 1.0, -50.0, 80.0, "search")

    def labels(emitters):
        tracks, rows, _ = classify(dict(cap), library, emitters=False)
        assert rows[0]["_class"].level >= Level.VERIFIED
        ctx = None
        for r in rows:                                    # as if the ladder had found nothing on the track
            r.update(estimate="signal", level="detected", entry="", confidence="", verified_by="")
            r["_class"].level, r["_class"].waveform_id, r["_class"].label, r["_class"].entry_id = Level.DETECTED, "", "signal", ""
        cap2 = dict(cap)
        cascade.run_capture("scene", cap2, library, 0.10, quiet=True, attempt_decode=True, emitters=False)
        ctx = cap2["box_stats"]["_ctx"]
        sp = em.Spectrum(CaptureIQ(p, "cf32_le", FS, fc)) if emitters else None
        cascade.add_box_labels("scene", tracks, rows, ctx["pool"], ctx["obs"], ctx["s1_conf"], emitters=emitters, spectrum=sp)
        assert rows[0]["label_source"] == "boxes"
        return [(b.label, b.level, b.how) for b in rows[0]["_boxes"]]
    want, got = labels(None), labels([wide])
    assert sum(1 for _, lv, how in want if how == "track estimate") >= 5
    assert got == want


@pytest.mark.parametrize("host_hz,absorbed", [(60e6, True), (300e6, False)])
def test_a_merged_box_wider_than_any_emitter_absorbs_nothing(host_hz, absorbed):
    """core.tracks.build_tracks: flicker inside a carrier joins it; a burst inside a 300 MHz merged box is its own track."""
    from nacw.core.tracks import build_tracks

    def reg(lo, hi, frame, dur):
        return Region("c", lo, hi, frame * 1.0, dur, frame, 491.52e6, 2450e6, 480e3, 1 / 512, 1.0)
    regs = [reg(2398e6, 2398e6 + host_hz, k, 1.0) for k in range(8)] + [reg(2430e6, 2432e6, k, 0.02) for k in (1, 4)]
    assert len(build_tracks(regs, 8)) == (1 if absorbed else 2)


def test_narrow_channels_of_a_long_look_are_read_to_its_end(tmp_path, library, monkeypatch):
    """A P25 channel that comes on after the analysed part of a very wide look (0.137 s of a second at 491.52 MSps) is still
    found: its narrow channel is cut from the whole recording, and gives what a direct cut gives."""
    from nacw.core import capture as cp
    fc, f = 853.0e6, 853.1e6
    p = recording(tmp_path, "late", fc, [("p25_phase1", f, 12.5e3)])
    x = np.fromfile(p, dtype=np.complex64)
    n0 = len(x) // 3
    x[:n0] = 0.01 * math.sqrt(0.5) * (np.random.default_rng(1).standard_normal(n0) + 1j * np.random.default_rng(2).standard_normal(n0))
    x.tofile(p)
    monkeypatch.setattr(cp.CaptureIQ.__init__, "__defaults__", (n0, None, None))
    cap = capture(p, fc, [(852.8e6, 853.4e6)])
    _, _, found = classify(cap, library)
    got = [e for e in found if e.waveform == "p25_phase1"]
    assert len(got) == 1 and abs(got[0].fc - f) < 2e3 and got[0].level == Level.CONFIRMED
    assert min(e.t0 for e in got[0].v.events) > 0.9 * n0 / FS              # in the recording's own time


def test_lte_carriers_do_not_overlap(library):
    """Without a MIB a carrier's width comes from the spectrum; it may not run into a neighbour (731.5 MHz read 728 to 740.5 MHz)."""
    e = next(x for x in library["entries"] if x["id"] == "cell_700_dl")

    def cell(fc, w, rb=None):
        d = DemodResult("lte_downlink", True, True, fields={"dl_bandwidth_rb": rb}) if rb else None
        return em.Emitter("lte_downlink", e, fc, fc - w / 2, fc + w / 2, Level.VERIFIED, 0.99, -50.0, 0.0, "search", d=d)
    a, b, alone = cell(731.5e6, 18.0e6), cell(739e6, 9e6, 50), cell(751e6, 9.0e6)
    em._lte_apart([a, b, alone])
    assert (a.f_lo, a.f_hi) == (729.25e6, 733.75e6) and (b.f_lo, b.f_hi) == (734.5e6, 743.5e6) and alone.f_hi - alone.f_lo == 9.0e6
    c = cell(731.5e6, 18.0e6)
    em._lte_apart([c])
    assert c.f_hi - c.f_lo == 18.0e6                                      # nobody beside it: the spectrum decides


def test_a_merged_cellular_box_is_not_of_one_variant(library):
    from types import SimpleNamespace
    e = next(x for x in library["entries"] if x["id"] == "cell_1900_dl")
    t = Track(0, [], f_lo=1930e6, f_hi=1985e6)
    mk = lambda w, fc: em.Emitter(w, e, fc, fc - 2e6, fc + 2e6, Level.CONFIRMED, 1.0, -50.0, 80.0, "search")  # noqa: E731

    def row():
        cl = SimpleNamespace(level=Level.CONFIRMED, waveform_id="nr_fr1_dl", label="cellular_downlink_1900/NR_FDD", variant="NR_FDD")
        return {"variant": "NR_FDD", "estimate": cl.label, "_class": cl, "_best": None}
    r = row()
    assert em.drop_mixed_variants([t], [r], [mk("nr_fr1_dl", 1938e6), mk("lte_downlink", 1952e6)]) == 1
    assert r["estimate"] == r["_class"].label == "cellular_downlink_1900" and r["variant"] == ""
    r = row()                                                             # one kind only, or the other one outside: it stays
    assert em.drop_mixed_variants([t], [r], [mk("nr_fr1_dl", 1938e6), mk("lte_downlink", 1990e6)]) == 0 and r["variant"] == "NR_FDD"


def test_one_channel_does_not_make_a_21_mhz_box_its_own(library):
    """A box is not P25 because its one 12.5 kHz channel holds half of its power; a merged box its channels fill is."""
    e = next(x for x in library["entries"] if x["id"] == "lmr_800_trunked")
    ch = lambda f: em.Emitter("p25_phase1", e, f, f - 6.25e3, f + 6.25e3, Level.CONFIRMED, 1.0, -50.0, 80.0, "search")  # noqa: E731
    step = 8 * 60e3
    assert not em.fills([ch(855.24e6)], 854.3e6, 875.7e6, step)
    assert em.fills([ch(855.24e6)], 855.0e6, 855.5e6, step)
    assert em.fills([ch(852.4e6), ch(852.95e6), ch(853.36e6)], 852.3e6, 853.5e6, step)


def test_a_track_wider_than_its_emitter_labels_only_the_boxes_on_it(library):
    """850 to 900 MHz at 50 MSps: one always-on track over 851 to 893 MHz, verified by the NR carrier at 869.0 to 883.6 MHz, wrote
    "cellular_downlink_850 confirmed" on 832 boxes below 869 MHz. A box off the carrier, or off its record's band, is open; an estimate
    a bursty track hands on ends at the band as well; what a box holds itself, and a channel the ladder settled, is not touched."""
    from types import SimpleNamespace
    from nacw.pipeline.boxes import BoxLabel
    e = next(x for x in library["entries"] if x["id"] == "cell_850_dl")
    nr = em.Emitter("nr_fr1_dl", e, 874.85e6, 869.0e6, 883.6e6, Level.CONFIRMED, 1.0, -50.0, 80.0, "track 0")

    def box(lo, hi, how="always-on track", lv=Level.CONFIRMED, entry="cell_850_dl"):
        return BoxLabel(Region("c", lo, hi, 0.0, 0.02, 0, 50e6, 875e6, 48.8e3, 5e-5, 0.02), 0, 0, "cellular_downlink_850", lv, 1.0, "nr_fr1_dl", entry, how)
    row = {"track": 0, "label_source": "", "_class": SimpleNamespace(waveform_id="nr_fr1_dl")}
    on = [(862.0e6, 886.0e6), (869.0e6, 883.6e6), (870.1e6, 870.3e6), (883.4e6, 883.7e6)]
    off = [(851.2e6, 851.6e6), (858.0e6, 858.3e6), (860.0e6, 868.9e6), (886.0e6, 886.4e6)]
    wide = [(855.6e6, 893.5e6)]                            # holds all of the carrier, which is 0.39 of it: not that (phase 19N)
    bs = {0: [box(*b) for b in on + off + wide]}
    assert em.keep_inside(bs, [row], [nr], library) == len(off + wide)
    assert [b.level for b in bs[0]] == [Level.CONFIRMED] * len(on) + [Level.DETECTED] * len(off + wide) and all(b.label == "signal" for b in bs[0][len(on):])
    # no emitter placed: the record's band alone decides (886 MHz is in it)
    bs = {0: [box(*b) for b in off]}
    assert em.keep_inside(bs, [row], [], library) == 3 and bs[0][3].level == Level.CONFIRMED
    bs = {0: [box(858.0e6, 858.3e6, how="own events"), box(858.0e6, 858.3e6, how="track estimate", lv=Level.CANDIDATE),
              box(886.0e6, 886.4e6, how="track estimate", lv=Level.CANDIDATE)]}
    assert em.keep_inside(bs, [row], [nr], library) == 1 and [b.level for b in bs[0]] == [Level.CONFIRMED, Level.DETECTED, Level.CANDIDATE]
    lmr = next(x for x in library["entries"] if x["id"] == "lmr_800_trunked")
    other = em.Emitter("p25_phase1", lmr, 853.1e6, 853.1e6 - 6e3, 853.1e6 + 6e3, Level.CONFIRMED, 1.0, -50.0, 80.0, "search")
    bs = {0: [box(852.1e6, 852.3e6, entry="lmr_800_trunked"), box(853.0e6, 853.2e6, entry="lmr_800_trunked")]}
    assert em.keep_inside(bs, [{**row, "_class": SimpleNamespace(waveform_id="p25_phase1")}], [other], library) == 0


def test_the_line_about_emitters_counts_the_averaged_ones_too():
    from types import SimpleNamespace as N
    from nacw.pipeline.cascade import how_found
    from nacw.pipeline.emitters import HOW_AVERAGED
    es = [N(source="search")] * 3 + [N(source="track 4")]
    assert how_found(es) == "3 found inside the boxes"
    assert how_found(es + [N(source=HOW_AVERAGED)]) == "3 found inside the boxes, 1 more by averaging over the recording"


# ------------------------------------------------------------------------------------------------ phase 17A: a box is worth what the carrier in it earned
def inherited(library, record, track, carriers, boxes, col=48.8e3, **row):
    """keep_inside on boxes that took a track's (level, waveform, label); carriers: [(waveform, f_lo, f_hi, level[, source])] in MHz."""
    from types import SimpleNamespace
    from nacw.pipeline.boxes import BoxLabel
    e = next(x for x in library["entries"] if x["id"] == record)
    lv, wave, label = track
    es = [em.Emitter(c[0], e, 0.5e6 * (c[1] + c[2]), c[1] * 1e6, c[2] * 1e6, c[3], 0.99, -20.0, 0.0, c[4] if len(c) > 4 else "search") for c in carriers]
    by = {0: [BoxLabel(Region("c", lo * 1e6, hi * 1e6, 0.0, 0.02, 0, 50e6, 0.0, col, 5e-5, 0.02), 0, k, label, lv, 1.0, wave, record, "always-on track",
                       evidence="slice of an always-on track (coverage 0.90)") for k, (lo, hi) in enumerate(boxes)]}
    n = em.keep_inside(by, [{"track": 0, "label_source": "emitters", "_class": SimpleNamespace(waveform_id=wave), **row}], es, library)
    return by[0], n


C, V = Level.CONFIRMED, Level.VERIFIED


def test_a_box_takes_the_level_of_the_carrier_in_it(library):
    """The AWS downlink at 50 MSps: one track over 2121 to 2154 MHz, confirmed by the carriers at 2137.5 and 2150 MHz; 169 boxes lay on the one at 2125 MHz."""
    cs = [("lte_downlink", 2120.5, 2129.5, V), ("lte_downlink", 2130.75, 2144.25, C), ("lte_downlink", 2145.5, 2154.5, C)]
    bs, n = inherited(library, "cell_aws_dl", (C, "lte_downlink", "cellular_downlink_AWS"), cs, [(2121.0, 2121.3), (2120.6, 2129.4), (2131.0, 2132.0), (2146.0, 2146.2)])
    assert n == 2 and [(b.label, b.level) for b in bs] == [("~cellular_downlink_AWS", V)] * 2 + [("cellular_downlink_AWS", C)] * 2
    assert all(b.waveform == "lte_downlink" and b.entry == "cell_aws_dl" and b.how == "always-on track" for b in bs)
    assert "here the lte_downlink carrier at 2125.0000 MHz, verified" in bs[0].evidence and bs[0].confidence == 0.99
    assert "here" not in bs[2].evidence and bs[2].confidence == 1.0


def test_a_box_names_the_waveform_of_the_carrier_in_it(library):
    """FM 96.3 MHz, verified by its pilot, under a track whose HD Radio is at 95.5 MHz; an LTE carrier under a track an NR carrier confirmed."""
    cs = [("fm_broadcast", 94.57, 94.83, C), ("hd_radio_fm", 95.3, 95.7, C), ("fm_broadcast", 95.37, 95.63, C), ("fm_broadcast", 96.17, 96.43, V)]
    bs, _ = inherited(library, "fm_broadcast", (C, "hd_radio_fm", "FM_broadcast"), cs, [(96.2, 96.4), (94.58, 94.88), (95.4, 95.6), (94.5, 96.4)])
    assert [(b.label, b.level, b.waveform) for b in bs] == [("~FM_broadcast", V, "fm_broadcast"), ("FM_broadcast", C, "fm_broadcast"),
                                                            ("FM_broadcast", C, "hd_radio_fm"), ("FM_broadcast", C, "hd_radio_fm")]
    cs = [("nr_fr1_dl", 1930.5, 1945.7, C), ("lte_downlink", 1970.75, 1984.25, C)]
    bs, _ = inherited(library, "cell_1900_dl", (C, "nr_fr1_dl", "cellular_downlink_1900"), cs, [(1971.0, 1972.0), (1931.0, 1932.0), (1930.0, 1985.0)])
    assert [(b.level, b.waveform) for b in bs] == [(C, "lte_downlink"), (C, "nr_fr1_dl"), (C, "nr_fr1_dl")]
    assert bs[2].also == [("lte_downlink", C)] and not bs[0].also              # the box over both names the other one
    # a track the ladder verified is never raised by a confirmed carrier in it; the waveform is the carrier's all the same
    bs, _ = inherited(library, "cell_1900_dl", (V, "lte_downlink", "~cellular_downlink_1900"), cs, [(1931.0, 1932.0)], label_source="")
    assert [(b.label, b.level, b.waveform) for b in bs] == [("~cellular_downlink_1900", V, "nr_fr1_dl")]


def test_a_box_over_two_carriers_takes_the_better_one_it_holds(library):
    """A whole carrier counts, even where it fills less than half of the box; a slice of a neighbour at the box's edge does not. Both together must fill the larger part of it."""
    cs = [("lte_downlink", 2145.5, 2154.5, C), ("lte_downlink", 2155.5, 2164.5, V)]
    bs, _ = inherited(library, "cell_aws_dl", (C, "lte_downlink", "cellular_downlink_AWS"), cs, [(2146.0, 2164.0), (2151.1, 2168.4), (2142.0, 2168.0), (2140.0, 2180.0)])
    assert [b.level for b in bs] == [C, V, C, Level.DETECTED]
    cs = [("hd_radio_fm", 95.3, 95.7, C), ("fm_broadcast", 96.17, 96.43, V), ("fm_broadcast", 96.57, 96.83, V)]
    bs, _ = inherited(library, "fm_broadcast", (C, "hd_radio_fm", "FM_broadcast"), cs, [(95.02, 96.88)])
    assert (bs[0].level, bs[0].waveform, bs[0].also) == (C, "hd_radio_fm", [("fm_broadcast", V)])


def test_a_track_labelled_from_its_carriers_has_their_joint_level_and_each_box_its_own(library):
    """3800 to 4000 MHz: the carrier at 3800 to 3840 MHz is confirmed and holds less than half of the track's power, the track is verified."""
    cs = [("nr_fr1_dl", 3800.0, 3839.7, C), ("nr_fr1_dl", 3839.7, 3901.0, V, em.HOW_AVERAGED)]
    bs, n = inherited(library, "cell_cband_tdd", (V, "nr_fr1_dl", "~cellular_TDD_C-band"), cs, [(3800.0, 3921.0), (3840.0, 3920.0), (3830.0, 3900.0)], col=195e3)
    assert n == 1 and [(b.label, b.level) for b in bs] == [("cellular_TDD_C-band", C)] + [("~cellular_TDD_C-band", V)] * 2
    assert bs[0].confidence == 0.99 and "here the nr_fr1_dl carrier at 3819.8500 MHz, confirmed" in bs[0].evidence


def test_narrow_carriers_that_fill_a_box_together_keep_its_label(library):
    """Four television channels: they hold 0.6 of a 40 MHz box and name it, 0.36 of a 66 MHz one and do not."""
    cs = [("atsc_tv", 500.0 + 6 * k, 506.0 + 6 * k, V) for k in range(4)]
    bs, n = inherited(library, "atsc_tv_uhf", (V, "atsc_tv", "~ATSC_TV"), cs, [(492.0, 532.0), (490.0, 556.0)], col=480e3)
    assert n == 1 and bs[0].level == V and bs[0].waveform == "atsc_tv" and bs[1].label == "signal"


def test_a_box_that_holds_a_station_lists_it(library):
    """The last rule of file mode (phase 19N): a 149 MHz box is not ATSC and a 9.6 MHz one not P25, whoever said so; what fills the larger part of a box names it, a narrow channel as wide as
    the detector draws it; packets and boxes without a placed emitter are not asked."""
    from nacw.pipeline.boxes import BoxLabel
    ids = {x["id"]: x for x in library["entries"]}
    es = [em.Emitter("atsc_tv", ids["atsc_tv_uhf"], f, f - 3e6, f + 3e6, V, 0.9, -9.0, 0.0, "search") for f in (587e6, 593e6)]
    es += [em.Emitter("p25_phase1_lsm", ids["lmr_800_trunked"], 853.1e6, 853.1e6 - 6e3, 853.1e6 + 6e3, C, 1.0, -50.0, 80.0, "search")]

    def box(lo, hi, w, entry, how, lv=V):
        return BoxLabel(Region("c", lo * 1e6, hi * 1e6, 0.0, 0.02, 0, 50e6, 600e6, 48.8e3, 5e-5, 0.02), 0, 0, "x", lv, 0.9, w, entry, how)
    bs = {0: [box(500, 649, "atsc_tv", "atsc_tv_uhf", "always-on track"), box(500, 649, "", "atsc_tv_uhf", "track estimate", Level.CANDIDATE), box(850, 859.6, "p25_phase1_lsm", "lmr_800_trunked", "own events", C),
              box(585, 596, "atsc_tv", "atsc_tv_uhf", "always-on track"), box(852.8, 853.5, "p25_phase1_lsm", "lmr_800_trunked", "own events", C),
              box(500, 560, "atsc_tv", "atsc_tv_uhf", "always-on track"), box(850, 859.6, "bluetooth_classic", "lmr_800_trunked", "own events", C)]}
    assert em.not_filled(bs, es) == 3
    assert [(b.level > Level.DETECTED, b.how == "contains", b.contains) for b in bs[0][:3]] == [(False, True, [("atsc_tv", V, 2)])] * 2 + [(False, True, [("p25_phase1_lsm", C, 1)])]
    assert all(b.level > Level.DETECTED for b in bs[0][3:])
    assert em.cover_share([(463.9e6, 463.92e6)], 463.7e6, 464.18e6, 480e3) > 0.9 and em.cover_share([(463.9e6, 463.92e6)], 462.24e6, 465.12e6, 480e3) < 0.2


def test_a_channel_the_ladder_settled_keeps_its_boxes(library):
    cs = [("p25_phase1", 851.38, 851.3925, V)]
    bs, n = inherited(library, "lmr_800_trunked", (C, "p25_phase1", "LMR_800MHz_trunked"), cs, [(851.3, 851.45)], label_source="")
    assert n == 0 and bs[0].level == C


def test_nr_carriers_end_at_the_guard_between_them(library):
    """C-band at 200 MSps: carriers that send now and then never stand 6 dB above the noise in the average, so each reached 50 MHz to both sides of its
    block, over its neighbours. They meet where the power changes least from frame to frame."""
    from types import SimpleNamespace
    fc, rate, n = 3800e6, 200e6, 1 << 21
    rng = np.random.default_rng(4)
    f = np.fft.fftfreq(em.PSD_N, 1 / rate) + fc
    on = {(3701e6, 3799e6): 0.5, (3801e6, 3839e6): 0.5, (3841e6, 3899e6): 0.35}

    class Cap:
        def __init__(self):
            self.rate, self.fc, self.n = rate, fc, n * em.PSD_FRAMES

        def read(self, a, k):
            X = rng.standard_normal(k) + 1j * rng.standard_normal(k)
            for (lo, hi), p in on.items():
                X[(f > lo) & (f < hi)] *= math.sqrt(1 + 3 * p * rng.random())
            return np.fft.ifft(X).astype(np.complex64)
    sp = em.Spectrum(Cap())
    e = next(x for x in library["entries"] if x["id"] == "cell_cband_tdd")
    cells = [em.Emitter("nr_fr1_dl", e, c, 0.0, 0.0, C, 1.0, -50.0, 80.0, "search", v=SimpleNamespace(measurements={"scs_hz": 30e3})) for c in (3709.92e6, 3809.28e6, 3851.04e6, 3851.04e6)]
    for x in cells:
        x.f_lo, x.f_hi = sp.extent(x.fc, 3.6e6, 50e6)
    assert cells[1].f_hi - cells[1].f_lo > 90e6                                  # the spectrum alone
    em._nr_apart(cells, sp)
    got = [(x.f_lo / 1e6, x.f_hi / 1e6) for x in cells]
    assert got[0][1] == pytest.approx(3800, abs=0.6) and got[1][0] == pytest.approx(3800, abs=0.6) and got[1][1] == got[2][0] == pytest.approx(3840, abs=0.6)
    assert got[0][0] == pytest.approx(3700, abs=1.1) and got[2] == got[3] and got[2][1] == pytest.approx(3900, abs=1.1)


def test_the_sidebands_of_a_station_are_the_station(library):
    """HD Radio beside an FM station of the same centre is one emission with it: a box on a sideband keeps the station's label and variant."""
    cs = [("fm_broadcast", 95.37, 95.63, C), ("hd_radio_fm", 95.3, 95.7, V), ("fm_broadcast", 96.17, 96.43, V), ("hd_radio_fm", 96.1, 96.5, C)]
    bs, n = inherited(library, "fm_broadcast", (C, "fm_broadcast", "FM_broadcast/stereo"), cs, [(95.63, 95.7), (95.4, 95.5), (96.42, 96.5)], col=24e3)
    assert [(b.label, b.level, b.waveform) for b in bs] == [("FM_broadcast/stereo", C, "fm_broadcast")] * 2 + [("FM_broadcast", C, "hd_radio_fm")] and n == 1


def test_of_two_close_finds_the_higher_level_stays():
    """same_within_hz (the audit's question 5): a confirmed carrier beside a verified one with the better bound."""
    def find(fc, level, lp):
        return em.Emitter("iridium", {}, fc, fc - 15e3, fc + 15e3, level, 0.9, lp, 30.0, "search")
    a, b, c = find(1625.20e6, Level.VERIFIED, -40.0), find(1625.22e6, Level.CONFIRMED, -12.0), find(1625.24e6, Level.CONFIRMED, -15.0)
    assert em._apart([a, b], 25.2e3) == [b] and em._apart([b, a], 25.2e3) == [b]
    assert em._apart([a, b, c], 25.2e3) == [c, a]                  # of one level the better bound; what is far enough from it stays
    assert em._apart([a, b, c], 0.0) == [a, b, c]
