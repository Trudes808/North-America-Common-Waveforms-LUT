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
    on = [(855.6e6, 893.5e6), (869.0e6, 883.6e6), (870.1e6, 870.3e6), (883.4e6, 883.7e6)]
    off = [(851.2e6, 851.6e6), (858.0e6, 858.3e6), (860.0e6, 868.9e6), (886.0e6, 886.4e6)]
    bs = {0: [box(*b) for b in on + off]}
    assert em.keep_inside(bs, [row], [nr], library) == len(off)
    assert [b.level for b in bs[0]] == [Level.CONFIRMED] * len(on) + [Level.DETECTED] * len(off) and all(b.label == "signal" for b in bs[0][len(on):])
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
