"""Small synthetic looks with the wave-3E waveforms among others (tools/wave3e_scene.py) through file mode: each reaches its level at its own channel, the label names the modulation, and
nothing verifies as another.

What is asserted was set down for quick mode (`nacw classify --quick`), which is what runs here.
"""
from __future__ import annotations

import csv

from tools import wave3c_scene

LEVEL = {"candidate": 1, "verified": 2, "confirmed": 3}


def test_scene_reaches_its_levels(tmp_path):
    from nacw.cli import main
    vhf = [("aprs_ax25_1200", 144.39e6, None), ("dstar", 145.67e6, None), ("ysf_c4fm", 146.94e6, None), ("mdc1200", 152.3e6, None), ("lmr_analog_nbfm", 154.265e6, None), ("ais", 161.975e6, None)]
    lmr = [("p25_phase1_lsm", 851.3875e6, None), ("p25_phase1", 852.0125e6, None), ("dmr", 857.4375e6, None), ("lmr_analog_nbfm", 859.9625e6, None)]
    name = {"p25_phase1_lsm": "/P25 phase 1 LSM", "p25_phase1": "/P25 phase 1 C4FM", "lmr_analog_nbfm": "/analog_FM", "mdc1200": "/MDC1200", "aprs_ax25_1200": "/APRS", "dstar": "/D-STAR", "ysf_c4fm": "/System Fusion"}
    for fc, scene in ((168e6, vhf), (842e6, lmr)):
        d = tmp_path / f"{fc / 1e6:.0f}"
        wave3c_scene.build(d / "x", 50e6, fc, 1.0, 22.0, scene=scene, name="wave3e_scene")
        main(["classify", "--quick", str(d / "x"), "--no-write", "--report-dir", str(d / "r"), "--quiet", "--attempt-decode"])
        got = [(r["waveform"], float(r["fc_hz"]), LEVEL.get(r["level"], 0), r["estimate"]) for r in csv.DictReader(open(d / "r" / "lut_emitters.csv"))]
        got += [(r["waveform"], 0.5 * (float(r["f_lo_hz"]) + float(r["f_hi_hz"])), LEVEL.get(r["level"], 0), r["label"]) for r in csv.DictReader(open(d / "r" / "lut_boxes.csv"))]
        for w, f, _ in scene:
            here = [(k, s) for x, g, k, s in got if x == w and abs(g - f) < 0.2e6]
            assert max((k for k, _ in here), default=0) >= (2 if w == "lmr_analog_nbfm" else 3), (w, f, sorted(set(got)))
            assert w not in name or any(name[w] in s for _, s in here), (w, here)
        for x, g, k, _ in got:
            assert k < 2 or any((x == w or (x, w) == ("lmr_analog_nbfm", "mdc1200")) and abs(g - f) < 0.2e6 for w, f, _ in scene), (x, g, k)


def test_shared_cuts_change_nothing():
    """The channel search keeps what one waveform cut for the next (emitters._run `cuts`): the same emitters as with every cut made anew, and no second cut of a band."""
    import numpy as np

    from nacw.core import registry
    from nacw.core.capture import SnippetSource
    from nacw.pipeline import emitters as E
    cs, src = [], {}
    for k, w in enumerate(("p25_phase1", "dmr", "ysf_c4fm", "dstar")):
        c = registry.synth(w).case(np.random.default_rng(k), 20.0)
        f = 452e6 + 25e3 * k
        cs.append(f)
        src[f] = SnippetSource(c.iq, c.fs, f)
    n, real = [0], SnippetSource.extract

    def counted(self, *a, **k):
        n[0] += 1
        return real(self, *a, **k)
    SnippetSource.extract = counted
    try:
        got = {}
        for cuts in (None, {}):
            n[0] = 0
            found = [E._run(w, None, cs, {}, src, cuts) for w in ("p25_phase1", "dmr", "nxdn", "ysf_c4fm", "dstar", "lmr_analog_nbfm")]
            got[cuts is None] = ([(e.waveform, e.fc, e.level, e.log10_pfa, e.bits, e.evidence) for r in found for e in r], n[0])
    finally:
        SnippetSource.extract = real
    assert got[True][0] == got[False][0] and {e[0] for e in got[True][0]} == {"p25_phase1", "dmr", "ysf_c4fm", "dstar"}
    assert got[False][1] == 2 * len(cs) and got[True][1] >= 6 * len(cs)                 # two bands: 15 kHz x 3 and 25 kHz x 2
