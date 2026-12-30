"""How much signal glonass_l1of and galileo_e1_os need: one satellite of the test transmitter in white noise, the verifier's own search (every cell paid for), found / trials for each length and C/N0,
and for long pieces how many also read a string or page with a check that agrees.

    CUDA_VISIBLE_DEVICES= python -m tools.gnss_sensitivity glonass 0.1 6 32 34 36"""
import sys

import numpy as np

from nacw.core.dsp import ca_code as ca
from nacw.core.dsp import galileo_code as ga
from nacw.core.dsp import glonass_code as gl
from nacw.stage2_verify.waveforms import galileo_e1_os, glonass_l1of
from nacw.synth.waveforms import galileo_e1_os as txe
from nacw.synth.waveforms import glonass_l1of as txr
from nacw.synth.waveforms._base import noise_only

which, seconds, trials = sys.argv[1], float(sys.argv[2]), int(sys.argv[3])
fs = 9e6 if which == "glonass" else 4.8e6
for cn0 in map(float, sys.argv[4:]):
    found = right = passed = read = 0
    for t in range(trials):
        rng = np.random.default_rng(1000 * int(cn0) + t)
        sat = int(rng.integers(-7, 7) if which == "glonass" else rng.integers(1, 37))
        x, _ = (txr if which == "glonass" else txe).sky(rng, fs, seconds + 0.001, (sat,), levels_db=(0,))
        x = (np.sqrt(10 ** (cn0 / 10) / fs) * x + noise_only(len(x), rng)).astype(np.complex64)
        s = (glonass_l1of.search(x, fs, txr.CENTRE_HZ) if which == "glonass" else galileo_e1_os.search(x, fs))["found"]
        got = [k.get("channel", k.get("svid")) for k in s]
        found += bool(got)
        right += got == [sat]
        if got == [sat] and seconds > 2.2:
            if which == "glonass":
                z, _, _ = ca.prompts(x, fs, 0, s[0]["doppler_hz"], s[0]["phase"], seconds, fam=gl.FAMILY, cut=gl.cutter(sat, txr.CENTRE_HZ))
                rows = gl.strings_of(ca.bits_of(z, gl.ELEMENT_MS)[0])["strings"]
            else:
                rows = ga.pages_of(ga.follow(x, fs, sat, s[0]["doppler_hz"], s[0]["phase"], seconds)["symbols"])["pages"]
            read, passed = read + len(rows), passed + sum(ok for _, ok, _ in rows)
    print(f"{which} {seconds:g} s, {cn0:g} dB-Hz: found {found}/{trials}, that one alone {right}, checks that agree {passed}/{read}", flush=True)
