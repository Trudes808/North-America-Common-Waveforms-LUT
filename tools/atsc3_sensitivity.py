"""How weak an ATSC 3.0 station may be: stations of the test transmitter side by side in one wide ci16-like recording, cut by the pipeline's channelizer, both stages.

    python -m tools.atsc3_sensitivity --rate 50e6 --snr -22 -20 -18 ... [--trials 40] [--paths 1|2] [--preamble 55] [--seconds 0.6] [--frame 0.118]

SNR: the station's mean power over the noise in 5.83 MHz, noise white over the whole input. --paths 2 adds a second path 3 dB down, 10 us later, at a random phase (the station's power then
counts both). One line a level: trials verified by the bootstrap in the whole cut and in its first 0.13 s, by the body alone in the 0.1 s behind a bootstrap
and in the 0.4 s from there, L1-Basic confirmed over the whole cut, and frames whose L1-Basic passes alone.
"""
from __future__ import annotations

import argparse
import math

import numpy as np
import scipy.fft as sf

from nacw.core.atsc3 import body
from nacw.core.backend import default_xp
from nacw.core.channelizer import Channelizer
from nacw.stage2_verify.base import VERIFY_MAX_LOG10_PFA
from nacw.stage2_verify.waveforms.atsc3_tv import VERIFIER as V
from nacw.stage3_demod.waveforms.atsc3_tv import DEMODULATOR as D
from nacw.synth.waveforms import atsc3_tv as tx


def level(rate, snr, trials, paths, preamble, seconds, frame_s, seed):
    rng = np.random.default_rng([seed, int(round(10 * (snr + 100))), int(rate)])
    per = int(0.8 * rate / 6e6)
    N = int(round(rate * seconds))
    count = {"boot": 0, "boot_short": 0, "body": 0, "body_long": 0, "confirmed": 0, "frames": 0, "frames_ok": 0, "bodies": 0, "bodies_long": 0}
    done = 0
    xp = default_xp()
    while done < trials:
        k = min(per, trials - done)
        off = (np.arange(k) - 0.5 * (k - 1)) * 6e6 + 1.3e6                        # nothing at the tuned frequency's own bin
        X = np.zeros(N, dtype=np.complex64)
        stations = []
        for f in off:
            st = tx.Station(rng, frame_s, preamble=preamble)
            sy = tx.Atsc3TvSynth()
            sy.duration_s = seconds
            x, truth = sy.frames(rng, echoes=[] if paths == 1 else [(10.0, complex(0.708 * np.exp(2j * np.pi * rng.random())))], station=st)
            x = x * np.exp(2j * np.pi * float(rng.uniform(-1e3, 1e3)) * np.arange(len(x)) / tx.FS)
            Y = sf.fft(x) * (N / len(x) * math.sqrt(10 ** (snr / 10) * 5.83e6 / rate / float(np.mean(np.abs(x) ** 2))))
            X[(np.fft.fftfreq(len(x), 1 / len(x)).astype(np.int64) + int(round(f * seconds))) % N] += Y.astype(np.complex64)
            stations.append((st, truth))
        w = sf.ifft(X, workers=4, overwrite_x=True).astype(np.complex64)
        for a in range(0, N, 1 << 24):
            m = min(1 << 24, N - a)
            w[a: a + m] += (rng.standard_normal(m, dtype=np.float32) + 1j * rng.standard_normal(m, dtype=np.float32)) * np.float32(math.sqrt(0.5))
        ch = Channelizer.from_array(w, rate, 575e6, xp=xp, max_samples=N)
        for (st, truth), (y, fs, _), f in zip(stations, ch.extract_many([(575e6 + f, V.bandwidth_hz, V.oversample) for f in off]), off):
            fc = 575e6 + f
            v = V.verify_iq(y, fs, fc)
            v.handoff.update(fc_hz=fc, fs_hz=fs)
            count["boot"] += v.verified and v.measurements["path"] == "bootstrap"
            s = V.verify_iq(y[: int(0.13 * fs)], fs, fc)
            count["boot_short"] += s.verified and s.measurements["path"] == "bootstrap"
            d = D.demod_iq(y, fs, fc, v)
            count["confirmed"] += d.ok and d.integrity_bits >= 24 and tx.SYNTH.check(truth, d)
            count["frames"] += d.fields.get("frames", 0)
            count["frames_ok"] += d.fields.get("l1_basic_frames", 0) or 0
            T = st.samples / tx.FS
            a = truth["first_bootstrap_s"] + 0.0025
            if T > 0.105:
                q = body.search(y[None, int(a * fs): int((a + 0.1) * fs)], fs)[0]
                count["bodies"] += 1
                count["body"] += q["log10_p"] <= VERIFY_MAX_LOG10_PFA
                q = body.search(y[None, int(a * fs): int((a + 0.4) * fs)], fs)[0]
                count["bodies_long"] += 1
                count["body_long"] += q["log10_p"] <= VERIFY_MAX_LOG10_PFA
        done += k
        del ch, w, X
    return count


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rate", type=float, default=50e6)
    ap.add_argument("--snr", type=float, nargs="+", default=[-22, -20, -18, -16, -14, -12, -10, -8, -6])
    ap.add_argument("--trials", type=int, default=40)
    ap.add_argument("--paths", type=int, default=1)
    ap.add_argument("--preamble", type=int, default=55)
    ap.add_argument("--seconds", type=float, default=0.6)
    ap.add_argument("--frame", type=float, default=0.118)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    print(f"rate {a.rate / 1e6:g} MSps, {a.paths} path(s), preamble {a.preamble}, {a.seconds} s, frames of {a.frame * 1e3:g} ms, {a.trials} trials, engine {default_xp().__name__}", flush=True)
    for s in a.snr:
        c = level(a.rate, s, a.trials, a.paths, a.preamble, a.seconds, a.frame, a.seed)
        print(f"{s:6.1f} dB  bootstrap {c['boot']:3d} (0.13 s: {c['boot_short']:3d})  body 0.1 s {c['body']:3d}, 0.4 s {c['body_long']:3d} of {c['bodies']:3d}  confirmed {c['confirmed']:3d}  "
              f"frames alone {c['frames_ok']:4d} of {c['frames']:4d}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
