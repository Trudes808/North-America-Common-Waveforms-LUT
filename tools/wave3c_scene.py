"""A synthetic wide look with the land-mobile and ISM 900 waveforms side by side, from their test transmitters (wave 3C).

    python -m tools.wave3c_scene --out <folder> [--rate 100e6] [--fc 897e6] [--seconds 0.6] [--snr 18]
    nacw classify --quick <folder> --attempt-decode --no-write --report-dir <report>
    python -m tools.plot_spectrograms <folder> --report <report> --box-levels --montage <figure.jpg>

Every emission is one test transmitter's (nacw/synth/waveforms) for the length of the look, moved to its channel by its spectrum, at --snr dB (within 4 dB, drawn) over the noise in its own channel as its
transmitter defines it. The detector's boxes are the truth in the detector's geometry (synth.scenes.truth_annotations): at 100 MSps a column is 98 kHz wide, so neighbouring channels
share a box, as on a real look. The truth is written beside the recording (<stem>.truth.json).
"""
from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path

import numpy as np
import scipy.fft as sf

from nacw.core import registry
from nacw.synth import scenes
from nacw.synth.waveforms._base import on_power

# (waveform, channel (Hz), transmitter's mode or None)
SCENE = [("p25_phase1", 851.3875e6, None), ("p25_phase1", 851.6125e6, None), ("p25_phase2_tdma_outbound", 852.2125e6, None), ("p25_phase2_tdma_outbound", 852.4625e6, None),
         ("nxdn", 854.0375e6, "9600"), ("nxdn", 854.6625e6, "4800"), ("dmr", 856.1125e6, None), ("nxdn", 858.7125e6, "4800"), ("p25_phase2_tdma_outbound", 860.9875e6, None),
         ("p25_phase1", 863.0125e6, None), ("nxdn", 866.3625e6, "9600"),
         ("wisun_sun_fsk_900", 903.0e6, "50k"), ("wisun_sun_fsk_900", 905.8e6, "150k"), ("zwave_908", 908.41e6, "R1+R2"), ("itron_ert", 912.6e6, None),
         ("wisun_sun_fsk_900", 913.6e6, "300k"), ("zwave_908", 916.0e6, "R3"), ("wisun_sun_fsk_900", 921.4e6, "100k"), ("lora_us915", 923.3e6, None), ("wisun_sun_fsk_900", 926.2e6, "200k")]


def clean(w: str, mode: str | None, seconds: float, rng) -> tuple[np.ndarray, float, float]:
    """(`seconds` of the transmitter's frames, its rate, its SNR bandwidth)."""
    sy = copy.copy(registry.synth(w))
    if mode is not None:
        sy.mode = mode
    want, parts, n = int(round(seconds * sy.fs)), [], 0
    if hasattr(sy, "mode") or w in ("p25_phase2_tdma_outbound", "atsc_tv", "atsc3_tv"):      # one station for all of it, not one after the other
        sy.duration_s = seconds
    if hasattr(sy, "draw_mode"):
        sy.draw_mode(rng)
    while n < want:
        x = np.asarray(sy.frames(rng)[0], dtype=np.complex64)
        parts.append(x)
        n += len(x)
    return np.concatenate(parts)[:want], float(sy.fs), float(sy.bw_hz)


def occupied(Y: np.ndarray, seconds: float) -> tuple[float, float]:
    """(low, high) edge of the band that holds 99 % of a clean signal's power, from its spectrum (Hz)."""
    p = np.cumsum(np.fft.fftshift(np.abs(Y) ** 2))
    k = np.searchsorted(p, [0.005 * p[-1], 0.995 * p[-1]]) - len(Y) // 2
    return float(k[0]) / seconds, float(k[1]) / seconds


def build(out: Path, rate: float, fc: float, seconds: float, snr: float, seed: int = 1, scene=SCENE, name: str = "wave3c_scene") -> Path:
    rng = np.random.default_rng(seed)
    N = int(round(rate * seconds))
    X = np.zeros(N, dtype=np.complex64)
    anns, truth = [], []
    for w, f, mode in scene:
        x, fs, bw = clean(w, mode, seconds, rng)
        db = snr + float(rng.uniform(-4, 4))
        Y = sf.fft(x) * (N / len(x) * math.sqrt(10 ** (db / 10) * bw / rate / on_power(x)))
        k = (np.fft.fftfreq(len(x), 1 / len(x)).astype(np.int64) + int(round((f - fc) * seconds))) % N
        X[k] += Y.astype(np.complex64)
        edge = np.flatnonzero(np.diff(np.concatenate([[0], (np.abs(x) > 0).astype(np.int8), [0]])))
        keyed: list[list[int]] = []
        for i, j in zip(edge[::2], edge[1::2]):              # the chips of an on-off keyed packet are one burst
            if keyed and i - keyed[-1][1] < 0.3e-3 * fs:
                keyed[-1][1] = j
            else:
                keyed.append([i, j])
        on = [(i / fs, (j - i) / fs) for i, j in keyed]
        always = sum(d for _, d in on) > 0.95 * seconds
        lo, hi = occupied(Y, seconds)
        anns += scenes.truth_annotations(rate, fc, f + lo, f + hi, seconds, None if always else on)
        truth.append({"waveform": w, "f_hz": f, "mode": mode, "snr_db": round(db, 1), "bw_hz": bw, "bursts": 0 if always else len(on)})
    x = sf.ifft(X, workers=4, overwrite_x=True).astype(np.complex64)
    del X
    for a in range(0, N, 1 << 24):
        m = min(1 << 24, N - a)
        x[a: a + m] += (rng.standard_normal(m, dtype=np.float32) + 1j * rng.standard_normal(m, dtype=np.float32)) * np.float32(math.sqrt(0.5))
    out.mkdir(parents=True, exist_ok=True)
    stem = out / f"{name}_{(fc - rate / 2) / 1e6:g}-{(fc + rate / 2) / 1e6:g}MHz"
    scenes.write_sigmf(x, rate, fc, stem, anns, {"argus:synthetic_entry": name})
    Path(str(stem) + ".truth.json").write_text(json.dumps(truth, indent=1))
    return stem


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rate", type=float, default=100e6)
    ap.add_argument("--fc", type=float, default=897e6)
    ap.add_argument("--seconds", type=float, default=0.6)
    ap.add_argument("--snr", type=float, default=18.0)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    print(build(Path(a.out), a.rate, a.fc, a.seconds, a.snr, a.seed))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
