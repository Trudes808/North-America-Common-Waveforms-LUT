"""A synthetic look of 902-928 MHz: a Gridstream network that hops (one frame a channel), the other waveforms the library reads there and a comb of steady lines 1 MHz apart.

    python -m tools.wave3g_scene --out <dir> [--rate 50e6] [--fc 917e6] [--seconds 0.4] [--snr 20]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from nacw.synth.waveforms import landis_gyr_gridstream_900 as gs

from . import wave3c_scene

HOPS = (904.3e6, 910.0e6, 914.9e6, 919.2e6, 925.4e6)
SCENE = [("wisun_sun_fsk_900", 903.0e6, "50k"), ("zwave_908", 908.41e6, "R2"), ("itron_ert", 912.6e6, None), ("zwave_908", 916.0e6, "R3"), ("lora_us915", 923.3e6, None),
         ("uhf_rfid_gen2_reader_900", 921.25e6, "PR")]
BEACON = ("ism900_fhss_beacon_a", 918065912.109375, None)          # the centre of its transmitter: its hops lie on a grid of their own
COMB_HZ, COMB_OFFSET = 1.0e6, 0.27e6


def hop_frames(rng, network: int = 0x3C5A) -> list[str]:
    return [gs.frame_text("addressed", network, rng, 40) for _ in HOPS]


def build(out: Path, rate: float = 50e6, fc: float = 917e6, seconds: float = 0.4, snr: float = 20.0, seed: int = 1, scene=SCENE, comb_db: float = 12.0) -> Path:
    """The scene of wave 3C's builder, then the hops and the lines added to the recording. `snr`: of the hops in 50 kHz; `comb_db`: a line over the noise in 1 kHz."""
    stem = wave3c_scene.build(out, rate, fc, seconds, snr, seed, scene=scene, name="wave3g_scene")
    p = Path(str(stem) + ".sigmf-data")
    import json
    dt = json.loads(Path(str(stem) + ".sigmf-meta").read_text())["global"]["core:datatype"]
    kind = np.int16 if "i16" in dt else np.float32
    x = np.memmap(p, dtype=kind, mode="r+").reshape(-1, 2)
    q = x[: 1 << 20].astype(np.float64)                             # the noise's own power in the file's units, from its spectrum's median
    n0 = float(np.median(np.abs(np.fft.fft(q[:, 0] + 1j * q[:, 1])) ** 2)) / len(q) / np.log(2) / rate      # per Hz
    rng = np.random.default_rng(seed + 100)

    def add(at: int, w: np.ndarray) -> None:
        v = x[at: at + len(w)].astype(np.float32)
        v[:, 0] += w.real
        v[:, 1] += w.imag
        x[at: at + len(w)] = np.clip(np.rint(v), -32768, 32767).astype(np.int16) if kind is np.int16 else v
    for i, (f, text) in enumerate(zip(HOPS, hop_frames(rng))):
        a = np.array([1.0 if c == "1" else -1.0 for c in text])
        r = 19200.0
        n = int(len(a) * rate / r)
        ph = np.concatenate([[0.0], np.cumsum(a)])
        t = np.arange(n) / rate
        add(int((0.02 + 0.07 * i) * rate), np.sqrt(n0 * 50e3 * 10 ** (snr / 10)) * np.exp(1j * np.pi * np.interp(t * r, np.arange(len(ph)), ph) + 2j * np.pi * (f - fc) * t))
    lines = np.arange(np.ceil((902e6 - COMB_OFFSET) / COMB_HZ), (928e6 - COMB_OFFSET) / COMB_HZ) * COMB_HZ + COMB_OFFSET
    amp = np.sqrt(n0 * 1e3 * 10 ** (comb_db / 10))
    for at in range(0, len(x), 1 << 21):
        t = np.arange(at, min(at + (1 << 21), len(x))) / rate
        add(at, amp * sum(np.exp(2j * np.pi * ((f - fc) * t + 0.37 * k)) for k, f in enumerate(lines)))
    x.flush()
    return stem


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    for k, v in (("rate", 50e6), ("fc", 917e6), ("seconds", 0.4), ("snr", 20.0)):
        ap.add_argument(f"--{k}", type=float, default=v)
    ap.add_argument("--beacon", action="store_true", help="add the FHSS beacon (it hops over 19 MHz)")
    a = ap.parse_args()
    print(build(Path(a.out), a.rate, a.fc, a.seconds, a.snr, scene=SCENE + ([BEACON] if a.beacon else [])))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
