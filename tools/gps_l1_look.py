"""Civil GPS / SBAS satellites under one recording: cuts 2.1 MHz about 1575.42 MHz, runs both stages of gps_l1_ca on it, prints satellites, Doppler, C/N0 and counts of words.

    python tools/gps_l1_look.py <recording>.sigmf-meta [...] [--control 4e6] [--deep 1000] [--inject 29 31 33 35]

--control: the same search on a cut of the same width that many Hz above L1, where no C/A signal is centred: it must find nothing. --inject: one satellite of the test transmitter at each of
these C/N0 (dB-Hz, against the cut's own noise) is added to the cut in memory: is it found? That tells "not there" from "too weak".

The recording is mapped and read in pieces; nothing else of it is analysed, nothing is written, and no navigation word or field is printed (none is returned)."""
from __future__ import annotations

import argparse
import gc
import json
import math
import resource
import time
from pathlib import Path

import numpy as np

from nacw.core.backend import to_host
from nacw.core.blas import blas_threads
from nacw.core.capture import CaptureIQ
from nacw.core.channelizer import HOP
from nacw.core.dsp.ca_code import L1_HZ
from nacw.core.types import StageRow
from nacw.pipeline.confidence import ladder
from nacw.stage2_verify.waveforms import gps_l1_ca as s2
from nacw.stage3_demod.waveforms.gps_l1_ca import DEMODULATOR as DEM
from nacw.synth.waveforms import gps_l1_ca as tx

VER = s2.VERIFIER
PIECE = 32                            # steps of the channelizer (33 million samples) cut from one mapping


def look(y, fs: float, fc: float) -> str:
    t = time.time()
    v = VER.run_rows([y[: int(VER.search_s * fs)]], fs, [StageRow(None, fc, 0.0, 0)])[0]
    v.handoff.update(fc_hz=fc, fs_hz=fs)
    d = DEM.run_rows([y], fs, [StageRow(None, fc, 0.0, 0, ver=v)])[0] if v.verified else None
    m = v.measurements
    what = "; ".join(f"PRN {p} {c} dB-Hz {f:+d} Hz" for p, c, f in zip(m.get("prns", []) + m.get("sbas_prns", []), m.get("cn0_dbhz", []), m.get("doppler_hz", [])))
    return f"{ladder(0.0, v, d)[0].name.lower() if v.verified else 'nothing'}, log10 Pfa {v.log10_pfa:.1f}, {what or v.evidence}" + (f"; {d.evidence}" if d is not None else "") + f"  ({time.time() - t:.1f} s)"


def injected(y, fs: float, cn0: float, seed: int) -> str:
    """One satellite of the transmitter at cn0 against the power density of this cut's middle 1.6 MHz (its median bin)."""
    rng = np.random.default_rng(seed)
    n = min(len(y), int(0.1002 * fs))
    P = np.abs(np.fft.fft(y[:n])) ** 2 / n
    n0 = float(np.median(P[np.abs(np.fft.fftfreq(n, 1 / fs)) < 0.8e6])) / math.log(2) / fs
    prn = int(rng.integers(1, 33))
    x, tr = tx.sky(rng, fs, n / fs, [prn], levels_db=[0.0])
    s = s2.search((y[:n] + x[:n] * math.sqrt(n0 * 10 ** (cn0 / 10))).astype(np.complex64), fs, looks_ms=(100,))
    hit = [k for k in s["found"] if k["prn"] == prn and abs(k["doppler_hz"] - tr["doppler_hz"][0]) <= 100]
    return f"{cn0:g}: {'found' if hit else 'missed'}" + (f" (10^{hit[0]['log10_pfa']:.0f})" if hit else "") + (f" and {len(s['found']) - len(hit)} other" if len(s["found"]) > len(hit) else "")


def cut(path: Path, dtype: str, rate: float, fc: float, f: float, seconds: float):
    """The band about f over `seconds`, PIECE channelizer steps at a time, each from a mapping of its own that is dropped after it: the pages of a long recording never add up."""
    n, out, fs = int(seconds * rate), [], 0.0
    for a in range(0, n, PIECE * HOP):
        src = CaptureIQ(path, dtype, rate, fc, max_samples=n)
        y, fs, _ = src.channelizer(np).extract_many([(f, VER.bandwidth_hz, VER.oversample, (a + 0.5) / rate, (min(a + PIECE * HOP, n) + 0.5) / rate)])[0]
        out.append(np.array(to_host(y)))
        del src, y
        gc.collect()
    return np.concatenate(out), fs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("meta", nargs="+", type=Path)
    ap.add_argument("--control", type=float)
    ap.add_argument("--deep", type=int, help="also search this many ms in one look (1000), more than the verifier does")
    ap.add_argument("--inject", type=float, nargs="*", default=[])
    a = ap.parse_args()
    for i, p in enumerate(a.meta):
        m = json.loads(p.read_text())
        rate, fc = float(m["global"]["core:sample_rate"]), float(m["captures"][0]["core:frequency"])
        if max(abs(L1_HZ - fc), abs(L1_HZ + (a.control or 0.0) - fc)) + 0.5 * VER.bandwidth_hz > 0.5 * rate:
            print(f"file {i + 1}: {rate / 1e6:g} MSps at {fc / 1e6:g} MHz does not hold the cuts asked for: not opened", flush=True)
            continue
        data, dtype = p.with_name(p.name.replace(".sigmf-meta", ".sigmf-data")), m["global"]["core:datatype"]
        T = CaptureIQ(data, dtype, rate, fc).n_total / rate
        print(f"file {i + 1}: {rate / 1e6:g} MSps at {fc / 1e6:g} MHz, {T:.3f} s", flush=True)
        with blas_threads(1):
            for name, f in [("L1", L1_HZ)] + ([("control", L1_HZ + a.control)] if a.control else []):
                t = time.time()
                y, fs = cut(data, dtype, rate, fc, f, min(T, 12.0))
                print(f"  {name} {f / 1e6:.2f} MHz, cut {time.time() - t:.1f} s: {look(y, fs, f)}", flush=True)
                if a.deep:
                    s = s2.search(y, fs, looks_ms=(a.deep,))
                    print(f"  one look of {s['ms']} ms: log10 Pfa {s['best']:.1f}, " + ("; ".join(f"PRN {k['prn']} {k['cn0_dbhz']:.1f} dB-Hz {k['doppler_hz']:+.0f} Hz 10^{k['log10_pfa']:.1f}" for k in s["found"]) or "nothing"), flush=True)
                if name == "L1" and a.inject:
                    print("  added in memory, dB-Hz: " + ", ".join(injected(y, fs, c, 100 * i + k) for k, c in enumerate(a.inject)), flush=True)
        print(f"  peak memory {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss >> 10} MB", flush=True)


if __name__ == "__main__":
    main()
