"""Turn a very wide recording into the look a radio would have delivered at another centre and another real rate.

    python -m tools.derive_looks one --meta <recording>.sigmf-meta --fc 889e6 --rate 61.44e6 --out <dir> [--seconds 0.5]

A USRP makes every rate by digital down-conversion from its master clock: a frequency shift, a low-pass and an integer
decimation. This does the same to a recording (200 or 491.52 MSps): `derive()` shifts the requested centre to 0 Hz,
low-passes, and resamples by the exact rational ratio with an overlap-save FFT. The filter: gain 1 up to PASS x the output
rate (+- 0.40: the "usable 80 %" of the band), a raised-cosine fall to 0 at STOP x the output rate (+- 0.4975), so nothing
aliases; a radio's own half-band chain is flat a little further out and lets some alias into the outer few per cent. The
recording's own analogue roll-off, noise and spurs stay as recorded, and the receiver's DC spur stays at the recording's
centre, not at the derived look's: a real retuned capture would have its own spur at its own centre.

The output is an ordinary SigMF recording (ci16_le) with `nacw:derived_from` naming its source; tools/wideband_study.py
draws the looks, runs the detector on them and scores them.
"""
from __future__ import annotations

import argparse
import json
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np

from nacw.core.capture import CaptureIQ
from nacw.integrations.usrp_rates import achievable_rates, hz_tag

PASS, STOP = 0.40, 0.4975
SOURCE_USABLE = {491.52e6: 400e6}         # X410: a 400 MHz analogue band inside 491.52 MSps; others: 95 % of the rate
FULL_SCALE = 8000.0                        # rms counts x 8 of the ci16 output (a look peaks well inside 32767)


def rational(rate_out: float, rate_in: float) -> Fraction:
    """rate_out / rate_in as a fraction (both are master clock / integer: exact to 1 part in 1e9)."""
    fr = Fraction(rate_out / rate_in).limit_denominator(400000)
    if abs(float(fr) * rate_in / rate_out - 1) > 1e-9:
        raise ValueError(f"{rate_out} / {rate_in} is not a small rational ratio")
    return fr


def usable_span(rate: float, fc: float) -> tuple[float, float]:
    w = next((u for r, u in SOURCE_USABLE.items() if abs(r - rate) < 1.0), 0.95 * rate)
    return fc - 0.5 * w, fc + 0.5 * w


def real_rates(radio: str = "n320", lo: float = 50e6, hi: float | None = None) -> list[float]:
    """The rates the radio delivers at `lo` and above (nacw.integrations.usrp_rates)."""
    return [r for r in achievable_rates(radio, lo) if hi is None or r <= hi * (1 + 1e-9)]


def lowpass(f, rate_out: float):
    a = np.abs(f) / rate_out
    return np.where(a <= PASS, 1.0, np.where(a >= STOP, 0.0, 0.5 * (1 + np.cos(np.pi * (a - PASS) / (STOP - PASS)))))


def derive(cap: CaptureIQ, fc: float, rate: float, t0: float = 0.0, seconds: float | None = None, chunk: int = 1 << 20) -> np.ndarray:
    """complex64 samples of `cap` from t0 over `seconds`, centred on `fc` at `rate`. Overlap-save: input blocks of L_in
    samples, a quarter discarded at each end, L_out = L_in x ratio bins kept, so the output grid is exact."""
    fr = rational(rate, cap.rate)
    if fr == 1 and abs(fc - cap.fc) < 1.0:
        n0 = int(t0 * cap.rate)
        return cap.read(n0, cap.n_total - n0 if seconds is None else int(seconds * cap.rate))
    unit = 4 * fr.denominator
    L_in = unit * max(1, int(np.ceil(chunk / unit)))
    L_out = L_in * fr.numerator // fr.denominator
    g_in, g_out = L_in // 4, L_out // 4
    hop_in, hop_out = L_in - 2 * g_in, L_out - 2 * g_out
    # the shift to the nearest bin, the rest of it (under one bin of a few hundred Hz) mixed on the output
    bin_hz = cap.rate / L_in
    k_off = int(round((fc - cap.fc) / bin_hz))
    df = (fc - cap.fc) - k_off * bin_hz
    n0 = int(t0 * cap.rate)
    n_out = int((cap.n_total - n0) * float(fr)) if seconds is None else int(round(seconds * rate))
    H = np.fft.ifftshift(lowpass((np.arange(L_out) - L_out // 2) * bin_hz, rate)).astype(np.float32)
    idx = (np.fft.ifftshift(np.arange(L_out) - L_out // 2) + k_off) % L_in
    out = np.empty(n_out, dtype=np.complex64)
    for b in range(int(np.ceil(n_out / hop_out))):
        s = n0 + b * hop_in - g_in                      # input sample of the block's first sample
        x = np.zeros(L_in, dtype=np.complex64)
        a0, a1 = max(s, 0), min(s + L_in, cap.n_total)
        if a1 > a0:
            x[a0 - s: a1 - s] = cap.read(a0, a1 - a0)
        y = np.fft.ifft(np.fft.fft(x)[idx] * H) * float(fr)
        y = y[g_out: g_out + hop_out]
        m0 = b * hop_out
        n = min(hop_out, n_out - m0)
        # continuous phase: the bin shift's mixer starts at the block's first sample
        ph0 = -2j * np.pi * ((k_off * (s % L_in)) % L_in) / L_in
        rot = np.exp(ph0 - 2j * np.pi * df * (np.arange(m0, m0 + n) / rate))
        out[m0: m0 + n] = (y[:n] * rot).astype(np.complex64)
    return out


def name_of(fc: float, rate: float, tag: str) -> str:
    return f"derived_{tag}_c{hz_tag(round(fc, 0))}_r{hz_tag(round(rate, 0))}"


def radio_extra(cap: CaptureIQ) -> dict:
    """The receiver of the source recording, for the derived look's metadata: its clock lines are in the look too (pipeline.artefacts)."""
    from nacw.pipeline.artefacts import radio_of_recording
    r = radio_of_recording(cap.path)
    return {"argus:radio": r} if r else {}


def write_look(x: np.ndarray, fc: float, rate: float, out: Path, stem: str, source: str, extra: dict | None = None) -> Path:
    """<out>/<stem>/<stem>.sigmf-{data,meta}, scaled to ci16; returns the meta path."""
    d = Path(out) / stem
    d.mkdir(parents=True, exist_ok=True)
    rms = float(np.sqrt(np.mean(np.abs(x[:: max(1, len(x) // 2000000)]) ** 2))) or 1.0
    scale = min(FULL_SCALE / 8 / rms, 30000.0 / max(float(np.abs(x.real).max()), float(np.abs(x.imag).max()), 1e-9))
    raw = np.empty(2 * len(x), dtype="<i2")
    raw[0::2] = np.round(x.real * scale)
    raw[1::2] = np.round(x.imag * scale)
    raw.tofile(d / f"{stem}.sigmf-data")
    meta = {"global": {"core:datatype": "ci16_le", "core:sample_rate": rate, "core:version": "1.0.0",
                       "nacw:derived_from": source, **(extra or {})},
            "captures": [{"core:sample_start": 0, "core:frequency": fc}], "annotations": []}
    p = d / f"{stem}.sigmf-meta"
    p.write_text(json.dumps(meta, indent=1))
    return p


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=("one", "rates"))
    ap.add_argument("--meta")
    ap.add_argument("--fc", type=float)
    ap.add_argument("--rate", type=float)
    ap.add_argument("--t0", type=float, default=0.0)
    ap.add_argument("--seconds", type=float, default=0.5)
    ap.add_argument("--tag", default="look")
    ap.add_argument("--out", default=".")
    a = ap.parse_args(argv)
    if a.command == "rates":
        print([round(r / 1e6, 3) for r in real_rates()])
        return 0
    m = json.loads(Path(a.meta).read_text())
    cap = CaptureIQ(Path(a.meta).with_suffix(".sigmf-data"), m["global"]["core:datatype"], float(m["global"]["core:sample_rate"]),
                    float(m["captures"][0]["core:frequency"]))
    x = derive(cap, a.fc, a.rate, a.t0, a.seconds)
    print(write_look(x, a.fc, a.rate, Path(a.out), name_of(a.fc, a.rate, a.tag), Path(a.meta).name, radio_extra(cap)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
