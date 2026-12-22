#!/usr/bin/env python3
"""Measure a 2-FSK frequency hopper on a fixed channel grid in a recording: packets, check, slot timing, hop order.

Written for the unidentified 9.6 kBd hopper that every ISM 900 look holds (wave 3B). It is a survey tool, not a
waveform: the protocol has no name yet, so nothing here is registered with the stages. The defaults are the
parameters measured on the OTA, sweep and X410 looks; every one can be changed on the command line, so the tool can
measure a relative of it.

    python tools/survey_fsk_hopper.py <capture .sigmf-meta> [--json out.json] [--learn-preset]

Per grid channel the band is cut (120 kHz at about 2 x oversampling), two tone correlators give a soft symbol per
sample, the preamble + sync pattern is correlated at the symbol rate, and the bits after it are read on that grid,
de-stuffed (the transmitter inserts the complement after `--stuff` identical bits) and split into a 16-bit field and a
16-bit check. The check is CRC-16 with the reflected 0x8005 table (0xA001, as CRC-16/ARC and Modbus) over the field's two
bytes, MSB-first on air, sent big-endian, from a preset that is learned (the one most packets imply; a system identity,
not printed) unless `--preset` gives it; `--learn-preset` prints how many packets imply each.

Printed: packets per channel and look, check pass rate, the field's slope against time (slots per second), the channel
grid fitted to the tone centres, the deviation, and the period of the hop order. Field values are slot numbers, not
identities; the JSON keeps them for the timing fit.
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from nacw.core import fhss_beacon as _fb  # noqa: E402
from nacw.core.capture import CaptureIQ, SnippetSource  # noqa: E402

RATE = 9595.87                    # measured 9595.8 +- 0.3 Bd; 26 MHz x 387 x 2^8 / 2^28 (a CC11xx DRATE value)
DEV = 20.0e3                      # measured +-19.6 (tone peaks) to +-20.5 kHz (discriminator, symbol centres)
GRID_F0, GRID_STEP = 900.156e6, 361.816e3     # f_k = F0 + k step; the hop set is k = 15..67 (53 channels)
K_RANGE = (15, 67)
PREAMBLE = "10" * 16
SYNC = "1111101101110010101101011101110"       # 31 bits; the next bit on air is the field's MSB
STUFF = 8
PRESET = None                     # learned: the most common implied preset (a system identity: not written here)
SLOT_S = 0.03125

_T = []


def crc16_a001(data: bytes, preset: int) -> int:
    """CRC-16, reflected polynomial 0xA001 (0x8005), table form, starting from `preset`, no final XOR."""
    if not _T:
        for i in range(256):
            c = i
            for _ in range(8):
                c = (c >> 1) ^ 0xA001 if c & 1 else c >> 1
            _T.append(c)
    c = preset
    for b in data:
        c = (c >> 8) ^ _T[(c ^ b) & 0xFF]
    return c


def destuff(bits: str, run: int = STUFF, prev: str = "") -> str:
    """Drop the complement bit inserted after `run` identical bits; the run count starts from the tail of `prev`."""
    last, n = None, 0
    for c in prev:
        n = n + 1 if c == last else 1
        last = c
    out, skip = [], False
    for c in bits:
        if skip:
            skip, last, n = False, c, 1
            continue
        out.append(c)
        n = n + 1 if c == last else 1
        last = c
        if n == run:
            skip = True
    return "".join(out)


def stuff(bits: str, run: int = STUFF, prev: str = "") -> str:
    """The transmitter's rule (used by the test): after `run` identical bits insert the complement."""
    last, n = None, 0
    for c in prev:
        n = n + 1 if c == last else 1
        last = c
    out = []
    for c in bits:
        out.append(c)
        n = n + 1 if c == last else 1
        last = c
        if n == run:
            ins = "0" if c == "1" else "1"
            out.append(ins)
            last, n = ins, 1
    return "".join(out)


def soft_stream(y: np.ndarray, fs: float, dev: float, rate: float):
    """Per-sample soft symbol (|upper tone| - |lower tone|) / sum over a one-symbol window, and the summed power."""
    n = np.arange(len(y))
    L = max(1, int(round(fs / rate)))
    k = np.ones(L, np.float32)
    up = np.convolve(y * np.exp(-2j * np.pi * dev / fs * n).astype(np.complex64), k, "same")
    dn = np.convolve(y * np.exp(2j * np.pi * dev / fs * n).astype(np.complex64), k, "same")
    pu, pd = np.abs(up) ** 2, np.abs(dn) ** 2
    return (pu - pd) / (pu + pd + 1e-30), pu + pd


def find_patterns(s: np.ndarray, fs: float, rate: float, pattern: str, thr: float = 0.6):
    """Start samples (centre of the first symbol) where the soft stream correlates with `pattern` above `thr`."""
    pat = np.array([1.0 if c == "1" else -1.0 for c in pattern])
    sp = fs / rate
    taps = np.round(np.arange(len(pat)) * sp).astype(int)
    N = len(s) - taps[-1] - 1
    if N <= 0:
        return []
    acc = np.zeros(N)
    for t, p in zip(taps, pat):
        acc += p * s[t:t + N]
    acc /= len(pat)
    out, i = [], 0
    while i < N:
        if acc[i] > thr:
            j = i + int(np.argmax(acc[i:i + int(2 * sp)]))
            out.append((j, float(acc[j])))
            i = j + int(len(pat) * sp)
        else:
            i += 1
    return out


def packets_on_channel(src, fc: float, args) -> list[dict]:
    y, fs, ts = src.extract(fc, 120e3, 2.0, 0.0, None)
    y = np.asarray(y)
    s, _ = soft_stream(y, fs, args.dev, args.rate)
    pattern = args.preamble + args.sync
    sp = fs / args.rate
    out = []
    for j, q in find_patterns(s, fs, args.rate, pattern):
        idx = np.round(j + (len(pattern) + np.arange(48)) * sp).astype(int)
        idx = idx[idx < len(s)]
        raw = "".join("1" if x > 0 else "0" for x in s[idx])
        bits = destuff(raw, args.stuff, prev=args.sync)
        if len(bits) < 32:
            continue
        field, check = int(bits[:16], 2), int(bits[16:32], 2)
        msg = bytes([field >> 8, field & 0xFF])
        out.append(dict(t=ts + j / fs, fc=fc, q=q, field=field, check=check, msg=msg.hex(),
                        preset=int(_fb.implied_preset(np.array([field], np.uint32), np.array([check], np.uint32), np)[0]),
                        ok=args.preset is not None and crc16_a001(msg, args.preset) == check))
    return out


def preset_of(msg: bytes, check: int) -> int:
    f = np.array([int.from_bytes(msg, "big")], np.uint32)
    return int(_fb.implied_preset(f, np.array([check], np.uint32), np)[0])


def open_source(meta: Path, band: tuple[float, float]):
    m = json.loads(meta.read_text())
    g = m["global"]
    cap = CaptureIQ(meta.with_suffix(".sigmf-data"), g.get("core:datatype", "cf32_le"), float(g["core:sample_rate"]),
                    float(m["captures"][0]["core:frequency"]), max_samples=10 ** 10, backend="numpy")
    if cap.rate <= 2.5 * (band[1] - band[0]):
        return cap
    # a wide recording: cut the band once, then work on the cut
    centre, width = 0.5 * (band[0] + band[1]), band[1] - band[0]
    y, fs, _ = cap.channelizer(np).extract(centre, width, 1.2, 0.0, None)
    return SnippetSource(np.asarray(y), fs, centre)


def summarise(P: list[dict], args) -> dict:
    ok = [p for p in P if p["ok"]]
    out = dict(packets=len(P), check_ok=len(ok))
    if len(ok) >= 3:
        t = np.array([p["t"] for p in ok])
        f = np.array([p["field"] for p in ok], float)
        a, b = np.polyfit(t, f, 1)
        out["field_per_s"] = float(a)
        out["field_fit_resid_max"] = float(np.abs(f - (a * t + b)).max())
        # hop order: channel by slot, period by agreement of the channel sequence with itself
        k = {int(round((p["t"] - ok[0]["t"]) / args.slot)): p["k"] for p in ok}
        best = None
        for per in range(2, max(3, (max(k) - min(k)) // 1 + 1)):
            pairs = [(k[n], k[n + per]) for n in k if n + per in k]
            if len(pairs) >= 3:
                agree = sum(a_ == b_ for a_, b_ in pairs) / len(pairs)
                if agree == 1.0 and (best is None or per < best[0]):
                    best = (per, len(pairs))
        if best:
            out["hop_period_slots"], out["hop_period_pairs"] = best
        out["channels_seen"] = len(set(p["k"] for p in ok))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("meta", type=Path, help="SigMF .sigmf-meta of the recording")
    ap.add_argument("--band", type=float, nargs=2, default=(902e6, 928e6))
    ap.add_argument("--rate", type=float, default=RATE)
    ap.add_argument("--dev", type=float, default=DEV)
    ap.add_argument("--grid", type=float, nargs=2, default=(GRID_F0, GRID_STEP), metavar=("F0", "STEP"))
    ap.add_argument("--k", type=int, nargs=2, default=K_RANGE)
    ap.add_argument("--preamble", default=PREAMBLE)
    ap.add_argument("--sync", default=SYNC)
    ap.add_argument("--stuff", type=int, default=STUFF)
    ap.add_argument("--preset", type=lambda s: int(s, 0), default=PRESET, help="assume this preset (default: learn it)")
    ap.add_argument("--learn-preset", action="store_true")
    ap.add_argument("--slot", type=float, default=SLOT_S)
    ap.add_argument("--json", type=Path)
    args = ap.parse_args(argv)
    src = open_source(args.meta, tuple(args.band))
    lo = src.fc - src.rate / 2 + 80e3
    hi = src.fc + src.rate / 2 - 80e3
    P = []
    for k in range(args.k[0], args.k[1] + 1):
        fc = args.grid[0] + k * args.grid[1]
        if lo < fc < hi:
            for p in packets_on_channel(src, fc, args):
                p["k"] = k
                P.append(p)
    P.sort(key=lambda p: p["t"])
    pres = collections.Counter(p["preset"] for p in P)
    if args.preset is None and pres:                   # learn it: the preset most packets imply
        top = pres.most_common(1)[0][0]
        for p in P:
            p["ok"] = p["preset"] == top
    if args.learn_preset:
        print("packets per implied preset (most common first, values withheld):", [n for _, n in pres.most_common(3)])
    for p in P:
        print(f"t {p['t']:9.5f} s  k {p['k']:3d}  {p['fc'] / 1e6:9.4f} MHz  q {p['q']:.2f}  check {'ok' if p['ok'] else 'FAIL'}")
    S = summarise(P, args)
    print(json.dumps(S))
    if args.json:
        args.json.write_text(json.dumps(dict(summary=S, packets=[{k: v for k, v in p.items()} for p in P]), default=str))
    return S


if __name__ == "__main__":
    main()
