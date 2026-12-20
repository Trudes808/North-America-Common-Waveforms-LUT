"""Spot checks that can see a different waveform with the same stage-1 descriptor (phase 4S, round 2).

A P25 entry settles on a 12.5 kHz land-mobile channel; then the P25 emitter stops and a newcomer takes the channel: DMR,
analog FM voice, POCSAG, or P25 again (the same waveform: any entry it opens is a false open). Boxes are drawn at the
resolution of a 1024-column detector at 25 MSps (one to two bins for the channel), one per 20 ms frame with signal, so
the geometry gate explains every newcomer detection by the P25 entry; only a spot check can notice it. The spot check
measures the stage-1 descriptor (which P25, DMR, NBFM and POCSAG share at this resolution) and, with spot_verify on,
runs the P25 verifier on a strong detection. Reported per newcomer, SNR and mode: whether the newcomer got its own entry,
how long after it appeared, what that entry became, and the spot-check cost.

    python tools/evaluate_live_spotcheck.py <out.json> [--seeds 3] [--snr 20 30] [--every 50]
"""
from __future__ import annotations

import argparse
import json
import sys
import time

import numpy as np

from nacw.core import registry
from nacw.core.capture import SnippetSource
from nacw.core.library import DEFAULT_LIBRARY, load_library
from nacw.pipeline.scheduler import Detection, LiveClassifier, LiveConfig

FC = 851.0125e6
FS = 200e3
BIN = 25e6 / 1024
FRAME = 0.02


def _segment(rng, kind: str, dur: float) -> np.ndarray:
    """Clean signal of `kind` for `dur` s at FS, unit mean power while on."""
    from nacw.synth import modulators as sm
    from nacw.synth.waveforms._base import resample_complex
    n = int(dur * FS)
    if kind == "nbfm":
        x = sm.nbfm_voice(FS, dur, 3e3, 2.5e3, rng=rng).astype(np.complex64)[:n]
    else:
        syn = registry.synth({"p25": "p25_phase1"}.get(kind, kind))
        out, pos = np.zeros(n, np.complex64), 0
        while pos < n:
            y, _ = syn.frames(rng)
            y = resample_complex(np.asarray(y, np.complex64), syn.fs, FS)
            m = min(len(y), n - pos)
            out[pos: pos + m] = y[:m]
            pos += m
        x = out
    on = np.abs(x) > 1e-6
    p = float(np.mean(np.abs(x[on]) ** 2)) if on.any() else 1.0
    return (x / np.sqrt(p)).astype(np.complex64)


def scene(rng, newcomer: str, snr_db: float, t1: float, t2: float):
    clean = np.concatenate([_segment(rng, "p25", t1), _segment(rng, newcomer, t2)])
    n0 = 10 ** (-snr_db / 10) * FS / 12.5e3                      # noise power in FS so that 12.5 kHz holds snr_db below the signal
    noise = (rng.standard_normal(len(clean)) + 1j * rng.standard_normal(len(clean))).astype(np.complex64) * np.float32(np.sqrt(n0 / 2))
    return clean, clean + noise


def run_one(lib, newcomer: str, snr_db: float, seed: int, spot_verify: bool, every: int, t1: float = 2.0, t2: float = 6.0) -> dict:
    rng = np.random.default_rng(seed)
    clean, x = scene(rng, newcomer, snr_db, t1, t2)
    src = SnippetSource(x, FS, FC)
    live = LiveClassifier(lib, config=LiveConfig(split_wide=False, spot_check_every=every, spot_verify=spot_verify, siblings=False))
    lo, hi = np.floor((FC - 6.25e3) / BIN) * BIN, np.ceil((FC + 6.25e3) / BIN) * BIN
    nf = int(round((t1 + t2) / FRAME))
    p25_eid, opened, t_open = None, None, None
    t0w = time.perf_counter()
    for k in range(nf):
        a, b = int(k * FRAME * FS), int((k + 1) * FRAME * FS)
        dets = []
        if np.mean(np.abs(clean[a:b]) ** 2) > 0.1:
            dets.append(Detection(lo, hi, k * FRAME, FRAME, src, 0.0, "recording", k, BIN, FRAME / 512, FRAME, "lmr", 25e6, FC))
        live.submit(dets, (k + 1) * FRAME, "lmr")
        live.step(1.0)                                              # 50 x real time: the budget never decides here
        if p25_eid is None:
            p25 = [e for e in live.ledger.entries.values() if e.waveform_id == "p25_phase1" and e.state == "settled"]
            p25_eid = p25[0].eid if p25 else None
        if p25_eid is not None and opened is None and (k + 1) * FRAME > t1:
            new = [eid for eid, o in live._spot_origin.items() if o[0] == p25_eid]
            if new:
                opened, t_open = new[0], live._spot_origin[new[0]][2]
    for _ in range(40):                                             # let the new entry finish its attempts
        live.submit([], live.now + 0.05, "lmr")
        live.step(2.0)
    e = live.ledger.entries.get(opened) if opened else None
    if opened and e is None:                                        # merged back into the P25 entry: the same emitter
        fate = "merged into the P25 entry (same waveform)"
    elif e is not None:
        fate = f"{e.label_text} ({e.level.name.lower()}, {e.state})"
    else:
        fate = ""
    return {"newcomer": newcomer, "snr_db": snr_db, "seed": seed, "spot_verify": spot_verify, "every": every,
            "p25_settled": p25_eid is not None, "opened": opened is not None, "delay_s": round(t_open - t1, 3) if t_open else None,
            "new_entry": fate, "spot_checks": live.stats["spot_checks"], "spot_verify_runs": live.stats["spot_verify_runs"],
            "spot_s": round(live.seconds["spot"], 3), "spot_verify_s": round(live.seconds["spot_verify"], 3),
            "false_opens": live.stats["spot_false_opens"], "wall_s": round(time.perf_counter() - t0w, 1)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--snr", nargs="*", type=float, default=[20.0, 30.0])
    ap.add_argument("--every", type=int, default=50)
    ap.add_argument("--newcomers", nargs="*", default=["dmr", "nbfm", "pocsag", "p25"])
    a = ap.parse_args(argv)
    lib = load_library(None, str(DEFAULT_LIBRARY))
    rows = []
    for nc in a.newcomers:
        for snr in a.snr:
            for sv in (True, False):
                for seed in range(a.seeds):
                    r = run_one(lib, nc, snr, seed, sv, a.every)
                    rows.append(r)
                    print(json.dumps(r), flush=True)
                    open(a.out, "w").write(json.dumps(rows, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
