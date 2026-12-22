"""Run the fine-tuned DINO detector (M12S) on a SigMF recording and store its masks where `nacw classify --masks M12S`
reads them.

    python -m tools.detect_look <recording>.sigmf-meta [--device cuda|cpu]

The detector and its front end belong to another project (Holohub-Signal-Detection, dino_fine_tuning); this calls its own
script, `src/run_ts_on_sigmf.py`, in the Python that has torch, on every whole frame of the recording, and rewrites the
result as <recording folder>/masks/M12S.npz with the `frame_index` the classifier needs. Paths can be moved with
$NACW_DETECTOR (the dino_fine_tuning folder) and $NACW_DETECTOR_PYTHON.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

DETECTOR = Path(os.environ.get("NACW_DETECTOR", "~/Documents/Holohub-Signal-Detection/dino_fine_tuning")).expanduser()
PYTHON = Path(os.environ.get("NACW_DETECTOR_PYTHON", "~/Documents/PANOPTES/.venv/bin/python")).expanduser()
EXPORT = "finetuned_dino_m12s_v6q2_bf16"
MODEL = "M12S"


def available() -> bool:
    return PYTHON.exists() and (DETECTOR / "src" / "run_ts_on_sigmf.py").exists() and (DETECTOR / "weights" / f"{EXPORT}.ts").exists()


def detect(meta: Path, device: str = "cuda", max_frames: int | None = None) -> dict:
    """Masks of every frame into <meta's folder>/masks/M12S.npz; {frames, occupancy, seconds}."""
    meta = Path(meta)
    ts = DETECTOR / "weights" / (f"{EXPORT}.ts" if device.startswith("cuda") else f"{EXPORT}.cpu.ts")
    t0 = time.time()
    with tempfile.TemporaryDirectory(dir=meta.parent) as tmp:
        cmd = [str(PYTHON), str(DETECTOR / "src" / "run_ts_on_sigmf.py"), "--ts", str(ts), "--capture", str(meta), "--out", tmp,
               "--png", "0", "--device", device]
        if max_frames:
            cmd += ["--max-frames", str(max_frames)]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0 or not (Path(tmp) / "masks.npz").exists():
            raise RuntimeError(f"detector failed ({r.returncode}): {r.stderr[-1500:]}")
        z = dict(np.load(Path(tmp) / "masks.npz"))
    z["frame_index"] = np.arange(z["packed"].shape[0])
    out = meta.parent / "masks" / f"{MODEL}.npz"
    out.parent.mkdir(exist_ok=True)
    np.savez_compressed(out, **z)
    n = int(z["packed"].shape[0])
    occ = float(np.unpackbits(z["packed"]).mean()) if n else 0.0
    return {"frames": n, "occupancy": round(occ, 5), "seconds": round(time.time() - t0, 1), "device": device}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("meta", nargs="+")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args(argv)
    for m in a.meta:
        print(m, detect(Path(m), a.device), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
