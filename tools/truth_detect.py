"""Runs in the detector's own Python (tools/detect_look.py names it): the fine-tuned detector on many recordings with the model loaded once.

    <detector python> tools/truth_detect.py <detector folder> <weights .ts> <device> <list file>        list file: one "<meta> <output .npz>" a line

Every recording goes through the detector's own script (src/run_ts_on_sigmf.py), unchanged; only its loading of the weights is remembered between calls.
"""
import functools
import os
import sys
import tempfile

import numpy as np

det, ts, device, todo = sys.argv[1:5]
sys.path.insert(0, os.path.join(det, "src"))
import run_ts_on_sigmf as script  # noqa: E402
import torch  # noqa: E402

torch.jit.load = functools.lru_cache(maxsize=1)(torch.jit.load)
for line in open(todo):
    meta, out = line.split()
    with tempfile.TemporaryDirectory(dir=os.path.dirname(out)) as tmp:
        sys.argv = ["run", "--ts", ts, "--capture", meta, "--out", tmp, "--png", "0", "--device", device]
        try:
            script.main()
            z = dict(np.load(os.path.join(tmp, "masks.npz")))
        except ValueError as e:                           # no frame (a recording shorter than one): the script's last line then takes the largest of an empty list. No mask of this
            if "zero-size array" not in str(e):           # one, and the caller lists it; anything else is an error as before
                raise
            print(f"no mask: {os.path.basename(os.path.dirname(meta))}: no frame", file=sys.stderr, flush=True)
            continue
        if not z["packed"].shape[0]:
            print(f"no mask: {os.path.basename(os.path.dirname(meta))}: no frame", file=sys.stderr, flush=True)
            continue
    z["frame_index"] = np.arange(z["packed"].shape[0])
    part = out[:-4] + ".part.npz"
    np.savez_compressed(part, **z)
    os.replace(part, out)
