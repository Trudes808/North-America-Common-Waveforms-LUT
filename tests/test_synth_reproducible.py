"""Every test transmitter and every recipe of `nacw synth` makes the same samples in every process.

Python orders a set of strings by a hash that is seeded anew in each process. A transmitter that draws random numbers while it walks through such a set sends other samples
each time, and a pinned capture made from it can not be made again (wave 3D: the Mode A / C replies). Two processes with different PYTHONHASHSEED print a checksum of
everything that draws from a generator; the two lists must be equal.

    python -m tests.test_synth_reproducible          # the checksums of this process
"""
from __future__ import annotations

import hashlib
import os
import subprocess
import sys
from pathlib import Path

DUR = 0.3                    # seconds of each recipe (the ACARS transmitter looks for a transmission that fits and never ends on 0.1 s)
ROOT = Path(__file__).resolve().parents[1]


def _digest(*parts) -> str:
    import numpy as np
    h = hashlib.sha256()
    for p in parts:
        h.update(np.ascontiguousarray(p).tobytes() if hasattr(p, "dtype") else repr(p).encode())
    return h.hexdigest()[:16]


def checksums() -> list[str]:
    """One line per transmitter (two cases each) and per recipe of the library (`synth`, `synth_more`)."""
    import numpy as np

    from nacw.core import registry
    from nacw.core.library import load_library
    from nacw.synth import modulators, scenes
    out = []
    for w in registry.available("synth"):
        out.append(f"transmitter {w} " + _digest(*(registry.synth(w).case(np.random.default_rng(seed), 20.0).iq for seed in (1, 2))))
    for e in load_library()["entries"]:
        for key, recipes in (("synth", [e["synth"]] if e.get("synth") else []), ("synth_more", e.get("synth_more") or [])):
            for syn in recipes:
                modulators.set_seed(1)
                x, fs, bw, on, params = scenes.RECIPES[syn["kind"]](e, e.get("descriptor", {}), syn, np.random.default_rng(1), DUR)
                out.append(f"recipe {e['id']} {key} {syn['kind']} {syn.get('waveform', '')} " + _digest(x, float(fs), float(bw)))
    return out


def test_the_same_samples_in_every_process():
    env = {**os.environ, "NACW_BACKEND": "numpy", "CUDA_VISIBLE_DEVICES": "", "OPENBLAS_NUM_THREADS": "1"}
    runs = [subprocess.Popen([sys.executable, "-W", "ignore", "-m", "tests.test_synth_reproducible"], cwd=ROOT, env={**env, "PYTHONHASHSEED": seed},
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) for seed in ("1", "2")]
    got = []
    try:
        for p in runs:
            text, err = p.communicate(timeout=300)
            assert p.returncode == 0, err[-2000:]
            got.append(text.splitlines())
    finally:
        for p in runs:
            p.kill()
    from nacw.core import registry
    assert len(got[0]) == len(got[1]) > len(registry.available("synth"))
    assert [a for a, b in zip(*got) if a != b] == []


if __name__ == "__main__":
    print("\n".join(checksums()))
