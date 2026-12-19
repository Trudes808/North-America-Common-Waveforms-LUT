"""Small helpers shared by the DSP tests: frozen-reference loading and input checks."""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

import _signals as S

DATA = Path(__file__).resolve().parent.parent / "data"


@lru_cache(maxsize=None)
def ref(name: str):
    """The frozen legacy outputs `tests/data/dsp_ref_<name>.npz` (a dict of arrays)."""
    with np.load(DATA / f"dsp_ref_{name}.npz") as z:
        return {k: z[k] for k in z.files}


def js(a):
    """A JSON value stored by make_refs.py."""
    return json.loads(str(a))


def check_input(x: np.ndarray, fp: np.ndarray) -> None:
    """Fail loudly if a regenerated input is not the one the reference was made from (a changed random stream)."""
    got = S.fingerprint(x)
    if got[0] != fp[0] or not np.allclose(got, fp, rtol=1e-5, atol=1e-3):
        raise AssertionError("regenerated input differs from the one frozen in the reference: NumPy's random stream "
                             "changed; regenerate the references with tests/dsp/make_refs.py from the legacy code")


def rel_err(a, b) -> float:
    a = np.asarray(a)
    b = np.asarray(b)
    return float(np.max(np.abs(a - b)) / max(float(np.max(np.abs(b))), 1e-30))
