"""WiSig's pickles as plain arrays: the converter of the truth run (tools/truth_sets.py `wisig` reads what it writes).

    cd <scratch>; python -I <repository>/tools/truth_wisig.py <WiSig folder> <scratch>/wisig [--files 4] [--packets 40]
    python -I tools/truth_wisig.py --describe <file.pkl>

A pickle runs what it names when it is loaded, so `pickle.load` is never called: Plain.find_class allows NumPy's array reconstruction and the built-in containers and raises on every other name.
Written: wisig_<k>.npy (packets x samples, complex64) and index.json (which file by its place in the sorted list, the day, the number of packets). The names of transmitters and receivers are neither
written nor printed. Imports nothing of this repository, so that it runs isolated (-I).
"""
import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np

ALLOWED = {("numpy", "ndarray"), ("numpy", "dtype"),
           ("numpy.core.multiarray", "_reconstruct"), ("numpy.core.multiarray", "scalar"), ("numpy._core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "scalar"),
           ("builtins", "list"), ("builtins", "dict"), ("builtins", "tuple"), ("builtins", "set"), ("builtins", "frozenset"), ("collections", "OrderedDict"),
           ("_codecs", "encode")}


class Plain(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) not in ALLOWED:
            raise pickle.UnpicklingError(f"refused: {module}.{name}")
        return super().find_class(module, name)


def read(path: Path):
    with open(path, "rb") as f:
        return Plain(f).load()


def shape_of(x, depth: int = 0, most: int = 5) -> str:
    """The structure of what was read: types, lengths and shapes, no values but the keys of dictionaries."""
    if isinstance(x, np.ndarray):
        return f"array {x.shape} {x.dtype}"
    if isinstance(x, dict):
        return "{" + ", ".join(f"{k}: {shape_of(v, depth + 1)}" for k, v in list(x.items())) + "}"
    if isinstance(x, (list, tuple)):
        kinds = {type(v).__name__ for v in x}
        return f"{type(x).__name__} of {len(x)} ({', '.join(sorted(kinds))})" + (f", the first: {shape_of(x[0], depth + 1)}" if len(x) and depth < most and not isinstance(x[0], (str, int, float)) else "")
    return type(x).__name__


def packets(x) -> list:
    """Every (packets, 256, 2) array of real numbers or (packets, 256) of complex ones in the nested lists, in their order."""
    if isinstance(x, np.ndarray) and x.dtype != object:
        if x.ndim == 3 and x.shape[-1] == 2 and len(x):
            return [(x[..., 0] + 1j * x[..., 1]).astype(np.complex64)]
        if x.ndim == 2 and np.iscomplexobj(x) and len(x):
            return [x.astype(np.complex64)]
        return []
    if isinstance(x, dict):
        x = list(x.values())
    if isinstance(x, (list, tuple, np.ndarray)):
        return [a for v in x if not isinstance(v, (str, bytes, int, float)) for a in packets(v)]
    return []


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", nargs="?")
    ap.add_argument("out", nargs="?")
    ap.add_argument("--describe", default=None)
    ap.add_argument("--files", type=int, default=4, help="files taken of each day, evenly over the sorted list")
    ap.add_argument("--packets", type=int, default=40, help="packets taken of each file, evenly over its transmitters")
    a = ap.parse_args(argv)
    if a.describe:
        print(shape_of(read(Path(a.describe))))
        return 0
    out, rows = Path(a.out), []
    out.mkdir(parents=True, exist_ok=True)
    for day in sorted(p for p in Path(a.root).iterdir() if p.is_dir()):
        files = sorted(day.glob("*.pkl"))
        for k in sorted({int(i) for i in np.linspace(0, len(files) - 1, min(a.files, len(files)))}) if files else []:
            got = packets(read(files[k]))
            n = sum(len(g) for g in got)
            pick = np.unique(np.linspace(0, n - 1, min(a.packets, n)).astype(int))
            ends = np.cumsum([len(g) for g in got])
            x = np.stack([got[g][i - (ends[g] - len(got[g]))] for i in pick for g in [int(np.searchsorted(ends, i, side="right"))]])
            name = f"wisig_{day.name.removeprefix('pkl_wifi_')}_{k:02d}"
            np.save(out / f"{name}.npy", x)
            rows.append({"name": name, "equalised": "_eq_" in day.name, "transmitter_groups": len(got), "packets_in_file": n, "taken": len(x), "samples": x.shape[1]})
            print(rows[-1], flush=True)
    (out / "index.json").write_text(json.dumps(rows, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
