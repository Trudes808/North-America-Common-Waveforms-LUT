"""Field-by-field comparison of two signal descriptor words (SDW dicts) with a tolerance per field class.

Classes (by field name): counts and labels exact; times (start, duration, interval, period) 2e-7 s + 1e-6 relative;
rates and frequencies 0.15 Hz + 1e-6 relative; levels (dB, ratios, shares, CVs) 0.05 above the last printed decimal.
`compare(old, new)` returns `[(path, class, old, new)]` for every leaf outside its tolerance, plus missing / extra
keys and list-length changes. FIELD_TOL widens the tolerance of the fields whose rounding is known to move (see
docs/dev/reports for the causes).
"""
from __future__ import annotations

import math

TOL = {"level": (0.05 + 1e-9, 0.0), "time": (2e-7, 1e-6), "rate": (0.15, 1e-6), "count": (0, 0), "other": (1e-9, 1e-6)}
COUNT_FIELDS = {"n", "count", "n_levels", "n_bursts_stats", "n_samples", "is_pulse_structure", "own_regions_only", "measured", "class",
                "noise_from", "cut", "version"}
LEVEL_FIELDS = {"thr_db", "noise_psd_db", "height", "excess", "ratio", "share", "duty", "env_cv", "env_kurt", "env_cv_tight",
                "env_cv_corr", "env_kurt_burst", "on_cv", "width_ratio", "class_conf", "chirp_consistency"}
TIME_FIELDS = {"value", "dur", "dur_p10", "dur_p50", "dur_p90", "dur_min", "dur_max", "on_s", "t1_s", "t0_s"}
# fields whose last digits follow float32 rounding inside the legacy code (relative tolerance, absolute tolerance)
FIELD_TOL = {"chirp_rate_hz_s": (1e-3, 0.0), "obw99_hz": (2e-2, 0.0), "centroid_hz": (1e-3, 1.0), "dev_std_hz": (1e-4, 1.0),
             "dev_p90_hz": (1e-4, 1.0), "dev_p99_hz": (1e-4, 1.0), "dev_est_hz": (1e-4, 1.0), "dev_levels_hz": (1e-4, 1.0),
             "level_spacing_hz": (1e-4, 1.0)}


def field_class(path: str) -> str:
    leaf = path.split(".")[-1].split("[")[0]
    if path.endswith("bursts") or ".bursts[" in path:
        return "burst_list"
    if leaf in COUNT_FIELDS:
        return "count"
    if leaf.endswith("_db") or leaf in LEVEL_FIELDS:
        return "level"
    if leaf.endswith("hz_s"):
        return "rate"
    if leaf.endswith("_s") or leaf in TIME_FIELDS or "periods" in path:
        return "time"
    if leaf.endswith("_hz") or "lines" in path:
        return "rate"
    return "other"


def _close(a, b, cls: str, leaf: str) -> bool:
    if isinstance(a, (bool, str)) or isinstance(b, (bool, str)) or a is None or b is None:
        return a == b
    a, b = float(a), float(b)
    if math.isnan(a) and math.isnan(b):
        return True
    at, rt = TOL[cls]
    if leaf in FIELD_TOL:
        rt, at = max(rt, FIELD_TOL[leaf][0]), max(at, FIELD_TOL[leaf][1])
    return abs(a - b) <= at + rt * max(abs(a), abs(b))


def compare(old, new, path: str = "", out: list | None = None, skip=("seconds",)) -> list:
    out = [] if out is None else out
    if isinstance(old, dict) and isinstance(new, dict):
        for k in list(old) + [k for k in new if k not in old]:
            if k in skip:
                continue
            p = f"{path}.{k}" if path else k
            if k not in new:
                out.append((p, "missing", old[k], None))
            elif k not in old:
                out.append((p, "extra", None, new[k]))
            else:
                compare(old[k], new[k], p, out, skip)
        return out
    if isinstance(old, list) and isinstance(new, list):
        if len(old) != len(new):
            out.append((path, "length", len(old), len(new)))
            if path.endswith("bursts"):
                return out
        for i, (a, b) in enumerate(zip(old, new)):
            compare(a, b, f"{path}[{i}]", out, skip)
        return out
    cls = field_class(path)
    if cls == "burst_list":
        cls = "time" if path.endswith(("[0]", "[1]")) else "level"
    leaf = path.split(".")[-1].split("[")[0]
    if not _close(old, new, cls, leaf):
        out.append((path, cls, old, new))
    return out
