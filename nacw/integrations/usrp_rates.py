"""Sample rates an Ettus USRP can deliver: master clock rate / integer decimation, per radio family.

snap_rate() replaces a requested rate by the closest achievable one before tuning (the sweep collector) and picks
realistic N320 rates for the synthetic scenes. Moved unchanged from manifest_io.py; it lives in the package (not in
tools/) because nacw.synth.scenes needs it.
"""
from __future__ import annotations

# --------------------------------------------------------------------------------------------- radios
# master clock rates (Hz) per radio family; None = variable clock (any rate within limits)
RADIOS = {
    "x410": {"mcrs": [491.52e6, 500.0e6], "max_rate": 500.0e6, "tune_min": 1.0e6, "tune_max": 7.2e9, "max_gain": 60.0, "max_decim": 2048, "even_only": True},
    "x440": {"mcrs": [500.0e6, 1000.0e6, 1600.0e6], "max_rate": 1600.0e6, "tune_min": 30.0e6, "tune_max": 4.0e9, "max_gain": 0.0, "max_decim": 2048, "even_only": True},
    "n320": {"mcrs": [200.0e6, 245.76e6, 250.0e6], "max_rate": 250.0e6, "tune_min": 3.0e6, "tune_max": 6.0e9, "max_gain": 60.0, "max_decim": 1024},
    "n321": {"mcrs": [200.0e6, 245.76e6, 250.0e6], "max_rate": 250.0e6, "tune_min": 3.0e6, "tune_max": 6.0e9, "max_gain": 60.0, "max_decim": 1024},
    "n310": {"mcrs": [122.88e6, 125.0e6, 153.6e6], "max_rate": 153.6e6, "tune_min": 10.0e6, "tune_max": 6.0e9, "max_gain": 75.0, "max_decim": 1024},
    "n300": {"mcrs": [122.88e6, 125.0e6, 153.6e6], "max_rate": 153.6e6, "tune_min": 10.0e6, "tune_max": 6.0e9, "max_gain": 75.0, "max_decim": 1024},
    "x310": {"mcrs": [200.0e6, 184.32e6], "max_rate": 200.0e6, "tune_min": 10.0e6, "tune_max": 6.0e9, "max_gain": 37.5, "max_decim": 1024},
    "b200": {"mcrs": None, "max_rate": 56.0e6, "tune_min": 70.0e6, "tune_max": 6.0e9, "max_gain": 76.0, "max_decim": 1},
    "generic": {"mcrs": None, "max_rate": 1.0e12, "tune_min": 0.0, "tune_max": 1.0e12, "max_gain": 60.0, "max_decim": 1},
}


def radio_key(product_or_type: str) -> str:
    s = (product_or_type or "").lower()
    for k in ("x410", "x440", "n320", "n321", "n310", "n300", "x310", "b200", "b210", "b205"):
        if k in s:
            return "b200" if k.startswith("b2") else k
    if "x4xx" in s:
        return "x410"
    if "n3xx" in s:
        return "n320"
    if "x300" in s:
        return "x310"
    return "generic"


def snap_rate(rate_hz: float, radio: str, prefer_even: bool = True) -> tuple[float, float | None, int | None]:
    """Closest achievable (rate, master_clock_rate, decimation) for the radio. Variable-clock radios
    return (rate, None, None). Ties prefer an even decimation (UHD deprecates odd CIC factors on X4xx)."""
    spec = RADIOS.get(radio, RADIOS["generic"])
    if spec["mcrs"] is None:
        return float(min(rate_hz, spec["max_rate"])), None, None
    even_only = spec.get("even_only", False)   # X4xx: odd CIC decimations are deprecated by UHD (passband ripple)
    best = None
    for mcr in spec["mcrs"]:
        for n in range(1, spec["max_decim"] + 1):
            r = mcr / n
            if r > spec["max_rate"] + 1e-3:
                continue
            if even_only and n != 1 and n % 2:
                continue
            err = abs(r - rate_hz) / rate_hz
            penalty = 0.0 if (n == 1 or n % 2 == 0 or not prefer_even) else 0.002
            key = (err + penalty, n)
            if best is None or key < best[0]:
                best = (key, r, mcr, n)
            if r < rate_hz * 0.5:
                break
    _, r, mcr, n = best
    return float(r), float(mcr), int(n)


def achievable_rates(radio: str, lo: float = 5.0e6, hi: float | None = None) -> list[float]:
    spec = RADIOS.get(radio, RADIOS["generic"])
    if spec["mcrs"] is None:
        return []
    hi = hi or spec["max_rate"]
    out = set()
    for mcr in spec["mcrs"]:
        for n in range(1, spec["max_decim"] + 1):
            r = mcr / n
            if lo <= r <= hi:
                out.add(round(r, 3))
    return sorted(out)


def hz_tag(hz: float) -> str:
    """98e6 -> '98M', 24.576e6 -> '24p576M' (same convention as the N320 stress captures)."""
    return f"{hz / 1e6:g}".replace(".", "p") + "M"
