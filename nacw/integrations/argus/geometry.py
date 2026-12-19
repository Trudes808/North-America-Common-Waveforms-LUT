"""Frame geometry of the ARGUS (Holohub usrp_wideband_signal_detection) detector.

The detector frames a recording as 512 rows x F samples with F derived from the sample rate (mirrors
applications/usrp_wideband_signal_detection/fft_runtime_config.hpp). The fine-tuned DINO mask is 512 x 1024 per
frame at every rate; the coherent-power mask is 512 x F. Moved unchanged from manifest_io.py.
"""
from __future__ import annotations

import math

# --------------------------------------------------------------------------------------------- geometry
ROWS_WIDE = 512
NFFT_MODEL = 1024
_REF_SPAN_HZ = 500.0e6
_REF_FFT = 20480
_PACKET = 1024


def _cpp_round(x: float) -> float:
    return math.copysign(math.floor(abs(x) + 0.5), x)


def app_fft_size(rate_hz: float) -> int:
    """Wide-FFT size the Holohub app uses at this rate (C++ half-away-from-zero rounding)."""
    span_ratio = rate_hz / _REF_SPAN_HZ
    snapped = 2.0 ** _cpp_round(math.log2(span_ratio)) if span_ratio > 0 else 1.0
    packets = max(1, int(_cpp_round(_REF_FFT * snapped / _PACKET)))
    return max(_PACKET, packets * _PACKET)


def frame_geometry(rate_hz: float, detector_cols: int | None = None) -> dict:
    """Frame / mask geometry at a rate. detector_cols: 1024 for the fine-tuned DINO mask (default),
    app_fft_size(rate) for the coherent-power / zero-shot masks."""
    F = app_fft_size(rate_hz)
    cols = detector_cols or NFFT_MODEL
    return {"rate_hz": float(rate_hz), "fft_size": F, "rows": ROWS_WIDE, "cols": cols,
            "frame_samples": ROWS_WIDE * F, "frame_s": ROWS_WIDE * F / rate_hz,
            "row_s": F / rate_hz, "bin_hz": rate_hz / cols}
