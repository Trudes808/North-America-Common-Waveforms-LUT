"""SnippetSource.extract (in-memory array: mix, FIR low-pass, decimate) against CaptureIQ.extract (memory-mapped
recording, overlap-save brick wall) on the same samples: same rate, length and start, same band content."""
from __future__ import annotations

import numpy as np
import pytest

from nacw.core.capture import CHUNK, CaptureIQ, SnippetSource
from nacw.core.types import IQSource, OutOfSpan

RATE, FC = 10e6, 915e6
BIN = RATE / CHUNK                       # CaptureIQ mixes by whole bins of its 2^20-point chunks


def scene(n: int) -> tuple[np.ndarray, float]:
    """Tones on CaptureIQ's FFT bins (no leakage, so the brick wall is exact) inside and outside the requested band."""
    f_center = FC + 61_440 * BIN                                   # 585.9 kHz above the capture centre
    t = np.arange(n) / RATE
    x = np.zeros(n, dtype=np.complex128)
    for k_rel, amp in ((-7_000, 1.0), (-2_100, 0.5), (900, 0.8), (5_300, 0.3), (40_000, 3.0), (-52_000, 2.0)):
        x += amp * np.exp(2j * np.pi * (f_center - FC + k_rel * BIN) * t + 1j * k_rel)
    return x.astype(np.complex64), f_center


@pytest.fixture(scope="module")
def sources(tmp_path_factory):
    x, f_center = scene((1 << 21) + 12_345)                       # three overlap-save chunks
    path = tmp_path_factory.mktemp("snippet") / "scene.sigmf-data"
    x.astype("<c8").tofile(path)
    return CaptureIQ(path, "cf32_le", RATE, FC), SnippetSource(x, RATE, FC), f_center


@pytest.mark.parametrize("bw,oversample,t0,t1", [(250e3, 2.5, 0.0, None), (250e3, 1.15, 0.0, None), (600e3, 2.0, 0.031, 0.157),
                                                (2e6, 2.5, 0.0, None)])
def test_snippet_extract_matches_capture_extract(sources, bw, oversample, t0, t1):
    cap, snip, f_center = sources
    a, fs_a, ts_a = cap.extract(f_center, bw, oversample, t0, t1)
    b, fs_b, ts_b = snip.extract(f_center, bw, oversample, t0, t1)
    assert (fs_a, len(a), ts_a) == (fs_b, len(b), ts_b)
    assert a.dtype == b.dtype == np.complex64
    q = int(round(RATE / fs_a))
    edge = 32 * q // 2 // q + 8                                    # FIR start-up at both ends
    mid = slice(edge, len(a) - edge)
    err = np.sqrt(np.mean(np.abs(a[mid] - b[mid]) ** 2) / np.mean(np.abs(a[mid]) ** 2))
    assert err < 2e-3, err


def test_snippet_is_an_iq_source_and_refuses_bands_it_lacks(sources):
    cap, snip, f_center = sources
    assert isinstance(snip, IQSource) and isinstance(cap, IQSource)
    assert snip.duration == pytest.approx(len(snip.iq) / RATE) and cap.duration == pytest.approx(cap.n / RATE)
    with pytest.raises(OutOfSpan):
        snip.extract(FC + 4.9e6, 400e3)                            # straddles the upper edge of the snippet
    y, fs, t_start = snip.extract(FC, 9.9e6, 1.0)                  # the whole snippet: no decimation, only the mixer
    assert fs == RATE and t_start == 0.0 and np.array_equal(y, snip.iq)
