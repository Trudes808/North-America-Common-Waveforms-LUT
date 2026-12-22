"""tools/live_look.py without a radio: the port check tells a carrier from the receiver's own shape, the drawn looks are
real rates with the target inside the usable band."""
from __future__ import annotations

import numpy as np
import pytest

from nacw.core.sigmf_io import _DTYPES  # noqa: F401
from tests._helpers import ota_root
from tools import live_look as ll

RATE, FC = 50e6, 751e6


def noise(n, rng):
    return (rng.standard_normal(n) + 1j * rng.standard_normal(n)).astype(np.complex64) * 1e-3


def shaped(x, gain):
    X = np.fft.fft(x)
    f = np.fft.fftfreq(len(x), 1 / RATE)
    return np.fft.ifft(X * gain(f)).astype(np.complex64)


@pytest.fixture(scope="module")
def deaf():
    """A deaf port: noise with a smooth hump about the tuned centre (+7 dB, 24 MHz wide), as seen on the N320."""
    rng = np.random.default_rng(1)
    return shaped(noise(1 << 21, rng), lambda f: 10 ** (7.5 * np.exp(-(np.abs(f) / 13e6) ** 4) / 20))


@pytest.mark.parametrize("kind,width", [("plateau", 3e6), ("plateau", 1e5), ("burst", 10e6)])
def test_a_deaf_port_hears_nothing(deaf, kind, width):
    assert ll.blocks(deaf, FC, RATE, kind, width) == []


def test_a_carrier_a_station_and_bursts_are_heard(deaf):
    rng = np.random.default_rng(2)
    n = len(deaf)
    t = np.arange(n) / RATE
    lte = shaped(noise(n, rng) * 4, lambda f: (np.abs(f - 7e6) < 4.5e6).astype(float))
    got = ll.blocks(deaf + lte, FC, RATE, "plateau", 3e6)
    assert got and min(abs(0.5 * (lo + hi) - FC - 7e6) for lo, hi, _ in got) < 6e6
    fm = 5e-3 * np.exp(1j * (2 * np.pi * -12e6 * t + 5 * np.sin(2 * np.pi * 15e3 * t))).astype(np.complex64)
    assert any(lo < FC - 12e6 < hi for lo, hi, _ in ll.blocks(deaf + fm, FC, RATE, "plateau", 1e5))
    wifi = shaped(noise(n, rng) * 12, lambda f: (np.abs(f + 8e6) < 8.5e6).astype(float)) * (np.mod(t, 0.02) < 2e-3)
    assert ll.blocks(deaf + wifi, FC, RATE, "burst", 10e6)


def test_drawn_looks_are_real_rates_near_the_target():
    rng = np.random.default_rng(3)
    offs = []
    for k in range(60):
        fc, rate = ll.draw_look(rng, 889e6, "n320", k)
        assert rate in ll.rates_of("n320") and rate >= 50e6
        off = abs(889e6 - fc) / rate
        assert 0.019 < off < 0.401
        offs.append(off)
        if k % 3 == 2:
            assert off > 0.319
    assert max(offs) > 0.38 and min(offs) < 0.1
    assert [round(r / 1e6, 2) for r in ll.rates_of("x310")] == [50.0, 66.67, 100.0, 200.0]


@pytest.mark.data
@pytest.mark.parametrize("capture,kind,width", [("n320_cell700_downlink_726-758MHz_c742M_r31p25M_g40_ch1", "plateau", 3e6),
                                                ("n320_fm_broadcast_69-119MHz_wide_c94M_r50M_g40_ch1", "plateau", 1e5),
                                                ("n320_cell850_downlink_850-900MHz_offcentre_c875M_r50M_g55_ch1", "plateau", 3e6),
                                                ("n320_ism2g4_2411-2473MHz_c2442M_r61p44M_g50_ch0", "burst", 10e6)])
def test_ports_that_had_antennas_are_heard(capture, kind, width):
    from tools.wideband_looks import look_from_meta
    from nacw.core.capture import CaptureIQ
    root = ota_root()
    if root is None or not (root / capture).is_dir():
        pytest.skip(f"{capture} not here")
    x = look_from_meta(root / capture / f"{capture}.sigmf-meta", "OTA", root / capture)
    cap = CaptureIQ(root / capture / f"{capture}.sigmf-data", "ci16_le", x.rate, x.fc)
    assert ll.blocks(cap.read(0, int(0.2 * x.rate)) / 32768, x.fc, x.rate, kind, width, ll.SPURS["n320"])
