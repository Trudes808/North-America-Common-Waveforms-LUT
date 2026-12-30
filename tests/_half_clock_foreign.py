"""Foreign signals for the half-clock ids (tests/test_wf_dsrc_80211p.py): LTE and NR carriers of 10 and 20 MHz, wider than the library's test transmitters send by themselves, built from their
own grids and modulators at 30.72 MSps; and the nearest approach of a cut to the L-LTF tests of the shared Wi-Fi front end."""
from __future__ import annotations

from contextlib import contextmanager
from unittest import mock

import numpy as np

from nacw.core.dsp import ofdm_rx
from nacw.core.wifi import ppdu
from nacw.synth.waveforms import lte_downlink, lte_ul, nr_fr1_dl, nr_ul
from nacw.synth.waveforms._base import add_noise, on_power

FS = 30.72e6
RB_LTE, RB_NR = {10: 50, 20: 100}, {(10, 15e3): 52, (20, 15e3): 106, (10, 30e3): 24, (20, 30e3): 51}


def _symbol(nfft: int, half: float):
    """The transmitters' own symbol sum (tones k - N / 2 + half), by a transform: at 1200 tones the sum itself takes seconds a subframe."""
    def fn(a, cp):
        n, t = len(a), np.arange(-cp, nfft)
        f = np.zeros(nfft, complex)
        f[(np.arange(n) - n // 2) % nfft] = a
        return (np.fft.ifft(f) * nfft)[t % nfft] * np.exp(2j * np.pi * half * t / nfft)
    return fn


def carrier(kind: str, mhz: int, rng, seconds: float = 0.02) -> np.ndarray:
    """A clean carrier (or one terminal's bursts on it) `mhz` wide at FS, centred on the carrier."""
    if kind == "lte_downlink":
        frames = [lte_downlink.lte_dl_ofdm(lte_downlink.lte_dl_frame_grid(int(rng.integers(504)), RB_LTE[mhz], 1, f, lte_downlink.lte_mib_bits(RB_LTE[mhz], 0, 1, f), rng), 2048, (160, 144))[0]
                  for f in range(int(np.ceil(seconds / 0.01)))]
        x = np.concatenate(frames)
    elif kind == "lte_ul":
        n = RB_LTE[mhz]
        with mock.patch.multiple(lte_ul, NFFT=2048, CP=(160, 144), N_RB_UL=n, sc_fdma_symbol=_symbol(2048, 0.5)):
            m = int(rng.choice([k for k in (12, 24, 25, 36, 48, 64, 75, 96) if k <= n - 2]))
            rb0, pci, order = int(rng.integers(1, n - m)), int(rng.integers(504)), int(rng.choice([2, 4, 6]))
            x = np.zeros(int(seconds * FS), complex)
            for sf in sorted(rng.choice(int(seconds * 1e3), 4, replace=False).tolist()):
                x[sf * 30720: (sf + 1) * 30720] = lte_ul.subframe(pci, sf % 10, rb0, m, False, False, 0, 0, rng, order, None)[0]
    elif kind == "nr_ul":
        scs = float(rng.choice([15e3, 30e3]))
        n, nfft = RB_NR[(mhz, scs)], round(FS / scs)
        with mock.patch.multiple(nr_ul, NFFT=nfft, ofdm_symbol=_symbol(nfft, 0.0)):
            m = int(rng.choice([k for k in (8, 16, 20, 24, 36, 48, 50, 96) if k <= n]))
            rb0, pci, form = int(rng.integers(0, n - m + 1)), int(rng.integers(1008)), str(rng.choice(["dft-s", "cp-ofdm"]))
            slot = round(FS * 1e-3 * 15e3 / scs)
            cps = [144 * nfft // 2048 + (16 * nfft // 2048 * round(scs / 15e3) if s % (7 * round(scs / 15e3)) == 0 else 0) for s in range(14)]
            x = np.zeros(int(seconds * FS), complex)
            for k in rng.choice(len(x) // slot, 4, replace=False).tolist():
                g, _ = nr_ul.slot_grid(form, n, rb0, m, pci, k % 10, 2, (11,), 0, False, 4, rng)
                s = np.concatenate([nr_ul.ofdm_symbol(g[i], cps[i]) for i in range(14)])[:slot]
                x[k * slot: k * slot + len(s)] = s
    else:
        name = str(rng.choice(["tdd30", "fdd15"]))
        cfg = dict(nr_fr1_dl.CONFIGS[name])
        cfg.update(n_rb=RB_NR[(mhz, cfg["scs"])], nfft=2 * cfg["nfft"], cp=2 * cfg["cp"])
        sy = nr_fr1_dl.NrFr1DlSynth()
        sy.fs = FS
        with mock.patch.multiple(nr_fr1_dl, FS=FS, CP_EXTRA=16, CONFIGS={name: cfg}):
            x, _ = sy.frames(rng, kind=name, seconds=seconds)
    return np.asarray(x, np.complex64)


def cellular(kind: str, mhz: int, seed: int, snr_db: float, off_hz: float) -> np.ndarray:
    """The carrier in noise (SNR over 0.9 of its width, while on), `off_hz` from the centre, at FS."""
    rng = np.random.default_rng(seed)
    x = carrier(kind, mhz, rng)
    return add_noise((x * np.exp(2j * np.pi * off_hz / FS * np.arange(len(x)))).astype(np.complex64), FS, 0.9e6 * mhz, snr_db, rng, on_power(x))


@contextmanager
def approach():
    """Collects, for every plateau the front end synchronises, (lag-64 correlation of the two long symbols, share of the channel's energy within 16 taps): both must reach 0.7."""
    out: dict = {"lag64": [], "compact": []}
    lag, comp = ofdm_rx.lag_cfo, ppdu.channel_compactness

    def lag_(*a, **k):
        r = lag(*a, **k)
        out["lag64"] += np.asarray(r[1]).tolist()
        return r

    def comp_(*a, **k):
        r = comp(*a, **k)
        out["compact"] += np.asarray(r).tolist()
        return r
    with mock.patch.object(ofdm_rx, "lag_cfo", lag_), mock.patch.object(ppdu, "channel_compactness", comp_):
        yield out


def nearest(a: dict) -> tuple:
    """(the largest over the plateaus of the lesser of the two statistics, that plateau's two values, plateaus synchronised)."""
    if not a["lag64"]:
        return 0.0, (0.0, 0.0), 0
    both = np.minimum(a["lag64"], a["compact"])
    i = int(np.argmax(both))
    return float(both[i]), (a["lag64"][i], a["compact"][i]), len(both)
