"""Reference transmitter of LTE-M on the downlink: an LTE FDD cell whose MIB schedules SIB1-BR, PBCH repeated in half
the cases.

The LTE carrier itself (CRS, PSS / SSS, PBCH with a real MIB, random data) is the lte_downlink test transmitter's
frame builder, reached through the registry (nacw.core.registry: lte_dl_frame_grid / lte_mib_bits / lte_dl_ofdm of
nacw/synth/waveforms/lte_downlink.py, its own encoder independent of the receiver), so LTE-M adds only what is its
own: schedulingInfoSIB1-BR-r13 in 1..18 (TS 36.331; 19..31 are reserved) and the PBCH repetition of TS 36.211 6.6.4
written here from the standard text (Table 6.6.4-1, frame structure type 1, normal CP): every PBCH symbol l of slot 1 of
subframe 0 (its 72 central subcarriers, core REs and CRS) copied into slot n_s', symbol l' of frame n_f - i, except on
REs that already carry CRS there. 15 or 25 RB (repetition does not apply with 6), 1 / 2 / 4 ports, 7.68 MSps, 60 ms.

`overlaps = ("lte_downlink",)`: an LTE-M cell IS an LTE cell, and 30 % of the lte_downlink transmitter's cells schedule
SIB1-BR, so that pair is not a negative for the registry's negative sets; tests/test_wf_lte_m.py tests the real
boundary (lte_m refuses an LTE cell whose MIB says schedulingInfoSIB1-BR = 0 and has no repetition).
"""
from __future__ import annotations

import sys

import numpy as np

from ...core import registry
from ._base import Case, Synth, add_noise, frac_delay, on_power

REPETITION_FDD = {0: ((1, 18, 3), (1, 19, 0), (1, 19, 4), (0, 0, 4)),        # TS 36.211 Table 6.6.4-1, normal CP
                  1: ((1, 18, 4), (1, 19, 1), (1, 19, 5), (0, 1, 4)),
                  2: ((1, 18, 5), (1, 19, 2), (1, 19, 6), (0, 1, 5)),
                  3: ((1, 18, 6), (1, 19, 3), (0, 0, 3), (0, 1, 6))}


def _lte():
    """The lte_downlink test transmitter's module (frame builder, MIB packer, OFDM modulator)."""
    return sys.modules[type(registry.synth("lte_downlink")).__module__]


def _crs_symbol(lp: int, ports: int) -> bool:
    """Does symbol l' of a slot carry CRS (ports 0 / 1 in symbols 0 and 4, ports 2 / 3 in symbol 1)?"""
    return lp in (0, 4) or (lp == 1 and ports == 4)


def add_pbch_repetition(grids: list, pci: int, n_rb: int, ports: int) -> None:
    """In place: the TS 36.211 6.6.4 copies of every frame's PBCH symbols (frame f -> frames f and f - 1)."""
    c0 = 6 * n_rb - 36
    crs_k = (np.arange(72) % 3) == (pci % 3)
    for f in range(len(grids)):
        for l, copies in REPETITION_FDD.items():
            src = grids[f][:, 7 + l, c0: c0 + 72].copy()
            for i, ns, lp in copies:
                if f - i < 0:
                    continue
                dst = grids[f - i][:, 7 * ns + lp, c0: c0 + 72]
                keep = crs_k if _crs_symbol(lp, ports) else np.zeros(72, dtype=bool)
                dst[:, ~keep] = src[:, ~keep]


class LteMSynth(Synth):
    """An LTE FDD carrier announcing LTE-M (MIB schedulingInfoSIB1-BR 1..18), PBCH repeated in half the cases."""

    waveform_id = "lte_m"
    fs = 7.68e6
    fc_hz = 739e6                   # band 12 / 17 downlink (AT&T LTE-M)
    bw_hz = 4.5e6
    max_f_off_hz = 5e3
    max_t_off_s = 2e-3
    duration_s = 0.06
    confirm_expected = True
    verify_min_snr_db = 10.0
    confirm_min_snr_db = 10.0
    overlaps = ("lte_downlink",)

    def frames(self, rng, repetition: bool | None = None, sib1_br: int | None = None):
        L = _lte()
        n_rb = int(rng.choice([15, 25]))
        ports = int(rng.choice([1, 2, 4], p=[0.4, 0.4, 0.2]))
        pci = int(rng.integers(0, 504))
        phich_dur, phich_res = int(rng.integers(0, 2)), int(rng.integers(0, 4))
        sib = int(rng.integers(1, 19)) if sib1_br is None else int(sib1_br)
        rep = bool(rng.random() < 0.5) if repetition is None else bool(repetition)
        sfn0 = int(rng.integers(0, 1024))
        n_frames = 8
        frame_len = int(self.fs * 0.01)
        grids = [L.lte_dl_frame_grid(pci, n_rb, ports, (sfn0 + f) % 1024,
                                     L.lte_mib_bits(n_rb, phich_dur, phich_res, (sfn0 + f) % 1024, sib), rng)
                 for f in range(n_frames)]
        if rep:
            add_pbch_repetition(grids, pci, n_rb, ports)
        sig = np.concatenate([L.lte_dl_ofdm(G) for G in grids], axis=1)
        x = np.zeros(sig.shape[1], dtype=np.complex128)
        for p in range(ports):
            g = float(rng.uniform(0.5, 1.0)) * np.exp(2j * np.pi * rng.random())
            dly = int(rng.integers(1, 5))
            h = np.zeros(dly + 1, dtype=np.complex128)
            h[0], h[dly] = g, g * float(rng.uniform(0.1, 0.3)) * np.exp(2j * np.pi * rng.random())
            x += np.convolve(sig[p], h)[: len(x)]
        start = int(rng.integers(0, frame_len))
        x = x[start: start + int(round(self.duration_s * self.fs))]
        x = (x / np.sqrt(np.mean(np.abs(x) ** 2))).astype(np.complex64)
        frames = [((f * frame_len - start) / self.fs, (sfn0 + f) % 1024) for f in range(n_frames)]
        truth = {"pci": pci, "n_rb": n_rb, "ports": ports, "sib1_br": sib, "pbch_repetition": rep, "frames": frames,
                 "occupied_bw_hz": 12 * n_rb * 15e3, "fc_hz": self.fc_hz}
        return x, truth

    def case(self, rng, snr_db, f_off_hz=None, t_off_s=None, **force) -> Case:
        """Synth.case with the SNR over the occupied bandwidth (and that width as the box)."""
        x, truth = self.frames(rng, **force)
        p_on = on_power(np.asarray(x, dtype=np.complex64))
        f_off = float(rng.uniform(-self.max_f_off_hz, self.max_f_off_hz)) if f_off_hz is None else float(f_off_hz)
        t_off = float(rng.uniform(0.0, self.max_t_off_s)) if t_off_s is None else float(t_off_s)
        d = t_off * self.fs
        n_int = int(d)
        x = frac_delay(np.concatenate([x, np.zeros(8, dtype=np.complex64)]), d - n_int)
        x = np.concatenate([np.zeros(n_int, dtype=np.complex64), x])
        t = np.arange(len(x)) / self.fs
        x = (x * np.exp(2j * np.pi * f_off * t)).astype(np.complex64)
        truth = dict(truth, f_off_hz=f_off, t_off_s=t_off)
        bw = truth["occupied_bw_hz"]
        return Case(add_noise(x, self.fs, bw, snr_db, rng, p_on), self.fs, self.fc_hz, bw, truth, snr_db)

    def check(self, truth, d):
        f = d.fields
        return bool(d.ok and f.get("pci") == truth["pci"] and f.get("sib1_br_scheduling") == truth["sib1_br"]
                    and f.get("dl_bandwidth_rb") == truth["n_rb"] and f.get("tx_ports") == truth["ports"]
                    and f.get("narrowbands") == truth["n_rb"] // 6)


SYNTH = LteMSynth()
