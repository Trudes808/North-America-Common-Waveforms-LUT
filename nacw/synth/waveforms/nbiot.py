"""Test transmitter for nbiot: an NB-IoT downlink anchor carrier (TS 36.211 10.2) with NPSS, NSSS, NPBCH (MIB-NB, 1 or 2
ports), NRS and random QPSK in the other subframes, generated at 1.92 MSps about its own centre and shifted to a
carrier offset with a continuous oscillator (so every symbol carries the phase 2 pi f t of its start, as on air), then
resampled to the case rate. The receive side and the constants are nacw/core/lte/nbiot.py.

    x, truth = nbiot_anchor(pci, n_frames, nf0, mib_bits, ports, rng)   # 1.92 MSps baseband, unit power
"""
from __future__ import annotations

import numpy as np

from ...core.fec.gf2 import crc_value
from ...core.fec.lte_bch import TBCC, rm_conv_tx
from ...core.lte import nbiot as nb
from ._base import Case, Synth, add_noise, frac_delay, resample_complex

FS_BASE = 1.92e6
NF = 128


def npbch_bits(mib, ports: int, pci: int) -> np.ndarray:
    """34 MIB-NB bits -> the 1600 scrambled NPBCH bits of one 64-frame period (8 blocks of 200)."""
    a = np.asarray(mib, dtype=np.uint8).reshape(1, -1)
    crc = int(crc_value(a, 0x1021, 16)[0]) ^ nb.CRC_MASK[ports]
    c = np.concatenate([a[0], np.array([(crc >> (15 - i)) & 1 for i in range(16)], dtype=np.uint8)])
    e = rm_conv_tx(TBCC.encode(c, tail_biting=True), 1600)
    return e ^ nb.gold_sequence(pci, 1600).astype(np.uint8)


def sfbc(d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """TS 36.211 6.3.4.3, 2 ports (without the 1 / sqrt 2): port 0 (x0, x1, ...), port 1 (-x1*, x0*, ...)."""
    x0, x1 = d[0::2], d[1::2]
    p0 = np.stack([x0, x1], axis=1).reshape(-1)
    p1 = np.stack([-np.conj(x1), np.conj(x0)], axis=1).reshape(-1)
    return p0, p1


def nbiot_anchor(pci: int, n_frames: int, nf0: int, mib, ports: int, rng, h=None):
    """n_frames frames of an anchor carrier from frame number nf0: the time signal (1.92 MSps) received through the
    per-port gains h (default 1 and, with 2 ports, a random second port), and the RE grids are not kept."""
    st, cp0, cp = nb.subframe_layout(NF)
    SF = 1920
    h = np.array([1.0, 0.0]) if h is None else np.asarray(h)
    grids = np.zeros((2, n_frames, 10, 14, 12), dtype=np.complex128)                # per port
    nrs_pos, nrs_val = nb.nrs(pci)
    bits = npbch_bits(mib, ports, pci)
    res = nb.npbch_res(pci)
    rot = nb.npbch_rotation(pci)
    d_npss = nb.NPSS_D
    for f in range(n_frames):
        nf = nf0 + f
        for s in range(10):
            G = np.zeros((2, 14, 12), dtype=np.complex128)
            if s == 5:
                G[0, 3:14, :11] = nb.NPSS_S[:, None] * d_npss[None, :]      # the synchronisation signals: port 0 only
            elif s == 9 and nf % 2 == 0:                                       # (the same on two ports could cancel)
                G[0, 3:14, :] = nb.nsss_sequence(pci, ((nf // 2) % 4) / 4).reshape(11, 12)
            else:
                if s == 0:
                    b = (nf % 64) // 8
                    blk = bits[200 * b: 200 * b + 200]
                    d = ((1 - 2.0 * blk[0::2]) + 1j * (1 - 2.0 * blk[1::2])) / np.sqrt(2)
                    if ports == 2:
                        p0, p1 = sfbc(d)
                        y = np.stack([p0, p1]) / np.sqrt(2)
                    else:
                        y = np.stack([d, np.zeros_like(d)])
                    y = y * rot[nf % 8][None, :]
                    for p in range(2):
                        G[p].reshape(-1)[res] = y[p]
                else:
                    q = rng.integers(0, 4, (14, 12))
                    data = np.exp(1j * (np.pi / 4 + np.pi / 2 * q))
                    data[:3] = 0.0                       # the LTE control region (in-band / guard-band rules: unused)
                    G[0] = data / (np.sqrt(2) if ports == 2 else 1.0)
                    if ports == 2:
                        G[1] = np.roll(data, 1, axis=1) / np.sqrt(2)
                for p in range(ports):
                    G[p].reshape(-1)[nrs_pos[1 - p]] = 0.0
                    G[p].reshape(-1)[nrs_pos[p]] = nrs_val[p]
            grids[:, f, s] = G
    # OFDM about the anchor's own centre: subcarrier k at (k - 6) bins (the half-subcarrier offset is a fixed shift)
    out = np.zeros(n_frames * 10 * SF, dtype=np.complex128)
    rx = h[0] * grids[0] + h[1] * grids[1]
    for f in range(n_frames):
        for s in range(10):
            base = (f * 10 + s) * SF
            for l in range(14):
                X = np.zeros(NF, dtype=np.complex128)
                X[(np.arange(12) - 6) % NF] = rx[f, s, l]
                u = np.fft.ifft(X) * np.sqrt(NF)
                c = cp0 if l in (0, 7) else cp
                out[base + st[l] - c: base + st[l]] = u[-c:]
                out[base + st[l]: base + st[l] + NF] = u
    return out.astype(np.complex64)


class NbiotSynth(Synth):
    """One anchor carrier per case (0.45 s: 45 frames, at least 4 whole NPBCH blocks), PCI random, 1 or 2 ports, MIB-NB
    random (guardband or standalone mode), carrier offset up to +-400 kHz from the case centre (a guard-band anchor sits
    hundreds of kHz to MHz from the LTE centre), random timing. The box is the anchor (200 kHz) and the SNR is over its
    180 kHz."""

    waveform_id = "nbiot"
    fs = 3.84e6
    fc_hz = 755.5e6
    bw_hz = 180e3
    max_f_off_hz = 400e3
    max_t_off_s = 0.01
    duration_s = 0.45
    verify_min_snr_db = 10.0
    confirm_min_snr_db = 10.0

    def frames(self, rng):
        pci = int(rng.integers(0, 504))
        ports = int(rng.choice([1, 2]))
        nf0 = int(rng.integers(0, 1024))
        mib = rng.integers(0, 2, nb.MIB_BITS).astype(np.uint8)
        mib[16:18] = (1, 0) if rng.random() < 0.5 else (1, 1)          # guardband or standalone
        mib[18:] = 0
        if mib[17] == 0:
            mib[18:20] = rng.integers(0, 2, 2)                          # guardband: the raster offset
        h = np.array([1.0, 0.0]) if ports == 1 else np.exp(2j * np.pi * rng.random(2)) * np.array([1.0, rng.uniform(0.3, 1.0)])
        x = nbiot_anchor(pci, int(round(self.duration_s * 100)), nf0, mib, ports, rng, h)
        truth = {"pci": pci, "ports": ports, "nf0": nf0, "mib": mib.tolist(),
                 "operation_mode": nb.parse_mib_nb(mib)["operation_mode"]}
        return x, truth

    def case(self, rng, snr_db, f_off_hz=None, t_off_s=None):
        x, truth = self.frames(rng)
        x = resample_complex(x, FS_BASE, self.fs)
        p_on = float(np.mean(np.abs(x) ** 2))
        f_off = float(rng.uniform(-self.max_f_off_hz, self.max_f_off_hz)) if f_off_hz is None else float(f_off_hz)
        t_off = float(rng.uniform(0.0, self.max_t_off_s)) if t_off_s is None else float(t_off_s)
        d = t_off * self.fs
        x = frac_delay(np.concatenate([x, np.zeros(8, dtype=np.complex64)]), d - int(d))
        x = np.concatenate([np.zeros(int(d), dtype=np.complex64), x])
        x = (x * np.exp(2j * np.pi * f_off * np.arange(len(x)) / self.fs)).astype(np.complex64)
        truth = dict(truth, f_off_hz=f_off, t_off_s=t_off)
        return Case(add_noise(x, self.fs, self.bw_hz, snr_db, rng, p_on), self.fs, self.fc_hz, 200e3, truth, snr_db)

    def check(self, truth, d):
        f = d.fields
        return bool(d.ok and f.get("pci") == truth["pci"] and f.get("ports") == truth["ports"]
                    and f.get("operation_mode") == truth["operation_mode"])


SYNTH = NbiotSynth()
