"""Reference transmitter of the LTE downlink: PSS / SSS, CRS and the PBCH carrying a real MIB in an OFDM grid.

lte_sync_overwrite() is the sym_fn of synth.modulators.ofdm that puts PSS and SSS into symbols 6 / 5 of subframes 0
and 5 (FDD, normal CP) (moved unchanged from decode_waveforms.py; the scenes use it).

New (phase 2A): lte_mib_bits() packs a MasterInformationBlock (TS 36.331), lte_pbch_symbols() runs the BCH chain
(CRC-16 with the port mask, tail-biting convolutional code, rate matching: nacw.core.fec.lte_bch), the PBCH
scrambling (c_init = PCI, the 480-bit segment of the frame's SFN mod 4), QPSK and the transmit-diversity layer
mapping / precoding of 2 or 4 ports (TS 36.211 6.3.3.3, 6.3.4.3); lte_dl_frame_grid() fills one 10 ms frame
(FDD, or TDD configuration 2) of every antenna port: CRS (6.10.1), PSS / SSS (6.11, port 0), PBCH (6.6.4, the REs of
4-port CRS skipped) and random QPSK data on every other RE of port 0; lte_dl_ofdm() modulates it (FFT 512 at 7.68 MSps for <= 5 MHz carriers, CP
40 / 36 samples = 160 / 144 Ts). SYNTH (LteDownlinkSynth) is the test transmitter of the stage tests.
"""
from __future__ import annotations

import math

import numpy as np

from ...core.fec.lte_bch import BCH_SEGMENT_BITS, bch_encode, gold_sequence
from ...stage3_demod.waveforms.lte_downlink import (MIB_BANDWIDTHS, N_RB_MAX, crs_v, lte_pss_freq, lte_sss_freq, pbch_re,
                                                    pbch_scrambling)
from ._base import Case, Synth, add_noise, frac_delay, on_power


def lte_sync_overwrite(nid1: int, nid2: int, n_fft: int, scs_hz: float, cp_s: float):
    """For synth.modulators.ofdm(sym_fn=...): a function (symbol index -> {bin: value}) that writes PSS / SSS into
    symbols 6 / 5 of subframes 0 and 5 (FDD, normal CP: 14 symbols per 1 ms subframe, 140 per frame)."""
    pss = lte_pss_freq(nid2)
    sss = {0: lte_sss_freq(nid1, nid2, 0), 5: lte_sss_freq(nid1, nid2, 5)}
    k = np.concatenate([np.arange(-31, 0), np.arange(1, 32)]) % n_fft

    def fn(s: int) -> dict:
        r = s % 140
        if r % 70 == 6:
            return {int(kk): v for kk, v in zip(k, pss)}
        if r % 70 == 5:
            return {int(kk): v for kk, v in zip(k, sss[0 if r < 70 else 5])}
        return {}
    return fn


# ------------------------------------------------------------------------------------------ MIB and PBCH
def lte_mib_bits(n_rb: int, phich_duration: int, phich_resource: int, sfn: int, sib1_br: int = 0,
                 si_unchanged_br: int = 0, part_earfcn: int = 0, spare: int = 0) -> np.ndarray:
    """The 24 MIB bits (TS 36.331 UPER, MSB first): dl-Bandwidth 3, phich-Duration 1, phich-Resource 2, SFN >> 2 (8),
    schedulingInfoSIB1-BR-r13 5, systemInfoUnchanged-BR-r15 1, partEARFCN-r17 3, spare 1."""
    fields = ((MIB_BANDWIDTHS.index(int(n_rb)), 3), (phich_duration, 1), (phich_resource, 2), ((int(sfn) >> 2) & 0xFF, 8),
              (sib1_br, 5), (si_unchanged_br, 1), (part_earfcn, 3), (spare, 1))
    return np.array([(int(v) >> (n - 1 - i)) & 1 for v, n in fields for i in range(n)], dtype=np.uint8)


def lte_pbch_symbols(mib_bits: np.ndarray, pci: int, n_ports: int, sfn: int) -> np.ndarray:
    """(n_ports, 240) complex PBCH values of the frame with this SFN, per antenna port, in RE mapping order."""
    e = bch_encode(mib_bits, n_ports)
    s = int(sfn) % 4
    seg = e[BCH_SEGMENT_BITS * s: BCH_SEGMENT_BITS * (s + 1)].astype(np.float64)
    b = (1.0 - 2.0 * seg) * pbch_scrambling(pci)[BCH_SEGMENT_BITS * s: BCH_SEGMENT_BITS * (s + 1)]   # +-1: bit 0 -> +1
    d = (b[0::2] + 1j * b[1::2]) / math.sqrt(2.0)
    y = np.zeros((n_ports, 240), dtype=np.complex128)
    if n_ports == 1:
        y[0] = d
    elif n_ports == 2:
        x0, x1 = d[0::2], d[1::2]
        y[0, 0::2], y[1, 0::2] = x0, -np.conj(x1)
        y[0, 1::2], y[1, 1::2] = x1, np.conj(x0)
        y /= math.sqrt(2.0)
    else:
        x = [d[j::4] for j in range(4)]
        y[0, 0::4], y[2, 0::4] = x[0], -np.conj(x[1])
        y[0, 1::4], y[2, 1::4] = x[1], np.conj(x[0])
        y[1, 2::4], y[3, 2::4] = x[2], -np.conj(x[3])
        y[1, 3::4], y[3, 3::4] = x[3], np.conj(x[2])
        y /= math.sqrt(2.0)
    return y


def _crs_full(pci: int, ns: int, l: int, n_rb: int) -> np.ndarray:
    c_init = 1024 * (7 * (ns + 1) + l + 1) * (2 * pci + 1) + 2 * pci + 1
    c = gold_sequence(c_init, 4 * N_RB_MAX)
    m = np.arange(2 * n_rb) + N_RB_MAX - n_rb
    return ((1.0 - 2.0 * c[2 * m]) + 1j * (1.0 - 2.0 * c[2 * m + 1])) / math.sqrt(2.0)


TDD_CONFIG_2 = "DSUDDDSUDD"                               # TS 36.211 Table 4.2-2, configuration 2 (US band 41 / CBRS)
TDD_DWPTS_SYMBOLS = 10                                     # special subframe configuration 7, normal CP (Table 4.2-1)


def lte_dl_frame_grid(pci: int, n_rb: int, n_ports: int, sfn: int, mib_bits: np.ndarray, rng, fill: bool = True,
                      duplex: str = "FDD") -> np.ndarray:
    """One radio frame, normal CP: (n_ports, 140 symbols, 12 n_rb subcarriers) complex, subcarrier 0 the lowest
    (DC not counted, as in TS 36.211). FDD: PSS / SSS in symbols 6 / 5 of slots 0 and 10. TDD (configuration 2,
    DSUDDDSUDD, DwPTS of 10 symbols): SSS in the last symbol of subframes 0 / 5, PSS in symbol 2 of subframes 1 / 6,
    the uplink subframes and the GP / UpPTS of the special subframes silent."""
    n_sc = 12 * n_rb
    G = np.zeros((n_ports, 140, n_sc), dtype=np.complex128)
    used = np.zeros((140, n_sc), dtype=bool)
    c0 = n_sc // 2 - 36                                    # first of the central 72 subcarriers
    nid1, nid2 = divmod(int(pci), 3)
    crs_ports = {0: (0, 4), 1: (0, 4), 2: (1,), 3: (1,)}
    for p in range(n_ports):
        for ns in range(20):
            for l in crs_ports[p]:
                k = 6 * np.arange(2 * n_rb) + (crs_v(p, ns, l) + pci % 6) % 6
                G[p, 7 * ns + l, k] = _crs_full(pci, ns, l, n_rb)
                used[7 * ns + l, k] = True
    pss, kc = lte_pss_freq(nid2), c0 + 5 + np.arange(62)
    for sf in (0, 5):
        s_pss, s_sss = (14 * sf + 6, 14 * sf + 5) if duplex == "FDD" else (14 * (sf + 1) + 2, 14 * sf + 13)
        G[0, s_pss, kc] = pss
        G[0, s_sss, kc] = lte_sss_freq(nid1, nid2, sf)
        used[s_pss, c0: c0 + 72] = True
        used[s_sss, c0: c0 + 72] = True
    ls, ks = pbch_re(pci)
    yp = lte_pbch_symbols(mib_bits, pci, n_ports, sfn)
    G[:, 7 + ls, c0 + ks] = yp
    used[7: 9, c0: c0 + 72] |= ((np.arange(72) % 3) == pci % 3)[None, :]      # REs of 4-port CRS: never PBCH
    used[7 + ls, c0 + ks] = True
    if fill:
        free = ~used
        qp = (np.array([1, -1])[rng.integers(0, 2, (int(free.sum()), 2))] @ np.array([1, 1j])) / math.sqrt(2.0)
        G[0][free] = qp
    if duplex == "TDD":
        for sf, kind in enumerate(TDD_CONFIG_2):
            if kind == "U":
                G[:, 14 * sf: 14 * (sf + 1)] = 0
            elif kind == "S":
                G[:, 14 * sf + TDD_DWPTS_SYMBOLS: 14 * (sf + 1)] = 0
    return G


LTE_SYNTH_FS = 7.68e6
LTE_SYNTH_NFFT = 512
LTE_SYNTH_CP = (40, 36)                                    # 160 / 144 Ts at 7.68 MSps


def lte_dl_ofdm(G: np.ndarray, n_fft: int = LTE_SYNTH_NFFT, cp=LTE_SYNTH_CP) -> np.ndarray:
    """OFDM modulation of (ports, symbols, n_sc) grids (normal CP pattern per slot): (ports, samples), unit RE power
    -> unit power per used subcarrier fraction."""
    P, S, n_sc = G.shape
    bins = np.concatenate([np.arange(-(n_sc // 2), 0), np.arange(1, n_sc // 2 + 1)]) % n_fft
    X = np.zeros((P, S, n_fft), dtype=np.complex128)
    X[:, :, bins] = G
    t = np.fft.ifft(X, axis=-1) * math.sqrt(n_fft)
    parts = []
    for s in range(S):
        c = cp[0] if s % 7 == 0 else cp[1]
        parts.append(np.concatenate([t[:, s, -c:], t[:, s]], axis=1))
    return np.concatenate(parts, axis=1)


# ------------------------------------------------------------------------------------------ test transmitter
class LteDownlinkSynth(Synth):
    """An LTE carrier (FDD, or TDD configuration 2 in a quarter of the cases) of 6 / 15 / 25 RB (1.4 / 3 / 5 MHz) at
    7.68 MSps with 1, 2 or 4 CRS ports, a random PCI, MIB (PHICH configuration, SIB1-BR scheduling, SFN advancing
    per frame), fully loaded with random QPSK data; each port
    through its own static channel (complex gain and a weak echo inside the CP). 60 ms starting at a random point of
    a frame; the SNR is over the occupied bandwidth (12 n_rb x 15 kHz)."""

    waveform_id = "lte_downlink"
    fs = LTE_SYNTH_FS
    fc_hz = 751e6                   # band 13 downlink centre (EARFCN 5230)
    bw_hz = 4.5e6                   # nominal box (25 RB); a case uses its own occupied width
    max_f_off_hz = 5e3
    max_t_off_s = 2e-3
    duration_s = 0.06
    confirm_expected = True
    verify_min_snr_db = 10.0
    confirm_min_snr_db = 10.0

    def frames(self, rng):
        n_rb = int(rng.choice([6, 15, 25]))
        ports = int(rng.choice([1, 2, 4], p=[0.4, 0.4, 0.2]))
        pci = int(rng.integers(0, 504))
        phich_dur, phich_res = int(rng.integers(0, 2)), int(rng.integers(0, 4))
        sib1_br = int(rng.integers(1, 32)) if rng.random() < 0.3 else 0
        sfn0 = int(rng.integers(0, 1024))
        duplex = "TDD" if rng.random() < 0.25 else "FDD"
        n_frames = 8
        frame_len = int(self.fs * 0.01)
        sig = np.zeros((ports, n_frames * frame_len), dtype=np.complex128)
        for f in range(n_frames):
            sfn = (sfn0 + f) % 1024
            mib = lte_mib_bits(n_rb, phich_dur, phich_res, sfn, sib1_br)
            sig[:, f * frame_len: (f + 1) * frame_len] = lte_dl_ofdm(lte_dl_frame_grid(pci, n_rb, ports, sfn, mib, rng, duplex=duplex))
        x = np.zeros(sig.shape[1], dtype=np.complex128)
        for p in range(ports):
            g = float(rng.uniform(0.5, 1.0)) * np.exp(2j * np.pi * rng.random())
            dly = int(rng.integers(1, 5))
            h = np.zeros(dly + 1, dtype=np.complex128)
            h[0], h[dly] = g, g * float(rng.uniform(0.1, 0.3)) * np.exp(2j * np.pi * rng.random())
            x += np.convolve(sig[p], h)[: len(x)]
        start = int(rng.integers(0, frame_len))
        n_out = int(round(self.duration_s * self.fs))
        x = x[start: start + n_out]
        x = (x / np.sqrt(np.mean(np.abs(x) ** 2))).astype(np.complex64)
        frames = [((f * frame_len - start) / self.fs, (sfn0 + f) % 1024) for f in range(n_frames)]
        truth = {"pci": pci, "nid1": pci // 3, "nid2": pci % 3, "n_rb": n_rb, "ports": ports, "duplex": duplex,
                 "phich_duration": ("normal", "extended")[phich_dur], "phich_resource": ("1/6", "1/2", "1", "2")[phich_res],
                 "sib1_br": sib1_br, "frames": frames, "occupied_bw_hz": 12 * n_rb * 15e3, "fc_hz": self.fc_hz}
        return x, truth

    def case(self, rng, snr_db, f_off_hz=None, t_off_s=None) -> Case:
        """Synth.case with the SNR over this carrier's occupied bandwidth (and that width as the box)."""
        x, truth = self.frames(rng)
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
        if not (d.ok and f.get("pci") == truth["pci"] and f.get("dl_bandwidth_rb") == truth["n_rb"]
                and f.get("tx_ports") == truth["ports"] and f.get("phich_duration") == truth["phich_duration"]
                and f.get("phich_resource") == truth["phich_resource"] and f.get("sib1_br_scheduling") == truth["sib1_br"]
                and f.get("duplex") == truth["duplex"]):
            return False
        t = float(f.get("frame_start_s", -1.0)) - truth["t_off_s"]
        near = [sfn for t0, sfn in truth["frames"] if abs(t - t0) < 2e-4]
        return bool(near) and near[0] == f.get("sfn")


SYNTH = LteDownlinkSynth()
