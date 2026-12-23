"""Reference transmitter of the NR FR1 downlink: an NR carrier with SS/PBCH blocks carrying a real MIB.

Written from the standard text, apart from the shared primitives (the PSS / SSS / PBCH DM-RS sequences and SSB
resource layout of nacw.core.seq.nr, checked against srsRAN in phase 3E, the Gold sequence of nacw.core.seq.gold, and
the polar encoder nacw.core.fec.polar.encode_pbch, checked against Sionna's 5G polar vectors). The PBCH payload chain
(MIB packing, TS 38.212 7.1.1 payload generation and interleaver, 7.1.2 scrambling, TS 38.211 7.3.3.1 bit
scrambling, QPSK) and the OFDM signal generation are this file's own code, not the receiver's
(nacw/core/nr/pbch.py), so the round trip tests the receiver against an independent reading of the standard.

Two configurations, half the cases each:
  * TDD n77-like: 30 kHz, case C, L_max 8, 24 RB (8.64 MHz) at 3.75 GHz, pattern DDDSUUDDDD (S: 12 DL symbols), the
    SSB half a subcarrier off the carrier grid in a quarter of the cases (k_SSB odd);
  * FDD n71-like: 15 kHz, case A, L_max 4, 52 RB (9.36 MHz) at 634.5 MHz.
At 15.36 MSps (FFT 512 / 1024, normal CP 36 / 72 samples, +8 on the first symbol of every 0.5 ms), each symbol with
the upconversion phase of TS 38.211 5.4 (the carrier phase restarts every symbol: a receiver must not assume phase
continuity from one symbol to the next; the on-air cells showed it). SSB bursts every
20 ms in the frames of even SFN (half-frame 0, or 1 in a fifth of the cases), a random subset of the L_max beams each
with its own complex gain, random QPSK on every other RE (none in the SSB's resource blocks during SSB symbols), a
weak echo inside the CP. 50 ms per case, starting at a random point of a 20 ms period.

`long_case` is a TDD carrier for the search that averages the block over the recording (nacw/core/nr/accumulate.py): 0.4 s or more, the block on the
synchronisation raster, one beam, any period of TS 38.213 4.1, and a clock off by some tenths of a ppm that moves carrier and timing together.

MIB (TS 38.331 MIB, BCCH-BCH-Message): choice 1 (0 = mib), systemFrameNumber 6 (MSBs), subCarrierSpacingCommon 1,
ssb-SubcarrierOffset 4 (k_SSB LSBs), dmrs-TypeA-Position 1, pdcch-ConfigSIB1 8, cellBarred 1 (0 = barred),
intraFreqReselection 1 (0 = allowed), spare 1 = 24 bits, MSB first. Second source of the layout: srsRAN_4G
asn1 / pbch_msg_nr (the catalog record nr_fr1_dl lists the same fields).
"""
from __future__ import annotations

import math

import numpy as np

from ...core.fec.polar import NR_PBCH_PAYLOAD_G, encode_pbch
from ...core.seq import nr
from ...core.seq.gold import gold_c
from ._base import Case, Synth, add_noise, frac_delay, on_power

FS = 15.36e6
CONFIGS = {
    "tdd30": dict(scs=30e3, n_rb=24, nfft=512, cp=36, fc=3750.24e6, case="C", l_max=8, first=(2, 8), slots_per_hf=10),
    "fdd15": dict(scs=15e3, n_rb=52, nfft=1024, cp=72, fc=634.5e6, case="A", l_max=4, first=(2, 8), slots_per_hf=5),
}
CP_EXTRA = 8                   # 16 kappa Tc at 15.36 MSps
TDD_PATTERN = "DDDSUUDDDD"     # 0.5 ms slots of one 5 ms period
S_DL_SYMBOLS = 12


# ------------------------------------------------------------------------------------------ MIB and PBCH payload
def mib_bits(sfn: int, scs_common: int, k_ssb: int, dmrs_pos: int, pdcch_sib1: int, barred: int, intra: int) -> np.ndarray:
    """The 24 BCCH-BCH bits a_0..a_23 (choice bit 0 = mib, then the MIB, MSB first)."""
    fields = ((0, 1), ((sfn >> 4) & 0x3F, 6), (scs_common, 1), (k_ssb & 0xF, 4), (dmrs_pos, 1), (pdcch_sib1, 8),
              (barred, 1), (intra, 1), (0, 1))
    return np.array([(int(v) >> (n - 1 - i)) & 1 for v, n in fields for i in range(n)], dtype=np.uint8)


def pbch_payload(mib: np.ndarray, sfn: int, hrf: int, k_ssb: int, l_max: int) -> np.ndarray:
    """TS 38.212 7.1.1: the 8 timing bits after the 24 BCCH-BCH bits and the interleaver G(j) -> 32 bits a."""
    A = 24
    abar = list(int(b) for b in mib) + [(sfn >> 3) & 1, (sfn >> 2) & 1, (sfn >> 1) & 1, sfn & 1, hrf]
    if l_max == 64:
        raise NotImplementedError("FR2")
    abar += [(k_ssb >> 4) & 1, 0, 0]          # MSB of k_SSB, reserved, PDCCH repetition off
    G = np.asarray(NR_PBCH_PAYLOAD_G)
    a = np.zeros(32, dtype=np.uint8)
    j_sfn, j_hrf, j_ssb, j_other = 0, 10, 11, 14
    for i, bit in enumerate(abar):
        if 1 <= i <= 6 or A <= i <= A + 3:     # SFN bits: the 6 MSBs in the MIB, the 4 LSBs added here
            a[G[j_sfn]] = bit
            j_sfn += 1
        elif i == A + 4:
            a[G[j_hrf]] = bit
        elif A + 5 <= i <= A + 7:
            a[G[j_ssb]] = bit
            j_ssb += 1
        else:
            a[G[j_other]] = bit
            j_other += 1
    return a


def pbch_scramble_payload(a: np.ndarray, pci: int, sfn: int) -> np.ndarray:
    """TS 38.212 7.1.2: a'_i = a_i + s_i; s_i = 0 on the half-frame bit and the 2nd / 3rd SFN LSBs (L_max 4 / 8: no SSB
    index bits in the payload), else c(j + v M), M = A - 3 = 29, v from (3rd, 2nd) SFN LSB, c_init = PCI."""
    G = np.asarray(NR_PBCH_PAYLOAD_G)
    keep = {int(G[10]), int(G[7]), int(G[8])}  # half frame (j 10), SFN 3rd LSB (j 7), 2nd LSB (j 8)
    v = 2 * ((sfn >> 2) & 1) + ((sfn >> 1) & 1)
    M = 29
    c = np.asarray(gold_c(pci, M * 4 + 32))
    out = a.copy()
    j = 0
    for i in range(32):
        if i in keep:
            continue
        out[i] ^= c[j + v * M]
        j += 1
    return out


def pbch_symbols(pci: int, sfn: int, hrf: int, ssb_index: int, l_max: int, mib: np.ndarray, k_ssb: int) -> np.ndarray:
    """432 PBCH QPSK symbols of one SSB: payload, scrambling, CRC-24C + polar (512, 56) + rate matching to 864, the
    TS 38.211 7.3.3.1 scrambling with c(i + v 864) (v = SSB index 2 / 3 LSBs), QPSK (TS 38.211 5.1.3)."""
    a = pbch_scramble_payload(pbch_payload(mib, sfn, hrf, k_ssb, l_max), pci, sfn)
    e = np.asarray(encode_pbch(a[None, :]))[0]
    v = ssb_index & (3 if l_max == 4 else 7)
    c = np.asarray(gold_c(pci, 864, offset=864 * v))
    b = (e ^ c).astype(np.float64)
    return ((1 - 2 * b[0::2]) + 1j * (1 - 2 * b[1::2])) / math.sqrt(2.0)


# ------------------------------------------------------------------------------------------ OFDM
def symbol_cps(cfg: dict, n_sym: int) -> np.ndarray:
    per = 7 * int(round(cfg["scs"] / 15e3))
    return np.array([cfg["cp"] + (CP_EXTRA if s % per == 0 else 0) for s in range(n_sym)])


def upconversion_phase(cfg: dict, n_sym: int, f0: float) -> np.ndarray:
    """TS 38.211 5.4: every symbol l is upconverted with exp(j 2 pi f0 (t - t_start,l - N_CP,l Tc)), the phase restarting
    at each symbol; seen through a continuous receiver LO that is a factor exp(-j 2 pi f0 (t_start,l + N_CP,l Tc)) per
    symbol, t_start,l counted from the start of its 1 ms subframe."""
    cps = symbol_cps(cfg, n_sym)
    per_sub = 14 * int(round(cfg["scs"] / 15e3))
    t = np.zeros(n_sym)
    for s in range(n_sym):
        if s % per_sub:
            t[s] = t[s - 1] + (cps[s - 1] + cfg["nfft"]) / FS
    return np.exp(-2j * np.pi * ((f0 * (t + cps / FS)) % 1.0))


def ofdm(cfg: dict, X: np.ndarray, half: np.ndarray | None = None, f0: float | None = None) -> np.ndarray:
    """(n_sym, n_sc) grid -> samples. `half` (n_sym, n_sc) values sent half a subcarrier up (a 30 kHz SSB with k_SSB
    odd): a continuous tone over the CP and the useful part, phase origin at each symbol's useful start. With `f0`,
    the per-symbol upconversion phase of TS 38.211 5.4."""
    nfft, n_sym, n_sc = cfg["nfft"], X.shape[0], X.shape[1]
    bins = (np.arange(n_sc) - n_sc // 2) % nfft
    cps = symbol_cps(cfg, n_sym)
    rot = upconversion_phase(cfg, n_sym, f0) if f0 is not None else np.ones(n_sym)
    out = []
    for s in range(n_sym):
        F = np.zeros(nfft, dtype=np.complex128)
        F[bins] = X[s]
        t = np.fft.ifft(F) * math.sqrt(nfft)
        seg = np.concatenate([t[-cps[s]:], t])
        if half is not None and np.any(half[s]):
            Fh = np.zeros(nfft, dtype=np.complex128)
            Fh[bins] = half[s]
            th = np.fft.ifft(Fh) * math.sqrt(nfft)
            n = np.arange(-cps[s], nfft)
            seg = seg + th[n % nfft] * np.exp(1j * np.pi * n / nfft)
        out.append(seg * rot[s])
    return np.concatenate(out)


class NrFr1DlSynth(Synth):
    """An NR carrier (TDD 30 kHz case C or FDD 15 kHz case A) with SSB bursts; see the module docstring."""

    waveform_id = "nr_fr1_dl"
    fs = FS
    fc_hz = CONFIGS["tdd30"]["fc"]
    bw_hz = 8.64e6
    max_f_off_hz = 5e3
    max_t_off_s = 1e-3
    duration_s = 0.05
    confirm_expected = True
    verify_min_snr_db = 10.0
    confirm_min_snr_db = 10.0

    def frames(self, rng, kind: str | None = None, beams=None, half_shift: bool | None = None, pci: int | None = None,
               k_off: int | None = None, period_ms: int = 20, seconds: float | None = None):
        """(x, truth); `kind`, `beams` (SSB indices sent), `half_shift` and `pci` force those choices (tests); `k_off`: the block's first subcarrier,
        `period_ms`: the burst period (20: frames of even SFN), `seconds`: the length instead of duration_s."""
        kind = kind or ("tdd30" if rng.random() < 0.5 else "fdd15")
        cfg = CONFIGS[kind]
        scs, nfft = cfg["scs"], cfg["nfft"]
        n_sc = 12 * cfg["n_rb"]
        mu = int(round(scs / 15e3)) - 1 if scs == 30e3 else 0
        sym_per_slot = 14
        slots_per_frame = 10 * 2 ** mu
        n_sym_frame = sym_per_slot * slots_per_frame
        pci = int(rng.integers(0, 1008)) if pci is None else int(pci)
        l_max = cfg["l_max"]
        hrf = int(rng.random() < 0.2)
        n_beams = int(rng.integers(1, l_max + 1))
        beams = np.sort(rng.choice(l_max, n_beams, replace=False)) if beams is None else np.sort(np.asarray(beams))
        hs = bool(scs == 30e3 and rng.random() < 0.25)
        half_shift = hs if half_shift is None else bool(half_shift and scs == 30e3)
        # SSB placement: subcarrier 0 of the SSB at carrier subcarrier k_off (whole RBs + a remainder)
        k_drawn = int(rng.integers(0, n_sc - 240 - (1 if half_shift else 0) + 1))
        k_off = k_drawn if k_off is None else int(k_off)
        k_ssb = (2 * (k_off % 12) + (1 if half_shift else 0)) if scs == 30e3 else (k_off % 12)
        k_ssb %= 24
        mibf = dict(scs_common=int(rng.integers(0, 2)), dmrs_pos=int(rng.integers(0, 2)), pdcch_sib1=int(rng.integers(0, 256)),
                    barred=int(rng.integers(0, 2)), intra=int(rng.integers(0, 2)))
        sfn0 = int(rng.integers(0, 1024))
        seconds = self.duration_s if seconds is None else float(seconds)
        n_frames = max(7, int(math.ceil(100 * seconds)) + 2)
        first_syms = np.array([b + 14 * k for k in range(l_max // 2) for b in cfg["first"]])
        beam_gain = rng.uniform(0.5, 1.0, l_max) * np.exp(2j * np.pi * rng.random(l_max))
        data_gain = float(rng.uniform(0.6, 1.0)) * np.exp(2j * np.pi * rng.random())
        frames_out, truth_frames = [], []
        rb0, rb1 = k_off // 12, (k_off + 240 + (1 if half_shift else 0) - 1) // 12
        for f in range(n_frames):
            sfn = (sfn0 + f) % 1024
            X = np.zeros((n_sym_frame, n_sc), dtype=np.complex128)
            Xh = np.zeros((n_sym_frame, n_sc), dtype=np.complex128) if half_shift else None
            q = (rng.choice([-1.0, 1.0], X.shape) + 1j * rng.choice([-1.0, 1.0], X.shape)) / math.sqrt(2.0)
            X[:] = data_gain * q
            ssb_here = sfn % max(period_ms // 10, 1) == 0
            mib = mib_bits(sfn, mibf["scs_common"], k_ssb, mibf["dmrs_pos"], mibf["pdcch_sib1"], mibf["barred"], mibf["intra"])
            if ssb_here:
                for i, hf in [(i, h) for h in ((0, 1) if period_ms == 5 else (hrf,)) for i in beams]:
                    s0 = hf * n_sym_frame // 2 + int(first_syms[i])
                    X[s0: s0 + 4, 12 * rb0: 12 * (rb1 + 1)] = 0               # rate matching around the SSB's RBs
                    ibar = int(i) + 4 * hf if l_max == 4 else int(i)
                    sym = pbch_symbols(pci, sfn, hf, int(i), l_max, mib, k_ssb)
                    blk = np.asarray(nr.ssb_grid(pci, ibar, pbch=sym)) * beam_gain[i]
                    (Xh if half_shift else X)[s0: s0 + 4, k_off: k_off + 240] = blk
            if kind == "tdd30":
                for slot, typ in enumerate(TDD_PATTERN * 2):
                    a = slot * sym_per_slot
                    if typ == "U":
                        X[a: a + 14] = 0
                        if Xh is not None:
                            Xh[a: a + 14] = 0
                    elif typ == "S":
                        X[a + S_DL_SYMBOLS: a + 14] = 0
            frames_out.append(ofdm(cfg, X, Xh, f0=cfg["fc"]))
            truth_frames.append(sfn)
        sig = np.concatenate(frames_out)
        dly = int(rng.integers(1, 6))
        h = np.zeros(dly + 1, dtype=np.complex128)
        h[0], h[dly] = 1.0, float(rng.uniform(0.1, 0.3)) * np.exp(2j * np.pi * rng.random())
        sig = np.convolve(sig, h)[: len(sig)]
        frame_len = int(round(0.01 * self.fs))
        start = int(rng.integers(0, 2 * frame_len))
        n_out = int(round(seconds * self.fs))
        x = sig[start: start + n_out]
        x = (x / np.sqrt(np.mean(np.abs(x) ** 2))).astype(np.complex64)
        frames = [((f * frame_len - start) / self.fs, (sfn0 + f) % 1024) for f in range(n_frames)]
        # frequency of the SSB centre (subcarrier 120) relative to the carrier centre
        f_ssb = (k_off + 120 - n_sc // 2 + (0.5 if half_shift else 0.0)) * scs
        truth = {"pci": pci, "kind": kind, "scs_hz": scs, "l_max": l_max, "hrf": hrf, "ssb_indices": [int(b) for b in beams],
                 "half_shift": half_shift, "k_ssb": k_ssb, "frames": frames, "ssb_offset_hz": f_ssb,
                 "occupied_bw_hz": n_sc * scs, "mib": mibf, "fc_hz": cfg["fc"]}
        return x, truth

    def case(self, rng, snr_db, f_off_hz=None, t_off_s=None, kind: str | None = None, **force) -> Case:
        """Synth.case with the SNR over this carrier's occupied bandwidth (that width as the box) and the case
        centred on its configuration's carrier (3.75 GHz TDD or 634.5 MHz FDD)."""
        x, truth = self.frames(rng, kind, **force)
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
        return Case(add_noise(x, self.fs, bw, snr_db, rng, p_on), self.fs, truth["fc_hz"], bw, truth, snr_db)

    def long_case(self, rng, snr_db, seconds: float = 0.5, period_ms: int = 20, clock_ppm: float = 0.35, pci: int | None = None, beam: int | None = None) -> Case:
        """A TDD carrier of `seconds` with its block on the raster position fc, at `snr_db` over the carrier's width (module docstring). At -8 dB a block
        alone does not show; averaged it does. `clock_ppm`: how far the receiver's clock is behind the cell's."""
        n_sc = 12 * CONFIGS["tdd30"]["n_rb"]
        x, truth = self.frames(rng, "tdd30", beams=[int(rng.integers(0, 8)) if beam is None else beam], half_shift=False, pci=pci,
                               k_off=n_sc // 2 - 120, period_ms=period_ms, seconds=seconds * (1 + 5e-6) + 1e-4)
        p_on = on_power(np.asarray(x, dtype=np.complex64))
        n = int(round(seconds * self.fs))
        t = np.arange(n) * (1 - 1e-6 * clock_ppm)                              # what the receiver's sample n reads, in the cell's samples
        i = t.astype(np.int64)
        a = (t - i).astype(np.float32)
        # cubic (Catmull-Rom) between samples: the carrier fills 0.56 of the rate, its error is far below the noise of these cases
        p = [x[np.clip(i + k, 0, len(x) - 1)] for k in (-1, 0, 1, 2)]
        y = p[1] + 0.5 * a * (p[2] - p[0] + a * (2 * p[0] - 5 * p[1] + 4 * p[2] - p[3] + a * (3 * (p[1] - p[2]) + p[3] - p[0])))
        f_off = 1e-6 * clock_ppm * truth["fc_hz"]
        y = (y * np.exp(2j * np.pi * f_off * np.arange(n) / self.fs)).astype(np.complex64)
        truth = dict(truth, f_off_hz=f_off, t_off_s=0.0, clock_ppm=clock_ppm, period_ms=period_ms)
        bw = truth["occupied_bw_hz"]
        return Case(add_noise(y, self.fs, bw, snr_db, rng, p_on), self.fs, truth["fc_hz"], bw, truth, snr_db)

    def check(self, truth, d):
        """PCI, MIB fields, SSB indices found within those sent, and the SFN of the reported frame start."""
        f = d.fields
        if not (d.ok and f.get("pci") == truth["pci"] and f.get("scs_hz") == truth["scs_hz"]):
            return False
        m = truth["mib"]
        if not (f.get("scs_common") == m["scs_common"] and f.get("dmrs_type_a_position") == (2 + m["dmrs_pos"])
                and f.get("pdcch_config_sib1") == m["pdcch_sib1"] and f.get("cell_barred") == bool(m["barred"] == 0)
                and f.get("k_ssb") == truth["k_ssb"]):
            return False
        if not set(f.get("ssb_indices", [])) <= set(truth["ssb_indices"]):
            return False
        t = float(f.get("frame_start_s", -1.0)) - truth["t_off_s"]
        near = [sfn for t0, sfn in truth["frames"] if abs(t - t0) < 2e-4]
        return bool(near) and near[0] == f.get("sfn")


SYNTH = NrFr1DlSynth()
