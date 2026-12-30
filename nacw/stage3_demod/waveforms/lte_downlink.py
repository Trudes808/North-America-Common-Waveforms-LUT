"""LTE downlink: the PBCH -> MIB with its CRC-16 (proof), on top of the PSS / SSS cell identity of the verifier.

Stage-3 demodulator. It takes the verifier's result (stage2_verify/waveforms/lte_downlink.py: the 1.92 MSps band, the
PSS positions, PCI, duplex, 10 ms frame timing, carrier offset) and, without searching again, decodes the PBCH of every
radio frame in the record (TS 36.211 6.6, 36.212 5.3.1):

  * FFT (128 points, 2 samples inside the CP) of symbols 0-4 of slot 1 and 1 / 4 of slot 0 of subframe 0, carrier
    offset removed; the central 72 subcarriers;
  * channel estimate from the CRS (TS 36.211 6.10.1: Gold sequence c_init = 2^10 (7 (ns + 1) + l + 1)(2 PCI + 1) +
    2 PCI + 1, m' = 104..115 for the central 6 RB whatever the bandwidth, k = 6 m + (v + PCI mod 6) mod 6; ports 0 / 1
    in symbols 0 / 4, ports 2 / 3 in symbol 1), least squares at the pilots, averaged over the symbols around the PBCH,
    smoothed [1 2 1] / 4 over the 3-subcarrier pilot grid and interpolated in frequency (a static channel over 1 ms);
  * the 240 PBCH REs of a frame (symbols 0-3 of slot 1, 72 subcarriers, the REs of the CRS of 4 ports skipped in
    symbols 0 and 1) detected under the three antenna hypotheses: 1 port (matched filter), 2 ports (SFBC, TS 36.211
    6.3.4.3: port 0 sends (x0, x1), port 1 (-x1*, x0*) on RE pairs), 4 ports (SFBC + FSTD: ports 0 / 2 on REs 4i, 4i+1,
    ports 1 / 3 on 4i+2, 4i+3); QPSK soft bits;
  * for each of the 4 positions of the frame in the 40 ms period (SFN mod 4): descrambling with the PCI sequence
    (c_init = PCI, 1920 bits, segment 480 (SFN mod 4)), rate de-matching with soft combining of the 4 repetitions of
    the 120-bit circular buffer, tail-biting Viterbi (K 7, 133 / 171 / 165), CRC-16 with the mask of the hypothesis
    (nacw.core.fec.lte_bch). 12 hypotheses per frame.

Integrity: a frame passes when its CRC-16 checks under (ports, SFN mod 4); the claim is the largest set of n_ok frames
that pass under ONE global hypothesis (port mask, SFN mod 4 of the first frame: 12 hypotheses) with consecutive SFNs
and the same MIB content. Under noise the decodes of different frames are independent, so P <= 12 C(F, n_ok) 2^-16 n_ok
for F frames decoded: integrity_bits = 16 n_ok - log2(12 C(F, n_ok) x cells tried x carriers tried)
(`integrity_bits(16 n_ok, ways, 1)`). When fewer than 2 single frames pass, the frames of each 40 ms period are
soft-combined under each global hypothesis (one CRC check per period, ~3 dB per doubling; -5 dB instead of 0 dB) and
the claim counts periods: P <= 12 C(periods, n) 2^-16n + 12 C(F, 2) 2^-32 (the union with the single-frame procedure).
`ok` needs n_ok >= 2 (one CRC-16 among 12 F checks proves little); two frames out of six give 24.5 bits, so a 60 ms
record with two good frames confirms; ten of ten (100 ms on air) give 156 bits. The content consistency is an extra
test, not counted. Cells: the verifier hands over up to 4 verified cells of the carrier (strongest PSS first); they
are decoded in turn until one passes, and every cell decoded multiplies the hypotheses. Payload: the MIB is broadcast
in the clear (payload CLEAR when decoded); there is no encryption indicator at the PHY (user data is ciphered at PDCP,
which is not reached). Depth: D1 PSS / SSS identity, D4 MIB decoded (payload state: clear broadcast).

Events (phase 5F): one per CRC-16 pass of the claim, placed in the record: a frame of the single-frame claim (its
subframe 0, the PBCH and the CRS around it, 1 ms) or, when soft-combined, a 40 ms period (from the subframe 0 of its
first combined frame to that of its last); the central 72 subcarriers (1.08 MHz) at the carrier and its measured
offset; bits 16; identity the cell (PCI, NID1, NID2, duplex, MIB bandwidth, ports). `mib_check` turns any subset into
(16 n - log2(ways x cells x carriers), n >= 2, False) with the frames, periods, cells and carriers of the whole decode
in `search`: the same formula as the claim (`ways` = 12 C(F, n), or the combined union form).

MIB fields (TS 36.331, 24 bits MSB first): dl-Bandwidth 3 (n6, n15, n25, n50, n75, n100), phich-Duration 1, phich-
Resource 2 (1/6, 1/2, 1, 2), systemFrameNumber 8 (the 8 MSBs; the 2 LSBs are the frame's place in the 40 ms period),
schedulingInfoSIB1-BR-r13 5, systemInfoUnchanged-BR-r15 1, partEARFCN-r17 3 (choice + 2 bits), spare 1.
Sources: TS 36.211 V19.3.0 6.6, 6.3.3.3, 6.3.4.3, 6.10.1, 7.1.2, 7.2; TS 36.212 V19.3.0 5.1.1, 5.1.3.1, 5.1.4.2,
5.3.1; TS 36.331 V19.4.0 MasterInformationBlock; srsRAN_4G pbch.c / precoding.c / refsignal_dl.c (second source).
"""
from __future__ import annotations

import math
import time
from functools import lru_cache

import numpy as np

from ...core.backend import to_host
from ...core.fec.lte_bch import (BCH_A, BCH_E_NORMAL_CP, BCH_SEGMENT_BITS, TBCC_GENERATORS, bch_crc_ports, bch_decode,
                                  bch_derate, gold_sequence)
from ...core.events import span_event
from ...core.memo import copy_result, source_memo
from ...core.types import DemodResult, OutOfSpan, Payload
from ...stage2_verify.waveforms import lte_downlink as s2
from ..base import Demodulator, integrity_bits, usable_handoff

WAVEFORM_ID = s2.WAVEFORM_ID

# the sync constants live in the verifier; re-exported here (nacw/synth/scenes.py and the tests import them from here)
LTE_FS = s2.LTE_FS
LTE_N = s2.LTE_N
LTE_CP = s2.LTE_CP
LTE_SYM = s2.LTE_SYM
LTE_HALF_FRAME = s2.LTE_HALF_FRAME
LTE_FRAME = s2.LTE_FRAME
LTE_M_TO_NID1 = s2.LTE_M_TO_NID1
CENTRE_RULE = s2.CENTRE_RULE
lte_pss_freq = s2.lte_pss_freq
lte_place_center = s2.lte_place_center
lte_pss_time = s2.lte_pss_time
lte_sss_m0m1 = s2.lte_sss_m0m1
lte_sss_freq = s2.lte_sss_freq
lte_candidates = s2.lte_candidates
_mseq, _S, _C, _Z = s2._mseq, s2._S, s2._C, s2._Z

N_RB_MAX = 110
MIB_BANDWIDTHS = (6, 15, 25, 50, 75, 100)
PHICH_RESOURCES = ("1/6", "1/2", "1", "2")
SC72_BINS = np.concatenate([np.arange(-36, 0), np.arange(1, 37)])          # FFT bins of the central 72 subcarriers
PBCH_SLOT = 1                                                               # slot 1 of subframe 0
GLOBAL_HYPOTHESES = 12                                                      # 3 port masks x 4 positions in 40 ms
MIN_FRAMES_OK = 2


def symbol_start(ns: int, l: int) -> int:
    """Useful-part start (1.92 MSps samples from the frame start) of symbol l of slot ns, normal CP."""
    return s2.LTE_SLOT * ns + s2.LTE_CP0 + s2.LTE_SYM * l


# ------------------------------------------------------------------------------------------ reference signals
@lru_cache(maxsize=8192)
def lte_crs_centre(pci: int, ns: int, l: int, n_cp: int = 1) -> np.ndarray:
    """CRS values r_{l,ns}(m') of the central 6 RB (m' = 104..115), TS 36.211 6.10.1.1."""
    c_init = 1024 * (7 * (ns + 1) + l + 1) * (2 * pci + 1) + 2 * pci + n_cp
    c = gold_sequence(c_init, 4 * N_RB_MAX)
    m = np.arange(104, 116)
    r = ((1.0 - 2.0 * c[2 * m]) + 1j * (1.0 - 2.0 * c[2 * m + 1])) / math.sqrt(2.0)
    r.setflags(write=False)
    return r


def crs_v(port: int, ns: int, l: int) -> int:
    if port == 0:
        return 0 if l == 0 else 3
    if port == 1:
        return 3 if l == 0 else 0
    if port == 2:
        return 3 * (ns % 2)
    return 3 + 3 * (ns % 2)


def crs_subcarriers(pci: int, port: int, ns: int, l: int) -> np.ndarray:
    """Indices 0..71 of the central-72 subcarriers that carry the CRS of `port` in symbol l of slot ns."""
    return 6 * np.arange(12) + (crs_v(port, ns, l) + pci % 6) % 6


CRS_SYMBOLS = {0: ((0, 4), (1, 0), (1, 4)), 1: ((0, 4), (1, 0), (1, 4)), 2: ((0, 1), (1, 1)), 3: ((0, 1), (1, 1))}


@lru_cache(maxsize=1024)
def pbch_re(pci: int) -> tuple[np.ndarray, np.ndarray]:
    """(symbol l of slot 1, subcarrier 0..71) of the 240 PBCH REs in mapping order (k first, then l)."""
    ls, ks = [], []
    for l in range(4):
        for k in range(72):
            if l < 2 and k % 3 == pci % 3:
                continue
            ls.append(l)
            ks.append(k)
    out = (np.array(ls), np.array(ks))
    for a in out:
        a.setflags(write=False)
    return out


@lru_cache(maxsize=1024)
def pbch_scrambling(pci: int) -> np.ndarray:
    """1 - 2 c(i), i = 0..1919 (TS 36.211 6.6.1, c_init = PCI, reset when SFN mod 4 = 0)."""
    c = 1.0 - 2.0 * gold_sequence(pci, BCH_E_NORMAL_CP)
    c.setflags(write=False)
    return c


# ------------------------------------------------------------------------------------------ PBCH detection
def _grid(x: np.ndarray, f0: int, cfo: float, fs: float) -> dict:
    """{(ns, l): (72,) received values} of the symbols needed for one frame starting at sample f0."""
    keys = [(0, 1), (0, 4), (1, 0), (1, 1), (1, 2), (1, 3), (1, 4)]
    st = np.array([f0 + symbol_start(ns, l) - s2.FFT_BACKOFF for ns, l in keys])
    Y = s2._windows(x, st, cfo, fs)[:, SC72_BINS % LTE_N]
    return {k: Y[i] for i, k in enumerate(keys)}


def channel_estimate(Y: dict, pci: int, port: int) -> np.ndarray:
    """(72,) channel of `port` on the central subcarriers from its CRS around the PBCH (static over the subframe)."""
    acc = np.zeros(72, dtype=np.complex128)
    cnt = np.zeros(72)
    for ns, l in CRS_SYMBOLS[port]:
        k = crs_subcarriers(pci, port, ns, l)
        acc[k] += Y[(ns, l)][k] * np.conj(lte_crs_centre(pci, ns, l))
        cnt[k] += 1
    kk = np.flatnonzero(cnt)
    h = acc[kk] / cnt[kk]
    w = np.convolve(np.ones(len(h)), [1, 2, 1], mode="same")
    h = np.convolve(h, [1, 2, 1], mode="same") / w                      # [1 2 1] / 4 over the pilot grid
    f = SC72_BINS.astype(float)                                          # physical bins (DC skipped)
    return np.interp(f, f[kk], h.real) + 1j * np.interp(f, f[kk], h.imag)


def pbch_detect(Y: dict, pci: int) -> dict[int, np.ndarray]:
    """QPSK soft bits (480,) of the frame's PBCH (positive = 1) under the 1-, 2- and 4-port hypotheses."""
    ls, ks = pbch_re(pci)
    r = np.array([Y[(1, l)][k] for l, k in zip(ls, ks)])
    H = {p: channel_estimate(Y, pci, p)[ks] for p in range(4)}
    out = {}
    d1 = np.conj(H[0]) * r
    # 2 ports, SFBC on RE pairs (2i, 2i+1): x0 = h00* r0 + h11 r1*, x1 = -h10 r0* + h01* r1 (srsRAN precoding.c)
    r0, r1 = r[0::2], r[1::2]
    h00, h01, h10, h11 = H[0][0::2], H[0][1::2], H[1][0::2], H[1][1::2]
    d2 = np.empty(240, dtype=np.complex128)
    d2[0::2] = np.conj(h00) * r0 + h11 * np.conj(r1)
    d2[1::2] = -h10 * np.conj(r0) + np.conj(h01) * r1
    # 4 ports: ports 0 / 2 on REs (4i, 4i+1), ports 1 / 3 on (4i+2, 4i+3)
    q = [r[j::4] for j in range(4)]
    g0, g2, g1, g3 = H[0][0::4], H[2][0::4], H[1][2::4], H[3][2::4]
    d4 = np.empty(240, dtype=np.complex128)
    d4[0::4] = np.conj(g0) * q[0] + g2 * np.conj(q[1])
    d4[1::4] = -g2 * np.conj(q[0]) + np.conj(g0) * q[1]
    d4[2::4] = np.conj(g1) * q[2] + g3 * np.conj(q[3])
    d4[3::4] = -g3 * np.conj(q[2]) + np.conj(g1) * q[3]
    for ports, d in ((1, d1), (2, d2), (4, d4)):
        soft = np.empty(480)
        soft[0::2] = -d.real                                              # QPSK: bit 0 -> +1 / sqrt 2
        soft[1::2] = -d.imag
        out[ports] = soft
    return out


PORT_MODES = (1, 2, 4)


def pbch_soft120(soft: dict[int, np.ndarray], pci: int) -> np.ndarray:
    """De-rate-matched soft values (3 port modes, 4 positions in 40 ms, 120) of one frame: descrambled with the
    segment of each SFN mod 4, the 4 repetitions of the circular buffer combined."""
    scr = pbch_scrambling(pci).reshape(4, BCH_SEGMENT_BITS)
    return np.stack([bch_derate(soft[p][None, :] * scr) for p in PORT_MODES])


def _crc_pass(soft120: np.ndarray, ports: int):
    bits, _ = bch_decode(soft120)
    return bits[:BCH_A].copy() if bch_crc_ports(bits, ports=(ports,)) else None


def pbch_decode_frame(soft: dict[int, np.ndarray], pci: int) -> list[tuple[int, int, np.ndarray]]:
    """Every (ports, SFN mod 4, 24 MIB bits) hypothesis of one frame whose CRC-16 passes (12 decodes)."""
    S = pbch_soft120(soft, pci)
    out = []
    for i, ports in enumerate(PORT_MODES):
        for s in range(4):
            a = _crc_pass(S[i, s], ports)
            if a is not None:
                out.append((ports, s, a))
    return out


def mib_fields(a: np.ndarray, sfn_lsb: int) -> dict:
    """The MIB (TS 36.331) of 24 bits, MSB first; SFN completed with its 2 LSBs."""
    v = lambda i, n: int("".join(str(int(b)) for b in a[i: i + n]), 2)   # noqa: E731
    bw = v(0, 3)
    part = v(20, 3)
    return {"dl_bandwidth_rb": MIB_BANDWIDTHS[bw] if bw < 6 else None, "phich_duration": ("normal", "extended")[v(3, 1)],
            "phich_resource": PHICH_RESOURCES[v(4, 2)], "sfn": (v(6, 8) << 2) | int(sfn_lsb),
            "sib1_br_scheduling": v(14, 5), "system_info_unchanged_br": bool(v(19, 1)),
            "part_earfcn": {"choice": ("spare", "earfcn-LSB")[part >> 2], "bits": part & 3}, "spare": v(23, 1),
            "mib_hex": f"{v(0, 24):06X}"}


# ------------------------------------------------------------------------------------------ decode
def _content_key(mf: dict) -> tuple:
    return (mf["dl_bandwidth_rb"], mf["phich_duration"], mf["phich_resource"], mf["sib1_br_scheduling"])


def pbch_mib(x: np.ndarray, fs: float, cell: dict) -> dict:
    """The PBCH of every complete frame of one cell (x host at 1.92 MSps).

    Single frames first: 12 hypotheses per frame; the claim is the largest set of frames passing under one global
    hypothesis (ports, SFN of the first frame) with the same MIB content; P <= 12 C(F, n) 2^-16n. When fewer than 2
    frames pass, the frames of each 40 ms period are soft-combined under each global hypothesis (one CRC check per
    period and hypothesis; ~3 dB per doubling) and the claim is the number of periods passing; the union bound of
    both procedures sets the hypothesis count. Returns the counts, `check_bits`, `ways` (2^check_bits x the bound) and
    the MIB of the first passing frame."""
    starts = mib_starts(cell, len(x))
    pci, F = cell["pci"], len(starts)
    if not F:
        return mib_claims(starts, [], fs, None, None)
    js = [(f0 - starts[0]) // LTE_FRAME for f0 in starts]
    S = np.stack([pbch_soft120(pbch_detect(_grid(x, f0, cell["cfo_hz"], fs), pci), pci) for f0 in starts])   # (F, 3, 4, 120)
    return mib_claims(starts, js, fs, lambda jf, i, s, ports: _crc_pass(S[jf, i, s], ports),
                      lambda members, i, ss, ports: _crc_pass(S[members, i, ss].sum(axis=0), ports))


def mib_starts(cell: dict, n: int) -> list[int]:
    """The frame starts (1.92 MSps samples) of a cell whose PBCH and CRS lie inside a record of n samples."""
    need_lo, need_hi = symbol_start(0, 1) - s2.FFT_BACKOFF, symbol_start(1, 4) + LTE_N
    return [f for f in s2.frame_starts(cell) if f + need_lo >= 0 and f + need_hi <= n]


def mib_claims(starts: list, js: list, fs: float, single, combined) -> dict:
    """pbch_mib's claims from its decodes: single(jf, i, s, ports) -> 24 MIB bits or None (the frame jf's decode under
    port mode i and SFN mod 4 = s), combined(members, i, ss, ports) -> the same for the soft sum of those frames (phase
    8F2: the host computes them as it goes; the device path looks up decodes made in one batch beforehand)."""
    F = len(starts)
    out = {"frames": F, "crc_pass": 0, "n_ok": 0, "combined": False, "check_bits": 0, "ways": 1}
    if not F:
        return out
    groups: dict = {}
    for jf, j in enumerate(js):
        for i, ports in enumerate(PORT_MODES):
            for s in range(4):
                a = single(jf, i, s, ports)
                if a is None:
                    continue
                out["crc_pass"] += 1
                mf = mib_fields(a, s)
                groups.setdefault((ports, (mf["sfn"] - j) % 1024) + _content_key(mf), {})[j] = mf
    best = max(groups.items(), key=lambda kv: len(kv[1]), default=None)
    n_single = len(best[1]) if best else 0
    if n_single < MIN_FRAMES_OK and F >= 2:
        # soft combining inside each 40 ms period, under each of the 12 global hypotheses (SFN mod 4 of frame 0)
        cgroups: dict = {}
        n_periods = 0
        for i, ports in enumerate(PORT_MODES):
            for s0 in range(4):
                per: dict = {}
                for jf, j in enumerate(js):
                    per.setdefault((s0 + j) // 4, []).append(jf)
                n_periods = max(n_periods, len(per))
                for c, members in per.items():
                    a = combined(members, i, [(s0 + js[m]) % 4 for m in members], ports)
                    if a is None:
                        continue
                    j0 = js[members[0]]
                    mf = mib_fields(a, (s0 + j0) % 4)
                    if (mf["sfn"] - j0) % 4 != s0 % 4:
                        continue
                    cgroups.setdefault((ports, (mf["sfn"] - j0) % 1024) + _content_key(mf), {})[j0] = (mf, [js[m] for m in members])
        cbest = max(cgroups.items(), key=lambda kv: len(kv[1]), default=None)
        n_comb = len(cbest[1]) if cbest else 0
        if n_comb > n_single:
            (ports, sfn0, *_), periods = cbest
            j_first = min(periods)
            out.update({"periods": n_periods, "starts": starts,
                        "pass_frames": [sorted(p[1]) for _, p in sorted(periods.items())]})
            out.update({"n_ok": n_comb, "combined": True, "check_bits": 16 * n_comb, "mib": periods[j_first][0],
                        "tx_ports": ports, "sfn_frame0": sfn0, "frame_start_s": round((starts[0] + LTE_FRAME * j_first) / fs, 6),
                        "mib_frames": sorted(j for p in periods.values() for j in p[1]),
                        # P <= 12 C(periods, n) 2^-16n (combined) + 12 C(F, 2) 2^-32 (the single-frame claim it replaces)
                        "ways": GLOBAL_HYPOTHESES * math.comb(n_periods, n_comb)
                        + GLOBAL_HYPOTHESES * math.comb(F, MIN_FRAMES_OK) * 2 ** (16 * n_comb - 16 * MIN_FRAMES_OK)})
            return out
    if best:
        (ports, sfn0, *_), frames = best
        j_first = min(frames)
        out.update({"starts": starts, "pass_frames": [[j] for j in sorted(frames)]})
        out.update({"n_ok": n_single, "check_bits": 16 * n_single, "ways": GLOBAL_HYPOTHESES * math.comb(F, n_single),
                    "mib": frames[j_first], "tx_ports": ports, "sfn_frame0": sfn0, "mib_frames": sorted(frames),
                    "frame_start_s": round((starts[0] + LTE_FRAME * j_first) / fs, 6)})
    return out


# ------------------------------------------------------------------------------------------ many cells at once (phase 8F2)
# The device engine's batched PBCH: every frame of every cell of every emission handed to demod_many in one pass:
# the 7 symbols of each frame (FFT windows of the record on the device, complex128 as _grid), the channel of each
# port (CRS least squares, [1 2 1] smoothing and linear interpolation as channel_estimate: one precomputed linear map
# per PCI and port), the three antenna hypotheses (pbch_detect), descrambling and de-rate-matching (pbch_soft120),
# then the single-frame decodes AND the soft-combined ones of every 40 ms period (computed whether the host would need
# them or not) in ONE tail-biting Viterbi batch (core.fec.viterbi_batch.viterbi_tailbiting, float32 path metrics: the
# 8S coder package measured it equal to ConvCode's float64 decoder on 2000 BCH words at 6, 2, 0 and -2 dB, 2 of 2000
# differing at -4 dB where ConvCode itself fails), CRC-16 with each hypothesis' port mask on the device, ONE read of
# the pass flags and MIB bits; the claims are pbch_mib's (mib_claims) from those decodes, on the host.
SYMBOL_KEYS = ((0, 1), (0, 4), (1, 0), (1, 1), (1, 2), (1, 3), (1, 4))


@lru_cache(maxsize=1024)
def _channel_maps(pci: int) -> np.ndarray:
    """(4, 72, 7 x 72) complex128: channel_estimate(Y, pci, port) = A[port] @ Y.reshape(-1) for the 7 symbols of
    SYMBOL_KEYS (pilots times conj(CRS) averaged per subcarrier, [1 2 1] / 4 over the pilot grid, linear interpolation
    over the 72 subcarriers, flat outside the pilots: np.interp)."""
    out = np.zeros((4, 72, len(SYMBOL_KEYS) * 72), dtype=np.complex128)
    f = SC72_BINS.astype(float)
    for port in range(4):
        avg = np.zeros((72, len(SYMBOL_KEYS) * 72), dtype=np.complex128)
        cnt = np.zeros(72)
        for ns, l in CRS_SYMBOLS[port]:
            k = crs_subcarriers(pci, port, ns, l)
            q = SYMBOL_KEYS.index((ns, l))
            avg[k, q * 72 + k] += np.conj(lte_crs_centre(pci, ns, l))
            cnt[k] += 1
        kk = np.flatnonzero(cnt)
        Ak = avg[kk] / cnt[kk][:, None]                                  # (n_p, 504): h at the pilots
        n_p = len(kk)
        sm = np.zeros((n_p, n_p))
        for i in range(n_p):
            for d, wgt in ((-1, 1.0), (0, 2.0), (1, 1.0)):
                if 0 <= i + d < n_p:
                    sm[i, i + d] = wgt
        sm /= np.convolve(np.ones(n_p), [1, 2, 1], mode="same")[:, None]
        it = np.zeros((72, n_p))
        for a in range(72):                                              # np.interp(f, f[kk], .)
            x = f[a]
            if x <= f[kk[0]]:
                it[a, 0] = 1.0
            elif x >= f[kk[-1]]:
                it[a, -1] = 1.0
            else:
                j = int(np.searchsorted(f[kk], x, side="right")) - 1
                t = (x - f[kk[j]]) / (f[kk[j + 1]] - f[kk[j]])
                it[a, j], it[a, j + 1] = 1.0 - t, t
        out[port] = it @ sm @ Ak
    out.setflags(write=False)
    return out


@lru_cache(maxsize=1024)
def _pbch_flat(pci: int) -> np.ndarray:
    """The 240 PBCH REs (pbch_re) as indices into the (7 x 72) symbols of SYMBOL_KEYS, and their subcarriers."""
    ls, ks = pbch_re(pci)
    q = np.array([SYMBOL_KEYS.index((1, int(l))) for l in ls])
    a = np.stack([q * 72 + ks, ks]).astype(np.int64)
    a.setflags(write=False)
    return a


def pbch_mib_rows(jobs: list) -> list[dict]:
    """pbch_mib of every job (x (n,) the 1.92 MSps record on the device, fs, cell) at once (see above)."""
    from ...core.backend import xp_of
    from ...core.fec.gf2 import bits_to_uint, crc_value
    from ...core.fec.lte_bch import CRC_MASKS, CRC16_POLY, rm_conv_positions
    from ...core.fec.viterbi_batch import viterbi_tailbiting
    from ...core.lte import rows as R
    out: list = [None] * len(jobs)
    plan = []                                                            # (job, starts, js)
    for j, (x, fs, cell) in enumerate(jobs):
        starts = mib_starts(cell, int(x.shape[0]))
        if not starts:
            out[j] = mib_claims([], [], fs, None, None)
            continue
        plan.append((j, starts, [(f0 - starts[0]) // LTE_FRAME for f0 in starts]))
    if not plan:
        return out
    xp = xp_of(jobs[plan[0][0]][0])
    P = len(plan)
    Fm = max(len(p[1]) for p in plan)
    # the frames' 7 symbols, one gather and FFT per record length
    Y = xp.zeros((P, Fm, len(SYMBOL_KEYS), 72), dtype=xp.complex128)
    off = np.array([symbol_start(ns, l) - s2.FFT_BACKOFF for ns, l in SYMBOL_KEYS], dtype=np.int64)
    jj = xp.arange(LTE_N)
    kb = xp.asarray(SC72_BINS % LTE_N)
    for grp in R.groups([int(jobs[p[0]][0].shape[0]) for p in plan]):
        X = R.stack([jobs[plan[g][0]][0] for g in grp])
        st = np.zeros((len(grp), Fm, len(SYMBOL_KEYS)), dtype=np.int64)
        for r, g in enumerate(grp):
            s_ = np.asarray(plan[g][1], dtype=np.int64)
            st[r, : len(s_)] = s_[:, None] + off[None, :]
        idx = xp.asarray(st)[..., None] + jj                              # (G, Fm, 7, 128)
        idx = xp.clip(idx, 0, int(X.shape[1]) - 1)
        cfo = xp.asarray(np.array([float(jobs[plan[g][0]][2]["cfo_hz"]) for g in grp]))
        fs = float(jobs[plan[grp[0]][0]][1])
        w = X[xp.arange(len(grp))[:, None, None, None], idx] * xp.exp(-2j * np.pi * cfo[:, None, None, None] * idx / fs)
        Y[xp.asarray(np.asarray(grp))] = (xp.fft.fft(w, axis=-1) / math.sqrt(LTE_N))[..., kb]
    pcis = [int(jobs[p[0]][2]["pci"]) for p in plan]
    A = xp.asarray(np.stack([_channel_maps(p) for p in pcis]))           # (P, 4, 72, 504)
    Yf = Y.reshape(P, Fm, len(SYMBOL_KEYS) * 72)
    H = xp.einsum("pqak,pfk->pfqa", A, Yf)                               # (P, Fm, 4, 72) channel of each port
    fl = xp.asarray(np.stack([_pbch_flat(p) for p in pcis]))             # (P, 2, 240)
    r_ = xp.take_along_axis(Yf, xp.broadcast_to(fl[:, None, 0, :], (P, Fm, 240)), axis=2)
    Hk = xp.take_along_axis(H, xp.broadcast_to(fl[:, None, None, 1, :], (P, Fm, 4, 240)), axis=3)
    H0, H1, H2, H3 = Hk[:, :, 0], Hk[:, :, 1], Hk[:, :, 2], Hk[:, :, 3]
    d1 = xp.conj(H0) * r_
    r0, r1 = r_[..., 0::2], r_[..., 1::2]
    d2 = xp.empty_like(r_)
    d2[..., 0::2] = xp.conj(H0[..., 0::2]) * r0 + H1[..., 1::2] * xp.conj(r1)
    d2[..., 1::2] = -H1[..., 0::2] * xp.conj(r0) + xp.conj(H0[..., 1::2]) * r1
    q = [r_[..., k::4] for k in range(4)]
    g0, g2, g1, g3 = H0[..., 0::4], H2[..., 0::4], H1[..., 2::4], H3[..., 2::4]
    d4 = xp.empty_like(r_)
    d4[..., 0::4] = xp.conj(g0) * q[0] + g2 * xp.conj(q[1])
    d4[..., 1::4] = -g2 * xp.conj(q[0]) + xp.conj(g0) * q[1]
    d4[..., 2::4] = xp.conj(g1) * q[2] + g3 * xp.conj(q[3])
    d4[..., 3::4] = -g3 * xp.conj(q[2]) + xp.conj(g1) * q[3]
    D = xp.stack([d1, d2, d4], axis=2)                                   # (P, Fm, 3, 240)
    soft = xp.stack([-D.real, -D.imag], axis=-1).reshape(P, Fm, 3, 480)
    scr = xp.asarray(np.stack([pbch_scrambling(p).reshape(4, BCH_SEGMENT_BITS) for p in pcis]))   # (P, 4, 480)
    acc = (soft[:, :, :, None, :] * scr[:, None, None, :, :]).reshape(P, Fm, 3, 4, 4, 120).sum(axis=-2)
    S = xp.zeros_like(acc)
    S[..., xp.asarray(rm_conv_positions(40))] = acc                     # (P, Fm, 3, 4, 120), pbch_soft120's
    # every decode: single frames, then the soft sums of each 40 ms period under each global hypothesis
    rows, keys = [], []                                                  # rows: list of [(p, frame, i, s), ...] summed
    for pi, (j, starts, js) in enumerate(plan):
        for jf in range(len(starts)):
            for i in range(3):
                for s in range(4):
                    rows.append([(pi, jf, i, s)])
                    keys.append((pi, "s", jf, i, s))
        if len(starts) >= 2:
            for i in range(3):
                for s0 in range(4):
                    per: dict = {}
                    for jf, jv in enumerate(js):
                        per.setdefault((s0 + jv) // 4, []).append(jf)
                    for c, members in per.items():
                        rows.append([(pi, m, i, (s0 + js[m]) % 4) for m in members])
                        keys.append((pi, "c", tuple(members), i, tuple((s0 + js[m]) % 4 for m in members)))
    L = max(len(r) for r in rows)
    ix = np.zeros((len(rows), L, 4), dtype=np.int64)
    use = np.zeros((len(rows), L), dtype=bool)
    for n_, r in enumerate(rows):
        ix[n_, : len(r)] = r
        use[n_, : len(r)] = True
    ixd = xp.asarray(ix)
    G = S[ixd[..., 0], ixd[..., 1], ixd[..., 2], ixd[..., 3]]            # (N, L, 120)
    soft_rows = xp.where(xp.asarray(use)[..., None], G, 0.0).sum(axis=1) if L > 1 else G[:, 0]
    bits, _ = viterbi_tailbiting(-soft_rows, K=7, gens=TBCC_GENERATORS)
    a = bits[:, :BCH_A]
    crc = crc_value(a, CRC16_POLY, 16).astype(xp.int64)
    rx = bits_to_uint(bits[:, BCH_A:], "msb").astype(xp.int64)
    mask = xp.asarray(np.array([CRC_MASKS[PORT_MODES[k[3]]] for k in keys], dtype=np.int64))
    ok = ((crc ^ mask) == rx) & (a.sum(axis=1) > 0)
    Hb = to_host(xp.concatenate([ok[:, None].astype(xp.uint8), a.astype(xp.uint8)], axis=1))   # the one read
    dec = {k: (Hb[n_, 1:].copy() if Hb[n_, 0] else None) for n_, k in enumerate(keys)}
    for pi, (j, starts, js) in enumerate(plan):
        fs = float(jobs[j][1])
        out[j] = mib_claims(starts, js, fs, lambda jf, i, s, ports, pi=pi: dec[(pi, "s", jf, i, s)],
                            lambda members, i, ss, ports, pi=pi: dec[(pi, "c", tuple(members), i, tuple(ss))])
    return out


def mib_ways(n: int, search: dict):
    """The hypothesis count of a claim of n passes (pbch_mib): 12 C(F, n) for single frames; 12 C(periods, n) +
    12 C(F, 2) 2^(16 n - 32) for soft-combined 40 ms periods."""
    F = int(search["frames"])
    if search.get("combined"):
        return (GLOBAL_HYPOTHESES * math.comb(int(search["periods"]), n)
                + GLOBAL_HYPOTHESES * math.comb(F, MIN_FRAMES_OK) * 2 ** (16 * n - 16 * MIN_FRAMES_OK))
    return GLOBAL_HYPOTHESES * math.comb(F, n)


def mib_check(events, search: dict) -> tuple[float, bool, bool]:
    """(integrity bits, ok, weak) of a set of MIB passes of one claim (one event per frame / period, 16 bits each),
    netted with the whole decode's hypotheses (search: frames F, periods, combined, cells tried, carriers tried):
    16 n - log2(ways(n) x cells x carriers); ok with >= MIN_FRAMES_OK passes. The whole result and a track's own
    subset both come from here."""
    n = len(events)
    if not n:
        return 0.0, False, False
    bits = integrity_bits(16 * n, mib_ways(n, search) * int(search["cells"]) * max(int(search["carriers"]), 1), 1)
    return bits, n >= MIN_FRAMES_OK, False


def mib_events(mib: dict, chosen: dict, fs: float, fc: float) -> list:
    """One Event per CRC-16 pass of the claim (times relative to the record, s; absolute frequencies)."""
    starts, out = mib.get("starts") or [], []
    if not starts:
        return out
    idn = {"pci": int(chosen["pci"]), "nid1": int(chosen["nid1"]), "nid2": int(chosen["nid2"]), "duplex": chosen["duplex"]}
    m = mib.get("mib") or {}
    if m.get("dl_bandwidth_rb"):
        idn["dl_bandwidth_rb"] = int(m["dl_bandwidth_rb"])
    if mib.get("tx_ports"):
        idn["tx_ports"] = int(mib["tx_ports"])
    f = fc + float(chosen["cfo_hz"])
    kind = "40 ms period" if mib.get("combined") else "frame"
    for js in mib.get("pass_frames") or []:
        a = starts[0] + LTE_FRAME * min(js)
        b = starts[0] + LTE_FRAME * max(js) + LTE_FRAME // 10                 # to the end of the last subframe 0
        out.append(span_event(a / fs, b / fs, f, 72 * 15e3, kind, bits=16.0, identity=dict(idn)))
    return out


def decode_lte(y, fs: float, min_peaks: int = 2, handoff: dict | None = None, carriers_tried: int = 1,
               fc: float = 0.0, mib_fn=None) -> DemodResult:
    """PSS / SSS identity (from the verifier's handoff or a fresh stage-2 search) and the MIB of every frame of each
    verified cell, strongest PSS first, until one cell's MIB passes in >= 2 frames. `carriers_tried`: carriers whose
    PBCH was decoded in this search so far; with the cells tried here they multiply the hypotheses netted from the
    integrity bits. `fc`: the band's absolute centre (the events' frequencies). `mib_fn(i, cell)`: pbch_mib's result
    of cell i computed elsewhere (phase 8F2: the device batch, pbch_rows), else pbch_mib on the host."""
    t0 = time.time()
    d = DemodResult(WAVEFORM_ID)
    if handoff is not None and "_search" in handoff and "_front_end" in handoff:
        fe, res = handoff["_front_end"], handoff["_search"]
    else:
        fe = s2.front_end(y, fs)
        res = s2.search(fe)
    if res is None:
        d.evidence = "record shorter than 2 half-frames"
        d.seconds = time.time() - t0
        return d
    d.fields = {"nid2": res["nid2"], "pss_stat": round(res["stat"], 1), "pss_repeats": len(res["pss_pos"]),
                "half_frame_samples": float(LTE_HALF_FRAME), "carrier_offset_hz": round(res["cfo_hz"])}
    cells = [c for c in res.get("cells", []) if len(c["pss_pos"]) >= min_peaks]
    if not cells:
        d.evidence = f"no LTE cell: PSS fold log10 Pfa {res['log10_pfa']:.1f}, SSS z {res['sss_z']:.1f}"
        d.seconds = time.time() - t0
        return d
    d.depth = "D1"
    d.variant = "LTE"
    d.encryption = "not read (MIB not decoded)"
    d.fields["cells"] = [c["pci"] for c in cells]
    # ---- PBCH of every frame inside the record, cell after cell
    if mib_fn is None:
        x = to_host(fe.x)
        mib_fn = (lambda i, cell: pbch_mib(x, fe.fs, cell))
    chosen, mib, n_frames = cells[0], None, 0
    for i, cell in enumerate(cells):
        r = mib_fn(i, cell)
        n_frames += r["frames"]
        d.n_tried += GLOBAL_HYPOTHESES * r["frames"]
        if mib is None or r["n_ok"] > mib["n_ok"]:
            chosen, mib = cell, r
        if r["n_ok"] >= MIN_FRAMES_OK:
            break
    tried_cells = i + 1                                                  # every cell decoded counts, the one kept included
    pci, F, n_ok = chosen["pci"], mib["frames"], mib["n_ok"]
    d.fields.update({"nid1": chosen["nid1"], "nid2": chosen["nid2"], "pci": pci, "duplex": chosen["duplex"],
                     "pss_stat": round(chosen["stat"], 1), "pss_repeats": len(chosen["pss_pos"]),
                     "sss_z": round(chosen["sss_z"], 1), "carrier_offset_hz": round(chosen["cfo_hz"]),
                     "pbch_frames": F, "pbch_crc_pass": mib["crc_pass"], "cells_tried": tried_cells})
    d.n_ok = n_ok
    d.search = {"tried": d.n_tried, "frames": F, "periods": int(mib.get("periods", 0)), "combined": bool(mib["combined"]),
                "cells": tried_cells, "carriers": max(int(carriers_tried), 1)}
    d.events = mib_events(mib, chosen, fe.fs, fc) if n_ok else []
    if n_ok:
        d.integrity_bits = mib_check(d.events, d.search)[0]
        d.fields.update(mib["mib"])
        d.fields.update({k: mib[k] for k in ("tx_ports", "frame_start_s", "mib_frames", "sfn_frame0")})
        d.fields["pbch_combined"] = mib["combined"]
    d.ok = mib_check(d.events, d.search)[1]
    if d.ok:
        mf = d.fields
        d.depth = "D4"
        d.payload = Payload.CLEAR
        d.encryption = "none at PHY: MIB is broadcast"
        what = f"{n_ok} soft-combined 40 ms periods ({len(mf['mib_frames'])} frames of {F})" if mib["combined"] else f"{n_ok}/{F} frames"
        d.evidence = (f"LTE PCI {pci} ({chosen['duplex']}), MIB CRC-16 passes in {what} under one hypothesis "
                      f"({mf['tx_ports']} port{'s' if mf['tx_ports'] > 1 else ''}, consecutive SFN from {mf['sfn']}): "
                      f"{mf['dl_bandwidth_rb']} RB, PHICH {mf['phich_duration']} {mf['phich_resource']}, "
                      f"{d.integrity_bits:.1f} integrity bits" + (f" (cell {tried_cells} of {[c['pci'] for c in cells]})" if len(cells) > 1 else ""))
    else:
        d.evidence = (f"LTE PCI {pci} (NID1 {chosen['nid1']}, NID2 {chosen['nid2']}, {chosen['duplex']}) from PSS / SSS; "
                      + (f"best MIB {n_ok} CRC pass(es) in {F} frames (needs {MIN_FRAMES_OK} under one hypothesis), "
                         f"{len(cells)} cell(s) tried" if n_frames else "no complete PBCH in the record"))
    d.seconds = time.time() - t0
    return d


def demod_memo(em):
    """The per-recording memo of demodulator results (8 on the host engine, as before; a ladder round's worth on the
    device engine, phase 8F2: as s2.verify_memo)."""
    from ...core.lte import rows as R
    return source_memo(em.source, WAVEFORM_ID + "/demod", s2.VERIFY_MEMO_DEVICE if R.device_engine() else s2.VERIFY_MEMO)


class LteDownlink(Demodulator):
    """PBCH / MIB of an LTE downlink carrier (identity from the PSS / SSS verifier)."""

    waveform_id = WAVEFORM_ID
    name = "LTE downlink (PSS / SSS cell identity, PBCH MIB)"
    bandwidth_hz = s2.VERIFIER.bandwidth_hz
    oversample = s2.VERIFIER.oversample
    centre_rule = CENTRE_RULE
    min_snr_db = s2.VERIFIER.min_snr_db
    cost = 2.0
    integrity = ("MIB CRC-16 (0x1021, port mask 0x0000 / 0xFFFF / 0x5555) in >= 2 frames (or soft-combined 40 ms periods) "
                 "under one hypothesis (ports, SFN mod 4) with consecutive SFNs and the same MIB: 16 n_ok - log2(12 C(F, n_ok) "
                 "x cells x carriers) bits")
    open_fields = ("pci", "nid1", "nid2", "duplex", "carrier_offset_hz", "dl_bandwidth_rb", "phich_duration", "phich_resource",
                   "sfn", "tx_ports", "sib1_br_scheduling", "system_info_unchanged_br", "part_earfcn", "frame_start_s")
    encryption = "none at PHY: the MIB is broadcast in the clear (user data is ciphered at PDCP, not reached; no PHY indicator)"
    sources = ("3GPP TS 36.211 V19.3.0 sections 6.6, 6.3.3.3, 6.3.4.3, 6.10.1, 7.2", "3GPP TS 36.212 V19.3.0 5.1.1, 5.1.3.1, 5.1.4.2, 5.3.1",
               "3GPP TS 36.331 V19.4.0 MasterInformationBlock", "srsRAN_4G lib/src/phy/phch/pbch.c (second source)")
    evidence_form = "events"          # one event per MIB CRC-16 pass of the claim (a frame, or a soft-combined 40 ms period)
    min_checks = MIN_FRAMES_OK

    def check_events(self, events, search):
        """mib_check: 16 n - log2(ways x cells x carriers) with the whole decode's frames / periods, ok with >= 2."""
        return mib_check(events, search)

    def centres(self, em, ver=None):
        """The verifier's carrier when it verified one, else the carriers of the box's PSD (merged or cut boxes)."""
        if ver is not None and ver.verified and "fc_hz" in ver.handoff:
            return [float(ver.handoff["fc_hz"])]
        return s2.carrier_candidates(em)

    def demod_iq(self, iq, fs, fc, ver=None, carriers_tried: int = 1):
        return decode_lte(iq, fs, handoff=usable_handoff(ver, fc, fs), carriers_tried=carriers_tried, fc=fc)

    def demod(self, em, ver=None):
        """_demod, remembered per recording for a verifier result the LTE verifier's memo handed out
        (ver.handoff["_memo"]): LTE-M decodes the MIB of the cell lte_downlink just decoded, on the same emission."""
        from ...core.lte import rows as R
        em = s2.look_of(em, ver)
        if R.device_engine() and self._batch_row(em, ver) is not None:     # phase 8F2: the one-emission case of the batch
            return R.guarded_many(self, "demod_many", 1, lambda: self._demod_many_device([em], [ver]),
                                  lambda i: self.demod(em, ver))[0]
        key0 = ver.handoff.get("_memo") if ver is not None else None
        if key0 is None:
            return self._demod(em, ver)
        t0 = time.time()
        memo = demod_memo(em)
        key = (key0, bool(ver.verified), float(em.f_lo), float(em.f_hi), em.t0, em.t1, em.snr_db)
        hit = memo.get(key)
        if hit is None:
            hit = self._demod(em, ver)
            memo.put(key, hit)
            return copy_result(hit)
        return copy_result(hit, seconds=time.time() - t0)

    rows_native = True

    def demod_many(self, ems, vers=None):
        """demod() of many emissions. Host engine: demod() of each (the reference). Device engine: the memo's results;
        every other emission verified on one carrier with its front end handed over has the PBCH of all its cells
        decoded in ONE batch with the others' (pbch_mib_rows), its result assembled by decode_lte as demod() assembles
        it and remembered as demod() remembers it; anything else goes through demod()."""
        from ...core.lte import rows as R
        vers = list(vers) if vers is not None else [None] * len(ems)
        if not R.device_engine() or len(ems) <= 1:
            return [self.demod(em, v) for em, v in zip(ems, vers)]
        return R.guarded_many(self, "demod_many", len(ems), lambda: self._demod_many_device(ems, vers),
                              lambda i: self.demod(ems[i], vers[i]))

    def _demod_many_device(self, ems, vers):
        t_start = time.time()
        ems = [s2.look_of(em, ver) for em, ver in zip(ems, vers)]
        out: list = [None] * len(ems)
        keys: dict = {}
        jobs, plan, rows = [], {}, []
        for i, (em, ver) in enumerate(zip(ems, vers)):
            key0 = ver.handoff.get("_memo") if ver is not None else None
            if key0 is not None:
                keys[i] = (key0, bool(ver.verified), float(em.f_lo), float(em.f_hi), em.t0, em.t1, em.snr_db)
                hit = demod_memo(em).get(keys[i])
                if hit is not None:
                    out[i] = copy_result(hit)
                    continue
            row = self._batch_row(em, ver)
            if row is None:
                out[i] = self.demod(em, ver)
                continue
            iq, fs, ts, fc, h = row
            cells = [c for c in h["_search"].get("cells", []) if len(c["pss_pos"]) >= 2]
            for ci, cell in enumerate(cells):
                plan[(i, ci)] = len(jobs)
                jobs.append((h["_front_end"].x, h["_front_end"].fs, cell))
            rows.append((i, iq, fs, ts, fc, h))
        mibs = pbch_mib_rows(jobs) if jobs else []
        for i, iq, fs, ts, fc, h in rows:
            r = decode_lte(iq, fs, handoff=h, carriers_tried=1, fc=fc, mib_fn=lambda ci, cell, i=i: mibs[plan[(i, ci)]])
            r.attempted = True
            r.fields.setdefault("fc_hz", fc)
            self.place(r, fc, float(ts or 0.0), len(iq), fs)
            if i in keys:
                demod_memo(ems[i]).put(keys[i], r)
                r = copy_result(r)
            out[i] = r
        dt = (time.time() - t_start) / max(len(ems), 1)
        for r in out:
            r.seconds = dt
        return out

    def _batch_row(self, em, ver):
        """(iq, fs, ts, fc, handoff) of an emission whose demod() would decode exactly one carrier from its verifier's
        front end, else None."""
        if em.snr_db is not None and em.snr_db < self.min_snr_db:
            return None
        if ver is None or not ver.verified or "fc_hz" not in ver.handoff:
            return None
        fc = float(ver.handoff["fc_hz"])
        try:
            iq, fs, ts = em.extract_cached(fc, self.bandwidth_hz, self.oversample)
        except OutOfSpan:
            return None
        if len(iq) < 256:
            return None
        h = usable_handoff(ver, fc, fs)
        if h is None or "_search" not in h or "_front_end" not in h or h["_search"] is None:
            return None
        return iq, fs, ts, fc, h

    def _demod(self, em, ver=None):
        """The base loop over carrier candidates, counting the carriers whose PBCH was decoded (each is another set of
        CRC hypotheses, netted from the integrity bits of the result)."""
        t_start = time.time()
        if em.snr_db is not None and em.snr_db < self.min_snr_db:
            return DemodResult(self.waveform_id, attempted=False, evidence=f"skipped (SNR {em.snr_db:.0f} dB)",
                               seconds=time.time() - t_start)
        best, n_pbch = None, 0
        for fc in self.centres(em, ver):
            try:
                iq, fs, ts = em.extract_cached(fc, self.bandwidth_hz, self.oversample)
            except OutOfSpan:
                continue
            if len(iq) < 256:
                continue
            try:
                r = self.demod_iq(iq, fs, fc, ver, carriers_tried=n_pbch + 1)
            except Exception as ex:  # noqa: BLE001  one bad emission must not stop a capture
                r = DemodResult(self.waveform_id, attempted=True, evidence=f"error {type(ex).__name__}: {str(ex)[:80]}")
            r.attempted = True
            r.fields.setdefault("fc_hz", fc)
            self.place(r, fc, float(ts or 0.0), len(iq), fs)
            n_pbch += int(r.fields.get("pbch_frames", 0) > 0)
            if best is None or (r.ok and not best.ok) or (r.ok == best.ok and (r.n_ok, r.depth) > (best.n_ok, best.depth)):
                best = r
            if r.ok and not r.weak:
                break
        if best is None:
            return DemodResult(self.waveform_id, attempted=False, evidence="box centre not on a decodable channel")
        best.seconds = time.time() - t_start
        return best


DEMODULATOR = LteDownlink()
