"""IEEE 802.11ah (Wi-Fi HaLow, the S1G PHY below 1 GHz): PPDU front end and DATA decoding.

    fes = front_end(X, fs)                       # X (N,) or (E, N) around a 2 MHz channel of the raster, fs >= 2 MSps: one Found per row
    fes[0].ppdus                                 # [Ppdu]: format, SIG fields, timing, carrier, end; SIG CRC-4, tail and fixed bits hold
    decode(fes[0].x, ppdus, 2)                   # DATA to the FCS of every MPDU: 1 and 2 MHz PPDUs from the cut itself
    decode(x4, ppdus, 4, start_s=...)            # 4 MHz PPDUs from a cut of their own channel at 4 MSps

The S1G PHY is the 802.11ac PHY clocked ten times slower: 31.25 kHz subcarriers, 40 us symbols (36 us with the short guard), so at 2 MSps the L-STF search, the L-LTF timing and the
HT-SIG chain of nacw.core.wifi.ppdu apply sample for sample and are used here. What is new:

  S1G_SHORT  STF 2, LTF1 2, SIG 2 symbols (QBPSK, QBPSK), LTF2.., DATA; the 48-bit SIG is one BCC block
  S1G_LONG   the same with SIG-A (QBPSK, BPSK), then D-STF, D-LTF1.., SIG-B (for one user a repeat of D-LTF1), DATA
  S1G_1M     STF 4, LTF1 4 (GI2, LTS, LTS, GI, LTS, GI, LTS), SIG 6 symbols (BPSK, 6 bits a symbol, rate 1/2, each symbol's 12 bits sent twice, the copy XOR s), LTF2.., DATA; 26 tones
A 1 MHz PPDU lies 0.5 MHz to either side of a 2 MHz channel's centre: each half of the cut is moved to 0 Hz, band-limited and searched at the same 2 MSps, where its tones are bins -13..13 of the
same 64-point grid. In a PPDU of 4 MHz or more every 2 MHz carries STF, the L-LTF signs on bins -26..26 and the SIG, so any 2 MHz channel of it finds it and its BW field says how wide it is.

DATA (one stream, BCC, no STBC): SERVICE 8 bits, PSDU, pad, six tail bits at the very end of the last symbol; HT interleaver (N_COL, N_ROW, N_ROT) = (8, 3 N, 2) at 1 MHz, (13, 4 N, 11) at 2 MHz,
(18, 6 N, 29) at 4 MHz; pilots fixed or travelling (amplitude 1.5) with values P_n p_{n+2} (1 MHz: P_n p_{n+6}). LENGTH counts octets, or symbols when Aggregation is 1.

Sources: IEEE P802.11ah/D0.1 (IEEE 802.11-13/0500r0, public) clause 24.3, the clause that is 23.3 in IEEE 802.11-2020: LTF 24.3.8.2.1.3 and 24.3.8.3.3, SIG tables 24-11, 24-14, 24-19, CRC-4
24.3.8.2.1.5, repetition 24.3.9.5, interleaver table 24-21, pilots 24.3.9.10 and tables 24-22 to 24-24, DATA 24.3.9.11; the 40 MHz VHT-LTF of 21.3.8.3.5. The published standard names bit 2 of SIG
Uplink Indication and swaps the last two flags of SIG (Traveling Pilots before NDP Indication): "Decoding IEEE 802.11ah" (destevez.net, 2025), which decodes received 2 MHz frames that way. In
the 1 MHz SIG the same order is assumed (B24 Traveling Pilots, B25 NDP Indication): not confirmed by a second source.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from ..backend import to_host, xp_of
from ..dsp import ofdm_rx as orx
from ..dsp import qam
from ..dsp._util import fft_of
from ..fec import convcode as cc
from ..fec.gf2 import crc_batch
from ..fec.viterbi_batch import viterbi_batch
from ..seq import wifi as wseq
from . import mac, ppdu, psdu, tx
from ._fields import extract

FS = 2e6                               # everything but the 4 MHz DATA field is done at this rate
SCS = 31.25e3
SCALE = ppdu.FS / FS                   # the clock of nacw.core.wifi over this one's
SHORT, LONG, ONE = "S1G_SHORT", "S1G_LONG", "S1G_1M"
HALF_HZ = 0.5e6                        # a 1 MHz channel's centre from its 2 MHz channel's
OCCUPIED_HZ = {1: 27 * SCS, 2: 57 * SCS, 4: 117 * SCS, 8: 245 * SCS, 16: 501 * SCS}
LAG_MIN, COMPACT_MIN, Q_MIN = ppdu.LAG64_MIN, ppdu.COMPACT_MIN, 0.35
MAX_BAD = {96: 14, 144: 36}            # hard decisions of the SIG that may differ from the code word found
PRE, BACKOFF = ppdu.PRE, 4
TAIL = 1100
DRIFT = 5e-3                           # 2 pi / 64 x 16 symbols x 80 samples x 40 ppm
END_DB = 3.0                           # the power falls by this much where the SIG says the PPDU ends
MAX_OCTETS = 4096                      # PSDUs decoded; an A-MPDU may be longer: its first symbols are not cut, it is left out

LTF26 = np.array([1, -1, 1, -1, -1, 1, -1, 1, 1, -1, 1, 1, 1, 0, -1, -1, -1, 1, -1, -1, -1, 1, -1, 1, 1, 1, -1], dtype=np.float32)      # bins -13..13
REPEAT_XOR = np.array([1, 0, 0, 0, 0, 1, 0, 1, 0, 1, 1, 1], dtype=np.uint8)
_L = np.array(wseq.LLTF_VALUES, dtype=np.float32)
_L1 = np.where(np.arange(-26, 27) == 0, 1, _L).astype(np.float32)
LTF114 = np.concatenate([_L1, [-1, -1, -1, 1, 0, 0, 0, -1, 1, 1, -1], _L1]).astype(np.float32)                                          # bins -58..58
MOD = {**{i: m for i, m in enumerate(tx.HT_MOD)}, 8: (8, 3, 4), 9: (8, 5, 6), 10: (1, 1, 2)}                                              # (bits a tone, rate)
SCHEME = tx.SCHEME


@dataclass(frozen=True)
class Width:
    """What a PPDU of one width puts on the grid."""

    mhz: int
    ltf: np.ndarray                    # LTF values on bins -edge..edge
    pilots: tuple                      # fixed pilot bins
    base: tuple                        # their base values, rotated by one place a symbol
    n_col: int
    n_rot: int
    travel: np.ndarray                 # (pilots, period) bins
    pol: int                           # polarity index of the first DATA symbol

    @property
    def edge(self) -> int:
        return len(self.ltf) // 2

    @property
    def bins(self) -> np.ndarray:
        k = np.arange(-self.edge, self.edge + 1)
        return k[self.ltf != 0]

    @property
    def n_data(self) -> int:
        return len(self.bins) - len(self.pilots)


_T1 = np.array([[-2, -10, -5, -13, -8, -3, -11, -6, -1, -9, -4, -12, -7], [12, 4, 9, 1, 6, 11, 3, 8, 13, 5, 10, 2, 7]])
_T2 = np.array([[-28, -24, -20, -16, -26, -22, -18, -27, -23, -19, -15, -25, -21, -17], [-12, -8, -4, -2, -14, -10, -6, -11, -7, -3, 1, -13, -9, -5],
                [4, 8, 12, 16, 2, 6, 10, 5, 9, 13, 17, -1, 3, 7], [20, 24, 28, 26, 14, 18, 22, 21, 25, 23, 27, 11, 15, 19]])
_T4 = np.array([[-49, -41, -33, -25, -17, -9, -58, -50, -42, -34, -26, -18, -10, -2, -51, -43, -35, -27, -19], [-30, -22, -14, -6, -55, -47, -39, -31, -23, -15, -7, -56, -48, -40, -32, -24, -16, -8, -57],
                [-11, -3, -52, -44, -36, -28, -20, -12, -4, -53, -45, -37, -29, -21, -13, -5, -54, -46, -38], [11, 19, 27, 35, 43, 51, 2, 10, 18, 26, 34, 42, 50, 58, 9, 17, 25, 33, 41],
                [30, 38, 46, 54, 5, 13, 21, 29, 37, 45, 53, 4, 12, 20, 28, 36, 44, 52, 3], [49, 57, 8, 16, 24, 32, 40, 48, 56, 7, 15, 23, 31, 39, 47, 55, 6, 14, 22]])
_HT56 = np.concatenate([[1, 1], _L, [-1, -1]]).astype(np.float32)
WIDTHS = {1: Width(1, LTF26, (-7, 7), (1, -1), 8, 2, _T1, 6), 2: Width(2, _HT56, (-21, -7, 7, 21), (1, 1, 1, -1), 13, 11, _T2, 2),
          4: Width(4, LTF114, (-53, -25, -11, 11, 25, 53), (1, 1, 1, -1, -1, 1), 18, 29, _T4, 2)}


def n_dbps(mcs: int, mhz: int) -> int | None:
    """Data bits of a DATA symbol, one stream; None where the width does not have the MCS (or not a whole number of bits)."""
    if mcs not in MOD or (mcs == 10) != (mcs == 10 and mhz == 1):
        return None
    if mcs == 10:
        return 6
    nb, num, den = MOD[mcs]
    n = {1: 24, 2: 52, 4: 108, 8: 234, 16: 468}[mhz] * nb * num
    return n // den if n % den == 0 else None


def pilot_plan(w: Width, n_sym: int, travelling: bool) -> tuple:
    """(bins, values) (n_sym, pilots) of the DATA symbols."""
    n, p = np.arange(n_sym), len(w.pilots)
    base = np.array(w.base, dtype=np.float32)[(n[:, None] + np.arange(p)) % p]
    v = base * np.asarray(wseq.PILOT_POLARITY)[(n + w.pol) % 127][:, None]
    k = w.travel.T[n % w.travel.shape[1]] if travelling else np.broadcast_to(np.array(w.pilots), (n_sym, p))
    return k.astype(np.int64), (v * (1.5 if travelling else 1.0)).astype(np.float32)


# ------------------------------------------------------------------------------------------------------ the SIG fields
_TAIL48 = (("mcs", 19, 4), ("smoothing", 23, 1), ("aggregation", 24, 1), ("length", 25, 9), ("response", 34, 2))
SIG_SPEC = {SHORT: (("fixed", 0, 1), ("stbc", 1, 1), ("uplink", 2, 1), ("bw", 3, 2), ("nsts", 5, 2), ("short_gi", 16, 1), ("ldpc", 17, 1), ("ldpc_extra", 18, 1), *_TAIL48, ("travelling", 36, 1), ("ndp", 37, 1)),
            LONG: (("mu", 0, 1), ("stbc", 1, 1), ("uplink", 2, 1), ("bw", 3, 2), ("nsts", 5, 2), ("short_gi", 16, 1), ("ldpc", 17, 1), ("ldpc_extra", 18, 1), *_TAIL48, ("travelling", 37, 1)),
            ONE: (("nsts", 0, 2), ("short_gi", 2, 1), ("ldpc", 3, 1), ("ldpc_extra", 4, 1), ("stbc", 5, 1), ("fixed", 6, 1), ("mcs", 7, 4), ("aggregation", 11, 1), ("length", 12, 9), ("response", 21, 2),
                  ("smoothing", 23, 1), ("travelling", 24, 1), ("ndp", 25, 1))}
N_PROTECTED = {SHORT: 38, LONG: 38, ONE: 26}


def sig_crc(bits):
    """CRC-4 of a SIG field: x^4 + x + 1, preset ones, complemented, c3 first: (..., n) -> (..., 4)."""
    return crc_batch(bits, 0x3, 4, 0xF, 0xF)


def sig_ok(bits, fmt: str):
    """(...) bool: CRC-4, six zero tail bits."""
    xp, n = xp_of(bits), N_PROTECTED[fmt]
    return xp.all(sig_crc(bits[..., :n]) == bits[..., n: n + 4], axis=-1) & (bits[..., n + 4:].sum(axis=-1) == 0)


def fixed_bits(s: dict, fmt: str) -> int | None:
    """How many bits of a SIG that the standard fixes hold; None when one of them does not (or a field has a value no PPDU has)."""
    if fmt != LONG and s["ndp"]:
        return 0                                                # the other bits of an NDP belong to its frame
    if fmt == LONG and s["mu"]:
        return 0                                                # other layout: not read
    n = 0
    if fmt != LONG:
        if not s["fixed"]:
            return None
        n += 1
    if not s["ldpc"]:
        if not s["ldpc_extra"]:
            return None
        n += 1
    return n if n_dbps(int(s["mcs"]), 1 if fmt == ONE else 2 << int(s["bw"])) or s["nsts"] or s["ldpc"] else None


# ------------------------------------------------------------------------------------------------------ PPDUs
@dataclass
class Ppdu:
    fmt: str
    mhz: int
    start: int                         # first sample of the STF, at FS, in the row
    sig: dict                          # fields (the partial identifier is not read)
    bits: bytes                        # the SIG as decoded: tells two PPDUs apart, in process only
    cfo_hz: float
    snr_db: float
    n_bad: int                         # hard decisions of the SIG that the code word corrects ...
    n_coded: int                       # ... of so many
    n_fixed: int
    offset_hz: float                   # of its channel from the cut's centre: 0, or +-0.5 MHz for a 1 MHz PPDU
    n_sym: int | None = None           # DATA symbols; None where the SIG does not say (LDPC, MU, more streams than one with octets)
    data: int = 0                      # first sample of DATA
    end: int = 0                       # one past the last sample of the PPDU (of its preamble where n_sym is None)
    ends: bool = False                 # the power falls there
    n_lengths: int = 512               # values of LENGTH that end within a symbol of it

    @property
    def ndp(self) -> bool:
        return bool(self.sig.get("ndp"))

    @property
    def plain(self) -> bool:
        """One user, one stream, BCC, no STBC, with DATA."""
        s = self.sig
        return self.n_sym is not None and self.n_sym > 0 and not (s["nsts"] or s["ldpc"] or s["stbc"] or s.get("mu") or self.ndp)


@dataclass
class Found:
    """One row's search."""

    x: object                          # the row at FS
    ppdus: list = field(default_factory=list)
    n_plateaus: int = 0
    n_sigs: int = 0                    # SIG fields decoded, passed or not: the size of the search


def layout(p: Ppdu) -> None:
    """data, n_sym, end from the SIG (24.4.3: LENGTH in octets or in symbols)."""
    s = p.sig
    pre = 1120 if p.fmt == ONE else 480                                # STF, LTF1, SIG at 2 MSps
    if p.ndp:
        p.n_sym, p.data, p.end, p.n_lengths = 0, p.start + pre, p.start + pre, 64      # it states no length: that a burst ends with its SIG is worth 3 bits
        return
    if s.get("mu"):
        p.data = p.end = p.start + pre
        return
    n_ltf = {0: 1, 1: 2, 2: 4, 3: 4}[int(s["nsts"])]
    pre += 80 * (n_ltf - 1) if p.fmt != LONG else 80 * (2 + n_ltf)
    p.data = p.end = p.start + pre
    nd, L = n_dbps(int(s["mcs"]), p.mhz), int(s["length"])
    if s["aggregation"]:
        p.n_sym = L
        p.n_lengths = 3
    elif nd and not s["ldpc"] and not s["stbc"]:
        nd *= int(s["nsts"]) + 1
        n = lambda v: np.ceil((8 * v + 14) / nd)  # noqa: E731
        p.n_sym = int(n(L))
        p.n_lengths = int((np.abs(n(np.arange(512)) - p.n_sym) <= 1).sum())
    if p.n_sym:
        p.end = p.data + 80 + (p.n_sym - 1) * (72 if s["short_gi"] else 80)


def _templates(xp):
    lts = np.fft.ifft(_grid(LTF26))
    one = np.concatenate([lts[-32:], lts, lts, lts[-16:], lts, lts[-16:], lts])
    two = np.fft.ifft(_grid(_HT56))
    return {ONE: xp.asarray(one.astype(np.complex64)), SHORT: xp.asarray(np.concatenate([two[-32:], two, two]).astype(np.complex64))}


def _grid(values, nfft: int = 64):
    X, e = np.zeros(nfft, dtype=np.complex128), len(values) // 2
    X[np.arange(-e, e + 1) % nfft] = values
    return X


def _compact(H, bins):
    """The share of the channel's impulse response inside its best window of one guard interval (ppdu.channel_compactness on any bins)."""
    xp = xp_of(H)
    G = xp.zeros((H.shape[0], 64), dtype=xp.complex64)
    G[:, xp.asarray(bins % 64)] = H
    e = xp.abs(fft_of(G).ifft(G, axis=1)) ** 2
    c = xp.cumsum(xp.concatenate([xp.zeros_like(e[:, :1]), e, e[:, :15]], axis=1), axis=1)
    return (c[:, 16:] - c[:, :-16]).max(axis=1) / xp.maximum(e.sum(axis=1), 1e-30)


def halves(x, shifts=(-HALF_HZ, HALF_HZ)):
    """The 1 MHz channels of rows at FS, each moved to 0 Hz and band-limited to 1 MHz: (E, N) -> (len(shifts), E, N)."""
    xp = xp_of(x)
    N, F = x.shape[-1], fft_of(x)
    X = F.fft(x, axis=-1)
    f = np.fft.fftfreq(N, 1 / FS)
    keep = xp.asarray((0.5 + 0.5 * np.cos(np.pi * np.clip((np.abs(f) - 0.44e6) / 0.12e6, 0, 1))).astype(np.float32))      # its tones end at 0.41 MHz
    n = xp.arange(N, dtype=xp.float64)
    out = []
    for s in shifts:
        k = int(round(s * N / FS))
        r = xp.roll(X, -k, axis=-1) * keep
        y = F.ifft(r, axis=-1)
        d = s - k * FS / N                                             # what the bin did not take
        out.append((y * xp.exp(-2j * np.pi * ((d / FS * n) % 1.0))).astype(xp.complex64))
    return xp.stack(out)


def _sync(x, rows, starts, cfo, one: bool):
    """Timing on LTF1, carrier and channel of candidates; those that pass the two tests of nacw.core.wifi.ppdu (the long symbols repeat, the channel is compact)."""
    xp = xp_of(x)
    stf, reps, tail, tpl = (320, 4, 480, ONE) if one else (160, 2, 160, SHORT)
    seg_len = PRE + stf + 64 + (320 if one else 160) + tail + 64
    seg0 = starts - PRE
    seg, _ = ppdu._gather_rows(x, rows, seg0, seg_len)
    cyc = (-cfo[:, None] / FS) * xp.arange(seg_len, dtype=xp.float64)[None, :]
    segc = (seg * xp.exp(2j * np.pi * (cyc - xp.floor(cyc)))).astype(xp.complex64)
    ltf = orx.fine_sync(segc, _templates(xp)[tpl], center=xp.full(len(rows), PRE + stf, dtype=xp.int64), half_width=64).start
    fo, nc = orx.lag_cfo(segc, ltf + 32, 64, 64, FS)
    cfo = cfo + fo
    if one:                                                            # the last symbol against the first: 224 samples apart, taken once the lag-64 estimate has removed the ambiguity
        cyc = (-fo[:, None] / FS) * xp.arange(seg_len, dtype=xp.float64)[None, :]
        segc = (segc * xp.exp(2j * np.pi * (cyc - xp.floor(cyc)))).astype(xp.complex64)
        f2, _ = orx.lag_cfo(segc, ltf + 32, 144, 64, FS)
        cfo = cfo + f2
    w = WIDTHS[1 if one else 2]
    bins = w.bins if one else ppdu.USED52
    g, _ = orx.extract_symbols(seg, ltf, 2, 64, (32, 0), cfo_hz=cfo, fs=FS, backoff=BACKOFF, used_bins=bins)
    if one:
        g2, _ = orx.extract_symbols(seg, ltf + 160, reps - 2, 64, 16, cfo_hz=cfo, fs=FS, backoff=BACKOFF, used_bins=bins)
        g = xp.concatenate([g, g2], axis=1)
    H, nv = orx.channel_from_training(g, xp.asarray(w.ltf[bins + w.edge]))
    comp = _compact(H, bins)
    k = xp.nonzero((nc >= LAG_MIN) & (comp >= COMPACT_MIN))[0]
    return k, seg[k], rows[k], seg0[k] + ltf[k], ltf[k], cfo[k], H[k], xp.maximum(nv[k], 1e-9 * (xp.abs(H[k]) ** 2).mean(axis=1) + 1e-30)


def _sig_two(seg, ltf, cfo, H, nv):
    """(format codes: 0 none, 1 short, 2 long; bits (C, 48); hard decisions that differ (C,))."""
    xp = xp_of(seg)
    b = ppdu.USED52
    g, _ = orx.extract_symbols(seg, ltf + 160, 2, 64, 16, cfo_hz=cfo, fs=FS, backoff=BACKOFF, used_bins=b)
    y, n = orx.equalize(g, H, noise_var=nv)
    y, _, _ = orx.track_common_phase(y, psdu.COL52_PILOT, wseq.pilots(2, first=0, xp=xp), weights=xp.abs(H) ** 2)
    d = xp.asarray(psdu.COL52_D48)
    y, n = y[:, :, d], xp.ascontiguousarray(n)[:, :, d]
    wt = 1 / xp.maximum(n[:, 0], 1e-12)
    q1, q2 = ppdu._qbpsk_weighted(y[:, 0], wt), ppdu._qbpsk_weighted(y[:, 1], wt)
    long = q2 < 0
    l1 = qam.demap_qbpsk(y[:, 0], n[:, 0])
    l2 = xp.where(long[:, None], qam.demap_soft(y[:, 1], "bpsk", "ieee80211", noise_var=n[:, 1]), qam.demap_qbpsk(y[:, 1], n[:, 1]))
    llr = xp.concatenate([l1, l2], axis=1)
    bits, _, _ = viterbi_batch(cc.sig2_coded_llr(llr), 48)
    bad = ((llr < 0) != (cc.encode_sig2_bits(bits) > 0)).sum(axis=1)
    fmt = xp.where((q1 >= Q_MIN) & (xp.abs(q2) >= Q_MIN), 1 + long, 0)
    return fmt, bits, bad


def _repeat_combine(llr):
    """(..., 24 n) deinterleaved LLRs of symbols sent with repetition -> (..., 12 n) of the code (24.3.9.5)."""
    xp = xp_of(llr)
    v = llr.reshape(*llr.shape[:-1], -1, 2, 12)
    v = v[..., 0, :] + v[..., 1, :] * xp.asarray(1.0 - 2.0 * REPEAT_XOR, dtype=xp.float32)
    return v.reshape(*llr.shape[:-1], -1)


def repeat_bits(coded: np.ndarray) -> np.ndarray:
    """The transmitter's side of the same (host): (12 n,) -> (24 n,)."""
    c = np.asarray(coded, dtype=np.uint8).reshape(-1, 12)
    return np.concatenate([c, c ^ REPEAT_XOR], axis=1).reshape(-1)


def _sig_one(seg, ltf, cfo, H, nv):
    xp = xp_of(seg)
    w = WIDTHS[1]
    g, _ = orx.extract_symbols(seg, ltf + 320, 6, 64, 16, cfo_hz=cfo, fs=FS, backoff=BACKOFF, used_bins=w.bins)
    y, n = orx.equalize(g, H, noise_var=nv)
    k, v = pilot_plan(Width(1, w.ltf, w.pilots, w.base, w.n_col, w.n_rot, w.travel, 0), 6, False)
    y = _track(y, w, k, v, xp.abs(H) ** 2, nv, 5)
    d = xp.asarray(np.nonzero(~np.isin(w.bins, w.pilots))[0])
    y, n = y[:, :, d], xp.ascontiguousarray(n)[:, :, d]
    q = xp.stack([ppdu._qbpsk_weighted(y[:, i], 1 / xp.maximum(n[:, i], 1e-12)) for i in range(6)], axis=1).mean(axis=1)
    llr = qam.demap_soft(y, "bpsk", "ieee80211", noise_var=n).reshape(len(y), 144)
    half = _repeat_combine(cc.ht_deinterleave(llr, 1, 1, n_col=8, n_row=3, n_rot=2))
    bits, _, _ = viterbi_batch(half, 36)
    c = cc.bcc_encode(bits).reshape(len(y), 6, 12)
    c = xp.concatenate([c, c ^ xp.asarray(REPEAT_XOR)], axis=2).reshape(len(y), 144)
    bad = ((llr < 0) != (cc.ht_interleave(c, 1, 1, n_col=8, n_row=3, n_rot=2) > 0)).sum(axis=1)
    return xp.where(q <= -Q_MIN, 1, 0), bits, bad


def front_end(X, fs: float) -> list[Found]:
    """Every PPDU of every row whose SIG holds (CRC-4, tail, fixed bits, at most MAX_BAD decisions corrected)."""
    xp = xp_of(X)
    x = (X if X.ndim > 1 else X[None]).astype(xp.complex64, copy=False)
    x = ppdu.to_20msps(x, fs * SCALE)
    E, n_row = x.shape
    x = xp.concatenate([x, xp.zeros((E, TAIL), dtype=xp.complex64)], axis=1)      # ppdu.stf_candidates leaves the last 1024 samples of a row, half a millisecond here, to a next block
    N = n_row + TAIL
    out = [Found(x[r]) for r in range(E)]
    h = halves(x)
    for one, xx, offs in ((False, x, (0.0,)), (True, h.reshape(2 * E, N), (-HALF_HZ, HALF_HZ))):
        rows, starts, cfo, _, _, _, per_row = ppdu.stf_candidates(xx, per_row=True)
        for i, v in enumerate(np.asarray(to_host(per_row)).tolist()):
            out[i % E].n_plateaus += int(v)
        if not int(rows.shape[0]):
            continue
        k, seg, rows, ltf_abs, ltf, cfo, H, nv = _sync(xx, rows, starts, cfo / SCALE, one)
        if not int(k.shape[0]):
            continue
        code, bits, bad = (_sig_one if one else _sig_two)(seg, ltf, cfo, H, nv)
        snr = 10 * xp.log10(xp.maximum((xp.abs(H) ** 2).mean(axis=1) / nv, 1e-6))
        ok = xp.where(code == 2, sig_ok(bits, LONG), sig_ok(bits, SHORT)) if not one else sig_ok(bits, ONE)
        rows, start, code, bits, bad, snr, ok, cfo = (np.asarray(to_host(v)) for v in (rows, ltf_abs - (320 if one else 160), code, bits, bad, snr, ok & (code > 0), cfo))
        for r in rows.tolist():
            out[r % E].n_sigs += 1
        for i in np.nonzero(ok)[0].tolist():
            fmt = ONE if one else (SHORT, LONG)[int(code[i]) - 1]
            s = {n: int(v) for n, v in extract(bits[i].astype(np.uint8), SIG_SPEC[fmt]).items()}
            nf, nc = fixed_bits(s, fmt), 144 if one else 96
            if nf is None or bad[i] > MAX_BAD[nc]:
                continue
            p = Ppdu(fmt, 1 if one else 2 if s.get("ndp") or s.get("mu") else 2 << s["bw"], int(start[i]), s, np.packbits(bits[i].astype(np.uint8)).tobytes(), float(cfo[i]), float(snr[i]), int(bad[i]), nc, nf, offs[int(rows[i]) // E])
            layout(p)
            out[int(rows[i]) % E].ppdus.append(p)
    for f, xr in zip(out, x):
        f.ppdus = _apart(f.ppdus)
        _ends(xr[:n_row], f.ppdus)
    return out


def _apart(ps: list) -> list:
    """Each PPDU once: a candidate that starts inside an earlier PPDU of a band it shares is part of it (its D-STF, a payload that repeats)."""
    out: list = []
    for p in sorted(ps, key=lambda p: (p.start, p.n_bad / p.n_coded)):
        if not any(p.start < max(q.end, q.start + 400) - 40 and (q.offset_hz == p.offset_hz or q.offset_hz * p.offset_hz == 0) for q in out):
            out.append(p)
    return out


def _ends(x, ps: list) -> None:
    """Whether the power falls where each PPDU says it ends: a symbol before against a symbol after, half a guard interval left out on either side."""
    ps = [p for p in ps if p.n_sym is not None and p.end + 92 <= len(x)]
    if not ps:
        return
    xp = xp_of(x)
    e = xp.asarray(np.array([p.end for p in ps]))[:, None]
    a = xp.arange(80, dtype=xp.int64)[None, :]
    before, after = ((xp.abs(x[e + a + d]) ** 2).mean(axis=1) for d in (-88, 12))
    for p, v in zip(ps, np.asarray(to_host(before > after * 10 ** (END_DB / 10))).tolist()):
        p.ends = bool(v)


# ------------------------------------------------------------------------------------------------------ DATA
def _track(y, w: Width, k: np.ndarray, v: np.ndarray, wt, nv, smooth: int, block: int = 16):
    """Common phase of every symbol (averaged over `smooth` of them) and timing drift (a slope across the bins, one for `block` symbols) from pilots whose bins may change by the symbol. y (B, S, bins).
    The slope of a block is weighed against the block before: two clocks 40 ppm apart move by DRIFT rad a bin over a block, so what the noise of a few pilots adds to that is not followed."""
    xp = xp_of(y)
    B, S = y.shape[:2]
    col = np.zeros(2 * w.edge + 1, dtype=np.int64)
    col[w.bins + w.edge] = np.arange(len(w.bins))
    c, kk = xp.asarray(col[k + w.edge]), xp.asarray(k.astype(np.float32))
    z = xp.stack([y[:, xp.arange(S), c[:, j]] * xp.asarray(v[:, j])[None, :] * wt[:, c[:, j]] for j in range(k.shape[1])], axis=2)          # (B, S, P)
    phase, slope, s = xp.zeros((B, S), dtype=xp.float32), xp.zeros((B, S), dtype=xp.float32), xp.zeros(B, dtype=xp.float32)
    hold = 0.5 * nv / DRIFT ** 2 + 1e-20
    for a in range(0, S, block):
        zz, kb = z[:, a: a + block], kk[None, a: a + block]
        s0 = s
        n = zz.shape[1]
        for _ in range(3):
            u = zz * xp.exp(-1j * s[:, None, None] * kb)
            t = u.sum(axis=2)
            if smooth > 1 and n > 1:
                h = smooth // 2
                t = xp.stack([t[:, max(0, i - h): i + h + 1].sum(axis=1) for i in range(n)], axis=1)
            ph = xp.angle(t)
            u = u * xp.exp(-1j * ph)[:, :, None]
            km = (u.real * kb).sum(axis=(1, 2)) / xp.maximum(u.real.sum(axis=(1, 2)), 1e-20)
            dk = kb - km[:, None, None]
            s = s + (((dk * u.imag).sum(axis=(1, 2)) - hold * (s - s0)) / ((dk * dk * xp.abs(u)).sum(axis=(1, 2)) + hold)).astype(xp.float32)
        phase[:, a: a + block], slope[:, a: a + block] = ph, s[:, None]
    rot = phase[:, :, None] + slope[:, :, None] * xp.asarray(w.bins.astype(np.float32))[None, None, :]
    return (y * (xp.cos(rot) - 1j * xp.sin(rot))).astype(xp.complex64)


@dataclass
class Decoded:
    ppdu: Ppdu
    psdu_octets: int
    n_tried: int = 0
    mpdus: list = field(default_factory=list)      # octets of MPDUs whose FCS holds; in process only


def decodable(p: Ppdu, mhz) -> bool:
    nd = n_dbps(int(p.sig["mcs"]), p.mhz) if p.plain else None
    return bool(nd) and p.mhz in mhz and _octets(p, nd) >= 10 and _octets(p, nd) <= MAX_OCTETS


def _octets(p: Ppdu, nd: int) -> int:
    return (p.n_sym * nd - 14) // 8 if p.sig["aggregation"] else int(p.sig["length"])


def decode(x, ps: list, grid_mhz: int = 2, start_s: float = 0.0) -> list[Decoded]:
    """The PSDUs of `ps` (decodable ones) from a row at grid_mhz MSps (2: 1 and 2 MHz PPDUs, 4: 4 MHz ones). start_s: seconds to add to a PPDU's place to have it in
    this row. PPDUs of one width, MCS, guard, pilots and format go through the chain together."""
    groups: dict = {}
    for p in ps:
        s = p.sig
        groups.setdefault((p.mhz, p.fmt, s["mcs"], s["short_gi"], s["travelling"], p.offset_hz, int(p.n_sym).bit_length()), []).append(p)
    out = []
    band = {}
    for (mhz, _, _, _, _, off, _), g in groups.items():
        if mhz == 1:
            if off not in band:
                band[off] = halves(x[None], (off,))[0, 0]
            xx = band[off]
        else:
            xx = x
        out += _decode_group(xx, g, grid_mhz, start_s)
    return sorted(out, key=lambda d: d.ppdu.start)


def _decode_group(x, ps: list, grid: int, dt: float) -> list[Decoded]:
    xp = xp_of(x)
    p0 = ps[0]
    w, fs, nfft, m = WIDTHS[p0.mhz], grid * 1e6, 32 * grid, grid / 2
    cp, bins, s = nfft // 4, w.bins, p0.sig
    back = int(BACKOFF * m)
    start = np.array([int(round((p.start / FS + dt) * fs)) for p in ps])
    ltf = start + int((320 if p0.fmt == ONE else 160) * m)
    data = start + np.array([int((p.data - p.start) * m) for p in ps])
    cfo = xp.asarray(np.array([p.cfo_hz for p in ps]))
    S = max(p.n_sym for p in ps)
    n_sym = np.array([p.n_sym for p in ps])
    seg_len = int(data.max() - start.min() if len(ps) == 1 else (data - start).max()) + (S + 1) * (nfft + cp)
    seg, _ = ppdu._gather_rows(x[None], xp.zeros(len(ps), dtype=xp.int64), xp.asarray(start), seg_len)
    ltf, data = xp.asarray(ltf - start), xp.asarray(data - start)
    ex = lambda at, n, c, b: orx.extract_symbols(seg, at, n, nfft, c, cfo_hz=cfo, fs=fs, backoff=b, used_bins=bins)[0]  # noqa: E731
    known = xp.asarray(w.ltf[bins + w.edge])
    g = ex(ltf, 2, (2 * cp, 0), back)
    if p0.fmt == ONE:
        g = xp.concatenate([g, ex(ltf + 160, 2, cp, back)], axis=1)
    H, nv = orx.channel_from_training(g, known)
    if p0.fmt == LONG:                                                 # the part that may be beamformed has its own channel: D-LTF1 and SIG-B
        H, _ = orx.channel_from_training(ex(data - 2 * (nfft + cp), 2, cp, back), known)
    nv = xp.maximum(nv, 1e-9 * (xp.abs(H) ** 2).mean(axis=1) + 1e-30)
    g = ex(data, 1, cp, back)
    if S > 1:
        c = cp // 2 if s["short_gi"] else cp
        g = xp.concatenate([g, ex(data + nfft + cp, S - 1, c, min(back, c // 2))], axis=1)
    y, n = orx.equalize(g, H, noise_var=nv)
    n = xp.ascontiguousarray(n)
    nb, num, den = MOD[int(s["mcs"])]
    k, v = pilot_plan(w, S, bool(s["travelling"]))
    y = _track(y, w, k, v, xp.abs(H) ** 2, nv, 5 if nb <= 2 or p0.mhz == 1 else 3)
    dcol = np.array([np.nonzero(~np.isin(bins, kk))[0] for kk in k])       # (S, data tones): the pilots' bins may change by the symbol
    rows, dc = xp.arange(S)[:, None], xp.asarray(dcol)
    y, n = y[:, rows, dc], n[:, rows, dc]
    llr = qam.demap_soft(y, SCHEME[nb], "ieee80211", noise_var=n).reshape(len(ps), S, -1)
    llr = xp.where(xp.arange(S)[None, :, None] < xp.asarray(n_sym)[:, None, None], llr, 0).reshape(len(ps), -1)
    n_col = w.n_col
    llr = cc.ht_deinterleave(llr, nb, 1, n_col=n_col, n_row=w.n_data // n_col * nb, n_rot=w.n_rot)
    half = _repeat_combine(llr) if s["mcs"] == 10 else cc.depuncture(llr, f"{num}/{den}")
    nd = n_dbps(int(s["mcs"]), p0.mhz)
    bits, _, _ = viterbi_batch(half, S * nd, end=xp.asarray(n_sym * nd))
    desc, _ = wseq.descramble_ofdm(bits)
    desc = xp.concatenate([xp.zeros((len(ps), 8), dtype=desc.dtype), desc], axis=1)      # psdu._pack_psdus skips a 16-bit SERVICE field
    octs = np.array([_octets(p, nd) for p in ps])
    psdus, _, (ok, const) = psdu._pack_psdus(desc, octs, xp.zeros(len(ps), dtype=xp.float32), True)
    out = []
    for p, b, good, flat, no in zip(ps, psdus, ok.tolist(), const.tolist(), octs.tolist()):
        d = Decoded(p, no)
        if p.sig["aggregation"]:
            subs = psdu.ampdu_walk(b)
            d.n_tried, d.mpdus = len(subs), [m_ for m_, f in subs if f]
        else:
            d.n_tried, d.mpdus = 1, [b] if good and not flat else []
            for cut in range(1, 4) if no % 4 == 0 and not d.mpdus else ():      # radios on the market round LENGTH up to 4 octets (destevez.net, 2025): each shorter end is a try of its own
                d.n_tried += 1
                if not psdu._constant(b[:-cut]) and mac.fcs_ok(b[:-cut]):
                    d.mpdus = [b[:-cut]]
                    break
        out.append(d)
    return out


# ------------------------------------------------------------------------------------------------------ chance
def log10_random_sig(p: Ppdu, scale: float = 1.0) -> float:
    """log10 of the chance that random hard decisions come out as this SIG: the code words that pass the CRC-4, the tail and the fixed bits, each with the ball of the errors it had, over all words; never
    more than the CRC-4, the tail and the fixed bits alone allow (tests: random words)."""
    info = (36 if p.fmt == ONE else 48) - 10 - p.n_fixed
    ball = math.log10(sum(math.comb(p.n_coded, i) for i in range(p.n_bad + 1)))
    return min(-(10 + p.n_fixed) * math.log10(2), info * math.log10(2) + ball - p.n_coded * math.log10(2))


def log10_other_ofdm(p: Ppdu) -> float:
    """The same for a sender of the same clock whose field of the same place, modulation and code holds other bits: only CRC-4, tail and fixed bits tell, and LENGTH where the power falls at the end it
    gives (n_lengths of its 512 values would)."""
    return -(10 + p.n_fixed) * math.log10(2) + (math.log10(p.n_lengths / 512) if p.ends else 0.0)


def frame_kind(mpdu: bytes) -> tuple[str, bool | None]:
    """(type of an MPDU, its Protected bit or None where the frame has none): 9.2.4.1 and, for the short frames of protocol version 1, their name only. No other field is read."""
    if mpdu[0] & 3:
        return "short frame (PV1)", None
    t, s = mpdu[0] >> 2 & 3, mpdu[0] >> 4
    if t == 3:
        return "S1G beacon" if s == 1 else "extension", None
    return {0: mac.MGMT_SUBTYPE_NAMES, 1: mac.CTRL_SUBTYPE_NAMES, 2: {}}[t].get(s, mac.TYPE_NAMES[t]), bool(mpdu[1] & 0x40)


__all__ = ["frame_kind", "FS", "SHORT", "LONG", "ONE", "WIDTHS", "OCCUPIED_HZ", "Ppdu", "Found", "Decoded", "front_end", "decode", "decodable", "n_dbps", "pilot_plan", "sig_crc", "sig_ok", "halves", "repeat_bits",
           "log10_random_sig", "log10_other_ofdm"]
