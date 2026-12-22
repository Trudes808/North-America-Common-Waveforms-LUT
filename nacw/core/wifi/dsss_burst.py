"""802.11b DSSS: every PPDU in a long band cut (a whole capture of one 20-22 MHz channel, many PPDUs among
Bluetooth and OFDM bursts), on NumPy or CuPy.

    bursts = find_bursts(y, fs)                 # runs of Barker-11 periodicity over the whole row
    rec = receive(y, fs, bursts)                # rx_80211b on one row per burst, plus follow-up rows
    rec.ppdus                                   # host list of Ppdu (SFD time, preamble, PLCP header, payload ...)

`nacw.core.dsp.dsss.rx_80211b` receives ONE PPDU per row (its fold and its SFD search take the whole row). This
module cuts the rows.

find_bursts
-----------
1. |c|^2 of the Barker-11 matched filter (`dsss.code_template`, rectangular chips at 11 Mchip/s) over the whole
   row: FFT correlation (`correlate.xcorr_bank`) in overlapping chunks of CHUNK samples.
2. Folded modulo the symbol period P = fs / 1 MHz (any fs: a fractional P is binned by exact phase into round(P)
   bins and normalised by the bin counts) in blocks of BLOCK_SYM symbols: (blocks, bins).
3. Sliding sum over WIN_BLOCKS blocks (32 us). Window metric = peak / mean of the folded profile: a DSSS burst
   puts its energy in the main lobe of the Barker correlation at one phase (P / main-lobe width: ~5-10 at high SNR,
   ~3 at -5 dB in-band SNR); noise or OFDM spread it over the bins (the peak / mean of round(P) sums of 32 unit
   exponentials: 1.3-1.6). Windows >= ON_PMR are on.
4. Runs of on windows -> sample ranges (the window extent), merged across gaps shorter than MERGE_US, widened by
   MARGIN_US, dropped when shorter than MIN_US (the shortest PPDU, a short-preamble ACK, lasts 152 us).
This is a pre-filter: nothing is claimed from it. The SFD, the SYNC check and the PLCP header CRC-16 decide.

receive
-------
Rows go through `rx_80211b` grouped by length (zero padded to the next power of two), one call per group.
rx_80211b keeps the earliest SFD of a row, and one run of Barker periodicity may hold several PPDUs (back-to-back
frames of two transmitters, a data frame and its ACK 10 us later). Its chip-timing fit tolerates a drift in
proportion to the row length (zero padding included), so in a long row a second PPDU's phase enters the fit and
neither decodes. Hence every row is either short or holds one PPDU:
  * pass 1 cuts every burst into probe rows of PROBE_US, PROBE_HOP_US apart (every SYNC check + SFD + header lies
    whole in one of them);
  * a PPDU whose header passes is decoded again from a row that holds it alone ("tight": from MARGIN_US before
    its SYNC to TIGHT_POST_US after its payload, after its header for CCK), unless its row already is one; its
    span (SYNC start to payload end) is then covered;
  * after an SFD whose header failed: probe rows over the rest of the row;
  * after every pass: probe rows over the parts of every burst that no decoded PPDU covers.
Passes stop when no new row is left (at most MAX_PASSES). PPDUs are kept once (by absolute SFD time, +-2 us; a
passing header replaces a failed one). The 1 Mbit/s payloads of long-preamble PPDUs are re-decided coherently
(`coherent_payload`: a square-law phase reference over +-16 symbols; about half the bit errors of rx_80211b's
differential detection near the FCS threshold, +3 to +6 valid FCS per second on the real looks); every other
payload keeps rx_80211b's differential decisions. A payload counts as complete only when its whole LENGTH lies
inside the row it was decoded from (1 / 2 Mbit/s) or inside the capture (CCK).

Positions searched (for a false-alarm bound): every row contributes the symbols it holds (b - a) / P to
`n_positions`, the SFD start positions examined. An SFD whose header does not lie whole inside the row's own
samples (it would sit in the zero padding, where the despread "symbols" are FFT round-off) is ignored.

CCK (5.5 / 11 Mbit/s) payloads are not Barker-spread: the burst of such a PPDU ends after its PLCP header and the
payload is demodulated from `y` itself (`nacw.core.wifi.dsss_cck`) at the timing and carrier offset of its
header, so no row needs to hold it.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from fractions import Fraction

import numpy as np

from ..backend import to_host, xp_of
from ..dsp import dsss
from ..dsp.correlate import xcorr_bank
from ..dsp.ragged import bincount_sum
from ..dsp.segments import segment_max

SYMBOL_RATE = 1.0e6
CHIP_RATE = 11.0e6
CHUNK = 1 << 16                 # samples per correlation chunk
BLOCK_SYM = 4                   # symbols per fold block
WIN_BLOCKS = 8                  # blocks per sliding window (32 us)
ON_PMR = 2.5                    # window peak / mean of the folded |c|^2 profile
MERGE_US = 12.0                 # runs closer than this are one burst
MARGIN_US = 8.0                 # widened by this on both sides
MIN_US = 64.0                   # shorter runs are dropped (the window alone spans 32 us)
MAX_PASSES = 8
TIGHT_PRE_US = 50.0             # a row holds one PPDU alone when it starts at most this before its SYNC
TIGHT_POST_US = 24.0            # ... and ends at most this after its payload (CCK: after its header)
PROBE_US = 480.0                # first rows: at most this long ...
PROBE_HOP_US = 320.0            # ... and this far apart
MIN_ROW_US = 140.0              # a follow-up row shorter than this cannot hold a PPDU (short preamble + header 96 us)
MAX_ROW_SAMPLES = 1 << 24       # samples per rx_80211b call (rows x padded length)
DEDUP_US = 2.0
COHERENT = True                 # 1 Mbit/s long-preamble payloads decided coherently (coherent_payload)
COH_HALF = 16                   # phase reference over +-16 symbols


# ============================================================================================ bursts
@dataclass
class DsssBursts:
    """Runs of Barker-11 periodicity in one row (host arrays)."""

    start: np.ndarray           # (K,) int64 first sample
    end: np.ndarray             # (K,) int64 one past the last sample
    pmr: np.ndarray             # (K,) float32 largest window metric in the run
    period: float               # samples per symbol, fs / 1 MHz
    n_windows: int              # windows tested
    n_samples: int              # row length
    on_fraction: float          # fraction of windows on

    def __len__(self) -> int:
        return int(self.start.shape[0])


def barker_power(y, fs: float, chunk: int = CHUNK):
    """|c|^2 of the Barker-11 matched filter (rectangular chips, 11 Mchip/s) over a 1-D row, valid mode:
    (N - L + 1,) float32, c[n] = sum_k y[n + k] t[k] (unnormalised)."""
    xp = xp_of(y)
    t = dsss.code_template(dsss.barker11(), CHIP_RATE, fs)
    taps = xp.asarray(t.taps)
    L = int(taps.shape[0])
    N = int(y.shape[-1])
    W = N - L + 1
    if W < 1:
        return xp.zeros(0, dtype=xp.float32)
    S = int(min(chunk, max(W, 1)))
    nb = int(math.ceil(W / S))
    pad = nb * S + L - 1 - N
    yp = y.astype(xp.complex64, copy=False)
    if pad > 0:
        yp = xp.concatenate([yp, xp.zeros(pad, dtype=xp.complex64)])
    idx = xp.arange(nb, dtype=xp.int64)[:, None] * S + xp.arange(S + L - 1, dtype=xp.int64)[None, :]
    c = xcorr_bank(yp[idx], taps, normalize=False)[:, 0, :]           # (nb, S) |c|
    return (c * c).reshape(-1)[:W].astype(xp.float32)


def fold_blocks(p, period: float, block_sym: int = BLOCK_SYM):
    """|c|^2 folded modulo the symbol period in blocks of `block_sym` symbols: (n_blocks, G) float32 mean per
    phase bin (G = round(period) bins; a fractional period is binned by exact phase)."""
    xp = xp_of(p)
    W = int(p.shape[0])
    Pi = int(round(period))
    if abs(period - Pi) < 1e-9:
        nblk = W // (block_sym * Pi)
        if nblk < 1:
            return xp.zeros((0, Pi), dtype=xp.float32)
        return p[: nblk * block_sym * Pi].reshape(nblk, block_sym, Pi).mean(axis=1)
    G = max(2, Pi)
    Kp = block_sym * period
    nblk = int(W // Kp)
    if nblk < 1:
        return xp.zeros((0, G), dtype=xp.float32)
    n_use = int(math.floor(nblk * Kp))
    fr = Fraction(period).limit_denominator(4096)             # period = num / den samples (30.72 = 768 / 25)
    num, den = fr.numerator, fr.denominator
    if abs(num / den - period) < 1e-9 * period and n_use * den < (1 << 62):
        u = xp.arange(n_use, dtype=xp.int64) * den            # time in units of 1 / den samples (exact)
        bins = (u % num) * G // num
        blk = xp.minimum(u // (block_sym * num), nblk - 1)
    else:
        n = xp.arange(n_use, dtype=xp.float64)
        bins = xp.minimum(xp.floor(xp.mod(n, period) / period * G).astype(xp.int64), G - 1)
        blk = xp.minimum(xp.floor(n / Kp).astype(xp.int64), nblk - 1)
    key = blk * G + bins
    s = bincount_sum(key, p[:n_use], nblk * G).reshape(nblk, G)            # deterministic on the device too
    cnt = xp.bincount(key, minlength=nblk * G).reshape(nblk, G)
    return (s / xp.maximum(cnt, 1)).astype(xp.float32)


def find_bursts(y, fs: float, *, on_pmr: float = ON_PMR, block_sym: int = BLOCK_SYM, win_blocks: int = WIN_BLOCKS,
                merge_us: float = MERGE_US, margin_us: float = MARGIN_US, min_us: float = MIN_US) -> DsssBursts:
    """Runs of Barker-11 periodicity in the 1-D row y (see the module docstring). One host transfer of the run
    boundaries."""
    xp = xp_of(y)
    period = fs / SYMBOL_RATE
    N = int(y.shape[-1])
    empty = DsssBursts(np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0, np.float32), period, 0, N, 0.0)
    p = barker_power(y, fs)
    prof = fold_blocks(p, period, block_sym)                              # (nblk, G)
    nblk, G = int(prof.shape[0]), int(prof.shape[1])
    if nblk < win_blocks:
        return empty
    cs = xp.concatenate([xp.zeros((1, G), dtype=xp.float64), xp.cumsum(prof.astype(xp.float64), axis=0)], axis=0)
    sw = cs[win_blocks:] - cs[:-win_blocks]                               # (nw, G) window sums
    nw = int(sw.shape[0])
    mean = sw.mean(axis=1)
    pk = sw.max(axis=1)
    pmr = xp.where(mean > 0, pk / xp.where(mean > 0, mean, 1.0), 0.0).astype(xp.float32)
    on = pmr >= on_pmr
    d = xp.diff(xp.concatenate([xp.zeros(1, dtype=xp.int8), on.astype(xp.int8), xp.zeros(1, dtype=xp.int8)]))
    rs = xp.nonzero(d == 1)[0]
    re = xp.nonzero(d == -1)[0]                                           # windows [rs, re)
    if int(rs.shape[0]) == 0:
        empty.n_windows, empty.on_fraction = nw, 0.0
        return empty
    cmax = segment_max(pmr[None, :], xp.zeros_like(rs), rs, re)              # largest metric of each run
    Kp = block_sym * period
    from .rows import host_many
    rs_h, re_h, cm_h, on_frac = host_many([rs, re, cmax, on.mean()])        # one transfer (phase 8F4)
    a = np.floor(rs_h * Kp).astype(np.int64)
    b = np.ceil((re_h - 1 + win_blocks) * Kp).astype(np.int64)
    mg = int(round(merge_us * period))
    # merge runs closer than merge_us (host: one entry per run)
    new = np.ones(len(a), dtype=bool)
    new[1:] = (a[1:] - np.maximum.accumulate(b)[:-1]) >= mg
    gid = np.cumsum(new) - 1
    ng = int(gid[-1]) + 1
    A = np.full(ng, np.iinfo(np.int64).max, dtype=np.int64)
    B = np.zeros(ng, dtype=np.int64)
    M = np.zeros(ng, dtype=np.float32)
    np.minimum.at(A, gid, a)
    np.maximum.at(B, gid, b)
    np.maximum.at(M, gid, cm_h.astype(np.float32))
    ok = (B - A) >= min_us * period
    m = int(round(margin_us * period))
    return DsssBursts(np.clip(A[ok] - m, 0, N), np.clip(B[ok] + m, 0, N), M[ok], period, nw, N, float(on_frac))


# ============================================================================================ PPDUs
RATE_OF_SIGNAL = {0x0A: 1.0, 0x14: 2.0, 0x37: 5.5, 0x6E: 11.0}
SYNC_SYMBOLS = {1: 128, 2: 56}            # preamble code (rx_80211b) -> SYNC symbols
HEADER_SYMBOLS = {1: 48, 2: 24}           # PLCP header symbols (long: 48 DBPSK, short: 24 DQPSK)


@dataclass
class Ppdu:
    """One 802.11b PPDU whose SFD was found (times in samples of the band cut `y`, fractional)."""

    t_sfd: float                    # code epoch of the first SFD symbol
    preamble: str                   # "long" / "short"
    crc_ok: bool                    # PLCP header CRC-16
    signal: int
    service: int
    length_us: int
    rate_mbps: float                # 0 for a SIGNAL that is not one of the four rates
    t_payload: float = math.nan     # code epoch of the first payload symbol (first chip of a CCK payload)
    t_end: float = math.nan         # end of the PPDU: t_payload + LENGTH us
    period: float = 0.0             # tracked samples per 1 us symbol
    chip_rate_ppm: float = 0.0
    cfo_hz: float = 0.0
    snr_db: float = 0.0
    payload_bits: np.ndarray | None = None      # 1 / 2 Mbit/s: descrambled payload bits (complete payloads only)
    payload_complete: bool = False  # the whole LENGTH lies inside the row (1 / 2 Mbit/s) or the capture (CCK)
    payload_power: float = 0.0      # mean |despread symbol|^2 over the payload / over SFD + header (1 / 2 Mbit/s)
    hdr_symbols: np.ndarray | None = None       # despread symbols from the one before the SFD to the header's last
    hdr_times: np.ndarray | None = None         # their code epochs
    row: tuple = ()                 # (pass, first sample, end sample) of the row it was decoded from


@dataclass
class DsssReceive:
    """Every PPDU found in one band cut, and what was searched."""

    ppdus: list = field(default_factory=list)   # Ppdu with an SFD, in time order (header CRC passed or not)
    n_rows: int = 0                 # rows through rx_80211b (all passes)
    n_positions: int = 0            # symbols in those rows: SFD start positions examined (upper bound)
    n_passes: int = 0
    n_samples: int = 0
    period: float = 0.0
    bursts: DsssBursts | None = None

    @property
    def headers(self) -> list:
        """The PPDUs whose PLCP header CRC-16 passed with one of the four SIGNAL rates."""
        return [p for p in self.ppdus if p.crc_ok and p.rate_mbps > 0]


def _padded_length(n: int, period: float) -> int:
    """Row length after padding: the next power of two, at least 256 symbols (few rx_80211b calls per pass)."""
    n = max(int(n), int(math.ceil(256 * period)))
    return 1 << int(math.ceil(math.log2(n)))


def _buckets(segs, period: float):
    """Group (a, b) segments by padded length (`_padded_length`), each group cut into calls of at most
    MAX_ROW_SAMPLES samples. Yields (L, [(a, b), ...])."""
    groups: dict[int, list] = {}
    for a, b in segs:
        L = _padded_length(int(b - a), period)
        groups.setdefault(L, []).append((int(a), int(b)))
    for L in sorted(groups):
        g = groups[L]
        per = max(1, MAX_ROW_SAMPLES // L)
        for i in range(0, len(g), per):
            yield L, g[i: i + per]


def _rows(y, segs, L: int):
    """(B, L) complex64 rows y[a : b], zero padded after b (and past the end of y): one gather."""
    xp = xp_of(y)
    N = int(y.shape[-1])
    a = xp.asarray(np.array([s[0] for s in segs], dtype=np.int64))
    b = xp.asarray(np.array([min(s[1], N) for s in segs], dtype=np.int64))
    idx = a[:, None] + xp.arange(L, dtype=xp.int64)[None, :]
    ok = idx < b[:, None]
    return xp.where(ok, y[xp.clip(idx, 0, N - 1)], 0).astype(xp.complex64)


def coherent_payload(rx, fs: float, half: int = COH_HALF):
    """1 Mbit/s payload bits of the long-preamble rows of an rx_80211b result, decided coherently: (B, 2 Mp) uint8
    laid out as `rx.payload_bits` (the first `rx.payload_nbits` valid); the other rows keep rx_80211b's
    differential decisions.

    From the SYNC symbol 8 before the SFD to the payload's end every symbol is DBPSK. The despread symbols, de-rotated
    by the row's carrier offset, are squared (y^2 / |y|: the modulation goes, the carrier phase doubles), summed over
    +-`half` neighbours (k itself left out) and halved in angle (unwrapped along the PPDU): a phase reference psi_k
    with one global pi ambiguity, which phase differences do not see. Each symbol's phase is decided against it
    (psi_k or psi_k + pi) and consecutive decided phases give the scrambled bits, descrambled from the header's last
    7. Coherent decisions of differentially encoded BPSK make about half the bit errors of differential detection
    near the FCS threshold."""
    from ..seq import wifi as _w
    xp = xp_of(rx.track.symbols)
    y = rx.track.symbols
    B, M = y.shape
    k = xp.arange(M, dtype=xp.int64)[None, :]
    use = rx.sfd_found & (rx.preamble == 1) & (rx.header["signal"] == 0x0A) & rx.payload_supported
    sfd = xp.where(rx.sfd_found, rx.sfd_symbol, 0).astype(xp.int64)[:, None]
    p0 = sfd + 16 + 48
    p1 = p0 + rx.payload_count.astype(xp.int64)[:, None]
    lo = xp.maximum(sfd - 8, 0)
    region = (k >= lo) & (k < p1) & (k < rx.track.count.astype(xp.int64)[:, None]) & use[:, None]
    theta = 2 * np.pi * xp.nan_to_num(rx.cfo_hz) * rx.track.period / float(fs)
    yr = (y * xp.exp(-1j * theta[:, None] * k)).astype(xp.complex64)
    mag = xp.abs(yr)
    w = xp.where(region, yr * yr / xp.where(mag > 0, mag, 1), 0).astype(xp.complex64)
    cs = xp.concatenate([xp.zeros((B, 1), dtype=xp.complex64), xp.cumsum(w, axis=1)], axis=1)
    R = (xp.take_along_axis(cs, xp.clip(k + half + 1, 0, M), axis=1)
         - xp.take_along_axis(cs, xp.clip(k - half, 0, M), axis=1) - w)
    psi = 0.5 * xp.unwrap(xp.where(region, xp.angle(R), 0.0), axis=1)
    flip = xp.real(yr * xp.exp(-1j * psi).astype(xp.complex64)) < 0
    phi = psi + np.pi * flip
    dphi = xp.concatenate([xp.zeros((B, 1)), phi[:, 1:] - phi[:, :-1]], axis=1)
    bit = (xp.cos(dphi) < 0).astype(xp.uint8)
    Mp = int(rx.payload_bits.shape[-1]) // 2

    def take(a, start, n):
        return xp.take_along_axis(a, xp.clip(start + xp.arange(n, dtype=xp.int64)[None, :], 0, M - 1), axis=1)
    b1 = _w.descramble_selfsync(xp.concatenate([take(bit, p0 - 7, 7), take(bit, p0, Mp)], axis=1))[:, 7:]
    b1 = xp.concatenate([b1, xp.zeros((B, Mp), dtype=xp.uint8)], axis=1)
    on = xp.arange(2 * Mp)[None, :] < rx.payload_nbits[:, None]
    return xp.where(use[:, None] & on, b1, rx.payload_bits).astype(xp.uint8)


def _run_calls(y, fs: float, segs):
    """rx_80211b over every segment (bucketed); yields (segments, host dict of per-row results)."""
    from ..dsp import dsss as _d
    xp = xp_of(y)
    for L, grp in _buckets(segs, fs / SYMBOL_RATE):
        rows = _rows(y, grp, L)
        rx = _d.rx_80211b(rows, fs)
        B = len(grp)
        found = rx.sfd_found
        sfd_sym = xp.where(found, rx.sfd_symbol, 0).astype(xp.int64)
        hdr_n = xp.where(rx.preamble == 2, 24, 48).astype(xp.int64)
        # despread symbols from the one before the SFD to the header's last (CCK reference and training)
        span = 1 + 16 + 48
        M = rx.track.symbols.shape[-1]
        j = xp.clip(sfd_sym[:, None] - 1 + xp.arange(span, dtype=xp.int64)[None, :], 0, M - 1)
        valid = xp.arange(span)[None, :] < (1 + 16 + hdr_n)[:, None]
        hs = xp.where(valid, xp.take_along_axis(rx.track.symbols, j, axis=1), 0)
        ht = xp.where(valid, xp.take_along_axis(rx.track.times, j, axis=1), np.nan)
        # payload power over SFD + header vs over the payload (an MPDU must lie inside its burst)
        cnt = rx.track.count
        mag = xp.abs(rx.track.symbols) ** 2
        k = xp.arange(M, dtype=xp.int64)[None, :]
        p0 = sfd_sym + 16 + hdr_n                                          # first payload symbol index
        in_h = (k >= sfd_sym[:, None]) & (k < p0[:, None]) & (k < cnt[:, None])
        n_pay = rx.payload_count.astype(xp.int64)
        in_p = (k >= p0[:, None]) & (k < (p0 + n_pay)[:, None]) & (k < cnt[:, None])
        ph = (mag * in_h).sum(axis=1) / xp.maximum(in_h.sum(axis=1), 1)
        pp = (mag * in_p).sum(axis=1) / xp.maximum(in_p.sum(axis=1), 1)
        out = {
            "found": found, "preamble": rx.preamble, "sfd_time": rx.sfd_time, "crc_ok": rx.header["crc_ok"],
            "signal": rx.header["signal"], "service": rx.header["service"], "length_us": rx.header["length_us"],
            "supported": rx.payload_supported, "nbits": rx.payload_nbits, "ptime": rx.payload_time,
            "cfo": rx.cfo_hz, "snr": rx.snr_db, "period": rx.track.period, "ppm": rx.track.chip_rate_ppm,
            "hs": hs, "ht": ht, "pow_ratio": xp.where(ph > 0, pp / xp.where(ph > 0, ph, 1), 0),
        }
        # phase 8F4: the per-row results of the call in one transfer (rows.host_many; was one read per array), the
        # payload bits in a second one when a row has a 1 / 2 Mbit/s payload
        from .rows import host_many
        names = list(out)
        host = dict(zip(names, host_many([out[k_] for k_ in names])))
        if bool(host["supported"].any()):
            host["bits"] = to_host(coherent_payload(rx, fs) if COHERENT else rx.payload_bits)
        else:
            host["bits"] = None
        host["B"] = B
        yield grp, host


def _probes(a: int, b: int, period: float) -> list:
    """Rows of at most PROBE_US covering [a, b), PROBE_HOP_US apart (consecutive rows overlap by more than SYNC
    check + SFD + long header, 80 us, so every SFD and its header lie whole in one row)."""
    W, H = PROBE_US * period, PROBE_HOP_US * period
    if b - a <= W + (W - H):
        return [(int(a), int(b))]
    out, s = [], float(a)
    while True:
        e = min(float(b), s + W)
        out.append((int(s), int(e)))
        if e >= b:
            break
        s += H
    return out


def _uncovered(a: int, b: int, spans, pad: float) -> list:
    """The parts of [a, b) outside every span (t0, t1) widened by pad."""
    parts, cur = [], float(a)
    for t0, t1 in sorted(spans):
        if t1 + pad <= cur or t0 - pad >= b:
            continue
        if t0 - pad > cur:
            parts.append((int(cur), int(t0 - pad)))
        cur = max(cur, t1 + pad)
    if cur < b:
        parts.append((int(math.ceil(cur)), int(b)))
    return parts


def receive(y, fs: float, bursts: DsssBursts | None = None, max_passes: int = MAX_PASSES) -> DsssReceive:
    """Every 802.11b PPDU in the 1-D band cut y (complex baseband at fs, the channel centred): see the module
    docstring. Rows go through rx_80211b on y's device; the PPDU table is on the host."""
    period = fs / SYMBOL_RATE
    N = int(y.shape[-1])
    if bursts is None:
        bursts = find_bursts(y, fs)
    rec = DsssReceive(n_samples=N, period=period, bursts=bursts)
    burst_segs = [(int(a), int(b)) for a, b in zip(bursts.start, bursts.end)]
    segs = [r for a, b in burst_segs for r in _probes(a, b, period)]
    min_row = MIN_ROW_US * period
    dedup = DEDUP_US * period
    pad = 2 * period
    seen: list[float] = []           # SFD times of the PPDUs kept (header passed)
    failed: list = []                # SFDs whose header failed (kept unless a row decodes them)
    spans: list = []                 # (start of SYNC, end of payload) of every PPDU whose header passed
    done: set = set()
    forced: set = set()              # rows cut around one PPDU: kept whatever their length
    for pas in range(max_passes):
        segs = [(a, b) for a, b in segs if (b - a >= min_row or (a, b) in forced) and a < N and (a, b) not in done]
        if not segs:
            break
        done.update(segs)
        rec.n_passes = pas + 1
        nxt = []
        for grp, h in _run_calls(y, fs, segs):
            rec.n_rows += len(grp)
            for r, (a, b) in enumerate(grp):
                rec.n_positions += int(math.ceil((b - a) / period))
                if not bool(h["found"][r]):
                    continue
                pre = int(h["preamble"][r])
                t_sfd = a + float(h["sfd_time"][r])
                if t_sfd + (16 + HEADER_SYMBOLS[pre]) * period > b:
                    continue                                              # in the zero padding
                crc = bool(h["crc_ok"][r])
                sig = int(h["signal"][r])
                rate = RATE_OF_SIGNAL.get(sig, 0.0) if crc else 0.0
                new = not any(abs(t_sfd - s_) < dedup for s_ in seen)
                if not crc or rate == 0.0:
                    nxt.extend(_probes(int(t_sfd + 16 * period), b, period))  # look again after this SFD
                    if not any(abs(t_sfd - q.t_sfd) < dedup for q in failed):
                        failed.append(Ppdu(t_sfd=t_sfd, preamble="short" if pre == 2 else "long", crc_ok=crc,
                                              signal=sig, service=int(h["service"][r]),
                                              length_us=int(h["length_us"][r]), rate_mbps=rate,
                                              period=float(h["period"][r]), cfo_hz=float(h["cfo"][r]),
                                              snr_db=float(h["snr"][r]), row=(pas, a, b)))
                    continue
                per = float(h["period"][r])
                length = int(h["length_us"][r])
                t_pay = a + float(h["ptime"][r])
                t_end = t_pay + length * per
                t_start = t_sfd - SYNC_SYMBOLS[pre] * per
                barker = rate <= 2.0
                if not new:
                    continue
                last = pas == max_passes - 1
                # decode the payload from a row that holds this PPDU alone (another PPDU in the row pulls the
                # fold and the chip-timing fit to its own phase); a CCK payload is read from y itself
                tight_end = int(min(N, math.ceil((t_end if barker else t_pay) + TIGHT_POST_US * period)))
                tight = (a >= t_start - TIGHT_PRE_US * period and b <= tight_end + 2 * period
                         and (not barker or t_end <= b or t_end > N))
                if not tight and not last:
                    spans.append((t_start, t_end))
                    row1 = (int(max(0, t_start - MARGIN_US * period)), tight_end)
                    forced.add(row1)
                    nxt.append(row1)
                    continue
                seen.append(t_sfd)
                spans.append((t_start, t_end))
                complete = (t_end <= b if barker else t_end <= N)
                bits = None
                if barker and complete and h["bits"] is not None and bool(h["supported"][r]):
                    nb = int(h["nbits"][r])
                    bits = np.asarray(h["bits"][r, :nb], dtype=np.uint8)
                nh = 1 + 16 + HEADER_SYMBOLS[pre]
                rec.ppdus.append(Ppdu(
                    t_sfd=t_sfd, preamble="short" if pre == 2 else "long", crc_ok=True, signal=sig,
                    service=int(h["service"][r]), length_us=length, rate_mbps=rate, t_payload=t_pay, t_end=t_end,
                    period=per, chip_rate_ppm=float(h["ppm"][r]), cfo_hz=float(h["cfo"][r]), snr_db=float(h["snr"][r]),
                    payload_bits=bits, payload_complete=bool(complete), payload_power=float(h["pow_ratio"][r]),
                    hdr_symbols=np.asarray(h["hs"][r, :nh]), hdr_times=a + np.asarray(h["ht"][r, :nh], dtype=np.float64),
                    row=(pas, a, b)))
        # what the bursts hold outside the PPDUs decoded so far (a second PPDU in the same run of periodicity)
        for a, b in burst_segs:
            for u0, u1 in _uncovered(a, b, spans, pad):
                nxt.extend(_probes(u0, u1, period))
        segs = sorted(set(nxt))
    rec.ppdus.extend(q for q in failed if not any(abs(q.t_sfd - s_) < dedup for s_ in seen))
    rec.ppdus.sort(key=lambda p: p.t_sfd)
    return rec


__all__ = ["DsssBursts", "barker_power", "fold_blocks", "find_bursts", "Ppdu", "DsssReceive", "receive", "coherent_payload",
           "RATE_OF_SIGNAL", "SYNC_SYMBOLS", "HEADER_SYMBOLS"]
