"""The unidentified 9.6 kBd FHSS beacon of ISM 900 (`ism900_fhss_beacon_a`): constants and the device-array search.

Measured on the OTA, sweep and X410 ISM 900 looks (2026-11-03, -10, -16; N320 and X410; docs/dev/reports/
2026-12-21_wave3b_ism900_hopper.md). The protocol has no name; these are its measured constants.

    on air   ~0.95 ms of unmodulated carrier, 32-bit preamble 1010..., 31-bit sync SYNC, then (stuffed) a 16-bit field
             and a 16-bit check, then zeros. A complement bit follows any STUFF_RUN identical bits (field, check, tail).
    PHY      2-FSK without shaping, RATE (9595.87 Bd) at about +-DEV (20 kHz)
    channels f_k = GRID_F0 + k GRID_STEP, k = K_LO..K_HI (53 channels, 905.58-924.40 MHz), one packet per 31.25 ms
             slot in a fixed 53-hop order
    check    CRC-16 with the reflected 0x8005 table (0xA001, the CRC-16/ARC and Modbus table) over the field's two
             bytes (MSB first on air), sent big-endian, from a preset (one value in every look so far). The preset may be
             a per-system value: `implied_preset` recovers it from one packet (the map preset -> register is a
             bijection), and packets of one system agree on it.

The search (`search_rows`) runs on NumPy or CuPy arrays end to end and hands the host one small array at the end:

    channel_rows(y, fs, fc, fks)     one FFT of the band cut, then every grid channel as a row at CH_FS (slices + IFFT)
    soft_rows(rows, fs)              per-sample soft symbol: (|upper tone|^2 - |lower tone|^2) / sum over one symbol
    search_rows(rows, fs, n_valid)   the 63-bit preamble + sync pattern at RATE (every sample of every row a window),
                                     the best position per pattern-length block, its hard pattern errors, the 40 bits
                                     after it de-stuffed into field and check, the implied preset; one transfer

Primitives that belong in shared code later: crc16_a001 / crc16_a001_words (nacw/core/fec/crc.py) and stuff /
destuff / destuff_rows (nacw/core/bits.py).
"""
from __future__ import annotations

import math

import numpy as np

from .backend import to_host, xp_of

RATE = 26e6 * 387 * 2 ** 8 / 2 ** 28        # 9595.87 Bd (measured 9595.8 +- 0.3)
DEV = 20.0e3                                # +-19.6 (tone peaks) to +-20.5 kHz (discriminator) measured
GRID_F0 = 900.156e6
GRID_STEP = 26e6 * 3648 / 2 ** 18           # 361816.4 Hz (measured 361.81 +- 0.01 kHz)
K_LO, K_HI = 15, 67
SLOT_S = 0.03125
PREAMBLE = "10" * 16
SYNC = "1111101101110010101101011101110"
PATTERN = PREAMBLE + SYNC                   # 63 bits
STUFF_RUN = 8
BODY_BITS = 32                              # field 16 + check 16 (de-stuffed)
RAW_BODY = 40                               # bits read after the pattern (at most 4 stuffed bits in 32)
LEAD_S = 0.95e-3
PACKET_S = (len(PATTERN) + BODY_BITS + 2) / RATE      # preamble start to the end of the check (~10.1 ms)
ON_AIR_S = 12.2e-3                          # lead-in to the end of the burst (12.1 to 12.4 ms): what follows the check is not decoded
CH_FS = 240e3                               # per-channel rate of the rows (25.0 samples per symbol)
CH_GUARD_HZ = 80e3                          # a channel is searched when f_k +- this lies inside the cut
EVENT_HALF_HZ = 60e3                        # an event's band: the two tones and their keying sidebands (the detector's boxes on these packets are 90-360 kHz)
THR = 0.55                                  # normalised soft correlation a candidate must reach
MAX_ERR = 8                                 # hard pattern errors (of 63) a candidate may have
CHECK_BITS = 16

_PAT = np.array([1.0 if c == "1" else -1.0 for c in PATTERN], np.float32)
_PAT_BITS = np.array([1 if c == "1" else 0 for c in PATTERN], np.uint8)


def channel_freqs(k_lo: int = K_LO, k_hi: int = K_HI) -> np.ndarray:
    return GRID_F0 + np.arange(k_lo, k_hi + 1) * GRID_STEP


def channel_index(f: float) -> int:
    return int(round((f - GRID_F0) / GRID_STEP))


# ------------------------------------------------------------------------------------------------ check
def _table() -> np.ndarray:
    t = np.zeros(256, np.uint32)
    for i in range(256):
        c = i
        for _ in range(8):
            c = (c >> 1) ^ 0xA001 if c & 1 else c >> 1
        t[i] = c
    return t


T_A001 = _table()


def crc16_a001(data: bytes, preset: int) -> int:
    """CRC-16 with the reflected 0x8005 table (0xA001), from `preset`, no final XOR (one message, host)."""
    c = int(preset) & 0xFFFF
    for b in data:
        c = (c >> 8) ^ int(T_A001[(c ^ b) & 0xFF])
    return c


def crc16_a001_words(fields, preset, xp=None):
    """The same over many 16-bit fields (two bytes each, MSB first), any array namespace; `preset` scalar or array."""
    xp = xp or xp_of(fields)
    t = xp.asarray(T_A001)
    f = fields.astype(xp.uint32)
    c = (xp.zeros_like(f) + xp.asarray(preset, dtype=xp.uint32)) & 0xFFFF
    for byte in ((f >> 8) & 0xFF, f & 0xFF):
        c = (c >> 8) ^ t[(c ^ byte) & 0xFF]
    return c & 0xFFFF


def _zinv() -> np.ndarray:
    """preset of a (field, check): check = crc(field, 0) ^ Z(preset), Z linear and a bijection; ZINV[z] = preset."""
    p = np.arange(65536, dtype=np.uint32)
    z = crc16_a001_words(np.zeros(65536, np.uint32), p, np)
    assert len(np.unique(z)) == 65536, "the preset map is not a bijection"
    inv = np.zeros(65536, np.uint32)
    inv[z] = p
    return inv


ZINV = _zinv()


def implied_preset(fields, checks, xp=None):
    """The preset under which each (field, check) passes (exactly one: the map is a bijection)."""
    xp = xp or xp_of(fields)
    z = (checks.astype(xp.uint32) ^ crc16_a001_words(fields, 0, xp)) & 0xFFFF
    return xp.asarray(ZINV)[z]


# ------------------------------------------------------------------------------------------------ bit stuffing
def stuff(bits: str, run: int = STUFF_RUN, prev: str = SYNC) -> str:
    """After `run` identical bits insert the complement; the count starts from the tail of `prev`."""
    last, n = None, 0
    for c in prev:
        n = n + 1 if c == last else 1
        last = c
    out = []
    for c in bits:
        out.append(c)
        n = n + 1 if c == last else 1
        last = c
        if n == run:
            ins = "0" if c == "1" else "1"
            out.append(ins)
            last, n = ins, 1
    return "".join(out)


def destuff(bits: str, run: int = STUFF_RUN, prev: str = SYNC) -> str:
    last, n = None, 0
    for c in prev:
        n = n + 1 if c == last else 1
        last = c
    out, skip = [], False
    for c in bits:
        if skip:
            skip, last, n = False, c, 1
            continue
        out.append(c)
        n = n + 1 if c == last else 1
        last = c
        if n == run:
            skip = True
    return "".join(out)


def _tail_run(prev: str) -> tuple[int, int]:
    last, n = -1, 0
    for c in prev:
        b = int(c)
        n = n + 1 if b == last else 1
        last = b
    return last, n


def destuff_rows(bits, run: int = STUFF_RUN, prev: str = SYNC):
    """destuff over rows of 0/1 bits (K, n), any namespace: (out (K, n) with the kept bits first, count kept)."""
    xp = xp_of(bits)
    K, n = bits.shape
    last0, n0 = _tail_run(prev)
    out = xp.zeros((K, n), dtype=xp.uint8)
    pos = xp.zeros(K, dtype=xp.int32)
    last = xp.full(K, last0, dtype=xp.int32)
    cnt = xp.full(K, n0, dtype=xp.int32)
    skip = xp.zeros(K, dtype=bool)
    cols = xp.arange(n, dtype=xp.int32)[None, :]
    for j in range(n):
        b = bits[:, j].astype(xp.int32)
        keep = ~skip
        out = out + ((cols == pos[:, None]) & keep[:, None]).astype(xp.uint8) * b[:, None].astype(xp.uint8)
        pos = pos + keep.astype(xp.int32)
        same = b == last
        cnt = xp.where(keep, xp.where(same, cnt + 1, 1), 1)
        last = b
        skip = keep & (cnt == run)
    return out, pos


# ------------------------------------------------------------------------------------------------ front end
def channel_rows(y, fs: float, fc: float, fks, fs_out: float = CH_FS):
    """Every channel fks (absolute Hz) of the band cut y (centre fc, rate fs) as a row at about fs_out: one FFT of
    the cut, each channel's bins sliced around it (a brick-wall channel filter) and brought back by one batched IFFT.
    Returns (rows (C, M) complex64, exact rate of the rows)."""
    xp = xp_of(y)
    L = int(len(y))
    M = int(round(L * fs_out / fs))
    M += M % 2
    X = xp.fft.fft(y)
    fks = np.asarray(fks, dtype=np.float64)
    c = np.round((fks - fc) / fs * L).astype(np.int64)
    j = np.concatenate([np.arange(0, M // 2), np.arange(-M // 2, 0)])            # DC first, as an FFT row
    idx = (c[:, None] + j[None, :]) % L
    rows = xp.fft.ifft(X[xp.asarray(idx)], axis=1) * (M / L)
    return rows.astype(xp.complex64), fs * M / L


def soft_rows(rows, fs: float, dev: float = DEV, rate: float = RATE):
    """(s, p): per-sample soft symbol in [-1, 1] over the window [n, n + one symbol) and the summed tone power."""
    xp = xp_of(rows)
    C, M = rows.shape
    Ls = max(1, int(round(fs / rate)))
    n = xp.arange(M, dtype=xp.float64)
    osc = xp.exp(-2j * math.pi * dev / fs * n).astype(xp.complex128)
    out = []
    for o in (osc, xp.conj(osc)):
        z = rows.astype(xp.complex128) * o[None, :]
        cs = xp.concatenate([xp.zeros((C, 1), dtype=xp.complex128), xp.cumsum(z, axis=1)], axis=1)
        w = cs[:, Ls:] - cs[:, :-Ls]                    # (C, M - Ls + 1)
        out.append((w.real ** 2 + w.imag ** 2))
    pu, pd = out
    tot = pu + pd
    return ((pu - pd) / (tot + 1e-30)).astype(xp.float32), tot.astype(xp.float32)


def taps(fs: float, n_bits: int, start_bit: int = 0, rate: float = RATE) -> np.ndarray:
    return np.round((start_bit + np.arange(n_bits)) * fs / rate).astype(np.int64)


def log10_pattern_p(errors) -> np.ndarray:
    """log10 P(a window of random bits is within `errors` of the 63-bit pattern), per error count."""
    n = len(PATTERN)
    out = []
    for e in np.atleast_1d(errors):
        e = int(e)
        out.append(math.log10(sum(math.comb(n, i) for i in range(e + 1))) - n * math.log10(2.0))
    return np.array(out)


def search_rows(rows, fs: float, n_valid=None, thr: float = THR, max_err: int = MAX_ERR):
    """Packets in channel rows (C, M) at fs (each row one channel at 0 Hz). `n_valid` (C,) samples of each row that
    hold signal (default all). Every sample position whose pattern and body fit in the row is a window. Per block
    of one pattern length the best position is a candidate; kept when its soft correlation reaches `thr` and its hard
    pattern errors are at most `max_err`. One transfer at the end.

    Returns (dict of host arrays per packet: row, pos, corr, errors, field, check, preset, complete), windows searched."""
    xp = xp_of(rows)
    C, M = rows.shape
    s, _ = soft_rows(rows, fs)
    Ms = s.shape[1]
    tp = taps(fs, len(PATTERN))
    tb = taps(fs, RAW_BODY, len(PATTERN))
    span = int(tb[-1]) + 1
    J = Ms - span
    if J <= 0:
        ints = ("row", "pos", "errors", "field", "check", "preset")            # indices and words stay integers: callers index with them
        return {k: np.zeros(0, np.int64 if k in ints else bool if k == "complete" else np.float64) for k in ("row", "pos", "corr", "errors", "field", "check",
                                                                                                             "preset", "complete")}, 0
    nv = xp.full(C, M, dtype=xp.int64) if n_valid is None else xp.asarray(n_valid, dtype=xp.int64)
    pat = xp.asarray(_PAT)
    acc = xp.zeros((C, J), dtype=xp.float32)
    for i, t in enumerate(tp):
        acc += pat[i] * s[:, int(t): int(t) + J]
    acc /= len(PATTERN)
    jj = xp.arange(J, dtype=xp.int64)[None, :]
    acc = xp.where(jj + span + int(round(fs / RATE)) <= nv[:, None], acc, -1.0)      # windows inside each row's signal
    n_windows = int(to_host(xp.maximum(nv - span - int(round(fs / RATE)), 0).sum())) if n_valid is not None else C * J
    B = max(1, int(len(PATTERN) * fs / RATE))
    nb = -(-J // B)
    pad = nb * B - J
    if pad:
        acc = xp.concatenate([acc, xp.full((C, pad), -1.0, dtype=xp.float32)], axis=1)
    blocks = acc.reshape(C, nb, B)
    arg = xp.argmax(blocks, axis=2)
    val = xp.max(blocks, axis=2)
    pos = (xp.arange(nb, dtype=xp.int64)[None, :] * B + arg).reshape(-1)       # (C nb,)
    row = xp.repeat(xp.arange(C, dtype=xp.int64), nb)
    val = val.reshape(-1)
    pos = xp.minimum(pos, J - 1)
    flat = s.reshape(-1)
    base = row * Ms + pos
    pb = (flat[base[:, None] + xp.asarray(tp)[None, :]] > 0).astype(xp.uint8)
    errors = (pb != xp.asarray(_PAT_BITS)[None, :]).sum(axis=1)
    raw = (flat[base[:, None] + xp.asarray(tb)[None, :]] > 0).astype(xp.uint8)
    body, kept = destuff_rows(raw)
    w = (xp.uint32(1) << (15 - xp.arange(16, dtype=xp.uint32)))[None, :]
    field = (body[:, :16].astype(xp.uint32) * w).sum(axis=1)
    check = (body[:, 16:32].astype(xp.uint32) * w).sum(axis=1)
    preset = implied_preset(field, check, xp)
    keep = (val >= thr) & (errors <= max_err)
    sel = xp.nonzero(keep)[0]
    pack = xp.stack([row[sel].astype(xp.float64), pos[sel].astype(xp.float64), val[sel].astype(xp.float64),
                     errors[sel].astype(xp.float64), field[sel].astype(xp.float64), check[sel].astype(xp.float64),
                     preset[sel].astype(xp.float64), (kept[sel] >= BODY_BITS).astype(xp.float64)])
    h = to_host(pack)                                                              # the one transfer
    # one packet whose peak straddles two blocks is found in both: keep the better of hits closer than a block
    if h.shape[1] > 1:
        order = np.lexsort((-h[2], h[1], h[0]))
        h = h[:, order]
        keep_h = np.ones(h.shape[1], bool)
        last = 0
        for i in range(1, h.shape[1]):
            if h[0, i] == h[0, last] and h[1, i] - h[1, last] < B:
                if h[2, i] > h[2, last]:
                    keep_h[last], last = False, i
                else:
                    keep_h[i] = False
            else:
                last = i
        h = h[:, keep_h]
    out = {"row": h[0].astype(np.int64), "pos": h[1].astype(np.int64), "corr": h[2], "errors": h[3].astype(np.int64),
           "field": h[4].astype(np.int64), "check": h[5].astype(np.int64), "preset": h[6].astype(np.int64),
           "complete": h[7].astype(bool)}
    return out, n_windows


def channels_in(fc: float, fs: float, k_lo: int = K_LO, k_hi: int = K_HI, guard: float = CH_GUARD_HZ) -> np.ndarray:
    """Grid channel indices whose f_k +- guard lies inside a cut centred at fc of rate fs."""
    ks = np.arange(k_lo, k_hi + 1)
    f = GRID_F0 + ks * GRID_STEP
    return ks[np.abs(f - fc) + guard <= 0.5 * fs]


def search_cut(y, fs: float, fc: float, n_valid: int | None = None):
    """Every grid channel inside one band cut: (packets dict with k and t added, windows, channel indices)."""
    ks = channels_in(fc, fs)
    if len(ks) == 0 or len(y) < 1024:
        return None, 0, ks
    rows, fs_c = channel_rows(y, fs, fc, GRID_F0 + ks * GRID_STEP)
    nv = None
    if n_valid is not None:
        xp = xp_of(rows)
        nv = xp.full(len(ks), int(n_valid * fs_c / fs), dtype=xp.int64)
    pk, n_win = search_rows(rows, fs_c, nv)
    pk["k"] = ks[pk["row"]] if len(pk["row"]) else np.zeros(0, np.int64)
    pk["t"] = pk["pos"] / fs_c
    pk["fs_c"] = fs_c
    return pk, n_win, ks
