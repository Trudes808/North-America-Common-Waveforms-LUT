"""O-QPSK with half-sine pulses, spread to 32 chips a 4-bit symbol (IEEE 802.15.4 at 2.4 GHz, Z-Wave Long Range): the reference modulator, the MSK view (sign of the phase advance over one
chip) and the search for preamble + start-of-frame delimiter in it, on one record or on the rows of a device batch. Moved from stage2_verify/waveforms/ieee802154_oqpsk.py, with what differs
between the two PHYs in a ChipPhy. Front ends give 4 samples a chip.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..backend import to_host, xp_of
from . import fsk_rows as fr
from .basic import resample
from .fsk import FskFront, n_windows
from .paging_fe import find_sync_bank, merge_bank_hits, whole_record

SPS = 4


@dataclass(frozen=True, eq=False)
class ChipPhy:
    """What `search` needs to know of one O-QPSK PHY of 32 chips a symbol, at 4 samples a chip (ieee802154_oqpsk, zwave_lr_912): the template of
    preamble + SFD in both polarities, the 16 symbols in the MSK view, and where the length stands after the SFD."""

    bank: np.ndarray                              # (2, 319)
    table: np.ndarray                             # (16, 32)
    chip_rate: float
    length_at: int = 0                            # the octet after the SFD that holds the length
    length_mask: int = 0x7F
    lengths: tuple = (5, 127)                     # a length outside is no frame's: the hit counts min_chips ((1, 0): the caller judges the length)
    head_symbols: int = 12                        # symbols of a frame that the length does not count, from the template's first (8 + 2 + 2)

    max_err: int = 80                             # chips of the template that may be wrong ...
    sfd_err: int = 20                             # ... of which so many in the 64 of the SFD (a frame's own zero symbols are no SFD)
    min_chips: int = 704                          # hits closer than this are one frame

    @property
    def tail(self) -> int:
        return 64 * (self.length_at + 1)


def oqpsk_chips_waveform(fs: float, chips01: np.ndarray, chip_rate: float = 2e6) -> np.ndarray:
    """O-QPSK half-sine: even chips on I, odd chips on Q delayed by one chip (IEEE 802.15.4-2006 6.5.2)."""
    sps_ = max(2, int(round(fs / chip_rate)))
    c = chips01.astype(np.float64) * 2 - 1
    i_ch, q_ch = c[0::2], c[1::2]
    n = len(i_ch)
    hs = np.sin(np.pi * np.arange(2 * sps_) / (2 * sps_))
    ui = np.zeros(n * 2 * sps_ + 2 * sps_)
    uq = np.zeros_like(ui)
    ui[: n * 2 * sps_: 2 * sps_] = i_ch
    uq[: len(q_ch) * 2 * sps_: 2 * sps_] = q_ch[: n]
    xi = np.convolve(ui, hs, mode="full")[: len(ui)]
    xq = np.convolve(uq, hs, mode="full")[: len(uq)]
    xq = np.roll(xq, sps_)
    x = (xi + 1j * xq).astype(np.complex64)
    x = x[: n * 2 * sps_ + sps_]
    return resample(x, chip_rate * sps_, fs)[0] if abs(chip_rate * sps_ - fs) > 1e-6 * fs else x


def msk_chips(y: np.ndarray, sps_: int, ph: int) -> np.ndarray:
    """MSK-view differential chips: sign of the phase advance over one chip period, at chip phase ph (host)."""
    a = y[ph + sps_:: sps_]
    b = y[ph: len(y) - sps_: sps_]
    n = min(len(a), len(b))
    return (np.angle(a[:n] * np.conj(b[:n])) > 0).astype(np.uint8)


def diff_products(y):
    """y[n + 4] conj(y[n]): the phase advance over one chip at every sample (backend of y)."""
    xp = xp_of(y)
    return y[SPS:] * xp.conj(y[:-SPS])


def diff_chips(y):
    """(4, n_chips) differential chips at the four chip phases: 1 where the phase advances over one chip."""
    z = diff_products(y)
    n = (int(z.shape[-1])) // SPS
    if n <= 0:
        return xp_of(y).zeros((SPS, 0), dtype=xp_of(y).uint8)
    return (z[: n * SPS].reshape(n, SPS).T.imag > 0).astype(xp_of(y).uint8)


def search_windows(fe: FskFront, phy: ChipPhy) -> int:
    """The windows `search` tests on this front end: 319-chip windows of the record x 4 chip phases (per polarity)."""
    st, en = whole_record(fe)
    return n_windows(st, en, SPS, SPS, phy.bank.shape[1])


def search(fe: FskFront, phy: ChipPhy) -> tuple[list[dict], int]:
    """Preamble + SFD hits (one per frame) with their chip errors and residual carrier offset. Returns (hits,
    windows searched per polarity)."""
    chips = diff_chips(fe.y)
    st, en = whole_record(fe)
    n_win = search_windows(fe, phy)
    if chips.shape[-1] < phy.bank.shape[1]:
        return [], n_win
    hits = find_sync_bank(chips, phy.bank, phy.max_err, SPS, st, en, 1, min_sep_sym=phy.min_chips)
    if not hits:
        return [], n_win
    xp = xp_of(fe.y)
    z = diff_products(fe.y)
    n_t = phy.bank.shape[1]
    idx = xp.asarray(np.array([h["sample"] for h in hits], dtype=np.int64))[:, None] + xp.arange(n_t + phy.tail)[None, :] * SPS
    return _frames_of_hits(hits, to_host(xp.angle(z[xp.clip(idx, 0, z.shape[-1] - 1)]).astype(xp.float64)), phy), n_win


def search_rows(b: "fr.FskRows", phy: ChipPhy) -> list[tuple[list[dict], int]]:
    """search of every row of a device front end (fsk_rows.front_end_rows(X, nv, fs, **FRONT)): the MSK-view chips packed 32
    per word, the 319-chip template matched as 10 words per window, one hit table, one gather of the hits' phase advances.
    Each row's result is search's."""
    cp = xp_of(b.y)
    nc = np.maximum((b.n - SPS) // SPS, 0)
    S = max(int(nc.max()), 1)
    Wd = S // 32 + 2
    W = cp.empty((b.B * SPS, Wd), dtype=cp.uint32)
    fr._kernel("packdiff")(b.y, fr._i64(nc), b.N, SPS, Wd, W)
    b.memo["chips"] = (W, nc)
    tab = fr.match_many([fr._bank_spec([W], phy.bank, phy.max_err, SPS, nc, S)])[0]
    m = phy.bank.shape[1]
    hits = [merge_bank_hits(t.phase, t.pat, t.sym, t.err, m, SPS, 1, phy.min_chips) for t in map(tab.of, range(b.B))]
    flat = [(i, h) for i, hs in enumerate(hits) for h in hs]
    n_win = [SPS * max(int(n) // SPS - m + 1, 0) for n in b.n]
    if not flat:
        return [([], n) for n in n_win]
    ang = cp.empty((len(flat), m + phy.tail), dtype=cp.float32)
    fr.kernel("zb_angle", "raw complex64 y, raw int64 t, int64 H, int64 L, int64 lag", "float32 a", """
        long long h = i / L, k = t[h] + (i - h * L) * lag;
        if (k > t[H + h]) k = t[H + h];
        const complex<float> u = y[k + lag], v = y[k];
        a = atan2f(u.imag() * v.real() - u.real() * v.imag(), u.real() * v.real() + u.imag() * v.imag());""")(
        b.y, fr._i64([i * b.N + h["sample"] for i, h in flat], [i * b.N + int(b.n[i]) - SPS - 1 for i, _ in flat]), len(flat), m + phy.tail, SPS, ang)
    ang = fr.fetch(ang)[0].astype(np.float64)
    out, j = [], 0
    for hs, n in zip(hits, n_win):
        out.append((_frames_of_hits(hs, ang[j: j + len(hs)], phy), n))
        j += len(hs)
    return out


def _frames_of_hits(hits: list[dict], ang: np.ndarray, phy: ChipPhy) -> list[dict]:
    """The frames among the hits of one record from their phase advances over the template and the PHR (hits, 319 + phy.tail) on
    the host: SFD errors, residual carrier and PPDU length of each; a hit inside a better one's PPDU dropped."""
    template = phy.bank[0]
    n_t = len(template)
    cand = []
    for h, a in zip(hits, ang):
        inv = h["pattern"] == 1
        sfd_err = int(np.count_nonzero(((a[n_t - 64: n_t] > 0) ^ inv) != template[-64:]))
        if sfd_err > phy.sfd_err:
            continue
        want = (2.0 * template - 1.0) * (math.pi / 2) * (-1.0 if inv else 1.0)
        r = np.angle(np.exp(1j * (a[:n_t] - want)))
        phr = ((a[n_t + phy.tail - 64:] > 0) ^ inv).astype(np.uint8).reshape(2, 32)
        s0, s1 = (int(np.argmin((phy.table[:, 1:] != phr[k, 1:]).sum(axis=1))) for k in range(2))
        length = (s0 | (s1 << 4)) & phy.length_mask
        span = 32 * (phy.head_symbols + 2 * length) if phy.lengths[0] <= length <= phy.lengths[1] else phy.min_chips
        h.update({"inverted": bool(inv), "chip": h["sym"], "sfd_err": sfd_err, "span_chips": span, "length": length,
                  "residual_hz": float(np.median(r) / (2 * math.pi) * phy.chip_rate)})
        cand.append(h)
    # a frame cannot start inside another: best hits first, drop the hits inside an accepted hit's PPDU (its PHR length)
    out: list[dict] = []
    for h in sorted(cand, key=lambda q: (q["n_err"], q["sample"])):
        if any(o["sample"] <= h["sample"] < o["sample"] + o["span_chips"] * SPS or
               h["sample"] <= o["sample"] < h["sample"] + h["span_chips"] * SPS for o in out):
            continue
        out.append(h)
    out.sort(key=lambda q: q["sample"])
    return out


def gather_chips(chips, hits: list[dict], offset: int, n_chips: int) -> np.ndarray:
    """(hits, n_chips) differential chips from `offset` chips after each hit on (polarity applied), 2 past the end, on the host."""
    xp = xp_of(chips)
    n = int(chips.shape[-1])
    row = xp.asarray(np.array([h["row"] for h in hits], dtype=np.int64))
    idx = xp.asarray(np.array([h["chip"] + offset for h in hits], dtype=np.int64))[:, None] + xp.arange(n_chips)[None, :]
    inv = xp.asarray(np.array([h["inverted"] for h in hits], dtype=np.uint8))
    v = chips[row[:, None], xp.clip(idx, 0, n - 1)].astype(xp.uint8) ^ inv[:, None]
    return to_host(xp.where(idx < n, v, 2)).astype(np.uint8)
