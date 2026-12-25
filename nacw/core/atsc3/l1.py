"""L1-Basic and L1-Detail of ATSC 3.0 (A/322 sections 6.5 and 9): how a block's bits lie in its cells, soft bits, the
32-bit check, the fields.

A block is: fields and CRC-32, scrambled, 168 BCH parity bits, zeros up to the code's information bits (groups of 360 in the
order of a table), 16200-bit LDPC code, parity groups permuted, some repeated and the rest punctured from the end, the zeros
left out, a block interleaver of one column per bit of a cell, the bits of successive cells rotated (16-QAM and up), cells.
`layout` follows the places through all of that, so the receiver adds each soft bit onto its place in the code word.

What counts: the CRC-32 only. BCH parity and the LDPC parity checks are reported. A block whose fields are all zero or all
one is refused whatever its check says.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from ..backend import to_host, xp_of
from . import ldpc
from .tables import FFT_NAMES, GUARDS, PILOT_PATTERNS, bch_generator, constellation, scrambler, tables

BASIC_BITS = 200
CRC_POLY = 0x00210801            # x^32 + x^21 + x^16 + x^11 + 1
BCH_PARITY = 168
# information bits of the LDPC code, punctured bits = A x (k - outer) + B, bits a cell, rows of the shortening / permutation tables
BASIC_MODES = {1: (3240, 0, 1, 9360, 2, 0), 2: (3240, 0, 1, 11460, 2, 0), 3: (3240, 0, 1, 12360, 2, 0), 4: (3240, 0, 1, 12292, 4, 0),
               5: (3240, 0, 1, 12350, 6, 0)}
DETAIL_MODES = {1: (3240, 7, 2, 0, 2, 1), 2: (3240, 2, 1, 6036, 2, 2), 3: (6480, 11, 16, 4653, 2, 3), 4: (6480, 29, 32, 3200, 4, 4),
                5: (6480, 3, 4, 4284, 6, 5), 6: (6480, 11, 16, 4900, 8, 6), 7: (6480, 49, 256, 8246, 8, 7)}


@lru_cache(maxsize=64)
def layout(detail: bool, mode: int, n_bits: int):
    """(place (cells x m,) the code word's bit each sent bit is, zeros: places known to be 0, data: places of the outer code
    word's n_bits + 168 bits, k, m) of a block of n_bits with its check."""
    k, A, D, B, m, tab = (DETAIL_MODES if detail else BASIC_MODES)[mode]
    outer = n_bits + BCH_PARITY
    if not 0 < outer <= k:
        raise ValueError(f"a block of {n_bits} bits does not fit the code")
    t = tables()
    zero = np.zeros(k, dtype=bool)
    order = t["shortening"][tab]
    full, rest = divmod(k - outer, 360)
    for g in order[:full]:
        zero[360 * g: 360 * (g + 1)] = True
    if rest:
        zero[360 * order[full]: 360 * order[full] + rest] = True
    data = np.nonzero(~zero)[0]
    parity = np.concatenate([360 * g + np.arange(360) for g in t["parity_groups"][tab]])
    repeat = (2 * (61 * outer // 16) - 508 if detail else 3672) if mode == 1 else 0
    punct = A * (k - outer) // D + B
    sent = outer + ldpc.N - k - punct
    punct -= -sent % m                                                       # whole cells
    pos = np.concatenate([data, parity[:repeat], parity[: ldpc.N - k - punct]])
    rows = len(pos) // m
    cells = pos.reshape(m, rows).T
    if m >= 4:
        r = np.arange(rows)[:, None]
        cells = cells[r, (np.arange(m)[None, :] + r) % m]
    return cells.reshape(-1), np.nonzero(zero)[0], data, k, m


def points(detail: bool, mode: int):
    m = (DETAIL_MODES if detail else BASIC_MODES)[mode][4]
    if m == 2:
        return np.array([1 + 1j, -1 + 1j, 1 - 1j, -1 - 1j]) / np.sqrt(2)
    return constellation(tables()["qam_quadrant"][f"l1_mode{mode}"])


def soft_bits(cells, noise, detail: bool, mode: int):
    """(B, n) equalised cells and their noise variances (same shape or broadcast) -> (B, n x m) log-likelihood ratios."""
    xp = xp_of(cells)
    m = (DETAIL_MODES if detail else BASIC_MODES)[mode][4]
    if m == 2:
        g = 2 * np.sqrt(2) / noise
        return xp.stack([cells.imag * g, cells.real * g], axis=2).reshape(cells.shape[0], -1).astype(xp.float32)
    pts = points(detail, mode)
    lab = xp.asarray((np.arange(len(pts))[:, None] >> np.arange(m - 1, -1, -1)) & 1)
    e = -xp.abs(cells[:, :, None] - xp.asarray(pts)[None, None, :]) ** 2 / xp.broadcast_to(noise, cells.shape)[:, :, None]
    e = e - e.max(axis=2, keepdims=True)
    q = xp.exp(e)
    p1 = q @ lab.astype(q.dtype)
    p0 = q.sum(axis=2, keepdims=True) - p1
    return (xp.log(p0 + 1e-12) - xp.log(p1 + 1e-12)).reshape(cells.shape[0], -1).astype(xp.float32)


def word_llr(llr, detail: bool, mode: int, n_bits: int):
    """Soft bits as sent (B, cells x m) -> (B, 16200) on the code word: repeated bits added, punctured 0, the zeros sure."""
    xp = xp_of(llr)
    place, zeros, _, k, m = layout(detail, mode, n_bits)
    out = xp.zeros((llr.shape[0], ldpc.N), dtype=xp.float32)
    first = np.zeros(len(place), dtype=bool)
    first[np.unique(place, return_index=True)[1]] = True
    for sel in (first, ~first):                                             # a place is sent at most twice
        i = np.nonzero(sel)[0]
        if len(i):
            out[:, xp.asarray(place[i])] += llr[:, xp.asarray(i)]
    out[:, xp.asarray(zeros)] = ldpc.LLR_MAX
    return out


def crc32(bits: np.ndarray) -> int:
    """The remainder of (n,) bits, first bit first, register all ones (A/322 6.1.2.2)."""
    r = 0xFFFFFFFF
    for b in bits:
        r = (r << 1 & 0xFFFFFFFF) ^ (CRC_POLY if (r >> 31) ^ int(b) else 0)
    return r


@lru_cache(maxsize=8)
def _crc_matrix(n: int):
    """(affine (32,), M (n, 32)) so that the register after n bits is affine + bits M over GF(2)."""
    zero = crc32(np.zeros(n, dtype=np.uint8))
    M = np.zeros((n, 32), dtype=np.uint8)
    r = CRC_POLY                                                       # the last bit alone
    for i in range(n - 1, -1, -1):
        M[i] = [r >> (31 - b) & 1 for b in range(32)]
        r = (r << 1 & 0xFFFFFFFF) ^ (CRC_POLY if r >> 31 else 0)
    return np.array([zero >> (31 - b) & 1 for b in range(32)], dtype=np.uint8), M


def crc_ok(bits):
    """(B,) True where the last 32 of (B, n) bits are the check of those before them (on the bits' backend)."""
    xp = xp_of(bits)
    n = bits.shape[1] - 32
    a, M = _crc_matrix(n)
    r = (bits[:, :n].astype(xp.int32) @ xp.asarray(M, dtype=xp.int32) + xp.asarray(a, dtype=xp.int32)) & 1
    return (r == bits[:, n:]).all(axis=1)


@lru_cache(maxsize=8)
def _bch_matrix(n: int):
    """(n, 168) parity bits of each single message bit of a shortened word of n bits, first parity bit first."""
    g = bch_generator()
    M = np.zeros((n, BCH_PARITY), dtype=np.uint8)
    r = g[:BCH_PARITY][::-1].copy()                                         # x^168 mod g, highest power first
    for i in range(n - 1, -1, -1):
        M[i] = r
        top = r[0]
        r = np.concatenate([r[1:], [0]]).astype(np.uint8)
        if top:
            r ^= g[:BCH_PARITY][::-1]
    return M


def bch_ok(word):
    """(B,) True where the last 168 of (B, n + 168) bits are the BCH parity of the rest."""
    xp = xp_of(word)
    n = word.shape[1] - BCH_PARITY
    p = (word[:, :n].astype(xp.int32) @ xp.asarray(_bch_matrix(n), dtype=xp.int32)) & 1
    return (p == word[:, n:]).all(axis=1)


def decode_words(llr, detail: bool, mode: int, n_bits: int, iterations: int = 50) -> dict:
    """(B, 16200) soft code words -> host arrays: bits (B, n_bits) descrambled, crc (B,), bch (B,), parity (B,)."""
    xp = xp_of(llr)
    _, _, data, k, _ = layout(detail, mode, n_bits)
    info, done, it = ldpc.decode(llr, k, iterations)
    outer = info[:, xp.asarray(data)]
    bits = outer[:, :n_bits] ^ xp.asarray(scrambler()[:n_bits])
    s = bits[:, : n_bits - 32].sum(axis=1)
    ok = crc_ok(bits) & (s > 0) & (s < n_bits - 32)
    h = to_host(xp.concatenate([bits, ok[:, None].astype(xp.uint8), bch_ok(outer)[:, None].astype(xp.uint8), done[:, None].astype(xp.uint8)], axis=1))
    return {"bits": h[:, :n_bits], "crc": h[:, -3] > 0, "bch": h[:, -2] > 0, "parity": h[:, -1] > 0, "iterations": it}


# ============================================================================================ fields
class _Bits:
    def __init__(self, bits):
        self.b, self.i = bits, 0

    def __call__(self, n: int) -> int:
        if self.i + n > len(self.b):
            raise ValueError("the block ends inside a field")
        v = 0
        for x in self.b[self.i: self.i + n]:
            v = v << 1 | int(x)
        self.i += n
        return v


# L1-Basic, field by field (A/322 table 9.2); time_offset / additional_samples stand in the place of the next two in symbol-aligned frames
BASIC = (("version", 3), ("mimo_scattered_pilot_encoding", 1), ("lls_flag", 1), ("time_info_flag", 2), ("return_channel_flag", 1),
         ("papr_reduction", 2), ("frame_length_mode", 1))
BASIC_ALIGNED = {0: (("frame_length", 10), ("excess_samples_per_symbol", 13)), 1: (("time_offset", 16), ("additional_samples", 7))}
BASIC_REST = (("num_subframes", 8), ("preamble_num_symbols", 3), ("preamble_reduced_carriers", 3), ("detail_content_tag", 2), ("detail_size_bytes", 13),
              ("detail_fec_type", 3), ("detail_additional_parity_mode", 2), ("detail_total_cells", 19))
SUBFRAME = (("mimo", 1), ("miso", 2), ("fft_size", 2), ("reduced_carriers", 3), ("guard_interval", 4), ("num_ofdm_symbols", 11),
            ("scattered_pilot_pattern", 5), ("scattered_pilot_boost", 3), ("sbs_first", 1), ("sbs_last", 1))


def parse_basic(bits) -> dict:
    """The raw fields of the 200 bits of L1-Basic."""
    r = _Bits(bits)
    f = {n: r(w) for n, w in BASIC}
    f.update({n: r(w) for n, w in BASIC_ALIGNED[f["frame_length_mode"]] + BASIC_REST})
    f["first_subframe"] = {n: r(w) for n, w in SUBFRAME}
    return f


def plausible(f: dict) -> bool:
    """Fields a receiver could use: values the standard defines."""
    s = f["first_subframe"]
    return s["fft_size"] < 3 and 1 <= s["guard_interval"] <= 12 and s["reduced_carriers"] <= 4 and s["scattered_pilot_pattern"] < 16 \
        and f["detail_fec_type"] < 7 and f["detail_size_bytes"] >= 5


MODULATION = ("QPSK", "16-QAM", "64-QAM", "256-QAM", "1024-QAM", "4096-QAM")
TI_MODES = ("none", "convolutional", "hybrid", "reserved")
FEC_TYPES = ("BCH + 16200-bit LDPC", "BCH + 64800-bit LDPC", "CRC + 16200-bit LDPC", "CRC + 64800-bit LDPC", "16200-bit LDPC", "64800-bit LDPC")


def subframe_text(s: dict) -> dict:
    """A subframe's parameters in words."""
    gi = s["guard_interval"]
    return {"fft": FFT_NAMES[s["fft_size"]] if s["fft_size"] < 3 else "reserved",
            "guard": f"GI{gi}_{GUARDS[gi - 1]}" if 1 <= gi <= 12 else "reserved", "symbols": s["num_ofdm_symbols"] + 1,
            "pilots": PILOT_PATTERNS[s["scattered_pilot_pattern"]] if s["scattered_pilot_pattern"] < 16 else "reserved",
            "pilot_boost": s["scattered_pilot_boost"], "carrier_reduction": s["reduced_carriers"], "miso": s["miso"], "mimo": bool(s["mimo"]),
            "boundary_symbols": [bool(s["sbs_first"]), bool(s["sbs_last"])]}


def parse_detail(bits, basic: dict) -> dict:
    """Subframes, PLPs and the broadcast stream id of L1-Detail (A/322 table 9.8). Raises ValueError when the block ends
    inside a field."""
    r = _Bits(bits[:-32])
    f: dict = {"version": r(4), "num_rf": r(3)}
    if f["num_rf"]:
        f["bonded"] = [{"bsid": r(16), "reserved": r(3)} for _ in range(f["num_rf"])]
    if basic["time_info_flag"]:
        f["time_s"], f["time_ms"] = r(32), r(10)
        if basic["time_info_flag"] > 1:
            f["time_us"] = r(10)
        if basic["time_info_flag"] > 2:
            f["time_ns"] = r(10)
    f["subframes"] = []
    for i in range(basic["num_subframes"] + 1):
        s = dict(basic["first_subframe"]) if i == 0 else {n: r(w) for n, w in SUBFRAME}
        if basic["num_subframes"]:
            s["multiplex"] = r(1)
        s["frequency_interleaver"] = r(1)
        if s["sbs_first"] or s["sbs_last"]:
            s["sbs_null_cells"] = r(13)
        s["plps"] = [_plp(r, f["num_rf"]) for _ in range(r(6) + 1)]
        f["subframes"].append(s)
    if f["version"] >= 1:
        f["bsid"] = r(16)
    return f


def _plp(r: _Bits, num_rf: int) -> dict:
    p: dict = {"id": r(6), "lls": r(1), "layer": r(2), "start": r(24), "size": r(24), "scrambler": r(2), "fec_type": r(4)}
    if p["fec_type"] < 6:
        p["mod"], p["cod"] = r(4), r(4)
    p["ti_mode"] = r(2)
    if p["ti_mode"] == 0:
        p["fec_block_start"] = r(15)
    elif p["ti_mode"] == 1:
        p["cti_fec_block_start"] = r(22)
    if num_rf:
        p["channels_bonded"] = r(3)
        if p["channels_bonded"]:
            p["bonding_format"] = r(2)
            p["bonded_rf"] = [r(3) for _ in range(p["channels_bonded"])]
    if p["layer"] == 0:
        p["type"] = r(1)
        if p["type"]:
            p["subslices"], p["subslice_interval"] = r(14) + 1, r(24)
        if p["ti_mode"] in (1, 2) and p.get("mod") == 0:
            p["ti_extended"] = r(1)
        if p["ti_mode"] == 1:
            p["cti_depth"], p["cti_start_row"] = r(3), r(11)
        elif p["ti_mode"] == 2:
            inter = r(1)
            p["hti_blocks"], p["hti_fec_blocks_max"] = r(4) + 1, r(12) + 1
            p["hti_fec_blocks"] = [r(12) + 1 for _ in range(p["hti_blocks"] if inter else 1)]
            p["hti_cell_interleaver"] = r(1)
    else:
        p["ldm_level"] = r(5)
    return p


def plp_text(p: dict) -> dict:
    out = {"id": p["id"], "fec": FEC_TYPES[p["fec_type"]] if p["fec_type"] < 6 else "reserved", "ti": TI_MODES[p["ti_mode"]], "layer": "core" if p["layer"] == 0 else "enhanced"}
    if "mod" in p:
        out.update({"mod": MODULATION[p["mod"]] if p["mod"] < 6 else "reserved", "rate": f"{p['cod'] + 2}/15" if p["cod"] < 12 else "reserved"})
    return out
