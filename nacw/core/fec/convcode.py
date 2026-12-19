"""Convolutional ENCODERS, puncturing and the bit interleavers of IEEE 802.11 and LTE, batched on NumPy or CuPy.

No decoder lives here (the Viterbi decoder is `nacw.core.fec.viterbi`). These are the transmit-side maps and
their exact inverses for soft values, so a receiver can turn equalised LLRs back into the mother-code order a
Viterbi decoder expects:

    coded = bcc_encode(bits)                                  # 802.11 BCC, rate 1/2, A0 B0 A1 B1 ...
    tx = wifi_interleave(puncture(coded, "3/4"), 192, 4)      # 16-QAM 3/4 data symbols
    llr = depuncture(wifi_deinterleave(rx_llr, 192, 4), "3/4")  # back to the rate-1/2 order (0 = erased)

    e = lte_pbch_encode(mib_crc_bits)                          # (..., 40) -> (..., 1920)
    d_llr = lte_pbch_dematch(rx_llr)                           # (..., 1920) -> (..., 120), repeats summed

Conventions (all functions):
  * Bits are 0/1 integers along the LAST axis; leading axes are a batch. Outputs are uint8 bits (encoders,
    puncturing, interleaving of bits) or the input dtype (permutations and soft inverses of LLR arrays).
  * Generators are written in the octal convention of the standards: the MOST significant bit of the K-bit
    generator word taps the CURRENT input bit. 133 octal = 1011011: out[n] = u[n] ^ u[n-2] ^ u[n-3] ^ u[n-5]
    ^ u[n-6]. (Implementations that keep the newest bit in the register LSB, such as gr-ieee802-11 and srsRAN,
    write the same generators bit-reversed: 0155 / 0117 octal, 0x6D / 0x4F / 0x57.)
  * Serialised output ("serial" layout): one output bit per generator per input bit, in generator order,
    input bit by input bit: A0 B0 A1 B1 ... for 802.11, d0(0) d1(0) d2(0) d0(1) ... for LTE (the order of
    srsRAN's convcoder and rm_conv). "streams" layout: (..., R, n), stream r = generator r (LTE d^(r)).
  * Zero-start encoding (802.11) starts the register at zero and emits exactly R outputs per input bit; the
    caller's bits already contain the 6 tail zeros. Tail-biting (LTE) starts the register with the last K-1
    input bits, so the end state equals the start state.
  * Interleavers are given as permutations `j_of_k` (int64, read-only, host): coded bit k is transmitted at
    position j_of_k[k] of its OFDM symbol. Interleaving gathers, deinterleaving gathers with the inverse, so
    both work for bits and for LLRs of any dtype, on the device of the input, with no scatter.
  * Tables are built once on the host (lru_cache) and cached per device (gf2._on_xp).

Constants and where they were verified:
  * 802.11 BCC K = 7, g0 = 133, g1 = 171 octal (catalog wifi_ofdm_80211ag); test: identical output to a
    transcription of gr-ieee802-11 lib/utils.cc convolutional_encoding (state & 0155 / 0117), and impulse
    response = generator taps.
  * Puncturing keep masks over A0 B0 A1 B1 ...: 2/3 = 1110, 3/4 = 111001, 5/6 = 1110011001 (coordinator
    verified table, gr-ieee802-11 utils.cc puncturing() and cloud9477 gr-ieee80211 cloud80211phy.cc
    SV_PUNC_*); tests transcribe both.
  * 802.11 non-HT interleaver (IEEE 802.11 17.3.5.7): i = (N_CBPS/16)(k mod 16) + floor(k/16),
    j = s floor(i/s) + (i + N_CBPS - floor(16 i / N_CBPS)) mod s, s = max(N_BPSC/2, 1); test: identical to the
    mapping of gr-ieee802-11 utils.cc interleave() (transcribed) and to cloud80211phy.cc mapIntelLegacyBpsk.
  * HT / VHT (20 MHz) interleaver, IEEE 802.11 19.3.11.8: N_COL = 13, N_ROW = 4 N_BPSCS, N_ROT = 11, with the
    frequency rotation r = (j - J(iss) N_ROT N_BPSCS) mod N_CBPSS, J(1) = 0, J(2) = 2; test: identical to the
    ten cloud80211phy.cc tables mapIntelNonlegacy{Bpsk,Qpsk,16Qam,64Qam,256Qam}{,2} (N_BPSCS 1/2/4/6/8, iss
    1/2). Other bandwidths (N_COL, N_ROW, N_ROT) and iss >= 3 (J) are NOT verified here: they must be passed.
  * LTE tail-biting K = 7, rate 1/3, generators 133, 171, 165 octal (catalog lte_dl); test: identical output to
    a transcription of srsRAN convcoder.c with poly {0x6D, 0x4F, 0x57} (pbch.c).
  * LTE rate matching for convolutional codes, TS 36.212 5.1.4.2: 32-column sub-block interleaver with column
    permutation 1 17 9 25 5 21 13 29 3 19 11 27 7 23 15 31 0 16 8 24 4 20 12 28 2 18 10 26 6 22 14 30
    (coordinator verified against srsRAN rm_conv.c RM_PERM_CC), NULLs at the front, w = [v0, v1, v2], bit
    selection from position 0 skipping NULLs; test: identical to transcriptions of srsRAN rm_conv.c
    srsran_rm_conv_tx / _rx.
  * LTE PBCH: 40 bits (24-bit MIB + 16-bit CRC) -> 120 coded -> E = 1920 for the normal cyclic prefix (the
    brief; srsRAN pbch.c rate-matches to 4 x 2 x nof_symbols with 240 PBCH REs per frame). Scrambling and the
    CRC are the waveform's, not done here.
"""
from __future__ import annotations

from fractions import Fraction
from functools import lru_cache

import numpy as np

from nacw.core.backend import xp_of
from nacw.core.fec.gf2 import _on_xp

# ============================================================================================ constants
WIFI_BCC_GENERATORS = (0o133, 0o171)
WIFI_BCC_K = 7
LTE_TBCC_GENERATORS = (0o133, 0o171, 0o165)
LTE_TBCC_K = 7
LTE_CC_SUBBLOCK_PERM = (1, 17, 9, 25, 5, 21, 13, 29, 3, 19, 11, 27, 7, 23, 15, 31,
                        0, 16, 8, 24, 4, 20, 12, 28, 2, 18, 10, 26, 6, 22, 14, 30)
LTE_PBCH_E_NORMAL_CP = 1920
LTE_PBCH_PAYLOAD_CRC_BITS = 40

PUNCTURE_MASKS = {                       # keep masks over the serialised A0 B0 A1 B1 ... stream
    "1/2": (1, 1),
    "2/3": (1, 1, 1, 0),
    "3/4": (1, 1, 1, 0, 0, 1),
    "5/6": (1, 1, 1, 0, 0, 1, 1, 0, 0, 1),   # HT / VHT / HE only
}


def _readonly(a: np.ndarray) -> np.ndarray:
    a.setflags(write=False)
    return a


# ============================================================================================ generic encoder
@lru_cache(maxsize=64)
def _taps_host(generators: tuple, K: int) -> np.ndarray:
    """(R, K) uint8: taps[r, j] = coefficient of u[n - j] in generator r (MSB of the octal word = u[n])."""
    if K < 1:
        raise ValueError("K must be >= 1")
    rows = []
    for g in generators:
        g = int(g)
        if g < 0 or g >= (1 << K):
            raise ValueError(f"generator {oct(g)} does not fit in K = {K} bits")
        rows.append([(g >> (K - 1 - j)) & 1 for j in range(K)])
    return _readonly(np.array(rows, dtype=np.uint8))


def conv_encode(bits, generators=WIFI_BCC_GENERATORS, K: int = WIFI_BCC_K, *, tail_biting: bool = False,
                layout: str = "serial"):
    """Feed-forward convolutional encoder, batched: bits (..., n) 0/1 -> uint8 coded bits.

    `generators` in standard octal form (MSB taps the current bit), constraint length K. `tail_biting=False`:
    register starts at zero, n output groups (the caller appends the tail); True: register starts with the
    last K-1 input bits (needs n >= K-1). `layout="serial"` -> (..., R n) in the order g0(0) g1(0) .. g0(1) ..;
    `"streams"` -> (..., R, n). Cost: one XOR of a shifted copy per non-zero tap."""
    if layout not in ("serial", "streams"):
        raise ValueError("layout must be 'serial' or 'streams'")
    xp = xp_of(bits)
    taps = _taps_host(tuple(int(g) for g in generators), int(K))
    R = taps.shape[0]
    u = xp.asarray(bits).astype(xp.uint8) & xp.uint8(1)
    n = u.shape[-1]
    if tail_biting and n < K - 1:
        raise ValueError(f"tail-biting needs at least K-1 = {K - 1} input bits, got {n}")
    outs = [xp.zeros(u.shape, dtype=xp.uint8) for _ in range(R)]
    for j in range(K):
        col = taps[:, j]
        if not col.any():
            continue
        if j == 0:
            s = u
        elif tail_biting:
            s = xp.roll(u, j, axis=-1)                      # s[n] = u[(n - j) mod N]
        elif j >= n:
            continue                                        # only the zero start state reaches back that far
        else:
            s = xp.concatenate([xp.zeros(u.shape[:-1] + (j,), dtype=xp.uint8), u[..., : n - j]], axis=-1)
        for r in range(R):
            if col[r]:
                outs[r] ^= s
    if layout == "streams":
        return xp.stack(outs, axis=-2)
    return xp.stack(outs, axis=-1).reshape(u.shape[:-1] + (R * n,))


def bcc_encode(bits):
    """IEEE 802.11 BCC (K = 7, 133 / 171 octal, zero start), serialised A0 B0 A1 B1 ...: (..., n) -> (..., 2n).
    The caller's bits include the 6 tail zeros (and, for DATA, are already scrambled)."""
    return conv_encode(bits, WIFI_BCC_GENERATORS, WIFI_BCC_K, tail_biting=False, layout="serial")


def lte_tbcc_encode(bits, layout: str = "serial"):
    """LTE tail-biting convolutional code (K = 7, rate 1/3, 133 / 171 / 165 octal): (..., D) -> (..., 3D)
    serialised d0(0) d1(0) d2(0) d0(1) ... (srsRAN order, what `lte_conv_rate_match` takes) or, with
    layout="streams", (..., 3, D) = d^(0), d^(1), d^(2)."""
    return conv_encode(bits, LTE_TBCC_GENERATORS, LTE_TBCC_K, tail_biting=True, layout=layout)


# ============================================================================================ puncturing
def _rate_key(rate) -> str:
    if isinstance(rate, str):
        key = rate.replace(" ", "")
    elif isinstance(rate, tuple):
        key = f"{int(rate[0])}/{int(rate[1])}"
    else:
        f = Fraction(rate).limit_denominator(16)
        key = f"{f.numerator}/{f.denominator}"
    if key not in PUNCTURE_MASKS:
        raise ValueError(f"unknown code rate {rate!r}; have {sorted(PUNCTURE_MASKS)}")
    return key


@lru_cache(maxsize=256)
def _keep_index_host(key: str, n_coded: int) -> np.ndarray:
    mask = np.array(PUNCTURE_MASKS[key], dtype=bool)
    reps = -(-n_coded // mask.size)
    m = np.tile(mask, reps)[:n_coded]
    return _readonly(np.flatnonzero(m).astype(np.int64))


def punctured_length(n_coded: int, rate) -> int:
    """Number of bits left after puncturing `n_coded` rate-1/2 coded bits to `rate`."""
    return int(_keep_index_host(_rate_key(rate), int(n_coded)).size)


def puncture(coded, rate):
    """Drop the punctured positions: (..., n_coded) serialised rate-1/2 bits -> (..., n_kept), the keep mask
    repeated from position 0 (802.11 masks in PUNCTURE_MASKS; "1/2" returns the input)."""
    key = _rate_key(rate)
    if key == "1/2":
        return coded
    xp = xp_of(coded)
    n = coded.shape[-1]
    idx = _on_xp(_keep_index_host(key, n), xp, ("punct", key, n))
    return xp.take(coded, idx, axis=-1)


def depuncture(llr, rate, n_coded: int | None = None, fill=0):
    """Re-insert the punctured positions as `fill` (0 = no information) in soft values: (..., n_kept) ->
    (..., n_coded), same dtype. `n_coded` defaults to the length of whole mask periods (n_kept must then be a
    multiple of the kept bits per period)."""
    key = _rate_key(rate)
    xp = xp_of(llr)
    n_kept = llr.shape[-1]
    mask = PUNCTURE_MASKS[key]
    if n_coded is None:
        k = sum(mask)
        if n_kept % k:
            raise ValueError(f"{n_kept} values is not a whole number of {key} puncturing periods: pass n_coded")
        n_coded = n_kept // k * len(mask)
    idx_h = _keep_index_host(key, int(n_coded))
    if idx_h.size != n_kept:
        raise ValueError(f"{n_kept} values do not match n_coded = {n_coded} at rate {key} ({idx_h.size} kept)")
    if key == "1/2":
        return llr
    out = xp.full(llr.shape[:-1] + (int(n_coded),), fill, dtype=llr.dtype)
    out[..., _on_xp(idx_h, xp, ("punct", key, int(n_coded)))] = llr
    return out


# ============================================================================================ 802.11 interleavers
def _check_perm(p: np.ndarray, what: str) -> np.ndarray:
    if not np.array_equal(np.sort(p), np.arange(p.size)):
        raise ValueError(f"{what} is not a permutation for these parameters")
    return _readonly(p.astype(np.int64))


@lru_cache(maxsize=64)
def _wifi_perm_host(n_cbps: int, n_bpsc: int):
    if n_cbps <= 0 or n_cbps % 16:
        raise ValueError("N_CBPS must be a positive multiple of 16")
    k = np.arange(n_cbps, dtype=np.int64)
    s = max(n_bpsc // 2, 1)
    i = (n_cbps // 16) * (k % 16) + k // 16
    j = s * (i // s) + (i + n_cbps - (16 * i) // n_cbps) % s
    j_of_k = _check_perm(j, "the 802.11 interleaver")
    return j_of_k, _readonly(np.argsort(j_of_k).astype(np.int64))


def wifi_interleave_perm(n_cbps: int, n_bpsc: int) -> np.ndarray:
    """IEEE 802.11 17.3.5.7 (non-HT OFDM) interleaver as `j_of_k` (N_CBPS,) int64, read-only: coded bit k of an
    OFDM symbol goes to position j_of_k[k]. N_CBPS in {48, 96, 192, 288} at 20/10/5 MHz, N_BPSC in {1,2,4,6}."""
    return _wifi_perm_host(int(n_cbps), int(n_bpsc))[0]


def _blockwise(x, n_block: int, idx_host: np.ndarray, key):
    """Gather `idx` inside every consecutive block of n_block along the last axis (shape preserved)."""
    xp = xp_of(x)
    L = x.shape[-1]
    if L % n_block:
        raise ValueError(f"last axis {L} is not a multiple of the block size {n_block}")
    x2 = x.reshape(x.shape[:-1] + (L // n_block, n_block))
    y = xp.take(x2, _on_xp(idx_host, xp, key), axis=-1)
    return y.reshape(x.shape)


def wifi_interleave(bits, n_cbps: int, n_bpsc: int):
    """Interleave every OFDM symbol: (..., n_sym * N_CBPS) or (..., n_sym, N_CBPS) -> same shape;
    y[j_of_k[k]] = x[k] within each symbol. Works for bits and soft values."""
    j_of_k, k_of_j = _wifi_perm_host(int(n_cbps), int(n_bpsc))
    return _blockwise(bits, int(n_cbps), k_of_j, ("wifi_kofj", int(n_cbps), int(n_bpsc)))


def wifi_deinterleave(llr, n_cbps: int, n_bpsc: int):
    """Inverse of `wifi_interleave` (soft values or bits), same shapes: x[k] = y[j_of_k[k]]."""
    j_of_k, _ = _wifi_perm_host(int(n_cbps), int(n_bpsc))
    return _blockwise(llr, int(n_cbps), j_of_k, ("wifi_jofk", int(n_cbps), int(n_bpsc)))


_HT_ROT_MULT_VERIFIED = {1: 0, 2: 2}       # J(iss) of 19.3.11.8.3, checked against cloud80211phy.cc for iss 1, 2


@lru_cache(maxsize=128)
def _ht_perm_host(n_bpscs: int, n_col: int, n_row: int, n_rot: int, rot_mult: int):
    n = n_col * n_row
    k = np.arange(n, dtype=np.int64)
    s = max(n_bpscs // 2, 1)
    i = n_row * (k % n_col) + k // n_col
    j = s * (i // s) + (i + n - (n_col * i) // n) % s
    r = (j - rot_mult * n_rot * n_bpscs) % n
    r_of_k = _check_perm(r, "the HT/VHT interleaver")
    return r_of_k, _readonly(np.argsort(r_of_k).astype(np.int64))


def _ht_args(n_bpscs, iss, n_col, n_row, n_rot, rot_mult):
    n_bpscs = int(n_bpscs)
    if n_row is None:
        n_row = 4 * n_bpscs                       # 20 MHz
    if rot_mult is None:
        if int(iss) not in _HT_ROT_MULT_VERIFIED:
            raise ValueError("the frequency-rotation multiplier J(iss) is verified only for iss = 1, 2: pass rot_mult")
        rot_mult = _HT_ROT_MULT_VERIFIED[int(iss)]
    return n_bpscs, int(n_col), int(n_row), int(n_rot), int(rot_mult)


def ht_interleave_perm(n_bpscs: int, iss: int = 1, *, n_col: int = 13, n_row: int | None = None,
                       n_rot: int = 11, rot_mult: int | None = None) -> np.ndarray:
    """HT / VHT / HE BCC interleaver of spatial stream `iss` (1-based) as r_of_k (N_CBPSS,) int64: coded bit k of
    the stream's symbol goes to position r_of_k[k]. Defaults are the verified 20 MHz parameters (N_COL 13,
    N_ROW 4 N_BPSCS, N_ROT 11; iss 1 or 2). Wider channels or iss >= 3: pass n_col, n_row, n_rot, rot_mult."""
    return _ht_perm_host(*_ht_args(n_bpscs, iss, n_col, n_row, n_rot, rot_mult))[0]


def ht_interleave(bits, n_bpscs: int, iss: int = 1, *, n_col: int = 13, n_row: int | None = None, n_rot: int = 11,
                  rot_mult: int | None = None):
    """Interleave every N_CBPSS block of one spatial stream: (..., n_sym * N_CBPSS) -> same shape."""
    a = _ht_args(n_bpscs, iss, n_col, n_row, n_rot, rot_mult)
    _, k_of_r = _ht_perm_host(*a)
    return _blockwise(bits, a[1] * a[2], k_of_r, ("ht_kofr",) + a)


def ht_deinterleave(llr, n_bpscs: int, iss: int = 1, *, n_col: int = 13, n_row: int | None = None, n_rot: int = 11,
                    rot_mult: int | None = None):
    """Inverse of `ht_interleave` (soft values or bits), same shape."""
    a = _ht_args(n_bpscs, iss, n_col, n_row, n_rot, rot_mult)
    r_of_k, _ = _ht_perm_host(*a)
    return _blockwise(llr, a[1] * a[2], r_of_k, ("ht_rofk",) + a)


def wifi_coded_llr(llr, n_cbps: int, n_bpsc: int, rate):
    """Non-HT DATA receive chain up to the Viterbi: deinterleave each symbol, then depuncture.
    (..., n_sym * N_CBPS) LLRs -> (..., 2 * n_sym * N_DBPS) rate-1/2 LLRs in A0 B0 A1 B1 order (0 at erasures)."""
    return depuncture(wifi_deinterleave(llr, n_cbps, n_bpsc), rate)


# ============================================================================================ 802.11 SIG chains
def encode_lsig_bits(bits24):
    """L-SIG / RL-SIG coding: (..., 24) bits (from `nacw.core.wifi.lsig.lsig_pack`, tail included) -> (..., 48)
    interleaved coded bits (rate 1/2, BPSK, N_CBPS 48), in subcarrier-mapping order."""
    if bits24.shape[-1] != 24:
        raise ValueError("L-SIG has 24 bits")
    return wifi_interleave(bcc_encode(bits24), 48, 1)


def lsig_coded_llr(llr48):
    """(..., 48) demapped L-SIG LLRs in subcarrier order -> (..., 48) rate-1/2 LLRs (A0 B0 ...) for the Viterbi."""
    if llr48.shape[-1] != 48:
        raise ValueError("L-SIG has 48 coded bits")
    return wifi_deinterleave(llr48, 48, 1)


def encode_sig2_bits(bits48):
    """HT-SIG (HT-SIG1 + HT-SIG2) and VHT-SIG-A (A1 + A2) coding: the 48 bits are ONE BCC block (the 6 tail bits
    are B42-B47 of the second half), 96 coded bits, split into two OFDM symbols of 48 interleaved with the
    48-bit non-HT interleaver. (..., 48) -> (..., 96): symbol 1's 48 bits, then symbol 2's (cloud80211phy.cc
    htSigBitsGen / vhtSigABitsGen encode 48 bits in one call; its FFT_NL_SIG_DEMAP deinterleaves per 48)."""
    if bits48.shape[-1] != 48:
        raise ValueError("HT-SIG / VHT-SIG-A have 48 bits")
    return wifi_interleave(bcc_encode(bits48), 48, 1)


def sig2_coded_llr(llr96):
    """(..., 96) demapped LLRs of the two HT-SIG / VHT-SIG-A symbols (QBPSK symbols: the imaginary part) ->
    (..., 96) rate-1/2 LLRs of the joint 48-bit BCC block."""
    if llr96.shape[-1] != 96:
        raise ValueError("HT-SIG / VHT-SIG-A have 96 coded bits")
    return wifi_deinterleave(llr96, 48, 1)


# ============================================================================================ LTE rate matching
@lru_cache(maxsize=128)
def _lte_rm_host(D: int):
    """For the convolutional-code circular buffer of D-bit streams: `w2d` (3D,) int64 = serialised-d index
    (3k + s) of each non-NULL entry of w in order, and its inverse `d2w`."""
    if D < 1:
        raise ValueError("D must be >= 1")
    C = 32
    R = -(-D // C)
    Kp = R * C
    nd = Kp - D
    perm = np.array(LTE_CC_SUBBLOCK_PERM, dtype=np.int64)
    pos = (np.arange(R, dtype=np.int64)[None, :] * C + perm[:, None]).reshape(-1)   # column-major read, (C*R,)
    valid = pos >= nd
    k = pos[valid] - nd                                                             # index into the D bits
    w2d = np.concatenate([3 * k + s for s in range(3)])
    w2d = _check_perm(w2d, "the LTE sub-block interleaver")
    return w2d, _readonly(np.argsort(w2d).astype(np.int64))


def _to_serial(d, layout: str):
    if layout == "serial":
        return d
    if layout != "streams":
        raise ValueError("layout must be 'serial' or 'streams'")
    xp = xp_of(d)
    if d.shape[-2] != 3:
        raise ValueError("streams layout is (..., 3, D)")
    return xp.ascontiguousarray(xp.swapaxes(d, -1, -2)).reshape(d.shape[:-2] + (3 * d.shape[-1],))


def lte_conv_rate_match(d, E: int, *, layout: str = "serial"):
    """TS 36.212 5.1.4.2 rate matching of a rate-1/3 convolutional codeword: d (..., 3D) serialised (or
    (..., 3, D) with layout="streams") -> e (..., E). Sub-block interleave each stream (32 columns, NULLs in
    front), collect w = [v0, v1, v2], read from position 0 skipping NULLs, wrapping until E bits."""
    d = _to_serial(d, layout)
    xp = xp_of(d)
    n3 = d.shape[-1]
    if n3 % 3:
        raise ValueError("serialised codeword length must be a multiple of 3")
    E = int(E)
    if E < 1:
        raise ValueError("E must be >= 1")
    idx_h = _lte_rm_select_host(n3 // 3, E)
    return xp.take(d, _on_xp(idx_h, xp, ("lte_rm_sel", n3 // 3, E)), axis=-1)


@lru_cache(maxsize=128)
def _lte_rm_select_host(D: int, E: int) -> np.ndarray:
    w2d, _ = _lte_rm_host(D)
    return _readonly(w2d[np.arange(E, dtype=np.int64) % w2d.size])


def lte_conv_rate_dematch(llr, D: int, *, layout: str = "serial"):
    """Inverse of `lte_conv_rate_match` for soft values: (..., E) -> (..., 3D) LLRs in serialised d order
    (layout="streams": (..., 3, D)). Every repetition of a coded bit is summed; punctured positions get 0.
    No scatter: the E values are folded into ceil(E / 3D) rows of the circular buffer and summed."""
    xp = xp_of(llr)
    D = int(D)
    _, d2w = _lte_rm_host(D)
    N = 3 * D
    E = llr.shape[-1]
    reps = -(-E // N)
    if reps * N != E:
        pad = xp.zeros(llr.shape[:-1] + (reps * N - E,), dtype=llr.dtype)
        llr = xp.concatenate([llr, pad], axis=-1)
    acc = llr.reshape(llr.shape[:-1] + (reps, N)).sum(axis=-2, dtype=llr.dtype) if reps > 1 else \
        llr.reshape(llr.shape[:-1] + (N,))
    out = xp.take(acc, _on_xp(d2w, xp, ("lte_rm_d2w", D)), axis=-1)
    if layout == "streams":
        return xp.ascontiguousarray(xp.swapaxes(out.reshape(out.shape[:-1] + (D, 3)), -1, -2))
    if layout != "serial":
        raise ValueError("layout must be 'serial' or 'streams'")
    return out


def lte_pbch_encode(bits40, E: int = LTE_PBCH_E_NORMAL_CP):
    """LTE PBCH channel coding: (..., 40) MIB + masked CRC bits -> TBCC (..., 120) -> rate matching (..., E),
    E = 1920 for the normal cyclic prefix. Scrambling (and the CRC itself) are the waveform's job."""
    if bits40.shape[-1] != LTE_PBCH_PAYLOAD_CRC_BITS:
        raise ValueError("the PBCH carries 40 bits (24 MIB + 16 CRC)")
    return lte_conv_rate_match(lte_tbcc_encode(bits40), E)


def lte_pbch_dematch(llr):
    """(..., E) descrambled PBCH LLRs (E = 1920 normal CP, or fewer for a partial frame zero-filled by the
    caller) -> (..., 120) serialised d LLRs, repetitions summed, ready for a tail-biting Viterbi."""
    return lte_conv_rate_dematch(llr, LTE_PBCH_PAYLOAD_CRC_BITS)


__all__ = [
    "WIFI_BCC_GENERATORS", "WIFI_BCC_K", "LTE_TBCC_GENERATORS", "LTE_TBCC_K", "LTE_CC_SUBBLOCK_PERM",
    "LTE_PBCH_E_NORMAL_CP", "PUNCTURE_MASKS",
    "conv_encode", "bcc_encode", "lte_tbcc_encode",
    "puncture", "depuncture", "punctured_length",
    "wifi_interleave_perm", "wifi_interleave", "wifi_deinterleave", "wifi_coded_llr",
    "ht_interleave_perm", "ht_interleave", "ht_deinterleave",
    "encode_lsig_bits", "lsig_coded_llr", "encode_sig2_bits", "sig2_coded_llr",
    "lte_conv_rate_match", "lte_conv_rate_dematch", "lte_pbch_encode", "lte_pbch_dematch",
]
