"""LoRa (Semtech CSS) receive-side coding: symbol values to bits, the diagonal deinterleaver, the Hamming checks, the
explicit-header checksum, the payload whitening and CRC-16 (host code; packed values move to the host only in stage 3).

The chain, receive side, for one block of symbols (gr-lora_sdr, EPFL, lib/fft_demod, gray_mapping, deinterleaver,
hamming_dec, header_decoder, dewhitening, crc_verif; confirmed on two real transmissions, see tests/test_wf_lora_us915.py):

    argmax of the dechirped symbol (preamble up-chirp at bin 0)   s = (argmax - 1) mod 2^SF, then s // 4 in the header
                                                                  block and with low-data-rate optimisation (SF-2 bits)
    "gray mapping"                                                g = s ^ (s >> 1)
    deinterleave (sf_app bits per symbol, MSB first)              codeword[(i - j - 1) mod sf_app][i] = bit j of g_i
    Hamming, codeword bits c0..c(3+CR) (c0 = nibble LSB)          CR 4/5: c4 = c0^c1^c2^c3; CR 4/6..4/8:
                                                                  c4 = c0^c1^c2, c5 = c1^c2^c3, c6 = c0^c1^c3, c7 = c0^c2^c3
    explicit header (first block: 8 symbols at CR 4/8, SF-2 bits) nibbles n0..n4: length = n0 n1, CR = n2 >> 1,
                                                                  CRC on = n2 & 1, checksum = (n3 & 1) n4 (5 bits)
    payload bytes                                                 low nibble first, XOR the whitening sequence
                                                                  (x^8+x^6+x^5+x^4+1 from 0xFF: FF FE FC F8 F0 E1 C2 85 0B 17 ..)
    payload CRC (when on)                                         CRC-16 0x1021, init 0, MSB first, over the first PL-2
                                                                  bytes, XOR (byte[PL-2] << 8 | byte[PL-1]); sent
                                                                  unwhitened, low byte first

Every check is read uncorrected: a codeword counts only when its parity holds as received, and the all-zero / all-one
words (what a constant symbol run produces) count for nothing.
"""
from __future__ import annotations

import numpy as np

# parity bits per codeword at each coding rate (4/5 .. 4/8)
CHECK_BITS = {1: 1, 2: 2, 3: 3, 4: 4}
HEADER_NIBBLES = 5


def whitening_sequence(n: int) -> np.ndarray:
    """The LoRa payload whitening bytes: LFSR x^8+x^6+x^5+x^4+1 seeded 0xFF, new LSB = b7^b5^b4^b3."""
    out = np.empty(n, dtype=np.uint8)
    r = 0xFF
    for i in range(n):
        out[i] = r
        fb = ((r >> 7) ^ (r >> 5) ^ (r >> 4) ^ (r >> 3)) & 1
        r = ((r << 1) & 0xFF) | fb
    return out


def rx_values(argmax, preamble_bin: int, sf: int, reduced: bool) -> np.ndarray:
    """Gray-mapped symbol values from dechirp argmax (preamble up-chirp at `preamble_bin`): the sf_app-bit values."""
    M = 1 << sf
    s = (np.asarray(argmax, dtype=np.int64) - int(preamble_bin) - 1) % M
    if reduced:
        s = s // 4
    return s ^ (s >> 1)


def deinterleave(g, sf_app: int, cw_len: int) -> np.ndarray:
    """Blocks of cw_len symbol values of sf_app bits, shape (..., cw_len) -> codeword bits (..., sf_app, cw_len), c0
    first: codeword r, bit i = bit j (MSB first) of symbol i with r = (i - j - 1) mod sf_app."""
    g = np.asarray(g, dtype=np.int64)[..., :cw_len]
    r = np.arange(sf_app)[:, None]
    i = np.arange(cw_len)[None, :]
    j = (i - r - 1) % sf_app                                         # (sf_app, cw_len)
    sym = np.broadcast_to(g[..., None, :], g.shape[:-1] + (sf_app, cw_len))
    return ((sym >> (sf_app - 1 - j)) & 1).astype(np.uint8)


def hamming_ok(cw: np.ndarray, cr: int) -> np.ndarray:
    """(..., 4+cr) codeword bits -> (...) parity holds as received (no correction)."""
    c = np.asarray(cw, dtype=np.uint8)
    c0, c1, c2, c3 = c[..., 0], c[..., 1], c[..., 2], c[..., 3]
    if cr == 1:
        return (c0 ^ c1 ^ c2 ^ c3) == c[..., 4]
    p = [c0 ^ c1 ^ c2, c1 ^ c2 ^ c3, c0 ^ c1 ^ c3, c0 ^ c2 ^ c3][:cr]
    ok = np.ones(c.shape[:-1], dtype=bool)
    for k in range(cr):
        ok &= p[k] == c[..., 4 + k]
    return ok


def constant_word(cw: np.ndarray) -> np.ndarray:
    """(..., L) -> (...) the all-zero or all-one word (valid codewords a constant symbol run produces)."""
    s = cw.sum(axis=-1)
    return (s == 0) | (s == cw.shape[-1])


def nibbles(cw: np.ndarray) -> np.ndarray:
    """(..., L) codeword bits -> (...) data nibbles (c0 = LSB)."""
    c = np.asarray(cw, dtype=np.int64)
    return c[..., 0] | (c[..., 1] << 1) | (c[..., 2] << 2) | (c[..., 3] << 3)


def header_checksum(n0: int, n1: int, n2: int) -> int:
    """The 5-bit explicit-header checksum over the first three header nibbles."""
    b = lambda x, k: (int(x) >> k) & 1   # noqa: E731
    c4 = b(n0, 3) ^ b(n0, 2) ^ b(n0, 1) ^ b(n0, 0)
    c3 = b(n0, 3) ^ b(n1, 3) ^ b(n1, 2) ^ b(n1, 1) ^ b(n2, 0)
    c2 = b(n0, 2) ^ b(n1, 3) ^ b(n1, 0) ^ b(n2, 3) ^ b(n2, 1)
    c1 = b(n0, 1) ^ b(n1, 2) ^ b(n1, 0) ^ b(n2, 2) ^ b(n2, 1) ^ b(n2, 0)
    c0 = b(n0, 0) ^ b(n1, 1) ^ b(n2, 3) ^ b(n2, 2) ^ b(n2, 1) ^ b(n2, 0)
    return c4 << 4 | c3 << 3 | c2 << 2 | c1 << 1 | c0


def crc16_lora(payload: bytes) -> int:
    """The LoRa payload CRC as gr-lora_sdr crc_verif computes it (PL >= 2)."""
    crc = 0
    for byte in payload[:-2]:
        for k in range(8):
            fb = ((crc >> 15) ^ (byte >> (7 - k))) & 1
            crc = (crc << 1) & 0xFFFF
            if fb:
                crc ^= 0x1021
    return crc ^ (payload[-2] << 8) ^ payload[-1]


def n_payload_symbols(pl: int, sf: int, cr: int, crc: bool, ldro: bool) -> int:
    """Data symbols after the header block of an explicit-header frame (Semtech AN1200.13 airtime formula)."""
    num = 2 * pl - sf + 7 + 4 * int(crc)          # nibbles left after the header block's sf-2 (header 5 + payload)
    den = sf - 2 * int(ldro)
    return max(0, -(-num // den)) * (4 + cr)
