"""The frame of the Vaisala RS41 radiosonde: whitening, Reed-Solomon parity, blocks with a CRC-16 each. The maker publishes the air interface (GFSK, 4800 bit/s, error correction) and not the
frame; the frame is as two independent readings of received frames describe it, and every constant here is in both unless marked (one source). A public recording (33 frames) bears out header, whitening, parity (31 whole frames, no octet
wrong), block kinds, places and checks of a frame of 320 octets; frames of 518 octets have not been seen by this library.

Octets go out least significant bit first, the whole frame XORed with MASK (64 octets, over and over from the frame's first octet).

    0 .. 7       header
    8 .. 55      parity: 24 octets for each of two RS(255, 231) codewords (field 0x11D, roots alpha^0 .. alpha^23)
    56           0x0F: 320 octets in all; 0xF0: 518 octets (further instruments on the sonde)
    57 ..        blocks: kind, length n, n octets, CRC-16 (0x1021 from 0xFFFF, low octet first) over the n octets
The octets from 56 on belong to the two codewords in turn. In a codeword the parity holds the lowest powers of x, its first octet x^0; the data follow upwards, and what a short frame lacks is 0.

What a block holds is not described here, and nothing in the library reads it.
"""
from __future__ import annotations

import numpy as np

from .crc import crc16_ccitt_false
from .rs_batch import RsBatch

BAUD = 4800.0
MASK = bytes.fromhex("96833E51B14908983205590EF944C6262160C2EA795D6DA15469470CDCE85CF1F776827F0799A22C937C3063F5102E61D0BCB4B606AAF423786E3BAEBF7B4CC1")
HEADER = bytes.fromhex("8635F44093DF1A60")                      # before whitening
SHORT, LONG = 320, 518
TYPES = {SHORT: 0x0F, LONG: 0xF0}
PARITY, DATA, FIRST = 8, 56, 57
KINDS = {0x79: "status", 0x7A: "sensors", 0x7C: "satellites", 0x7D: "ranges", 0x7B: "fix", 0x7E: "instrument", 0x76: "filler",
         0x82: "fix, newer", 0x83: "satellites, newer"}         # the last two: one source
PLACES = (57, 101, 147, 181, 274, 299)                          # where the blocks of a plain frame of 320 octets begin
FILLER_AT = 299                                                 # its last block: 17 octets of zero
FILLER = bytes([0x76, 17]) + bytes(17)
FILLER += crc16_ccitt_false(FILLER[2:]).to_bytes(2, "little")


def whiten(data: bytes, first: int = 0) -> bytes:
    """Octets first, first + 1 ... of a frame, whitened or back."""
    return bytes(v ^ MASK[(first + i) % 64] for i, v in enumerate(data))


def line_bits(data: bytes) -> list[int]:
    return [(v >> j) & 1 for v in data for j in range(8)]


_RS = RsBatch(0x11D, 0, 24)


def correct(frames: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(F, 320 or 518) uint8 frames before whitening -> (corrected, octets corrected in each of the two codewords (F, 2), -1: beyond repair). A codeword of one repeated value is none."""
    out, n = np.array(frames, dtype=np.uint8), np.zeros((len(frames), 2), dtype=np.int64)
    for k in range(2):
        at = np.concatenate([np.arange(PARITY + 24 * k, PARITY + 24 * (k + 1)), np.arange(DATA + k, out.shape[1], 2)])[::-1]
        fixed, e = _RS.decode(out[:, at])
        e = np.where((fixed == fixed[:, :1]).all(axis=1), -1, e)
        out[:, at] = np.where((e >= 0)[:, None], fixed, out[:, at])
        n[:, k] = e
    return out, n


def blocks(frame, known) -> tuple[list[tuple[int, int, int]], int]:
    """([(place, kind, octets)] of the blocks whose check passes, checks tried) of one frame before whitening; `known`: which octets were received. Blocks are followed from one to the next,
    from the first place and from every place a plain frame has one. A block whose octets are all alike counts for nothing: a constant is no evidence, and the filler is such a block."""
    good, seen, tried = [], set(), 0
    for p in PLACES:
        while p not in seen and p + 4 <= len(frame) and known[p] and known[p + 1]:
            seen.add(p)
            kind, n = int(frame[p]), int(frame[p + 1])
            end = p + n + 4
            if kind not in KINDS or n < 4 or end > len(frame) or not known[p: end].all():
                break
            body = bytes(frame[p + 2: end - 2])
            if len(set(body)) > 1:
                tried += 1
                if crc16_ccitt_false(body) != int(frame[end - 2]) | int(frame[end - 1]) << 8:
                    break
                good.append((p, kind, n))
            p = end
    return sorted(good), tried
