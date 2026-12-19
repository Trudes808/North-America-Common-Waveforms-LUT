"""Reference transmitter of FLEX: sync 1, the frame information word, Sync 2 and the interleaved data blocks.

flex_fiw() and flex_frame_bits() are the legacy encoders, moved unchanged from decode_waveforms.py: the synthetic
scenes use them and the pinned captures depend on them. They put the FIW in the sync polarity, MSB first, which is
not how FLEX sends it (see stage3_demod/waveforms/flex.py): the stage-3 decoder therefore finds their Sync 1 but not
their FIW checksum.

The encoders after them follow multimon-ng (demod_flex.c / gen_flex.c / bch.c, commit 4b396ad) and the frames seen on
air at 929.616 / 931.062 MHz (2026-11-10):
  flex_word(info21)          32 bits in transmission order: the 21 information bits LSB first, the 10 BCH(31,21)
                             check bits (first bit sent = highest-degree coefficient, generator 0x769), even parity
  flex_info_checksum(v)      sets bits 0-3 so the nibbles of bits 0-19 plus bit 20 sum to 0xF (FIW, BIW, vector)
  flex_fiw_info / flex_biw_info / flex_address_info / flex_vector_info   the 21-bit fields
  flex_phase_words(...)      the 88 information words of one phase: BIW, short addresses, vectors, message words, idle
  flex_frame_levels(...)     the frame as frequency levels (units of 1.6 kHz) per symbol, with its symbol rates
  flex_waveform(...)         continuous-phase FSK of those levels
SYNTH (FlexSynth) is the test transmitter of the stage tests (nacw/synth/waveforms/_base.py).
"""
from __future__ import annotations

import numpy as np

from ...core.bits import int_to_bits
from ...core.fec.bch import bch3121_codeword
from ...stage3_demod.waveforms.flex import FLEX_MARKER, FLEX_MODES, MODE_PHASES
from ._base import Synth


def flex_fiw(cycle: int, frame: int) -> int:
    """Frame Information Word: 4-bit checksum (nibble sum = 0xF) | cycle 4 | frame 7 | fix3 6 (21 bits) -> BCH 32."""
    fiw = (cycle << 4) | (frame << 8)          # fix3 = 0
    s = 0
    for sh in (4, 8, 12, 16):
        s += (fiw >> sh) & 0xF
    s += (fiw >> 20) & 1
    chk = (0xF - s) & 0xF
    fiw |= chk
    return bch3121_codeword(fiw & 0x1FFFFF)


def flex_frame_bits(cycle: int, frame: int, rng, mode_word: int = 0x870C) -> np.ndarray:
    """Sync 1 (bit sync + A + marker + ~A) + FIW (dotting + word) + the rest of the 1.875 s frame as random 1600 bps bits."""
    bitsync = np.array([(i % 2) for i in range(32)], dtype=np.uint8)
    A = int_to_bits(mode_word, 16)
    sync = np.concatenate([bitsync, A, int_to_bits(FLEX_MARKER, 32), 1 - A])
    dotting = np.array([(i % 2) for i in range(16)], dtype=np.uint8)
    fiw = int_to_bits(flex_fiw(cycle, frame), 32)
    head = np.concatenate([sync, dotting, fiw])
    n_total = 3000                                 # 1.875 s x 1600
    rest = rng.integers(0, 2, n_total - len(head)).astype(np.uint8)
    return np.concatenate([head, rest])


# ------------------------------------------------------------------------------------------ standard encoders
SYNC2_1600 = np.concatenate([np.array([0, 1, 0, 1], dtype=np.uint8), int_to_bits(0xED84, 16),
                             np.array([1, 0, 1, 0], dtype=np.uint8), int_to_bits(0x127B, 16)])   # gen_flex.c, data bits
IDLE_FILL = (0x0AAAAA, 0x155555)                   # gen_flex.c idle fill words


def flex_word(info21: int) -> np.ndarray:
    """The 32 bits of a FLEX codeword in transmission order (bit 0 of the information first)."""
    info21 &= 0x1FFFFF
    msb_first = int(f"{info21:021b}"[::-1], 2)      # the first bit sent is the highest-degree coefficient
    return int_to_bits(bch3121_codeword(msb_first), 32)


def flex_info_checksum(v: int) -> int:
    v &= 0x1FFFF0
    s = sum((v >> sh) & 0xF for sh in (4, 8, 12, 16)) + ((v >> 20) & 1)
    return v | ((0xF - s) & 0xF)


def flex_fiw_info(cycle: int, frame: int, fix3: int = 0) -> int:
    return flex_info_checksum(((cycle & 0xF) << 4) | ((frame & 0x7F) << 8) | ((fix3 & 0x3F) << 15))


def flex_biw_info(address_start: int, vector_start: int) -> int:
    """BIW 1: address field start (word index, 1-4) in bits 8-9 as start - 1, vector field start in bits 10-15."""
    return flex_info_checksum((((address_start - 1) & 3) << 8) | ((vector_start & 0x3F) << 10))


def flex_address_info(capcode: int) -> int:
    """Short address word: capcode + 0x8000 (multimon-ng parse_capcode / gen_flex.c build_address)."""
    return (capcode + 0x8000) & 0x1FFFFF


def flex_vector_info(msg_type: int, start: int, length: int) -> int:
    return flex_info_checksum(((msg_type & 7) << 4) | ((start & 0x7F) << 7) | ((length & 0x7F) << 14))


def flex_phase_words(rng, capcodes: list[int]) -> list[int]:
    """88 information words of one phase: BIW, the short addresses, one vector each, 1-3 random message words each,
    idle fill; no address: a BIW with an empty address field and all-zero idle words (as on air)."""
    if not capcodes:
        return [flex_biw_info(1, 1)] + [0] * 87
    n = len(capcodes)
    vo = 1 + n
    words = [flex_biw_info(1, vo)] + [flex_address_info(c) for c in capcodes]
    msg_start = vo + n
    vecs, msgs = [], []
    for _ in capcodes:
        ln = int(rng.integers(1, 4))
        vecs.append(flex_vector_info(5, msg_start + len(msgs), ln))
        msgs += [int(v) for v in rng.integers(0, 1 << 21, ln)]
    words += vecs + msgs
    words += [IDLE_FILL[i % 2] for i in range(88 - len(words))]
    return words[:88]


def flex_frame_levels(mode_code: int, cycle: int, frame: int, phase_words: dict[str, list[int]], n_blocks: int = 11,
                      fix3: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """(levels at 1600 sym/s for bit sync 1 .. FIW, levels at the mode's rate for Sync 2 + n_blocks blocks), in units
    of 1.6 kHz (+-3 outer, +-1 inner). Sync convention: a sync bit 1 is the lower frequency (as on air); data
    convention: bit 1 is the upper half; 4-level (a, b): a = upper half, b = inner level."""
    _, R, L = FLEX_MODES[mode_code]
    a_word = int_to_bits(mode_code, 16)
    sync_bits = np.concatenate([np.arange(32) % 2, a_word, int_to_bits(FLEX_MARKER, 32), 1 - a_word,
                                1 - int_to_bits(FLEX_MARKER >> 16, 16)]).astype(np.uint8)            # .. ~A6C6 (on air)
    head = np.concatenate([np.where(sync_bits == 1, -3.0, 3.0),
                           np.where(flex_word(flex_fiw_info(cycle, frame, fix3)) == 1, 3.0, -3.0)])
    sync2 = np.repeat(np.where(SYNC2_1600 == 1, 3.0, -3.0), R // 1600)      # 25 ms; at 3200 sym/s each bit held 2 symbols
    phases = MODE_PHASES[(R, L)]
    streams = {}
    for p in phases:
        words = phase_words.get(p) or flex_phase_words(None, [])
        st = np.zeros(256 * n_blocks, dtype=np.uint8)
        for blk in range(n_blocks):
            w = np.stack([flex_word(words[8 * blk + j]) for j in range(8)])          # (8, 32)
            st[256 * blk: 256 * (blk + 1)] = w.T.reshape(-1)                         # bit i of word j at 8 i + j
        streams[p] = st
    zero = np.zeros(256 * n_blocks, dtype=np.uint8)
    if R == 1600:
        a, b = streams["A"], streams.get("B", zero)
    else:
        a = np.empty(512 * n_blocks, dtype=np.uint8)
        b = np.empty(512 * n_blocks, dtype=np.uint8)
        a[0::2], a[1::2] = streams["A"], streams.get("C", zero)
        b[0::2], b[1::2] = streams.get("B", zero), streams.get("D", zero)
    if L == 2:
        data = np.where(a == 1, 3.0, -3.0)
    else:
        data = np.where(a == 1, 1.0, -1.0) * np.where(b == 1, 1.0, 3.0)
    return head, np.concatenate([sync2, data])


def flex_waveform(fs: float, segments: list[tuple[np.ndarray, float]], unit_hz: float = 1600.0, smooth: int = 5) -> np.ndarray:
    """Continuous-phase FSK of [(levels, symbol rate), ...] (levels in units of unit_hz), with a short moving-average
    shaping of the frequency (smooth samples)."""
    f = np.concatenate([np.repeat(lv * unit_hz, int(round(fs / r))) for lv, r in segments]) if segments else np.zeros(0)
    if smooth > 1 and len(f) > smooth:
        f = np.convolve(f, np.ones(smooth) / smooth, mode="same")
    return np.exp(2j * np.pi * np.cumsum(f) / fs).astype(np.complex64)


# ------------------------------------------------------------------------------------------ test transmitter


class FlexSynth(Synth):
    """One FLEX frame in a random mode (1600/2, 1600/4, 3200/2, 3200/4) after a random tail of the previous frame:
    Sync 1 + FIW at 1600 bit/s, Sync 2 and the first three blocks at the mode's rate; phase A carries 1-3 short
    addresses, each other phase addresses or idle words."""

    waveform_id = "flex"
    fs = 76800.0
    fc_hz = 929.6125e6
    bw_hz = 20e3
    max_f_off_hz = 2.5e3
    max_t_off_s = 0.1
    duration_s = 1.0
    verify_min_snr_db = 10.0
    confirm_min_snr_db = 10.0
    N_BLOCKS = 3

    def frames(self, rng):
        code = int(rng.choice([0x870C, 0xB068, 0x7B18, 0xDEA0]))
        _, R, L = FLEX_MODES[code]
        cycle, frame = int(rng.integers(0, 15)), int(rng.integers(0, 128))
        phase_words, caps = {}, []
        for i, p in enumerate(MODE_PHASES[(R, L)]):
            n = int(rng.integers(1, 4)) if i == 0 else int(rng.integers(0, 3))
            cc = [int(c) for c in rng.integers(1, 0x1D8000, n)]
            caps += cc
            phase_words[p] = flex_phase_words(rng, cc)
        head, data = flex_frame_levels(code, cycle, frame, phase_words, self.N_BLOCKS, fix3=int(rng.integers(0, 64)))
        if L == 2:
            tail = rng.choice([-3.0, 3.0], int(rng.uniform(0.05, 0.25) * R))
        else:
            tail = rng.choice([-3.0, -1.0, 1.0, 3.0], int(rng.uniform(0.05, 0.25) * R))
        x = flex_waveform(self.fs, [(tail, float(R)), (head, 1600.0), (data, float(R))])
        return x, {"mode": f"{code:04X}", "cycle": cycle, "frame": frame, "capcodes": caps}

    def check(self, truth, d):
        frs = [f for f in d.fields.get("frames", []) if f.get("fiw_ok")]
        caps = set(d.fields.get("capcodes", []))
        return bool(d.ok and frs and frs[0]["cycle"] == truth["cycle"] and frs[0]["frame"] == truth["frame"]
                    and frs[0]["a_word"] == truth["mode"] and caps and caps <= set(truth["capcodes"]))


SYNTH = FlexSynth()
