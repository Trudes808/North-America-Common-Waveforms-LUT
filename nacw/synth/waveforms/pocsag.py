"""Reference transmitter of POCSAG: preamble, batches of sync + address / message codewords.

Encoders for the synthetic scenes and the decoder round-trip test (pocsag_address_codeword, pocsag_message_codeword
and pocsag_stream moved unchanged from decode_waveforms.py; the scenes use them and their RNG consumption is pinned).
SYNTH (PocsagSynth) is the test transmitter of the stage tests (nacw/synth/waveforms/_base.py).
"""
from __future__ import annotations

import numpy as np

from ...core.bits import int_to_bits
from ...core.fec.bch import bch3121_codeword
from ...stage3_demod.waveforms.pocsag import POCSAG_IDLE, POCSAG_SYNC
from .. import modulators as _sm
from ._base import Synth


def pocsag_address_codeword(ric: int, func: int) -> int:
    return bch3121_codeword(((ric >> 3) << 2) | (func & 3))      # bit 0 of the 21 = 0 (address) is the MSB here


def pocsag_message_codeword(data20: int) -> int:
    return bch3121_codeword((1 << 20) | (data20 & 0xFFFFF))


def pocsag_stream(rng, n_batches: int = 4, preamble_bits: int = 576) -> tuple[np.ndarray, list[int]]:
    """Preamble + n batches (sync + 8 frames x 2 codewords) with a few pages; returns (bits, RICs)."""
    rics = []
    words = []
    for _ in range(n_batches):
        words.append(POCSAG_SYNC)
        frame_words = [POCSAG_IDLE] * 16
        n_pages = int(rng.integers(1, 4))
        for _ in range(n_pages):
            ric = int(rng.integers(1000, 2 ** 21 - 1))
            fr = ric & 7
            if frame_words[2 * fr] != POCSAG_IDLE:
                continue
            frame_words[2 * fr] = pocsag_address_codeword(ric, int(rng.integers(0, 4)))
            rics.append(ric)
            k = 2 * fr + 1
            for _ in range(int(rng.integers(1, 5))):
                if k >= 16:
                    break
                frame_words[k] = pocsag_message_codeword(int(rng.integers(0, 1 << 20)))
                k += 1
        words += frame_words
    bits = [np.array([(i + 1) % 2 for i in range(preamble_bits)], dtype=np.uint8)] + [int_to_bits(w, 32) for w in words]
    return np.concatenate(bits), rics


# ------------------------------------------------------------------------------------------ test transmitter


class PocsagSynth(Synth):
    """One POCSAG transmission at a random rate (512 / 1200 / 2400 bit/s): the 576-bit preamble and 1-2 batches with
    1-3 pages each (pocsag_stream), 2-FSK +-4.5 kHz with the ITU polarity (bit 1 = the lower frequency), after a
    random lead-in of carrier-off."""

    waveform_id = "pocsag"
    fs = 76800.0
    fc_hz = 929.5875e6
    bw_hz = 20e3
    max_f_off_hz = 2.5e3
    max_t_off_s = 0.15
    duration_s = 2.0
    verify_min_snr_db = 10.0
    confirm_min_snr_db = 10.0

    def frames(self, rng):
        rate = float(rng.choice([512.0, 1200.0, 2400.0]))
        n_batches = int(rng.integers(1, 3))
        bits, rics = pocsag_stream(rng, n_batches, 576)
        sym = 1.0 - 2.0 * bits.astype(np.float64)               # bit 1 -> lower frequency (ITU-R M.584)
        x = _sm.cpm(sym, rate, self.fs, 2 * 4.5e3 / rate, None, 2)
        lead = np.zeros(int(rng.uniform(0.02, 0.1) * self.fs), dtype=np.complex64)
        tail = np.zeros(int(0.05 * self.fs), dtype=np.complex64)
        return np.concatenate([lead, x, tail]), {"rate": rate, "rics": rics, "n_batches": n_batches}

    def check(self, truth, d):
        got = {a["ric"] for a in d.fields.get("addresses", [])}
        return bool(d.ok and d.fields.get("baud") == truth["rate"] and got and got <= set(truth["rics"]))


SYNTH = PocsagSynth()
