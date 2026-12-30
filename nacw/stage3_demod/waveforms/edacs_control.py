"""EDACS control channel: the two messages of every frame stage 2 found (core.fec.edacs: three copies, the middle one inverted, two of three vote; 28 bits + 12 of a BCH code).

What a message is worth: the 12 bits of the BCH check, with nothing put right by it. The three copies must agree first (at most 6 of 40 places voted: 80 repeated bits less 32 for the patterns
allowed, 48): that pays for the places stage 2 chose from (12.2 bits a second) and is otherwise not counted. Three distinct messages are 36 bits before the tries are paid for (C(tried, 3), the
tries being the distinct messages whose copies agree). The all-zero message is a codeword and is turned down, as is the all-one one. What a message says is not read: its layout differs between
generations of the system and has one public source for each; so the site's number is not reported.
A system that adds a key to the 12 check bits (US 7,546,135) passes stage 2 and fails here: it stays verified."""
from __future__ import annotations

import numpy as np

from ...core.fec import edacs as fec
from ...stage2_verify.waveforms import edacs_control as s2
from ...core.trunk.demod import TrunkControlDemodulator

WAVEFORM_ID = s2.WAVEFORM_ID


class EdacsControl(TrunkControlDemodulator):
    waveform_id = WAVEFORM_ID
    name = "EDACS control channel"
    bandwidth_hz = s2.VERIFIER.bandwidth_hz
    oversample = s2.VERIFIER.oversample
    min_snr_db = 6.0
    stage2 = s2.VERIFIER
    suffix = "EDACS"
    word_bits = fec.CHECK_BITS
    min_checks = 3
    pays_places = False
    occupied_hz = s2.WIDTH_HZ
    integrity = ("BCH check (12 bits, nothing corrected) of every message whose three copies agree in 34 of 40 places or more; messages that repeat count once, three distinct ones are asked for, "
                 "net of log2 C(distinct tried, passed)")
    sources = ("US 5,864,762", "US 7,546,135", "BCH (63, 51): any textbook")

    def search(self, iq, fs):
        return s2.search(iq, fs)

    def located(self, lock, tried):
        return 2 * len(lock["soft"])                               # (tried counts the different messages only)

    def read(self, lock):
        body = (lock["soft"] > 0).astype(np.uint8)[:, s2.LEAD * 2: s2.LEAD * 2 + 240]
        m, agree, ok = fec.decode(body)
        const = m.all(axis=1) | ~m.any(axis=1)
        keys = [r.tobytes() for r in np.packbits(m, axis=1)]
        out = [(32 + 120 * (i % 2), 152 + 120 * (i % 2), i // 2, keys[i], "message") for i in np.flatnonzero(ok & ~const)]
        return out, len({keys[i] for i in np.flatnonzero(agree & ~const)})


DEMODULATOR = EdacsControl()
