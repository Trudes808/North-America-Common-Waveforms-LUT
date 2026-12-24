"""Reference transmitter of the UAT ground uplink, written from the catalogue record (uat_978_ground_uplink): one to three stations in slots of 5.5 ms, each frame a header and information
frames of made-up content, six RS(92,72) blocks by polynomial division, continuous-phase FSK of +-312.5 kHz at 1.041667 Mbit/s with a carrier of each station's own.
"""
from __future__ import annotations

import numpy as np

from ...core.fec.rs import ReedSolomon
from ._base import Synth

RATE = 1e6 * 25 / 24
SYNC = "000101010011001000100101101100011101"


def frame(rng, slot: int, site: int, n_info: int) -> list[int]:
    """The bits of one uplink, sync included."""
    data = [int(x) for x in rng.integers(0, 256, 6)] + [0x80 | 0x20 | slot, site << 4]
    for _ in range(n_info):
        n = int(rng.integers(10, 100))
        data += [n >> 1, (n & 1) << 7 | int(rng.choice([0, 0, 15]))] + [int(x) for x in rng.integers(0, 256, n)]
    data += [0] * (432 - len(data))
    rs = ReedSolomon(8, 0x187, 120, 1, 20)
    blocks = [data[72 * b: 72 * b + 72] + rs.parity(data[72 * b: 72 * b + 72]) for b in range(6)]
    octets = [blocks[b][i] for i in range(92) for b in range(6)]
    return [int(c) for c in SYNC] + [o >> (7 - k) & 1 for o in octets for k in range(8)]


class UatUplinkSynth(Synth):
    """25 ms of 978 MHz at 6.25 MSps."""

    waveform_id = "uat_978_ground_uplink"
    overlaps = ("uat_978",)              # that id covers every UAT frame, its transmitter sends uplinks too; tests/test_wf_uat_978_ground_uplink.py holds the boundary
    fs = 6.25e6
    fc_hz = 978e6
    bw_hz = 1.3e6
    duration_s = 0.025
    max_f_off_hz = 20e3
    max_t_off_s = 1e-3
    verify_min_snr_db = 10.0
    confirm_min_snr_db = 10.0

    def frames(self, rng):
        x = np.zeros(int(self.duration_s * self.fs), dtype=np.complex64)
        out = []
        for k in sorted(rng.choice(4, int(rng.integers(1, 4)), replace=False).tolist()):
            slot, site = int(rng.integers(32)), int(rng.integers(1, 16))
            b = np.array(frame(rng, slot, site, int(rng.integers(1, 5))))
            n = int(len(b) / RATE * self.fs)
            t = np.arange(n) / self.fs * RATE
            i = np.minimum(t.astype(int), len(b) - 1)
            turns = np.concatenate([[0.0], np.cumsum((2 * b - 1) * 0.3)])
            ph = turns[i] + (t - i) * (2 * b[i] - 1) * 0.3 + rng.uniform(-10e3, 10e3) * np.arange(n) / self.fs
            a = int((0.0007 + 0.0055 * k) * self.fs)
            x[a: a + n] = (np.exp(2j * np.pi * ph) * rng.uniform(0.6, 1.0)).astype(np.complex64)
            out.append((site, slot))
        return x, {"stations": out}

    def check(self, truth, d):
        got = {(s["tisb_site_id"], s["slot_id"]) for s in d.fields.get("stations", [])}
        return bool(d.ok and got and got <= set(truth["stations"]))


SYNTH = UatUplinkSynth()
