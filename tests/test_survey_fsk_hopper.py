"""tools/survey_fsk_hopper.py: the stuffing rule, the check, and a round trip on synthetic packets of the measured form."""
import argparse

import numpy as np
import pytest

from nacw.core.capture import SnippetSource
from tools import survey_fsk_hopper as sv

TEST_PRESET = 0x5A3C                     # any preset (the on-air value is a system identity, not written here)


def _args(**kw):
    a = dict(rate=sv.RATE, dev=sv.DEV, preamble=sv.PREAMBLE, sync=sv.SYNC, stuff=sv.STUFF, preset=TEST_PRESET)
    a.update(kw)
    return argparse.Namespace(**a)


def test_stuff_destuff_inverse():
    rng = np.random.default_rng(0)
    for _ in range(200):
        bits = "".join(rng.choice(["0", "1", "1111111111", "0000000000"], size=12))
        s = sv.stuff(bits, 8, prev=sv.SYNC)
        assert sv.destuff(s, 8, prev=sv.SYNC) == bits
        runs = [len(r) for r in s.replace("01", "0 1").replace("10", "1 0").split()]
        assert max(runs) <= 8


def test_stuffing_seen_on_air():
    # a field whose first byte is 0xFF: eight ones, then a stuffed zero (the form the OTA packets showed)
    field = "1111111100001100"
    assert sv.stuff(field, 8, prev=sv.SYNC) == "11111111" + "0" + "00001100"


def test_check_linear_differences():
    # flipping the field's last on-air bit changes the check by table entry 1 (0xC0C1), the next bit by entry 2 (0xC181)
    a = sv.crc16_a001(bytes([0xFC, 0xEF]), TEST_PRESET)
    b = sv.crc16_a001(bytes([0xFC, 0xEE]), TEST_PRESET)
    c = sv.crc16_a001(bytes([0xFC, 0xED]), TEST_PRESET)
    assert a ^ b == 0xC0C1
    assert a ^ c == 0xC181


def _packet_iq(field, fs, rate, dev, rng, lead_s=0.00095):
    msg = bytes([field >> 8, field & 0xFF])
    chk = sv.crc16_a001(msg, TEST_PRESET)
    body = sv.stuff(f"{field:016b}{chk:016b}" + "0" * 12, 8, prev=sv.SYNC)
    bits = sv.PREAMBLE + sv.SYNC + body
    sp = fs / rate
    n = int(len(bits) * sp)
    sym = np.array([1.0 if c == "1" else -1.0 for c in bits])
    f = dev * sym[np.minimum((np.arange(n) / sp).astype(int), len(sym) - 1)]
    lead = np.zeros(int(lead_s * fs))
    ph = 2 * np.pi * np.cumsum(np.r_[lead, f]) / fs + rng.uniform(0, 2 * np.pi)
    return np.exp(1j * ph).astype(np.complex64)


@pytest.mark.parametrize("snr_db", [20.0, 10.0])
def test_round_trip_synthetic_hops(snr_db):
    rng = np.random.default_rng(int(snr_db))
    fs = 2.0e6
    ks = [20, 22, 21, 23]                      # four hops inside a 2 MHz snippet
    centre = sv.GRID_F0 + 21.5 * sv.GRID_STEP
    x = np.zeros(int(4 * sv.SLOT_S * fs) + 4000, np.complex64)
    fields = [0xFCF6 - i for i in range(len(ks))]
    for i, (k, fld) in enumerate(zip(ks, fields)):
        p = _packet_iq(fld, fs, sv.RATE, sv.DEV, rng)
        p *= np.exp(2j * np.pi * (sv.GRID_F0 + k * sv.GRID_STEP - centre) / fs * np.arange(len(p))).astype(np.complex64)
        s0 = int((i * sv.SLOT_S + 0.002) * fs)
        x[s0:s0 + len(p)] += p
    # SNR defined in the packet's own 120 kHz channel: noise density scaled to the snippet
    noise_p = 10 ** (-snr_db / 10) * fs / 120e3
    x += (np.sqrt(noise_p / 2) * (rng.standard_normal(len(x)) + 1j * rng.standard_normal(len(x)))).astype(np.complex64)
    src = SnippetSource(x, fs, centre)
    got = []
    for k in sorted(set(ks)):
        for p in sv.packets_on_channel(src, sv.GRID_F0 + k * sv.GRID_STEP, _args()):
            got.append((round(p["t"] / sv.SLOT_S), k, p["field"], p["ok"]))
    got.sort()
    assert [(g[1], g[2], g[3]) for g in got] == [(k, f, True) for k, f in zip(ks, fields)]


def test_noise_gives_no_checked_packet():
    rng = np.random.default_rng(5)
    fs = 480e3
    x = ((rng.standard_normal(int(1.0 * fs)) + 1j * rng.standard_normal(int(1.0 * fs))) / np.sqrt(2)).astype(np.complex64)
    src = SnippetSource(x, fs, sv.GRID_F0 + 40 * sv.GRID_STEP)
    P = sv.packets_on_channel(src, sv.GRID_F0 + 40 * sv.GRID_STEP, _args())
    assert not any(p["ok"] for p in P)
