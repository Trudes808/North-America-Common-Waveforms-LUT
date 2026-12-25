"""AX.25 at 1200 baud: the HDLC engine against a bit-by-bit one, the bound against random bits, contents classed and nothing personal returned."""
from __future__ import annotations

import numpy as np

from nacw.core import registry
from nacw.core.dsp import hdlc
from nacw.stage2_verify.waveforms import aprs_ax25_1200 as s2
from nacw.stage3_demod.waveforms import aprs_ax25_1200 as d3
from nacw.synth.waveforms import aprs_ax25_1200 as tx
from nacw.synth.waveforms._base import check_sequence, emission


def undo(bits):
    """Frames by the book: a shift register, a counter of ones."""
    out, cur, ones, last = [], None, 0, []
    for b in bits:
        last = (last + [int(b)])[-8:]
        if last == [0, 1, 1, 1, 1, 1, 1, 0]:
            if cur is not None and len(cur) - 7 >= 8 * 5 and (len(cur) - 7) % 8 == 0:
                out.append(bytes(int("".join(map(str, cur[i: i + 8][::-1])), 2) for i in range(0, len(cur) - 7, 8)))
            cur, ones = [], 0
            continue
        if cur is not None:
            if ones == 5 and b == 0:
                ones = 0
                continue
            ones = ones + 1 if b else 0
            cur.append(int(b))
    return out


def test_frames_equal_a_bit_by_bit_receiver():
    rng = np.random.default_rng(1)
    flag, rows, want = [0, 1, 1, 1, 1, 1, 1, 0], [], []
    for _ in range(12):
        line = list(rng.integers(0, 2, 20))
        for _ in range(3):
            body, ones = bytes(int(v) for v in rng.choice([0xFF, 0x7E, 0x3F, 0x00, 0x55, 0xF8], int(rng.integers(5, 60)))), 0
            body += check_sequence(body)
            line += flag
            for v in body:
                for j in range(8):
                    x = (v >> j) & 1
                    line.append(x)
                    ones = ones + 1 if x else 0
                    if ones == 5:
                        line.append(0)
                        ones = 0
            want.append((len(rows), body))
        rows.append(line + flag)
    K = max(map(len, rows))
    f = hdlc.frames(np.array([r + [0] * (K - len(r)) for r in rows], np.uint8), [len(r) for r in rows], 5, 80)
    got = [(int(r), bytes(o[:n])) for r, o, n, ok in zip(f.row, f.octets, f.n_bytes, f.fcs_ok) if ok]
    assert got == want
    book = [(i, b) for i, r in enumerate(rows) for b in undo(r) if hdlc.fcs(b[:-2]) == b[-2] | b[-1] << 8]
    assert [g for g in book if g in want] == want
    assert hdlc.fcs(b"123456789") == 0x906E                                        # CRC-16/X-25


def test_the_check_is_worth_16_bits():
    """Random frames between flags pass in 1 of 65,536."""
    rng = np.random.default_rng(2)
    ok = n = 0
    for _ in range(220):
        bits = rng.integers(0, 2, (64, 6000)).astype(np.uint8)
        f = hdlc.frames(bits, np.full(64, 6000), 4, 100)
        ok, n = ok + int(f.fcs_ok.sum()), n + len(f)
    assert n > 30_000 and ok <= 4


def test_the_bound_on_random_bits():
    """P(flag and address field) of a place against 10^7 random places at the loosest tier; the tier paid for."""
    rng = np.random.default_rng(3)
    n = 4_000_000
    bad = (rng.random((n, 12)) >= s2.P_CHAR).sum(axis=1)
    assert (bad <= 6).mean() <= 1.1 * sum(np.exp(np.log(1 - s2.P_CHAR) * i + np.log(s2.P_CHAR) * (12 - i)) * __import__("math").comb(12, i) for i in range(7))
    assert s2.frame_log10_p(0) < s2.frame_log10_p(1) < s2.frame_log10_p(2) < -8.5


def test_nothing_personal_is_returned():
    V, D = registry.verifier("aprs_ax25_1200"), registry.demodulator("aprs_ax25_1200")
    for seed in range(10):
        rng = np.random.default_rng(seed)
        c = tx.SYNTH.case(rng, 20.0)
        v = V.verify(emission(c))
        d = D.demod(emission(c), v)
        assert d.ok and tx.SYNTH.check(c.truth, d)
        shown = str(d.fields) + d.evidence + v.evidence + str(v.measurements) + str([(e.identity, e.stats) for e in d.events + v.events])
        assert "KQ" not in shown and "WQ" not in shown and set(d.fields) <= {*D.open_fields, "fc_hz"}


def test_describe():
    f = tx.address("APRS", 0, False) + tx.address("KQ0XYZ", 7, False) + tx.address("WIDE1", 1, False, True) + tx.address("WIDE2", 1, True) + b"\x03\xf0!text"
    f += check_sequence(f)
    assert d3.describe(np.frombuffer(f, np.uint8), len(f)) == {"addresses": 4, "used": 1, "ui": True, "content": "position"}
