"""Neptune R900: the code against an encoder of another path, what the check gives on zeros and constants, one message through both stages at several rates and offsets, a message of the next
channel, a message with a wrong chip word, other on-off senders, the channel search, and what is not returned."""
from __future__ import annotations

import numpy as np
import pytest

from nacw.core import registry
from nacw.core.fec import r900
from nacw.core.types import Level, Payload
from nacw.pipeline.confidence import ladder
from nacw.stage2_verify.waveforms import neptune_r900 as s2
from nacw.synth.waveforms import neptune_r900 as sy
from nacw.synth.waveforms._base import Case, add_noise, emission, noise_only

WID = "neptune_r900"
V, D, FC = registry.verifier(WID), registry.demodulator(WID), sy.SYNTH.fc_hz


def _case(texts, snr=20.0, fs=400e3, off=0.0, rate=sy.RATE, box=FC):
    x = np.concatenate([np.zeros(int(4e-3 * fs))] + [np.concatenate([sy.keyed(t, fs, rate), np.zeros(int(6e-3 * fs))]) for t in texts])
    x = x * np.exp(2j * np.pi * off * np.arange(len(x)) / fs)
    return Case(add_noise(x.astype(np.complex64), fs, 100e3, snr, np.random.default_rng(1)), fs, box, 100e3)


def _run(case):
    v = V.verify(emission(case))
    d = D.demod(emission(case), v)
    return v, d, ladder(0.5, v, d)[0]


def _data(seed):
    return np.random.default_rng(seed).integers(0, 32, 16)


def test_the_code_against_elimination():
    for k in range(20):
        data = _data(k)
        assert r900.parity(data) == sy.parity_by_elimination(data)
        chips = np.array([int(c) for c in sy.message_text(data)[64:]])
        s = r900.symbols_of(r900.digits_of(chips))
        assert list(s[:16]) == list(data) and r900.passes(s)
        for i in range(21):                                                    # any one symbol wrong, any two
            t = s.copy()
            t[i] ^= 1 + k
            assert not r900.passes(t)
            t[(i + 5) % 21] ^= 3
            assert not r900.passes(t)
    assert sorted("".join(map(str, w)) for w in r900.WORDS) == sorted(f"{v:04b}" for v in range(16) if v.bit_count() == 2)
    assert abs(r900.CHECK_BITS - 28.57) < 0.01


def test_what_the_check_gives_on_constant_words():
    """Zeros pass, as in any linear code; no other constant word does. All of them are refused."""
    assert [v for v in range(32) if r900.passes([v] * 21)] == [0]
    assert all(r900.constant([v] * 16 + r900.parity([v] * 16)) for v in range(32))
    assert r900.constant([1, 2] * 8) and not r900.constant(_data(0))
    for data in ([0] * 16, [31] * 16, [7] * 16, [3, 9] * 8):
        v, d, level = _run(_case([sy.message_text(data)] * 3, 30.0))
        assert not v.verified and not d.ok and level < Level.VERIFIED


def test_random_words_pass_as_often_as_the_figure_says():
    """The rate of legal pairs is measured; the syndrome of a random word is zero with 2^-25, so its first two symbols alone are looked at."""
    rng = np.random.default_rng(4)
    dig = rng.integers(0, 6, (200000, 42))
    assert abs((r900.symbols_of(dig) < 32).all(axis=1).mean() - (8 / 9) ** 21) < 0.003
    f, zero = r900.RS.f, 0
    for _ in range(20000):
        s = [int(v) for v in rng.integers(0, 32, 21)]
        w = s[:16] + [0] * 10 + s[16:]
        zero += f.poly_eval(w, f.pow_alpha(29)) == 0 and f.poly_eval(w, f.pow_alpha(30)) == 0
    assert 5 <= zero <= 40                                                       # 19.5 expected of 20,000 at 2^-10


@pytest.mark.parametrize("fs,off,ppm", [(400e3, 0.0, 0), (300e3, 25e3, 40), (524288.0, -60e3, -60), (1.0e6, 60e3, 1000), (2.4e6, -30e3, -2000), (12.5e6, 40e3, 0)])
def test_one_message_confirms(fs, off, ppm):
    v, d, level = _run(_case([sy.message_text(_data(9))], 15.0, fs, off, sy.RATE * (1 + ppm * 1e-6)))
    assert v.verified and v.log10_pfa <= -4.0 and level == Level.CONFIRMED and d.payload == Payload.CLEAR
    assert d.integrity_bits >= 24 and d.fields["messages_ok"] == 1
    (e,), = [d.events]
    assert abs(e.fc - FC - off) < 300 and abs(e.t0 - 4e-3) < 1e-4 and abs(e.t1 - e.t0 - 7.08e-3) < 5e-5


def test_the_same_message_twice_is_one():
    a, b = sy.message_text(_data(1)), sy.message_text(_data(2))
    one, same, two = (_run(_case(t))[1] for t in ([a], [a, a], [a, b]))
    assert abs(one.integrity_bits - same.integrity_bits) < 2 and two.integrity_bits > one.integrity_bits + 20


def test_a_message_of_the_next_channel_is_not_this_one_s():
    v, d, _ = _run(_case([sy.message_text(_data(3))], 30.0, 600e3, 131.072e3))
    assert not v.verified and not d.ok and d.n_ok == 0


def test_a_failed_check_stays_verified():
    data = _data(5)
    p = sy.parity_by_elimination(data)
    p[2] ^= 1
    v, d, level = _run(_case([sy.message_text(data, p)], 25.0))
    assert v.verified and not d.ok and d.integrity_bits == 0 and level == Level.VERIFIED and d.fields == {"messages": 1, "messages_ok": 0, "message_chips": 232, "fc_hz": FC}


def test_other_on_off_senders():
    rng = np.random.default_rng(6)
    manchester = lambda n: "".join(rng.choice(["01", "10"]) for _ in range(n))  # noqa: E731
    biphase, on = "", 0
    for b in rng.integers(0, 2, 84):
        a, on = 1 - on, (1 - on) ^ int(b)
        biphase += f"{a}{on}"
    texts = {"R900's own preamble before Manchester data": sy.HEAD + manchester(84), "an alternating line": "01" * 116, "R900's words after another sync": "01" * 32 + sy.message_text(_data(7))[64:],
             "biphase mark after R900's preamble": sy.HEAD + biphase, "Manchester a chip late": sy.HEAD + "0" + manchester(83) + "1", "unbalanced chips after the preamble": sy.HEAD + "".join(str(b) for b in rng.integers(0, 2, 168))}
    for what, t in texts.items():
        v, d, _ = _run(_case([t] * 3, 30.0))
        assert not v.verified and not d.ok, what


def test_noise_gives_no_message():
    for k in range(12):
        v = V.verify(emission(Case(noise_only(100000, np.random.default_rng(k)), 400e3, FC, 1e5)))
        assert v.score == 0 and v.measurements["places"] > 0


def test_nothing_of_a_message_is_returned():
    v, d, _ = _run(_case([sy.message_text(_data(8))]))
    assert set(d.fields) - {"fc_hz"} == set(D.open_fields)
    assert all(set(e.stats) == {"n_err", "bad"} for e in d.events) and "digits" not in str(v.measurements) + d.evidence + v.evidence


def test_the_channels():
    c = np.array(s2.CHANNELS_HZ)
    assert len(c) == 50 and abs(c[0] - 911.0815e6) < 100 and abs(c[-1] - 919.0769e6) < 100 and np.allclose(np.sort(np.diff(c))[:-1], 4 * sy.RATE)
    from nacw.pipeline import emitters
    assert emitters.PULSED[WID] == s2.CHANNELS_HZ and WID in emitters.UNBOXED


def test_the_channel_search_of_file_mode(tmp_path):
    """An 8 MSps recording with one message on each of three hop channels, no box on any but one elsewhere in the band: each message is found on its own
    channel and on no other, and confirmed with the channels searched paid for."""
    from nacw.core.library import load_library
    from tests.test_emitters import capture, classify
    fs, fc, rng = 8e6, 912.9e6, np.random.default_rng(12)
    n = int(0.3 * fs)
    x = (rng.standard_normal(n) + 1j * rng.standard_normal(n)) * np.sqrt(0.5)
    want = [s2.CHANNELS_HZ[3] + 4e3, s2.CHANNELS_HZ[4] - 20e3, s2.CHANNELS_HZ[20] + 1e3]
    for k, f in enumerate(want):
        e = sy.keyed(sy.message_text(_data(30 + k)), fs)
        i = int((0.03 + 0.08 * k) * fs)
        x[i: i + len(e)] += np.sqrt(2 * 10 ** 1.5 * 100e3 / fs) * e * np.exp(2j * np.pi * (f - fc) * np.arange(len(e)) / fs)
    p = tmp_path / "r900.sigmf-data"
    (x * 0.01).astype(np.complex64).tofile(p)
    _, rows, found = classify(capture(p, fc, [(912.8e6, 913.0e6)], 0.3), load_library())
    got = [e for e in found if e.waveform == WID]
    assert sorted(e.fc for e in got) == [s2.CHANNELS_HZ[i] for i in (3, 4, 20)] and all(e.level == Level.CONFIRMED and e.bits >= 24 and e.label == "ISM_900MHz_device" for e in got)
    assert len(found) == len(got)
    # a detector box on the first message alone: the ladder itself names it
    cap = capture(p, fc, [(want[0] - 60e3, want[0] + 60e3)], 0.3)
    cap["regions"] = cap["regions"][1:2]
    _, rows, _ = classify(cap, load_library(), emitters=False)
    assert rows[0]["level"] == "confirmed" and rows[0]["entry"] == "ism_900_generic" and "R900" in str(rows[0]["estimate"]), rows[0]


def test_rows_searched_together_are_the_rows_alone():
    """The search takes many rows at once (the device path): each has the result it has alone."""
    from nacw.core.dsp.fsk import fsk_front_end
    fes = [fsk_front_end(_case([sy.message_text(_data(40 + k + i)) for i in range(k)] or ["0" * 232], 12.0).iq, 400e3, **s2.FRONT) for k in range(4)]
    e = np.zeros((4, max(f.n for f in fes)), dtype=np.float32)
    for r, f in enumerate(fes):
        e[r, : f.n] = f.f
    many, n = s2.search(e, [f.n for f in fes], [f.start for f in fes], [f.end for f in fes])
    assert [len(h) for h in many] == [0, 1, 2, 3]
    for r, f in enumerate(fes):
        (one,), m = s2.search(f.f[None, :], [f.n], [f.start], [f.end])
        assert m[0] == n[r] and [h["sample"] for h in one] == [h["sample"] for h in many[r]] and all((a["digits"] == b["digits"]).all() for a, b in zip(one, many[r]))
