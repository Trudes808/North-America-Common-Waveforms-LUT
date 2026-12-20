"""The shared SAME decoder (nacw/core/dsp/same.py) and its host audio helpers (nacw/core/dsp/same_audio.py).

Golden vectors come from outside the decoder: the on-air bit strings that multimon-ng's demod_eas.c writes in its
comments, the message examples of NWSI 10-1712 A.3, and the field tables of 47 CFR 11.31. The audio comes from the
independent encoder in nacw/synth/waveforms/eas_same_afsk.py.

    python -m pytest -q tests/engines/test_same.py
"""
from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import stats

from nacw.core.dsp import same
from nacw.core.dsp.afsk import byte_pattern_bits
from nacw.core.dsp.same_audio import AUDIO_FS, am_audio, fm_audio, tone_track
from nacw.synth.waveforms import eas_same_afsk as enc

FS = AUDIO_FS
NWSI_TOR = "ZCZC-WXR-TOR-039173-039051-139069+0030-1591829-KCLE/NWS-"                     # NWSI 10-1712 A.3.1
NWSI_RWT = ("ZCZC-WXR-RWT-020103-020209-020091-020121-029047-029165-029095-029037+0030-3031700-KEAX/NWS-")  # A.3.4
NWSI_TXB = "ZCZC-WXR-TXB-039173+0030-1591829-KCLE/NWS-"                                    # A.3.6
NWSI_DMO = "ZCZC-WXR-DMO-999000+0030-1561634-KEAX/NWS-"                                    # A.3.7


# ------------------------------------------------------------------------------------------ constants and sync
def test_bit_timing_and_tones_are_whole_cycles():
    assert same.BIT_S == pytest.approx(1.92e-3)
    assert same.BAUD == pytest.approx(520.83, abs=0.01)              # 47 CFR 11.31(a)(1)
    assert same.MARK_HZ == pytest.approx(2083.3, abs=0.05) and same.MARK_HZ * same.BIT_S == pytest.approx(4.0)
    assert same.SPACE_HZ == pytest.approx(1562.5) and same.SPACE_HZ * same.BIT_S == pytest.approx(3.0)


def test_sync_bits_match_multimon_comments():
    """demod_eas.c: 'preamble is 0xAB sent on wire as LSB first 11010101', 'ZCZC 0101101011000010' (Z, C),
    'NNNN 01110010' (one N)."""
    bits = "".join(str(int(b)) for b in same.SYNC_ZCZC)
    assert bits[:8] == "11010101" and bits[:32] == "11010101" * 4
    assert bits[32:48] == "0101101011000010"
    assert "".join(str(int(b)) for b in same.SYNC_NNNN)[32:40] == "01110010"
    assert same.SYNC_LEN == 64 and same.SYNC_CHECKED == 60
    assert list(np.nonzero(same.SYNC_MASK == 0)[0]) == [39, 47, 55, 63]             # the eighth bit of each character


def test_sync_bound_constant():
    v = sum(math.comb(60, i) for i in range(5))
    assert same.log10_sync_p() == pytest.approx(math.log10(v) - 60 * math.log10(2))
    assert same.log10_sync_p() == pytest.approx(-12.34, abs=0.01)


# ------------------------------------------------------------------------------------------ grammar
def test_nwsi_examples_parse():
    f = same.parse_header(NWSI_TOR[4:])
    assert f["originator"] == "WXR" and f["event"] == "TOR" and f["event_name"] == "Tornado Warning"
    assert f["locations"] == ["039173", "039051", "139069"] and f["location_states"] == ["OH"]
    assert f["valid_time"] == "+0030" and f["valid_minutes"] == 30 and f["issue_day"] == 159 and f["issue_hhmm"] == "1829"
    assert f["sender"] == "KCLE/NWS" and f["header"] == NWSI_TOR and f["length"] == len(NWSI_TOR) - 4
    g = same.parse_header(NWSI_RWT[4:])
    assert g["event"] == "RWT" and len(g["locations"]) == 8 and g["location_states"] == ["KS", "MO"]
    assert same.parse_header(NWSI_TXB[4:])["event_name"] == "Transmitter Backup On"
    assert same.parse_header(NWSI_DMO[4:])["locations"] == ["999000"]
    # trailing garbage after the closing dash is not part of the header
    assert same.parse_header(NWSI_TOR[4:] + "\x00\x7f garbage")["length"] == len(NWSI_TOR) - 4


@pytest.mark.parametrize("bad", [
    NWSI_TOR.replace("WXR", "ABC"),                 # unknown originator
    NWSI_TOR.replace("TOR", "XYZ"),                 # unknown event
    NWSI_TOR.replace("039173", "003173"),           # SS 03 does not exist (11.31(f))
    NWSI_TOR.replace("-039051", "-043051"),         # nor does 43
    NWSI_TOR.replace("1591829", "3671829"),         # day 367
    NWSI_TOR.replace("1591829", "1592429"),         # hour 24
    NWSI_TOR.replace("1591829", "1591860"),         # minute 60
    NWSI_TOR.replace("+0030", "+0010"),             # not a quarter hour
    NWSI_TOR.replace("+0030", "-0030"),             # '+' missing
    NWSI_TOR.replace("KCLE/NWS", "KCLE-NWS"),       # dash inside the sender id
    NWSI_TOR[:-1],                                  # closing dash missing
    NWSI_TOR.replace("-039051", "-03905A"),         # letter in a location
])
def test_grammar_rejects(bad):
    assert same.parse_header(bad[4:]) is None


def test_grammar_rejects_constant_strings_and_too_many_locations():
    for c in ("\x00", "\x7f", "-", "0", "A"):
        assert same.parse_header(c * 300) is None
    many = "ZCZC-WXR-TOR-" + "-".join(["048453"] * 32) + "+0030-1591829-KEWX/NWS-"
    assert same.parse_header(many[4:]) is None
    ok31 = "ZCZC-WXR-TOR-" + "-".join(["048453"] * 31) + "+0030-1591829-KEWX/NWS-"
    assert len(same.parse_header(ok31[4:])["locations"]) == 31


def _accepted(text: str, pos: list[int], domain: str) -> int:
    """Count the strings of `domain` characters at the given positions that keep the header parsing."""
    import itertools
    n = 0
    for combo in itertools.product(domain, repeat=len(pos)):
        t = list(text)
        for p, c in zip(pos, combo):
            t[p] = c
        n += same.parse_header("".join(t)) is not None
    return n


def test_grammar_count_matches_the_parser():
    """The per-field acceptance counts that GRAMMAR_ANY_BITS rests on are what the parser accepts (field by field,
    the other fields held valid; non-digit characters in digit fields are rejected)."""
    t = NWSI_TXB[4:]                                   # -WXR-TXB-039173+0030-1591829-KCLE/NWS-
    all7 = "".join(chr(c) for c in range(128))
    digits = "0123456789"
    for p in (0, 4, 8, 15, 20, 28, 37):                # the fixed characters: exactly one accepted value each
        assert _accepted(t, [p], all7) == 1, p
    upper = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    assert _accepted(t, [1, 2, 3], upper) == len(same.ORIGINATORS)                          # ORG
    assert _accepted(t, [5, 6, 7], upper) == len(same.EVENT_CODES)                          # EEE
    for p in (1, 2, 3, 5, 6, 7):
        assert _accepted(t, [p], all7) == _accepted(t, [p], upper)                          # only letters there
    assert _accepted(t, [9], digits) == 10 and _accepted(t, [9], all7) == 10                 # P
    assert _accepted(t, [10, 11], digits) == len(same.STATE_CODES)                           # SS
    assert _accepted(t, [12, 13, 14], digits) == 1000                                        # CCC
    assert _accepted(t, [16, 17, 18, 19], digits) == 100 * len(same.VALID_TIME_MINUTES)       # TTTT
    assert _accepted(t, [21, 22, 23], digits) == 366                                         # JJJ
    assert _accepted(t, [24, 25], digits) == 24 and _accepted(t, [26, 27], digits) == 60      # HH, MM
    for p in (11, 13, 17, 22, 25):
        assert _accepted(t, [p], all7) == _accepted(t, [p], digits)                         # only digits there
    assert _accepted(t, [29], all7) == len(same.SENDER_CHARS) == 93                          # one sender character


def test_grammar_bits_value():
    lp = [same._log2_layout_p(m) for m in range(1, 32)]
    assert all(b < a for a, b in zip(lp, lp[1:]))                     # more locations: less likely
    assert lp[0] - lp[1] == pytest.approx(7 * 7 - math.log2(10 * len(same.STATE_CODES) * 1000), abs=1e-9)   # "-PSSCCC"
    assert same.GRAMMAR_ANY_BITS == pytest.approx(-lp[0], abs=1e-6)  # the sum is the shortest layout to 1e-9
    assert 150 < same.GRAMMAR_ANY_BITS < 165


# ------------------------------------------------------------------------------------------ repetition bits
def test_repetition_bits_exact_at_full_agreement_and_zero_without_repeats():
    assert same.repetition_bits(300, 300, 0, 0) == pytest.approx(600)
    assert same.repetition_bits(0, 0, 300, 300) == pytest.approx(300)
    assert same.repetition_bits(100, 100, 50, 50) == pytest.approx(250)
    assert same.repetition_bits(0, 0, 0, 0) == 0.0
    assert same.repetition_bits(300, 75, 0, 0) == 0.0                 # chance agreement (1/4) gives nothing


@pytest.mark.parametrize("n3,k3,n2,k2", [(304, 250, 0, 0), (304, 120, 0, 0), (0, 0, 304, 230), (150, 100, 150, 120)])
def test_repetition_bits_never_exceed_the_exact_tail(n3, k3, n2, k2):
    """The Chernoff bound is an upper bound on the probability: its bits are at most the exact tail's."""
    a3 = stats.binom.pmf(np.arange(n3 + 1), n3, 0.25)
    a2 = stats.binom.pmf(np.arange(n2 + 1), n2, 0.5)
    pmf = np.zeros(2 * n3 + n2 + 1)
    for i, p in enumerate(a3):
        pmf[2 * i: 2 * i + n2 + 1] += p * a2
    exact = -math.log2(max(pmf[2 * k3 + k2:].sum(), 1e-300))
    got = same.repetition_bits(n3, k3, n2, k2)
    assert got <= exact + 1e-6 and got >= 0.8 * exact - 10


# ------------------------------------------------------------------------------------------ copies and vote
def _copy(text: str, rng, flips: int = 0, soft_mag: float = 0.9, row: int = 0, t: float = 0.0) -> same.Copy:
    bits = byte_pattern_bits(text.encode())
    soft = np.where(bits == 1, soft_mag, -soft_mag).astype(np.float32)
    if flips:
        i = rng.choice(len(bits), flips, replace=False)
        soft[i] = -soft[i] * 0.3
    return same.Copy(row, 0, t, soft, 0)


def test_vote_corrects_errors_in_one_copy_of_three():
    rng = np.random.default_rng(1)
    h = NWSI_TOR[4:] + "\x00" * 4
    cs = [_copy(h, rng, t=0.0), _copy(h, rng, flips=40, t=1.9), _copy(h, rng, t=3.8)]
    m = same.decode_group(cs)
    assert m is not None and m.fields["header"] == NWSI_TOR and m.copies == 3
    assert m.copy_errors[1] > 0 and m.copy_errors[0] == m.copy_errors[2] == 0 and m.copy_parsed == [True, False, True]
    n = 8 * m.fields["length"]
    assert m.n3 == n and m.k3 == n - m.copy_errors[1]
    assert m.repetition_bits == pytest.approx(same.repetition_bits(n, n - m.copy_errors[1], 0, 0))
    assert m.check_bits == pytest.approx(same.GRAMMAR_ANY_BITS + m.repetition_bits)


def test_two_copies_vote_by_soft_sum():
    rng = np.random.default_rng(2)
    h = NWSI_TOR[4:]
    a, b = _copy(h, rng), _copy(h, rng, flips=10)                     # b's flipped bits are weak: a wins
    m = same.decode_group([a, b])
    assert m is not None and m.fields["header"] == NWSI_TOR and m.n2 == 8 * len(h) and m.k2 == 8 * len(h) - 10


def test_single_copy_counts_grammar_only_and_random_content_never_parses():
    rng = np.random.default_rng(3)
    m = same.decode_group([_copy(NWSI_TOR[4:], rng)])
    assert m.repetition_bits == 0 and m.check_bits == pytest.approx(same.GRAMMAR_ANY_BITS)
    for _ in range(300):
        junk = "".join(chr(int(c)) for c in rng.integers(0, 128, 120))
        cs = [_copy(junk, rng)] * 3
        assert same.decode_group(cs) is None
    # random printable text with the right separators in the wrong places
    for _ in range(100):
        t = "".join(rng.choice(list("-+0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ/ "), 60))
        assert same.parse_header(t) is None


def test_groupings_and_tries():
    rng = np.random.default_rng(4)
    h = NWSI_TOR[4:]
    cs = [_copy(h, rng, t=2.0 * i) for i in range(3)]
    msgs, n = same.decode_messages(cs)
    assert n == 1 and len(msgs) == 1
    cs5 = [_copy(h, rng, t=2.0 * i) for i in range(5)]
    msgs, n = same.decode_messages(cs5)
    assert n == 3                                                     # three runs of three consecutive copies
    two_rows = [_copy(h, rng, row=0, t=0.0), _copy(h, rng, row=1, t=0.0)]
    msgs, n = same.decode_messages(two_rows)
    assert n == 2 and msgs[0].copies == 1                             # each host row its own grouping


def test_eighth_bit_is_masked_and_reported():
    rng = np.random.default_rng(5)
    by = bytes((ord(c) | 0x80) for c in NWSI_TOR[4:])
    bits = np.unpackbits(np.frombuffer(by, dtype=np.uint8), bitorder="little")
    c = same.Copy(0, 0, 0.0, np.where(bits == 1, 0.9, -0.9).astype(np.float32), 0)
    m = same.decode_group([c, c, c])
    assert m.fields["header"] == NWSI_TOR and m.eighth_bits == "1"
    _ = rng


# ------------------------------------------------------------------------------------------ bursts and search on encoder audio
def test_tone_fraction_levels():
    t = np.arange(int(0.2 * FS)) / FS
    mark = np.sin(2 * np.pi * same.MARK_HZ * t)[None, :]
    r = same.tone_fraction(mark, FS)
    assert np.median(r[0, :-30]) == pytest.approx(1.0, abs=0.02)
    nz = np.random.default_rng(6).standard_normal((1, 40000))
    assert np.median(same.tone_fraction(nz, FS)[0, :-30]) < 0.2
    assert np.median(same.tone_fraction(np.sin(2 * np.pi * 1050 * t)[None, :], FS)[0, :-30]) < 0.1   # the WAT


def test_search_and_decode_encoder_audio_with_eom_and_wat():
    rng = np.random.default_rng(7)
    a, ev = enc.transmission(rng, FS, NWSI_TOR, copies=3, eom=True, attention="wat", twist_db=2.5)
    a = (a + 0.05 * rng.standard_normal(len(a))).astype(np.float32)
    s = same.search(a[None, :], FS)
    assert s.bursts.n == 6 and list(s.kind) == [1, 1, 1, 2, 2, 2] and (s.n_err == 0).all()
    assert np.all(np.abs(s.baud - same.BAUD) < 0.5)
    # the bursts lie where the encoder put them
    starts = [e[1] for e in ev if e[0] in ("header", "eom")]
    assert np.allclose(s.bursts.start / FS, starts, atol=0.02)
    msgs, n = same.decode_messages(same.header_copies(s))
    assert n == 1 and msgs[0].fields["header"] == NWSI_TOR and msgs[0].copies == 3
    assert msgs[0].check_bits == pytest.approx(same.GRAMMAR_ANY_BITS + 2 * 8 * (len(NWSI_TOR) - 4))


def test_noise_and_speech_band_audio_give_no_bursts():
    rng = np.random.default_rng(8)
    s = same.search(rng.standard_normal((4, int(3 * FS))).astype(np.float32), FS)
    assert s.n_hits == 0


def test_random_afsk_without_preamble_has_no_sync():
    """AFSK at the right rate and tones but random bytes (no 0xAB preamble): bursts are found, no sync."""
    rng = np.random.default_rng(9)
    for _ in range(5):
        data = bytes(int(v) for v in rng.integers(0, 256, 80))
        a = np.concatenate([np.zeros(2000), enc.afsk(data, FS), np.zeros(2000)])
        s = same.search(a[None, :].astype(np.float32), FS)
        assert s.bursts.n == 1 and s.n_hits == 0


def test_host_audio_helpers_recover_the_tones():
    fs = 50e3
    rng = np.random.default_rng(10)
    a, _ = enc.transmission(rng, fs, NWSI_TOR, copies=1, lead_s=0.05, tail_s=0.05)
    for x, fn in ((enc.nbfm(a, fs, 4500.0), lambda z: fm_audio(z, fs, 10e3)), (enc.am(a, 0.8), lambda z: am_audio(z, fs, 4.5e3))):
        au, fa, _ = fn(x[None, :])
        assert fa == pytest.approx(FS)
        s = same.search(au, fa)
        assert s.n_hits == 1 and s.kind[0] == 1


def test_tone_track_measures_the_wat():
    fs = FS
    t = np.arange(int(1.0 * fs)) / fs
    x = np.concatenate([np.sin(2 * np.pi * 1051.0 * t) * 4500, np.zeros(int(0.5 * fs))])[None, :]
    tt = tone_track(x + np.random.default_rng(11).standard_normal(x.shape), fs, 1050.0)
    assert tt.n_on[0] >= 20 and tt.freq_hz[0] == pytest.approx(1051.0, abs=0.5) and tt.duration_s[0] == pytest.approx(1.0, abs=0.05)
    assert tt.level[0] == pytest.approx(4500, rel=0.05)


@pytest.mark.gpu
def test_search_numpy_equals_cupy(cp):
    rng = np.random.default_rng(12)
    a, _ = enc.transmission(rng, FS, NWSI_TOR, copies=3, eom=True)
    x = np.stack([a + 0.1 * rng.standard_normal(len(a)), rng.standard_normal(len(a))]).astype(np.float32)
    sn, sg = same.search(x, FS), same.search(cp.asarray(x), FS)
    assert sn.bursts.n == sg.bursts.n and (sn.kind == sg.kind).all() and (sn.pos == sg.pos).all()
    assert (sn.n_err == sg.n_err).all() and sn.n_positions == sg.n_positions
    mn, mg = same.decode_messages(same.header_copies(sn))[0], same.decode_messages(same.header_copies(sg))[0]
    assert mn[0].fields["header"] == mg[0].fields["header"] == NWSI_TOR
    tn, tg = same.tone_fraction(x, FS), cp.asnumpy(same.tone_fraction(cp.asarray(x), FS))
    assert np.allclose(tn, tg, atol=1e-4)
