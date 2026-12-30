"""bluetooth_classic: the sync-word code, header, whitening, CRC and FEC against libbtbb, the bound, the distinct-packet
rule, the CLK6 / UAP ambiguity, and the BLE neighbour.

Golden values: libbtbb lib/src/bluetooth_packet.c (greatscottgadgets, the open implementation the catalog record names):
btbb_gen_syncword's DEFAULT_CODEWORD and sw_matrix, the whitening table and its clock indices, uap_from_hec, crcgen
and the FEC 2/3 generator matrix, transcribed below as data. The synth (spec LFSRs on bit lists) and the receiver
(integer polynomials, syndrome tables, a UAP lookup table) are checked against them separately.
"""
from __future__ import annotations

import math
import random

import numpy as np
import pytest

from nacw.core.fec.window_code import error_table, lookup, sliding_words, window_syndromes
from nacw.stage2_verify.waveforms import bluetooth_classic as s2
from nacw.stage3_demod.waveforms import bluetooth_classic as s3
from nacw.synth.waveforms import bluetooth_classic as sy
from nacw.synth.waveforms._base import emission

# ---------------------------------------------------------------------------------------- libbtbb (bluetooth_packet.c)
LIB_DEFAULT_CODEWORD = 0xB0000002C7820E7E
LIB_SW_MATRIX = (
    0xFE000002A0D1C014, 0x01000003F0B9201F, 0x008000033AE40EDB, 0x004000035FCA99B9, 0x002000036D5DD208, 0x00100001B6AEE904,
    0x00080000DB577482, 0x000400006DABBA41, 0x00020002F46D43F4, 0x000100017A36A1FA, 0x00008000BD1B50FD, 0x000040029C3536AA,
    0x000020014E1A9B55, 0x0000100265B5D37E, 0x0000080132DAE9BF, 0x000004025BD5EA0B, 0x00000203EF526BD1, 0x000001033511AB3C,
    0x000000819A88D59E, 0x00000040CD446ACF, 0x00000022A41AABB3, 0x0000001390B5CB0D, 0x0000000B0AE27B52, 0x0000000585713DA9)
LIB_INDICES = (99, 85, 17, 50, 102, 58, 108, 45, 92, 62, 32, 118, 88, 11, 80, 2, 37, 69, 55, 8, 20, 40, 74, 114, 15, 106, 30, 78, 53,
               72, 28, 26, 68, 7, 39, 113, 105, 77, 71, 25, 84, 49, 57, 44, 61, 117, 10, 1, 123, 124, 22, 125, 111, 23, 42, 126, 6, 112,
               76, 24, 48, 43, 116, 0)
LIB_WHITENING = (1, 1, 1, 0, 0, 0, 1, 1, 1, 0, 1, 1, 0, 0, 0, 1, 0, 1, 0, 0, 1, 0, 1, 1, 1, 1, 1, 0, 1, 0, 1, 0, 1, 0, 0, 0, 0, 1, 0, 1, 1,
                 0, 1, 1, 1, 1, 0, 0, 1, 1, 1, 0, 0, 1, 0, 1, 0, 1, 1, 0, 0, 1, 1, 0, 0, 0, 0, 0, 1, 1, 0, 1, 1, 0, 1, 0, 1, 1, 1, 0, 1,
                 0, 0, 0, 1, 1, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 1, 1, 0, 1, 0, 0, 1, 1, 1, 1, 0, 1, 1, 1, 0, 0,
                 0, 0, 1, 1, 1, 1)
LIB_FEC23 = (0x2C01, 0x5802, 0x1C04, 0x3808, 0x7010, 0x4C20, 0x3440, 0x6880, 0x7D00, 0x5600)


def lib_syncword(lap: int) -> int:
    c = LIB_DEFAULT_CODEWORD
    for i in range(24):
        if lap & (0x800000 >> i):
            c ^= LIB_SW_MATRIX[i]
    return c


def _rev8(b: int) -> int:
    return int(format(b & 0xFF, "08b")[::-1], 2)


def lib_uap_from_hec(data: int, hec: int) -> int:
    for i in range(9, -1, -1):
        if hec & 0x80:
            hec ^= 0x65
        hec = ((hec << 1) & 0xFF) | (((hec >> 7) ^ (data >> i)) & 1)
    return _rev8(hec)


def lib_crcgen(bits, uap: int) -> int:
    reg = (_rev8(uap) << 8) & 0xFF00
    for b in bits:
        reg = (reg >> 1) | (((reg & 1) ^ (int(b) & 1)) << 15)
        reg ^= (reg & 0x8000) >> 5
        reg ^= (reg & 0x8000) >> 12
    return reg


def lib_fec23(data: int) -> int:
    c = 0
    for i in range(10):
        if data & (1 << i):
            c ^= LIB_FEC23[i]
    return c


def _int(bits) -> int:
    return int(sum(int(b) << k for k, b in enumerate(bits)))


LAPS = [0, 0xFFFFFF, s2.GIAC, s2.DIAC_FIRST, 0x800000, 0x7FFFFF] + [random.Random(7).getrandbits(24) for _ in range(300)]


# ---------------------------------------------------------------------------------------- the sync-word code
def test_sync_word_equals_libbtbb_for_receiver_and_synth():
    for lap in LAPS:
        assert s2.sync_word(lap) == lib_syncword(lap), hex(lap)
        assert _int(sy.sync_word_bits(lap)) == lib_syncword(lap), hex(lap)


def test_giac_sync_word():
    # the GIAC access code as usually printed (first bit on air as the LSB, here reversed to MSB-first: 0x475C58CC73345E72)
    w = s2.sync_word(s2.GIAC)
    assert w == 0x4E7A2CCE331A3AE2
    assert int(format(w, "064b")[::-1], 2) == 0x475C58CC73345E72


def test_code_structure():
    # the 30-dimensional code has a weight-2 word (g divides D^63 + 1): the check must use the Barker-constrained subcode
    assert s2._encode30(1 << 29) == (1 << 63) | 1
    # the valid sync words: syndrome zero exactly, LAP recovered, and <= 3 errors correctable without ambiguity (d >= 7)
    for lap in LAPS[:50]:
        assert s2.lin_syndrome(s2.sync_word(lap)) == s2.lin_syndrome(s2.SW0)
        assert s2.lap_of(s2.sync_word(lap)) == lap
    syn, wt, pat = error_table(s2.lin_syndrome, 3)
    assert len(syn) == 1 + 64 + 2016 + 41664
    # the expurgated code's minimum distance 14 (spec): no word of weight < 14 among the generators' sums of 1-3 rows
    rows = s2._ROWS
    assert min(bin(a).count("1") for a in rows) >= 14
    assert min(bin(a ^ b).count("1") for i, a in enumerate(rows) for b in rows[i + 1:]) >= 14


def test_constant_and_periodic_words_are_not_sync_words():
    """Constant carriers, alternating patterns and every period <= 8 lie > 3 errors from every sync word, in both
    polarities (the all-zero-word guard of this check)."""
    tabs, syn_tab, _, _, off, ones = s2.code_tables()
    words = []
    for p in range(1, 9):
        for pat in range(1 << p):
            w = 0
            for k in range(64):
                w |= ((pat >> (k % p)) & 1) << k
            words.append(w)
    w = np.array(words, dtype=np.uint64)
    syn = window_syndromes(w, tabs) ^ np.uint64(off)
    assert not lookup(syn, syn_tab)[0].any()
    assert not lookup(syn ^ np.uint64(ones), syn_tab)[0].any()


def test_sliding_search_finds_every_sync_word_with_errors():
    rng = np.random.default_rng(3)
    bits = rng.integers(0, 2, 4000).astype(np.uint8)
    places = {}
    for j, pos in enumerate((100, 900, 2500)):
        lap = int(rng.integers(0, 1 << 24))
        sw = s2.word_bits(s2.sync_word(lap))
        for e in rng.choice(64, j, replace=False):
            sw[e] ^= 1
        bits[pos: pos + 64] = sw
        places[pos] = lap
    tabs, syn_tab, wt, pat, off, _ = s2.code_tables()
    words = sliding_words(bits[None, :])[0]
    hit, idx = lookup(window_syndromes(words, tabs) ^ np.uint64(off), syn_tab)
    found = {int(i): s2.lap_of(int(words[i]) ^ int(pat[idx[i]])) for i in np.nonzero(hit)[0]}
    assert {p: found.get(p) for p in places} == places


# ---------------------------------------------------------------------------------------- header, whitening, CRC, FEC
def test_whitening_equals_libbtbb_table():
    for c in range(64):
        want = [LIB_WHITENING[(LIB_INDICES[c] + k) % 127] for k in range(127)]
        assert s3.whitening(c, 127).tolist() == want
        assert sy.whitening(2 * c, 127).tolist() == want          # the synth takes CLK (CLK1-6 = CLK >> 1)


def test_hec_equals_libbtbb_uap_from_hec():
    rng = random.Random(11)
    for _ in range(500):
        d10, uap = rng.getrandbits(10), rng.getrandbits(8)
        bits = np.array([(d10 >> k) & 1 for k in range(10)], dtype=np.uint8)
        hec_syn = _int(sy.hec(bits, uap))
        assert lib_uap_from_hec(d10, hec_syn) == uap
        assert int(s3.hec_int(np.array([d10]), uap)[0]) == hec_syn
        assert int(s3.uap_table()[d10 | hec_syn << 10]) == uap


def test_crc16_and_fec23_equal_libbtbb():
    rng = np.random.default_rng(5)
    for _ in range(100):
        n = int(rng.integers(8, 300))
        bits = rng.integers(0, 2, n).astype(np.uint8)
        uap = int(rng.integers(0, 256))
        crc = sy.crc16(bits, uap)
        assert _int(crc) == lib_crcgen(bits, uap)
        assert s3.crc16_ok(np.concatenate([bits, crc]), uap)
        assert not s3.crc16_ok(np.concatenate([bits, crc]), uap ^ 1)
    for d in range(1024):
        b = np.array([(d >> k) & 1 for k in range(10)], dtype=np.uint8)
        cw = sy.fec23(b)
        assert _int(cw) == lib_fec23(d)
        data, fixes = s3.unfec23(cw, 10)
        assert data.tolist() == b.tolist() and fixes == 0
        e = int(rng.integers(0, 15))
        bad = cw.copy()
        bad[e] ^= 1
        data, fixes = s3.unfec23(bad, 10)
        assert data.tolist() == b.tolist() and fixes == 1


def test_uap_table_is_a_bijection():
    t = s3.uap_table()
    assert (t >= 0).all() and np.bincount(t, minlength=256).tolist() == [1024] * 256


def test_clk6_ambiguity_is_kept_until_a_crc_settles_it():
    """c and c + 32 whiten every header with patterns differing by a fixed word, so the headers alone give two UAPs."""
    uap, lt, clk0 = 0xD5, 3, 0x123450 * 4
    rng = np.random.default_rng(1)
    pk = []
    for i, slot in enumerate((0, 7, 30, 61, 90)):
        clk = clk0 + 2 * slot
        h = sy.header_bits(lt, int(rng.integers(0, 16)), 1, 0, i & 1, uap, clk)
        pk.append({"sample": int(slot * s2.SLOT_S * s2.BT_FS), "h18": s3.majority18(_int(h))[0]})
    r = s3.recover_uap(pk)
    assert uap in r["uaps"] and r["uaps"][0] != r["uaps"][1] and r["m"] == 5
    assert r["bits"] == pytest.approx(8 * 4 - 5)


# ---------------------------------------------------------------------------------------- the bound and distinct packets
def _hit(n_err=0, pre=0, trl=0, hdr=0, has_header=True, lap=0x123456, dev=150e3):
    return {"n_err": n_err, "pre_err": pre, "trl_err": trl if has_header else -1, "hdr": hdr, "has_header": has_header,
            "lap": lap, "dev_hz": dev, "id_packet": not has_header}


def test_bound_values():
    n = 10 ** 6
    p, kind, _ = s2.bound([_hit()], n)
    want = math.log10(n) + math.log10(16) - 48 * math.log10(2) + math.log10(3)
    assert kind == "one sync word" and p == pytest.approx(want)
    p, kind, _ = s2.bound([_hit(n_err=3, pre=1, trl=1, hdr=0), _hit(n_err=3, pre=1, trl=1, hdr=(1 << 54) - 1)], n)
    lp = math.log10(16 * 43745) - 40 * math.log10(2)
    assert kind == "one LAP on 2 distinct packets"
    assert p == pytest.approx(s2.log10_comb(n, 2) + 2 * lp - 24 * math.log10(2) + math.log10(7) + math.log10(3))
    p, kind, _ = s2.bound([_hit(lap=s2.GIAC, has_header=False)], n)
    assert kind == "inquiry access code"
    assert s2.bound([_hit(dev=400e3)], n)[0] is None                      # outside the deviation window: not counted


def _hdr(h18: int) -> int:
    return sum(7 << 3 * i for i in range(18) if h18 >> i & 1)


def test_identical_repeats_count_once():
    w = 0b101100111000101101
    a = _hit(hdr=_hdr(w))
    noise = [1 << 0 | 1 << 1, 1 << 4, 1 << 30 | 1 << 31, 1 << 53]                               # two triples read wrong, two disagree
    copies = [a, dict(a), dict(a, hdr=a["hdr"] ^ sum(noise[:3])), dict(a, hdr=a["hdr"] ^ noise[1] ^ noise[3], n_err=2)]
    assert len(s2.distinct_packets(copies)) == 1
    assert len(s2.distinct_packets([a, dict(a, hdr=a["hdr"] ^ 0o1111111111)])) == 1            # ten bits wrong in ten triples: the header does not read, and says nothing
    assert len(s2.distinct_packets([a, dict(a, hdr=_hdr(w ^ 0b111))])) == 1                    # three triples
    assert len(s2.distinct_packets([a, dict(a, hdr=_hdr(w ^ 0b11110))])) == 2                  # four
    ids = [_hit(has_header=False) for _ in range(5)]
    assert len(s2.distinct_packets(ids)) == 1 and s2.distinct_packets([*ids, a]) == [a]        # no header: an ID-packet train is one chance, a cut-off copy none
    p1, _, _ = s2.bound([a], 10 ** 6)
    p5, _, _ = s2.bound([dict(a) for _ in range(5)], 10 ** 6)
    assert p5 == pytest.approx(p1)


def test_equal_headers_at_equal_clocks_are_one_check():
    """A packet sent again every 64 slots implies one UAP every time, whatever its header is: no agreement of headers, and its payload CRC is one check."""
    pk = [dict(_hit(hdr=_hdr(0b101100111000101101)), sample=int(round(64 * i * s2.SLOT_S * s2.BT_FS)), h18=0b101100111000101101, crc_ok=True) for i in range(6)]
    r = s3.recover_uap(pk)
    assert r["m"] == r["k"] == 1 and r["bits"] == 0 and len(r["agree"]) == 6
    assert s3.crc_passed(pk) == 1 and s3.lap_bits(pk, 10 ** 6, 6)[1] == 1


def _train(packets, snr: float, seed: int, every: int = 6):
    """Packets (waveforms at 8 MSps) one after another, `every` slots apart."""
    from nacw.synth.waveforms._base import Case, add_noise
    rng = np.random.default_rng(seed)
    buf = np.zeros(int((0.002 + every * sy.SLOT_S * len(packets)) * 8e6), dtype=np.complex64)
    for i, x in enumerate(packets):
        buf[int((0.001 + every * sy.SLOT_S * i) * 8e6):][: len(x)] += x
    return Case(add_noise(buf, 8e6, 1e6, snr, rng, p_on=1.0), 8e6, 2441e6, 1e6, {})


@pytest.mark.parametrize("snr", [10.0, 12.0, 25.0])
@pytest.mark.parametrize("every", [6, 64])
def test_copies_of_one_packet_never_confirm_at_any_noise(snr, every):
    from nacw.core import registry
    v_, d_ = registry.verifier("bluetooth_classic"), registry.demodulator("bluetooth_classic")
    n = 0
    for seed in range(3):
        rng = np.random.default_rng(seed)
        x = sy.packet_iq(0x123456 + seed, 0x42, 4000, sy.TYPE_DH1, 1, 8e6, 0.32, rng)
        c = _train([x] * (30 if every == 6 else 6), snr, seed, every)
        v = v_.verify(emission(c))
        d = d_.demod(emission(c), v)
        n += v.measurements["packets"]
        assert not d.ok, d.evidence
    assert n >= 10                                                      # copies are there, and noise did flip bits


@pytest.mark.parametrize("links", [1, 2])
def test_different_packets_confirm(links):
    """Four packets of one link, and of each of two links on the channel: the sync words with their LAPs confirm, without a payload."""
    from nacw.core import registry
    for snr in (15.0, 25.0):
        rng = np.random.default_rng(links)
        xs = [sy.packet_iq(0x123456 + 0x1111 * (i % links), 0x42 + i % links, 4000 + 12 * i, sy.TYPE_DH1 if i % 3 else sy.TYPE_POLL, 1, 8e6, 0.32, rng, seqn=i & 1) for i in range(4 * links)]
        c = _train(xs, snr, links)
        d = registry.demodulator("bluetooth_classic").demod(emission(c), None)
        det = d.fields["lap_detail"]
        assert d.ok and d.integrity_bits >= 24 and len(det) == links and all(r["distinct"] >= 2 and r["bits"] >= 24 for r in det.values()), det


# ---------------------------------------------------------------------------------------- on synthetic frames
def test_round_trip_fields_and_ambiguity():
    c = sy.SYNTH.case(np.random.default_rng(100), 20.0)
    from nacw.core import registry
    v = registry.verifier("bluetooth_classic").verify(emission(c))
    d = registry.demodulator("bluetooth_classic").demod(emission(c), v)
    lap = f"{c.truth['lap']:06X}"
    assert v.verified and d.ok and d.fields["laps"][0] == lap
    assert d.fields["uap"][lap] == f"{c.truth['uap']:02X}"                   # resolved by the payload CRCs
    assert d.fields["fhs"] and d.fields["fhs"][0]["lap"] == lap and d.fields["fhs"][0]["nap"] == f"{c.truth['nap']:04X}"
    assert d.depth == "D3" and d.encryption.startswith("not read") and d.payload.value == "unknown"


def test_edr_packets_are_detected():
    rng = np.random.default_rng(4)
    fs = 8e6
    buf = np.zeros(int(0.03 * fs), dtype=np.complex64)
    for i, edr in enumerate((0, 2, 3, 2, 3, 0)):
        x = sy.packet_iq(0x123456, 0x42, 4000 + 12 * i, sy.TYPE_DH1 if edr != 3 else 8, 1, fs, 0.32, rng, edr=edr)
        buf[int((0.001 + 6 * sy.SLOT_S * i) * fs):][: len(x)] += x                      # 6 slots apart, CLK + 12
    from nacw.synth.waveforms._base import Case, add_noise
    c = Case(add_noise(buf, fs, 1e6, 25.0, rng, p_on=1.0), fs, 2441e6, 1e6, {})
    from nacw.core import registry
    d = registry.demodulator("bluetooth_classic").demod(emission(c), None)
    assert d.fields["edr_packets"] == {2: 2, 3: 2, "dpsk": 0}, d.fields
    assert d.variant == "EDR"


def test_ble_frames_never_verify_as_classic_and_back():
    """The confusable neighbour at 1 Msym/s on the same band, at 30 dB on a shared channel (2426 MHz = BLE channel 38)."""
    from nacw.core import registry
    from nacw.synth.waveforms.bluetooth_le import SYNTH as BLE
    for seed in range(4):
        c = BLE.case(np.random.default_rng(40 + seed), 30.0)
        c.fc_hz = 2426e6
        v = registry.verifier("bluetooth_classic").verify(emission(c))
        assert not v.verified, v.evidence
        assert not registry.demodulator("bluetooth_classic").demod(emission(c), None).ok
        cc = sy.SYNTH.case(np.random.default_rng(60 + seed), 30.0)
        cc.fc_hz = 2426e6
        assert not registry.verifier("bluetooth_le").verify(emission(cc)).verified
        assert registry.verifier("bluetooth_classic").verify(emission(cc)).verified


def test_neighbour_channel_bursts_are_dropped():
    """A strong BR packet 1 MHz away is not counted on this channel (bursts > 250 kHz off are dropped)."""
    from nacw.core import registry
    c = sy.SYNTH.case(np.random.default_rng(8), 30.0)
    em = emission(c, bw_hz=1e6)
    em.f_lo, em.f_hi = c.fc_hz + 0.5e6, c.fc_hz + 1.5e6                  # the box of the next channel up
    v = registry.verifier("bluetooth_classic").verify(em)
    assert v.handoff.get("fc_hz") == c.fc_hz + 1e6 and not v.verified, v.evidence


@pytest.mark.gpu
def test_search_and_decode_numpy_equal_cupy():
    """The same hits (position, phase, polarity, errors, LAP, preamble / trailer, header region) and the same decoded
    fields on CuPy as on NumPy."""
    import cupy as cp
    from nacw.core import registry
    from nacw.core.backend import free_pools
    c = sy.SYNTH.case(np.random.default_rng(31), 15.0)
    em = emission(c)
    f = s2.VERIFIER.centres(em)[0]
    iq, fs, _ = em.extract_cached(f, s2.VERIFIER.bandwidth_hz, s2.VERIFIER.oversample)
    try:
        vn, vg = s2.VERIFIER.verify_iq(iq, fs, f), s2.VERIFIER.verify_iq(cp.asarray(iq), fs, f)
        key = ("sample", "phase", "pol", "n_err", "lap", "pre_err", "trl_err", "hdr")
        assert [tuple(h[k] for k in key) for h in vn.handoff["hits"]] == [tuple(h[k] for k in key) for h in vg.handoff["hits"]]
        assert vn.log10_pfa == pytest.approx(vg.log10_pfa, abs=1e-6)
        for v in (vn, vg):
            v.handoff.update(fc_hz=f, fs_hz=fs)
        dem = registry.demodulator("bluetooth_classic")
        dn, dg = dem.demod_iq(iq, fs, f, vn), dem.demod_iq(cp.asarray(iq), fs, f, vg)
        for k in ("laps", "uap", "packet_types", "edr_packets", "payload_crc", "fhs"):
            assert dn.fields[k] == dg.fields[k], k
        assert dn.integrity_bits == pytest.approx(dg.integrity_bits)
    finally:
        free_pools()


def test_neighbouring_tracks_share_the_band_search(monkeypatch):
    """Two boxes on one channel of one source search once; another source, or another channel, searches again (phase
    8F1: the result is kept per cut, so the base carrier loop, the batched rows and direct calls share it)."""
    from nacw.core import registry
    from nacw.core.capture import SnippetSource
    from nacw.core.dsp.recent import RecentResults
    from nacw.core.types import Emission
    monkeypatch.setattr(s2, "_RECENT", RecentResults(2))
    calls = []                                                           # rows searched (phase 8F1: by search_rows too)
    real, real_rows = s2.search, s2.search_rows
    monkeypatch.setattr(s2, "search", lambda fe: calls.append(1) or real(fe))
    monkeypatch.setattr(s2, "search_rows", lambda F, fronts: calls.extend([1] * len(fronts)) or real_rows(F, fronts))
    c = sy.SYNTH.case(np.random.default_rng(12), 20.0)
    src = SnippetSource(c.iq, c.fs, c.fc_hz)
    v1 = registry.verifier("bluetooth_classic").verify(Emission(src, c.fc_hz - 0.4e6, c.fc_hz + 0.5e6))
    v2 = registry.verifier("bluetooth_classic").verify(Emission(src, c.fc_hz - 0.5e6, c.fc_hz + 0.4e6))
    assert len(calls) == 1 and v1.verified and v2.verified and v1.handoff is not v2.handoff
    del v2.handoff["_front_end"]                                         # the cascade drops these: the cached copy keeps its own
    d = registry.demodulator("bluetooth_classic").demod(Emission(src, c.fc_hz - 0.5e6, c.fc_hz + 0.5e6), v1)
    assert d.ok and len(calls) == 1
    registry.verifier("bluetooth_classic").verify(Emission(SnippetSource(c.iq, c.fs, c.fc_hz), c.fc_hz - 0.5e6, c.fc_hz + 0.5e6))
    assert len(calls) == 2


def _dedupe_loop(nums, margin):
    """The single-row rule before phase 8F1 (in sample order, a hit within 32 symbols of the kept hit of its LAP replaces
    it when strictly better: fewer errors, then a larger margin), per row: the kept indices in list order."""
    out = {}
    for b in sorted(set(int(x) for x in nums[:, 0])):
        idx = [int(i) for i in np.flatnonzero(nums[:, 0] == b)]
        idx.sort(key=lambda i: nums[i, 1])
        hits: list = []
        for i in idx:
            prev = next((o for o in reversed(hits) if nums[o, 6] == nums[i, 6] and nums[i, 1] - nums[o, 1] < 32 * s2.BT_SPS), None)
            if prev is None:
                hits.append(i)
            elif (nums[i, 5], -float(margin[i])) < (nums[prev, 5], -float(margin[prev])):
                hits[hits.index(prev)] = i
        out[b] = hits
    return out


@pytest.mark.parametrize("seed", range(8))
def test_dedupe_hits_equals_the_loop(seed):
    """Phase 8F1: dedupe_hits (vectorised groups, the hit-by-hit walk only where a kept hit moves the group on) keeps
    the hits, in the list order, that the single-row loop kept: dense hit tables of a few LAPs over several rows with
    gaps around 32 symbols, ties in errors and margins."""
    rng = np.random.default_rng(seed)
    H = 400
    nums = np.zeros((H, len(s2.HIT_COLS)), dtype=np.int64)
    nums[:, 0] = rng.integers(0, 3, H)
    spread = (4, 12, 40)[seed % 3]                                                  # dense: chains past 32 symbols
    nums[:, 1] = rng.choice(np.arange(0, spread * H), H, replace=False)            # unique samples
    nums[:, 5] = rng.integers(0, 3, H)
    nums[:, 6] = rng.integers(0, 4, H)
    margin = rng.choice([1.0, 2.0, 2.0, 3.0], H).astype(np.float32)
    got = s2.dedupe_hits(nums, margin)
    ref = _dedupe_loop(nums, margin)
    for b in range(len(got)):
        assert got[b] == ref.get(b, []), b


@pytest.mark.parametrize("backend", [pytest.param("numpy"), pytest.param("cupy", marks=pytest.mark.gpu)])
def test_payload_checks_equal_the_single_packet_rule(backend):
    """Phase 8F1: payload_checks (every packet's FEC 2/3, payload header, length and CRC-16 under its UAP, in one batch)
    gives each item what _payload gives that packet alone: tried or not, CRC passed, the FHS fields; on random bits,
    on payloads made to pass (DM1 / DH1 / DM3 / DH3 / FHS, single bit errors inside the FEC blocks), with records cut short."""
    from nacw.core.dsp.fsk import FskFront
    from nacw.stage3_demod.waveforms import bluetooth_classic as s3
    if backend == "cupy":
        import cupy as xp
    else:
        xp = np
    rng = np.random.default_rng(7)
    L = s3.MAX_PAYLOAD_BITS

    def fec23(data):
        P, _ = s3._fec23_tables()
        out = []
        for b in range(0, len(data), 10):
            d = data[b: b + 10]
            par = 0
            for i in range(10):
                if d[i]:
                    par ^= int(P[i])
            out += list(d) + [(par >> k) & 1 for k in range(5)]
        return np.array(out, dtype=np.uint8)

    def crc16(bits, uap):
        from nacw.core.fec.gf2 import crc_value
        v = int(crc_value(bits[None, :].astype(np.uint8), 0x1021, 16, init=uap)[0])
        return np.array([(v >> (15 - k)) & 1 for k in range(16)], dtype=np.uint8)

    def payload(ty, uap, c6):
        w = s3.whitening(c6, 18 + L)[18:]
        if ty == 2:
            body = rng.integers(0, 2, 144).astype(np.uint8)
            data = np.concatenate([body, crc16(body, uap)])
            return fec23(data ^ w[:160])
        hb, fec, mx = s3.ACL[ty]
        n = int(rng.integers(0, mx + 1))
        ph = np.zeros(8 * hb, dtype=np.uint8)
        ph[3: 3 + (5 if hb == 1 else 10)] = [(n >> k) & 1 for k in range(5 if hb == 1 else 10)]
        msg = np.concatenate([ph, rng.integers(0, 2, 8 * n).astype(np.uint8)])
        data = np.concatenate([msg, crc16(msg, uap)])
        data = data ^ w[: len(data)]
        if fec:
            data = fec23(np.concatenate([data, np.zeros((-len(data)) % 10, dtype=np.uint8)]))
        return data

    pk, items, vals = [], [], []
    for i in range(160):
        ty = int(rng.choice([2, 3, 4, 10, 11, 14, 15, 0, 7]))
        uap, c6 = int(rng.integers(0, 256)), int(rng.integers(0, 64))
        if i % 3 == 0 or ty not in (2, 3, 4, 10, 11):
            bits = rng.integers(0, 2, L).astype(np.uint8)
        else:
            p = payload(ty, uap, c6)
            bits = np.concatenate([p, rng.integers(0, 2, max(0, L - len(p))).astype(np.uint8)])[:L]
            if i % 5 == 1:
                j = int(rng.integers(0, min(len(p), L)))
                bits[j] ^= 1                                                  # one error: FEC corrects it, or the CRC fails
        v = np.where(bits == 1, 1.0, -1.0).astype(np.float32)
        if i % 7 == 3:
            v[int(rng.integers(100, L)):] = 0                                 # the record ends: not every payload is tried
        vals.append(v)
        pk.append({"phase": 0, "sym": i * (L + 200), "pol": int(i % 2)})
        if pk[-1]["pol"]:
            vals[-1] = -vals[-1]
        items.append((ty, uap, c6, i))
    # one row whose phase-0 soft symbols are the payloads (phases_soft of a discriminator with 4 samples per symbol)
    soft_len = len(pk) * (L + 200) + 400
    f = np.zeros(soft_len * s3.SPS + s3.SPS, dtype=np.float32)
    for p, v in zip(pk, vals):
        a = (p["sym"] + s3.PAY_START) * s3.SPS
        f[a: a + L * s3.SPS] = np.repeat(v, s3.SPS)
    fe = FskFront(None, s3.FS, xp.asarray(f), np.zeros(1, np.int64), np.full(1, f.size, np.int64), 0.0, np.zeros(1), True)
    got = s3.payload_checks([(fe, pk)], items)
    n_ok = 0
    for (ty, uap, c6, i), (tried, ok, fhs) in zip(items, got):
        bits = (vals[i] > 0).astype(np.uint8) ^ pk[i]["pol"]
        r = s3._payload(bits, vals[i] != 0, ty, uap, c6)
        assert tried == (r is not None) and ok == bool(r and r.get("crc_ok")), (i, ty, tried, ok, r)
        assert fhs == (r.get("fhs") if r else None), i
        n_ok += ok
    assert n_ok >= 10


@pytest.mark.gpu
def test_device_syndromes_and_words_equal_the_reference():
    """Phase 8F1: window_code.syndromes_from_bits on the device (sliding bytes and one table kernel) equals
    window_syndromes(sliding_words(bits)) and words_at equals the sliding words at the hits."""
    import cupy as cp
    from nacw.core.fec.window_code import sliding_words, syndromes_from_bits, window_syndromes, words_at
    tabs, _, _, _, off, _ = s2.code_tables()
    rng = np.random.default_rng(5)
    bits = rng.integers(0, 2, (3, 4, 2000)).astype(np.uint8)
    ref = window_syndromes(sliding_words(bits), tabs) ^ off
    got = syndromes_from_bits(cp.asarray(bits), tabs, int(off)).get()
    assert got.dtype == np.uint64 and np.array_equal(got, ref)
    r, p, s = (rng.integers(0, m, 50) for m in (3, 4, 2000 - 63))
    w = words_at(cp.asarray(bits), tuple(cp.asarray(a) for a in (r, p, s))).get()
    assert np.array_equal(w, sliding_words(bits)[r, p, s])
