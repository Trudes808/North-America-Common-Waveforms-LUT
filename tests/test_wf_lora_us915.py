"""LoRa CSS (lora_us915): the receive-side coding against the transmit-side equations, the verifier's bound and its
bandwidth choice, the demodulator's integrity count, and the two real transmissions.

Independence: the test transmitter (nacw/synth/waveforms/lora_us915.py) is written from gr-lora_sdr's transmit blocks
(hamming_enc, interleaver, gray_demap, modulate); the receiver (nacw/core/fec/lora.py, the stage files) from its receive
blocks (fft_demod, gray_mapping, deinterleaver, hamming_dec, header_decoder, crc_verif). The constants that both rest on
are checked on air: two real LoRa transmissions decode with every Hamming codeword and the header checksum holding
(test_real_*), which a wrong Gray map, interleaver, parity equation or the "-1" symbol offset would break.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from nacw.core.dsp import css
from nacw.core.fec import lora as lc
from nacw.core.types import Emission, Level, Payload
from nacw.pipeline.confidence import ladder
from nacw.stage2_verify.base import VERIFY_MAX_LOG10_PFA
from nacw.stage2_verify.waveforms import lora_us915 as s2
from nacw.stage3_demod.waveforms import lora_us915 as s3
from nacw.synth.waveforms import lora_us915 as tx
from nacw.synth.waveforms._base import add_noise, emission, noise_only


# ------------------------------------------------------------------------------------------ coding
def test_whitening_sequence_matches_the_catalog_and_the_transmitter():
    """Catalog record lora_us915 (verify.known_structure): FF FE FC F8 F0 E1 C2 85 0B 17."""
    assert list(lc.whitening_sequence(10)) == [0xFF, 0xFE, 0xFC, 0xF8, 0xF0, 0xE1, 0xC2, 0x85, 0x0B, 0x17]
    assert list(lc.whitening_sequence(300)) == tx.tx_whitening(300)


def test_hamming_codes_have_16_words_and_the_receiver_accepts_exactly_the_transmitter_words():
    for cr in (1, 2, 3, 4):
        L = 4 + cr
        words = {tuple(tx.tx_hamming(n, cr)) for n in range(16)}
        assert len(words) == 16
        allw = np.array([[(v >> (L - 1 - k)) & 1 for k in range(L)] for v in range(1 << L)], dtype=np.uint8)
        ok = lc.hamming_ok(allw, cr)
        assert {tuple(w) for w in allw[ok]} == words
        assert ok.sum() == 16 and lc.CHECK_BITS[cr] == L - 4
        for n in range(16):
            assert int(lc.nibbles(np.array([tx.tx_hamming(n, cr)]))[0]) == n


def test_header_checksum_receiver_equals_transmitter():
    for pl in (1, 7, 51, 200, 255):
        for cr in (1, 2, 3, 4):
            for crc in (False, True):
                n = tx.tx_header(pl, cr, crc)
                assert ((n[3] & 1) << 4 | n[4]) == lc.header_checksum(n[0], n[1], n[2])


def test_payload_crc_receiver_equals_transmitter():
    rng = np.random.default_rng(5)
    for _ in range(20):
        b = bytes(rng.integers(0, 256, int(rng.integers(2, 60)), dtype=np.uint8).tolist())
        assert lc.crc16_lora(b) == tx.tx_crc(b)


def _rx_symbols(syms, sf, pre_bin=0):
    """Ideal argmax of the transmitted chirp values (preamble at pre_bin)."""
    return (np.asarray(syms) + pre_bin) % (1 << sf)


@pytest.mark.parametrize("sf,cr", [(7, 1), (8, 2), (9, 3), (10, 4), (12, 1)])
def test_symbol_chain_round_trip_without_a_channel(sf, cr):
    """Transmit chain values -> receive chain: header checksum holds, every codeword holds, payload CRC holds."""
    rng = np.random.default_rng(sf * 10 + cr)
    payload = bytes(rng.integers(0, 256, 23, dtype=np.uint8).tolist())
    low = s2.ldro(sf, 125e3)
    syms = tx.lora_symbols(payload, sf, cr, low)
    am = _rx_symbols(syms, sf, pre_bin=37)
    hv = lc.rx_values(am[:8], 37, sf, True)
    cw = lc.deinterleave(hv, sf - 2, 8)
    assert lc.hamming_ok(cw, 4).all()
    n = [int(x) for x in lc.nibbles(cw)]
    assert n[0] << 4 | n[1] == len(payload) and n[2] >> 1 == cr and n[2] & 1
    assert len(syms) == 8 + lc.n_payload_symbols(len(payload), sf, cr, True, low)
    sf_app = sf - 2 if low else sf
    nibs = n[5:]
    for k in range(8, len(syms), 4 + cr):
        cwb = lc.deinterleave(lc.rx_values(am[k: k + 4 + cr], 37, sf, low), sf_app, 4 + cr)
        assert lc.hamming_ok(cwb, cr).all()
        nibs += [int(x) for x in lc.nibbles(cwb)]
    pl = len(payload)
    raw = bytes(((nibs[2 * i + 1] << 4) | nibs[2 * i]) for i in range(pl + 2))
    dew = bytes(b ^ int(w) for b, w in zip(raw[:pl], lc.whitening_sequence(pl)))
    assert dew == payload and lc.crc16_lora(dew) == raw[pl] | (raw[pl + 1] << 8)


def test_constant_symbol_runs_count_for_nothing():
    """A preamble (identical up-chirps) under every offset and coding rate: no codeword is tried."""
    state = {"xp": np, "am": {(125e3, 7): np.full((1, 1, 40), 77, dtype=np.int64)}}
    v = s3._blind_batch(state, [{"row": 0, "g": 0, "w0": 0, "n": 40}], 125e3, 7)[0]
    net_m, cr, a, delta, tried, held = (int(x) for x in v)
    assert held == 0 and net_m < 0
    r = {"cw_tried": tried, "cw_held": held, "parity_bits": 0.0, "hyps": 128 * 26}
    assert s3.packet_bits(r) <= 0


# ------------------------------------------------------------------------------------------ front end and verifier
def test_window_bound_is_conservative_on_noise():
    """The per-window p of folded noise spectra: the share of windows at or under p is p (the union over the bins is
    nearly exact for i.i.d. bins; measured on 1.3e5 SF7 / 1.6e4 SF10 windows: 0.0096 / 0.0111 at 0.01, 0.00093 /
    0.00128 at 0.001). Here within sampling error on 2^22 samples."""
    rng = np.random.default_rng(1)
    z = noise_only(1 << 22, rng)
    for sf in (7, 10):
        N = css.OS << sf
        P = css.folded_spectra(z, sf, N * np.arange(len(z) // N))
        _, lp = css.window_scores(P)
        lp = np.asarray(lp)
        for t in (-1.0, -2.0):
            n = len(lp)
            assert np.sum(lp <= t) <= n * 10 ** t + 4 * math.sqrt(n * 10 ** t) + 2


def test_noise_and_a_tone_do_not_verify():
    rng = np.random.default_rng(2)
    fs = 2e6
    x = noise_only(int(0.5 * fs), rng)
    v = s2.VERIFIER.verify_iq(x, fs, 903.9e6)
    assert not v.verified
    tone = (np.exp(2j * np.pi * 37e3 * np.arange(int(0.5 * fs)) / fs)).astype(np.complex64)
    v = s2.VERIFIER.verify_iq(add_noise(tone, fs, 125e3, 20.0, rng), fs, 903.9e6)
    assert not v.verified


@pytest.mark.parametrize("bw,sf", [(62.5e3, 7), (125e3, 9), (250e3, 10), (500e3, 8)])
def test_verifier_names_the_bandwidth_not_its_same_slope_neighbour(bw, sf):
    """(bw / 2, sf - 2) and (2 bw, sf + 2) chirp at the same slope: the occupied band decides."""
    rng = np.random.default_rng(int(bw) + sf)
    c = tx.SYNTH.case(rng, 10.0)
    x, truth = tx.SYNTH.frames(rng, bw, sf)
    x = add_noise(x, tx.SYNTH.fs, bw, 10.0, rng, tx.on_power(x))
    c = type(c)(x, tx.SYNTH.fs, tx.SYNTH.fc_hz, bw, truth, 10.0)
    v = s2.VERIFIER.verify(emission(c))
    assert v.verified and v.measurements["bw_hz"] == bw and v.measurements["sf"] == sf
    assert v.measurements["sync_word"] == f"0x{truth['sync_word']:02X}" and v.measurements["sfd"]


def test_packet_bound_is_the_gamma_tail_of_its_windows():
    lps = np.array([-5.0, -7.0, -3.5, -9.0])
    x = -math.log(10.0) * lps.sum()
    k = len(lps)
    want = (-x + math.log(sum(x ** i / math.factorial(i) for i in range(k)))) / math.log(10.0)
    assert s2.packet_log10_p(lps) == pytest.approx(want)


# ------------------------------------------------------------------------------------------ demodulator
def test_demodulator_reads_the_header_and_names_lorawan_encryption():
    rng = np.random.default_rng(9)
    for _ in range(20):
        c = tx.SYNTH.case(rng, 20.0)
        if c.truth["sync_word"] == 0x34:
            break
    v = s2.VERIFIER.verify(emission(c))
    d = s3.DEMODULATOR.demod(emission(c), v)
    assert d.ok and d.fields["crc_ok"] and d.fields["header_ok"] and d.fields["network"] == "LoRaWAN public"
    assert d.fields["payload_len"] == c.truth["payload_len"]
    assert "lorawan_mtype" in d.fields and d.depth == "D3"
    assert d.payload in (Payload.ENCRYPTED, Payload.UNKNOWN)
    lvl, _, _ = ladder(0.5, v, d)
    assert lvl == Level.CONFIRMED


def test_blind_decode_of_a_frame_tail_confirms_and_counts_its_hypotheses():
    """A record that starts inside a packet (no preamble): the parity search over offsets / CR / block start."""
    rng = np.random.default_rng(4)
    x, truth = tx.SYNTH.frames(rng, 125e3, 8)
    sps = int(tx.SYNTH.fs / 125e3) * 256
    x = x[int(0.05 * tx.SYNTH.fs) + 30 * sps:]                    # cut away preamble, header and some data
    if len(x) < 12 * sps:
        pytest.skip("frame too short for a tail")
    c = type(tx.SYNTH.case(rng, 10.0))(add_noise(x, tx.SYNTH.fs, 125e3, 15.0, rng, tx.on_power(x)), tx.SYNTH.fs,
                                       tx.SYNTH.fc_hz, 125e3, truth, 15.0)
    v = s2.VERIFIER.verify(emission(c))
    d = s3.DEMODULATOR.demod(emission(c), v)
    assert v.verified and not d.fields["framed"]
    assert d.fields["coding_rate"] == f"4/{4 + truth['cr']}"
    assert d.fields["hypotheses"] == (1 << 8) * sum(4 + cr for cr in (1, 2, 3, 4))
    assert d.ok and d.integrity_bits >= 24


# ------------------------------------------------------------------------------------------ real captures (`-m data`)
def _capture(rel: str, whole: bool = False):
    import json
    from pathlib import Path

    from nacw.core.capture import CaptureIQ
    from tests._helpers import ood_roots
    for root in ood_roots():
        d = Path(root) / rel
        if d.is_dir():
            meta = json.load(open(next(d.glob("*.sigmf-meta"))))
            g = meta["global"]
            cap = CaptureIQ(next(d.glob("*.sigmf-data")), g["core:datatype"], g["core:sample_rate"],
                            meta["captures"][0]["core:frequency"])
            return cap.whole() if whole else cap
    pytest.skip(f"{rel} not found")


@pytest.mark.data
def test_real_ota_ism900_lora_tail_confirms_on_parity():
    """OTA 2026-11-03, 900-930 MHz at 30.72 MSps: a LoRa packet (62.5 kHz, SF7) is on air from the first sample to
    0.142 s, its preamble and header before the record. The detector track at 910.5375 MHz: 70 symbols verify; the blind
    parity search finds CR 4/5 with every one of its 87 counted codewords holding (net of 3328 hypotheses: > 70 bits)."""
    cap = _capture("OTA/n320_ism900_900-930MHz_c915M_r30p72M_g60_ch1")
    em = Emission(source=cap, f_lo=910.5375e6 - 97.5e3, f_hi=910.5375e6 + 97.5e3)
    v = s2.VERIFIER.verify(em)
    assert v.verified and v.log10_pfa < -1000
    assert v.measurements["bw_hz"] == 62.5e3 and v.measurements["sf"] == 7 and v.measurements["symbols"] >= 65
    d = s3.DEMODULATOR.demod(em, v)
    assert d.ok and not d.fields["framed"] and d.fields["coding_rate"] == "4/5"
    assert d.fields["codewords_held"] == d.fields["codewords_tried"] >= 85
    assert d.integrity_bits > 70
    lvl, _, _ = ladder(0.5, v, d)
    assert lvl == Level.CONFIRMED


@pytest.mark.data
def test_real_x410_lora_frame_header_and_parity_hold():
    """X410 2026-11-16, 654-1146 MHz at 491.52 MSps (whole second): a LoRa frame at 910.53 MHz from 0.804 s to past
    the end of the record: 62.5 kHz SF7, 32-symbol preamble, sync word 0x12, SFD; explicit header PL 51 / CR 4/5 / CRC on
    with its checksum holding, and all 70 payload codewords in the record holding (the CRC is past the end)."""
    cap = _capture("x410_491_2026-11-16/x410_cell_700_dl_654.24-1145.76MHz_c900M_r491p52M_g40_ch0", whole=True)
    em = Emission(source=cap, f_lo=910.53e6 - 50e3, f_hi=910.53e6 + 50e3)
    v = s2.VERIFIER.verify(em)
    assert v.verified and v.measurements["sync_word"] == "0x12" and v.measurements["preamble_symbols"] == 32
    d = s3.DEMODULATOR.demod(em, v)
    f = d.fields
    assert d.ok and f["framed"] and f["header_ok"] and f["payload_len"] == 51 and f["coding_rate"] == "4/5" and f["crc_on"]
    assert f["crc_ok"] is None and f["codewords_held"] == f["codewords_tried"]
    assert len(d.events) == 1 and d.integrity_bits > 60


# ------------------------------------------------------------------------------------------ batch and device paths
def _cut(c):
    em = emission(c)
    x, fs, _ = em.extract_cached(c.fc_hz, s2.VERIFIER.bandwidth_hz, s2.VERIFIER.oversample)
    return np.asarray(x), fs


def _summary(v, d):
    """The outcome without the measured numbers: the bound and (joint form) the bits carry the run's term, which moves in
    its 5th digit with the row's padding or the backend; those are compared within a tolerance."""
    return (bool(v.verified), len(v.events or []), bool(d.ok), int(d.integrity_bits >= 24), len(d.events or []),
            d.fields.get("crc_ok"), d.fields.get("header_ok"), d.fields.get("coding_rate"),
            tuple(round(e.bits - math.log2(e.stats.get("check_tries", 1)), 3) for e in d.events or []))


def test_batch_of_rows_equals_one_row_at_a_time():
    """verify_batch / demod_batch on 4 rows of different valid lengths (n_valid) zero-padded to one length give what the
    single-emission calls give."""
    rng = np.random.default_rng(21)
    cuts = [_cut(tx.SYNTH.case(rng, snr)) for snr in (20.0, 5.0, 0.0, 15.0)]
    fs = cuts[0][1]
    n = max(len(x) for x, _ in cuts)
    X = np.zeros((4, n), dtype=np.complex64)
    nv = np.array([len(x) for x, _ in cuts])
    for i, (x, _) in enumerate(cuts):
        X[i, : len(x)] = x
    vb = s2.VERIFIER.verify_batch(X, fs, [903.9e6] * 4, n_valid=nv)
    db = s3.DEMODULATOR.demod_batch(X, fs, [903.9e6] * 4, vers=vb, n_valid=nv)
    for i, (x, _) in enumerate(cuts):
        v1 = s2.VERIFIER.verify_iq(x, fs, 903.9e6)
        v1.handoff.setdefault("fc_hz", 903.9e6)
        v1.handoff.setdefault("fs_hz", fs)
        d1 = s3.DEMODULATOR.demod_iq(x, fs, 903.9e6, v1)
        assert _summary(vb[i], db[i]) == _summary(v1, d1)
        # the rows of a batch are zero-padded to one length, which changes the Fourier resampler's circular extension:
        # the bound (and the joint bits, which carry it) move in the 5th digit (measured 1.1e-5 relative), the outcome not
        assert vb[i].log10_pfa == pytest.approx(v1.log10_pfa, rel=1e-4)
        assert db[i].integrity_bits == pytest.approx(d1.integrity_bits, rel=1e-4)


def _device_agrees(cases):
    """(largest |dlog10 Pfa|, flips) of the CuPy path against the NumPy path on (x, fs, fc) cases."""
    import cupy as cp
    from nacw.core.backend import free_pools
    worst, flips = 0.0, []
    for x, fs, fc in cases:
        out = []
        for arr in (np.asarray(x), cp.asarray(x)):
            v = s2.VERIFIER.verify_iq(arr, fs, fc)
            v.handoff.setdefault("fc_hz", fc)
            v.handoff.setdefault("fs_hz", fs)
            out.append((v, s3.DEMODULATOR.demod_iq(arr, fs, fc, v)))
        (vn, dn), (vg, dg) = out
        worst = max(worst, abs((vn.log10_pfa or 0.0) - (vg.log10_pfa or 0.0)))
        if _summary(vn, dn) != _summary(vg, dg) or abs(dn.integrity_bits - dg.integrity_bits) > 1e-4 * max(dn.integrity_bits, 1.0):
            flips.append((_summary(vn, dn), _summary(vg, dg)))
        free_pools()
    return worst, flips


@pytest.mark.gpu
def test_device_path_equals_numpy_on_test_frames():
    """Same verified / confirmed outcome, event counts and integrity bits on CuPy as on NumPy; the bound within 0.01
    (measured: largest |dlog10 Pfa| 4.6e-4 of bounds down to -9900 on 12 cases and the two real packets)."""
    rng = np.random.default_rng(5)
    cases = []
    for snr in (20.0, 0.0, -5.0):
        for _ in range(2):
            x, fs = _cut(tx.SYNTH.case(rng, snr))
            cases.append((x, fs, 903.9e6))
    worst, flips = _device_agrees(cases)
    assert not flips and worst < 0.01


@pytest.mark.gpu
@pytest.mark.data
def test_device_path_equals_numpy_on_the_real_packets():
    cap = _capture("OTA/n320_ism900_900-930MHz_c915M_r30p72M_g60_ch1")
    em = Emission(source=cap, f_lo=910.5375e6 - 97.5e3, f_hi=910.5375e6 + 97.5e3)
    x1, fs1, _ = em.extract_cached(910.5375e6, s2.VERIFIER.bandwidth_hz, s2.VERIFIER.oversample)
    cap2 = _capture("x410_491_2026-11-16/x410_cell_700_dl_654.24-1145.76MHz_c900M_r491p52M_g40_ch0", whole=True)
    em2 = Emission(source=cap2, f_lo=910.53e6 - 50e3, f_hi=910.53e6 + 50e3)
    x2, fs2, _ = em2.extract_cached(910.53e6, s2.VERIFIER.bandwidth_hz, s2.VERIFIER.oversample)
    worst, flips = _device_agrees([(x1, fs1, 910.5375e6), (x2, fs2, 910.53e6)])
    assert not flips and worst < 0.01
