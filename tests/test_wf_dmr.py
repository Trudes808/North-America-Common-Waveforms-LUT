"""DMR (ETSI TS 102 361-1): golden vectors for every layout and coder the three stages use, the legacy defect, and the
special cases of the verifier.

Golden vectors (independent implementations):
  * sync patterns: MMDVMHost DMRDefines.h (BS / MS_SOURCED_AUDIO / DATA_SYNC, DIRECT_SLOT1 / 2_AUDIO / DATA_SYNC)
  * CRC-CCITT: the CRC catalogue check value of CRC-16/GSM ("123456789" -> 0xCE3C), the DMR form of MMDVMHost
    addCCITT162; ok-dmrlib test_csbk.py CSBK blocks (Kairos, Hytera IPSC sync) with the A5A5 mask
  * ok-dmrlib test_csbk.py single CSBK: a whole 264-bit burst (Homebrew DMRD packet) -> slot type CC 5 / CSBK,
    BPTC(196,96), preamble CSBK target 2301 source 2308155
  * ok-dmrlib test_pi_header.py PI header 211002177afc730000090dda (mask 6969)
  * ok-dmrlib test_reed_solomon_12_9_4.py full LC + RS(12,9) blocks with the voice LC header / terminator masks
  * ok-dmrlib test_slot_type.py slot type 01010011111100101011 = CC 5, CSBK
  * ok-dmrlib test_hamming_7_4_3.py valid words, MMDVM DMRTX.cpp createCACH parity equations and positions,
    MMDVM CACH_INTERLEAVE (payload positions)
  * MMDVMHost DMR_IDLE_DATA: a whole idle burst (BS data sync, BPTC without a correction)
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from nacw.core.fec import bptc, golay
from nacw.core.types import Level, Payload
from nacw.pipeline.confidence import ladder
from nacw.stage2_verify.waveforms import dmr as s2
from nacw.stage3_demod.waveforms import dmr as d3
from nacw.synth import modulators as sm
from nacw.synth.waveforms import dmr as sy
from nacw.synth.waveforms._base import Case, add_noise, emission

FS = 48e3
FC = sy.SYNTH.fc_hz


def _run(x: np.ndarray, snr: float = 30.0, seed: int = 0):
    """Verifier + demodulator (with the handoff) + ladder on a clean baseband x at 48 kHz."""
    y = add_noise(np.asarray(x, dtype=np.complex64), FS, 12.5e3, snr, np.random.default_rng(seed))
    c = Case(y, FS, FC, 12.5e3, {}, snr)
    em = emission(c)
    v = s2.VERIFIER.verify(em)
    d = d3.DEMODULATOR.demod(em, v) if v.verified else None
    lvl, _, _ = ladder(0.5, v, d)
    return v, d, lvl


def _bs(bursts, rng=None) -> np.ndarray:
    return sy.fsk4_rrc(sy.bs_channel_symbols(bursts, True, rng or np.random.default_rng(5)))


# ------------------------------------------------------------------------------------------ constants
def test_sync_patterns_match_mmdvmhost():
    mmdvm = {"BS_voice": "0755FD7DF75F70", "BS_data": "0DFF57D75DF5D0", "MS_voice": "07F7D5DD57DFD0",
             "MS_data": "0D5D7F77FD7570", "DM_TS1_voice": "05D577F7757FF0", "DM_TS1_data": "0F7FDD5DDFD550",
             "DM_TS2_voice": "07DFFD5F55D5F0", "DM_TS2_data": "0D7557F5FF7F50"}
    for name, hx in mmdvm.items():
        assert s2.DMR_SYNCS[name] == (int(hx, 16) >> 4) & ((1 << 48) - 1), name
    assert s2.DMR_SYNCS["MS_RC"] == 0x77D55F7DFD77
    assert d3.DMR_SYNCS is s2.DMR_SYNCS                   # re-exported for the scenes
    # voice and data patterns of one source are symbol-wise complements
    for a, b in (("BS_voice", "BS_data"), ("MS_voice", "MS_data"), ("DM_TS1_voice", "DM_TS1_data"), ("DM_TS2_voice", "DM_TS2_data")):
        ia, ib = s2.SYNC_NAMES.index(a), s2.SYNC_NAMES.index(b)
        assert np.array_equal(s2.SYNC_SYMS[ia], -s2.SYNC_SYMS[ib])


def test_crc_ccitt_catalogue_check():
    assert d3.crc_ccitt(b"123456789") == 0xCE3C            # CRC-16/GSM: poly 1021, init 0, xorout FFFF


@pytest.mark.parametrize("hx", ["B8000000FFFFFF0000CA640B", "BD00C0060000010000CA3F08", "BD00C0050000010000CAE78A",
                                "BD00C0040000010000CA5FEB", "88100008fd2337fdf020e68b"])
def test_csbk_crc_ok_dmrlib(hx):
    b = bytes.fromhex(hx)
    assert d3.crc_block_ok(b, 3)
    assert d3.crc_block(b[:10], 3) == b
    bad = bytearray(b)
    bad[4] ^= 0x10
    assert not d3.crc_block_ok(bytes(bad), 3)
    assert not d3.crc_block_ok(b, 6)                       # another data type's mask


def test_csbk_fields_ok_dmrlib():
    assert d3.parse_csbk(bytes.fromhex("B8000000FFFFFF0000CA640B")) == {
        "csbko": 0x38, "name": "BS_Dwn_Act", "fid": 0, "lb": True, "bs_id": 0xFFFFFF, "src": 0xCA}
    p = d3.parse_csbk(bytes.fromhex("BD00C0060000010000CA3F08"))
    assert (p["name"], p["dst"], p["src"], p["group"], p["blocks_to_follow"]) == ("preamble", 1, 202, True, 6)
    assert d3.parse_csbk(bytes.fromhex("88100008fd2337fdf020e68b"))["fid"] == 0x10


DMRD = ("444d52440923383b0008fd0006690fe33391012951dd0c4d8bb40ac413a86c5094fdff57d75df5dcadfa1268aaa87b82b9d8291910003c")


def _dmrd_burst_bits() -> np.ndarray:
    return d3.bytes_to_bits(bytes.fromhex(DMRD)[20:53])    # Homebrew DMRD: 20-octet header, 33-octet burst


def test_full_burst_ok_dmrlib():
    bits = _dmrd_burst_bits()
    assert int("".join(map(str, bits[108:156])), 2) == s2.DMR_SYNCS["BS_data"]
    v, e = golay.decode2087(int("".join(map(str, bits[d3.SLOT_TYPE_POS])), 2))
    assert (v >> 4, v & 0xF, e) == (5, 3, 0)               # colour code 5, CSBK
    data, nfix, ok = bptc.bptc_decode(bits[d3.INFO_POS])
    blk = d3.bits_to_bytes(data)
    assert nfix == 0 and ok and d3.crc_block_ok(blk, 3)
    p = d3.parse_csbk(blk)
    assert (p["name"], p["fid"], p["dst"], p["src"]) == ("preamble", 0, 2301, 2308155)


def test_full_burst_ok_dmrlib_through_the_stages():
    """The published burst repeated on both slots of a BS channel (with CACH), modulated, through the three stages."""
    b = _dmrd_burst_bits()
    v, d, lvl = _run(_bs([(1 + k % 2, b) for k in range(12)]), 20.0)
    assert v.verified and lvl == Level.CONFIRMED
    f = d.fields
    assert f["colour_code"] == 5 and f["data_types"] == {"CSBK": v.measurements["syncs"]["BS_data"]}
    assert {2301, 2308155} <= set(f["ids"]) and f["slots"].keys() == {"TS1", "TS2"}
    assert d.payload == Payload.UNKNOWN and d.encryption.startswith("not read") and d.depth == "D3"


def test_pi_header_ok_dmrlib():
    b = bytes.fromhex("211002177afc730000090dda")
    assert d3.crc_block_ok(b, 0) and d3.crc_block(b[:10], 0) == b
    p = d3.parse_pi(b)
    assert (p["algid"], p["fid"], p["key_id"], p["mi"], p["dst"]) == (0x21, 0x10, 0x02, "177AFC73", 9)
    assert p["algorithm"] == "ARC4 (DMRA 0x21)"
    assert [d3.algorithm_name(a) for a in (1, 2, 4, 5)] == ["ARC4", "DES", "AES-128", "AES-256"]
    assert d3.algorithm_name(0x25) == "AES-256 (DMRA 0x25)"


@pytest.mark.parametrize("hx,dt,dst,src", [("0300002635a903d475cb8795", 1, 2504105, 250997),
                                           ("03000003d4752635a96fed09", 1, 250997, 2504105),
                                           ("03000003d4752635a960e206", 2, 250997, 2504105),
                                           ("0300002635a903d475c4889a", 2, 2504105, 250997)])
def test_full_lc_rs129_ok_dmrlib(hx, dt, dst, src):
    b = bytes.fromhex(hx)
    lc, e = d3.rs_block_decode(b, dt)
    assert e == 0 and d3.rs_block(lc, dt) == b
    p = d3.parse_lc(lc)
    assert (p["flco_name"], p["fid"], p["privacy"], p["dst"], p["src"]) == ("unit-to-unit voice", 0, False, dst, src)
    bad = bytearray(b)
    bad[4] ^= 0x5A                                         # one octet: corrected
    assert d3.rs_block_decode(bytes(bad), dt) == (lc, 1)
    other = 3 - dt                                         # the other mask differs in all three parity octets
    assert d3.rs_block_decode(b, other)[1] != 0


def test_slot_type_ok_dmrlib():
    assert golay.encode2087(5 << 4 | 3) == int("01010011111100101011", 2)


def test_tact_hamming74_three_sources():
    for w in ([0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 1, 0, 1, 1], [1, 1, 1, 1, 1, 1, 1], [1, 1, 0, 0, 0, 1, 0]):   # ok-dmrlib
        assert d3.TACT_CODE.check(w) and d3.TACT_CODE.encode(w[:4]).tolist() == w
    for at in (0, 1):
        for tc in (0, 1):
            for lcss in range(4):
                ls1, ls0 = lcss >> 1, lcss & 1
                w = d3.tact_encode(at, tc, lcss).tolist()
                assert w[4:] == [at ^ tc ^ ls1, tc ^ ls1 ^ ls0, at ^ tc ^ ls0]      # MMDVM DMRTX.cpp createCACH
                pay = np.random.default_rng(at * 8 + tc * 4 + lcss).integers(0, 2, 17)
                c = d3.cach_bits(at, tc, lcss, pay)
                assert d3.tact_decode(c) == ({"at": at, "tc": tc, "lcss": lcss}, 0)
                assert np.array_equal(c[d3.CACH_PAYLOAD_POS], pay)
                for i in d3.TACT_POS:                       # every single TACT error is corrected
                    bad = c.copy()
                    bad[i] ^= 1
                    assert d3.tact_decode(bad) == ({"at": at, "tc": tc, "lcss": lcss}, 1)
    # MMDVM CACH_INTERLEAVE: the first 17 payload positions of a CACH; TACT bits at the other 7
    assert d3.CACH_PAYLOAD_POS.tolist() == [1, 2, 3, 5, 6, 7, 9, 10, 11, 13, 15, 16, 17, 19, 20, 21, 23]
    assert sorted(d3.TACT_POS.tolist() + d3.CACH_PAYLOAD_POS.tolist()) == list(range(24))


def test_idle_burst_mmdvmhost():
    idle = bytes([0x53, 0xC2, 0x5E, 0xAB, 0xA8, 0x67, 0x1D, 0xC7, 0x38, 0x3B, 0xD9, 0x36, 0x00, 0x0D, 0xFF, 0x57, 0xD7,
                  0x5D, 0xF5, 0xD0, 0x03, 0xF6, 0xE4, 0x65, 0x17, 0x1B, 0x48, 0xCA, 0x6D, 0x4F, 0xC6, 0x10, 0xB4])
    bits = d3.bytes_to_bits(idle)
    assert int("".join(map(str, bits[108:156])), 2) == s2.DMR_SYNCS["BS_data"]
    data, nfix, ok = bptc.bptc_decode(bits[d3.INFO_POS])
    assert nfix == 0 and ok and d3.bits_to_bytes(data) == sy.IDLE_BLOCK
    built = sy.data_burst_bits("BS_data", 0, 0, sy.IDLE_BLOCK)          # slot type 0 / 0 as in the MMDVMHost table
    assert np.array_equal(built, bits)


def test_encoders_round_trip_through_the_layouts():
    rng = np.random.default_rng(2)
    lc = sy.full_lc(1234, 765432, group=True, privacy=True, fid=0x10)
    for name, dt, blk in (("BS_data", 1, sy.lc_header_block(lc)), ("MS_data", 2, sy.terminator_block(lc)),
                          ("DM_TS1_data", 3, sy.preamble_csbk_block(99, 4321)), ("BS_data", 0, sy.pi_header_block(0x25, 7, 0xDEADBEEF, 1234)),
                          ("DM_TS2_data", 6, sy.data_header_block(99, 4321))):
        b = sy.data_burst_bits(name, 11, dt, blk)
        assert int("".join(map(str, b[108:156])), 2) == s2.DMR_SYNCS[name]
        assert golay.decode2087(int("".join(map(str, b[d3.SLOT_TYPE_POS])), 2)) == (11 << 4 | dt, 0)
        assert d3.bits_to_bytes(bptc.bptc_decode(b[d3.INFO_POS])[0]) == blk
    v = sy.voice_burst_bits("BS_voice", rng)
    assert int("".join(map(str, v[108:156])), 2) == s2.DMR_SYNCS["BS_voice"]
    assert d3.parse_lc(lc)["privacy"] and d3.parse_lc(lc)["group"]


def test_dmr_burst_symbols_unchanged():
    """The scenes' encoder: same symbols and the same RNG use as the legacy decode_waveforms.py version."""
    from nacw.core.bits import int_to_bits
    from nacw.core.dsp.fsk4 import dibits_to_symbols
    r1, r2 = np.random.default_rng(9), np.random.default_rng(9)
    for name in s2.SYNC_NAMES:
        a = sy.dmr_burst_symbols(name, r1)
        pay = lambda: dibits_to_symbols(r2.integers(0, 2, 108).astype(np.uint8))  # noqa: E731
        b = np.concatenate([pay(), dibits_to_symbols(int_to_bits(s2.DMR_SYNCS[name], 48)), pay()])
        assert np.array_equal(a, b) and len(a) == 132
    assert r1.integers(0, 1 << 30) == r2.integers(0, 1 << 30)


# ------------------------------------------------------------------------------------------ the legacy defect
def test_sync_only_bursts_verify_but_never_confirm():
    """Legacy defect (phase 0 report section 5): DMR with 3+ syncs came back ok and not weak (a full pass, confidence
    0.97) with no integrity check. Bursts that carry valid syncs but random payload (the scenes' dmr_burst_symbols) are
    now VERIFIED by stage 2 and NOT ok in stage 3: the slot types and CRCs fail."""
    rng = np.random.default_rng(4)
    buf = np.zeros(int(0.45 * FS), dtype=np.complex64)
    for k in range(14):                                    # a base station: both slots every 30 ms
        x = sm.cpm(sy.dmr_burst_symbols("BS_voice" if k % 2 == 0 else "BS_data", rng), 4800.0, FS, 0.81, None, 4)
        n0 = int((0.002 + 0.030 * k) * FS)
        buf[n0: n0 + int(0.0275 * FS)] = x[: int(0.0275 * FS)]
    v, d, lvl = _run(buf, 25.0)
    assert v.verified and v.measurements["on_grid"] >= 10 and v.log10_pfa < -20
    assert d is not None and not d.ok and d.integrity_bits < 24
    assert lvl == Level.VERIFIED
    assert d.payload == Payload.NOT_ATTEMPTED and d.encryption.startswith("not read")


def test_idle_bursts_count_once():
    """A repeater that sends idle bursts alone: one slot type (12 bits) and 3 for every different TACT, however long it goes on."""
    idle = sy.data_burst_bits("BS_data", 5, sy.DT["idle"], sy.IDLE_BLOCK)
    for n in (8, 14):
        v, d, lvl = _run(_bs([(1 + k % 2, idle) for k in range(n)]), 25.0)
        tacts = len({e.stats["word"] for e in d.events if e.kind == "TACT"})
        assert v.verified and d.n_ok >= 2 * n - 2 and d.search["tried"] == 1 + tacts and d.integrity_bits == 12.0 + 3 * tacts, d.evidence


def test_one_sync_does_not_verify():
    rng = np.random.default_rng(6)
    b = sy.data_burst_bits("MS_data", 1, 3, sy.preamble_csbk_block(5, 6))
    for dur in (0.03, 0.1, 0.45):
        buf = np.zeros(int(dur * FS), dtype=np.complex64)
        x = sy.fsk4_rrc(sy.bits_to_symbols(b))
        buf[: min(len(x), len(buf))] = x[: len(buf)]
        v, d, lvl = _run(buf, 30.0, int(rng.integers(0, 1000)))
        assert not v.verified and lvl < Level.VERIFIED, (dur, v.evidence)


def test_bounds():
    one = s2.bounds(4000 * 10, 4000 * 10, 1, 1, "BS")
    assert one["pfa"] > -4                                 # one sync in 0.8 s: no
    two = s2.bounds(2100 * 10, 21600, 2, 2, "BS")
    assert two["grid"] < two["any"] < -4                   # two syncs 30 ms apart in 0.45 s
    six = s2.bounds(47760, 48000, 6, 6, "BS")
    assert six["pfa"] == pytest.approx(-30.4, abs=0.1)     # the on-air base station below


def test_p25_frame_sync_veto():
    """A P25 FS + NID (NAC 0x5DD, TDU) holds a window 4 bits from the DMR direct-mode TS1 data sync: without the veto,
    TDUs every 60 ms would verify as DMR."""
    from nacw.synth.waveforms.p25_phase1 import p25_frame_symbols
    rng = np.random.default_rng(1)
    lv = np.array([-3.0, -1.0, 1.0, 3.0])
    sym = np.concatenate([lv[rng.integers(0, 4, 100)]] + [np.concatenate([p25_frame_symbols(0x5DD, 15, 0, rng), lv[rng.integers(0, 4, 288 - 57)]])
                                                         for _ in range(8)])
    x = sy.fsk4_rrc(sym)
    fe = s2.front_end(add_noise(x, FS, 12.5e3, 30.0, np.random.default_rng(2)), FS)
    hits, info = s2.search(fe)
    assert hits == [] and info["p25_vetoed"] >= 8
    v, d, lvl = _run(x, 30.0, 2)
    assert not v.verified and lvl < Level.VERIFIED
    old = s2.P25_VETO_MAX_ERR
    try:
        s2.P25_VETO_MAX_ERR = -1
        hits, _ = s2.search(fe)
        assert len(hits) == 8 and {h["sync"] for h in hits} == {"DM_TS1_data"}
    finally:
        s2.P25_VETO_MAX_ERR = old


# ------------------------------------------------------------------------------------------ encryption indicators
def _call(mode: str, seed: int = 3):
    rng = np.random.default_rng(seed)
    lc = sy.full_lc(321, 4567890, group=True, privacy=mode != "clear", fid=0x10 if mode == "pi" else 0)
    seq = [sy.data_burst_bits("BS_data", 7, 1, sy.lc_header_block(lc))] * 3
    if mode == "pi":
        seq.append(sy.data_burst_bits("BS_data", 7, 0, sy.pi_header_block(0x24, 0x11, 0x01020304, 321)))
    seq += [sy.voice_burst_bits("BS_voice" if i == 0 else None, rng) for i in range(4)]
    idle = sy.data_burst_bits("BS_data", 7, 9, sy.IDLE_BLOCK)
    bursts = []
    for k in range(2 * len(seq)):
        bursts.append((1, seq[k // 2]) if k % 2 == 0 else (2, idle))
    return _run(_bs(bursts, rng), 20.0, seed)


@pytest.mark.parametrize("mode,payload,text", [("clear", Payload.CLEAR, "none: privacy bit clear"),
                                               ("privacy_bit", Payload.ENCRYPTED, "privacy bit (0x40) set"),
                                               ("pi", Payload.ENCRYPTED, "PI header: AES-128 (DMRA 0x24), key id 0x11")])
def test_encryption_indicators(mode, payload, text):
    v, d, lvl = _call(mode)
    assert lvl == Level.CONFIRMED and d.payload == payload and d.encryption.startswith(text), d.encryption
    assert d.depth == "D4" and {321, 4567890} <= set(d.fields["ids"]) and d.fields["colour_code"] == 7
    assert (len(d.fields["pi_header"]) > 0) == (mode == "pi")


# ------------------------------------------------------------------------------------------ on air
REAL = Path("/srv/shared/Datasets/ARGUS/OOD_captures/lut_sweep_2026-11-10/n320_lmr_uhf_450_447.5-472.5MHz_c460M_r25M_g45_ch1/"
            "n320_lmr_uhf_450_447.5-472.5MHz_c460M_r25M_g45_ch1.sigmf-data")


@pytest.mark.slow
@pytest.mark.skipif(not REAL.exists() or os.environ.get("NACW_NO_REAL"), reason="2026-11 sweep capture not available")
def test_on_air_base_station_463_9125():
    """The 2026-11 sweep's DMR base (detector box centre 463.931 MHz, carrier 463.9125 MHz, 1 s, read only): six BS data
    syncs 30 ms apart, slot types colour code 1 / CSBK, alternating TACT timeslots, six CSBK CRCs (FID 0x10)."""
    from nacw.core.capture import CaptureIQ
    from nacw.core.types import Emission
    cap = CaptureIQ(REAL, "ci16_le", 25e6, 460e6)
    em = Emission(source=cap, f_lo=463.931e6 - 6.25e3, f_hi=463.931e6 + 6.25e3)
    v = s2.VERIFIER.verify(em)
    assert v.verified and v.measurements["syncs"] == {"BS_data": 6} and v.measurements["on_grid"] == 6
    d = d3.DEMODULATOR.demod(em, v)
    lvl, _, _ = ladder(0.5, v, d)
    assert lvl == Level.CONFIRMED and d.fields["colour_code"] == 1 and d.fields["data_types"] == {"CSBK": 6}
    assert d.fields["slots"] == {"TS1": 3, "TS2": 3} and all(c["fid"] == 0x10 for c in d.fields["csbk"])
