"""5G NR uplink: what the verifier claims and what it must not, by numerology, waveform and band.

  * DFT-s-OFDM PUSCH verifies at 15 kHz (FDD uplink band) and 30 kHz (n41 TDD), with the DM-RS offsets, the width and
    the group (= the cell id mod 30); CP-OFDM verifies in an FDD uplink band by its comb alone;
  * the same CP-OFDM frames in a TDD band do not verify (the downlink PDSCH DM-RS is the same comb);
  * a downlink-like slot (Gold QPSK comb DM-RS with the other comb empty at l0 = 2 + 7 + 11, OFDM data around it) in
    a TDD band does not verify;
  * LTE PUSCH frames do not verify NR (several seeds); an LTE SRS train neither (tested in test_wf_lte_ul);
  * the demodulator never passes, de-spreads DFT-s-OFDM and names its constellation (D1);
  * file mode (em.meta["spans"], the track's own time): spans over the slots verify, with events inside them and the
    bound of the search actually run; spans over the noise between the slots do not.
"""
from __future__ import annotations

import math

import numpy as np

from nacw.core.types import Payload
from nacw.stage2_verify.waveforms import nr_ul as s2
from nacw.stage3_demod.waveforms import nr_ul as s3
from nacw.synth.waveforms import lte_ul as lte_sy
from nacw.synth.waveforms import nr_ul as sy
from nacw.synth.waveforms._base import Case, add_noise, emission

ORDERS = {2: "qpsk", 4: "16qam", 6: "64qam"}


def _seed(pred, start=0):
    for s in range(start, start + 600):
        t = sy.SYNTH.frames(np.random.default_rng(s))[1]
        if pred(t):
            return s
    raise AssertionError("no seed")


def _case(pred, snr=20.0):
    return sy.SYNTH.case(np.random.default_rng(_seed(pred)), snr)


def test_dft_s_ofdm_verifies_at_15_and_30_khz():
    for scs, fc in ((15e3, None), (30e3, sy.TDD_CARRIER_HZ)):
        case = _case(lambda t: t["waveform"] == "dft-s" and t["scs_hz"] == scs and t["n_rb"] >= 4 and not t["group_hopping"]
                     and (fc is None or t["carrier_hz"] == fc))
        v = s2.VERIFIER.verify(emission(case))
        assert v.verified and v.log10_pfa < -10, v.evidence
        m = v.measurements
        assert m["scs_hz"] == scs and m["n_rb"] == case.truth["n_rb"]
        if m["form"].startswith("dft-s same u"):
            assert m["pci_mod_30"] == case.truth["pci"] % 30
        if fc is not None:
            assert not m["comb_form_enabled"] and m["form"].startswith("dft-s")
        offs = {"pos1": (11,), "pos2": (7, 11), "pos3": (5, 8, 11)}[case.truth["additional"]]
        full = [0] + [o - case.truth["l0"] for o in offs]
        assert set(m["dmrs_pattern"]) <= set(full)


def test_cp_ofdm_verifies_in_an_fdd_uplink_band_only():
    case = _case(lambda t: t["waveform"] == "cp-ofdm" and t["n_rb"] >= 4)
    v = s2.VERIFIER.verify(emission(case))
    assert v.verified and v.measurements["comb_form_enabled"], v.evidence
    tdd = Case(case.iq, case.fs, sy.TDD_CARRIER_HZ, case.bw_hz, case.truth)
    v2 = s2.VERIFIER.verify(emission(tdd))
    assert not v2.verified and not v2.measurements["comb_form_enabled"]


def _gold_qpsk(c_init, n):
    from nacw.core.seq.gold import gold_c
    c = np.asarray(gold_c(int(c_init), 2 * n)).astype(float)
    return ((1 - 2 * c[0::2]) + 1j * (1 - 2 * c[1::2])) / math.sqrt(2)


def test_downlink_like_comb_slots_do_not_verify_in_a_tdd_band():
    """PDSCH-like slots: Gold QPSK DM-RS on the even comb, the odd comb empty, at symbols 2, 7, 11 of each 30 kHz
    slot, OFDM QPSK data in the other symbols, every slot (a continuous downlink)."""
    rng = np.random.default_rng(8)
    n_rb, M = 20, 240
    G_slots = []
    for slot in range(20):
        G = np.zeros((14, 12 * 24), dtype=np.complex128)
        for l in range(14):
            if l in (2, 7, 11):
                G[l, 24: 24 + M: 2] = math.sqrt(2) * _gold_qpsk((2 ** 17 * (14 * slot + l + 1) * 201 + 200) % 2 ** 31, M // 2)
            else:
                G[l, 24: 24 + M] = sy.qam(rng.integers(0, 2, 2 * M), 2)
        cps = [36 + (8 if l == 0 else 0) for l in range(14)]
        G_slots.append(np.concatenate([sy.ofdm_symbol(G[l], cps[l]) for l in range(14)]) / math.sqrt(sy.NFFT))
    x = np.concatenate(G_slots)
    x = (x * np.exp(-2j * np.pi * (24 + 120 - 144) * 30e3 * np.arange(len(x)) / 15.36e6)).astype(np.complex64)
    case = Case(add_noise(x, 15.36e6, M * 30e3, 25.0, rng), 15.36e6, sy.TDD_CARRIER_HZ, M * 30e3, {})
    v = s2.VERIFIER.verify(emission(case))
    assert not v.verified, v.evidence
    fdd = Case(case.iq, case.fs, 1745e6, case.bw_hz, {})                         # where no downlink exists: claimed
    assert s2.VERIFIER.verify(emission(fdd)).verified


def test_lte_pusch_frames_do_not_verify_nr():
    for k in range(12):
        case = lte_sy.SYNTH.case(np.random.default_rng(400 + k), 25.0)
        v = s2.VERIFIER.verify(emission(case))
        assert not v.verified, v.evidence


def test_demodulator_never_confirms_and_reads_dft_s_ofdm():
    for order in (2, 4, 6):
        case = _case(lambda t: t["waveform"] == "dft-s" and t["order"] == order and t["n_rb"] >= 6 and not t["group_hopping"], 30.0)
        em = emission(case)
        v = s2.VERIFIER.verify(em)
        d = s3.DEMODULATOR.demod(em, v)
        assert not d.ok and d.integrity_bits == 0 and d.payload == Payload.NOT_ATTEMPTED
        assert d.encryption.startswith("not read")
        if v.measurements["form"].startswith("dft-s"):
            assert d.depth == "D1" and d.fields["modulation"] == ORDERS[order], d.fields
    case = _case(lambda t: t["waveform"] == "cp-ofdm" and t["n_rb"] >= 4)
    d = s3.DEMODULATOR.demod(emission(case), None)
    assert not d.ok and str(d.fields.get("modulation", "")).startswith("unknown")


def _merged(iv):
    out = []
    for a, b in sorted(iv):
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [(float(a), float(b)) for a, b in out]


def _between(busy, dur, guard=0.5e-3):
    """The time between the slots (guard on each side), pieces of at least 1 ms."""
    out, t = [], 0.0
    for a, b in busy:
        if a - guard - t > 1e-3:
            out.append((t, a - guard))
        t = max(t, b + guard)
    if dur - t > 1e-3:
        out.append((t, dur))
    return out


def test_file_mode_searches_the_tracks_own_spans():
    for scs in (15e3, 30e3):
        case = _case(lambda t: t["waveform"] == "dft-s" and t["scs_hz"] == scs and t["n_rb"] >= 4 and not t["group_hopping"])
        slot = 14 / scs
        t_sl = np.array(case.truth["slot_times"]) + case.truth["t_off_s"]
        busy = _merged([(t - 50e-6, t + slot + 50e-6) for t in t_sl])          # the slots, padded by a detector row
        whole = s2.VERIFIER.verify(emission(case))
        em = emission(case)
        em.meta["spans"] = busy
        own = s2.VERIFIER.verify(em)
        assert whole.verified and own.verified and own.log10_pfa < -10, own.evidence
        assert own.measurements["scs_hz"] == scs and "own time" in own.evidence
        assert own.events and all(any(a - 1e-6 <= e.t0 and e.t1 <= b + 1e-6 for a, b in busy) for e in own.events)
        assert own.log10_pfa == s2.VERIFIER.bound_events(own.events, own.search)    # classes of the search in the spans
        d = s3.DEMODULATOR.demod(em, own)
        assert not d.ok and d.events == []
        em = emission(case)
        em.meta["spans"] = _between(busy, len(case.iq) / case.fs)                # the noise between the slots
        quiet = s2.VERIFIER.verify(em)
        assert em.meta["spans"] and not quiet.verified and not quiet.events, quiet.evidence
        assert s2.VERIFIER.verify(emission(case)).log10_pfa == whole.log10_pfa  # no spans: the whole record, as before


def test_one_rb_allocations_are_outside_the_scope(monkeypatch):
    """The 2-RB rule: a 1-RB allocation (6 REs per comb) is never claimed, in either waveform, however strong. The test
    transmitter therefore draws at least MIN_RB (phase 6G: its 1-RB draws made the detection curve read 1.0 / 0.8 /
    0.9 at 5-10 / 15 / 20-30 dB, the share of >= 2-RB draws per SNR step)."""
    monkeypatch.setattr(sy, "MIN_RB", 1)
    for form in ("cp-ofdm", "dft-s"):
        case = _case(lambda t: t["n_rb"] == 1 and t["waveform"] == form and t["carrier_hz"] != sy.TDD_CARRIER_HZ, 30.0)
        assert not s2.VERIFIER.verify(emission(case)).verified


def test_detection_does_not_fall_with_snr():
    """The detection curve's own seeds (tests/test_detection_curves.py), 6 per step: every case verifies from 5 dB."""
    import zlib
    for snr in (5.0, 10.0, 15.0, 20.0, 25.0, 30.0):
        for k in range(6):
            case = sy.SYNTH.case(np.random.default_rng(zlib.crc32(f"nr_ul/{snr}/{k}".encode())), snr)
            assert case.truth["n_rb"] >= sy.MIN_RB
            v = s2.VERIFIER.verify(emission(case))
            assert v.verified, (snr, k, case.truth["n_rb"], v.evidence)


def test_a_comb_alone_needs_a_prefix_and_ordinary_symbols_between():
    """CP-OFDM slots keep their figure (what it is divided by is 1, their prefix is there); a train of equal keyed frames, whose carriers are lines, does not verify on the combs it happens to show."""
    from tools.audit_false_positives import other_trial
    r = s2.VERIFIER.verify(emission(_case(lambda t: t["waveform"] == "cp-ofdm" and t["n_rb"] >= 4, 10.0)))
    got = [e.stats for e in r.events if e.stats.get("cp") is not None]
    assert r.verified and got and min(s["held"] for s in got) == 1.0 and min(s["cp"] for s in got) < -2.0
    r = s2.VERIFIER.verify(other_trial("nr_ul", "frame without gaps", 10.0, 126)[1])              # 10^-7.7 before 2026-12-28
    assert not r.verified and max(e.stats["held"] or 1.0 for e in r.events) > 3.0
