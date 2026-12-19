"""Wi-Fi PPDU format detection (nacw.core.wifi.detect) on a table of synthetic statistic vectors covering every
branch of the decision rules."""
from __future__ import annotations

import numpy as np
import pytest

from nacw.core.wifi import detect as d

NAN = np.nan
# rate, LENGTH, parity_ok, rlsig, q1, q2, q3, q_gf, he_siga_b0, usig_version -> expected
CASES = [
    (54, 1500, True, 0.0, -0.9, -0.9, NAN, NAN, -1, -1, "NON_HT"),            # RATE != 6
    (24, 100, True, NAN, NAN, NAN, NAN, NAN, -1, -1, "NON_HT"),                # non-6 needs nothing else
    (6, 100, True, 0.05, -0.9, -0.8, NAN, NAN, -1, -1, "NON_HT"),              # 6 Mbps, BPSK, BPSK
    (6, 99, True, 0.1, 0.9, 0.8, NAN, NAN, -1, -1, "HT_MF"),                   # QBPSK, QBPSK
    (6, 99, True, -0.1, -0.9, 0.9, NAN, NAN, -1, -1, "VHT"),                   # BPSK, QBPSK
    (6, 99, True, 0.0, 0.9, -0.9, NAN, NAN, -1, -1, "UNKNOWN"),                # QBPSK, BPSK: no rule
    (6, 99, True, 0.0, NAN, 0.9, NAN, NAN, -1, -1, "UNKNOWN"),                 # q1 unavailable
    (6, 99, True, NAN, 0.9, 0.9, NAN, NAN, -1, -1, "UNKNOWN"),                 # RL-SIG unavailable at 6 Mbps
    (6, 100, False, 0.0, 0.9, 0.9, NAN, NAN, -1, -1, "UNKNOWN"),               # parity fails
    (0, 100, True, 0.0, 0.9, 0.9, NAN, NAN, -1, -1, "UNKNOWN"),                # invalid RATE
    (0, 0, False, NAN, NAN, NAN, NAN, 0.8, -1, -1, "HT_GF"),                   # QBPSK where L-SIG would be
    (6, 100, True, 0.0, 0.9, 0.9, NAN, -0.9, -1, -1, "HT_MF"),                 # q_gf known but BPSK
    (6, 100, True, 0.95, -0.9, -0.9, NAN, NAN, 1, -1, "HE_SU"),                # RL-SIG, 100 mod 3 = 1, B0 = 1
    (6, 100, True, 0.95, -0.9, -0.9, -0.8, NAN, 0, -1, "HE_TB"),               # B0 = 0
    (6, 100, True, 0.95, -0.9, -0.9, NAN, NAN, -1, -1, "HE_SU_OR_TB"),         # B0 unknown
    (6, 101, True, 0.95, -0.9, -0.9, -0.7, NAN, -1, -1, "HE_MU"),              # mod 3 = 2, 2nd HE-SIG-A BPSK
    (6, 101, True, 0.95, -0.9, -0.9, NAN, NAN, -1, -1, "HE_MU_OR_ER_SU"),      # mod 3 = 2, q3 unavailable
    (6, 101, True, 0.95, -0.9, -0.9, 0.9, NAN, -1, -1, "HE_ER_SU"),            # QBPSK 2nd HE-SIG-A symbol
    (6, 100, True, 0.95, -0.9, -0.9, 0.9, NAN, 1, -1, "HE_ER_SU"),             # QBPSK checked before mod 3 = 1
    (6, 99, True, 0.95, -0.9, -0.9, NAN, NAN, -1, 0, "EHT"),                   # RL-SIG, 99 mod 3 = 0
    (6, 99, True, 0.95, -0.9, -0.9, NAN, NAN, -1, 1, "UHR"),
    (6, 99, True, 0.95, -0.9, -0.9, NAN, NAN, -1, -1, "EHT_OR_UHR"),
    (6, 99, True, 0.95, -0.9, -0.9, NAN, NAN, -1, 3, "UNKNOWN"),               # reserved PHY version
    (6, 99, True, 0.4, 0.9, 0.9, NAN, NAN, -1, 0, "HT_MF"),                    # RL-SIG below threshold
]


def _columns(cases):
    cols = list(zip(*cases))
    return dict(rate_mbps=np.array(cols[0]), length=np.array(cols[1]), parity_ok=np.array(cols[2]),
                rlsig=np.array(cols[3], np.float32), q1=np.array(cols[4], np.float32),
                q2=np.array(cols[5], np.float32), q3=np.array(cols[6], np.float32),
                q_gf=np.array(cols[7], np.float32), he_siga_b0=np.array(cols[8]),
                usig_version=np.array(cols[9])), [c[-1] for c in cases]


def test_every_branch():
    kw, expected = _columns(CASES)
    code = d.detect_format(**kw)
    assert code.dtype == np.int8 and code.shape == (len(CASES),)
    assert d.format_names(code) == expected


def test_all_names_reachable_and_codes():
    _, expected = _columns(CASES)
    assert set(expected) == set(d.FORMAT_NAMES)
    assert d.FORMAT_NAMES[d.HE_MU] == "HE_MU" and d.FORMAT_CODES["EHT"] == d.EHT


def test_optional_inputs_as_none_and_scalars():
    # without q3 / B0 / version the ambiguous classes come back
    c = d.detect_format(np.array([6, 6, 6]), np.array([100, 101, 99]), True, np.array([0.9, 0.9, 0.9]), -1.0, -1.0)
    assert d.format_names(c) == ["HE_SU_OR_TB", "HE_MU_OR_ER_SU", "EHT_OR_UHR"]
    assert d.format_names(d.detect_format(6, 30, True, 0.0, 1.0, 1.0)) == ["HT_MF"]
    # thresholds are parameters
    c = d.detect_format(6, 30, True, 0.3, 0.2, 0.2, rlsig_threshold=0.25)
    assert d.format_names(c) == ["EHT_OR_UHR"]
    c = d.detect_format(6, 30, True, 0.0, 0.2, 0.2, qbpsk_threshold=0.5)
    assert d.format_names(c) == ["NON_HT"]


def test_batch_shape_preserved():
    kw, expected = _columns(CASES * 4)
    kw = {k: v.reshape(4, len(CASES)) for k, v in kw.items()}
    code = d.detect_format(**kw)
    assert code.shape == (4, len(CASES))
    assert d.format_names(code) == expected


@pytest.mark.gpu
def test_gpu_matches_numpy(cp):
    kw, _ = _columns(CASES * 10)
    ref = d.detect_format(**kw)
    out = d.detect_format(**{k: cp.asarray(v) for k, v in kw.items()})
    np.testing.assert_array_equal(cp.asnumpy(out), ref)
