"""Wi-Fi PPDU format (generation) detection as a vectorised decision function of per-frame soft statistics.

    code = detect_format(rate_mbps, length, parity_ok, rlsig, q1, q2, q3=..., he_siga_b0=..., usig_version=...)
    FORMAT_NAMES[code]                       # 'NON_HT', 'HT_MF', 'VHT', 'HE_SU', 'EHT', ...

Inputs are arrays of one batch shape (or scalars), on NumPy or CuPy; the output is an int8 array of codes on the
same namespace. The function does no DSP: the caller measures, per frame,
  * the L-SIG decode: rate_mbps (0 if invalid; `lsig.lsig_parse`), LENGTH, parity_ok;
  * rlsig: normalised real correlation of the symbol right after L-SIG with the L-SIG symbol, in [-1, 1]
    (about 1 for an RL-SIG repetition, about 0 otherwise);
  * q1, q2: QBPSK metrics of the 1st and 2nd symbol after L-SIG (t = 20-24 us, 24-28 us), in [-1, 1], positive
    when the constellation energy is on the Q axis (e.g. (sum Im^2 - sum Re^2) / (sum Im^2 + sum Re^2) after
    equalisation with the L-LTF);
  * optional: q3, the QBPSK metric of the 3rd symbol after L-SIG (= the 2nd HE-SIG-A symbol, t = 28-32 us);
    q_gf, the QBPSK metric of the 1st symbol after L-LTF (where L-SIG would be; HT greenfield); he_siga_b0, the
    decoded HE-SIG-A B0 (Format: 1 SU, 0 TB); usig_version, the decoded U-SIG PHY version (B0-B2).
Unavailable optional values: None for the whole batch, or NaN (metrics) / -1 (bits) per frame.

Decision rules (catalog wifi_ofdm_80211ag notes, wifi_ht_80211n, wifi_he_80211ax and wifi_eht_80211be, which
cite MathWorks wlanFormatDetect and cloud9477 gr-ieee80211), in order:
  1. q_gf > qbpsk_threshold -> HT_GF (the L-SIG position carries a QBPSK HT-SIG).
  2. L-SIG not valid (parity fails or RATE code invalid) -> UNKNOWN.
  3. RATE != 6 Mbps -> NON_HT.
  4. RATE == 6 and rlsig unavailable (NaN) -> UNKNOWN.
  5. RL-SIG (rlsig > rlsig_threshold):
       LENGTH mod 3 == 0 -> U-SIG: version 0 -> EHT, 1 -> UHR, unknown -> EHT_OR_UHR, any other value -> UNKNOWN;
       LENGTH mod 3 in {1, 2} -> HE:
         q3 > qbpsk_threshold (QBPSK 2nd HE-SIG-A symbol) -> HE_ER_SU (checked first, as wlanFormatDetect);
         mod 3 == 2 -> HE_MU when q3 is known (not QBPSK), HE_MU_OR_ER_SU when q3 is unavailable;
         mod 3 == 1 -> HE_SU if he_siga_b0 == 1, HE_TB if 0, HE_SU_OR_TB when unknown
         (with q3 unavailable the ER SU check is skipped for mod 3 == 1, where the catalog places only SU / TB).
  6. No RL-SIG: q1 or q2 unavailable -> UNKNOWN; q1 and q2 QBPSK -> HT_MF; q1 BPSK and q2 QBPSK -> VHT;
     q1 and q2 BPSK -> NON_HT; q1 QBPSK and q2 BPSK -> UNKNOWN (no catalog rule: the HT-MF rule needs both,
     wlanFormatDetect's needs only the first; resolve it with the HT-SIG CRC).
Ambiguous classes (returned instead of inventing a rule): HE_SU_OR_TB, HE_MU_OR_ER_SU, EHT_OR_UHR.
"""
from __future__ import annotations

import numpy as np

from . import _fields

FORMAT_NAMES = ("NON_HT", "HT_MF", "HT_GF", "VHT", "HE_SU", "HE_ER_SU", "HE_MU", "HE_TB", "EHT", "UHR", "UNKNOWN",
                "HE_SU_OR_TB", "HE_MU_OR_ER_SU", "EHT_OR_UHR")
(NON_HT, HT_MF, HT_GF, VHT, HE_SU, HE_ER_SU, HE_MU, HE_TB, EHT, UHR, UNKNOWN,
 HE_SU_OR_TB, HE_MU_OR_ER_SU, EHT_OR_UHR) = range(len(FORMAT_NAMES))
FORMAT_CODES = {n: i for i, n in enumerate(FORMAT_NAMES)}


def _decide(m, rate, L, par, rl, a1, a2, a3, gf, b0, ver, qt, rt):
    """The decision rules as one elementwise expression in namespace `m` (NumPy, or CuPy inside cupy.fuse).
    Lowest priority first; every later `where` overrides."""
    has_rl = rl > rt
    mod3 = L % 3
    q3_known = ~m.isnan(a3)
    er = q3_known & (a3 > qt)
    u_code = m.where(ver == 0, EHT, m.where(ver == 1, UHR, m.where(ver < 0, EHT_OR_UHR, UNKNOWN)))
    he_code = m.where(er, HE_ER_SU,
                      m.where(mod3 == 2, m.where(q3_known, HE_MU, HE_MU_OR_ER_SU),
                              m.where(b0 == 1, HE_SU, m.where(b0 == 0, HE_TB, HE_SU_OR_TB))))
    s1 = a1 > qt
    s2 = a2 > qt
    nr_code = m.where(m.isnan(a1) | m.isnan(a2), UNKNOWN,
                      m.where(s2, m.where(s1, HT_MF, VHT), m.where(s1, UNKNOWN, NON_HT)))
    code = m.where(has_rl, m.where(mod3 == 0, u_code, he_code), nr_code)
    code = m.where(m.isnan(rl), UNKNOWN, code)                      # 4. RATE 6 without an RL-SIG statistic
    code = m.where(rate != 6, NON_HT, code)                         # 3. legacy rates
    code = m.where((par == 0) | (rate <= 0), UNKNOWN, code)         # 2. L-SIG not valid
    return m.where(gf > qt, HT_GF, code)                            # 1. greenfield


_FUSED = {}


def _decide_cupy():
    f = _FUSED.get("cupy")
    if f is None:
        import cupy

        def kernel(rate, L, par, rl, a1, a2, a3, gf, b0, ver, qt, rt):
            return _decide(cupy, rate, L, par, rl, a1, a2, a3, gf, b0, ver, qt, rt)

        f = _FUSED["cupy"] = cupy.fuse(kernel)
    return f


def detect_format(rate_mbps, length, parity_ok, rlsig, q1, q2, *, q3=None, q_gf=None, he_siga_b0=None,
                  usig_version=None, qbpsk_threshold: float = 0.0, rlsig_threshold: float = 0.5, xp=None):
    """Format code per frame: (...) int8, an index into FORMAT_NAMES. Rules and inputs in the module docstring.
    Thresholds: a symbol is QBPSK when its metric > qbpsk_threshold (default 0: more energy on Q than on I);
    RL-SIG is present when rlsig > rlsig_threshold (default 0.5). On CuPy the whole decision is one fused
    kernel; on NumPy the same expression runs with NumPy."""
    args = (rate_mbps, length, parity_ok, rlsig, q1, q2, q3, q_gf, he_siga_b0, usig_version)
    xp = _fields.ns(tuple(a for a in args if a is not None), xp)
    shape = _fields.batch_shape(tuple(a for a in args if a is not None), xp)
    nan, i32 = np.float32(np.nan), np.int32

    def opt(v, fill, dtype):
        if v is None:
            return xp.full(shape, fill, dtype=dtype)
        return xp.broadcast_to(xp.asarray(v, dtype=dtype), shape)

    vals = (opt(rate_mbps, 0, i32), opt(length, 0, i32), opt(parity_ok, 0, i32), opt(rlsig, nan, np.float32),
            opt(q1, nan, np.float32), opt(q2, nan, np.float32), opt(q3, nan, np.float32), opt(q_gf, nan, np.float32),
            opt(he_siga_b0, -1, i32), opt(usig_version, -1, i32))
    qt, rt = np.float32(qbpsk_threshold), np.float32(rlsig_threshold)
    if xp is np:
        return np.asarray(_decide(np, *vals, qt, rt)).astype(np.int8)
    return _decide_cupy()(*vals, qt, rt).astype(xp.int8)


def format_names(codes) -> list:
    """Host list of names for an array of codes (for reports and tests)."""
    from nacw.core.backend import to_host
    return [FORMAT_NAMES[int(c)] for c in np.asarray(to_host(codes)).reshape(-1)]


__all__ = ["FORMAT_NAMES", "FORMAT_CODES", "NON_HT", "HT_MF", "HT_GF", "VHT", "HE_SU", "HE_ER_SU", "HE_MU", "HE_TB",
           "EHT", "UHR", "UNKNOWN", "HE_SU_OR_TB", "HE_MU_OR_ER_SU", "EHT_OR_UHR", "detect_format", "format_names"]
