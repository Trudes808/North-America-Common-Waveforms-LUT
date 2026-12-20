"""NR PBCH receiver: channel estimate from the PBCH DM-RS, QPSK LLRs, the TS 38.211 7.3.3.1 descrambling, CRC-aided
polar decoding (nacw.core.fec.polar), the TS 38.212 7.1.2 payload descrambling, the 7.1.1 de-interleaving and the
MIB fields, batched over SS/PBCH blocks (NumPy or CuPy; the polar decoder runs on the host below a batch of
POLAR_GPU_MIN, where its fixed ~18 ms GPU launch cost would dominate).

    llr = pbch_llr(Yssb, pci, ibar)            # Yssb (C, 4, 240) SSB REs -> (C, 864) LLR (positive = 0), descrambled
    r = pbch_decode(llr, pci, l_max)           # PolarDecoded + the descrambled payload in generation order
    mib = mib_fields(abar)                     # dict of the MIB and the 8 PHY bits

Payload (TS 38.212 7.1.1, generation order abar_0..abar_31): abar_0 the BCCH-BCH choice bit (0 = mib), abar_1..23 the
MIB (systemFrameNumber 6 MSBs, subCarrierSpacingCommon, ssb-SubcarrierOffset 4, dmrs-TypeA-Position,
pdcch-ConfigSIB1 8 = controlResourceSetZero 4 + searchSpaceZero 4, cellBarred, intraFreqReselection, spare: TS
38.331 MIB; the same layout in the catalog record nr_fr1_dl and in srsRAN_4G), abar_24..27 the 4th..1st SFN LSB,
abar_28 the half-frame bit, abar_29 the k_SSB MSB, abar_30 reserved, abar_31 the Type0-PDCCH repetition bit (Rel-19
text; L_max 4 / 8). Interleaver G(j) with j = 0..9 the SFN bits, 10 the half frame, 11..13 the last three, 14.. the
rest (nacw.core.fec.polar.NR_PBCH_J_OF_ABAR). Scrambling 7.1.2: c(j + v M), M = 29, v = 2 x (3rd SFN LSB) + (2nd SFN
LSB), c_init = PCI; the half-frame bit and the 2nd / 3rd SFN LSBs are not scrambled, which is how the receiver reads v
before descrambling the rest. Checked against a transcription of srsRAN_4G pbch_nr.c pbch_nr_scramble /
pbch_nr_pbch_msg_pack (tests/test_wf_nr_fr1_dl.py).
"""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

from ..backend import to_host, xp_of
from ..fec.polar import NR_PBCH_PAYLOAD_G, PolarDecoded, decode_pbch, pbch_payload_deinterleave
from ..seq import nr
from ..seq._cache import on_xp
from ..seq.gold import gold_c

PBCH_E = 864
POLAR_L = 8                     # list size: every decode checks L candidate paths against the CRC-24C
POLAR_GPU_MIN = 256             # decode on the GPU only from this many codewords
PAYLOAD_M = 29                  # TS 38.212 7.1.2, M = A - 3 (L_max 4 or 8)
_G = np.asarray(NR_PBCH_PAYLOAD_G)
UNSCRAMBLED = (int(_G[7]), int(_G[8]), int(_G[10]))     # SFN 3rd LSB, SFN 2nd LSB, half-frame bit (interleaved positions)


# ------------------------------------------------------------------------------------------ channel and LLRs
def _dmrs_layout(pci: np.ndarray):
    l, k = nr.pbch_dmrs_positions(pci)
    ld, kd = nr.pbch_data_positions(pci)
    return l, k, ld, kd


def pbch_llr(Y, pci, ibar):
    """Y (C, 4, 240) SSB REs (symbols 0..3, SSB subcarriers 0..239), pci / ibar (C,) host ints -> ((C, 864) float32
    LLRs, positive = 0, before the TS 38.211 7.3.3.1 descrambling (`descramble_llr`), (C,) noise variance).

    Channel: least squares at the 144 PBCH DM-RS REs (60 on symbol 1, 24 on symbol 2, 60 on symbol 3). The gNB
    restarts the carrier phase of every OFDM symbol (TS 38.211 5.4: upconversion with the phase of the symbol start),
    so the symbols are not phase-coherent: the common phase of symbol 3 (and of symbol 2, from its 24 DM-RS) relative
    to symbol 1 is measured and removed, the two full DM-RS symbols are averaged, the phase ramp of the dominant delay
    is removed before linear interpolation over the 4-subcarrier pilot grid and restored after, and each symbol gets
    the interpolated channel times its own common phase. MRC detection; noise variance from the pilot residuals."""
    xp = xp_of(Y)
    C = Y.shape[0]
    pci = np.asarray(pci, dtype=np.int64)
    ibar = np.asarray(ibar, dtype=np.int64)
    l, k, ld, kd = _dmrs_layout(pci)                                              # (C, 144) l-major: 60 / 24 / 60
    ref = nr.pbch_dmrs(pci, ibar, xp=xp)                                          # (C, 144)
    rows = xp.arange(C)[:, None]
    kx = xp.asarray(k)
    h = Y[rows, xp.asarray(l), kx] * xp.conj(ref)                                 # LS at the pilots
    h1, h2, h3 = h[:, :60], h[:, 60:84], h[:, 84:]
    k2 = kx[:, 60:84]
    p31 = xp.exp(-1j * xp.angle((h3 * xp.conj(h1)).sum(axis=1)))                  # symbol 3 relative to symbol 1
    hp = 0.5 * (h1 + h3 * p31[:, None])                                           # (C, 60) at k = v + 4 m
    v = xp.asarray(pci % 4)
    # dominant delay from the phase between neighbouring pilots (4 subcarriers apart)
    ph = xp.angle((hp[:, 1:] * xp.conj(hp[:, :-1])).sum(axis=1))                   # radians per 4 subcarriers
    kk = xp.arange(240, dtype=xp.float32)
    kp = v[:, None].astype(xp.float32) + 4 * xp.arange(60, dtype=xp.float32)[None, :]
    hp0 = hp * xp.exp(-1j * ph[:, None] * kp / 4).astype(xp.complex64)
    pos = xp.clip((kk[None, :] - kp[:, :1]) / 4.0, 0, 59)
    i0 = xp.clip(xp.floor(pos).astype(xp.int64), 0, 58)
    fr = (pos - i0).astype(xp.float32)
    H0 = xp.take_along_axis(hp0, i0, axis=1) * (1 - fr) + xp.take_along_axis(hp0, i0 + 1, axis=1) * fr
    H = (H0 * xp.exp(1j * ph[:, None] * kk[None, :] / 4)).astype(xp.complex64)  # (C, 240), symbol-1 phase
    H2k = xp.take_along_axis(H, k2, axis=1)
    p21 = xp.exp(-1j * xp.angle((h2 * xp.conj(H2k)).sum(axis=1)))                 # symbol 2 relative to symbol 1
    rot = xp.stack([xp.ones(C, dtype=xp.complex64), xp.ones(C, dtype=xp.complex64), xp.conj(p21), xp.conj(p31)], axis=1)
    H1k = xp.take_along_axis(H, kx[:, :60], axis=1)
    res = xp.concatenate([h1 - H1k, h2 * p21[:, None] - H2k, h3 * p31[:, None] - H1k], axis=1)
    nv = xp.maximum((res.real ** 2 + res.imag ** 2).mean(axis=1), 1e-12)
    ldx, kdx = xp.asarray(ld), xp.asarray(kd)
    Yx = Y[rows, ldx, kdx]                                                        # (C, 432)
    Hx = xp.take_along_axis(H, kdx, axis=1) * xp.take_along_axis(rot, ldx, axis=1)
    z = Yx * xp.conj(Hx) * (2.0 * math.sqrt(2.0) / nv)[:, None]
    llr = xp.empty((C, PBCH_E), dtype=xp.float32)
    llr[:, 0::2] = z.real
    llr[:, 1::2] = z.imag
    return llr, nv


@lru_cache(maxsize=8192)
def _bit_scrambling(pci: int, v: int) -> np.ndarray:
    s = (1.0 - 2.0 * np.asarray(gold_c(int(pci), PBCH_E, offset=PBCH_E * int(v))).astype(np.float32))
    s.setflags(write=False)
    return s


@lru_cache(maxsize=4096)
def _payload_scrambling(pci: int) -> np.ndarray:
    c = np.asarray(gold_c(int(pci), 4 * PAYLOAD_M + 32))
    c.setflags(write=False)
    return c


def descramble_llr(llr, pci, ssb_lsb):
    """TS 38.211 7.3.3.1: flip the LLR sign where c(i + v 864) = 1, c_init = PCI, v = the SSB index LSBs."""
    xp = xp_of(llr)
    pci = np.asarray(pci, dtype=np.int64)
    v = np.asarray(ssb_lsb, dtype=np.int64)
    if not len(pci):
        return llr
    s = xp.asarray(np.stack([_bit_scrambling(int(p), int(o)) for p, o in zip(pci, v)]))
    return llr * s


# ------------------------------------------------------------------------------------------ decode and payload
def polar_decode_batch(llr) -> PolarDecoded:
    """decode_pbch on the array's backend when the batch is large, else on the host (fixed GPU launch cost)."""
    xp = xp_of(llr)
    if xp is not np and llr.shape[0] < POLAR_GPU_MIN:
        r = decode_pbch(to_host(llr).astype(np.float32), L=POLAR_L)
        return PolarDecoded(np.asarray(r.bits), np.asarray(r.ok), np.asarray(r.metric))
    r = decode_pbch(llr.astype(xp.float32), L=POLAR_L)
    return PolarDecoded(to_host(r.bits), to_host(r.ok), to_host(r.metric))


def payload_descramble(ap: np.ndarray, pci: int) -> np.ndarray:
    """TS 38.212 7.1.2 inverse on the host: a (32,) from the decoded a' (32,), reading v from the unscrambled 3rd / 2nd
    SFN LSBs first."""
    v = 2 * int(ap[UNSCRAMBLED[0]]) + int(ap[UNSCRAMBLED[1]])
    c = _payload_scrambling(int(pci))
    s = np.zeros(32, dtype=np.uint8)
    j = 0
    for i in range(32):
        if i in UNSCRAMBLED:
            continue
        s[i] = c[j + v * PAYLOAD_M]
        j += 1
    return ap ^ s


def payload_abar(ap: np.ndarray, pci: int) -> np.ndarray:
    """The 32 payload bits in generation order (abar_0..abar_31) from a decoded, still scrambled a'."""
    a = payload_descramble(np.asarray(ap, dtype=np.uint8), pci)
    return np.asarray(pbch_payload_deinterleave(a[None, :], abar_order=True))[0]


def _u(bits, i, n) -> int:
    v = 0
    for b in bits[i: i + n]:
        v = (v << 1) | int(b)
    return v


def mib_fields(abar: np.ndarray, l_max: int) -> dict:
    """The MIB (TS 38.331) and the PBCH timing bits from abar_0..abar_31."""
    sfn = (_u(abar, 1, 6) << 4) | _u(abar, 24, 4)
    k_lsb = _u(abar, 8, 4)
    k_ssb = k_lsb | (int(abar[29]) << 4) if l_max in (4, 8) else k_lsb
    pdcch = _u(abar, 13, 8)
    return {"message_choice": int(abar[0]), "sfn": sfn, "scs_common": int(abar[7]),
            "scs_common_khz": (15, 30)[int(abar[7])], "k_ssb": k_ssb, "dmrs_type_a_position": 2 + int(abar[12]),
            "pdcch_config_sib1": pdcch, "coreset0_index": pdcch >> 4, "search_space0_index": pdcch & 15,
            "cell_barred": int(abar[21]) == 0, "intra_freq_reselection": ("allowed", "notAllowed")[int(abar[22])],
            "spare": int(abar[23]), "half_frame": int(abar[28]), "sib1_coreset0": k_ssb <= 23,
            "pdcch_repetition_bit": int(abar[31]), "reserved_bit": int(abar[30]),
            "mib_hex": f"{_u(abar, 0, 24):06X}"}


def content_key(m: dict) -> tuple:
    """The MIB fields that stay constant from frame to frame (everything but the SFN and the half-frame bit)."""
    return (m["message_choice"], m["scs_common"], m["k_ssb"], m["dmrs_type_a_position"], m["pdcch_config_sib1"],
            m["cell_barred"], m["intra_freq_reselection"], m["spare"])


__all__ = ["PBCH_E", "POLAR_L", "POLAR_GPU_MIN", "pbch_llr", "descramble_llr", "polar_decode_batch", "payload_descramble",
           "payload_abar", "mib_fields", "content_key", "UNSCRAMBLED"]
