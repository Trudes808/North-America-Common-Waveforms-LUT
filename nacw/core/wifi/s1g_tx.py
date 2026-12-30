"""A reference S1G (IEEE 802.11ah) transmitter for the test transmitter: complete PPDUs of one user and one stream, BCC, in the three formats, at 1, 2 and 4 MHz.

    x = ppdu(psdu, mcs=2, mhz=2, fmt="S1G_SHORT", fs=4e6)              # a PSDU of up to 511 octets
    x = ppdu(tx.ampdu(mpdus), mcs=4, mhz=4, fmt="S1G_LONG", aggregation=True, travelling=True)
    x = ppdu(None, mhz=1, fmt="S1G_1M", ndp=True)                       # an NDP: a preamble alone

Written from the standard's order of operations (sources: nacw.core.wifi.s1g), one DFT a symbol at any rate that holds the channel; the receiver shares the tables of tones, not the chain. Every field has
unit mean power (the STF 3 dB more in front of MCS 10).
"""
from __future__ import annotations

import math

import numpy as np

from ..dsp import qam
from ..fec import convcode as cc
from ..seq import wifi as wseq
from . import s1g, tx

STF26 = {-12: 0.5, -8: -1, -4: 1, 4: -1, 8: -1, 12: -0.5}


def _symbol(vals: dict, nfft: int, cp: int, stf: bool = False) -> np.ndarray:
    X = np.zeros(nfft, dtype=np.complex128)
    for k, v in vals.items():
        X[k % nfft] = v
    x = np.fft.ifft(X) * nfft / math.sqrt(sum(abs(v) ** 2 for v in vals.values()) if stf else sum(v != 0 for v in vals.values()))
    return np.concatenate([x[nfft - cp:], x])


def sig_bits(fmt: str, **f) -> np.ndarray:
    """The SIG field with its CRC-4 (by the shift register of figure 24-29) and tail; fields as in s1g.SIG_SPEC."""
    n = 36 if fmt == s1g.ONE else 48
    b = np.zeros(n, dtype=np.uint8)
    f = {**({"fixed": 1} if fmt != s1g.LONG else {}), **({} if f.get("ldpc") else {"ldpc_extra": 1}), **f}
    for name, at, width in s1g.SIG_SPEC[fmt]:
        for i in range(width):
            b[at + i] = int(f.get(name, 0)) >> i & 1
    if fmt != s1g.ONE:
        for i in range(9):                                             # the partial identifier: any value
            b[7 + i] = int(f.get("ident", 0)) >> i & 1
    if fmt == s1g.LONG:
        b[36] = 1
    m, r = n - 10, 0xF
    for v in b[:m]:
        fb = int(v) ^ r >> 3
        r = (r << 1 & 0xF) ^ (0x3 if fb else 0)
    b[m: m + 4] = [(r ^ 0xF) >> (3 - i) & 1 for i in range(4)]
    return b


def _pilots(mhz: int, n: int, pol: int, travelling: bool) -> dict:
    base = {1: (1, -1), 2: (1, 1, 1, -1), 4: (1, 1, 1, -1, -1, 1)}[mhz]
    w = s1g.WIDTHS[mhz]
    at = w.travel[:, n % w.travel.shape[1]] if travelling else w.pilots
    return {int(k): (1.5 if travelling else 1.0) * base[(i + n) % len(base)] * float(wseq.PILOT_POLARITY[(n + pol) % 127]) for i, k in enumerate(at)}


def _data(psdu: bytes, mcs: int, mhz: int, n_sym: int, seed: int, travelling: bool, turn: dict) -> list[dict]:
    w, nd = s1g.WIDTHS[mhz], s1g.n_dbps(mcs, mhz)
    bits = np.zeros(n_sym * nd, dtype=np.uint8)
    pb = tx.bytes_to_bits(psdu)
    bits[8: 8 + len(pb)] = pb
    bits ^= np.asarray(wseq.scrambler_sequence(seed, len(bits)))
    bits[-6:] = 0
    c = cc.bcc_encode(bits)
    nb, num, den = s1g.MOD[mcs]
    c = s1g.repeat_bits(c) if mcs == 10 else cc.puncture(c, f"{num}/{den}")
    n_cbps = w.n_data * nb
    c = cc.ht_interleave(c[None], nb, 1, n_col=w.n_col, n_row=n_cbps // w.n_col, n_rot=w.n_rot)[0].reshape(n_sym, n_cbps)
    out = []
    for n in range(n_sym):
        pil = _pilots(mhz, n, w.pol, travelling)
        d = qam.map_bits(c[n], tx.SCHEME[nb], "ieee80211")
        free = [int(k) for k in w.bins if int(k) not in pil]
        out.append({k: v * turn.get(k >= 0, 1) for k, v in {**dict(zip(free, d)), **pil}.items()})
    return out


def psdu_octets(mcs: int, mhz: int, n_sym: int) -> int:
    return (n_sym * s1g.n_dbps(mcs, mhz) - 14) // 8


def ppdu(psdu: bytes | None, mcs: int = 0, mhz: int = 2, fmt: str = s1g.SHORT, fs: float | None = None, aggregation: bool = False, travelling: bool = False, short_gi: bool = False, ndp: bool = False,
         seed: int = 0x5D, ident: int = 0, uplink: int = 0, response: int = 0, pad: bytes = b"\x00\x00\x00\x4e") -> np.ndarray:
    fs = float(fs or max(mhz, 2) * 1e6)
    nfft = int(round(fs / s1g.SCS))
    cp = nfft // 4
    turn = {True: 1j, False: 1} if mhz == 4 else {}                    # 24-6: the upper half of a 4 MHz PPDU is turned by a quarter
    n_sym = 0
    if not ndp:
        nd = s1g.n_dbps(mcs, mhz)
        n_sym = math.ceil((8 * len(psdu) + 14) / nd)
        if aggregation:                                                # the MAC fills the PSDU: delimiters of length 0, then octets
            room = psdu_octets(mcs, mhz, n_sym)
            psdu = psdu + b"\0" * min(-len(psdu) % 4, room - len(psdu))
            psdu = (psdu + pad * ((room - len(psdu)) // 4)).ljust(room, b"\0")
    f = dict(short_gi=short_gi, mcs=mcs, aggregation=aggregation, length=0 if ndp else n_sym if aggregation else len(psdu), response=response, travelling=travelling, ident=ident, uplink=uplink, ndp=ndp)
    if fmt == s1g.ONE:
        f.pop("ident"), f.pop("uplink")
        b = sig_bits(fmt, **f)
        c = s1g.repeat_bits(cc.bcc_encode(b))
        c = cc.ht_interleave(c[None], 1, 1, n_col=8, n_row=3, n_rot=2)[0].reshape(6, 24)
        free = [int(k) for k in s1g.WIDTHS[1].bins if abs(k) != 7]
        ltf = dict(zip(range(-13, 14), s1g.LTF26))
        lts = _symbol(ltf, nfft, 0)
        parts = [np.tile(_symbol(STF26, nfft, 0, True), 5) * (math.sqrt(2) if mcs == 10 and not ndp else 1), lts[-2 * cp:], lts, lts, _symbol(ltf, nfft, cp), _symbol(ltf, nfft, cp)]
        parts += [_symbol({**dict(zip(free, 2.0 * c[n] - 1)), **_pilots(1, n, 0, False)}, nfft, cp) for n in range(6)]
    else:
        f["bw"] = {2: 0, 4: 1}[mhz]
        b = sig_bits(fmt, **f)
        c = 2.0 * cc.encode_sig2_bits(b[None])[0].reshape(2, 48) - 1
        halves = {0: 1} if mhz == 2 else {-32: 1, 32: 1j}
        over = lambda v: {k + h: a * g for h, g in halves.items() for k, a in v.items()}  # noqa: E731
        w = s1g.WIDTHS[mhz]
        ltf = {int(k): complex(w.ltf[k + w.edge]) * turn.get(k >= 0, 1) for k in w.bins}
        stf = over({k: v for k, v in wseq.LSTF_C.items()})
        lts = _symbol(ltf, nfft, 0)
        parts = [np.tile(_symbol(stf, nfft, 0, True), 3)[: 2 * (nfft + cp)], lts[-2 * cp:], lts, lts]
        for n in range(2):
            q = 1j if n == 0 or fmt == s1g.SHORT else 1
            pil = dict(zip((-21, -7, 7, 21), (float(v) for v in wseq.pilots(2)[n])))
            parts.append(_symbol(over({**dict(zip((int(k) for k in wseq.DATA_BINS), q * c[n])), **pil}), nfft, cp))
        if fmt == s1g.LONG:
            parts += [np.tile(_symbol(stf, nfft, 0, True), 2)[: nfft + cp], _symbol(ltf, nfft, cp), _symbol(ltf, nfft, cp)]
    if not ndp:
        parts += [_symbol(v, nfft, cp // 2 if short_gi and n else cp) for n, v in enumerate(_data(psdu, mcs, mhz, n_sym, seed, travelling, turn))]
    return np.concatenate(parts).astype(np.complex64)


__all__ = ["ppdu", "sig_bits", "psdu_octets"]
