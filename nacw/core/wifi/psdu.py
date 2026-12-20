"""DATA field decoding of the PPDUs the front end found (nacw.core.wifi.ppdu): non-HT (all eight rates) and HT
single-stream BCC (MCS 0-7, 20 MHz, long or short GI, no STBC), batched over the PPDUs of one rate / MCS, to the
PSDU octets and the FCS of every MPDU in it (one MPDU, or the subframes of an A-MPDU).

    res = decode(fe, idx)          # idx: host indices into the front end's PPDUs (non-HT or HT_MF ones)
    for r in res: r.fcs_ok, r.mpdus (FCS-checked MPDU octets), r.n_fcs_tried, r.psdu_len

Chain per group (one rate / MCS / GI): cut a segment from the L-LTF to the last DATA symbol, channel from the two
long symbols (non-HT) or from the HT-LTF (HT: its own spatial mapping and cyclic shifts), equalise, common phase
and timing slope per symbol from the pilots (polarity p_{n+1} non-HT, p_{n+3} HT), soft demap with the per-tone
noise variance, deinterleave, depuncture, Viterbi traced back from state 0 after the six tail bits
(16 + 8 LENGTH + 6), descramble from the first 7 SERVICE bits, octets LSB first. Only packed octets move to the
host. A-MPDU (HT-SIG Aggregation = 1): subframes are walked from offset 0 (delimiter: MPDU length in bits 4-15,
signature 0x4E; on a bad delimiter the walk advances 4 octets, as receivers do), and every MPDU taken is checked
by its FCS; each FCS check counts as one try. Constant octet strings never count (the all-zero guard).

Sources: 802.11-2020 17.3.5 (non-HT DATA), 19.3.11 (HT DATA), 9.7 (A-MPDU); the coding chain of
nacw.core.fec.convcode; HT-LTF values in nacw.core.wifi.tx. The delimiter layout and its CRC-8 are not used as a
check (the catalog marks them unverified): only the MPDU FCS decides.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from ..backend import to_host, xp_of
from ..dsp import ofdm_rx as orx
from ..dsp import qam
from ..fec import convcode as cc
from ..fec.viterbi_batch import viterbi_batch
from ..seq import wifi as wseq
from . import detect, lsig, mac
from . import tx as _tx
from .ppdu import COL_PILOT, FS, NFFT, USED52, USED56

SCHEME = {1: "bpsk", 2: "qpsk", 4: "16qam", 6: "64qam"}
BACKOFF = 4
_C52 = {int(k): i for i, k in enumerate(USED52)}
COL52_PILOT = np.array([_C52[int(k)] for k in wseq.PILOT_BINS])
COL52_D48 = np.array([_C52[int(k)] for k in wseq.DATA_BINS])
_C56 = {int(k): i for i, k in enumerate(USED56)}
COL56_D52 = np.array([_C56[int(k)] for k in range(-28, 29) if k not in (0, -21, -7, 7, 21)])
HT_LTF56 = np.array([v for k, v in zip(range(-28, 29), _tx.ht_ltf_values()) if k != 0], dtype=np.float32)


@dataclass
class PsduResult:
    index: int                        # PPDU index in the front end
    kind: str                         # "non_ht" / "ht"
    rate: str                         # "6 Mbps" / "MCS 3"
    psdu_len: int
    psdu: bytes = b""                 # in-process only (never reported): the decoded PSDU
    fcs_ok: bool = False              # at least one MPDU passed its FCS
    mpdus: list = field(default_factory=list)      # MPDU octets (with FCS) that passed
    n_fcs_tried: int = 0
    evm_db: float = float("nan")
    t_s: float = 0.0


def _bytes_lsb(bits: np.ndarray) -> bytes:
    return np.packbits(bits.astype(np.uint8), bitorder="little").tobytes()


def _constant(b: bytes) -> bool:
    return len(b) == 0 or len(set(b)) == 1


def ampdu_walk(psdu: bytes, max_subframes: int = 64):
    """MPDUs of an HT A-MPDU by its delimiters: [(mpdu octets, fcs ok)], one entry per FCS check."""
    out = []
    off = 0
    n = len(psdu)
    while off + 4 <= n and len(out) < max_subframes:
        d01 = psdu[off] | (psdu[off + 1] << 8)
        ln = (d01 >> 4) & 0xFFF
        if psdu[off + 3] != 0x4E or ln < 14 or off + 4 + ln > n:
            off += 4
            continue
        m = psdu[off + 4: off + 4 + ln]
        out.append((m, (not _constant(m)) and mac.fcs_ok(m)))
        off += 4 + ln
        off += (-off) % 4
    return out


def _group_decode(fe, idx: np.ndarray, kind: str, rate_key, n_sym: np.ndarray, length: np.ndarray, cp: int,
                  head: bool = False):
    """Decode one group of PPDUs (same kind / rate / GI). Returns (list of psdu bytes, evm dB per PPDU). With
    `head`, `length` is the number of leading octets wanted and the Viterbi ends free (no tail is reached)."""
    xp = fe.xp
    B = len(idx)
    sel = xp.asarray(idx)
    if kind == "non_ht":
        nb, num, den = lsig.RATE_MODULATION[int(rate_key)]
        n_sd, n_dbps, pre = 48, lsig.n_dbps_of(int(rate_key)), 160 + 80
        pol0 = 1
    else:
        nb, num, den = _tx.HT_MOD[int(rate_key)]
        n_sd, n_dbps, pre = 52, _tx.ht_n_dbps(int(rate_key)), 160 + 80 + 160 + 80 + 80
        pol0 = 3
    n_cbps = n_sd * nb
    S = int(n_sym.max())
    seg_len = pre + S * (NFFT + cp) + 64
    rows = fe.row[sel]
    start = fe.ltf_start[sel] - 16
    from .ppdu import _gather_rows
    seg, ok = _gather_rows(fe.x20, rows, start, seg_len)
    cfo = fe.cfo_hz[sel]
    g_ltf, _ = orx.extract_symbols(seg, 16, 2, NFFT, (32, 0), cfo_hz=cfo, fs=FS, backoff=BACKOFF, used_bins=USED52)
    known = wseq.lltf_freq(xp=xp)[xp.asarray(USED52 % NFFT)]
    H52, nv = orx.channel_from_training(g_ltf, known)
    nv = xp.maximum(nv, 1e-12)
    d0 = 16 + pre
    if kind == "non_ht":
        H = H52
        bins = USED52
        pc = COL52_PILOT
        dc = COL52_D48
    else:
        g_ht, _ = orx.extract_symbols(seg, 16 + 160 + 80 + 160 + 80, 1, NFFT, 16, cfo_hz=cfo, fs=FS, backoff=BACKOFF,
                                      used_bins=USED56)
        H = (g_ht[:, 0] / xp.asarray(HT_LTF56)[None, :]).astype(xp.complex64)
        bins = USED56
        pc = np.array([_C56[int(k)] for k in wseq.PILOT_BINS])
        dc = COL56_D52
    g, valid = orx.extract_symbols(seg, d0, S, NFFT, cp, cfo_hz=cfo, fs=FS, backoff=min(BACKOFF, cp // 2),
                                   used_bins=bins)
    xe, nvar = orx.equalize(g, H, noise_var=nv)
    pil = wseq.pilots(S, first=pol0, xp=xp)
    xe, _, _ = orx.track_common_phase(xe, pc, pil, weights=xp.abs(H) ** 2, grid_bins=bins, slope=True)
    nvar = xp.ascontiguousarray(nvar)
    dcx = xp.asarray(dc)
    y = xe[:, :, dcx]
    nvy = nvar[:, :, dcx]
    # EVM of the pilots after tracking (a quality measurement)
    pv = xe[:, :, xp.asarray(pc)] - pil[None]
    evm = 10 * xp.log10(xp.maximum((xp.abs(pv) ** 2).mean(axis=(1, 2)), 1e-9))
    llr = qam.demap_soft(y, SCHEME[nb], "ieee80211", noise_var=nvy).reshape(B, S, n_cbps)
    symmask = xp.arange(S)[None, :] < xp.asarray(n_sym)[:, None]
    llr = xp.where(symmask[:, :, None] & valid[:, :, None], llr, 0).reshape(B, S * n_cbps)
    if kind == "non_ht":
        half = cc.wifi_coded_llr(llr, n_cbps, nb, f"{num}/{den}")
    else:
        half = cc.depuncture(cc.ht_deinterleave(llr, nb, 1), f"{num}/{den}")
    T = S * n_dbps
    if head:
        bits, _, _ = viterbi_batch(half, T)
    else:
        t_end = xp.asarray(16 + 8 * length.astype(np.int64) + 6)
        bits, _, _ = viterbi_batch(half, T, end=t_end)
    desc, _ = wseq.descramble_ofdm(bits)
    desc = np.asarray(to_host(desc))
    out = []
    for i in range(B):
        L = int(length[i])
        out.append(_bytes_lsb(desc[i, 16: 16 + 8 * L]))
    return out, np.asarray(to_host(evm))


def decode(fe, idx, max_octets: int = 2400, ht_aggregation=None) -> list:
    """Decode the DATA field of the PPDUs `idx` (host ints; non-HT or HT_MF single-stream BCC ones). PPDUs whose
    PSDU exceeds `max_octets` or whose format is not decodable here are skipped. Returns [PsduResult]."""
    idx = np.asarray(idx, dtype=np.int64)
    if idx.size == 0 or fe.n == 0:
        return []
    fmt = fe.host("fmt")[idx]
    rate = np.asarray(to_host(fe.lsig["rate_mbps"]))[idx]
    L_lsig = np.asarray(to_host(fe.lsig["length"]))[idx]
    ht = {k: np.asarray(to_host(fe.ht[k]))[idx] for k in ("mcs", "length", "stbc", "ldpc", "short_gi", "ness",
                                                           "cbw40", "aggregation", "ok")}
    t0 = np.asarray(to_host(fe.stf_start))[idx] / FS
    groups = {}
    for j, i in enumerate(idx):
        if fmt[j] == detect.NON_HT:
            L = int(L_lsig[j])
            if L < 14 or L > max_octets:
                continue
            key = ("non_ht", int(rate[j]), 16)
            nsym = int(math.ceil((16 + 8 * L + 6) / lsig.n_dbps_of(int(rate[j]))))
        elif fmt[j] == detect.HT_MF and ht["ok"][j]:
            m = int(ht["mcs"][j])
            L = int(ht["length"][j])
            if m > 7 or ht["stbc"][j] or ht["ldpc"][j] or ht["ness"][j] or ht["cbw40"][j] or L < 14 or L > max_octets:
                continue
            key = ("ht", m, 8 if ht["short_gi"][j] else 16)
            nsym = int(math.ceil((16 + 8 * L + 6) / _tx.ht_n_dbps(m)))
        else:
            continue
        groups.setdefault(key, []).append((j, int(i), nsym, L))
    results = []
    for (kind, rk, cp), members in sorted(groups.items()):
        members.sort(key=lambda m: m[2])
        # chunks of at most ~4000 symbols in total so the segment arrays stay small
        chunk, tot = [], 0
        chunks = []
        for m in members:
            if chunk and tot + m[2] > 4000:
                chunks.append(chunk)
                chunk, tot = [], 0
            chunk.append(m)
            tot += m[2]
        if chunk:
            chunks.append(chunk)
        for ch in chunks:
            ii = np.array([m[1] for m in ch], dtype=np.int64)
            psdus, evm = _group_decode(fe, ii, kind, rk, np.array([m[2] for m in ch]), np.array([m[3] for m in ch]), cp)
            for (j, i, nsym, L), p, e in zip(ch, psdus, evm):
                r = PsduResult(int(i), kind, f"{rk} Mbps" if kind == "non_ht" else f"MCS {rk}", L, p,
                               evm_db=float(e), t_s=float(t0[j]))
                if kind == "ht" and ht["aggregation"][j]:
                    subs = ampdu_walk(p)
                    r.n_fcs_tried = len(subs)
                    r.mpdus = [m for m, okm in subs if okm]
                else:
                    r.n_fcs_tried = 1
                    if not _constant(p) and mac.fcs_ok(p):
                        r.mpdus = [p]
                r.fcs_ok = bool(r.mpdus)
                results.append(r)
    results.sort(key=lambda r: r.t_s)
    return results


def decode_heads(fe, idx, n_octets: int = 32) -> dict:
    """The first `n_octets` of the PSDU of non-HT PPDUs `idx` (host ints), without decoding the rest: the DATA
    symbols covering SERVICE + n_octets + 48 bits of Viterbi look-ahead, free end. Returns {ppdu index: octets}
    (fewer octets when the PSDU is shorter). For the known-structure tests of NAN / AWDL (MAC header fields)."""
    idx = np.asarray(idx, dtype=np.int64)
    if idx.size == 0 or fe.n == 0:
        return {}
    fmt = fe.host("fmt")[idx]
    rate = np.asarray(to_host(fe.lsig["rate_mbps"]))[idx]
    L_lsig = np.asarray(to_host(fe.lsig["length"]))[idx]
    groups = {}
    for j, i in enumerate(idx):
        if fmt[j] != detect.NON_HT or L_lsig[j] < 14:
            continue
        nd = lsig.n_dbps_of(int(rate[j]))
        want = min(int(n_octets), int(L_lsig[j]))
        n_full = int(math.ceil((16 + 8 * int(L_lsig[j]) + 6) / nd))
        n_head = min(n_full, int(math.ceil((16 + 8 * want + 48) / nd)))
        groups.setdefault(int(rate[j]), []).append((int(i), n_head, want))
    out = {}
    for r, members in groups.items():
        ii = np.array([m[0] for m in members], dtype=np.int64)
        psdus, _ = _group_decode(fe, ii, "non_ht", r, np.array([m[1] for m in members]),
                                 np.array([m[2] for m in members]), 16, head=True)
        for (i, _, want), p in zip(members, psdus):
            out[i] = p[:want]
    return out


__all__ = ["PsduResult", "decode", "decode_heads", "ampdu_walk", "HT_LTF56"]
