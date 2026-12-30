"""Bluetooth BR/EDR (Classic) on one hop channel: LAP confirmation, header, UAP and clock recovery, payload CRC-16, FHS,
EDR detection.

It takes the access codes the verifier found (stage2_verify/waveforms/bluetooth_classic.py: front end, sync-word
syndrome search) and, without searching again:

  1. groups them by LAP and keeps the distinct packets (s2.distinct_packets: headers that differ as their rate-1/3
     code reads them; a packet sent again is one chance, not two, whether or not noise flipped a bit of the copy). The sync words of k distinct packets carrying one LAP are the first check: each is a
     codeword with 40 check bits (+ 4 per exact preamble / trailer, net of the error tier), and every packet after the
     first repeats the same 24-bit LAP: sync bits = sum_i (-log2 p_i) + 24 (k - 1) - log2 C(N, k), N the windows
     searched (the verifier's bound, in bits).
  2. reads the 18-bit header of every packet (majority of the three copies), and for each of the 64 whitening seeds
     CLK6-1 inverts the HEC to the UAP it implies (a 2^18 table: the HEC register is linear, so (bits, HEC) gives one
     UAP). Packets of one piconet share the master clock: packet j at s_j slots after the first was whitened with
     CLK6-1 + s_j, so the right first clock makes every header imply the same UAP. m agreeing packets out of k give
     8 (m - 1) - 6 - log2 C(k, m) bits (64 clocks tried; libbtbb's UAP-from-HEC, done across packets at once). Equal
     headers at equal clocks (a packet sent again after a multiple of 64 slots) agree by themselves and count once.
  3. with the UAP and the clock: TYPE, LT_ADDR, FLOW / ARQN / SEQN of every agreeing header, and the CRC-16
     (initialised with the UAP) of every DM1 / DH1 / DM3 / DH3 / DM5 / DH5 / FHS payload, 16 bits each, net of the
     packets tried; an FHS gives the whole BD_ADDR (LAP, UAP, NAP) and the class of device.
  4. CLK6: c0 and c0 + 32 explain the headers equally (step 2), with two UAPs; a payload CRC that passes under one
     settles it, else the packet structure does: a burst too short for a payload must be NULL / POLL, one longer than
     a slot a multi-slot type, one with a DPSK tail an EDR type (the two readings differ by TYPE XOR 2: NULL / POLL
     against FHS / DM1). Unsettled, both UAPs are reported ("D5|03") and no type is read.
  5. EDR: after the GFSK header and the 5 us guard, a differential-PSK segment: its envelope varies (root-raised
     cosine), GFSK's does not. With the header read, the TYPE gives the rate (2-DH1 / 2-DH3 / 2-DH5 / 2-EVx: 2 Mbit/s;
     3-DHx / 3-EVx: 3 Mbit/s); without it, the packet counts as EDR of unknown rate.

ok = some LAP is on >= 2 distinct packets. integrity_bits = the best LAP's sync + HEC + CRC bits, each net of its
own search. Encryption is not signalled in the baseband (LMP switches E0 / AES-CCM on): `not read`; the payload is
not kept (identify, do not intercept), so payload = unknown.
Sources: Core 6.0 Vol 2 Part B 6.4 (header), 7.1-7.2 (HEC, CRC, whitening), 7.5 (FEC), 6.5 (packet types, FHS), 6.6-6.7
(payload header, EDR); libbtbb lib/src/bluetooth_packet.c and bluetooth_piconet.c (UAP from HEC, conventions).
"""
from __future__ import annotations

import math
import time
from functools import lru_cache

import numpy as np

from ...core.backend import to_host, xp_of
from ...core.fec.gf2 import crc_ragged, crc_value
from ...core.types import DemodResult, Event, Payload
from ...stage2_verify.waveforms import bluetooth_classic as s2
from ..base import CONFIRM_BITS, Demodulator, integrity_bits, joint_from, usable_handoff

WAVEFORM_ID = s2.WAVEFORM_ID
SPS = s2.BT_SPS
FS = s2.BT_FS
TYPE_NAMES = ("NULL", "POLL", "FHS", "DM1", "DH1/2-DH1", "HV1", "HV2/2-EV3", "HV3/EV3/3-EV3", "DV/3-DH1", "AUX1",
              "DM3/2-DH3", "DH3/3-DH3", "EV4/2-EV5", "EV5/3-EV5", "DM5/2-DH5", "DH5/3-DH5")
# ACL payloads with a CRC: (payload-header bytes, FEC 2/3, max body bytes)
ACL = {3: (1, True, 17), 4: (1, False, 27), 10: (2, True, 121), 11: (2, False, 183), 14: (2, True, 224), 15: (2, False, 339)}
EDR_TYPES = {4, 6, 7, 8, 10, 11, 12, 13, 14, 15}
EDR_RATE = {4: 2, 6: 2, 10: 2, 12: 2, 14: 2, 8: 3, 7: 3, 11: 3, 13: 3, 15: 3}     # 2-DH1, 2-EV3, ... / 3-DH1, 3-EV3, ...
MULTI_SLOT = {10, 11, 12, 13, 14, 15}
HEADER_ONLY_US = 140.0                 # access code + header = 126 us: a burst this short has no payload (NULL / POLL)
ONE_SLOT_MAX_US = 380.0                # the longest 1-slot packet is 366 us
EDR_WINDOW_US = (132.0, 172.0)         # after the 5 us guard: 40 DPSK symbols
HDR_START = 68                         # sync word 64 + trailer 4: the header's first bit after the sync word's first
PAY_START = HDR_START + s2.HDR_BITS    # 122
MAX_PAYLOAD_BITS = 2745 - 126          # DH5 / 5 slots
UAP_MIN_BITS = 12.0                    # report a UAP only when its HEC agreement is worth this many bits net
MAX_K = 16


# ------------------------------------------------------------------------------------------ header and payload codes
def whitening(c6: int, n: int) -> np.ndarray:
    """x^7 + x^4 + 1 seeded with CLK6-1 = c6 (positions 0..5) and a 1 (position 6), output from position 6, as a
    127-periodic sequence (integer register; the synth uses the spec's bit list)."""
    return _white127(int(c6) & 0x3F)[np.arange(int(n)) % 127]


@lru_cache(maxsize=64)
def _white127(c6: int) -> np.ndarray:
    r = c6 | 0x40
    out = np.zeros(127, dtype=np.uint8)
    for i in range(127):
        o = (r >> 6) & 1
        out[i] = o
        r = ((r << 1) & 0x7F) | o
        if o:
            r ^= 0x10
    out.setflags(write=False)
    return out


def hec_int(data10: np.ndarray, uap: int) -> np.ndarray:
    """HEC of 10-bit header values (bit k = k-th header bit on air), vectorised over data10; returns the 8 HEC bits as
    an integer whose bit k is the k-th HEC bit on air."""
    r = np.full(np.shape(data10), int(uap) & 0xFF, dtype=np.int64)
    d = np.asarray(data10, dtype=np.int64)
    for i in range(10):
        fb = ((r >> 7) ^ (d >> i)) & 1
        r = ((r << 1) & 0xFF) ^ (fb * 0xA7)
    out = np.zeros_like(r)
    for k in range(8):
        out |= ((r >> (7 - k)) & 1) << k
    return out


@lru_cache(maxsize=1)
def uap_table() -> np.ndarray:
    """(2^18,) int16: the UAP for which an 18-bit header (bit k = k-th bit on air: 10 header bits then the HEC) has a
    valid HEC. The HEC is affine in (bits, UAP) and invertible in the UAP, so every header has exactly one."""
    t = np.full(1 << 18, -1, dtype=np.int16)
    d = np.arange(1024, dtype=np.int64)
    for u in range(256):
        t[d | (hec_int(d, u) << 10)] = u
    if (t < 0).any():
        raise AssertionError("HEC not invertible in the UAP")
    t.setflags(write=False)
    return t


@lru_cache(maxsize=1)
def _w18() -> np.ndarray:
    """(64,) int64: the first 18 whitening bits of each CLK6-1 as an integer (bit k = k-th bit)."""
    return np.array([int(sum(int(b) << k for k, b in enumerate(whitening(c, 18)))) for c in range(64)], dtype=np.int64)


def majority18(hdr54: int) -> tuple[int, int]:
    """(18-bit header by majority of each triple, number of triples that disagree)."""
    h, bad = 0, 0
    for i in range(18):
        t = (hdr54 >> (3 * i)) & 7
        n1 = bin(t).count("1")
        h |= (1 if n1 >= 2 else 0) << i
        bad += n1 not in (0, 3)
    return h, bad


def majority18_many(hdr54) -> tuple[np.ndarray, np.ndarray]:
    """majority18 of many header regions at once: (18-bit headers, triples that disagree), int64 arrays."""
    h = np.asarray([int(x) for x in hdr54], dtype=np.uint64) if not isinstance(hdr54, np.ndarray) else hdr54.astype(np.uint64)
    out = np.zeros(h.shape, dtype=np.int64)
    bad = np.zeros(h.shape, dtype=np.int64)
    for i in range(18):
        t = ((h >> np.uint64(3 * i)) & np.uint64(7)).astype(np.int64)
        n1 = (t & 1) + ((t >> 1) & 1) + ((t >> 2) & 1)
        out |= (n1 >= 2).astype(np.int64) << i
        bad += (n1 != 0) & (n1 != 3)
    return out, bad


_FEC23_SYN = None


def _fec23_tables():
    """Syndromes of the (15,10) code (generator g = D^5 + D^4 + D^2 + 1, parity sent highest position first) and the
    single-error position each corrects."""
    global _FEC23_SYN
    if _FEC23_SYN is None:
        def par(d):
            r = 0
            for i in range(10):
                fb = ((r >> 4) & 1) ^ ((d >> i) & 1)
                r = (r << 1) & 0x1F
                if fb:
                    r ^= 0x15
            return sum(((r >> (4 - k)) & 1) << k for k in range(5))
        P = np.array([par(1 << i) for i in range(10)], dtype=np.int64)
        syn_pos = {}
        for i in range(10):
            syn_pos[int(P[i])] = i
        for k in range(5):
            syn_pos[1 << k] = 10 + k
        _FEC23_SYN = (P, syn_pos)
    return _FEC23_SYN


def unfec23(bits: np.ndarray, n_data: int) -> tuple[np.ndarray | None, int]:
    """(data bits, corrections) of a FEC 2/3 stream holding n_data data bits, or (None, -1) when a block has a
    syndrome no single error explains."""
    P, syn_pos = _fec23_tables()
    n_blk = -(-n_data // 10)
    if len(bits) < 15 * n_blk:
        return None, -1
    out = np.zeros(10 * n_blk, dtype=np.uint8)
    fixes = 0
    for b in range(n_blk):
        blk = bits[15 * b: 15 * b + 15].astype(np.int64)
        d = int(sum(int(blk[i]) << i for i in range(10)))
        p = int(sum(int(blk[10 + k]) << k for k in range(5)))
        s = p
        for i in range(10):
            if d >> i & 1:
                s ^= int(P[i])
        data = blk[:10].copy()
        if s:
            pos = syn_pos.get(s)
            if pos is None:
                return None, -1
            fixes += 1
            if pos < 10:
                data[pos] ^= 1
        out[10 * b: 10 * b + 10] = data
    return out[:n_data], fixes


def crc16_ok(bits: np.ndarray, uap: int) -> bool:
    """CRC-16 CCITT (D^16 + D^12 + D^5 + 1) with the UAP in the register's low byte, over bits[:-16]; the last 16 bits
    are the CRC, register position 15 first (nacw.core.fec.gf2 model: init = UAP)."""
    if len(bits) <= 16 or not bits[:-16].any() and not bits[-16:].any():
        return False
    v = int(crc_value(bits[None, :-16].astype(np.uint8), 0x1021, 16, init=int(uap) & 0xFF)[0])
    rx = int("".join(str(int(b)) for b in bits[-16:]), 2)
    return v == rx


def lsb(bits, a: int, n: int) -> int:
    return int(sum(int(bits[a + k]) << k for k in range(n)))


# ------------------------------------------------------------------------------------------ per-piconet decoding
def recover_uap(pk: list[dict]) -> dict | None:
    """Clock and UAP shared by the most headers (module docstring, step 2). The whitening register is linear in its
    seed and (c + 32) mod 64 = c XOR 32 for every c, so the first clocks c0 and c0 + 32 always explain the headers
    equally well, with two UAPs that differ by a fixed pattern (CLK6 is not seen in the header): both are returned,
    `uaps` = (UAP at c0, UAP at c0 + 32), for a payload CRC or an FHS to settle."""
    if len(pk) < 2:
        return None
    t0 = pk[0]["sample"]
    s = np.array([int(round((p["sample"] - t0) / FS / s2.SLOT_S)) for p in pk], dtype=np.int64)
    h = np.array([p["h18"] for p in pk], dtype=np.int64)
    tab, w18 = uap_table(), _w18()
    c0 = np.arange(64)[:, None]
    u = tab[h[None, :] ^ w18[(c0 + s[None, :]) % 64]]                          # (64 clocks, k packets)
    first = np.unique(np.stack([h, s % 64]), axis=1, return_index=True)[1]     # equal headers at equal clocks imply one UAP whatever they are: one vote
    best = None
    for c in range(32):
        vals, cnt = np.unique(u[c, first], return_counts=True)
        j = int(np.argmax(cnt))
        if best is None or cnt[j] > best[2]:
            best = (c, int(vals[j]), int(cnt[j]))
    c, uap, m = best
    k = len(first)
    agree = [i for i in range(len(pk)) if u[c, i] == uap]
    uap2 = int(u[c + 32, agree[0]])
    assert all(int(u[c + 32, i]) == uap2 for i in agree)
    bits = 8 * (m - 1) - 5 - math.log2(math.comb(k, m))                       # 32 distinguishable clock pairs
    return {"c0": c, "uaps": (uap, uap2), "m": m, "k": k, "bits": max(0.0, bits), "agree": agree, "slots": s.tolist()}


def choose_hypothesis(hyp: list[dict], n: int) -> tuple[dict | None, str]:
    """The CLK6 hypothesis that payload CRCs or, failing those, the packet structure single out; (None, "") when
    neither does (both UAPs are then reported)."""
    if hyp[0]["ok"] != hyp[1]["ok"]:
        return (hyp[0] if hyp[0]["ok"] > hyp[1]["ok"] else hyp[1]), "payload CRC"
    v0, v1 = hyp[0]["violations"], hyp[1]["violations"]
    lo, hi = min(v0, v1), max(v0, v1)
    if hi - lo >= 2 and lo <= 0.1 * n:
        return (hyp[0] if v0 < v1 else hyp[1]), "packet structure"
    return None, ""


def _edr_stats(y, starts: np.ndarray) -> list[dict]:
    """Envelope variation (std / mean of |y|) in the DPSK window after the header (EDR_WINDOW_US from the packet start)
    and, for reference, over the sync word, for packets whose sync word starts at `starts` (samples at FS). One gather
    on the backend. GFSK has a constant envelope; root-raised-cosine DPSK does not (synthetic: CV 0.05 against 0.53-0.57).
    (decode_classic_rows computes every row's at once: _edr_rows.)"""
    out = to_host(_edr_dev(y, np.asarray(starts)))
    return [{"cv_pay": float(out[0, i]), "cv_hdr": float(out[1, i])} for i in range(len(starts))]


def is_dpsk(st: dict, burst_us: float) -> bool:
    """A differential-PSK segment after the header: the burst covers the analysis window and its envelope varies."""
    return burst_us >= EDR_WINDOW_US[1] and st["cv_pay"] >= max(0.15, 3.0 * st["cv_hdr"])


def header_packets(hs: list[dict]) -> list[dict]:
    """The packets of one LAP whose header region reads (a header follows, at most 3 of its 18 triples disagree), in
    their order, each with its majority header h18 and that count (majority18, every packet at once)."""
    hh = [h for h in hs if h["has_header"]]
    if not hh:
        return []
    h18, bad = majority18_many([h["hdr"] for h in hh])
    return [dict(h, h18=int(a), hdr_bad=int(b)) for h, a, b in zip(hh, h18, bad) if b <= s2.HDR_MAX_BAD]


def crc_passed(pk: list[dict]) -> int:
    """How many payload CRCs passed among the packets of one LAP, a packet sent again (the same header at the same clock) once."""
    return len({(p["h18"], int(round((p["sample"] - pk[0]["sample"]) / FS / s2.SLOT_S)) % 64) for p in pk if p.get("crc_ok")})


def lap_bits(hs: list[dict], n_win: int, crc_tried: int) -> tuple[float, int, dict | None]:
    """(integrity bits, distinct packets, UAP recovery) of the packets of one LAP: the sync words of its distinct
    packets net of the windows searched, the HEC agreement across its packets (when worth UAP_MIN_BITS), and its
    payload CRCs that passed (`crc_ok` on a hit) net of the payloads tried for that LAP. decode_classic and a track's
    own subset (BluetoothClassic.check_events) both count through here."""
    dp = s2.distinct_packets(hs)[:MAX_K]
    k = len(dp)
    sync_bits = sum(-s2.hit_log10_p(h) / s2.LOG10_2 for h in dp) + 24 * (k - 1)
    net = integrity_bits(sync_bits, n_win, k)
    pk = header_packets(hs)
    pk.sort(key=lambda p: p["sample"])
    rec = recover_uap(pk) if (pk and not s2.is_iac(hs[0]["lap"])) else None
    if rec is not None and rec["bits"] >= UAP_MIN_BITS:
        net += rec["bits"]
    ok = crc_passed(pk)
    if ok:
        net += integrity_bits(16 * ok, max(crc_tried, ok), ok)
    return float(net), k, rec


def linked_bits(hs: list[dict], n_win: int, n_known: int, crc_tried: int) -> float:
    """Integrity bits of the packets of one LAP that is among n_known LAPs confirmed elsewhere in the recording (phase
    6B), in the joint form of the stage-3 base (joint_from): each distinct packet is a located sync word (its term
    p_i = the verifier's hit_log10_p) whose check is its 24-bit LAP matching one of n_known known LAPs (24 - log2
    n_known bits, one hypothesis); k of them among the n_win windows of the whole search: sum(24 - log2 n_known - log2
    p_i) - log2 C(n_win, k); plus the payload CRCs that passed, net of the payloads tried for that LAP (as lap_bits).
    Past 256 known LAPs the check falls below the joint form's floor (JOINT_MIN_CHECK_BITS): the packets then count
    their checks alone, net of log2 C(n_win, k) (every window was tried against the known LAPs)."""
    dp, pk = s2.distinct_packets(hs)[:MAX_K], header_packets(hs)
    if not dp:
        return 0.0
    check = 24.0 - math.log2(max(int(n_known), 1))
    net = joint_from([Event(0.0, 0.0, 0.0, 0.0, log10_p=s2.hit_log10_p(h), bits=check) for h in dp], n_win, n_win)
    ok = crc_passed(pk)
    if ok:
        net += integrity_bits(16 * ok, max(crc_tried, ok), ok)
    return float(net)


def decode_classic(y, fs: float, channel: int, handoff: dict | None = None, fc: float | None = None) -> DemodResult:
    """Every LAP on one channel: from the verifier's hits (handoff) or a fresh stage-2 search. Events: every access code
    of a LAP (its burst, its carrier, the LAP as the group, `crc_ok` when its payload CRC passed); search: the windows
    and, per LAP, the payloads tried, so lap_bits gives the same figure for the band and for any track's subset. One row
    of decode_classic_rows."""
    return decode_classic_rows([y], fs, [channel], [handoff], [fc])[0]


def decode_classic_rows(Y, fs: float, channels: list, handoffs: list, fcs: list) -> list[DemodResult]:
    """decode_classic on every row of a stage call (phase 8F1), each row as alone:
      1. per row (host, from the hits' numbers): the LAPs, their distinct packets, the header packets (majority of the
         triples, every packet at once) and the UAP / clock recovery of each LAP;
      2. the EDR envelope statistics of every header packet of every row: one gather per row, one transfer;
      3. the two CLK6 hypotheses of every LAP with a UAP: TYPE / LT_ADDR and the packet structure on the host, and the
         payload of every packet whose type carries a CRC decoded on the device in one batch (payload gathered once per
         row; FEC 2/3 by syndrome over every 15-bit block, payload header, length, CRC-16 with each hypothesis' UAP in
         one ragged product): one transfer of the outcomes (and the FHS bodies);
      4. each row's result on the host."""
    t0 = time.time()
    src = _sources(Y, fs, handoffs)
    plans = [_plan(fe, hits, n_win) for fe, hits, n_win in src]
    stats = _edr_rows([(fe.y, np.array([p["sample"] for lp in pl.values() for p in lp["pk"]], dtype=np.int64))
                       for (fe, _, _), pl in zip(src, plans)])
    jobs, parts = [], []                                  # payload checks: (row, lap, hypothesis, agree index, ty, uap, c6)
    base = 0
    for r, ((fe, _, _), pl, st) in enumerate(zip(src, plans, stats)):
        j0 = 0
        agree_rows = []
        for lap, lp in pl.items():
            n = len(lp["pk"])
            lp["dpsk"] = [is_dpsk({"cv_pay": float(x[0]), "cv_hdr": float(x[1])}, p.get("burst_us", 0.0))
                          for x, p in zip(st[j0: j0 + n], lp["pk"])]
            j0 += n
            rec = lp["rec"]
            if rec is None or rec["bits"] < UAP_MIN_BITS:
                continue
            agree = [lp["pk"][i] for i in rec["agree"]]
            slots = [rec["slots"][i] for i in rec["agree"]]
            dp_a = [lp["dpsk"][i] for i in rec["agree"]]
            lp["agree"], lp["slots"], lp["dp_a"] = agree, slots, dp_a
            lp["hyp"] = []
            for i in (0, 1):
                hy, req = _hypothesis_header(agree, slots, rec["c0"] + 32 * i, rec["uaps"][i], dp_a)
                lp["hyp"].append(hy)
                for j, ty, uap, c6 in req:
                    jobs.append((r, lap, i, j, ty, uap, c6, base + len(agree_rows) + j))
            agree_rows += agree
        if agree_rows:
            parts.append((fe, agree_rows))
        base += len(agree_rows)
    res = payload_checks(parts, [(ty, uap, c6, g) for (_, _, _, _, ty, uap, c6, g) in jobs])
    for (r, lap, i, j, *_), (tried, ok, fhs) in zip(jobs, res):
        hy = plans[r][lap]["hyp"][i]
        if tried:
            hy["tried"] += 1
            if ok:
                hy["ok"] += 1
                hy["crc_ok"].add(j)
                if fhs is not None:
                    hy["fhs"].append(fhs)
    out = [_decoded(fe, hits, n_win, ch, fc, pl) for (fe, hits, n_win), ch, fc, pl in zip(src, channels, fcs, plans)]
    dt = (time.time() - t0) / max(len(out), 1)
    for d in out:
        d.seconds = dt
    return out


def _sources(Y, fs: float, handoffs: list) -> list:
    """(front end, hits, windows) of every row: the verifier's (a usable handoff) or a fresh stage-2 search (rows of one
    length in one batch; one row alone through the stage file's front_end / search)."""
    from ...core.ble.rows import stack_rows
    out: list = [None] * len(Y)
    need: dict = {}
    for i, h in enumerate(handoffs):
        if h is not None and "_front_end" in h:
            out[i] = (h["_front_end"], h.get("hits", []), int(h.get("windows", 1)))
        else:
            need.setdefault(int(Y[i].shape[-1]), []).append(i)
    for n, ids in need.items():
        if len(ids) == 1:
            fe = s2.front_end(Y[ids[0]], fs)
            hits, n_win = s2.search(fe)
            out[ids[0]] = (fe, hits, n_win)
            continue
        F, fronts = s2.front_end_rows(stack_rows(Y, ids, n), fs)
        for i, fe, (hits, n_win) in zip(ids, fronts, s2.search_rows(F, fronts)):
            out[i] = (fe, hits, n_win)
    return out


def _plan(fe, hits: list[dict], n_win: int) -> dict:
    """Per LAP of one row (host): its hits, distinct packets, header packets in sample order and UAP recovery."""
    _, _, by_lap = s2.bound(hits, n_win)
    out = {}
    for lap, hs in by_lap.items():
        pk = header_packets(hs)                      # every packet with a header (identical repeats included: the clock moves)
        out[lap] = {"hs": hs, "pk": pk, "rec": recover_uap(pk) if not s2.is_iac(lap) else None}
    return out


def _edr_rows(items: list) -> list[np.ndarray]:
    """_edr_stats of every row's packets [(baseband y, packet sync-word starts)]: one gather per row on the backend and
    one transfer for all; per row a (k, 2) array (cv_pay, cv_hdr)."""
    xp = None
    parts = []
    for y, starts in items:
        if len(starts):
            xp = xp_of(y)
            parts.append(_edr_dev(y, starts))
    host = to_host(xp.concatenate(parts, axis=1)) if parts else np.zeros((2, 0))
    out, j = [], 0
    for _, starts in items:
        k = len(starts)
        out.append(host[:, j: j + k].T)
        j += k
    return out


def _edr_dev(y, starts: np.ndarray):
    """(2, k) on the backend: _edr_stats' two envelope variations of the packets at `starts`."""
    xp = xp_of(y)
    n = int(y.shape[-1])
    a = xp.asarray(starts.astype(np.int64)) - 4 * SPS
    w0, w1 = int(EDR_WINDOW_US[0] * SPS), int(EDR_WINDOW_US[1] * SPS)
    idx_p = xp.clip(a[:, None] + xp.arange(w0, w1)[None, :], 0, n - 1)
    idx_h = xp.clip(a[:, None] + 4 * SPS + xp.arange(64 * SPS)[None, :], 0, n - 1)
    ep, eh = xp.abs(y[idx_p]), xp.abs(y[idx_h])
    cv_p = ep.std(axis=1) / xp.maximum(ep.mean(axis=1), 1e-12)
    cv_h = eh.std(axis=1) / xp.maximum(eh.mean(axis=1), 1e-12)
    return xp.stack([cv_p, cv_h])


def _hypothesis_header(agree: list[dict], slots: list[int], c0: int, uap: int, dpsk: list[bool]) -> tuple[dict, list]:
    """_hypothesis without the payloads: the header fields and the structure of the agreeing packets under one (first
    clock, UAP) hypothesis, and the payload checks it asks for [(agree index, TYPE, UAP, CLK6-1)] (a DPSK packet of an
    EDR type is counted, not checked, as before)."""
    types, lts, bad, edr = {}, {}, 0, {2: 0, 3: 0}
    req = []
    w18 = _w18()
    for j, (p, sl) in enumerate(zip(agree, slots)):
        c6 = (c0 + sl) % 64
        hd = p["h18"] ^ int(w18[c6])
        lt, ty = hd & 7, (hd >> 3) & 0xF
        types[TYPE_NAMES[ty]] = types.get(TYPE_NAMES[ty], 0) + 1
        lts[lt] = lts.get(lt, 0) + 1
        dur = p.get("burst_us", 0.0)
        bad += ((dur < HEADER_ONLY_US and ty not in (0, 1)) or (dur > ONE_SLOT_MAX_US and ty not in MULTI_SLOT)
                or (dpsk[j] and ty not in EDR_TYPES))
        if dpsk[j] and ty in EDR_RATE:
            edr[EDR_RATE[ty]] += 1
            continue
        if ty == 2 or ty in ACL:
            req.append((j, ty, uap, c6))
    return ({"types": types, "lts": lts, "fhs": [], "ok": 0, "tried": 0, "crc_ok": set(), "c0": c0, "uap": uap,
             "violations": int(bad), "edr": edr}, req)


def _decoded(fe, hits: list[dict], n_win: int, channel: int, fc, plan: dict) -> DemodResult:
    """One row's DemodResult from its plan (decode_classic_rows' steps 1-3 done)."""
    d = DemodResult(WAVEFORM_ID)
    d.fields["carrier_offset_hz"] = round(fe.f_off)
    d.fields["channel"] = channel
    best = None                                     # (bits, lap, k, detail)
    lap_rows = {}
    uaps, types, lts, fhs_list, edr_counts = {}, {}, {}, [], {2: 0, 3: 0, "dpsk": 0}
    n_crc_ok = n_crc_tried = 0
    crc_tried_by_lap: dict = {}
    crc_ok_samples: set = set()
    for lap, lp in plan.items():
        hs, pk, rec, dpsk = lp["hs"], lp["pk"], lp["rec"], lp.get("dpsk", [])
        dp = s2.distinct_packets(hs)[:MAX_K]
        k = len(dp)
        row = {"packets": len(hs), "distinct": k, "inquiry": s2.is_iac(lap), "id_packets": sum(1 for h in hs if h["id_packet"])}
        resolved = None
        if rec is not None and rec["bits"] >= UAP_MIN_BITS:
            agree = lp["agree"]
            hyp = lp["hyp"]
            tried = hyp[0]["tried"] + hyp[1]["tried"]
            n_crc_tried += tried
            hy, how = choose_hypothesis(hyp, len(agree))
            row["hec_agree"] = f"{rec['m']}/{rec['k']}"
            if hy is not None:
                resolved = hy
                uaps[f"{lap:06X}"] = f"{hy['uap']:02X}"
                for kk, vv in hy["types"].items():
                    types[kk] = types.get(kk, 0) + vv
                for kk, vv in hy["lts"].items():
                    lts[kk] = lts.get(kk, 0) + vv
                fhs_list += hy["fhs"]
                n_crc_ok += hy["ok"]
                crc_tried_by_lap[lap] = tried
                crc_ok_samples |= {agree[j]["sample"] for j in hy["crc_ok"]}
                for r_, n_ in hy["edr"].items():
                    edr_counts[r_] += n_
                row.update({"uap": f"{hy['uap']:02X}", "clk6_from": how, "payload_crc": f"{hy['ok']}/{hy['tried']}",
                            "structure_violations": f"{hy['violations']}/{len(agree)} vs {max(h['violations'] for h in hyp)}"})
            else:                                     # CLK6 unresolved: both UAPs; types differ between them, not read
                row.update({"uap": f"{rec['uaps'][0]:02X}|{rec['uaps'][1]:02X}"})
                uaps[f"{lap:06X}"] = row["uap"]
        elif pk:
            row["hec_agree"] = f"{rec['m']}/{rec['k']}" if rec else "-"
        if resolved is None:
            edr_counts["dpsk"] += sum(dpsk)
        for h in hs:
            h["crc_ok"] = h["sample"] in crc_ok_samples
        row["bits"] = round(lap_bits(hs, n_win, crc_tried_by_lap.get(lap, 0))[0], 1)
        lap_rows[f"{lap:06X}"] = row
        if k >= 2 and (best is None or row["bits"] > best[0]):
            best = (row["bits"], lap, k)
    d.n_tried = int(n_win)
    f0 = fc if fc is not None else s2.CHANNELS_HZ[0] + 1e6 * channel
    d.events = s2.hit_events(fe, sorted((h for lp in plan.values() for h in lp["hs"]), key=lambda h: h["sample"]), f0, kind="access code")
    for e in d.events:
        e.stats["crc_ok"] = e.stats["sample"] in crc_ok_samples
    d.search = {"n": int(n_win), "crc_tried": {int(k_): int(v_) for k_, v_ in crc_tried_by_lap.items()}}
    laps_sorted = sorted(lap_rows, key=lambda x: -lap_rows[x]["bits"])
    d.fields.update({"laps": laps_sorted[:16], "lap_detail": {x: lap_rows[x] for x in laps_sorted[:16]}, "uap": uaps,
                     "packet_types": types, "lt_addr": lts, "fhs": fhs_list[:4], "edr_packets": dict(edr_counts),
                     "payload_crc": f"{n_crc_ok}/{n_crc_tried}", "packets": len(hits), "bursts": int(len(fe.start))})
    if best is not None:
        bits, lap, k = best
        d.ok = True
        d.n_ok = k
        d.integrity_bits = float(bits)
        d.variant = "EDR" if sum(edr_counts.values()) else "BR"
        d.payload = Payload.UNKNOWN
        d.encryption = "not read: the BR/EDR baseband header carries no encryption indicator (LMP switches E0 / AES-CCM on)"
        d.depth = "D3" if (uaps or fhs_list) else "D2"
        extra = []
        if uaps:
            extra.append(f"UAP of {len(uaps)} LAPs from the HEC across packets")
        if n_crc_ok:
            extra.append(f"{n_crc_ok} payload CRC-16 pass")
        if fhs_list:
            extra.append(f"{len(fhs_list)} FHS")
        if sum(edr_counts.values()):
            extra.append(f"EDR packets 2M x{edr_counts[2]} 3M x{edr_counts[3]} rate unknown x{edr_counts['dpsk']}")
        d.evidence = (f"LAP on {k} distinct packets (best of {len(lap_rows)} LAPs, {sum(1 for r in lap_rows.values() if r['distinct'] >= 2)} "
                      f"repeated): {bits:.0f} integrity bits" + ("; " + ", ".join(extra) if extra else ""))
    else:
        d.depth = "D1" if hits else ""
        d.evidence = f"{len(hits)} access codes, no LAP on two distinct packets"
    return d


# ------------------------------------------------------------------------------------------ payloads on the device
def payload_checks(parts: list, items: list) -> list[tuple[bool, bool, dict | None]]:
    """The payload CRC of many packets under given hypotheses, on the backend (phase 8F1; _payload's rules, every item
    at once). parts: [(front end, packets)] per row, the packets (hit dicts with phase, sym, pol) in a global order;
    items: [(TYPE, UAP, CLK6-1, packet index in that order)]. Returns per item (tried, CRC passed, FHS fields when an FHS
    passed). One gather of the payload region per row, the FEC 2/3 syndromes of every 15-bit block, the payload
    header and length, the CRC-16 of every item in one ragged product (gf2.crc_ragged, the UAP's zero-input response
    added per item), and one transfer."""
    if not items:
        return []
    vals_l, pol_l = [], []
    for fe, pk in parts:
        soft = s2.phases_soft(fe.f, SPS)
        vals_l.append(s2._gather(soft, np.array([p["phase"] for p in pk]), np.array([p["sym"] for p in pk]),
                                 PAY_START, PAY_START + MAX_PAYLOAD_BITS))
        pol_l.append(np.array([p["pol"] for p in pk], dtype=np.int64))
    xp = xp_of(vals_l[0])
    vals = xp.concatenate(vals_l)
    pol = xp.asarray(np.concatenate(pol_l))
    pb = ((vals > 0).astype(xp.int64) ^ pol[:, None]).astype(xp.uint8)
    valid = vals != 0
    it = np.asarray(items, dtype=np.int64)
    ty_h, uap_h, c6_h, pi_h = it[:, 0], it[:, 1], it[:, 2], it[:, 3]
    pi = xp.asarray(pi_h)
    bits = pb[pi]
    I, L = bits.shape
    w = _payload_white(xp)[xp.asarray(c6_h)]                                   # (I, L): the whitening after the header
    # FEC 2/3 over every 15-bit block
    NB = L // 15
    blk = bits[:, : 15 * NB].reshape(I, NB, 15).astype(xp.int64)
    pbits, pos_tab = _fec23_device(xp)
    par = (blk[:, :, :10] @ pbits) & 1                                         # (I, NB, 5)
    syn = ((blk[:, :, 10:] ^ par) << xp.arange(5, dtype=xp.int64)).sum(axis=2)
    pos = pos_tab[syn]                                                         # -1 uncorrectable, 0..14 the error, 15 none
    blk_ok = pos >= 0
    data = (blk[:, :, :10] ^ (xp.arange(10)[None, None, :] == pos[:, :, None])).reshape(I, 10 * NB)
    bad_c = xp.concatenate([xp.zeros((I, 1), dtype=xp.int64), xp.cumsum(~blk_ok, axis=1)], axis=1)       # bad blocks among the first n
    inv_c = xp.concatenate([xp.zeros((I, 1), dtype=xp.int64), xp.cumsum(~valid[pi], axis=1)], axis=1)     # invalid bits among the first n
    ty = xp.asarray(ty_h)
    hb = xp.asarray(np.array([ACL[t][0] if t in ACL else 0 for t in ty_h], dtype=np.int64))
    fec = xp.asarray(np.array([t == 2 or (t in ACL and ACL[t][1]) for t in ty_h]))
    maxb = xp.asarray(np.array([ACL[t][2] if t in ACL else 0 for t in ty_h], dtype=np.int64))
    is_fhs = ty == 2
    Dp = xp.concatenate([data, xp.zeros((I, L - 10 * NB), dtype=xp.int64)], axis=1)
    src = xp.where(fec[:, None], Dp, bits.astype(xp.int64))
    # payload header and length (ACL)
    ph = src[:, :16] ^ w[:, :16]
    sh = xp.arange(10, dtype=xp.int64)
    n_bytes = xp.where(hb == 1, (ph[:, 3:8] << sh[None, :5]).sum(axis=1), (ph[:, 3:13] << sh[None, :]).sum(axis=1))
    first_ok = bad_c[:, 1] == 0
    first_ok = xp.where(hb == 2, bad_c[:, 2] == 0, first_ok)
    fail_first = fec & ~first_ok & ~is_fhs
    too_long = ~fail_first & (n_bytes > maxb) & ~is_fhs
    n_body = xp.where(is_fhs, 160, 8 * (hb + n_bytes) + 16)
    nblk = (n_body + 9) // 10
    n_air = xp.where(is_fhs, 240, xp.where(fec, 15 * nblk, n_body))
    short = (n_air > L) | (xp.take_along_axis(inv_c, xp.minimum(n_air, L)[:, None], axis=1)[:, 0] > 0)
    data_ok = ~fec | (xp.take_along_axis(bad_c, xp.minimum(nblk, NB)[:, None], axis=1)[:, 0] == 0)
    known = is_fhs | (hb > 0)                                                  # a type with a CRC (else not tried, as _payload)
    early = known & (fail_first | too_long)                                    # tried, failed before the length check
    checked = known & ~early & ~short & data_ok
    tried = early | (known & ~short)
    body = ((src ^ w) * (xp.arange(L)[None, :] < n_body[:, None])).astype(xp.uint8)
    n_msg = n_body - 16
    reg = crc_ragged(body, n_msg, 0x1021, 16, init=0)
    Z = _uap_response(xp, L)                                                   # (8, L + 1, 16): the zero-input response of each UAP bit
    ub = ((xp.asarray(uap_h)[:, None] >> xp.arange(8, dtype=xp.int64)[None, :]) & 1)
    zr = (ub[:, :, None] * Z[:, xp.minimum(n_msg, L)].transpose(1, 0, 2)).sum(axis=1) & 1
    rx = xp.take_along_axis(body, xp.minimum(n_msg[:, None] + xp.arange(16)[None, :], L - 1), axis=1)
    crc = ~xp.any((reg ^ zr.astype(xp.uint8)) != rx, axis=1) & xp.any(body, axis=1)
    ok = checked & crc
    fb = body[:, :160]
    host = to_host(xp.concatenate([tried[:, None].astype(xp.uint8), ok[:, None].astype(xp.uint8), fb], axis=1))
    out = []
    for i in range(I):
        f = None
        if host[i, 1] and ty_h[i] == 2:
            b = host[i, 2:]
            f = {"lap": f"{lsb(b, 34, 24):06X}", "uap": f"{lsb(b, 64, 8):02X}", "nap": f"{lsb(b, 72, 16):04X}",
                 "class_of_device": f"{lsb(b, 88, 24):06X}", "lt_addr": lsb(b, 112, 3)}
        out.append((bool(host[i, 0]), bool(host[i, 1]), f))
    return out


@lru_cache(maxsize=1)
def _payload_white_host() -> np.ndarray:
    t = np.stack([whitening(c, 18 + MAX_PAYLOAD_BITS)[18:] for c in range(64)]).astype(np.int64)
    t.setflags(write=False)
    return t


def _payload_white(xp):
    if xp is np:
        return _payload_white_host()
    from ...core.dsp._util import device_const
    return device_const(("bt_payload_white", MAX_PAYLOAD_BITS), _payload_white_host)


@lru_cache(maxsize=1)
def _fec23_host() -> tuple[np.ndarray, np.ndarray]:
    """(10, 5) parity bits of each data bit (P[i] bit k) and the (32,) correction table of a syndrome: -1 when no single
    error explains it, else the position (0-14), 15 for no error (unfec23's syn_pos)."""
    P, syn_pos = _fec23_tables()
    pb = np.array([[(int(P[i]) >> k) & 1 for k in range(5)] for i in range(10)], dtype=np.int64)
    tab = np.full(32, -1, dtype=np.int64)
    tab[0] = 15
    for s_, p_ in syn_pos.items():
        tab[s_] = p_
    pb.setflags(write=False)
    tab.setflags(write=False)
    return pb, tab


def _fec23_device(xp):
    pb, tab = _fec23_host()
    if xp is np:
        return pb, tab
    from ...core.dsp._util import device_const
    return device_const(("bt_fec23_par",), lambda: pb), device_const(("bt_fec23_pos",), lambda: tab)


@lru_cache(maxsize=2)
def _uap_response_host(L: int) -> np.ndarray:
    """(8, L + 1, 16) uint8: the CRC-16 register (MSB first) after n zero-input steps from the UAP bit k alone (the
    register's low byte is the UAP: gf2's zero-input table of init 1 << k), so a UAP's response is the XOR of its bits'."""
    from ...core.fec.gf2 import _zero_input_host
    t = np.stack([_zero_input_host(0x1021, 16, 1 << k, int(L)) for k in range(8)]).astype(np.uint8)
    t.setflags(write=False)
    return t


def _uap_response(xp, L: int):
    if xp is np:
        return _uap_response_host(L)
    from ...core.dsp._util import device_const
    return device_const(("bt_uap_response", int(L)), lambda: _uap_response_host(L))


def _payload(bits: np.ndarray, valid: np.ndarray, ty: int, uap: int, c6: int) -> dict | None:
    """CRC check of one BR payload (None when the type has no CRC or the record ends first). The single-packet rule
    payload_checks applies to every packet at once on the device (tests/test_wf_bluetooth_classic.py compares them)."""
    w = whitening(c6, 18 + MAX_PAYLOAD_BITS)[18:]
    if ty == 2:                                          # FHS: 144 + 16 bits, FEC 2/3
        if not valid[:240].all():
            return None
        data, fixes = unfec23(bits[:240], 160)
        if data is None:
            return {"crc_ok": False}
        body = data ^ w[:160]
        if not crc16_ok(body, uap):
            return {"crc_ok": False}
        f = {"lap": f"{lsb(body, 34, 24):06X}", "uap": f"{lsb(body, 64, 8):02X}", "nap": f"{lsb(body, 72, 16):04X}",
             "class_of_device": f"{lsb(body, 88, 24):06X}", "lt_addr": lsb(body, 112, 3)}
        return {"crc_ok": True, "fhs": f}
    if ty not in ACL:
        return None
    hb, fec, max_bytes = ACL[ty]
    if fec:
        first, _ = unfec23(bits[:15 * (1 if hb == 1 else 2)], 8 * hb)
        if first is None:
            return {"crc_ok": False}
        ph = first ^ w[: 8 * hb]
    else:
        ph = bits[: 8 * hb] ^ w[: 8 * hb]
    n_bytes = lsb(ph, 3, 5) if hb == 1 else lsb(ph, 3, 10)
    if n_bytes > max_bytes:
        return {"crc_ok": False}
    n_body = 8 * (hb + n_bytes) + 16
    n_air = 15 * (-(-n_body // 10)) if fec else n_body
    if n_air > len(bits) or not valid[:n_air].all():
        return None
    if fec:
        data, _ = unfec23(bits[:n_air], n_body)
        if data is None:
            return {"crc_ok": False}
    else:
        data = bits[:n_body]
    body = data ^ w[:n_body]
    return {"crc_ok": crc16_ok(body, uap)}


class BluetoothClassic(Demodulator):
    """BR/EDR on one hop channel: LAPs, UAP and clock from the HEC, payload CRC-16, FHS, EDR."""

    waveform_id = WAVEFORM_ID
    name = "Bluetooth BR/EDR (Classic)"
    bandwidth_hz = s2.VERIFIER.bandwidth_hz
    oversample = s2.VERIFIER.oversample
    centre_rule = s2.VERIFIER.centre_rule
    min_snr_db = s2.VERIFIER.min_snr_db
    integrity = ("the sync word ((64,30) expurgated code, 40 check bits) of >= 2 distinct packets with one LAP, net of the "
                 "windows searched; + HEC agreement across packets (UAP, 64 clocks tried); + payload CRC-16 with the UAP")
    open_fields = ("laps", "lap_detail", "uap", "packet_types", "lt_addr", "fhs", "edr_packets", "payload_crc", "channel",
                   "carrier_offset_hz", "packets", "bursts")
    encryption = "not read: no indicator in the baseband header (encryption is switched on by LMP)"
    sources = ("Bluetooth Core Specification 6.0 Vol 2 Part B 6-7", "libbtbb lib/src/bluetooth_packet.c, bluetooth_piconet.c")

    evidence_form = "events"           # every access code of a LAP; check_events = lap_bits of the best LAP

    def centres(self, em, ver=None):
        if ver is not None and ver.verified and "fc_hz" in ver.handoff:
            return [float(ver.handoff["fc_hz"])]
        return s2.hop_channels(em.fc, em.bw)

    def check_events(self, events, search):
        """The best LAP's lap_bits over these access codes (sync words net of the whole search's windows, HEC
        agreement, payload CRCs net of that LAP's payloads tried); ok when some LAP is on >= 2 distinct packets."""
        by: dict = {}
        for e in events:
            by.setdefault(e.group, []).append(dict(e.stats))
        best = None
        for lap, hs in by.items():
            bits, k, _ = lap_bits(hs, int(search.get("n", 1)), int(search.get("crc_tried", {}).get(lap, 0)))
            if k >= 2 and (best is None or round(bits, 1) > best):
                best = round(bits, 1)
        return (float(best), True, False) if best is not None else (0.0, False, False)

    # phase 6B: a piconet confirms only across packets (one LAP on distinct packets); once its LAP is confirmed
    # somewhere in the recording, one packet carrying it is evidence of its own (nacw/pipeline/boxes.py)
    identity_linked = True

    def confirmed_identities(self, events, search, owed=0.0):
        """{LAP: None} of the LAPs these access codes confirm (lap_bits: >= 2 distinct packets, >= CONFIRM_BITS net of
        the whole search's windows). Inquiry access codes are shared by every device and name no piconet: never."""
        by: dict = {}
        for e in events:
            if e.group is not None and not s2.is_iac(e.group):
                by.setdefault(e.group, []).append(dict(e.stats))
        out = {}
        for lap, hs in by.items():
            bits, k, _ = lap_bits(hs, int(search.get("n", 1)), int(search.get("crc_tried", {}).get(lap, 0)))
            if k >= 2 and bits - owed >= CONFIRM_BITS:
                out[lap] = None
        return out

    def check_linked(self, events, search, known, n_known):
        """linked_bits of the best known LAP among these access codes; ok with one distinct packet of a known LAP."""
        by: dict = {}
        for e in events:
            if e.group in known and not s2.is_iac(e.group):
                by.setdefault(e.group, []).append(dict(e.stats))
        best = None
        for lap, hs in by.items():
            bits = linked_bits(hs, int(search.get("n", 1)), n_known, int(search.get("crc_tried", {}).get(lap, 0)))
            best = bits if best is None else max(best, bits)
        return (float(best), True, False) if best is not None else (0.0, False, False)

    # phase 8F1: native rows (every row's EDR statistics and payload checks in one device batch each)
    rows_native = True
    row_bytes_factor = 2.0             # the rows' own cut and handoff arrays are held anyway (measured <= 1.8)

    def demod_rows(self, X, fs, rows):
        Y = [X[r] if not row.n_valid or len(X[r]) == row.n_valid else X[r][: row.n_valid] for r, row in enumerate(rows)]
        return decode_classic_rows(Y, fs, [int(round((row.fc - s2.CHANNELS_HZ[0]) / 1e6)) for row in rows],
                                   [usable_handoff(row.ver, row.fc, fs) for row in rows], [row.fc for row in rows])

    def demod_iq(self, iq, fs, fc, ver=None):
        return decode_classic(iq, fs, int(round((fc - s2.CHANNELS_HZ[0]) / 1e6)), usable_handoff(ver, fc, fs), fc=fc)


DEMODULATOR = BluetoothClassic()
