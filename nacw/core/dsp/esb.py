"""Enhanced ShockBurst frames (Nordic nRF24 / nRF5 and the chips that copy them) in one channel cut, on NumPy or CuPy.

    st = states(X, nv, fs)                    # rows X of lengths nv: bursts, each on its own carrier; soft bits at 2 Mbit/s, 1 Mbit/s and 250 kbit/s
    rows = search(st)                         # per row: Found(frames, tried, ...), the frames that pass their check, grouped by address

On air (nRF24L01+ product specification 7.3): preamble 01010101 or 10101010 (its last bit unlike the address's first), address of 3 to 5 octets, packet control field of 9 bits (length 6,
PID 2, no-acknowledgement 1), payload of 0 to 32 octets, CRC of 2 octets (0x1021 from 0xFFFF) or 1 (0x07 from 0xFF) over address, control field and payload; most significant bit first. ShockBurst, the
older form, has no control field. There is no sync word: nothing in a frame is known beforehand but its preamble, so the search is by the check itself:

  a place counts when      the 9 bits around the start of the address alternate (at most 1 wrong) and the alternation is no longer than a preamble of 8 bits (Bluetooth LE at 2 Mbit/s and many others send 16)
  ... it is checked when   its length field puts the end of the frame at the end of its burst (END_S), for each length of address and of CRC
  ... ShockBurst           no length field: only words that follow a preamble in SB_BURSTS or more bursts are checked, for each whole number of octets that ends with the burst
  `tried`                  is every check made; a check passes by chance with 2^-16 (2^-8)

    rows = read(X, nv, fs)                    # both in one call: per row, the frames of the addresses that chance does not explain (the entry point for a format that rides on these frames)

The addresses and contents stay in memory: `Frame.key` and `Frame.word` never leave the process.
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field

import numpy as np

from ..backend import to_host, xp_of
from ..fec.gf2 import crc_ok_ragged
from . import fsk_packets as pk

FS = 8e6
# a front end for 2 Mbit/s and one for the narrower rates: the edges of a burst are measured in the band the rate occupies
PLANS = (pk.Plan(FS, (pk.Mode("2M", 4, 4, 1.25e6),), pre_cut=1.3e6, smooth_s=2e-6, min_len_s=25e-6, gap_s=3e-6, margin_db=6.0, lag_piece=4096),
         pk.Plan(4e6, (pk.Mode("1M", 4, 4, 0.65e6), pk.Mode("250k", 16, 4, 0.35e6)), pre_cut=0.75e6, smooth_s=3e-6, min_len_s=45e-6, gap_s=4e-6, margin_db=6.0, lag_piece=4096))
RATE = {"2M": 2e6, "1M": 1e6, "250k": 250e3}
WIDTH_HZ = {"2M": 2.0e6, "1M": 1.0e6, "250k": 0.8e6}      # nRF24L01+ table 5: 20 dB bandwidth
ADDRESS = (5, 4, 3)
CRC = {16: (0x1021, 0xFFFF), 8: (0x07, 0xFF)}
MAX_PAYLOAD = 32
END_S = (-5e-6, 2.5e-6)                    # where a frame may end against its burst's end (received frames: 1.2 to 2.9 us before it)
MIN_LEVEL_HZ = 40e3                        # mean deviation over a preamble (sent with 160 kHz or more)
MAX_OFFSET_HZ = 0.5e6                      # a burst further from the centre of the cut is another channel's
SB_BURSTS, SB_MIN_BITS, SB_MAX_WORDS = 3, 48, 4096
SPAN = 8 * 5 + 9 + 8 * MAX_PAYLOAD + 16


@dataclass
class Frame:
    mode: str
    burst: int
    start: int                     # sample (at FS) of the preamble's first bit
    end: int                       # ... past the last bit
    layout: str                    # "ESB" or "SB"
    crc: int                       # bits of the check
    address: int                   # octets
    length: int                    # octets of payload
    pid: int
    no_ack: bool
    key: bytes = field(repr=False, default=b"")          # the address: in memory only
    word: bytes = field(repr=False, default=b"")         # everything the check covers: in memory only
    dev_hz: float = 0.0
    device: int = -1               # which group of its row: the token to tell devices apart by

    def payload(self) -> bytes:
        """The payload (ShockBurst: address and payload, whose border the frame does not show). For a format that rides on these frames to test its own structure on; it stays in memory."""
        b = np.unpackbits(np.frombuffer(self.word, dtype=np.uint8))
        a = 8 * self.address + 9 if self.layout == "ESB" else 0
        return np.packbits(b[a: a + 8 * (self.length if self.layout == "ESB" else self.length - 2)]).tobytes()


@dataclass
class Found:
    frames: list                   # Frames of groups (below)
    tried: dict                    # {(layout, crc): checks made}
    same: dict                     # {group id: checks made at that address}
    groups: list                   # [[Frame, ...], ...] of one address each, the best first


def states(X, nv, fs: float) -> list[pk.State]:
    return [pk.state(X, nv, fs, p) for p in PLANS]


def _value(b, start, n: int, xp):
    """The n bits from `start` (flat indices) as an integer, the first the most significant."""
    v = xp.zeros(start.shape, dtype=xp.int64)
    for j in range(n):
        v = (v << 1) | b[start + j].astype(xp.int64)
    return v


def _candidates(st: pk.State, m: pk.Mode):
    """(row, phase, symbol of the address's first bit, burst) of every preamble inside a burst, and the flat bits (backend arrays)."""
    v = st.soft[m.name]
    xp = xp_of(v)
    B, P, S = v.shape
    b = v > 0
    bt_row = np.concatenate([np.full(len(s), r) for r, s in enumerate(st.start)]) if B else np.zeros(0, int)
    if S < 60 or len(bt_row) == 0:
        return None
    c = xp.zeros((B, P, S + 1), dtype=xp.int32)
    c[:, :, 1:] = xp.cumsum(b ^ (xp.arange(S) & 1).astype(bool), axis=-1, dtype=xp.int32)
    n9 = c[:, :, 15:] - c[:, :, 6:-9]                       # places s = 14 .. S - 1: bits s - 8 .. s
    n6 = c[:, :, 6:-9] - c[:, :, :-15]                      # the 6 before them
    ok = ((n9 <= 1) & (n6 > 0)) | ((n9 >= 8) & (n6 < 6))
    r, ph, s = xp.nonzero(ok)
    s = s + 14
    N = int(max(int(n) for n in st.n)) + 1
    ks, ke = xp.asarray(bt_row * N + np.concatenate(st.start)), xp.asarray(bt_row * N + np.concatenate(st.end))
    near = xp.asarray(np.abs(np.concatenate([np.asarray(f) + np.asarray(d) for f, d in zip(st.f0, st.dc[m.name])])) <= MAX_OFFSET_HZ)
    at = r * N + (s - 8) * m.sps + ph * m.step
    i = xp.searchsorted(ks, at + m.sps, side="right") - 1
    keep = (i >= 0) & (at < ke[xp.maximum(i, 0)]) & near[xp.maximum(i, 0)]
    r, ph, s, i = r[keep], ph[keep], s[keep], i[keep]
    if r.size:                                                # bits of a carrier that is not modulated are rounding
        at = (r * P + ph) * S + s
        level = sum(xp.abs(v.reshape(-1)[at - j]) for j in range(9)) / 9
        keep = level >= MIN_LEVEL_HZ
        r, ph, s, i = r[keep], ph[keep], s[keep], i[keep]
    return b.reshape(-1), r, ph, s, ke[i] - r * N, i


def _search_mode(st: pk.State, m: pk.Mode, out: list) -> None:
    """Adds the passing checks of one mode to out[row]["hits"], the counts to out[row]["tried"], and the words after a preamble that were checked to out[row]["at"]."""
    got = _candidates(st, m)
    if got is None:
        return
    b, r, ph, s, end, i = got
    xp = xp_of(b)
    B, P, S = st.soft[m.name].shape
    base = (r * P + ph) * S
    ns = xp.asarray(np.asarray(st.n_sym[m.name], dtype=np.int64))[r]
    lo, hi = int(math.floor(END_S[0] * st.fs)), int(math.ceil(END_S[1] * st.fs))
    parts = []
    for A in ADDRESS:
        p = s + 8 * A
        in_ = p + 9 <= ns
        L = xp.where(in_, _value(b, base + xp.minimum(p, S - 7), 6, xp), 99)
        for w in CRC:
            n = 8 * A + 9 + 8 * L + w
            d = (s + n) * m.sps + ph * m.step - end
            k = xp.flatnonzero((L <= MAX_PAYLOAD) & (s + n <= ns) & (d >= lo) & (d <= hi))
            parts.append(xp.stack([k, xp.full(k.shape, A), L[k], n[k], xp.full(k.shape, w), xp.zeros(k.shape, dtype=k.dtype)]))
    word = _value(b, base + xp.minimum(s, S - 25), 24, xp)
    # ShockBurst: the words seen after a preamble in several bursts, checked to every whole octet that ends with the burst
    key = r * (1 << 24) + word
    if key.size:
        o = xp.lexsort(xp.stack([i, key]))
        k1, i1 = key[o], i[o]
        new = xp.ones(o.shape, dtype=bool)
        new[1:] = (k1[1:] != k1[:-1]) | (i1[1:] != i1[:-1])
        first = xp.ones(o.shape, dtype=bool)
        first[1:] = k1[1:] != k1[:-1]
        g = xp.cumsum(first) - 1
        cnt = xp.bincount(g, weights=new.astype(xp.float64))[g]           # different bursts that hold the word
        q = o[xp.flatnonzero(cnt >= SB_BURSTS)]
        if q.size > SB_MAX_WORDS * B:
            q = q[xp.argsort(-cnt[xp.flatnonzero(cnt >= SB_BURSTS)])[: SB_MAX_WORDS * B]]
        for j in range(-(-(hi - lo) // (8 * m.sps)) + 1):
            n0 = xp.maximum(-(-(end[q] + lo - ph[q] * m.step - s[q] * m.sps) // (8 * m.sps)), 0) + j      # octets from the address to the first end allowed, and on
            n = 8 * n0
            d = (s[q] + n) * m.sps + ph[q] * m.step - end[q]
            k = xp.flatnonzero((n >= SB_MIN_BITS) & (n <= 8 * (5 + MAX_PAYLOAD) + 16) & (s[q] + n <= ns[q]) & (d >= lo) & (d <= hi))
            parts.append(xp.stack([q[k], xp.zeros(k.shape, dtype=k.dtype), n0[k], n[k], xp.full(k.shape, 16), xp.ones(k.shape, dtype=k.dtype)]))
    T = xp.concatenate(parts, axis=1)
    if T.shape[1] == 0:
        return
    c, A, L, n, w, sb = T
    F = xp.zeros((T.shape[1], SPAN), dtype=xp.uint8)
    at = (base[c] + s[c])[:, None] + xp.arange(SPAN)[None, :]
    F = xp.where(xp.arange(SPAN)[None, :] < n[:, None], b[xp.minimum(at, b.shape[0] - 1)], False).astype(xp.uint8)
    good = xp.zeros(T.shape[1], dtype=bool)
    for bits, (poly, init) in CRC.items():
        k = xp.flatnonzero(w == bits)
        if k.size:
            good[k] = crc_ok_ragged(F[k], n[k] - bits, poly, bits, init=init)
    good &= F.any(axis=1) & ~xp.all(xp.where(xp.arange(SPAN)[None, :] < n[:, None], F, 1), axis=1)          # a constant word is no frame
    head = to_host(xp.stack([r[c], word[c], w, sb, i[c]]))
    for row in range(B):
        k = head[0] == row
        for layout in (0, 1):
            for bits in CRC:
                j = k & (head[2] == bits) & (head[3] == layout)
                if j.any():
                    name = ("SB" if layout else "ESB", bits)
                    out[row]["tried"][name] += int(j.sum())
                    for (wd, _), v in Counter({x: 1 for x in zip(head[1][j].tolist(), head[4][j].tolist())}).items():
                        out[row]["at"][m.name, name, wd] += v              # bursts in which this word was checked
    k = xp.flatnonzero(good)
    if k.size == 0:
        return
    meta = to_host(xp.stack([r[c[k]], ph[c[k]], s[c[k]], i[c[k]], A[k], L[k], n[k], w[k], sb[k], word[c[k]]]))
    W = to_host(F[k])
    first_burst = np.concatenate([[0], np.cumsum([len(x) for x in st.start])])
    for (row, phase, sym, burst, a, length, nb, bits, layout, wd), x in zip(meta.T.tolist(), W):
        out[row]["hits"].append(dict(mode=m, phase=phase, sym=sym, burst=burst - int(first_burst[row]), A=a, L=length, n=nb, crc=bits, layout="SB" if layout else "ESB", word24=wd, bits=x[:nb]))


# ------------------------------------------------------------------------------------------------ grouping
def _rank(words: list[int]) -> int:
    """Rank over GF(2)."""
    basis: list[int] = []
    for v in words:
        for u in basis:
            v = min(v, v ^ u)
        if v:
            basis.append(v)
    return len(basis)


def independent(frames: list) -> int:
    """How many of these frames of one address pass their check independently. The check is linear: with contents a, b and c of one length the content a ^ b ^ c passes for free, so frames of one length
    count as one and the rank of their differences (a sender that repeats itself, or one whose frames differ in two bits only, adds that much and no more)."""
    by = defaultdict(set)
    for f in frames:
        by[len(f.word), f.length].add(int.from_bytes(f.word, "big"))
    out = 0
    for v in by.values():
        v = sorted(v)
        out += 1 + _rank([x ^ v[0] for x in v[1:]])
    return out


def _group(raw: dict, st_of: dict, row: int) -> Found:
    """The passing checks of a row as groups of one address, the largest first; each burst belongs to one group (its places, phases and splits of address and length are one frame)."""
    options = defaultdict(dict)                            # group -> {burst: hit}
    for h in raw["hits"]:
        m, a = h["mode"], (h["A"] if h["layout"] == "ESB" else 0)
        key = np.packbits(h["bits"][: 8 * a if a else 24]).tobytes()
        g, bu = (h["layout"], m.name, h["crc"], a, key), (m.name in ("1M", "250k"), h["burst"])
        options[g].setdefault(bu, []).append(h)
    groups, same = [], {}
    used: set = set()
    left = dict(options)
    while left:
        def size(g):
            v = [b for b in left[g] if b not in used]
            return (len(v), g[0] == "ESB", g[2], g[3])     # a register at zero stays there over a zero that follows: one frame can pass as another, a bit longer, now and then
        best = max(left, key=size)
        bursts = [b for b in left[best] if b not in used]
        if not bursts:
            break
        frames = []
        for bu in sorted(bursts):
            hs = left[best][bu]
            h = hs[len(hs) // 2]
            m, st = h["mode"], st_of[h["mode"].name]
            a, x = h["A"], h["bits"]
            pid = int(x[8 * a + 6]) * 2 + int(x[8 * a + 7]) if a else 0
            soft = st.soft[m.name][row, h["phase"], h["sym"]: h["sym"] + h["n"]]
            at = lambda k: int(((h["sym"] + k) * m.sps + h["phase"] * m.step) * FS / st.fs)  # noqa: B023, E731
            frames.append(Frame(m.name, h["burst"], at(-8), at(h["n"]), h["layout"], h["crc"], a, h["L"] if a else h["L"],
                                pid, bool(a and x[8 * a + 8]), best[-1], np.packbits(x).tobytes(), float(to_host(abs(soft).mean()))))
            used.add(bu)
        gid = len(groups)
        for f in frames:
            f.device = gid
        same[gid] = raw["at"][best[1], (best[0], best[2]), int.from_bytes(best[-1][:3], "big")]
        groups.append(frames)
        del left[best]
    return Found([f for g in groups for f in g], dict(raw["tried"]), same, groups)


def search(sts: list) -> list[Found]:
    B = len(sts[0].n)
    raw = [{"hits": [], "tried": Counter(), "at": Counter()} for _ in range(B)]
    for st in sts:
        for m in st.plan.modes:
            _search_mode(st, m, raw)
    st_of = {m.name: st for st in sts for m in st.plan.modes}
    return [_group(raw[r], st_of, r) for r in range(B)]


def read(X, nv, fs: float, max_log2: float = -20.0) -> list[list[Frame]]:
    """Per row the frames of every address whose frames pass their check by chance with at most 2^max_log2, by time: rate, layout, lengths, packet id, `device` (a number within this call), `payload()`."""
    out = []
    for found in search(states(X, nv, fs)):
        good = [g for i, g in enumerate(found.groups) if log2_chance(independent(g), g[0].crc, found.tried[g[0].layout, g[0].crc], found.same[i]) <= max_log2]
        out.append(sorted((f for g in good for f in g), key=lambda f: f.start))
    return out


def log2_chance(k: int, crc: int, tried: int, same: int) -> float:
    """log2 of the chance that k frames of one address and independent contents pass checks of `crc` bits: any of the `tried` checks for the first, k - 1 of the others made at its address for the rest."""
    j = max(k - 1, 0)
    n = max(same - 1, j)
    ways = (math.lgamma(n + 1) - math.lgamma(j + 1) - math.lgamma(n - j + 1)) / math.log(2) if j else 0.0
    return min(0.0, math.log2(max(tried, 1)) - crc * (1 + j) + ways)


__all__ = ["states", "search", "read", "Frame", "Found", "independent", "log2_chance"]
