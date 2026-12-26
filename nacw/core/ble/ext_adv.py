"""Bluetooth LE advertising beyond the legacy packets of channels 37 to 39: the extensions of Bluetooth 5 on the secondary channels (0 to 36) at LE 1M and LE 2M, and LE Coded (S = 8 and S = 2) on all 40.

    st = pk.state(X, nv, fs, PLAN)                   # nacw/core/dsp/fsk_packets.py: bursts, soft symbols at 1 and 2 Msym/s
    hits = search(st, channels)                      # per row: preamble + advertising access address 0x8E89BED6 in each of the three PHYs
    pdus(st, hits, channels)                         # reads each packet: h["pdu"] = header + payload when its CRC-24 holds, h["s"] = 8 or 2 for a coded one

A format that rides on such packets (a long-range identification message, a beacon) takes `pdus`' octets and `payload()`; `summary()` says what an extended advertising PDU holds without saying whose it is.

LE Coded (Core 6.0 Vol 6 Part B 2.2, 3.3): preamble of 80 symbols, 00111100 ten times; FEC block 1, always S = 8: access address 32, coding indicator 2 (0: S = 8, 1: S = 2), 3 zeros; FEC block 2: PDU, CRC, 3
zeros. Code of rate 1/2, K = 4, G0 = 1 + x + x2 + x3 first, then G1 = 1 + x2 + x3; at S = 8 each coded bit is sent as 0011 (0) or 1100 (1), at S = 2 as it is. PDU and CRC are whitened before the code.
"""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

from ..dsp import fsk_packets as pk
from ..fec.viterbi_batch import viterbi_batch
from . import adv_phy
from .le_phy import whitening

PLAN = pk.Plan(8e6, (pk.Mode("1M", 8, 8, 0.75e6), pk.Mode("2M", 4, 4, 1.3e6)), pre_cut=1.4e6, smooth_s=12e-6, min_len_s=60e-6, gap_s=12e-6, margin_db=3.0, lag_piece=4096)
K, GENS = 4, (0o17, 0o13)
MAX_ERR = {"1M": 2, "2M": 2, "Coded": 84}
WIDTH_HZ = {"1M": 1.0e6, "2M": 2.0e6, "Coded": 1.0e6}
OFFSETS = (0, -1, 1)
MAX_OFFSET_HZ = 0.35e6                      # further off, a packet is another channel's (they are 2 MHz apart; the tolerance is 150 kHz)


def encode(bits) -> np.ndarray:
    """Coded bits (2 a bit) from state 0."""
    out, s = [], [0, 0, 0]
    for b in bits:
        b = int(b)
        out += [b ^ s[0] ^ s[1] ^ s[2], b ^ s[1] ^ s[2]]
        s = [b, s[0], s[1]]
    return np.array(out, dtype=np.uint8)


def _alternating(first_bit: int, n: int) -> np.ndarray:
    return np.array([(i + first_bit + (n % 2)) % 2 for i in range(n)], dtype=np.uint8)


@lru_cache(maxsize=1)
def patterns() -> dict:
    aa = adv_phy.AA_BITS.astype(np.uint8)
    coded = np.repeat(encode(aa), 4) ^ np.tile([0, 0, 1, 1], 64).astype(np.uint8)              # 0 -> 0011, 1 -> 1100
    return {"1M": np.concatenate([_alternating(int(aa[0]), 8), aa]), "2M": np.concatenate([_alternating(int(aa[0]), 16), aa]),
            "Coded": np.concatenate([np.tile([0, 0, 1, 1, 1, 1, 0, 0], 10), coded]).astype(np.uint8)}


@lru_cache(maxsize=512)
def log10_p(phy: str, e: int) -> float:
    """log10 of the chance that random bits come within e errors of a PHY's pattern, once for each number of errors allowed."""
    n = len(patterns()[phy])
    e = min(int(e), n)
    return math.log10(sum(math.comb(n, i) for i in range(e + 1))) - n * math.log10(2) + math.log10(MAX_ERR[phy] + 1) * (phy == "Coded")


TYPES = (3, 5, 7, 8)                        # AUX_SCAN_REQ, AUX_CONNECT_REQ, everything extended, AUX_CONNECT_RSP (Core 6.0 Vol 6 Part B 2.3)
END_S = 20e-6                               # the packet ends within this of its burst's end


def header_log10_p(phy: str) -> float:
    """A header of an allowed type whose length ends the packet with its burst: the chance on random bits."""
    rate = 2e6 if phy == "2M" else 1e6
    return math.log10(len(TYPES) / 16 * (int(2 * END_S * rate / 8) + 1) / 256)


def term(h: dict) -> float:
    """log10 p of a packet as it was found."""
    if h["phy"] == "Coded":
        return log10_p("Coded", h["n_err"])
    return log10_p(h["phy"], h["n_err"]) + math.log10(MAX_ERR[h["phy"]] + 1) + header_log10_p(h["phy"])


def windows(st: pk.State, row: int, primary: bool) -> int:
    n = 0
    for phy in ("Coded",) if primary else ("1M", "2M", "Coded"):
        n += st.windows(row, PLAN.mode("1M" if phy == "Coded" else phy), len(patterns()[phy]))
    return n


def search(st: pk.State, channels: list) -> list[list[dict]]:
    """Per row the packets, by time: {phy, mode, sample, n_err, burst}. An uncoded one counts only with a header of an allowed type that ends it with its burst. On a primary channel only LE Coded: the legacy packets there are bluetooth_le's."""
    p = patterns()
    out: list = [[] for _ in channels]
    for phy in ("1M", "2M", "Coded"):
        mode = "1M" if phy == "Coded" else phy
        if phy != "Coded" and all(c >= 37 for c in channels):
            continue
        for r, hs in enumerate(pk.find(st, {mode: (p[phy][None, :], MAX_ERR[phy])}, sep=40)):
            for h in hs:
                if (phy == "Coded" or channels[r] < 37) and abs(st.carrier(r, mode, h["burst"])) <= MAX_OFFSET_HZ:
                    out[r].append(dict(h, phy=phy))
    asks = [(r, h) for r, hs in enumerate(out) for h in hs if h["phy"] != "Coded"]
    for (r, h), v in zip(asks, pk.read(st, [(r, h["mode"], h["sample"] + len(p[h["phy"]]) * st.plan.mode(h["mode"]).sps, 16) for r, h in asks])):
        b = (np.nan_to_num(v) > 0).astype(np.uint8) ^ whitening(channels[r])[:16]
        end = h["sample"] / st.fs + (len(p[h["phy"]]) + 40 + 8 * _bits_value(b[8:])) / (2e6 if h["phy"] == "2M" else 1e6)
        h["header"] = _bits_value(b[:4]) in TYPES and abs(end - st.end[r][h["burst"]] / st.fs) <= END_S
    out = [[h for h in hs if h.get("header", True)] for hs in out]                       # a legacy packet's header, whitened for a primary channel, does not fit
    for hs in out:
        hs.sort(key=lambda h: (h["sample"], h["phy"]))
    return out


def _bits_value(b) -> int:
    return int(sum(int(x) << k for k, x in enumerate(b)))


def _checked(d: np.ndarray, channel: int) -> bytes | None:
    """The PDU at the front of the whitened bits d when its CRC-24 holds."""
    if len(d) < 40:
        return None
    w = whitening(channel)
    n = 16 + 8 * _bits_value((d[8:16] ^ w[8:16]))
    if n + 24 > len(d):
        return None
    x = d[: n + 24] ^ w[: n + 24]
    return adv_phy.bits_lsb_to_bytes(x[:n]) if x[:n].any() and adv_phy.crc_ok(x[:n], x[n:]) else None


def pdus(st: pk.State, hits: list, channels: list) -> int:
    """Reads every packet into its hit (`pdu`, `s`, `offset`); returns the checks made. Uncoded packets at three places of a phase, coded ones at one."""
    asks, who = [], []
    for r, hs in enumerate(hits):
        for h in hs:
            m, L = st.plan.mode(h["mode"]), len(patterns()[h["phy"]])
            left = int((st.end[r][h["burst"]] + 12e-6 * st.fs - h["sample"]) // m.sps) - L
            h.update(pdu=None, s=None)
            if h["phy"] == "Coded":
                if left >= 40 + 88:                        # CI, TERM1 and the shortest PDU at S = 2
                    asks.append((r, h["mode"], h["sample"] + L * m.sps, min(left, 40 + 8 * (8 * 257 + 27))))
                    who.append((r, h, 0))
            elif left >= 40:
                for o in OFFSETS:
                    asks.append((r, h["mode"], h["sample"] + L * m.sps + o * m.step, min(left, 16 + 8 * 255 + 24)))
                    who.append((r, h, o))
    tried, coded = 0, []
    for (r, h, o), v in zip(who, pk.read(st, asks)):
        v = np.nan_to_num(v)
        if h["phy"] == "Coded":
            coded.append((r, h, v))
        elif h["pdu"] is None:
            tried += 1
            h["pdu"] = _checked((v > 0).astype(np.uint8), channels[r])
            h["offset"] = o
    # coded: CI and TERM1 end the first block, decided between the two words it can hold
    aa = adv_phy.AA_BITS.astype(np.uint8)
    for r, h, v in coded:
        q = v[:40].reshape(10, 4) @ np.array([-1.0, -1.0, 1.0, 1.0])                          # positive: coded bit 0 (sent as 0011)
        best = None
        for s8, ci in ((8, (0, 0)), (2, (1, 0))):
            c = encode(np.concatenate([aa, ci, (0, 0, 0)]))[-10:]
            best = max(best or (-np.inf, 8), (float(((1 - 2.0 * c) * q).sum()), s8))
        h["s"] = best[1]
        x = v[40:]
        llr = x[: len(x) // 4 * 4].reshape(-1, 4) @ np.array([-1.0, -1.0, 1.0, 1.0]) if best[1] == 8 else -x
        T = len(llr) // 2
        if T < 43:
            continue
        head, _, _ = viterbi_batch(np.asarray(llr[None, : 2 * min(T, 40)], dtype=np.float32), min(T, 40), K=K, gens=GENS)       # the header, to know the length
        w = whitening(channels[r])
        n = 16 + 8 * _bits_value(np.asarray(head)[0][8:16] ^ w[8:16]) + 24 + 3
        if n > T:
            continue
        b, _, _ = viterbi_batch(np.asarray(llr[None, : 2 * n], dtype=np.float32), n, end=np.array([n]), K=K, gens=GENS)
        tried += 1
        h["pdu"] = _checked(np.asarray(b)[0][: n - 3].astype(np.uint8), channels[r])
    return tried


# ------------------------------------------------------------------------------------------------ what a PDU holds
MODES = {0: "not connectable", 1: "connectable", 2: "scannable", 3: "reserved"}
FLAGS = ("AdvA", "TargetA", "CTEInfo", "AdvDataInfo", "AuxPtr", "SyncInfo", "TxPower")
SIZE = {"AdvA": 6, "TargetA": 6, "CTEInfo": 1, "AdvDataInfo": 2, "AuxPtr": 3, "SyncInfo": 18, "TxPower": 1}


def split(pdu: bytes) -> tuple[int, list[str], bytes]:
    """(advertising mode, the fields of the extended header that are present, the advertising data) of a PDU of type 7 (Core 6.0 Vol 6 Part B 2.3.4)."""
    if len(pdu) < 3 or pdu[0] & 0xF != 7:
        return 0, [], b""
    n, mode = pdu[2] & 0x3F, pdu[2] >> 6
    ext = pdu[3: 3 + n]
    here = [f for k, f in enumerate(FLAGS) if ext and ext[0] >> k & 1]
    return mode, here if 1 + sum(SIZE[f] for f in here) <= max(n, 1) else [], pdu[3 + n:]


def payload(pdu: bytes) -> bytes:
    """The advertising data (AD structures, nacw/core/ble/adv_data.parse_ad) of an extended advertising PDU."""
    return split(pdu)[2]


__all__ = ["PLAN", "search", "pdus", "split", "payload", "patterns", "encode", "log10_p", "term", "windows"]
