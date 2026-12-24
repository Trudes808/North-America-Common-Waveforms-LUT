"""Reference transmitter of P25 phase 2 outbound, apart from the receiver: the I-ISCH words come from op25's list of code words (the receiver has sdrtrunk's
generator), the Reed-Solomon parity from the polynomial division of nacw/core/fec/rs.py (the receiver solves syndromes), the scrambler is a list of 44 cells, the
CRC a long division, and the layouts are written as op25 and sdrtrunk write them.

A traffic channel: twelve 30 ms timeslots a superframe, two logical channels, each in a call (MAC_PTT in FACCHs, then 4V 4V 4V 4V 2V voice bursts with their encryption sync, a
SACCH in slot 10 or 11), in hang time (FACCHs) or idle. Voice code words are random bits. H-DQPSK at 6000 sym/s, phase changes +-45 / +-135 degrees, through a raised cosine
of roll-off `ALPHA` (the standard's own filter is not known here: 1.0 gives the 9.8 kHz the emission designator states; the tests also use 0.35).
"""
from __future__ import annotations

import numpy as np

from ...core.fec.rs import ReedSolomon
from ...core.types import Payload
from ._base import Synth

RATE, SPS = 6000.0, 8
ALPHA = 1.0
RS = ReedSolomon(6, 0x43, 1, 1, 28)
# op25 p25p2_isch.cc: isch_map entries with one information bit set, and 0
WORD0 = 0x184229D461
ONE = {1: 0x18761451F6, 2: 0x181AE27E2F, 4: 0x18DF8A7510, 8: 0x1146A44F13, 16: 0x1A4A2E239E, 32: 0x1442F705EF, 64: 0x084D62C339}
DUID = {"4V": 0x00, "2V": 0x65, "SACCH-S": 0x39, "FACCH-S": 0x9A, "SACCH-U": 0xC6, "FACCH-U": 0xFF}
S_ISCH = 0x575D57F7FF


def n2b(v: int, n: int) -> list[int]:
    return [int(c) for c in f"{v:0{n}b}"]


def i_isch(channel: int, location: int, flag: int, count: int) -> list[int]:
    v, w = channel << 5 | location << 3 | flag << 2 | count, WORD0
    for b, c in ONE.items():
        if v & b:
            w ^= c ^ WORD0
    return n2b(w, 40)


def scrambler(wacn: int, sysid: int, nac: int, n: int = 4320) -> list[int]:
    cells = n2b(wacn, 20) + n2b(sysid, 12) + n2b(nac, 12)       # cells[0]: x^44
    out = []
    for _ in range(n):
        out.append(cells[0])
        cells = cells[1:] + [cells[0] ^ cells[10] ^ cells[24] ^ cells[29] ^ cells[35] ^ cells[40]]
    return out


def crc12(bits) -> list[int]:
    b = list(bits) + [0] * 12
    for i in range(len(bits)):
        if b[i]:
            for j, p in enumerate((1, 1, 0, 0, 0, 1, 0, 0, 1, 0, 1, 1, 1)):
                b[i + j] ^= p
    return [x ^ 1 for x in b[-12:]]


def hexbits(bits) -> list[int]:
    return [int("".join(map(str, bits[i: i + 6])), 2) for i in range(0, len(bits), 6)]


def insert_duid(body, name: str) -> list[int]:
    """312 bits -> 320 with the DUID's dibits at 0, 37, 122 and 159."""
    d = n2b(DUID[name], 8)
    return d[:2] + body[:72] + d[2:4] + body[72: 240] + d[4:6] + body[240:] + d[6:]


def mac_burst(octets, fast: bool, rng, scrambled: bool = True) -> list[int]:
    """A SACCH (21 octets) or FACCH (18) burst: PDU, CRC-12, Reed-Solomon, layout."""
    bits = [b for o in octets for b in n2b(o, 8)]
    h = hexbits(bits + crc12(bits))
    k, parity, zeros = (26, 19, 9) if fast else (30, 22, 5)
    assert len(h) == k
    cw = RS.encode([0] * zeros + h)[zeros:]
    code = [b for v in cw[: k + parity] for b in n2b(v, 6)]
    if fast:                                                     # 270 coded bits; the 42 bits in the middle of the burst are not the block's
        code = code[:134] + [int(v) for v in rng.integers(0, 2, 42)] + code[134:]
    return insert_duid(code, ("FACCH" if fast else "SACCH") + ("-S" if scrambled else "-U"))


def voice_burst(kind: str, ess, rng) -> list[int]:
    """4V: 24 ESS-B bits; 2V: 168 ESS-A bits, after two voice code words (random)."""
    body = [int(v) for v in rng.integers(0, 2, 312)]             # burst dibits 1-36, 38-121, 123-158
    at = 72 + 2 * (74 - 38)
    if kind == "4V":
        body[at: at + 24] = ess
    else:
        body[at: at + 168] = ess
    return insert_duid(body, kind)


def ess_words(algid: int, key: int, mi: list[int]) -> tuple[list[int], list[int]]:
    b = n2b(algid, 8) + n2b(key, 16) + [x for o in mi for x in n2b(o, 8)]
    h = hexbits(b)
    cw = RS.encode([0] * 19 + h)[19:]
    return [x for v in cw[:16] for x in n2b(v, 6)], [x for v in cw[16:] for x in n2b(v, 6)]


def dqpsk(bits, fs: float, alpha: float) -> np.ndarray:
    d = np.asarray(bits).reshape(-1, 2)
    step = np.where(d[:, 0] == 0, 1, -1) * np.where(d[:, 1] == 1, 3, 1) * np.pi / 4
    s = np.exp(1j * np.concatenate([[0.0], np.cumsum(step)]))
    sps = int(round(fs / RATE))
    up = np.zeros(len(s) * sps, dtype=np.complex128)
    up[::sps] = s
    t = np.arange(-6 * sps, 6 * sps + 1) / sps
    den = 1 - (2 * alpha * t) ** 2
    ok = np.abs(den) > 1e-9
    h = np.where(ok, np.sinc(t) * np.cos(np.pi * alpha * t) / np.where(ok, den, 1), np.pi / 4 * np.sinc(1 / (2 * alpha)))
    return np.convolve(up, h, mode="same").astype(np.complex64)


class P25Phase2Synth(Synth):
    """0.75 s of a phase 2 traffic channel at 48 kHz, starting anywhere in a superframe. SNR in the 12.5 kHz channel."""

    waveform_id = "p25_phase2_tdma_outbound"
    fs = 48e3
    fc_hz = 771.43125e6
    bw_hz = 12.5e3
    duration_s = 0.75
    max_f_off_hz = 3e3
    max_t_off_s = 0.02
    verify_min_snr_db = 10.0
    confirm_min_snr_db = 10.0
    alpha = ALPHA

    def frames(self, rng):
        wacn, sysid, nac = int(rng.integers(1, 1 << 20)), int(rng.integers(1, 1 << 12)), int(rng.integers(1, 1 << 12))
        seq = scrambler(wacn, sysid, nac)
        n = int(self.duration_s * RATE / 180)
        first, count = int(rng.integers(0, 12)), int(rng.integers(0, 4))
        chans = []
        for c in (0, 1):
            use = str(rng.choice(["voice", "voice", "voice", "hang", "idle"])) if c else "voice"
            algid = int(rng.choice([0x80, 0x80, 0x84, 0xAA]))
            key = 0 if algid == 0x80 else int(rng.integers(1, 1 << 16))
            mi = [0] * 9 if algid == 0x80 else [int(v) for v in rng.integers(0, 256, 9)]
            chans.append({"use": use, "algid": algid, "key": key, "mi": mi, "ess": ess_words(algid, key, mi), "v": int(rng.integers(0, 5)) if rng.random() < 0.6 else -2, "seen": 0})
        order = [0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 1, 0]
        bits, macs, algs, whole = [], [], set(), {0: 0, 1: 0}
        for i in range(n):
            s = (first + i) % 12
            c = chans[order[s]]
            bits += n2b(S_ISCH, 40) if s % 4 >= 2 else i_isch(s % 4, s // 4, 0, (count + (first + i) // 12) % 4)
            fast, pdu = s < 10, None
            op = 4 if c["use"] == "voice" else 6 if c["use"] == "hang" else 3
            if s < 10 and c["use"] == "voice" and c["v"] >= 0:
                k = c["v"] % 5
                c["v"] += 1
                b, a = c["ess"]
                c["seen"] = c["seen"] + 1 if k else 1
                burst = voice_burst("4V", b[24 * k: 24 * k + 24], rng) if k < 4 else voice_burst("2V", a, rng)
                if k == 4 and c["seen"] >= 4:
                    algs.add((c["algid"], c["key"]))
            else:
                if s < 10 and c["use"] == "voice":               # MAC_PTT twice, then voice
                    op, c["v"] = 1, c["v"] + 1
                rest = [int(v) for v in rng.integers(0, 256, 20)]
                pdu = [op << 5 | int(rng.integers(0, 5)) << 2] + rest
                if op == 1:
                    pdu[1:13] = c["mi"] + [c["algid"], c["key"] >> 8, c["key"] & 255]
                    algs.add((c["algid"], c["key"]))
                burst = mac_burst(pdu[:18] if fast else pdu, fast, rng)
                macs.append(op)
            at = 20 + 360 * s
            burst = [a ^ b for a, b in zip(burst, seq[at: at + 320])]
            d = n2b({True: DUID["FACCH-S"], False: DUID["SACCH-S"]}[fast] if pdu is not None else DUID["4V" if k < 4 else "2V"], 8)
            for p, j in zip((0, 37, 122, 159), range(0, 8, 2)):  # the DUID is not scrambled
                burst[2 * p: 2 * p + 2] = d[j: j + 2]
            bits += burst
        x = dqpsk(bits, self.fs, self.alpha)
        buf = np.zeros(int(self.duration_s * self.fs) + 60, dtype=np.complex64)
        buf[: min(len(x), len(buf))] = x[: len(buf)]
        return buf, {"kind": "+".join(c["use"] for c in chans), "wacn": f"{wacn:05X}", "system_id": f"{sysid:03X}", "nac": f"{nac:03X}", "macs": macs, "algs": sorted(algs),
                     "slots": n}

    def check(self, truth, d):
        f = d.fields
        if not (d.ok and all(f[k] == truth[k] for k in ("nac", "wacn", "system_id"))):
            return False
        got = {(a["algid"], a["key_id"]) for a in f["encryption_sync"]}
        if not got <= set(truth["algs"]):
            return False
        return d.payload == (Payload.UNKNOWN if not got else Payload.ENCRYPTED if any(a != 0x80 for a, _ in got) else Payload.CLEAR)


SYNTH = P25Phase2Synth()
