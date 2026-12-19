"""Reference transmitter of Bluetooth BR/EDR (Classic) baseband packets on one hop channel.

Written from the Core 6.0 Vol 2 Part B text with bit-serial shift registers, independently of the receiver's tables
(the stage-2 file encodes the sync word with integer polynomial arithmetic and searches it by syndromes; the stage-3
file inverts the HEC with a lookup table): the sync word by long division over a bit array, the HEC, the CRC-16, the
whitening and the (15,10) FEC as the LFSRs of the specification's figures. tests/test_wf_bluetooth_classic.py checks
both paths against libbtbb (bluetooth_packet.c) values.

    access code   preamble 4 + sync word 64 + trailer 4 (ID packets: 68 bits, no trailer)
    header        LT_ADDR 3, TYPE 4, FLOW, ARQN, SEQN, HEC 8 (LFSR g = D^8+D^7+D^5+D^2+D+1 initialised with the UAP),
                  whitened (x^7 + x^4 + 1 initialised with CLK6-1 and a 1), then each bit sent three times
    payload       payload header + data + CRC-16 (CCITT, initialised with the UAP), whitened (the same register,
                  continuing), FEC 2/3 for DM / FHS; EDR: GFSK access code + header, 5 us guard, then pi/4-DQPSK
                  (2 Mbit/s) or 8DPSK (3 Mbit/s) symbols at 1 Msym/s, root-raised-cosine 0.4

SYNTH (BluetoothClassicSynth) is the test transmitter of the stage tests (nacw/synth/waveforms/_base.py): one piconet
seen on one 1 MHz channel (the slots the hop sequence puts there), master and slave packets at slot boundaries.
"""
from __future__ import annotations

import numpy as np

from .. import modulators as _sm
from ._base import Synth, place

G_SYNC = "10110000101011100010011110110101001"         # 0260534236651 octal: D^34 ... D^0 coefficients
PN_HEX = 0x83848D96BBCC54FC
GIAC = 0x9E8B33
SLOT_S = 625e-6
TYPE_NULL, TYPE_POLL, TYPE_FHS, TYPE_DM1, TYPE_DH1, TYPE_DH3 = 0, 1, 2, 3, 4, 11


def _pn_bits() -> np.ndarray:
    return np.array([(PN_HEX >> k) & 1 for k in range(64)], dtype=np.uint8)       # p0 first on air


def sync_word_bits(lap: int) -> np.ndarray:
    """Spec 6.3.3.1 step by step on bit arrays: a0..a23 = LAP, a24..a29 = Barker (001101 if a23 = 0 else 110010), XOR
    p34..p63, multiply by D^34 and divide by g(D) (long division), the remainder c0..c33 and the info bits a give the
    codeword, XOR p0..p63."""
    a = [(lap >> k) & 1 for k in range(24)]
    a += [0, 0, 1, 1, 0, 1] if a[23] == 0 else [1, 1, 0, 0, 1, 0]
    p = _pn_bits()
    x = np.array(a, dtype=np.uint8) ^ p[34:64]                                    # x0..x29
    g = np.array([int(c) for c in G_SYNC[::-1]], dtype=np.uint8)                 # g0..g34
    rem = np.zeros(64, dtype=np.uint8)
    rem[34:64] = x                                                                # x(D) D^34
    for deg in range(63, 33, -1):
        if rem[deg]:
            rem[deg - 34: deg + 1] ^= g
    cw = np.concatenate([rem[:34], x])
    return cw ^ p


def access_code(lap: int, trailer: bool = True) -> np.ndarray:
    s = sync_word_bits(lap)
    pre = np.array([s[0], 1 - s[0], s[0], 1 - s[0]], dtype=np.uint8)
    out = [pre, s]
    if trailer:
        out.append(np.array([1 - s[63], s[63], 1 - s[63], s[63]], dtype=np.uint8))
    return np.concatenate(out)


def whitening(clk: int, n: int) -> np.ndarray:
    """Spec 7.2: x^7 + x^4 + 1, positions 0..5 = CLK1..CLK6, position 6 = 1, output from position 6."""
    c = (int(clk) >> 1) & 0x3F
    r = [(c >> k) & 1 for k in range(6)] + [1]
    out = np.zeros(n, dtype=np.uint8)
    for i in range(n):
        o = r[6]
        out[i] = o
        r = [o, r[0], r[1], r[2], r[3] ^ o, r[4], r[5]]
    return out


def hec(bits10: np.ndarray, uap: int) -> np.ndarray:
    """Spec 7.1.1: LFSR g = D^8 + D^7 + D^5 + D^2 + D + 1, positions 0..7 initialised with UAP0..UAP7, the ten header
    bits shifted in, the eight HEC bits sent from position 7 down."""
    r = [(uap >> k) & 1 for k in range(8)]
    for b in bits10:
        fb = r[7] ^ int(b)
        r = [fb, r[0] ^ fb, r[1] ^ fb, r[2], r[3], r[4] ^ fb, r[5], r[6] ^ fb]
    return np.array(r[::-1], dtype=np.uint8)


def crc16(bits: np.ndarray, uap: int) -> np.ndarray:
    """Spec 7.1.2: LFSR g = D^16 + D^12 + D^5 + 1, positions 0..7 initialised with UAP0..UAP7 (8..15 zero), the
    payload bits shifted in, the 16 CRC bits sent from position 15 down."""
    r = [(uap >> k) & 1 for k in range(8)] + [0] * 8
    for b in bits:
        fb = r[15] ^ int(b)
        r = [fb] + r[:15]
        r[5] ^= fb
        r[12] ^= fb
    return np.array(r[::-1], dtype=np.uint8)


def fec23(bits: np.ndarray) -> np.ndarray:
    """Spec 7.5.2: (15,10) shortened Hamming, g = D^5 + D^4 + D^2 + 1; zero-padded to a multiple of 10 bits."""
    n = -(-len(bits) // 10) * 10
    b = np.zeros(n, dtype=np.uint8)
    b[: len(bits)] = bits
    out = []
    for i in range(0, n, 10):
        r = [0] * 5
        for x in b[i: i + 10]:
            fb = r[4] ^ int(x)
            r = [fb, r[0], r[1] ^ fb, r[2], r[3] ^ fb]
        out += [b[i: i + 10], np.array(r[::-1], dtype=np.uint8)]
    return np.concatenate(out)


def fec13(bits: np.ndarray) -> np.ndarray:
    return np.repeat(np.asarray(bits, dtype=np.uint8), 3)


def lsb_bits(v: int, n: int) -> list[int]:
    return [(int(v) >> k) & 1 for k in range(n)]


def header_bits(lt_addr: int, ptype: int, flow: int, arqn: int, seqn: int, uap: int, clk: int) -> np.ndarray:
    """The 54 header bits on air (whitened, rate 1/3) of one packet."""
    h10 = np.array(lsb_bits(lt_addr, 3) + lsb_bits(ptype, 4) + [flow, arqn, seqn], dtype=np.uint8)
    h18 = np.concatenate([h10, hec(h10, uap)])
    return fec13(h18 ^ whitening(clk, 18))


def payload_bits(ptype: int, uap: int, clk: int, rng, n_bytes: int | None = None, fhs: dict | None = None) -> np.ndarray:
    """Payload of an ACL packet (DM1, DH1, DH3) or of an FHS packet, on air (whitened, FEC where the type has it)."""
    w = whitening(clk, 18 + 2048 * 3)[18:]
    if ptype == TYPE_FHS:
        f = fhs or {}
        info = np.array(f["parity"] + lsb_bits(f["lap"], 24) + [0, 0, 0, 1, 0, 0] + lsb_bits(f["uap"], 8) + lsb_bits(f["nap"], 16)
                        + lsb_bits(f["cod"], 24) + lsb_bits(f["lt_addr"], 3) + lsb_bits(f["clk"] >> 2, 26) + [0, 0, 0], dtype=np.uint8)
        body = np.concatenate([info, crc16(info, uap)])
        return fec23(body ^ w[: len(body)])
    max_bytes = {TYPE_DM1: 17, TYPE_DH1: 27, TYPE_DH3: 183}[ptype]
    n = int(rng.integers(1, max_bytes + 1)) if n_bytes is None else int(n_bytes)
    llid = int(rng.choice([2, 3]))
    if ptype in (TYPE_DM1, TYPE_DH1):
        ph = lsb_bits(llid, 2) + [1] + lsb_bits(n, 5)
    else:
        ph = lsb_bits(llid, 2) + [1] + lsb_bits(n, 10) + [0, 0, 0]
    data = rng.integers(0, 2, 8 * n).astype(np.uint8)
    pl = np.concatenate([np.array(ph, dtype=np.uint8), data])
    body = np.concatenate([pl, crc16(pl, uap)])
    body = body ^ w[: len(body)]
    return fec23(body) if ptype == TYPE_DM1 else body


def gfsk(bits: np.ndarray, fs: float, h: float) -> np.ndarray:
    return _sm.cpm(bits.astype(np.float64) * 2 - 1, 1e6, fs, h, 0.5, 2)


def edr_tail(n_sym: int, fs: float, rng, order: int = 4) -> np.ndarray:
    """5 us guard (unmodulated carrier: the burst does not stop), then DPSK symbols (pi/4-DQPSK for order 4, 8DPSK for 8)
    at 1 Msym/s, RRC 0.4, unit power."""
    sps = int(round(fs / 1e6))
    if order == 4:
        dphi = rng.choice([np.pi / 4, 3 * np.pi / 4, -np.pi / 4, -3 * np.pi / 4], n_sym)
    else:
        dphi = rng.integers(0, 8, n_sym) * np.pi / 4
    sym = np.exp(1j * np.cumsum(dphi))
    up = np.zeros(n_sym * sps, dtype=np.complex128)
    up[::sps] = sym
    h = _sm.rrc(0.4, sps)
    x = np.convolve(up, h, mode="same")                    # symbol 0 at full amplitude at the guard's end
    x = x / np.sqrt(np.mean(np.abs(x) ** 2))
    return np.concatenate([np.ones(int(5e-6 * fs), dtype=np.complex64), x.astype(np.complex64)])


def packet_iq(lap: int, uap: int, clk: int, ptype: int, lt_addr: int, fs: float, h: float, rng, seqn: int = 0,
              edr: int = 0, fhs: dict | None = None) -> np.ndarray:
    """One packet's baseband (unit amplitude); edr = 0 (BR), 2 (2 Mbit/s) or 3 (3 Mbit/s, types 4 / 10 / 11 ...)."""
    bits = [access_code(lap), header_bits(lt_addr, ptype, 1, int(rng.integers(0, 2)), seqn, uap, clk)]
    if ptype in (TYPE_DM1, TYPE_DH1, TYPE_DH3, TYPE_FHS) and not edr:
        bits.append(payload_bits(ptype, uap, clk, rng, fhs=fhs))
    x = gfsk(np.concatenate(bits), fs, h)
    if edr:
        tail = edr_tail(int(rng.integers(40, 200)), fs, rng, 4 if edr == 2 else 8)
        x = np.concatenate([x, tail * x[-1] / abs(x[-1])])
    return x


def id_packet_iq(lap: int, fs: float, h: float) -> np.ndarray:
    return gfsk(access_code(lap, trailer=False), fs, h)


# ------------------------------------------------------------------------------------------ test transmitter
class BluetoothClassicSynth(Synth):
    """One piconet (random LAP / UAP / LT_ADDR, random master clock) seen on one hop channel for 0.2 s: 8-16 packets at
    slot boundaries (master in even slots, slave in odd), POLL / NULL, DM1, DH1, DH3, an FHS now and then, and with
    probability 0.3 a 2-DH1 or 3-DH1 EDR packet; GFSK h 0.28-0.35, BT 0.5, 1 Msym/s."""

    waveform_id = "bluetooth_classic"
    fs = 8e6
    fc_hz = 2441e6                     # hop channel 39 (the middle of the band); negatives use it
    bw_hz = 1.0e6
    max_f_off_hz = 40e3
    max_t_off_s = 2e-3
    verify_min_snr_db = 10.0
    confirm_min_snr_db = 10.0

    def frames(self, rng):
        dur = 0.2
        buf = np.zeros(int(dur * self.fs), dtype=np.complex64)
        lap = int(rng.integers(0, 1 << 24))
        while 0x9E8B00 <= lap <= 0x9E8B3F:
            lap = int(rng.integers(0, 1 << 24))
        uap, lt = int(rng.integers(0, 256)), int(rng.integers(1, 8))
        nap = int(rng.integers(0, 1 << 16))
        h = float(rng.uniform(0.28, 0.35))
        clk0 = int(rng.integers(0, 1 << 26)) * 4                  # CLK1-0 = 00 at slot 0 (a master slot)
        n_slots = int((dur - 0.004) / SLOT_S)
        slots, s = [], int(rng.integers(0, 6))
        while s < n_slots - 6 and len(slots) < 16:
            slots.append(s)
            s += int(rng.integers(3, 30))
        types, edr_n = [], 0
        for k, s in enumerate(slots):
            clk = clk0 + 2 * s
            r = rng.random()
            if k == 3:
                pt = TYPE_FHS
            elif r < 0.35:
                pt = int(rng.choice([TYPE_NULL, TYPE_POLL]))
            elif r < 0.6:
                pt = TYPE_DM1
            elif r < 0.85:
                pt = TYPE_DH1
            else:
                pt = TYPE_DH3
            edr = 0
            if pt == TYPE_DH1 and rng.random() < 0.3:
                edr = int(rng.choice([2, 3]))
                pt = TYPE_DH1 if edr == 2 else 8                     # 2-DH1 shares DH1's code, 3-DH1 DV's
                edr_n += 1
            fhs = None
            if pt == TYPE_FHS:
                sw = sync_word_bits(lap)
                fhs = {"parity": [int(b) for b in sw[:34]], "lap": lap, "uap": uap, "nap": nap, "cod": 0x240404, "lt_addr": lt, "clk": clk}
            x = packet_iq(lap, uap, clk, pt, lt, self.fs, h, rng, seqn=k & 1, edr=edr, fhs=fhs)
            place(buf, x, self.fs, 0.001 + s * SLOT_S)
            types.append(pt)
        return buf, {"lap": lap, "uap": uap, "nap": nap, "lt_addr": lt, "clk0": clk0, "n_packets": len(slots), "types": types,
                     "edr_packets": edr_n, "h": h}

    def check(self, truth, d):
        f = d.fields
        if not d.ok or f"{truth['lap']:06X}" not in f.get("laps", []):
            return False
        u = f.get("uap", {}).get(f"{truth['lap']:06X}")             # "D5", or "D5|03" while CLK6 is unresolved
        return u is None or f"{truth['uap']:02X}" in u.split("|")


SYNTH = BluetoothClassicSynth()
