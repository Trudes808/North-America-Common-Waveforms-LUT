"""Reference transmitter of LoRa CSS: explicit-header frames with payload CRC, built along the transmit chain of
gr-lora_sdr (EPFL; lib/whitening, header, add_crc, hamming_enc, interleaver, gray_demap, modulate), written here from the
transmit-side equations so that it does not share code with the receiver (nacw/core/fec/lora.py works the receive side:
syndrome checks, deinterleaving, argmax - 1, s ^ (s >> 1)).

    payload bytes -> whitening (LFSR x^8+x^6+x^5+x^4+1 from 0xFF) -> nibbles, low first
    header nibbles: PL >> 4, PL & 15, CR << 1 | CRC, checksum (5 bits over the three) -> prepended; CRC-16 bytes
        (unwhitened, low byte first) appended
    Hamming: data_bin = nibble MSB first; p0 = d[3]^d[2]^d[1], p1 = d[2]^d[1]^d[0], p2 = d[3]^d[2]^d[0], p3 = d[3]^d[1]^d[0]
        (CR 4/5: p4 = d0^d1^d2^d3); codeword d[3] d[2] d[1] d[0] p0 p1 p2 p3 (MSB first), cut to 4 + CR bits; the
        first SF-2 codewords at CR 4/8
    interleaver: symbol bit j (MSB first) of symbol i = bit i of codeword (i - j - 1) mod sf_app; the header block (and
        low-data-rate blocks) carry SF-2 bits + a parity bit + a 0
    gray demap: value = gray-decode(v) + 1 mod 2^SF; chirp = base up-chirp cyclically shifted by value chips
    frame: n_pre up-chirps, sync word symbols ((sw >> 4) << 3) and ((sw & 15) << 3), 2.25 down-chirps, data
"""
from __future__ import annotations

import numpy as np

from ._base import Case, Synth, add_noise, frac_delay, on_power

SYNC_WORDS = (0x34, 0x12, 0x2B)


def tx_whitening(n: int) -> list[int]:
    out, r = [], 0xFF
    for _ in range(n):
        out.append(r)
        r = ((r << 1) & 0xFF) | (((r >> 7) ^ (r >> 5) ^ (r >> 4) ^ (r >> 3)) & 1)
    return out


def tx_crc(payload: bytes) -> int:
    crc = 0
    for byte in payload[:-2]:
        for k in range(8):
            if ((crc >> 15) & 1) != ((byte >> (7 - k)) & 1):
                crc = ((crc << 1) ^ 0x1021) & 0xFFFF
            else:
                crc = (crc << 1) & 0xFFFF
    return crc ^ (payload[-2] << 8) ^ payload[-1]


def tx_header(pl: int, cr: int, crc: bool) -> list[int]:
    n0, n1, n2 = pl >> 4, pl & 15, (cr << 1) | int(crc)
    bit = lambda x, k: (x >> k) & 1   # noqa: E731
    c4 = bit(n0, 3) ^ bit(n0, 2) ^ bit(n0, 1) ^ bit(n0, 0)
    c3 = bit(n0, 3) ^ bit(n1, 3) ^ bit(n1, 2) ^ bit(n1, 1) ^ bit(n2, 0)
    c2 = bit(n0, 2) ^ bit(n1, 3) ^ bit(n1, 0) ^ bit(n2, 3) ^ bit(n2, 1)
    c1 = bit(n0, 1) ^ bit(n1, 2) ^ bit(n1, 0) ^ bit(n2, 2) ^ bit(n2, 1) ^ bit(n2, 0)
    c0 = bit(n0, 0) ^ bit(n1, 1) ^ bit(n2, 3) ^ bit(n2, 2) ^ bit(n2, 1) ^ bit(n2, 0)
    return [n0, n1, n2, c4, (c3 << 3) | (c2 << 2) | (c1 << 1) | c0]


def tx_hamming(nib: int, cr: int) -> list[int]:
    d = [(nib >> 3) & 1, (nib >> 2) & 1, (nib >> 1) & 1, nib & 1]            # MSB first
    if cr == 1:
        return [d[3], d[2], d[1], d[0], d[0] ^ d[1] ^ d[2] ^ d[3]]
    p = [d[3] ^ d[2] ^ d[1], d[2] ^ d[1] ^ d[0], d[3] ^ d[2] ^ d[0], d[3] ^ d[1] ^ d[0]]
    return [d[3], d[2], d[1], d[0]] + p[:cr]


def tx_interleave(cws: list[list[int]], sf: int, sf_app: int, reduced: bool) -> list[int]:
    cw_len = len(cws[0])
    vals = []
    for i in range(cw_len):
        bits = [cws[(i - j - 1) % sf_app][i] for j in range(sf_app)]
        if reduced:
            bits = bits + [sum(bits) % 2, 0]
        v = 0
        for b in bits[:sf]:
            v = (v << 1) | b
        vals.append(v)
    return vals


def tx_gray_demap(v: int, sf: int) -> int:
    out = v
    for j in range(1, sf):
        out ^= v >> j
    return (out + 1) % (1 << sf)


def lora_symbols(payload: bytes, sf: int, cr: int, ldro: bool = False) -> list[int]:
    """Chirp values (cyclic shifts) of the data part of an explicit-header frame with CRC."""
    pl = len(payload)
    wh = tx_whitening(pl)
    w = bytes(b ^ x for b, x in zip(payload, wh))
    crc = tx_crc(payload)
    nibs = tx_header(pl, cr, True)
    for b in w:
        nibs += [b & 15, b >> 4]
    nibs += [crc & 15, (crc >> 4) & 15, (crc >> 8) & 15, (crc >> 12) & 15]
    syms = []
    k = 0
    first = True
    while k < len(nibs):
        sf_app = sf - 2 if (first or ldro) else sf
        c = 4 if first else cr
        block = nibs[k: k + sf_app]
        block = block + [0] * (sf_app - len(block))
        k += sf_app
        cws = [tx_hamming(n, c) for n in block]
        vals = tx_interleave(cws, sf, sf_app, first or ldro)
        syms += [tx_gray_demap(v, sf) for v in vals]
        first = False
    return syms


def chirp(sf: int, shift: int, os_: int, down: bool = False) -> np.ndarray:
    """One symbol at os_ samples per chip: the base up-chirp (-bw/2 .. +bw/2) cyclically shifted by `shift` chips."""
    M = 1 << sf
    t = np.arange(M * os_) / os_
    f = -0.5 + ((t + shift) % M) / M                                        # instantaneous frequency, cycles per chip
    ph = 2 * np.pi * np.cumsum(f) / os_                                     # continuous phase across the wrap
    x = np.exp(1j * ph)
    return np.conj(x) if down else x


def lora_frame(payload: bytes, sf: int, cr: int, sync_word: int, n_pre: int, os_: int, ldro: bool = False) -> np.ndarray:
    M = 1 << sf
    parts = [chirp(sf, 0, os_) for _ in range(n_pre)]
    parts += [chirp(sf, ((sync_word >> 4) & 15) << 3, os_), chirp(sf, (sync_word & 15) << 3, os_)]
    parts += [chirp(sf, 0, os_, down=True), chirp(sf, 0, os_, down=True), chirp(sf, 0, os_, down=True)[: M * os_ // 4]]
    parts += [chirp(sf, s, os_) for s in lora_symbols(payload, sf, cr, ldro)]
    return np.concatenate(parts).astype(np.complex64)


class LoraSynth(Synth):
    """One LoRa frame per case: BW 62.5 / 125 / 250 / 500 kHz, SF 7-11 (symbols up to 4.1 ms), CR 4/5-4/8, sync word
    0x34 / 0x12 / 0x2B, preamble 8 or 16, payload 6-30 random bytes with CRC (a LoRaWAN-like MHDR first), after a random
    lead-in. The box and the SNR reference band are the frame's BW."""

    waveform_id = "lora_us915"
    fs = 2e6
    fc_hz = 903.9e6
    bw_hz = 125e3
    max_f_off_hz = 10e3
    max_t_off_s = 0.05
    duration_s = 0.6
    verify_min_snr_db = 10.0
    confirm_min_snr_db = 10.0

    def draw(self, rng):
        bw = float(rng.choice([62.5e3, 125e3, 125e3, 250e3, 500e3]))
        sf_max = {62.5e3: 8, 125e3: 9, 250e3: 10, 500e3: 11}[bw]
        sf = int(rng.integers(7, sf_max + 1))
        return bw, sf

    def frames(self, rng, bw=None, sf=None):
        if bw is None:
            bw, sf = self.draw(rng)
        cr = int(rng.integers(1, 5))
        sw = int(rng.choice(SYNC_WORDS))
        n_pre = int(rng.choice([8, 16]))
        pl = int(rng.integers(6, 31))
        payload = bytes([int(rng.choice([0x40, 0x80, 0x00]))]) + bytes(rng.integers(0, 256, pl - 1, dtype=np.uint8).tolist())
        os_ = int(round(self.fs / bw))
        x = lora_frame(payload, sf, cr, sw, n_pre, os_)
        lead = np.zeros(int(rng.uniform(0.01, 0.05) * self.fs), dtype=np.complex64)
        tail = np.zeros(int(0.02 * self.fs), dtype=np.complex64)
        truth = {"bw": bw, "sf": sf, "cr": cr, "sync_word": sw, "preamble": n_pre, "payload_len": pl}
        return np.concatenate([lead, x, tail]), truth

    def case(self, rng, snr_db, f_off_hz=None, t_off_s=None):
        bw, sf = self.draw(rng)
        x, truth = self.frames(rng, bw, sf)
        p_on = on_power(x)
        f_off = float(rng.uniform(-self.max_f_off_hz, self.max_f_off_hz)) if f_off_hz is None else float(f_off_hz)
        t_off = float(rng.uniform(0.0, self.max_t_off_s)) if t_off_s is None else float(t_off_s)
        d = t_off * self.fs
        n_int = int(d)
        x = frac_delay(np.concatenate([x, np.zeros(8, dtype=np.complex64)]), d - n_int)
        x = np.concatenate([np.zeros(n_int, dtype=np.complex64), x])
        x = (x * np.exp(2j * np.pi * f_off * np.arange(len(x)) / self.fs)).astype(np.complex64)
        truth = dict(truth, f_off_hz=f_off, t_off_s=t_off)
        return Case(add_noise(x, self.fs, bw, snr_db, rng, p_on), self.fs, self.fc_hz, bw, truth, snr_db)

    def check(self, truth, d):
        f = d.fields
        return bool(d.ok and f.get("bw_hz") == truth["bw"] and f.get("sf") == truth["sf"]
                    and f.get("coding_rate") == f"4/{4 + truth['cr']}" and f.get("payload_len") == truth["payload_len"]
                    and f.get("sync_word") == f"0x{truth['sync_word']:02X}" and f.get("crc_ok"))


SYNTH = LoraSynth()
