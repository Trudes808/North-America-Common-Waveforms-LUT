"""Reference transmitter of HD Radio FM (NRSC-5 hybrid, service mode MP1): a mono analog FM host (no 19 kHz pilot, no
RDS) with both primary main digital sidebands carrying the system control data sequence and SIS PDUs on PIDS.

Written from the documents, NOT from the receiver's code path (nacw/core/dsp/nrsc5.py, nacw/core/fec/nrsc5_pids.py):
every step below is its own implementation, and the conventions the documents leave open were settled on the real
Austin captures (2026-11-10 sweep, see tests/test_wf_hd_radio_fm.py):
  * SIS PDU (1020s 4, Table 5-1 FM schedule "station name <= 4 characters, EA not active"): Type 0, Ext, MSG IDs and
    payloads MSB first, reserved / time-locked / ADV ALFN bits 64..67, CRC in bits 68..79. The CRC is the one on air
    (gr-nrsc5 sis_encoder_impl.cc: a 16-bit CRC, x^16 + x^11 + x^3 + x + 1, truncated to 12 bits, XOR 0x955), computed
    here bit-serially MSB-first on the reversed bit order (an LFSR form, not the receiver's remainder form).
  * L2 -> L1 bit order: the bits of every byte are reversed (gr-nrsc5 encode_l2_pdu reverse_bytes; confirmed on air:
    the 1020s text "bit 0 is the first bit interleaved" does not decode).
  * Scrambler (1011s 8.2): P(x) = 1 + x^2 + x^11, reset to 0111 1111 111 per transfer frame, as the recurrence
    s[m] = s[m - 2] ^ s[m - 11] over the register contents.
  * Convolutional code (1011s 9.3, Table 9-2, Figure 9-4): K = 7, 133 / 171 / 165 octal (MSB taps the current bit),
    tail-biting (register preloaded with the last 6 bits), punctured [1 1; 1 1; 1 0], serial g1 g2 g3 g1 g2.
  * Interleaver II into the PM matrix (1011s 10.2.4, Tables 10-17 / 10-18): partition v[i mod 20], block BC,
    k = (i div 20) mod 10 + 1142, row 11k mod 32, column (11k + k div 288) mod 36. The other PM positions (P1 audio) are
    random bits.
  * Subcarrier mapping (1011s 12.2-12.3, Tables 12-1, 12-15, 12-18, 12-19, 12-24): interleaver partitions 0..9 on
    -545 + 19p .. -528 + 19p, 10..19 on 357 + 19q .. 374 + 19q; column pair (2j, 2j+1) = (I, Q), bit 1 -> +1;
    reference columns 0..10 and 50..60 at -546 + 19c / 356 + 19(c - 50), BPSK 0 -> -1-j, 1 -> 1+j.
  * System control (1011s 11.2-11.3, Table 11-1 / 11-3): sync 0110010, SCI 0, parity, Sync3 1, RSID, ASM1 0, parity,
    Sync2 0, reserved 0, BC, parity, Sync1:0 11, ASM0 1, reserved 0, PSMI 000001 (MP1), parity; differential
    encoding from state 0 in every block.
  * OFDM (1011s 13.2): y_n(t) = h(t - nTs) sum_k X[k] exp(j 2 pi df (k - 546)(t - nTs)), h = sin / flat / cos ramps
    over alpha T = 112 samples; 744187.5 Sa/s; pulses do not overlap. Up-conversion (1011s 14.2.2) with
    exp(-j 2 pi fc t): the complex baseband a receiver sees is the conjugate of y.
  * Level: the two sidebands together sit `dbc` (uniform -20 .. -14 dBc, 47 CFR 73.404) below the host's power.
SNR (nacw.synth.waveforms._base): of the whole emission (host + sidebands) over bw_hz = 400 kHz; the per-subcarrier SNR
of the digital part is then about SNR + dBc + 4.6 dB (382 subcarriers of 363 Hz in 400 kHz).
"""
from __future__ import annotations

import math

import numpy as np
from scipy import signal as sps

from ._base import Synth

FS_HD = 1488375.0 / 2.0                   # 2048 x 1488375 / 4096
N_FFT, N_CP = 2048, 112
N_SYM = N_FFT + N_CP
SYM_PER_BLOCK = 32

V_PM = (10, 2, 18, 6, 14, 8, 16, 0, 12, 4, 11, 3, 19, 7, 15, 9, 17, 1, 13, 5)
GENERATORS = (0o133, 0o171, 0o165)
CHAR5 = {c: i for i, c in enumerate("ABCDEFGHIJKLMNOPQRSTUVWXYZ")}
CHAR5[" "] = 26
PAYLOAD = {0: 32, 1: 22, 2: 58, 4: 27, 5: 58, 6: 27, 7: 22, 8: 58}
SCHEDULE = {0: (1, 0), 1: (6, 6), 2: (1, 0), 3: (8,), 4: (1, 0), 5: (6, 6), 6: (1, 0), 7: (4, 4), 8: (5,),
            9: (1, 0), 10: (6, 6), 11: (2,), 12: (7, 0), 13: (5,), 14: (1, 0), 15: (6, 6)}


# ------------------------------------------------------------------------------------------ SIS PDU (1020s)
def _put(bits: list, value: int, n: int) -> None:
    for i in range(n - 1, -1, -1):
        bits.append((int(value) >> i) & 1)


def _payload(mid: int, st: dict, rng, second: bool = False) -> list:
    b: list = []
    if mid == 0:
        _put(b, st["country_code"], 10)
        _put(b, 0, 3)
        _put(b, st["facility_id"], 19)
    elif mid == 1:
        for c in st["call_sign"]:
            _put(b, CHAR5[c], 5)
        _put(b, 1, 2)                                                     # "-FM"
    elif mid == 2:
        txt = (st["long_name"] + "\0" * 7)[:7]
        _put(b, 0, 3)                                                     # last frame 0: one frame
        _put(b, 0, 3)
        for ch in txt:
            _put(b, ord(ch) & 0x7F, 7)
        _put(b, 0, 3)
    elif mid == 4:
        hi = 0 if second else 1
        val = int(round((st["lat"] if hi else st["lon"]) * 8192)) & ((1 << 22) - 1)
        _put(b, hi, 1)
        _put(b, val, 22)
        _put(b, (st["alt_units"] >> (4 if hi else 0)) & 0xF, 4)
    elif mid == 5:                                                        # station message: random content
        _put(b, int(rng.integers(0, 1 << 29)), 29)
        _put(b, int(rng.integers(0, 1 << 29)), 29)
    elif mid == 6:
        prog = 1 if second else 0
        _put(b, 0, 2)                                                     # audio
        _put(b, 0, 1)                                                     # public
        _put(b, prog, 6)
        _put(b, st["program_type"] if prog == 0 else 1, 8)
        _put(b, 0, 5)
        _put(b, 0, 5)
    elif mid == 7:
        _put(b, 3, 6)
        _put(b, 0x0F00, 16)
    elif mid == 8:                                                        # slogan, frame 0
        _put(b, 0, 4)
        _put(b, 1, 1)
        _put(b, 0, 3)
        _put(b, 0, 3)
        txt = (st["slogan"] + " " * 5)[:5]
        _put(b, len(st["slogan"]), 7)
        for ch in txt:
            _put(b, ord(ch), 8)
    assert len(b) == PAYLOAD[mid], (mid, len(b))
    return b


def crc_onair(bits68) -> int:
    """gr-nrsc5's SIS CRC, as an MSB-first LFSR over the reversed message (bit 67 first) with x^16 + x^11 + x^3 + x + 1,
    16 flush steps, bits 15..4 of the remainder, XOR 0x955."""
    reg = 0
    for i in list(range(67, -1, -1)) + [None] * 16:
        fb = (reg >> 15) & 1
        reg = ((reg << 1) & 0xFFFF) | (0 if i is None else int(bits68[i]))
        if fb:
            reg ^= 0x080B                                                 # x^11 + x^3 + x + 1
    out = 0
    for m in range(12):
        out = (out << 1) | ((reg >> (4 + m)) & 1)
    return out ^ 0x955


def sis_pdu(block: int, st: dict, alfn: int, rng) -> np.ndarray:
    msgs = SCHEDULE[block]
    b: list = [0, 1 if len(msgs) == 2 else 0]
    for i, mid in enumerate(msgs):
        _put(b, mid, 4)
        b += _payload(mid, st, rng, second=(i == 1 and msgs[0] == mid))
    b += [0] * (64 - len(b))
    b += [0, 1]                                                           # reserved, time locked
    _put(b, (alfn >> (2 * block)) & 3, 2)
    _put(b, crc_onair(b[:68]), 12)
    return np.array(b, dtype=np.uint8)


# ------------------------------------------------------------------------------------------ L1 channel coding
def scramble(bits: np.ndarray) -> np.ndarray:
    s = [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0]                                 # state 0111 1111 111, s[0] = rightmost
    for m in range(11, 11 + len(bits)):
        s.append(s[m - 2] ^ s[m - 11])
    return (np.asarray(bits, dtype=np.uint8) ^ np.array(s[11:], dtype=np.uint8)).astype(np.uint8)


def conv_2_5(bits: np.ndarray) -> np.ndarray:
    """Tail-biting K = 7 rate 1/3 mother code punctured to 2/5 (g1 g2 g3 for even inputs, g1 g2 for odd ones)."""
    b = [int(x) for x in bits]
    hist = b[-6:]                                                         # oldest .. newest
    out = []
    for i, u in enumerate(b):
        reg = [u] + hist[::-1]                                            # current, previous, ..., 6 back
        for gi, g in enumerate(GENERATORS):
            if i % 2 == 1 and gi == 2:
                continue
            taps = [(g >> (6 - t)) & 1 for t in range(7)]
            out.append(sum(r & t for r, t in zip(reg, taps)) & 1)
        hist = hist[1:] + [u]
    return np.array(out, dtype=np.uint8)


def interleave_pids(coded200: np.ndarray, pm_block: np.ndarray) -> None:
    """Interleaver II of one PIDS frame into a (32, 720) PM block (in place)."""
    for i in range(200):
        part = V_PM[i % 20]
        k = (i // 20) % 10 + 365440 // 320
        row = (k * 11) % 32
        col = (k * 11 + k // 288) % 36
        pm_block[row, 36 * part + col] = coded200[i]


def scd_column(rsid: int, bc: int, psmi: int = 1) -> np.ndarray:
    """Differentially encoded primary system control sequence of one reference column for one block (32 bits)."""
    r = [0, 1, 1, 0, 0, 1, 0, 0, 0, 1, (rsid >> 1) & 1, rsid & 1, 0]
    r.append(r[10] ^ r[11] ^ r[12])
    r += [0, 0, (bc >> 3) & 1, (bc >> 2) & 1, (bc >> 1) & 1, bc & 1]
    r.append(r[16] ^ r[17] ^ r[18] ^ r[19] ^ r[15])
    r += [1, 1, 1, 0] + [(psmi >> (5 - i)) & 1 for i in range(6)]
    r.append(sum(r[23:31]) & 1)
    out, state = [], 0
    for x in r:
        state ^= x
        out.append(state)
    return np.array(out, dtype=np.uint8)


RSID_TABLE = {0: 2, 1: 1, 2: 0, 3: 3, 4: 2, 5: 1, 6: 0, 7: 3, 8: 2, 9: 1, 10: 0,                 # 1011s Table 11-3
              50: 0, 51: 1, 52: 2, 53: 3, 54: 0, 55: 1, 56: 2, 57: 3, 58: 0, 59: 1, 60: 2}
REF_SC = {c: (-546 + 19 * c if c <= 10 else 356 + 19 * (c - 50)) for c in RSID_TABLE}            # Table 12-24 MP1


def _pulse() -> np.ndarray:
    i = np.arange(N_SYM, dtype=np.float64)
    t, aT = i, float(N_CP)
    h = np.where(t < aT, np.cos(0.5 * np.pi * (aT - t) / aT), 1.0)
    return np.where(t >= N_FFT, np.cos(0.5 * np.pi * (N_FFT - t) / aT), h)


def mono_fm(n: int, fs: float, rng, dev_hz: float = 75e3) -> np.ndarray:
    """Analog FM host: band-limited noise audio (15 kHz), pre-emphasis-free, peak deviation dev_hz; no pilot, no RDS."""
    a = rng.standard_normal(n + 2000)
    h = sps.firwin(401, 15e3, fs=fs)
    a = np.convolve(a, h, mode="same")[1000: 1000 + n]
    a /= max(np.percentile(np.abs(a), 99.9), 1e-9)
    a = np.clip(a, -1.0, 1.0)
    ph = 2 * np.pi * dev_hz * np.cumsum(a) / fs
    return np.exp(1j * ph).astype(np.complex64)


class HdRadioFmSynth(Synth):
    """One FM station on 98.1 MHz: mono analog host + MP1 digital sidebands (-20 .. -14 dBc) with SIS on PIDS, 0.75 s,
    starting at a random symbol of a random L1 block."""

    waveform_id = "hd_radio_fm"
    fs = FS_HD
    fc_hz = 98.1e6
    bw_hz = 400e3
    duration_s = 0.75
    max_f_off_hz = 2e3
    max_t_off_s = 0.05
    verify_min_snr_db = 10.0
    confirm_min_snr_db = 20.0

    def frames(self, rng, dbc: float | None = None, host: bool = True):
        call = ("K" if rng.random() < 0.5 else "W") + "".join(chr(65 + int(c)) for c in rng.integers(0, 26, 3))
        st = {"call_sign": call, "country_code": (20 << 5) | 18, "facility_id": int(rng.integers(1, 1 << 19)),
              "long_name": (call + " HD1")[:7], "slogan": call[:4], "program_type": int(rng.integers(1, 31)),
              "lat": float(rng.uniform(29.5, 31.0)), "lon": float(rng.uniform(-98.5, -97.0)),
              "alt_units": int(rng.integers(0, 256))}
        dbc = float(rng.uniform(-20.0, -14.0)) if dbc is None else float(dbc)
        n_sym = int(math.ceil(self.duration_s * self.fs / N_SYM))
        s_off = int(rng.integers(0, SYM_PER_BLOCK))                       # first symbol's row in its block
        bc0 = int(rng.integers(0, 16))
        alfn = int(rng.integers(0, 1 << 30))
        n_blk = (s_off + n_sym + SYM_PER_BLOCK - 1) // SYM_PER_BLOCK
        pulse = _pulse()
        cols = sorted(RSID_TABLE)
        X_rows = []
        for blk in range(n_blk):
            bc = (bc0 + blk) % 16
            pdu = sis_pdu(bc, st, alfn, rng)
            coded = conv_2_5(scramble(pdu.reshape(-1, 8)[:, ::-1].reshape(-1)))
            pm = rng.integers(0, 2, (SYM_PER_BLOCK, 720)).astype(np.uint8)
            interleave_pids(coded, pm)
            R = {c: scd_column(RSID_TABLE[c], bc) for c in cols}
            for row in range(SYM_PER_BLOCK):
                X = np.zeros(1093, dtype=np.complex128)                  # index k + 546
                for p in range(20):
                    start = -545 + 19 * p if p < 10 else 357 + 19 * (p - 10)
                    I = pm[row, 36 * p: 36 * p + 36: 2].astype(np.float64)
                    Q = pm[row, 36 * p + 1: 36 * p + 36: 2].astype(np.float64)
                    X[start + 546: start + 546 + 18] = (2 * I - 1) + 1j * (2 * Q - 1)
                for c in cols:
                    X[REF_SC[c] + 546] = (2.0 * R[c][row] - 1.0) * (1 + 1j)
                X_rows.append(X)
        X_all = np.array(X_rows)[s_off: s_off + n_sym]                    # (n_sym, 1093)
        buf = np.zeros((n_sym, N_FFT), dtype=np.complex128)
        k = np.arange(-546, 547)
        buf[:, k % N_FFT] = X_all
        s = np.fft.ifft(buf, axis=1) * N_FFT                              # sum_k X[k] exp(j 2 pi k i / 2048)
        y = (s[:, np.arange(N_SYM) % N_FFT] * pulse[None, :]).reshape(-1)
        dig = np.conj(y)                                                  # inverted up-conversion
        n = len(dig)
        p_dig = float(np.mean(np.abs(dig) ** 2))
        if host:
            x = mono_fm(n, self.fs, rng).astype(np.complex128)
            x = x + dig * math.sqrt(10 ** (dbc / 10) / p_dig)
        else:
            x = dig / math.sqrt(p_dig)
        truth = {"call_sign": call, "facility_id": st["facility_id"], "country": "US", "psmi": 1, "dbc": dbc,
                 "bc_first_block": bc0, "first_row": s_off, "program_type": st["program_type"],
                 "latitude": round(st["lat"], 3), "long_name": st["long_name"]}
        return x.astype(np.complex64), truth

    def check(self, truth, d):
        """ok, at least one identity field decoded, and every decoded identity field equals the truth."""
        if not d.ok:
            return False
        f = d.fields
        pairs = [("call_sign", truth["call_sign"]), ("facility_id", truth["facility_id"]), ("country", truth["country"])]
        seen = [(f[k], v) for k, v in pairs if k in f]
        prog = f.get("audio_programs", {}).get(0)
        if prog is not None:
            seen.append((prog["type"], truth["program_type"]))
        return bool(seen) and all(a == b for a, b in seen)


SYNTH = HdRadioFmSynth()
