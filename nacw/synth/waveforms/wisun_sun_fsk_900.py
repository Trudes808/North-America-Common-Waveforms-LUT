"""Reference transmitter of IEEE 802.15.4 SUN FSK, apart from the receiver: the PN9 sequence from its recurrence (each bit the XOR of those 9 and 4 before it, CC1101 byte order 0xFF 0xE1 0x1D
..), the CRCs bit-serial on the bits as they are sent, Gaussian FSK (BT 0.5) of the North American modes 1b, 2a, 3, 4a, 5.

SYNTH (SunFskSynth): 0.25 s of one 200 to 600 kHz channel of a mesh: PAN advertisements (clear, Wi-SUN header element), data frames with security level 6 and enhanced acknowledgements,
32- or 16-bit FCS, whitening on or off, each node with its own carrier (20 ppm), clock and power.
"""
from __future__ import annotations

import numpy as np

from ...core.types import Payload
from ._base import Synth

MODES = {"50k": (50e3, 1.0), "100k": (100e3, 0.5), "150k": (150e3, 0.5), "200k": (200e3, 0.5), "300k": (300e3, 0.5)}


def lsb_first(data) -> list[int]:
    return [b >> i & 1 for b in data for i in range(8)]


def pn9_bits(n: int) -> list[int]:
    s = [1] * 9
    while len(s) < n + 9:
        s.append(s[-9] ^ s[-4])
    return s[9: n + 9]


def crc_sent(bits, width: int, poly: int, init: int, invert: bool) -> list[int]:
    """The register of a reflected CRC run over the bits in the order they are sent, sent highest power first (= lowest octet, least significant bit first)."""
    r = init
    for b in bits:
        top = r >> (width - 1) ^ b
        r = r << 1 & (1 << width) - 1
        if top & 1:
            r ^= poly
    if invert:
        r ^= (1 << width) - 1
    return [r >> (width - 1 - i) & 1 for i in range(width)]


def frame_bits(mpdu, fcs16: bool, whiten: bool, preamble: int = 8, sfd: int = 0x904E) -> list[int]:
    body = lsb_first(mpdu)
    body += crc_sent(body, 16, 0x1021, 0, False) if fcs16 else crc_sent(body, 32, 0x04C11DB7, 0xFFFFFFFF, True)
    if whiten:
        body = [a ^ b for a, b in zip(body, pn9_bits(len(body)))]
    head = [0, 0, 0, int(fcs16), int(whiten)] + [int(c) for c in f"{len(body) // 8:011b}"]
    return [0, 1] * (4 * preamble) + [int(c) for c in f"{sfd:016b}"] + head + body


def mac(kind: str, rng) -> bytes:
    """A MAC frame of 802.15.4-2015 with Wi-SUN's timing element: advertisement (clear), data (level 6) or enhanced acknowledgement."""
    b = lambda n: bytes(int(v) for v in rng.integers(0, 256, n))  # noqa: E731
    utt = {"advertisement": 0, "data": 4, "ack": 5}[kind]
    ie = bytes([5, 0x15]) + bytes([1, utt]) + b(3)                    # header element 0x2A, length 5: 0x2A << 7 | 5
    end = bytes([0x00, 0x3F])                                         # header termination 1
    if kind == "advertisement":                                       # data frame, IEs, no security, long source address
        fcf = 1 | 1 << 8 | 1 << 9 | 2 << 12 | 3 << 14 | 1 << 6
        return fcf.to_bytes(2, "little") + b(8) + ie + end + b(int(rng.integers(20, 60)))
    if kind == "ack":
        fcf = 2 | 1 << 8 | 1 << 9 | 2 << 12 | 3 << 10 | 1 << 6
        return fcf.to_bytes(2, "little") + b(8) + ie
    fcf = 1 | 1 << 3 | 1 << 5 | 1 << 9 | 2 << 12 | 3 << 10 | 3 << 14 | 1 << 6
    return fcf.to_bytes(2, "little") + b(1) + b(16) + bytes([6 | 1 << 3]) + b(4) + b(1) + ie + end + b(int(rng.integers(30, 220)))


def gfsk(bits, rate: float, h: float, fs: float, clock: float, rng) -> np.ndarray:
    a = 2.0 * np.asarray(bits) - 1
    n = int(len(a) * fs / (rate * (1 + clock)))
    f = a[np.minimum((np.arange(n) * rate * (1 + clock) / fs).astype(np.int64), len(a) - 1)]
    s = np.sqrt(np.log(2)) / (2 * np.pi * 0.5) * fs / rate
    t = np.arange(-int(4 * s) - 1, int(4 * s) + 2)
    g = np.exp(-0.5 * (t / s) ** 2)
    f = np.convolve(np.pad(f, len(t), mode="edge"), g / g.sum(), mode="same")[len(t): -len(t)]
    return np.exp(1j * (np.pi * h * rate * np.cumsum(f) / fs + rng.uniform(0, 2 * np.pi)))


class SunFskSynth(Synth):
    """0.25 s of one SUN FSK channel at 1.2 MHz. SNR in 200 kHz (50 kbit/s channel) whatever the rate."""

    waveform_id = "wisun_sun_fsk_900"
    fs = 1.2e6
    fc_hz = 915.0e6
    bw_hz = 200e3
    duration_s = 0.25
    max_f_off_hz = 5e3
    max_t_off_s = 3e-3
    verify_min_snr_db = 10.0
    confirm_min_snr_db = 15.0
    mode: str | None = None

    def frames(self, rng):
        mode = self.mode or str(rng.choice(list(MODES)))
        rate, h = MODES[mode]
        fcs16, whiten, sfd = bool(rng.random() < 0.3), bool(rng.random() < 0.8), 0x904E if rng.random() < 0.8 else 0x7A0E
        buf = np.zeros(int(self.duration_s * self.fs), dtype=np.complex64)
        t, sent = 0.004, []
        while True:
            kind = str(rng.choice(["advertisement", "data", "data"]))
            for k in (kind, "ack")[: 1 + (kind == "data")]:
                x = gfsk(frame_bits(mac(k, rng), fcs16, whiten, int(rng.integers(8, 16)), sfd), rate, h, self.fs, float(rng.uniform(-20e-6, 20e-6)), rng)
                a = int(t * self.fs)
                if a + len(x) > len(buf):
                    t = -1.0
                    break
                buf[a: a + len(x)] = float(rng.uniform(0.7, 1.0)) * x * np.exp(2j * np.pi * float(rng.uniform(-15e3, 15e3)) * np.arange(len(x)) / self.fs)
                sent.append(k)
                t += len(x) / self.fs + float(rng.uniform(1e-3, 2e-3))
            if t < 0:
                break
            t += float(rng.uniform(1e-3, 10e-3))
        return buf, {"kind": mode, "mode": mode, "sent": sent, "fcs": "CRC-16" if fcs16 else "CRC-32", "whitened": whiten}

    def check(self, truth, d):
        f = d.fields
        if not d.ok or list(f["rates"]) != [f"{MODES[truth['mode']][0] / 1e3:g} kbit/s"] or list(f["fcs"]) != [truth["fcs"]]:
            return False
        want = Payload.ENCRYPTED if "data" in truth["sent"] and f["secured"] else Payload.CLEAR if "advertisement" in truth["sent"] else Payload.UNKNOWN
        return set(f["wisun_frames"]) <= {"PAN advertisement", "data", "acknowledgement"} and sum(f["wisun_frames"].values()) == f["frames_ok"] and d.payload in (want, Payload.UNKNOWN)


SYNTH = SunFskSynth()
