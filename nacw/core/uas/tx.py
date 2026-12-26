"""What the test transmitters of the aircraft links share (wave 3J): OFDM symbols drawn from their carriers, chirps, Bluetooth LE advertising bits, made-up addresses. They write sample files for the tests; nothing
here talks to a radio, and nothing the receivers import is used."""
from __future__ import annotations

import numpy as np


def ofdm(values: np.ndarray, half: int, n: int, prefix: int) -> np.ndarray:
    """One symbol: `values` on the carriers -half..half (2 half + 1 of them), prefix in front."""
    X = np.zeros(n, dtype=complex)
    k = np.arange(-half, half + 1)
    X[k % n] = values
    x = np.fft.ifft(X) * n / np.sqrt(2 * half)
    return np.concatenate([x[n - prefix:], x])


def qam(rng, count: int, order: int = 4) -> np.ndarray:
    m = int(round(order ** 0.5))
    a = np.arange(m) * 2 - m + 1
    s = np.sqrt(2 * np.mean(a ** 2))
    return (rng.choice(a, count) + 1j * rng.choice(a, count)) / s


def chu(root: int, length: int) -> np.ndarray:
    """Zadoff-Chu on all carriers, the middle one empty; the phase by running sums (not the receiver's formula)."""
    step = np.exp(-2j * np.pi * root * np.arange(length) / length)
    z = np.concatenate([[1.0], np.cumprod(step[1:])])
    z[length // 2] = 0
    return z


def data(rng, half: int, order: int = 4, dc: float = 0.25) -> np.ndarray:
    v = qam(rng, 2 * half + 1, order)
    v[half] = dc
    return v


def chirp(sf: int, shift: int, os_: int, down: bool = False) -> np.ndarray:
    """One LoRa symbol at os_ samples a chip: the up-chirp shifted by `shift` chips."""
    n = 1 << sf
    t = np.arange(n * os_) / os_
    x = np.exp(2j * np.pi * np.cumsum(((t + shift) % n) / n - 0.5) / os_)
    return x.conj() if down else x


def le_advertising_bits(pdu: bytes, channel: int) -> np.ndarray:
    """Preamble, access address, whitened PDU and CRC-24 of a legacy advertising packet, in air order (Bluetooth Core Vol 6 Part B 2.1, 3.1, 3.2)."""
    lsb = lambda b: [v >> k & 1 for v in b for k in range(8)]                                # noqa: E731
    aa = lsb((0x8E89BED6).to_bytes(4, "little"))
    body = lsb(pdu)
    r = 0x555555
    for b in body:
        top = (r >> 23 ^ b) & 1
        r = r << 1 & 0xFFFFFF ^ top * 0x00065B
    body += [r >> 23 - k & 1 for k in range(24)]
    w = [1] + [channel >> 5 - i & 1 for i in range(6)]
    out = []
    for b in body:
        o = w[6]
        out.append(b ^ o)
        w = [o, w[0], w[1], w[2], w[3] ^ o, w[4], w[5]]
    return np.array([(i + aa[0]) % 2 for i in range(8)] + aa + out, dtype=np.uint8)


MAKERS = {"DJI": "60:60:1f", "Parrot": "90:03:b7", "Skydio": "38:1d:14"}


def address(rng, prefix: str) -> str:
    return prefix + "".join(f":{int(v):02x}" for v in rng.integers(0, 256, 3))


def control_frame(kind: int, to: str, by: str | None = None) -> bytes:
    """An 802.11 control frame (subtype `kind`) with one or two addresses and its FCS."""
    from ..wifi import tx
    f = bytes([kind << 4 | 4, 0, 0x40, 0]) + tx.mac_addr(to) + (tx.mac_addr(by) if by else b"")
    return f + tx.crc32(f)


ODID_NAMES = ("basic id", "location", "authentication", "self id", "system", "operator id")


def odid_message(rng, kind: int) -> bytes:
    """A Remote ID message of 25 octets: a right header, random contents."""
    return bytes([kind << 4 | 2]) + bytes(rng.integers(0, 256, 24, dtype=np.uint8).tolist())
