"""Reference transmitter of P25 phase 1: frame sync + NID codeword + payload, with status symbols.

p25_nid_codeword() and p25_frame_symbols() are the encoders of the synthetic scenes and of the legacy decoder test (moved
unchanged from decode_waveforms.py; their 64th NID bit is the even parity of the codeword, which is not the standard's
DUID parity bit: the demodulator counts it as one more corrected error when they differ, so scene frames still decode).

The encoders below follow the standard (sources in nacw/core/fec/p25_fec.py and the stage-3 module):
  p25_du_symbols()      FS + NID (TIA parity bit) + payload dibits, status dibits every 36th, null dibits to the length
  p25_tsbk()            one TSBK (LB / P / opcode, MFID, 8 argument octets, CRC-16), and the OSP builders
                        tsbk_net_status / tsbk_rfss_status / tsbk_adj_status / tsbk_iden_up / tsbk_group_grant
  p25_tsdu_symbols()    a TSDU of 1-3 TSBKs (trellis 1/2, interleaved), 180 / 288 / 360 dibits
  p25_hdu_symbols()     HDU: MI, MFID, ALGID, KID, TGID -> RS(36,20,17) -> 36 Golay(18,6,8) words, 396 dibits
  p25_ldu_symbols()     LDU1 (link control, RS(24,12,13)) / LDU2 (encryption sync, RS(24,16,9)) -> 24 Hamming(10,6,3)
                        words between nine random IMBE frames, 864 dibits
  p25_tdu_symbols()     TDU, 72 dibits
  c4fm()                C4FM modulator: impulses through raised cosine (alpha 0.2) x the inverse-sinc shaping
                        P(f) = (pi f / 4800) / sin(pi f / 4800) below 2880 Hz (TIA-102.BAAA-A 9.3), FM at 600 Hz / unit
SYNTH (P25Phase1Synth) is the test transmitter of the stage tests (nacw/synth/waveforms/_base.py): a control channel
(TSDUs with network status, RFSS status, adjacent status, identifier update and group grants) or a voice transmission
(HDU, LDU1, LDU2, TDU; ALGID clear or encrypted).
"""
from __future__ import annotations

import numpy as np

from ...core.bits import int_to_bits
from ...core.dsp.fsk4 import dibits_to_symbols
from ...core.fec import golay, hamming
from ...core.fec import p25_fec as pf
from ...core.fec.crc import poly_remainder
from ...stage2_verify.waveforms.p25_phase1 import FS_DIBITS, P25_RATE, P25_SPS, P25_SYMBOL_RATE, STATUS_PERIOD
from ...stage3_demod.waveforms.p25_phase1 import ES_STARTS, P25_BCH_GEN, P25_FS
from ._base import Synth


def p25_nid_codeword(nac: int, duid: int) -> np.ndarray:
    """64 bits: BCH(63,16) codeword of NAC (12) | DUID (4) plus one parity bit."""
    info = int_to_bits(((nac & 0xFFF) << 4) | (duid & 0xF), 16)
    rem = poly_remainder(np.concatenate([info, np.zeros(47, dtype=np.uint8)]), P25_BCH_GEN, 47)
    cw = np.concatenate([info, int_to_bits(rem, 47)])
    parity = int(cw.sum()) & 1
    return np.concatenate([cw, np.array([parity], dtype=np.uint8)])


def p25_frame_symbols(nac: int, duid: int, n_payload_dibits: int, rng) -> np.ndarray:
    """FS + NID + random payload with status dibits inserted after every 35 dibits (from the frame start)."""
    data = np.concatenate([dibits_to_symbols(int_to_bits(P25_FS, 48)), dibits_to_symbols(p25_nid_codeword(nac, duid)),
                           dibits_to_symbols(rng.integers(0, 2, 2 * n_payload_dibits).astype(np.uint8))])
    out = []
    for i, s in enumerate(data):
        out.append(s)
        if (len(out) + 1) % 36 == 0:                 # position 35, 71, ... (0-based) is a status symbol
            out.append(3.0)                          # status 01 = inbound / idle
    return np.array(out, dtype=np.float64)


# ------------------------------------------------------------------------------------------ standard data units
def _bits_to_dibits(bits) -> np.ndarray:
    b = np.asarray(bits, dtype=np.int64)
    return (b[0::2] << 1) | b[1::2]


def p25_du_symbols(nac: int, duid: int, payload_dibits, total_dibits: int, status=1) -> np.ndarray:
    """One data unit as symbols (+-1 / +-3): FS, NID (standard parity bit), payload dibits, null dibits up to
    total_dibits; a status dibit (an int, or an array cycled over the microslots) at every 36th position."""
    data = np.concatenate([FS_DIBITS, _bits_to_dibits(pf.nid_encode(nac, duid)), np.asarray(payload_dibits, dtype=np.int64)])
    st = np.atleast_1d(np.asarray(status, dtype=np.int64))
    out = np.zeros(int(total_dibits), dtype=np.int64)
    i = 0
    for j in range(len(out)):
        if j % STATUS_PERIOD == STATUS_PERIOD - 1:
            out[j] = st[(j // STATUS_PERIOD) % len(st)]
        else:
            out[j] = data[i] if i < len(data) else 0
            i += 1
    if i < len(data):
        raise ValueError("payload longer than the data unit")
    return pf.DIBIT_LEVEL[out]


def p25_tsbk(opcode: int, args: int, mfid: int = 0, last: bool = False, protected: bool = False) -> bytes:
    """12 octets: LB | P | opcode (6), MFID, 64 argument bits, CRC-16."""
    b0 = (0x80 if last else 0) | (0x40 if protected else 0) | (opcode & 0x3F)
    return pf.with_crc16(bytes([b0, mfid & 0xFF]) + (int(args) & (2**64 - 1)).to_bytes(8, "big"))


def _args(*fields) -> int:
    """Pack (value, bits) pairs, MSB first, into the 64 argument bits."""
    v, n = 0, 0
    for val, bits in fields:
        v, n = (v << bits) | (int(val) & ((1 << bits) - 1)), n + bits
    assert n == 64
    return v


def tsbk_net_status(wacn: int, system_id: int, channel: int, lra: int = 0, ssc: int = 0x70) -> bytes:
    return p25_tsbk(0x3B, _args((lra, 8), (wacn, 20), (system_id, 12), (channel, 16), (ssc, 8)))


def tsbk_rfss_status(system_id: int, rfss: int, site: int, channel: int, lra: int = 0, ssc: int = 0x70, active: bool = True) -> bytes:
    return p25_tsbk(0x3A, _args((lra, 8), (int(active), 4), (system_id, 12), (rfss, 8), (site, 8), (channel, 16), (ssc, 8)))


def tsbk_adj_status(system_id: int, rfss: int, site: int, channel: int, lra: int = 0, ssc: int = 0x70) -> bytes:
    return p25_tsbk(0x3C, _args((lra, 8), (0b0011, 4), (system_id, 12), (rfss, 8), (site, 8), (channel, 16), (ssc, 8)))


def tsbk_iden_up(iden: int, base_hz: int, spacing_hz: int, bw_hz: int = 12500, tx_offset_hz: int = -45_000_000) -> bytes:
    off = abs(int(tx_offset_hz)) // 250000
    return p25_tsbk(0x3D, _args((iden, 4), (bw_hz // 125, 9), (int(tx_offset_hz >= 0), 1), (off, 8), (spacing_hz // 125, 10),
                                (base_hz // 5, 32)))


def tsbk_group_grant(group: int, source: int, channel: int, options: int = 0) -> bytes:
    return p25_tsbk(0x00, _args((options, 8), (channel, 16), (group, 16), (source, 24)))


def p25_tsdu_symbols(nac: int, tsbks: list[bytes], status=1) -> np.ndarray:
    """A TSDU of 1-3 TSBKs (the last-block flag set on the last one)."""
    blocks = [bytes([b[0] & 0x7F]) + b[1:10] for b in tsbks[:3]]
    blocks[-1] = bytes([blocks[-1][0] | 0x80]) + blocks[-1][1:]
    payload = np.concatenate([pf.trellis12_encode(pf.with_crc16(b)) for b in blocks])
    return p25_du_symbols(nac, 0x7, payload, {1: 180, 2: 288, 3: 360}[len(blocks)], status)


def p25_hdu_symbols(nac: int, mi: bytes, mfid: int, algid: int, kid: int, tgid: int, status=1) -> np.ndarray:
    info = bytes(mi)[:9].ljust(9, b"\0") + bytes([mfid & 0xFF, algid & 0xFF]) + int(kid).to_bytes(2, "big") + int(tgid).to_bytes(2, "big")
    cw = pf.rs_code(36, 20).encode(pf.bytes_to_hexbits(info))
    bits = np.concatenate([int_to_bits(golay.encode_short(h, 6), 18) for h in cw])
    return p25_du_symbols(nac, 0x0, _bits_to_dibits(bits), 396, status)


def p25_lc_group(tgid: int, source: int, options: int = 0, mfid: int = 0) -> bytes:
    """Link control word, group voice channel user (LCO 0): 9 octets."""
    return bytes([0x00, mfid & 0xFF, options & 0xFF, 0]) + int(tgid).to_bytes(2, "big") + int(source).to_bytes(3, "big")


def p25_ldu_symbols(nac: int, duid: int, word: bytes, rng, status=1) -> np.ndarray:
    """LDU1 (word = 9-octet link control) or LDU2 (word = 12 octets: MI 9, ALGID, KID 2), random IMBE frames and
    low-speed data."""
    k = 12 if duid == 0x5 else 16
    cw = pf.rs_code(24, k).encode(pf.bytes_to_hexbits(bytes(word)[: k * 6 // 8]))
    bits = rng.integers(0, 2, 1568).astype(np.uint8)          # 9 IMBE frames + low-speed data, after the NID
    for j, s in enumerate(ES_STARTS):
        for w in range(4):
            bits[s + 10 * w: s + 10 * w + 10] = hamming.H1063.encode(int_to_bits(cw[4 * j + w], 6))
    return p25_du_symbols(nac, duid, _bits_to_dibits(bits), 864, status)


def p25_tdu_symbols(nac: int, status=1) -> np.ndarray:
    return p25_du_symbols(nac, 0x3, np.zeros(0, dtype=np.int64), 72, status)


def c4fm(symbols: np.ndarray, fs: float = P25_RATE) -> np.ndarray:
    """C4FM: symbol impulses through raised cosine (alpha 0.2) x P(f) = (pi f / Rs) / sin(pi f / Rs), FM with 600 Hz
    per unit (outer levels +-1800 Hz). fs must be a multiple of 4800."""
    from scipy.signal import firwin2
    sps = int(round(fs / P25_SYMBOL_RATE))
    f = np.linspace(0.0, fs / 2, 513)
    rc = np.where(f < 1920, 1.0, np.where(f < 2880, 0.5 * (1 + np.cos(np.pi * (f - 1920) / 960)), 0.0))
    x = np.pi * f / P25_SYMBOL_RATE
    p = np.where(f > 0, x / np.where(np.sin(x) == 0, 1, np.sin(x)), 1.0)
    h = firwin2(8 * sps + 1, f / (fs / 2), rc * np.where(f < 2880, p, 0.0))
    h *= sps / h.sum()
    up = np.zeros(len(symbols) * sps)
    up[::sps] = symbols
    freq = 600.0 * np.convolve(up, h, mode="full")[4 * sps: 4 * sps + len(up)]
    return np.exp(2j * np.pi * np.cumsum(freq) / fs).astype(np.complex64)


# ------------------------------------------------------------------------------------------ test transmitter
class P25Phase1Synth(Synth):
    """One P25 phase 1 emission on an 800 MHz channel, C4FM: either a control channel (back-to-back TSDUs of 1-3
    TSBKs: network status, RFSS status, adjacent status, identifier update, group voice grants) or a voice
    transmission (HDU, LDU1, LDU2, TDU) whose ALGID is 0x80 (clear) or 0x84 / 0x81 / 0xAA with a key id and MI."""

    waveform_id = "p25_phase1"
    fs = P25_RATE
    fc_hz = 851.0125e6
    bw_hz = 12.5e3
    duration_s = 0.5
    max_f_off_hz = 3000.0                                   # the receiver centres the carrier: tested to 12 kHz
    max_t_off_s = 0.02
    confirm_expected = True
    verify_min_snr_db = 10.0
    confirm_min_snr_db = 10.0

    def modulate(self, symbols, rng):
        return c4fm(symbols, self.fs)

    def frames(self, rng):
        nac = int(rng.integers(1, 0xF7E))
        st = rng.choice([1, 3], 32)                         # outbound status dibits: 01 busy / 11 idle
        if rng.random() < 0.5:
            wacn, sysid = int(rng.integers(1, 1 << 20)), int(rng.integers(1, 0xFFF))
            rfss, site = int(rng.integers(1, 255)), int(rng.integers(1, 255))
            cc = (1 << 12) | int(rng.integers(0, 0x1C0))
            iden = tsbk_iden_up(1, 851_006_250, 6250)
            pool = [lambda: tsbk_net_status(wacn, sysid, cc), lambda: tsbk_rfss_status(sysid, rfss, site, cc),
                    lambda: tsbk_adj_status(sysid, rfss, int(rng.integers(1, 255)), (1 << 12) | int(rng.integers(0, 0x1C0))),
                    lambda: iden,
                    lambda: tsbk_group_grant(int(rng.integers(1, 1 << 16)), int(rng.integers(1, 1 << 24)),
                                             (1 << 12) | int(rng.integers(0, 0x1C0)), int(rng.choice([0, 0x40])))]
            dus = [p25_tsdu_symbols(nac, [pool[0](), pool[1](), iden], st)]
            n = len(dus[0])
            while n < 0.46 * P25_SYMBOL_RATE:                # status broadcasts repeat every few TSDUs, as on air
                ts = [pool[int(i)]() for i in rng.choice(len(pool), int(rng.integers(1, 4)), p=[0.25, 0.25, 0.15, 0.15, 0.2])]
                dus.append(p25_tsdu_symbols(nac, ts, st))
                n += len(dus[-1])
            truth = {"kind": "control", "nac": nac, "wacn": f"{wacn:05X}", "system_id": f"{sysid:03X}", "rfss_id": rfss,
                     "site_id": site}
        else:
            algid = int(rng.choice([0x80, 0x80, 0x84, 0x81, 0xAA]))
            clear = algid == 0x80
            kid = 0 if clear else int(rng.integers(1, 1 << 16))
            mi = bytes(9) if clear else bytes(int(v) for v in rng.integers(0, 256, 9))
            tgid, src = int(rng.integers(1, 1 << 16)), int(rng.integers(1, 1 << 24))
            ess = mi + bytes([algid]) + kid.to_bytes(2, "big")
            dus = [p25_hdu_symbols(nac, mi, 0, algid, kid, tgid, st),
                   p25_ldu_symbols(nac, 0x5, p25_lc_group(tgid, src, 0 if clear else 0x40), rng, st),
                   p25_ldu_symbols(nac, 0xA, ess, rng, st), p25_tdu_symbols(nac, st)]
            truth = {"kind": "voice", "nac": nac, "algid": f"{algid:02X}", "kid": f"{kid:04X}", "tgid": tgid}
        x = self.modulate(np.concatenate(dus), rng)
        return np.concatenate([x, np.zeros(int(0.01 * self.fs), dtype=np.complex64)]), truth

    def check(self, truth, d):
        f = d.fields
        if not d.ok or f.get("nac") != f"{truth['nac']:03X}":
            return False
        if any(n["nac"] != f"{truth['nac']:03X}" for n in f.get("nids", [])):
            return False
        if truth["kind"] == "control":
            return all(f.get(k) == truth[k] for k in ("wacn", "system_id", "rfss_id", "site_id"))
        return f.get("algid") == truth["algid"] and f.get("kid") == truth["kid"]


SYNTH = P25Phase1Synth()
