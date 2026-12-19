"""IEEE 802.15.4 O-QPSK 2 Mchip/s: preamble / SFD chip despreading, PHR, FCS CRC-16 -> addresses.

Stage-3 demodulator of 2.4 GHz 802.15.4 (Zigbee, Thread): differential (MSK-view) chips at every chip phase, the
preamble and SFD found by symbol despreading, the PHR length and the PSDU checked by its FCS; the MAC header gives
frame type, sequence, PAN and addresses. The reference chip table is derived by running the ideal modulator
(oqpsk_chips_waveform), which therefore lives here. Moved from decode_waveforms.py (decode_zigbee).
"""
from __future__ import annotations

import time

import numpy as np

from ...core.bits import find_pattern
from ...core.dsp.basic import find_bursts, lowpass, resample
from ...core.fec.crc import crc16_kermit
from ...core.types import DemodResult, Payload
from ..base import Demodulator, integrity_bits

WAVEFORM_ID = "ieee802154_oqpsk"


ZB_CHIP_RATE = 2e6
ZB_FS = 8e6                        # 4 samples per chip
ZB_C0 = "11011001110000110101001000101110"


def zigbee_chip_table() -> np.ndarray:
    """16 x 32 chips: symbols 1-7 = symbol 0 rotated right by 4 chips each; 8-15 = 0-7 with odd chips inverted."""
    c0 = np.array([int(ch) for ch in ZB_C0], dtype=np.uint8)
    rows = [np.roll(c0, 4 * s) for s in range(8)]
    odd = np.array([i % 2 for i in range(32)], dtype=np.uint8)
    rows += [r ^ odd for r in rows]
    return np.array(rows, dtype=np.uint8)


ZB_CHIPS = zigbee_chip_table()


def oqpsk_chips_waveform(fs: float, chips01: np.ndarray, chip_rate: float = ZB_CHIP_RATE) -> np.ndarray:
    """O-QPSK half-sine: even chips on I, odd chips on Q delayed by one chip (IEEE 802.15.4-2006 6.5.2)."""
    sps_ = max(2, int(round(fs / chip_rate)))
    c = chips01.astype(np.float64) * 2 - 1
    i_ch, q_ch = c[0::2], c[1::2]
    n = len(i_ch)
    hs = np.sin(np.pi * np.arange(2 * sps_) / (2 * sps_))
    ui = np.zeros(n * 2 * sps_ + 2 * sps_)
    uq = np.zeros_like(ui)
    ui[: n * 2 * sps_: 2 * sps_] = i_ch
    uq[: len(q_ch) * 2 * sps_: 2 * sps_] = q_ch[: n]
    xi = np.convolve(ui, hs, mode="full")[: len(ui)]
    xq = np.convolve(uq, hs, mode="full")[: len(uq)]
    xq = np.roll(xq, sps_)
    x = (xi + 1j * xq).astype(np.complex64)
    x = x[: n * 2 * sps_ + sps_]
    return resample(x, chip_rate * sps_, fs)[0] if abs(chip_rate * sps_ - fs) > 1e-6 * fs else x


def _zb_diff_chips(y: np.ndarray, sps_: int, ph: int) -> np.ndarray:
    """MSK-view differential chips: sign of the phase advance over one chip period, at chip phase ph."""
    a = y[ph + sps_:: sps_]
    b = y[ph: len(y) - sps_: sps_]
    n = min(len(a), len(b))
    return (np.angle(a[:n] * np.conj(b[:n])) > 0).astype(np.uint8)


def _zb_diff_table() -> np.ndarray:
    """The 16 symbols as the decoder sees them (differential chips), derived by running the ideal modulator."""
    rows = []
    sps_ = 4
    for s in range(16):
        chips = np.concatenate([ZB_CHIPS[s], ZB_CHIPS[s], ZB_CHIPS[s]])
        x = oqpsk_chips_waveform(ZB_FS, chips)
        dc = _zb_diff_chips(x, sps_, 0)
        rows.append(dc[32: 64])                      # the middle repetition: steady state
    return np.array(rows, dtype=np.uint8)


ZB_DIFF = None


def zb_diff_table() -> np.ndarray:
    global ZB_DIFF
    if ZB_DIFF is None:
        ZB_DIFF = _zb_diff_table()
    return ZB_DIFF


def _zb_symbols_from_diff(dc: np.ndarray, start: int, n_sym: int) -> tuple[np.ndarray, np.ndarray]:
    """Nearest-symbol decisions (ignoring the first chip of every symbol, which depends on the previous symbol)."""
    T = zb_diff_table()
    out, errs = [], []
    for k in range(n_sym):
        seg = dc[start + 32 * k: start + 32 * k + 32]
        if len(seg) < 32:
            break
        e = np.count_nonzero(T[:, 1:] != seg[None, 1:], axis=1)
        out.append(int(np.argmin(e)))
        errs.append(int(e.min()))
    return np.array(out, dtype=np.int64), np.array(errs, dtype=np.int64)


def decode_zigbee(y: np.ndarray, fs: float) -> DemodResult:
    t0 = time.time()
    d = DemodResult(WAVEFORM_ID)
    yr, fsr = resample(y, fs, ZB_FS)
    yr = lowpass(yr, fsr, 1.5e6)
    sps_ = 4
    segs = find_bursts(yr, fsr, 4e-6, 200e-6, gap_s=4e-6)
    T = zb_diff_table()
    pre = np.tile(T[0], 2)
    frames, n_ok = [], 0
    for a, b in segs[:400]:
        d.n_tried += 1
        done = []
        for ph in range(sps_):
            dc = _zb_diff_chips(yr[a:b], sps_, ph)
            for inv in (False, True):
                dd = 1 - dc if inv else dc
                for p in find_pattern(dd, pre, 4):
                    # walk the preamble to the SFD
                    syms, errs = _zb_symbols_from_diff(dd, p, 12)
                    k = 0
                    while k < len(syms) and syms[k] == 0:
                        k += 1
                    if k + 2 > len(syms) or syms[k] != 7 or syms[k + 1] != 10:
                        continue
                    start = p + 32 * (k + 2)
                    if any(abs(start * sps_ + ph - q) < 16 * sps_ for q in done):      # the same frame seen from an earlier preamble symbol / phase
                        continue
                    hdr, _ = _zb_symbols_from_diff(dd, start, 2)
                    if len(hdr) < 2:
                        continue
                    length = (hdr[0] | (hdr[1] << 4)) & 0x7F
                    if length < 5:
                        continue
                    body, errs_b = _zb_symbols_from_diff(dd, start + 64, 2 * length)
                    if len(body) < 2 * length:
                        continue
                    psdu = bytes(int(body[2 * i] | (body[2 * i + 1] << 4)) for i in range(length))
                    if crc16_kermit(psdu[:-2]) != int.from_bytes(psdu[-2:], "little"):
                        continue
                    done.append(start * sps_ + ph)
                    n_ok += 1
                    fcf = int.from_bytes(psdu[:2], "little")
                    fr = {"len": length, "type": ("beacon", "data", "ack", "cmd")[fcf & 7] if (fcf & 7) < 4 else str(fcf & 7), "seq": psdu[2] if length > 2 else None,
                          "chip_err_mean": round(float(np.mean(errs_b)), 2)}
                    dam, sam = (fcf >> 10) & 3, (fcf >> 14) & 3
                    i = 3
                    if dam:
                        fr["pan"] = f"{int.from_bytes(psdu[i: i + 2], 'little'):04X}"
                        i += 2
                        fr["dst"] = psdu[i: i + (2 if dam == 2 else 8)][::-1].hex().upper()
                        i += 2 if dam == 2 else 8
                    if sam:
                        if not (fcf >> 6) & 1:
                            i += 2
                        fr["src"] = psdu[i: i + (2 if sam == 2 else 8)][::-1].hex().upper()
                    frames.append(fr)
    d.n_ok = n_ok
    d.fields = {"bursts": len(segs), "frames": frames[:12]}
    if n_ok >= 1:
        d.ok = True
        kinds = {}
        for fr in frames:
            kinds[fr["type"]] = kinds.get(fr["type"], 0) + 1
        pans = sorted({fr.get("pan", "") for fr in frames if fr.get("pan")})
        d.evidence = f"{n_ok} 802.15.4 frames pass the FCS (" + ", ".join(f"{k} x{v}" for k, v in kinds.items()) + ")" + (f", PAN {', '.join(pans[:2])}" if pans else "")
    d.integrity_bits = integrity_bits(16 * n_ok, d.n_tried)            # FCS (CRC-16) per frame
    if d.ok:
        d.payload = Payload.CLEAR
    d.seconds = time.time() - t0
    return d


class Ieee802154Oqpsk(Demodulator):
    """IEEE 802.15.4 O-QPSK frames at 2.4 GHz (channels 11-26)."""

    waveform_id = WAVEFORM_ID
    name = "IEEE 802.15.4 O-QPSK 2.4 GHz (Zigbee / Thread)"
    bandwidth_hz = 2.5e6
    oversample = 2.0
    centre_rule = "raster:5e6:2405e6:1.6e6"
    min_snr_db = 4.0
    integrity = "FCS (CRC-16/KERMIT) over the PSDU after preamble + SFD"
    open_fields = ("bursts", "frames")
    encryption = "not read yet (the FCF security-enabled bit is not checked; MAC header fields are read in the clear)"
    sources = ("IEEE 802.15.4-2020 Clause 12",)

    def demod_iq(self, iq, fs, fc, ver=None):
        return decode_zigbee(iq, fs)


DEMODULATOR = Ieee802154Oqpsk()
