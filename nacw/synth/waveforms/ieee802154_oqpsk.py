"""Reference transmitter of IEEE 802.15.4 O-QPSK: MAC frames, PPDU symbols, chips and the half-sine waveform.

zigbee_frame_bytes, zigbee_ppdu_symbols and zigbee_chips are the legacy encoders, moved unchanged from
decode_waveforms.py (the scenes use them and their RNG consumption is pinned); oqpsk_chips_waveform is the
receiver's reference model and is re-exported from the stage-3 module.
zigbee_secured_frame_bytes adds a data frame with the MAC Security Enabled bit and the auxiliary security header
(IEEE 802.15.4-2020 9.4: Security Control = level | key id mode << 3, 4-byte frame counter, key identifier), the
payload replaced by random bytes (the cipher text) and a MIC of the level's length; zigbee_ack_bytes the 5-byte
imm-ACK. SYNTH (Ieee802154Synth) is the test transmitter of the stage tests (nacw/synth/waveforms/_base.py).
"""
from __future__ import annotations

import numpy as np

from ...core.fec.crc import crc16_kermit
from ...stage3_demod.waveforms.ieee802154_oqpsk import ZB_CHIPS, oqpsk_chips_waveform  # noqa: F401  (re-export)
from ._base import Synth, place

MIC_LEN = {0: 0, 1: 4, 2: 8, 3: 16, 4: 0, 5: 4, 6: 8, 7: 16}
KEY_ID_LEN = {0: 0, 1: 1, 2: 5, 3: 9}


def zigbee_frame_bytes(payload: bytes, seq: int, pan: int, dst: int, src: int, frame_type: int = 1) -> bytes:
    """MAC frame (FCF data frame, short addresses, PAN compression) + FCS, as PSDU bytes."""
    fcf = frame_type | (1 << 6) | (2 << 10) | (2 << 14)        # PAN id compression, dst/src short addresses
    mhr = fcf.to_bytes(2, "little") + bytes([seq & 0xFF]) + pan.to_bytes(2, "little") + dst.to_bytes(2, "little") + src.to_bytes(2, "little")
    body = mhr + payload
    fcs = crc16_kermit(body)
    return body + fcs.to_bytes(2, "little")


def zigbee_ppdu_symbols(psdu: bytes) -> np.ndarray:
    """Preamble (8 x 0) + SFD 0xA7 + PHR (length) + PSDU as 4-bit symbols (low nibble first)."""
    out = [0] * 8 + [7, 10]
    for by in bytes([len(psdu) & 0x7F]) + psdu:
        out += [by & 0xF, by >> 4]
    return np.array(out, dtype=np.int64)


def zigbee_chips(symbols: np.ndarray) -> np.ndarray:
    return ZB_CHIPS[symbols].ravel()


# ------------------------------------------------------------------------------------------ new encoders
def zigbee_secured_frame_bytes(cipher: bytes, seq: int, pan: int, dst: int, src: int, level: int, key_id_mode: int = 1,
                               frame_counter: int = 0, key_index: int = 1, mic: bytes | None = None, version: int = 1) -> bytes:
    """Data frame (short addresses, PAN ID compression, frame version 2006) with Security Enabled and the auxiliary
    security header, then the (already encrypted) payload and the MIC, + FCS."""
    fcf = 1 | (1 << 3) | (1 << 6) | (2 << 10) | ((version & 3) << 12) | (2 << 14)
    mhr = fcf.to_bytes(2, "little") + bytes([seq & 0xFF]) + pan.to_bytes(2, "little") + dst.to_bytes(2, "little") + src.to_bytes(2, "little")
    kl = KEY_ID_LEN[key_id_mode & 3]
    key_id = (bytes(kl - 1) + bytes([key_index & 0xFF])) if kl else b""
    aux = bytes([(level & 7) | ((key_id_mode & 3) << 3)]) + (frame_counter & 0xFFFFFFFF).to_bytes(4, "little") + key_id
    mic = mic if mic is not None else bytes(MIC_LEN[level & 7])
    body = mhr + aux + cipher + mic
    return body + crc16_kermit(body).to_bytes(2, "little")


def zigbee_ack_bytes(seq: int) -> bytes:
    ack = bytes([0x02, 0x00, seq & 0xFF])
    return ack + crc16_kermit(ack).to_bytes(2, "little")


# ------------------------------------------------------------------------------------------ test transmitter


class Ieee802154Synth(Synth):
    """One PAN on channel 15: 3-6 data frames (short addresses, 4-60 byte payloads), each followed by its imm-ACK
    after 192 us, 1-4 ms apart. The network's MAC security is one of: off, ENC-MIC-32 / -64 / -128 (key id mode 1,
    a running frame counter), MIC-64 only; data frames carry it, ACKs never do."""

    waveform_id = "ieee802154_oqpsk"
    fs = 8e6
    fc_hz = 2425e6
    bw_hz = 2e6
    max_f_off_hz = 100e3              # +-40 ppm at 2.48 GHz
    max_t_off_s = 1e-3
    duration_s = 0.03
    verify_min_snr_db = 10.0
    confirm_min_snr_db = 10.0

    def frames(self, rng):
        dur = self.duration_s
        buf = np.zeros(int(dur * self.fs), dtype=np.complex64)
        pan = int(rng.integers(1, 0xFFFE))
        coord = int(rng.integers(0, 0xFFF0))
        level = int(rng.choice([0, 0, 5, 5, 6, 7, 2]))
        fc0 = int(rng.integers(0, 1 << 24))
        t, n, seq = 0.001, 0, int(rng.integers(0, 256))
        while True:
            pay = bytes(int(v) for v in rng.integers(0, 256, int(rng.integers(4, 61))))
            src = int(rng.integers(1, 0xFFF0))
            if level:
                psdu = zigbee_secured_frame_bytes(pay, seq, pan, coord, src, level, 1, fc0 + n, 1,
                                                  bytes(int(v) for v in rng.integers(0, 256, MIC_LEN[level])))
            else:
                psdu = zigbee_frame_bytes(pay, seq, pan, coord, src)
            x = oqpsk_chips_waveform(self.fs, zigbee_chips(zigbee_ppdu_symbols(psdu)))
            xa = oqpsk_chips_waveform(self.fs, zigbee_chips(zigbee_ppdu_symbols(zigbee_ack_bytes(seq))))
            t_ack = t + len(x) / self.fs + 192e-6
            if t_ack + len(xa) / self.fs > dur - 1e-4:
                break
            place(buf, x, self.fs, t)
            place(buf, xa, self.fs, t_ack)
            n += 1
            seq = (seq + 1) & 0xFF
            t = t_ack + len(xa) / self.fs + float(rng.uniform(0.001, 0.004))
            if n >= 6:
                break
        return buf, {"pan": f"{pan:04X}", "level": level, "n_frames": n}

    def check(self, truth, d):
        frs = d.fields.get("frames", [])
        data = [f for f in frs if f["type"] == "data"]
        if not (d.ok and d.fields.get("pans") == [truth["pan"]] and data):
            return False
        lv = truth["level"]
        sec_ok = all((f["security"].get("level") == lv) if lv else not f["security"]["enabled"] for f in data)
        acks_clear = all(not f["security"]["enabled"] for f in frs if f["type"] == "ack")
        pay_ok = d.payload.value == ("encrypted" if lv >= 4 else "clear")
        return bool(sec_ok and acks_clear and pay_ok)


SYNTH = Ieee802154Synth()
