"""Reference transmitter of UAT: a 36-bit sync word followed by random payload bits (scenes), and real frames.

uat_frame_bits() is the encoder of the synthetic scenes (moved unchanged from decode_waveforms.py: a sync word and
random bits, no FEC). The real-frame encoders follow dump978's layout (nacw/core/fec/uat_fec.py, uat_decode.c):

    uat_adsb_payload(...)       18-byte Basic (payload type 0) or 34-byte Long ADS-B payload: HDR (type, qualifier,
                                address), SV (latitude, longitude, altitude, NIC), MS (emitter category, base-40
                                callsign, transmit MSO) for payload types 1 and 3
    uat_adsb_frame_bits(p)      sync 0xEACDDA4E2 + RS(30,18) / RS(48,34) codeword, MSB first
    uat_uplink_payload(...)     432-byte ground uplink: 8-byte header (station position, UTC coupled, application
                                data valid, slot ID, TIS-B site ID) + 424 bytes of application data
    uat_uplink_frame_bits(p)    sync 0x153225B1D + 6 interleaved RS(92,72) blocks (4416 bits)

SYNTH (Uat978Synth) is the test transmitter of the stage tests (nacw/synth/waveforms/_base.py).
"""
from __future__ import annotations


import numpy as np

from ...core.bits import int_to_bits
from ...core.fec import uat_fec
from ...stage3_demod.waveforms.uat_978 import BASE40, UAT_RATE, UAT_SYNC_ADSB, UAT_SYNC_UPLINK
from .. import modulators as _sm
from ._base import Synth, place


def uat_frame_bits(uplink: bool, n_bits: int, rng) -> np.ndarray:
    sync = int_to_bits(UAT_SYNC_UPLINK if uplink else UAT_SYNC_ADSB, 36)
    return np.concatenate([sync, rng.integers(0, 2, max(n_bits - 36, 0)).astype(np.uint8)])


# ------------------------------------------------------------------------------------------ real frames
def _raw_lat_lon(lat: float, lon: float) -> tuple[int, int]:
    """Inverse of dump978's decode: 23-bit latitude, 24-bit longitude in units of 360 / 2^24 degrees."""
    rl = int(round((lat if lat >= 0 else lat + 180.0) * 16777216.0 / 360.0)) & 0x7FFFFF
    ro = int(round((lon if lon >= 0 else lon + 360.0) * 16777216.0 / 360.0)) & 0xFFFFFF
    return rl, ro


def _base40(s: str) -> list[int]:
    s = (s.upper() + " " * 8)[:8]
    return [BASE40.index(c) if c in BASE40 else 36 for c in s]


def uat_adsb_payload(address: int, payload_type: int = 1, qualifier: int = 0, lat: float = 0.0, lon: float = 0.0,
                     alt_ft: int | None = 3500, nic: int = 8, callsign: str = "", emitter: int = 1, mso: int = 0,
                     utc: bool = True, tisb_site: int = 0) -> bytes:
    """Basic (payload_type 0, 18 bytes) or Long (1-10, 34 bytes) ADS-B payload in dump978's layout."""
    f = bytearray(uat_fec.BASIC_DATA if payload_type == 0 else uat_fec.LONG_DATA)
    f[0] = ((payload_type & 0x1F) << 3) | (qualifier & 7)
    f[1:4] = int(address & 0xFFFFFF).to_bytes(3, "big")
    rl, ro = _raw_lat_lon(lat, lon)
    f[4], f[5] = (rl >> 15) & 0xFF, (rl >> 7) & 0xFF
    f[6] = ((rl & 0x7F) << 1) | ((ro >> 23) & 1)
    f[7], f[8] = (ro >> 15) & 0xFF, (ro >> 7) & 0xFF
    f[9] = (ro & 0x7F) << 1                                  # bit 0: altitude type (0 = barometric)
    raw_alt = 0 if alt_ft is None else max(1, min(4095, int(round((alt_ft + 1000) / 25)) + 1))
    f[10] = (raw_alt >> 4) & 0xFF
    f[11] = ((raw_alt & 0x0F) << 4) | (nic & 0x0F)
    f[16] = (tisb_site & 0x0F) if qualifier in (2, 3) else (0x08 if utc else 0)
    if payload_type in (1, 3):
        c = _base40(callsign)
        v1 = (emitter % 40) * 1600 + c[0] * 40 + c[1]
        v2 = c[2] * 1600 + c[3] * 40 + c[4]
        v3 = c[5] * 1600 + c[6] * 40 + c[7]
        f[17:23] = bytes([v1 >> 8, v1 & 0xFF, v2 >> 8, v2 & 0xFF, v3 >> 8, v3 & 0xFF])
        f[23] = (2 << 2) | 3                                 # no emergency, UAT version 2, SIL 3
        f[24] = (mso & 0x3F) << 2
        f[25] = (9 << 4) | (1 << 1) | 1                      # NACp 9, NACv 1, NICbaro 1
        f[26] = 0x02 if callsign else 0x00                   # callsign (not squawk) flag
    return bytes(f)


def uat_adsb_frame_bits(payload: bytes) -> np.ndarray:
    """Sync + RS codeword of an ADS-B payload (18 or 34 bytes), MSB first: 276 or 420 bits."""
    cw = uat_fec.encode_adsb(payload)
    return np.concatenate([int_to_bits(UAT_SYNC_ADSB, 36), np.unpackbits(np.frombuffer(cw, dtype=np.uint8))])


def uat_uplink_payload(lat: float, lon: float, slot_id: int = 0, tisb_site: int = 0, app_data: bytes = b"",
                       utc: bool = True, position_valid: bool = True) -> bytes:
    """432-byte ground uplink: dump978's 8-byte header + application data (zero padded to 424 bytes)."""
    f = bytearray(uat_fec.UPLINK_DATA)
    rl, ro = _raw_lat_lon(lat, lon)
    f[0], f[1] = (rl >> 15) & 0xFF, (rl >> 7) & 0xFF
    f[2] = ((rl & 0x7F) << 1) | ((ro >> 23) & 1)
    f[3], f[4] = (ro >> 15) & 0xFF, (ro >> 7) & 0xFF
    f[5] = ((ro & 0x7F) << 1) | (1 if position_valid else 0)
    f[6] = (0x80 if utc else 0) | (0x20 if app_data else 0) | (slot_id & 0x1F)
    f[7] = (tisb_site & 0x0F) << 4
    app = bytes(app_data)[:424]
    f[8: 8 + len(app)] = app
    return bytes(f)


def uat_info_frame(payload: bytes, frame_type: int = 0) -> bytes:
    """One application-data information frame: 9-bit length, 4-bit type (0 = FIS-B APDU), the payload."""
    n = len(payload)
    return bytes([(n >> 1) & 0xFF, ((n & 1) << 7) | (frame_type & 0x0F)]) + bytes(payload)


def uat_uplink_frame_bits(payload: bytes) -> np.ndarray:
    """Sync + 6 interleaved RS(92,72) blocks of a 432-byte uplink payload, MSB first: 4452 bits."""
    raw = uat_fec.encode_uplink(payload)
    return np.concatenate([int_to_bits(UAT_SYNC_UPLINK, 36), np.unpackbits(np.frombuffer(raw, dtype=np.uint8))])


def uat_modulate(bits: np.ndarray, fs: float) -> np.ndarray:
    """Binary CPFSK, h = 0.6 (+-312.5 kHz) at 1.041667 Mbit/s, bit 1 = positive deviation."""
    return _sm.cpm(bits.astype(np.float64) * 2 - 1, UAT_RATE, fs, 0.6, None, 2)


# ------------------------------------------------------------------------------------------ test transmitter
class Uat978Synth(Synth):
    """UAT traffic over 50 ms: 2-4 aircraft, each sending 1-3 ADS-B messages (Basic or Long with a callsign; ICAO
    addresses, now and then a TIS-B target), and in half the cases one 4.27 ms ground uplink of a station somewhere
    in CONUS (slot ID, TIS-B site ID, one FIS-B information frame); CPFSK h 0.6 at 4 samples per bit. Message
    spacing is compressed (0.3-2 ms instead of the 1 s per aircraft on air) so a short case holds several."""

    waveform_id = "uat_978"
    fs = 4 * UAT_RATE
    fc_hz = 978e6
    bw_hz = 1.3e6
    duration_s = 0.05
    max_f_off_hz = 50e3
    max_t_off_s = 2e-3
    verify_min_snr_db = 10.0
    confirm_min_snr_db = 10.0

    def frames(self, rng):
        buf = np.zeros(int(self.duration_s * self.fs), dtype=np.complex64)
        frames: list[np.ndarray] = []
        truth = {"addresses": [], "callsigns": [], "uplink": None, "n_frames": 0}
        if rng.random() < 0.5:
            lat, lon = float(rng.uniform(25, 49)), float(rng.uniform(-124, -67))
            slot, site = int(rng.integers(0, 32)), int(rng.integers(1, 16))
            apdu = uat_info_frame(bytes(int(v) for v in rng.integers(0, 256, int(rng.integers(20, 120)))))
            frames.append(uat_uplink_frame_bits(uat_uplink_payload(lat, lon, slot, site, apdu)))
            truth["uplink"] = {"lat": lat, "lon": lon, "slot_id": slot, "tisb_site_id": site}
        for _ in range(int(rng.integers(2, 5))):
            addr = int(rng.integers(0xA00000, 0xADF7C8))
            qual = 0 if rng.random() < 0.8 else 2
            cs = "N" + "".join(str(int(v)) for v in rng.integers(0, 10, int(rng.integers(3, 6))))
            lat, lon = float(rng.uniform(25, 49)), float(rng.uniform(-124, -67))
            truth["addresses"].append(f"{addr:06X}")
            for _k in range(int(rng.integers(1, 4))):
                ptype = int(rng.choice([0, 1, 2, 3]))
                p = uat_adsb_payload(addr, ptype, qual, lat, lon, int(rng.integers(5, 180)) * 100, 8, cs,
                                     int(rng.integers(1, 8)), int(rng.integers(0, 64)), True, int(rng.integers(1, 16)))
                frames.append(uat_adsb_frame_bits(p))
                if ptype in (1, 3):
                    truth["callsigns"].append(cs)
        order = rng.permutation(len(frames))
        t = 0.001
        for j in order:
            b = frames[int(j)]
            if t + len(b) / UAT_RATE > self.duration_s - 0.0005:
                break
            place(buf, uat_modulate(b, self.fs), self.fs, t)
            truth["n_frames"] += 1
            t += len(b) / UAT_RATE + float(rng.uniform(0.0003, 0.002))
        truth["callsigns"] = sorted(set(truth["callsigns"]))
        return buf, truth

    def check(self, truth, d):
        got = set(d.fields.get("addresses", []))
        ok = bool(d.ok and got <= set(truth["addresses"]))
        st = d.fields.get("uplink_stations", [])
        if st:
            u = truth.get("uplink")
            ok = ok and u is not None and all(abs(s["lat"] - u["lat"]) < 1e-4 and abs(s["lon"] - u["lon"]) < 1e-4
                                              and s["slot_id"] == u["slot_id"] for s in st)
        return ok and bool(got or st)


SYNTH = Uat978Synth()
