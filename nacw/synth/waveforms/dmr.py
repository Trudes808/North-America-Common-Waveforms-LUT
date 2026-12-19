"""Reference transmitter of DMR: bursts (sync / slot type / BPTC blocks), CACH, BS and MS channels as 4FSK.

dmr_burst_symbols() is the legacy random-payload burst of the synthetic scenes (moved unchanged from
decode_waveforms.py; its RNG use must not change). The encoders below build real bursts:

  data / control burst   BPTC(196,96) of a 12-octet block + slot type Golay(20,8) (colour code | data type) around
                         the 48-bit sync: CSBK (preamble CSBK), voice LC header and terminator with LC (full LC +
                         RS(12,9) masked), PI header (ALGID, key id, MI), data header, idle (the MMDVMHost idle block)
  voice burst            the AMBE+2 silence frames of MMDVMHost DMR_SILENCE_DATA around the voice sync (burst A) or
                         48 random EMB / embedded-signalling bits (bursts B-F; EMB is not encoded here)
  CACH                   TACT (AT, TC, LCSS + Hamming(7,4)) and 17 short-LC filler bits (random: the short LC is
                         not encoded here)
  fsk4_rrc()             4FSK at 4800 sym/s: symbols through a root-raised-cosine (alpha 0.2, unit DC gain) frequency
                         filter, +-648 / +-1944 Hz, phase continuous (ETSI TS 102 361-1 10.2)

Block layouts and masks come from the stage-3 module (nacw/stage3_demod/waveforms/dmr.py, sources there).
SYNTH (DmrSynth) is the test transmitter of the stage tests: 0.45 s of a repeater (BS outbound, both slots with
CACH, a voice call or a data / CSBK exchange on one slot, idle bursts on the other) or of a subscriber / direct-mode
radio (one burst per 60 ms), random colour code, ids, privacy state (clear, privacy bit, privacy bit + PI header).
"""
from __future__ import annotations

import numpy as np

from ...core.bits import int_to_bits
from ...core.dsp.filters import rrc_taps
from ...core.dsp.fsk4 import dibits_to_symbols
from ...core.fec import bptc, golay
from ...core.types import Payload
from ...stage3_demod.waveforms.dmr import DMR_SYNCS, bytes_to_bits, cach_bits, crc_block, rs_block
from ._base import Synth

DMR_FS = 48e3
DMR_SPS = 10
# MMDVMHost DMRDefines.h DMR_IDLE_DATA (33 octets after the 2-octet tag): its BPTC block decodes to these 12 octets
IDLE_BLOCK = bytes.fromhex("ff83df1732094ed1e7cd8a91")
# MMDVMHost DMRDefines.h DMR_SILENCE_DATA: three AMBE+2 silence frames (bits 0-107 and 156-263 are used)
SILENCE_BURST = bytes([0xB9, 0xE8, 0x81, 0x52, 0x61, 0x73, 0x00, 0x2A, 0x6B, 0xB9, 0xE8, 0x81, 0x52, 0x60, 0x00, 0x00,
                       0x00, 0x00, 0x00, 0x01, 0x73, 0x00, 0x2A, 0x6B, 0xB9, 0xE8, 0x81, 0x52, 0x61, 0x73, 0x00, 0x2A, 0x6B])
DT = {"pi": 0, "lc_header": 1, "terminator": 2, "csbk": 3, "data_header": 6, "rate12": 7, "idle": 9}


def dmr_burst_symbols(sync_name: str, rng) -> np.ndarray:
    """One 264-bit burst: 108 payload bits + 48 sync bits + 108 payload bits (132 dibits, 27.5 ms)."""
    sync = dibits_to_symbols(int_to_bits(DMR_SYNCS[sync_name], 48))
    pay = lambda: dibits_to_symbols(rng.integers(0, 2, 108).astype(np.uint8))  # noqa: E731
    return np.concatenate([pay(), sync, pay()])


# ------------------------------------------------------------------------------------------ blocks
def full_lc(dst: int, src: int, group: bool = True, privacy: bool = False, fid: int = 0) -> bytes:
    """9-octet full LC: FLCO 0 (group voice) or 3 (unit to unit), FID, service options (privacy 0x40), destination, source."""
    opt = 0x40 if privacy else 0
    return bytes([0 if group else 3, fid, opt]) + int(dst).to_bytes(3, "big") + int(src).to_bytes(3, "big")


def lc_header_block(lc: bytes) -> bytes:
    return rs_block(lc, DT["lc_header"])


def terminator_block(lc: bytes) -> bytes:
    return rs_block(lc, DT["terminator"])


def preamble_csbk_block(dst: int, src: int, group: bool = True, data: bool = True, blocks: int = 1) -> bytes:
    """Preamble CSBK (CSBKO 0x3D, FID 0, last block)."""
    b = bytes([0x80 | 0x3D, 0x00, (0x80 if data else 0) | (0x40 if group else 0), blocks & 0xFF])
    return crc_block(b + int(dst).to_bytes(3, "big") + int(src).to_bytes(3, "big"), DT["csbk"])


def pi_header_block(algid: int, key_id: int, mi: int, dst: int, fid: int = 0x10) -> bytes:
    """PI header: ALGID, FID, key id, 32-bit MI, destination (dsd-fme dmr_pi.c / ok-dmrlib layout)."""
    b = bytes([algid & 0xFF, fid & 0xFF, key_id & 0xFF]) + int(mi).to_bytes(4, "big") + int(dst).to_bytes(3, "big")
    return crc_block(b, DT["pi"])


def data_header_block(dst: int, src: int, group: bool = True, blocks: int = 1, sap: int = 4) -> bytes:
    """Unconfirmed data header (DPF 2): G/I, destination, source, blocks to follow."""
    b = bytes([(0x80 if group else 0) | 0x02, (sap & 0xF) << 4]) + int(dst).to_bytes(3, "big") + int(src).to_bytes(3, "big")
    return crc_block(b + bytes([0x80 | (blocks & 0x7F), 0x00]), DT["data_header"])


def data_burst_bits(sync_name: str, cc: int, data_type: int, block12: bytes) -> np.ndarray:
    """264 bits: BPTC(196,96) of the block around slot type + sync + slot type."""
    raw = bptc.bptc_encode(bytes_to_bits(block12[:12]))
    st = int_to_bits(golay.encode2087((cc & 0xF) << 4 | (data_type & 0xF)), 20)
    sync = int_to_bits(DMR_SYNCS[sync_name], 48)
    return np.concatenate([raw[:98], st[:10], sync, st[10:], raw[98:]]).astype(np.uint8)


def voice_burst_bits(sync_name: str | None, rng) -> np.ndarray:
    """264 bits: AMBE+2 silence around the voice sync (burst A, sync_name given) or 48 random EMB / embedded bits."""
    v = bytes_to_bits(SILENCE_BURST)
    mid = int_to_bits(DMR_SYNCS[sync_name], 48) if sync_name else rng.integers(0, 2, 48).astype(np.uint8)
    return np.concatenate([v[:108], mid, v[156:]]).astype(np.uint8)


def bits_to_symbols(bits) -> np.ndarray:
    return dibits_to_symbols(np.asarray(bits, dtype=np.uint8))


def fsk4_rrc(symbols, fs: float = DMR_FS) -> np.ndarray:
    """4FSK at 4800 sym/s (fs = 48 kHz): RRC (alpha 0.2, unit DC gain) frequency pulses, 648 Hz per symbol unit."""
    sps = int(round(fs / 4800.0))
    h = rrc_taps(0.2, sps, 8).astype(np.float64)
    h = h / h.sum() * sps
    up = np.zeros(len(symbols) * sps)
    up[::sps] = np.asarray(symbols, dtype=np.float64)
    f = np.convolve(up, h, mode="full")[len(h) // 2: len(h) // 2 + len(up)] * 648.0
    return np.exp(2j * np.pi * np.cumsum(f) / fs).astype(np.complex64)


def bs_channel_symbols(bursts: list[tuple[int, np.ndarray]], at_busy: bool = True, rng=None) -> np.ndarray:
    """BS outbound: for each (timeslot 1 / 2, 264 burst bits) a CACH (TACT: AT, TC = slot, LCSS first / continuation /
    last over four CACHs; random short-LC filler) then the burst: 144 symbols per 30 ms slot, continuous."""
    rng = rng or np.random.default_rng(0)
    out = []
    for i, (ts, b) in enumerate(bursts):
        lcss = (1, 3, 3, 2)[i % 4]
        cach = cach_bits(int(at_busy), ts - 1, lcss, rng.integers(0, 2, 17))
        out.append(bits_to_symbols(np.concatenate([cach, b])))
    return np.concatenate(out) if out else np.zeros(0)


# ------------------------------------------------------------------------------------------ test transmitter
class DmrSynth(Synth):
    """0.45 s of DMR at 48 kHz (RRC 4FSK, +-1944 Hz): a repeater (BS outbound: CACH + bursts every 30 ms; a voice call
    with voice LC headers / PI header / voice superframe / terminators, or a preamble-CSBK + data-header exchange, on one
    slot and idle bursts on the other), or a subscriber / direct-mode radio (one burst per 60 ms: voice LC headers then
    voice). Random colour code, group / unit ids and privacy state."""

    waveform_id = "dmr"
    fs = DMR_FS
    fc_hz = 463.9125e6
    bw_hz = 12.5e3
    duration_s = 0.45
    max_f_off_hz = 10e3            # radio offset + detector-box inaccuracy (the front end centres up to ~18 kHz)
    max_t_off_s = 0.03
    confirm_expected = True
    verify_min_snr_db = 10.0
    confirm_min_snr_db = 10.0

    def frames(self, rng):
        dur = self.duration_s
        n_slots = int(dur / 0.030)
        kind = str(rng.choice(["bs_voice", "bs_data", "ms_voice"], p=[0.5, 0.25, 0.25]))
        cc = int(rng.integers(0, 16))
        group = bool(rng.random() < 0.7)
        dst = int(rng.integers(1, 1 << 16)) if group else int(rng.integers(1, 1 << 24))
        src = int(rng.integers(1, 1 << 24))
        mode = str(rng.choice(["clear", "privacy_bit", "pi_header"])) if kind != "bs_data" else "none"
        privacy = mode in ("privacy_bit", "pi_header")
        algid = int(rng.choice([0x21, 0x24, 0x25])) if mode == "pi_header" else None
        lc = full_lc(dst, src, group, privacy, fid=0x10 if mode == "pi_header" else 0)
        truth = {"kind": kind, "cc": cc, "dst": dst, "src": src, "group": group, "privacy": privacy if mode != "none" else None,
                 "algid": algid, "mode": mode}
        if kind == "ms_voice":
            fam = str(rng.choice(["MS", "DM_TS1", "DM_TS2"], p=[0.6, 0.2, 0.2]))
            dsync, vsync = (("MS_data", "MS_voice") if fam == "MS" else (f"{fam}_data", f"{fam}_voice"))
            seq = self._call(cc, lc, dsync, vsync, mode, algid, dst, rng, n_slots // 2, ending=False)
            buf = np.zeros(int(dur * self.fs), dtype=np.complex64)
            for i, b in enumerate(seq):                           # one 27.5 ms burst per 60 ms frame, no CACH
                x = fsk4_rrc(bits_to_symbols(b))
                n0 = int(round(i * 0.060 * self.fs))
                n = min(len(x), len(buf) - n0)
                if n > 0:
                    buf[n0: n0 + n] = x[:n]
            truth["n_bursts"] = len(seq)
            return buf, truth
        call_ts = int(rng.integers(1, 3))
        n_call = (n_slots + 1) // 2
        if kind == "bs_voice":
            seq = self._call(cc, lc, "BS_data", "BS_voice", mode, algid, dst, rng, n_call, ending=bool(rng.random() < 0.4))
        else:
            seq = [data_burst_bits("BS_data", cc, DT["csbk"], preamble_csbk_block(dst, src, group, True, n))
                   for n in range(3, 0, -1)]
            seq.append(data_burst_bits("BS_data", cc, DT["data_header"], data_header_block(dst, src, group, max(n_call - 4, 1))))
            while len(seq) < n_call:
                seq.append(data_burst_bits("BS_data", cc, DT["rate12"], bytes(int(v) for v in rng.integers(0, 256, 12))))
        idle = data_burst_bits("BS_data", cc, DT["idle"], IDLE_BLOCK)
        bursts, ci = [], 0
        for k in range(n_slots):
            ts = call_ts if k % 2 == 0 else 3 - call_ts
            if ts == call_ts and ci < len(seq):
                bursts.append((ts, seq[ci]))
                ci += 1
            else:
                bursts.append((ts, idle))
        x = fsk4_rrc(bs_channel_symbols(bursts, True, rng))
        buf = np.zeros(int(dur * self.fs), dtype=np.complex64)
        buf[: min(len(x), len(buf))] = x[: len(buf)]
        truth["call_slot"] = call_ts
        truth["n_bursts"] = n_slots
        return buf, truth

    @staticmethod
    def _call(cc, lc, dsync, vsync, mode, algid, dst, rng, n, ending=False) -> list[np.ndarray]:
        """Voice call bursts of one slot: 3 voice LC headers (+ a PI header), voice superframes (A = sync, B-F EMB),
        or the end of a call (voice, then terminators with LC)."""
        hdr = data_burst_bits(dsync, cc, DT["lc_header"], lc_header_block(lc))
        pi = (data_burst_bits(dsync, cc, DT["pi"], pi_header_block(algid, int(rng.integers(1, 256)), int(rng.integers(0, 1 << 32)), dst))
              if mode == "pi_header" else None)
        voice = [voice_burst_bits(vsync if i % 6 == 0 else None, rng) for i in range(max(n, 1))]
        if ending:
            term = data_burst_bits(dsync, cc, DT["terminator"], terminator_block(lc))
            k = max(n - 3, 1)
            seq = voice[:k] + [term, term, term]
        else:
            seq = [hdr, hdr, hdr] + ([pi] if pi is not None else []) + voice
        return seq[:n]

    def check(self, truth, d):
        f = d.fields
        if not (d.ok and f.get("colour_code") == truth["cc"]):
            return False
        ids = set(f.get("ids", []))
        if truth["dst"] not in ids or truth["src"] not in ids:
            return False
        if truth["privacy"] is None:
            return d.payload == Payload.UNKNOWN
        if d.payload not in (Payload.ENCRYPTED, Payload.CLEAR):
            return False
        if (d.payload == Payload.ENCRYPTED) != bool(truth["privacy"]):
            return False
        pis = f.get("pi_header", [])
        return not pis or (truth["algid"] is not None and all(p["algid"] == truth["algid"] for p in pis))


SYNTH = DmrSynth()

