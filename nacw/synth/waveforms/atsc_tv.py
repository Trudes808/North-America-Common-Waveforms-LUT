"""Reference transmitter of ATSC 1.0 (8-VSB): MPEG-2 TS with PAT and PSIP (MGT, TVCT, STT) -> randomiser ->
RS(207,187) -> convolutional interleaver -> 12 trellis encoders -> segment / field sync -> pilot + VSB filter.

The round-trip oracle of nacw/stage2_verify/waveforms/atsc_tv.py and nacw/stage3_demod/waveforms/atsc_tv.py. It is
written as a transmitter, block by block in the order of GNU Radio gr-dtv's ATSC transmit flow graph
(file_atsc_tx.grc: pad -> randomizer -> rs_encoder -> interleaver -> trellis_encoder -> field_sync_mux -> 8-VSB
modulator -> RRC 0.1152 at fsym / 2 -> rotation to the channel), not by inverting the receiver:
  * randomiser: gr-dtv atsc_randomize (Galois LFSR, preload 0x018F, mask 0xA638, output taps), reset at each field;
  * RS(207,187): the parity of `nacw.core.fec.rs.ReedSolomon(8, 0x11D, 0, 1, 20)` (the receiver uses the batched
    decoder of fec/rs_batch.py), computed here by its own shift-register loop vectorised over the packets;
  * interleaver: gr-dtv atsc_interleaver_impl, a FIFO per branch (the receiver uses the index formula);
  * trellis: gr-dtv encode_helper with the 8-state next_state / out_symbol tables of atsc_basic_trellis_encoder
    (the receiver decodes the explicit 4-state trellis);
  * field sync: gr-dtv atsc_field_sync_mux (PN511, 3 x PN63 with the middle one inverted in the second field, the
    8-VSB mode word, 92 symbols of PN63 continuation, the last 12 symbols of the previous segment);
  * pilot: DC of 1.25 added to the +-1 .. +-7 symbol levels (A/53), VSB filter g(t) = p(t) exp(j 2 pi fsym/4 t), p the
    root-raised cosine for fsym / 2, roll-off 0.1152, built here from its closed form.
PSIP section layouts: ATSC A/65 as read by tsduck (tsVCT.cpp, tsSTT.cpp, tsMGT.cpp), PSIP base PID 0x1FFB (tsduck
tsTS.h PID_PSIP), table ids 0xC7 / 0xC8 / 0xCD (tsduck tsTID.h); PAT and CRC-32 per ISO/IEC 13818-1.
"""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
from scipy import signal as sps

from ...core.fec.rs import gf
from ...core.seq import atsc as seq_atsc
from ._base import Synth

FSYM = 4.5e6 * 684 / 286
PILOT_FROM_EDGE = (6e6 - FSYM / 2) / 2
PSIP_PID = 0x1FFB
NULL_PID = 0x1FFF
NEXT_STATE = (0, 1, 4, 5, 2, 3, 6, 7, 1, 0, 5, 4, 3, 2, 7, 6, 4, 5, 0, 1, 6, 7, 2, 3, 5, 4, 1, 0, 7, 6, 3, 2)
OUT_SYMBOL = (0, 2, 4, 6, 1, 3, 5, 7, 0, 2, 4, 6, 1, 3, 5, 7, 4, 6, 0, 2, 5, 7, 1, 3, 4, 6, 0, 2, 5, 7, 1, 3)


# ============================================================================================ TS and PSIP
def crc32_mpeg(data: bytes) -> int:
    crc = 0xFFFFFFFF
    for b in data:
        crc ^= b << 24
        for _ in range(8):
            crc = ((crc << 1) ^ 0x04C11DB7) & 0xFFFFFFFF if crc & 0x80000000 else (crc << 1) & 0xFFFFFFFF
    return crc


def _section(table_id: int, ext: int, body: bytes, version: int = 1, private: int = 1) -> bytes:
    """Long-form section: header, table_id_extension, version, section 0 of 0, body, CRC-32."""
    length = 5 + len(body) + 4
    hdr = bytes([table_id, 0x80 | (private << 6) | 0x30 | (length >> 8), length & 0xFF, ext >> 8, ext & 0xFF,
                 0xC0 | (version << 1) | 1, 0, 0])
    s = hdr + body
    return s + crc32_mpeg(s).to_bytes(4, "big")


def pat_section(tsid: int, programs: list[tuple[int, int]]) -> bytes:
    body = b"".join(p.to_bytes(2, "big") + (0xE000 | pid).to_bytes(2, "big") for p, pid in programs)
    return _section(0x00, tsid, body, private=0)


def tvct_section(tsid: int, channels: list[dict]) -> bytes:
    body = bytes([0, len(channels)])
    for c in channels:
        name = (c["short_name"] + "\0" * 7)[:7]
        b = b"".join(ord(ch).to_bytes(2, "big") for ch in name)
        v = (0xF << 28) | (c["major"] << 18) | (c["minor"] << 8) | 0x04           # reserved, major, minor, 8-VSB
        b += v.to_bytes(4, "big")
        b += (0).to_bytes(4, "big") + tsid.to_bytes(2, "big") + c["program"].to_bytes(2, "big")
        flags = (0 << 14) | (0 << 13) | (0 << 12) | (0x3 << 10) | (0 << 9) | (0x7 << 6) | c["service_type"]
        b += flags.to_bytes(2, "big") + c["source_id"].to_bytes(2, "big") + (0xFC00).to_bytes(2, "big")
        body += b
    body += (0xFC00).to_bytes(2, "big")
    return _section(0xC8, tsid, body)


def stt_section(gps_seconds: int, gps_utc_offset: int = 18) -> bytes:
    body = bytes([0]) + gps_seconds.to_bytes(4, "big") + bytes([gps_utc_offset]) + (0x6000).to_bytes(2, "big")
    return _section(0xCD, 0x0000, body)


def mgt_section(tvct_bytes: int) -> bytes:
    body = bytes([0]) + (1).to_bytes(2, "big")
    body += (0x0000).to_bytes(2, "big") + (0xE000 | PSIP_PID).to_bytes(2, "big") + bytes([0xE1])
    body += tvct_bytes.to_bytes(4, "big") + (0xF000).to_bytes(2, "big")
    body += (0xF000).to_bytes(2, "big")
    return _section(0xC7, 0x0000, body)


def ts_packets_of_section(pid: int, sec: bytes, cc: int) -> tuple[list[bytes], int]:
    """A section in TS packets: pointer_field 0 in the first, 0xFF stuffing at the end."""
    payload = bytes([0]) + sec
    out = []
    first = True
    while payload:
        chunk, payload = payload[:184], payload[184:]
        chunk = chunk + b"\xff" * (184 - len(chunk))
        hdr = bytes([0x47, (0x40 if first else 0) | (pid >> 8), pid & 0xFF, 0x10 | (cc & 0xF)])
        out.append(hdr + chunk)
        cc = (cc + 1) & 0xF
        first = False
    return out, cc


def ts_stream(rng, n_packets: int, tsid: int, channels: list[dict], gps_seconds: int, every: int = 24) -> list[bytes]:
    """n_packets TS packets: PAT, MGT, TVCT and STT repeated every `every` packets, random PES-like payload on the
    channels' video / audio PIDs (scrambling control 00), null packets."""
    pat = pat_section(tsid, [(c["program"], 0x30 + 0x10 * i) for i, c in enumerate(channels)])
    tvct = tvct_section(tsid, channels)
    tables = [(0x0000, pat), (PSIP_PID, mgt_section(len(tvct))), (PSIP_PID, tvct), (PSIP_PID, stt_section(gps_seconds))]
    cc = {}
    pkts = []
    i = 0
    while len(pkts) < n_packets:
        if i % every == 0:
            for pid, sec in tables:
                p, cc[pid] = ts_packets_of_section(pid, sec, cc.get(pid, 0))
                pkts += p
        pid = int(rng.choice([0x31, 0x34, NULL_PID]))
        c = cc.get(pid, 0)
        body = rng.integers(0, 256, 184, dtype=np.uint8).tobytes() if pid != NULL_PID else b"\xff" * 184
        pkts.append(bytes([0x47, pid >> 8, pid & 0xFF, 0x10 | c]) + body)
        cc[pid] = (c + 1) & 0xF
        i += 1
    return pkts[:n_packets]


# ============================================================================================ channel coding
@lru_cache(maxsize=1)
def randomizer_bytes() -> np.ndarray:
    """gr-dtv atsc_randomize, one field: (312 x 187,) uint8."""
    st = 0x018F
    out = np.zeros(312 * 187, dtype=np.uint8)
    taps = (0x8000, 0x2000, 0x1000, 0x0200, 0x0020, 0x0010, 0x0008, 0x0004)
    for i in range(out.size):
        out[i] = sum(1 << b for b, m in enumerate(taps) if st & m)
        st = (((st ^ 0xA638) >> 1) | 0x8000) if st & 1 else st >> 1
    out.setflags(write=False)
    return out


def rs_parity(msgs: np.ndarray) -> np.ndarray:
    """RS(207,187) parity (P, 20) of messages (P, 187): msg(x) x^20 mod g(x), g with roots alpha^0 .. alpha^19 over
    GF(256) / 0x11D, by the systematic encoder's shift register, vectorised over the packets."""
    f = gf(8, 0x11D)
    g = [1]
    for i in range(20):
        root = f.pow_alpha(i)
        ng = g + [0]
        for j in range(len(g)):
            ng[j + 1] ^= f.mul(g[j], root)
        g = ng
    exp, log = f.exp, f.log
    glog = np.array([log[c] if c else -1 for c in g[1:]], dtype=np.int64)
    P = msgs.shape[0]
    rem = np.zeros((P, 20), dtype=np.int64)
    for s in range(msgs.shape[1]):
        fb = msgs[:, s].astype(np.int64) ^ rem[:, 0]
        rem = np.concatenate([rem[:, 1:], np.zeros((P, 1), dtype=np.int64)], axis=1)
        nz = fb != 0
        lf = np.where(nz, log[np.where(nz, fb, 1)], 0)
        prod = np.where(nz[:, None] & (glog[None, :] >= 0), exp[(lf[:, None] + glog[None, :]) % 255], 0)
        rem ^= prod
    return rem.astype(np.uint8)


def interleave(segments: np.ndarray, state: dict) -> np.ndarray:
    """gr-dtv atsc_interleaver_impl: (n, 207) RS packets in -> (n, 207) out; `state` carries the FIFOs across calls.
    The commutator starts at branch 0 with the first data segment of a field (the caller starts on a field)."""
    I, J = 52, 4
    regs = state.setdefault("regs", [[0] * (c * J) for c in range(I)])
    ptrs = state.setdefault("ptrs", [0] * I)
    com = state.get("com", 0)
    out = np.zeros_like(segments)
    flat_in = segments.reshape(-1)
    flat_out = out.reshape(-1)
    for i in range(flat_in.size):
        v = int(flat_in[i])
        if com == 0:
            flat_out[i] = v
        else:
            p = ptrs[com]
            flat_out[i] = regs[com][p]
            regs[com][p] = v
            ptrs[com] = (p + 1) % (com * J)
        com = (com + 1) % I
    state["com"] = com
    return out


@lru_cache(maxsize=1)
def _encode_helper_order():
    """gr-dtv encode_helper replayed on indices for one 12-segment group: per data symbol (12 x 828, transmission
    order), the encoder, the byte of the group (0 .. 2483) and the shift."""
    enc_l, byte_l, sh_l = [], [], []
    encoder, skip, out, next_seg = 8, 0, 0, 0
    buf = [0] * 12
    for chunk in range(0, 12 * 207, 12):
        if out >= next_seg:
            encoder = (encoder + 4) % 12
            skip = 1
        for i in range(12):
            buf[encoder] = chunk + i
            encoder = (encoder + 1) % 12
        for shift in (6, 4, 2, 0):
            if out >= next_seg:
                out += 4
                next_seg = out + 828
                if not skip:
                    encoder = (encoder + 4) % 12
                skip = 0
            for _ in range(12):
                enc_l.append(encoder)
                byte_l.append(buf[encoder])
                sh_l.append(shift)
                out += 1
                encoder = (encoder + 1) % 12
    return np.array(enc_l), np.array(byte_l), np.array(sh_l)


def trellis_encode(groups: np.ndarray, states: np.ndarray) -> np.ndarray:
    """(G, 2484) interleaved bytes (12 segments each) -> (G, 12, 828) symbol indices 0..7 (level 2 s - 7); `states`
    (12,) the 8-state encoders, updated in place."""
    enc, byt, sh = _encode_helper_order()
    G = groups.shape[0]
    dib = ((groups[:, byt] >> sh[None, :]) & 3).astype(np.int64)                 # (G, 9936) in output order
    out = np.zeros((G, 9936), dtype=np.int64)
    ns = np.array(NEXT_STATE)
    os_ = np.array(OUT_SYMBOL)
    order = [np.nonzero(enc == e)[0] for e in range(12)]
    pos = np.stack(order)                                                        # (12, 828)
    for g in range(G):
        d = dib[g, pos]                                                           # (12, 828)
        o = np.zeros((12, 828), dtype=np.int64)
        st = states
        for k in range(828):
            idx = (st << 2) + d[:, k]
            o[:, k] = os_[idx]
            st = ns[idx]
        states[:] = st
        out[g, pos] = o
    return out.reshape(G, 12, 828)


def field_sync_symbols(field: int, prev12: np.ndarray) -> np.ndarray:
    """The 832 levels of a field-sync segment (gr-dtv atsc_field_sync_mux): sync, PN511, PN63 x 3 (the middle inverted
    in field 1), mode word, 92 x PN63 continuation, the last 12 symbols of the previous data segment."""
    pn511 = np.asarray(seq_atsc.pn511()).astype(np.int64)
    pn63 = np.asarray(seq_atsc.pn63()).astype(np.int64)
    bits = [1, 0, 0, 1] + list(pn511) + list(pn63) + list(pn63 ^ field) + list(pn63)
    mode = [(0x0A5F5A >> (23 - i)) & 1 for i in range(24)]
    bits += mode + [int(pn63[j % 63]) for j in range(92)]
    lev = np.array(bits, dtype=np.float32) * 10.0 - 5.0
    return np.concatenate([lev, prev12.astype(np.float32)])


# ============================================================================================ modulator
def vsb_filter_taps(span_sym: int = 40) -> np.ndarray:
    """VSB pulse at 2 samples per symbol: RRC for symbol rate fsym / 2 (4 samples per its symbol), roll-off 0.1152,
    closed form, times exp(j pi n / 4) (a shift by fsym / 4)."""
    a = 0.1152
    sps_ = 4
    n = np.arange(-span_sym * sps_, span_sym * sps_ + 1, dtype=np.float64)
    t = n / sps_
    h = np.zeros_like(t)
    for i, ti in enumerate(t):
        if abs(ti) < 1e-12:
            h[i] = 1 - a + 4 * a / math.pi
        elif abs(abs(ti) - 1 / (4 * a)) < 1e-9:
            h[i] = a / math.sqrt(2) * ((1 + 2 / math.pi) * math.sin(math.pi / (4 * a)) + (1 - 2 / math.pi) * math.cos(math.pi / (4 * a)))
        else:
            h[i] = (math.sin(math.pi * ti * (1 - a)) + 4 * a * ti * math.cos(math.pi * ti * (1 + a))) / (math.pi * ti * (1 - (4 * a * ti) ** 2))
    h /= math.sqrt(np.sum(h ** 2))
    return (h * np.exp(1j * np.pi * n / 4)).astype(np.complex128)


def modulate(levels: np.ndarray, fs: float, pilot: float = 1.25, echoes=()) -> np.ndarray:
    """8-level symbols (+ pilot DC) -> complex baseband at fs, the 6 MHz channel centred on 0 Hz. `echoes`: (delay_us,
    gain complex) paths added at 2 fsym before resampling."""
    fs2 = 2 * FSYM
    u = np.zeros(2 * levels.size, dtype=np.complex128)
    u[0::2] = levels + pilot
    x = np.convolve(u, vsb_filter_taps(), mode="full")
    for d_us, g in echoes:
        d = int(round(d_us * 1e-6 * fs2))
        if 0 < d < x.size:
            x[d:] += g * x[:-d]
    t = np.arange(x.size) / fs2
    x = x * np.exp(2j * np.pi * (-3e6 + PILOT_FROM_EDGE) * t)
    if abs(fs - fs2) > 1:
        from fractions import Fraction
        fr = Fraction(fs / fs2).limit_denominator(1000)
        x = sps.resample_poly(x, fr.numerator, fr.denominator)
    return x.astype(np.complex64)


# ============================================================================================ test transmitter
def _rand_name(rng) -> str:
    return ("K" if rng.random() < 0.5 else "W") + "".join(chr(int(c)) for c in rng.integers(65, 91, 3))


class AtscTvSynth(Synth):
    """An ATSC 1.0 station: a random TSID, 1 - 3 virtual channels (short names like 'KABC-HD', major.minor), the
    PSIP tables repeated every 24 packets; 2 fields' worth of segments starting at a random segment of the field
    (so the capture holds one or two field syncs), optionally a static echo; 35 ms."""

    waveform_id = "atsc_tv"
    fs = 2 * FSYM / 2                   # 10.762 MSps (one sample per symbol: the verifier's extraction rate)
    fc_hz = 527e6                       # UHF channel 23
    bw_hz = 5.38e6
    duration_s = 0.035
    max_f_off_hz = 2e3
    max_t_off_s = 1e-3
    verify_min_snr_db = 10.0
    confirm_min_snr_db = 15.0

    def frames(self, rng, echoes=None):
        n_seg = int(self.duration_s * FSYM / 832) + 2
        start = int(rng.integers(0, 313))                    # segment of the field where the capture starts
        tsid = int(rng.integers(1, 0xFFFF))
        call = _rand_name(rng)
        n_ch = int(rng.integers(1, 4))
        major = int(rng.integers(2, 70))
        chans = [{"short_name": (call + ("-HD" if i == 0 else f"-{i + 1}"))[:7], "major": major, "minor": i + 1,
                  "program": i + 1, "service_type": 2, "source_id": i + 1} for i in range(n_ch)]
        gps = int(rng.integers(1.3e9, 1.5e9))
        # transmit whole fields from a field start, then cut the capture out of them
        n_fields = -(-(start + n_seg) // 313) + 1
        pkts = ts_stream(rng, n_fields * 312, tsid, chans, gps)
        data = np.frombuffer(b"".join(pkts), dtype=np.uint8).reshape(-1, 188)[:, 1:]
        prbs = randomizer_bytes().reshape(312, 187)
        rnd = data ^ np.tile(prbs, (n_fields, 1))
        cw = np.concatenate([rnd, rs_parity(rnd)], axis=1)
        il = interleave(cw, {})
        st = np.zeros(12, dtype=np.int64)
        sym = trellis_encode(il.reshape(-1, 12 * 207), st).reshape(n_fields * 312, 828)
        lev = (2.0 * sym - 7.0).astype(np.float32)
        segs = []
        sync = np.array([5, -5, -5, 5], dtype=np.float32)
        prev = np.zeros(12, dtype=np.float32)
        for f in range(n_fields):
            segs.append(field_sync_symbols(f & 1, prev))
            for s in range(312):
                row = lev[f * 312 + s]
                segs.append(np.concatenate([sync, row]))
            prev = segs[-1][-12:]
        allsym = np.concatenate(segs)[start * 832: (start + n_seg) * 832]
        if echoes is None:
            echoes = []
            if rng.random() < 0.5:
                echoes = [(float(rng.uniform(0.3, 5.0)), complex(rng.uniform(0.1, 0.3) * np.exp(2j * np.pi * rng.random())))]
        x = modulate(allsym, self.fs, echoes=echoes)
        truth = {"tsid": tsid, "channels": [f"{c['major']}.{c['minor']} {c['short_name']}" for c in chans],
                 "first_segment": start, "echoes": echoes, "gps_seconds": gps}
        return x, truth

    def check(self, truth, d):
        f = d.fields
        if not d.ok or f.get("tsid") != truth["tsid"]:
            return False
        got = {f"{c['major']}.{c['minor']} {c['short_name']}" for c in f.get("virtual_channels", [])}
        return not got or got == set(truth["channels"])


SYNTH = AtscTvSynth()
