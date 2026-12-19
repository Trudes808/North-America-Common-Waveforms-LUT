"""NRSC-5 FM PIDS logical channel: PM interleaver II positions, rate-2/5 tail-biting Viterbi, descrambler, the SIS PDU
CRC and the Station Information Service fields. Host NumPy (80-bit PDUs, one per L1 block).

    pos = pids_positions()                 # (200,) column index into a 32 x 720 PM block (row, column) of PIDS bit j
    bits, metric = pids_viterbi(soft200)    # depuncture [1 1 1 1 1 0], K = 7 133 / 171 / 165 tail-biting -> 80 bits
    pdu = pdu_from_coded(bits)              # descramble (x^11 + x^2 + 1, 0111 1111 111) and undo the byte order
    crc_ok(pdu)                             # the on-air SIS check (see CRC below)
    msgs = parse_sis(pdu)                   # station id, call sign, names, location, service information, parameters

Constants and where they were checked:
  * Interleaver II (1011s 10.2.4, Table 10-17: J = 20, B = 16, C = 36, b = 200, I0 = 365440, v = [10 2 18 6 14 8 16
    0 12 4 11 3 19 7 15 9 17 1 13 5]); the same equations in nrsc5 decode.c interleaver_ii and gr-nrsc5
    l1_fm_encoder_impl.cc interleaver_ii. Bit j of a PIDS frame goes to partition v[j mod 20], k = (j div 20) + 1142,
    row (11 k) mod 32 of the block, column (11 k + k div 288) mod 36 of the partition.
  * Code: rate 1/3 K = 7 mother code 133 / 171 / 165 (1011s Table 9-2), punctured to 2/5 with the matrix
    [1 1; 1 1; 1 0] and serialised g1,0 g2,0 g3,0 g1,1 g2,1 (1011s Figure 9-4); tail-biting (1011s 9.3.5: the last
    K-1 bits initialise the encoder); nrsc5 decode.c (depuncture [1 1 1 1 1 0], CONV_TERM_TAIL_BITING) and gr-nrsc5
    conv_enc agree.
  * Scrambler: P(x) = 1 + x^2 + x^11, reset to 0111 1111 111 every transfer frame (1011s 8.2); the bit-level LFSR is
    nrsc5 decode.c descramble / gr-nrsc5 scramble (state 0x3ff, out = s9 ^ s0, shift right, out into bit 10).
  * Byte order: 1020s 4 says bit 0 (Type) is the first bit L1 interleaves; both open implementations reverse the
    bits of every byte between L2 and L1 (nrsc5 pids.c pids_frame_push, gr-nrsc5 encode_l2_pdu reverse_bytes).
    This module follows the implementations; the real captures settle it (see tests / the waveform report).
  * CRC: 1020s 4.11 specifies g(x) = x^12 + x^11 + x^3 + x + 1 over bits 79:0. gr-nrsc5 sis_encoder_impl.cc says "the
    specified CRC is incorrect. It's actually a 16-bit CRC truncated to 12 bits, and g(x) = x^16 + x^11 + x^3 + x + 1"
    and XORs 0x955; nrsc5 pids.c checks the same. `crc12_onair` is that check (written as a polynomial remainder,
    tested equal to the transcribed nrsc5 loop); `crc12_text` is the 1020s text, kept to report which one the air
    passes.
  * SIS fields: 1020s 4.1 (station ID: 2 x 5-bit country characters, 3 reserved, 19-bit FCC facility ID), 4.2.1
    (short name: 4 x 5-bit characters + 2-bit extension, 01 = "-FM"), 4.2.2 (long name), 4.4 (location), 4.6
    (service information, Access 0 = public, 1 = restricted), Table 4-1 payload sizes; nrsc5 pids.c sis_decode for
    the universal short name / slogan (MSG 8) and the SIS parameter message (MSG 7).
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from .viterbi import ConvCode

PM_V = (10, 2, 18, 6, 14, 8, 16, 0, 12, 4, 11, 3, 19, 7, 15, 9, 17, 1, 13, 5)
PM_J, PM_B, PM_C = 20, 16, 36
PIDS_B = 200
PM_I0 = 365440
PIDS_BITS = 80
PUNCTURE_2_5 = (1, 1, 1, 1, 1, 0)                 # over g1,i g2,i g3,i g1,i+1 g2,i+1 g3,i+1
CODE = ConvCode(7, (0o133, 0o171, 0o165))

CRC16_POLY = (1 << 16) | (1 << 11) | (1 << 3) | (1 << 1) | 1      # on air (gr-nrsc5, nrsc5)
CRC_XOR = 0x955
CRC12_TEXT_POLY = (1 << 12) | (1 << 11) | (1 << 3) | (1 << 1) | 1  # 1020s 4.11 as written

CHARS5 = "ABCDEFGHIJKLMNOPQRSTUVWXYZ ?-*$"                          # 1020s Tables 4-3 / 4-5 (31 = reserved)
PAYLOAD_BITS = {0: 32, 1: 22, 2: 58, 3: 32, 4: 27, 5: 58, 6: 27, 7: 22, 8: 58, 9: 58, 10: 27}
MSG_NAMES = {0: "station_id", 1: "short_name", 2: "long_name", 3: "reserved", 4: "location", 5: "station_message",
             6: "service_info", 7: "sis_parameter", 8: "universal_name_or_slogan", 9: "emergency_alert",
             10: "adv_service_info"}


@lru_cache(maxsize=1)
def pids_positions() -> np.ndarray:
    """(200,) flat index row * 720 + column into one 32 x 720 PM interleaver block for PIDS coded bit j."""
    j = np.arange(PIDS_B)
    part = np.array(PM_V)[j % len(PM_V)]
    k = (j // PM_J) % (PIDS_B // PM_J) + PM_I0 // (PM_J * PM_B)
    row = (11 * k) % 32
    col = (11 * k + k // (32 * 9)) % PM_C
    out = row * (PM_J * PM_C) + part * PM_C + col
    out.setflags(write=False)
    return out


def depuncture(soft200: np.ndarray) -> np.ndarray:
    """(..., 200) punctured soft bits -> (..., 240) mother-code order with 0 (erasure) at the punctured g3,odd."""
    s = np.asarray(soft200, dtype=np.float64)
    out = np.zeros(s.shape[:-1] + (240,), dtype=np.float64)
    keep = np.tile(np.array(PUNCTURE_2_5, bool), 40)
    out[..., keep] = s
    return out


def pids_viterbi(soft200: np.ndarray) -> tuple[np.ndarray, float]:
    """Tail-biting Viterbi of one PIDS frame: (80 bits uint8, path metric normalised to 1 = every coded bit agrees)."""
    return CODE.decode(depuncture(soft200), tail_biting=True)


def viterbi_tb_batch(soft: np.ndarray, code: ConvCode = CODE) -> tuple[np.ndarray, np.ndarray]:
    """The wrap-around tail-biting Viterbi of `ConvCode.decode` (three copies, decisions of the middle one) for M frames
    at once: soft (M, T * n) mother-code order, + = 1, 0 = erasure. Returns (bits (M, T) uint8, metric (M,))."""
    x = np.asarray(soft, dtype=np.float64)
    M = x.shape[0]
    x = x.reshape(M, -1, code.n)
    T = x.shape[1]
    ext = np.concatenate([x, x, x], axis=1)
    sign = 2.0 * code.out.astype(np.float64) - 1.0                                         # (S, 2, n)
    ps, pu = code.pred_s, code.pred_u
    bm = np.einsum("sun,mtn->mtsu", sign, ext)                                             # (M, 3T, S, 2)
    pm = np.zeros((M, code.S))
    dec = np.zeros((3 * T, M, code.S), dtype=np.uint8)
    for t in range(3 * T):
        cand = pm[:, ps] + bm[:, t][:, ps, pu[:, None]]                                    # (M, S, 2)
        ch = np.argmax(cand, axis=2)
        dec[t] = ch
        pm = np.take_along_axis(cand, ch[..., None], axis=2)[..., 0]
        pm -= pm.max(axis=1, keepdims=True)
    s = np.argmax(pm, axis=1)
    bits3 = np.zeros((M, 3 * T), dtype=np.uint8)
    mi = np.arange(M)
    for t in range(3 * T - 1, -1, -1):
        bits3[:, t] = pu[s]
        s = ps[s, dec[t, mi, s]]
    bits = bits3[:, T: 2 * T]
    metric = np.zeros(M)
    flat = x.reshape(M, -1)
    for m in range(M):
        coded = code.encode(bits[m], tail_biting=True)
        metric[m] = float(np.sum((2.0 * coded - 1.0) * flat[m]) / max(np.sum(np.abs(flat[m])), 1e-12))
    return bits, metric


@lru_cache(maxsize=4)
def scrambler(n: int = PIDS_BITS) -> np.ndarray:
    """The scrambling sequence of one transfer frame (nrsc5 / gr-nrsc5 LFSR, 1011s 8.2 polynomial and reset state)."""
    reg = 0x3FF
    out = np.zeros(n, dtype=np.uint8)
    for i in range(n):
        b = ((reg >> 9) ^ reg) & 1
        out[i] = b
        reg = (reg >> 1) | (b << 10)
    out.setflags(write=False)
    return out


def byte_reverse(bits: np.ndarray) -> np.ndarray:
    """Reverse the bit order inside every 8-bit group (its own inverse)."""
    b = np.asarray(bits)
    return b.reshape(-1, 8)[:, ::-1].reshape(b.shape)


def pdu_from_coded(decoded80: np.ndarray, reverse: bool = True) -> np.ndarray:
    """Viterbi output -> SIS PDU bits 0..79 (descrambled; byte order undone unless reverse=False)."""
    x = (np.asarray(decoded80, dtype=np.uint8) ^ scrambler(PIDS_BITS)).astype(np.uint8)
    return byte_reverse(x) if reverse else x


def crc12_onair(pdu: np.ndarray) -> int:
    """The SIS check as transmitted (nrsc5 pids.c crc12 / gr-nrsc5 sis_encoder_impl.cc crc12, written as a remainder):
    with M(x) = sum_i b_i x^(i + 16) over PDU bits 0..67, rem = M mod (x^16 + x^11 + x^3 + x + 1); CRC bit 68 + m =
    coefficient of x^(4 + m) of rem, then XOR 0x955 (bit 68 = its MSB). Returned as the 12-bit value bits 68..79
    must carry, MSB = bit 68."""
    v = 0
    for i in range(68):
        if pdu[i]:
            v |= 1 << (i + 16)
    g = CRC16_POLY
    while v.bit_length() > 16:
        v ^= g << (v.bit_length() - 17)
    out = 0
    for m in range(12):
        out = (out << 1) | ((v >> (4 + m)) & 1)
    return out ^ CRC_XOR


def crc12_text(pdu: np.ndarray) -> int:
    """1020s 4.11 as written: bits 79:68 zeroed, bits 79..0 divided by x^12 + x^11 + x^3 + x + 1, bit 79 first;
    the remainder (MSB = bit 68) is the CRC."""
    reg = 0
    for i in range(79, -1, -1):
        b = int(pdu[i]) if i < 68 else 0
        reg = (reg << 1) | b
        if reg >> 12 & 1:
            reg ^= CRC12_TEXT_POLY
    return reg & 0xFFF


def crc_field(pdu: np.ndarray) -> int:
    v = 0
    for i in range(68, 80):
        v = (v << 1) | int(pdu[i])
    return v


def crc_ok(pdu: np.ndarray, text: bool = False) -> bool:
    p = np.asarray(pdu, dtype=np.uint8)
    return crc_field(p) == (crc12_text(p) if text else crc12_onair(p))


def constant_pdu(pdu: np.ndarray) -> bool:
    """All-zero / all-one PDUs (and the scrambler sequence itself, i.e. an all-zero coded stream) never count."""
    p = np.asarray(pdu, dtype=np.uint8)
    if p.min() == p.max():
        return True
    raw = byte_reverse(p) ^ scrambler(PIDS_BITS)
    return raw.min() == raw.max()


# ------------------------------------------------------------------------------------------ SIS fields
def _int(b, off, n) -> tuple[int, int]:
    v = 0
    for i in range(n):
        v = (v << 1) | int(b[off + i])
    return v, off + n


def _signed(v: int, n: int) -> int:
    return v - (1 << n) if v & (1 << (n - 1)) else v


def _parse_msg(mid: int, b: np.ndarray) -> dict:
    m = {"msg_id": mid, "msg": MSG_NAMES.get(mid, f"msg{mid}")}
    off = 0
    if mid == 0:
        c1, off = _int(b, off, 5)
        c2, off = _int(b, off, 5)
        _, off = _int(b, off, 3)
        fid, off = _int(b, off, 19)
        cc = "".join(CHARS5[c] if c < len(CHARS5) else "?" for c in (c1, c2))
        m.update(country=cc, country_code=(c1 << 5) | c2, facility_id=fid)
    elif mid == 1:
        cs = []
        for _ in range(4):
            c, off = _int(b, off, 5)
            cs.append(CHARS5[c] if c < len(CHARS5) else "?")
        ext, off = _int(b, off, 2)
        name = "".join(cs).rstrip()
        m.update(short_name=name + ("-FM" if ext == 1 else ""), call_sign=name, extension=ext)
    elif mid == 2:
        last, off = _int(b, off, 3)
        cur, off = _int(b, off, 3)
        chars = []
        for _ in range(7):
            c, off = _int(b, off, 7)
            chars.append(c)
        seq, off = _int(b, off, 3)
        m.update(last_frame=last, frame=cur, seq=seq, text="".join(chr(c) for c in chars if 0x20 <= c < 0x7F))
    elif mid == 4:
        hi, off = _int(b, off, 1)
        v, off = _int(b, off, 22)
        alt, off = _int(b, off, 4)
        key = "latitude" if hi else "longitude"
        m.update({key: round(_signed(v, 22) / 8192.0, 4), "altitude_nibble": alt, "high": bool(hi)})
    elif mid in (6, 10):
        cat, off = _int(b, off, 2)
        m["category"] = {0: "audio", 1: "data"}.get(cat, f"reserved{cat}")
        if cat == 0:
            acc, off = _int(b, off, 1)
            prog, off = _int(b, off, 6)
            typ, off = _int(b, off, 8)
            _, off = _int(b, off, 5)
            snd, off = _int(b, off, 5)
            m.update(access="restricted" if acc else "public", program=prog, program_type=typ, sound_experience=snd)
        elif cat == 1:
            acc, off = _int(b, off, 1)
            typ, off = _int(b, off, 9)
            _, off = _int(b, off, 3)
            mime, off = _int(b, off, 12)
            m.update(access="restricted" if acc else "public", service_type=typ, mime_hash=mime)
    elif mid == 7:
        idx, off = _int(b, off, 6)
        val, off = _int(b, off, 16)
        m.update(index=idx, value=val)
    elif mid == 8:
        cur, off = _int(b, off, 4)
        flag, off = _int(b, off, 1)
        m["frame"] = cur
        if flag == 0:
            m["kind"] = "universal_short_name"
            if cur == 0:
                enc, off = _int(b, off, 3)
                app, off = _int(b, off, 1)
                ln, off = _int(b, off, 1)
                m.update(encoding=enc, append_fm=bool(app), n_frames=ln + 1)
            else:
                _, off = _int(b, off, 5)
            n_ch = 6
        else:
            m["kind"] = "slogan"
            if cur == 0:
                enc, off = _int(b, off, 3)
                _, off = _int(b, off, 3)
                ln, off = _int(b, off, 7)
                m.update(encoding=enc, length=ln)
                n_ch = 5
            else:
                _, off = _int(b, off, 5)
                n_ch = 6
        chars = []
        for _ in range(n_ch):
            c, off = _int(b, off, 8)
            chars.append(c)
        m["text"] = "".join(chr(c) for c in chars if 0x20 <= c < 0x7F)
    # 5 (station message) and 9 (emergency alert) carry message text: not read ("identify, do not intercept")
    return m


def parse_sis(pdu: np.ndarray) -> dict:
    """Fields of one SIS PDU (Type 0). Returns {"type", "messages": [...], "time_locked", "adv_alfn"} or {"type": 1}."""
    p = np.asarray(pdu, dtype=np.uint8)
    out = {"type": int(p[0])}
    if p[0] != 0:
        return out
    ext = int(p[1])
    off = 2
    msgs = []
    for _ in range(ext + 1):
        if off + 4 > 64:
            break
        mid, off = _int(p, off, 4)
        n = PAYLOAD_BITS.get(mid)
        if n is None or off + n > 64:
            msgs.append({"msg_id": mid, "msg": "invalid"})
            break
        msgs.append(_parse_msg(mid, p[off: off + n]))
        off += n
    out.update(messages=msgs, time_locked=int(p[65]), adv_alfn=(int(p[66]) << 1) | int(p[67]))
    return out


def decode_pids(soft200: np.ndarray) -> dict:
    """Viterbi + descramble + CRC of one PIDS frame: {"pdu", "crc_ok", "crc_text_ok", "metric", "constant", "sis"}."""
    bits, metric = pids_viterbi(soft200)
    return _finish(bits, metric)


def decode_pids_batch(soft200: np.ndarray) -> list[dict]:
    """`decode_pids` of M frames (M, 200) with one batched Viterbi."""
    s = np.asarray(soft200, dtype=np.float64).reshape(-1, PIDS_B)
    if s.shape[0] == 0:
        return []
    bits, metric = viterbi_tb_batch(depuncture(s))
    return [_finish(bits[m], metric[m]) for m in range(s.shape[0])]


def _finish(bits: np.ndarray, metric: float) -> dict:
    pdu = pdu_from_coded(bits)
    ok = crc_ok(pdu)
    res = {"pdu": pdu, "crc_ok": ok, "crc_text_ok": crc_ok(pdu, text=True), "metric": float(metric),
           "constant": constant_pdu(pdu), "decoded": bits}
    if ok:
        res["sis"] = parse_sis(pdu)
    return res
