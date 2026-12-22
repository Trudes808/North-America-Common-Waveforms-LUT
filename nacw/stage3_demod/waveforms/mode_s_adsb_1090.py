"""Mode S / ADS-B 1090ES: PPM bits of the verified messages, CRC-24 (DF17/18 parity, DF11 all-call), ICAO / callsign.

Stage-3 demodulator of the 1090 MHz Mode S replies. It takes the messages the verifier found
(stage2_verify/waveforms/mode_s_adsb_1090.py: 8 MSps front end, four-pulse preamble, PPM test) and, without searching
again, slices their bits (first half chip stronger = 1) on the half-chip energies of the verifier's front end;
DF17/18 extended squitters must pass the 24-bit parity (single-bit correction allowed, dump1090 style) and DF11
all-call replies the parity with an II/SI code. Without a verifier result it runs the stage-2 front end and search.

Integrity: CRC-24 (generator 0x1FFF409) per message: c = 24 bits for a clean DF17/18; 17 for one accepted after the
single-bit correction (one of 112 syndromes, log2 112 = 6.8 bits spent) and for DF11 (any of 128 II/SI remainders).
Phase 6B round 2, the joint form of nacw/stage3_demod/base.py (joint_from): a message the verifier ACCEPTED (four-pulse
preamble and its PPM data block, <= 5 / 10 failing bits of 56 / 112) was located at that very preamble candidate with
the verifier's per-candidate term p = q = 10^LOG10_Q = 10^-10.23 (-log2 p = 34.0; the bits' values are independent
of their PPM validity under noise, the test being symmetric in the two half chips, so the parity then passes with
2^-c); the parity is checked once at that position (the DF in the bits names the check: m = 1). k such messages among
the N preamble candidates of the verifier's search (search["windows"]) are worth
    sum (c + 34.0) - log2 C(N, k)  bits;
a message handed on but not accepted (PPM-valid on 75 % of its bits, more failing than the verifier allows) has no
located sync and counts c alone, net of log2 C(tried, n) over every message tried (round 3: as do messages whose
check, net of its hypotheses, is below JOINT_MIN_CHECK_BITS = 16; a DF17 / DF11 parity, 24 / 17, is above it).
ONE clean DF17 is worth 58.0 - log2 N: 52.6 at
N = 43 (the test transmitter's 0.12 s case at 22 dB), 43.7 at N = 20000 (MAX_CANDIDATES, a capture full of replies);
before, 24 - log2(messages tried) = 19.1 at the case's 30, below 24 for any one message among two or more. ok stays:
a DF17/18, or two DF11 (one DF11 reaches 45.6 bits at N = 43 but stays not ok).
Events (phase 5F): one per message whose parity passes (24 / 17 bits, its DF in stats, check_tries 1, log10_p the
verifier's term when it accepted the message), over its preamble and data block on its own carrier; never the ICAO
address (a device address). search = {"tried": messages tried, "windows": the verifier's preamble candidates};
check_events: the joint form, ok with a DF17/18 or two DF11.
Payload: Mode S and 1090ES carry no encryption (clear when a message passes the parity). DF19 (military extended
squitter, which may be encrypted) and the address-parity formats DF0/4/5/16/20/21 are not decoded here.
Moved from decode_waveforms.py (decode_adsb); the preamble search moved to stage 2.
"""
from __future__ import annotations

import time

import numpy as np

from ...core.backend import to_host, xp_of
from ...core.bits import bits_to_int
from ...core.dsp import fsk_rows as fr
from ...core.fec import gf2
from ...core.fec.crc import poly_remainder
from ...core.types import DemodResult, Payload
from ...stage2_verify.waveforms import mode_s_adsb_1090 as s2
from ..base import Demodulator, integrity_bits, integrity_from, joint_from, usable_handoff  # noqa: F401

WAVEFORM_ID = s2.WAVEFORM_ID


MODES_GEN = 0x1FFF409          # x^24 + ... (24-bit CRC generator with the leading 1)
MAX_MSGS = 400                 # messages decoded per band (4 x as many tried)
MODES_CHARSET = "#ABCDEFGHIJKLMNOPQRSTUVWXYZ##### ###############0123456789######"


def modes_remainder(bits) -> int:
    return poly_remainder(bits, MODES_GEN, 24)


def _modes_syndromes(n_bits: int) -> dict:
    out = {}
    for i in range(n_bits):
        e = np.zeros(n_bits, dtype=np.uint8)
        e[i] = 1
        out[modes_remainder(e)] = i
    return out


MODES_SYND_112 = _modes_syndromes(112)


def _modes_decode_callsign(me: np.ndarray) -> str:
    s = "".join(MODES_CHARSET[bits_to_int(me[8 + 6 * i: 14 + 6 * i])] for i in range(8))
    return s.replace("#", "").strip()


def _message_bits(fe: s2.ModeSFront, msgs: list[dict]) -> np.ndarray:
    """(K, 112) hard bits of the handed messages (first half chip stronger = 1), one transfer."""
    if not msgs:
        return np.zeros((0, s2.N_LONG), dtype=np.uint8)
    xp = xp_of(fe.e)
    pos = xp.asarray(np.array([m["sample"] for m in msgs], dtype=np.int64))
    bits, _ = s2._ppm(fe, pos, xp.ones(len(msgs), dtype=xp.float32))
    return to_host(bits).astype(np.uint8)


def remainders(bits: np.ndarray) -> np.ndarray:
    """(K, 2) the parity remainders of the first 112 and the first 56 bits of every message (modes_remainder), as one
    matrix product each."""
    if not len(bits):
        return np.zeros((0, 2), dtype=np.int64)
    return np.stack([gf2.bits_to_uint(gf2.poly_remainder_batch(bits[:, :n], MODES_GEN, 24)) for n in (112, 56)], axis=1).astype(np.int64)


def check_message(bits: np.ndarray, rems=None) -> tuple[str, np.ndarray, int]:
    """CRC test of one message: ("clean" | "corrected" | "df11" | "", the (corrected) bits, DF). `rems`: its remainders
    (remainders) when they were computed with others'."""
    df = bits_to_int(bits[:5])
    if df in (17, 18):
        rem = modes_remainder(bits[:112]) if rems is None else int(rems[0])
        if rem == 0:
            return "clean", bits, df
        if rem in MODES_SYND_112:                           # single-bit correction (dump1090 style)
            b2 = bits.copy()
            b2[MODES_SYND_112[rem]] ^= 1
            df2 = bits_to_int(b2[:5])
            if df2 in (17, 18) and modes_remainder(b2[:112]) == 0:
                return "corrected", b2, df2
        return "", bits, df
    if df == 11 and (modes_remainder(bits[:56]) if rems is None else int(rems[1])) < 128:
        return "df11", bits, df
    return "", bits, df


def decode_adsb(y, fs: float, max_msgs: int = MAX_MSGS, handoff: dict | None = None, fc: float = 0.0,
                ahead: tuple | None = None) -> DemodResult:
    """Mode S messages: from the verifier's messages (handoff) or a fresh stage-2 front end + search. Every message
    whose parity passes is one event (its check bits, its span, its carrier at fc + the measured offset). `ahead`: the
    messages' bits and remainders when they were read and computed for every row of a call together (demod_rows)."""
    t0 = time.time()
    d = DemodResult(WAVEFORM_ID)
    if handoff is not None and "_front_end" in handoff:
        fe, msgs = handoff["_front_end"], handoff.get("messages", [])
        n_cand = int(handoff.get("candidates", len(msgs)))
    else:
        fe = s2.front_end(y, fs)
        msgs, n_cand = s2.search(fe)
    msgs = msgs[: 4 * max_msgs]
    bits, rems = ahead if ahead is not None else (_message_bits(fe, msgs), None)
    icaos, dfs, calls = {}, {}, set()
    n_ok = n_corr = 0
    passed, pbits, pstats = [], [], []
    for r in range(len(msgs)):
        d.n_tried += 1
        kind, b, df = check_message(bits[r], None if rems is None else rems[r])
        if not kind:
            continue
        icao = bits_to_int(b[8:32])
        icaos[icao] = icaos.get(icao, 0) + 1
        dfs[df] = dfs.get(df, 0) + 1
        if df in (17, 18):
            tc = bits_to_int(b[32:37])
            if 1 <= tc <= 4:
                calls.add(_modes_decode_callsign(b[32:88]))
        n_corr += kind == "corrected"
        n_ok += 1
        passed.append(msgs[r])
        pbits.append(24.0 if kind == "clean" else 17.0)
        pstats.append({"df": int(df), "check_tries": 1})
        if n_ok >= max_msgs:
            break
    d.n_ok = n_ok
    d.events = s2.msg_events(fe, passed, fc, kind="message", bits=pbits, stats=pstats)
    for m, e in zip(passed, d.events):                  # the joint form: the verifier's term on the messages it accepted
        e.log10_p = s2.LOG10_Q if m.get("accepted") else None
    d.search = {"tried": d.n_tried, "windows": max(int(n_cand), 1)}
    n11 = dfs.get(11, 0)
    d.fields = {"icao": [f"{k:06X}" for k, _ in sorted(icaos.items(), key=lambda kv: -kv[1])[:12]], "df_counts": dfs,
                "callsigns": sorted(calls)[:12], "n_preambles": n_cand, "messages_tried": d.n_tried, "corrected": n_corr,
                "carrier_offset_hz": round(fe.f_off)}
    # check bits of the passed frames: CRC-24 for a clean DF17/18; 17 for a frame accepted after the 1-bit
    # correction (one of 112 syndromes) and for DF11 (any of 128 II/SI remainders); with the verifier's term of each
    # accepted message, net of log2 C(preamble candidates, n_ok) (the joint form); ok with a DF17/18 or two DF11
    d.integrity_bits, d.ok, d.weak = DEMODULATOR.check_events(d.events, d.search)
    if d.ok:
        d.evidence = f"{n_ok} Mode S frames with valid parity (" + ", ".join(f"DF{k} x{v}" for k, v in sorted(dfs.items())) + \
            f") of {d.n_tried} tried, {len(icaos)} aircraft" + (f" incl. {', '.join(sorted(calls)[:3])}" if calls else "")
        d.variant = "ModeS"
        d.payload = Payload.CLEAR
        d.encryption = "none: Mode S / 1090ES replies and squitters are not encrypted (DF19 military not decoded)"
        d.depth = "D4"
    else:
        d.depth = "D1" if msgs else ""
        d.evidence = f"{len(msgs)} PPM messages, none passes the CRC-24" + (f" ({n_ok} DF11, two needed)" if n_ok else "")
    d.seconds = time.time() - t0
    return d


class ModeSAdsb1090(fr.DeviceDemodRows, Demodulator):
    """Mode S replies and ADS-B 1090ES squitters at 1090 MHz."""

    waveform_id = WAVEFORM_ID
    name = "Mode S / ADS-B 1090ES"
    bandwidth_hz = s2.VERIFIER.bandwidth_hz
    oversample = s2.VERIFIER.oversample
    centre_rule = s2.VERIFIER.centre_rule
    min_snr_db = 6.0
    integrity = ("CRC-24 parity (0x1FFF409): DF17/18 24 bits (17 after a single-bit correction), DF11 all-call 17 bits "
                 "(II/SI overlay, two needed), each with its message's preamble + PPM term (34 bits) when the verifier "
                 "accepted it, net of log2 C(preamble candidates, passed) (the joint form)")
    open_fields = ("icao", "df_counts", "callsigns", "n_preambles", "messages_tried", "corrected", "carrier_offset_hz")
    encryption = "none: Mode S and 1090ES carry no encryption (DF19 military extended squitter out of scope)"
    sources = ("ICAO Annex 10 Vol IV 3.1.2", "RTCA DO-260B", "dump1090 mode_s.c")
    evidence_form = "events"            # one event per message whose CRC-24 parity passes (24 / 17 bits)
    joint_form = True                   # each with the verifier's term of the message it accepted (module docstring)

    def check_events(self, events, search):
        """The joint form over these messages (joint_from: their bits with the verifier's term of each accepted
        message, net of log2 C(preamble candidates of the whole search, passed)); ok with one DF17/18 or at least two
        DF11 among them."""
        if not events:
            return 0.0, False, False
        bits = joint_from(events, search.get("windows", len(events)), search.get("tried", len(events)))
        dfs = [e.stats.get("df") for e in events]
        return bits, any(x in (17, 18) for x in dfs) or sum(1 for x in dfs if x == 11) >= 2, False

    stage2 = s2.VERIFIER

    def frames_of(self, batch, hs):
        ms = [h.get("messages", [])[: 4 * MAX_MSGS] for h in hs]      # their bits came with the search: nothing to read
        bits = np.array([m["_bits"] for q in ms for m in q], dtype=np.uint8).reshape(-1, s2.N_LONG)
        cut = np.cumsum([len(q) for q in ms])[:-1]
        return list(zip(np.split(bits, cut), np.split(remainders(bits), cut)))

    def decode(self, iq, fs, handoff, fc, data):
        return decode_adsb(iq, fs, handoff=handoff, fc=fc, ahead=data)

    def demod_iq(self, iq, fs, fc, ver=None):
        return self.demod_row(iq, fs, fc, ver)


DEMODULATOR = ModeSAdsb1090()
