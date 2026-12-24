"""P25 phase 2 outbound timeslots: I-ISCH words, DUID, the network's scrambling code, MAC PDUs and encryption sync -> network code, slot use,
MAC messages, algorithm and key id.

Stage-3 demodulator (conventions in nacw/stage3_demod/base.py). It takes the timeslots of the verifier's grid (stage2_verify/waveforms/
p25_phase2_tdma_outbound.py: every slot's 180 soft symbols are on the host already) and reads, per slot:

  I-ISCH      9 bits in a (40, 9, 16) word before two of every four slots: channel type, channel, location in the 12-slot superframe. This is
              the check of the waveform that needs nothing else: 31 - log2 V(40, e) bits after e corrections, at the one place the grid gives.
  superframe  the place of every slot in it, by the vote of those words
  DUID        (8, 4, 4) word: what the burst is (counts no bits)
  seed        SACCH and FACCH bursts are scrambled with the network's 44-bit code (WACN, system id, NAC). A scrambled block gives it away by its own
              parity equations (nacw/core/fec/p25p2.py, solve_seed): 88 of a SACCH's 132 equations are left to check the solution, fewer when
              the least reliable symbols are given up first (SEED_STEPS)
  MAC PDU     Reed-Solomon with erasures (the least reliable symbols given up in STEPS), then its CRC-12: opcode; of a MAC_PTT the algorithm and key id
  ESS         algorithm and key id of a voice transmission, from the 2V burst and the four 4V bursts before it on the same logical channel

The voice code words are not read, and unit and talk-group numbers are not returned.

Integrity: the sum over the passed checks net of log2 C(checks tried, passed) (stage3_demod.base.integrity_from); every slot whose I-ISCH place was read, every MAC block and
ESS tried counts as tried, and a block pays log2 of the erasure steps it took. The block that gave the seed is worth its left-over equations; the others, decoded
with it, their Reed-Solomon distance and CRC. `ok` from OK_MIN_BITS. Payload: from the algorithm (0x80: clear). Depth: D2 I-ISCH words, D3 a MAC PDU, D4 an algorithm id.
Not decoded: DATCH, the inbound direction, the contents of MAC messages beyond their opcode.
"""
from __future__ import annotations

import math
import time
from collections import Counter

import numpy as np

from ...core.dsp import fsk_rows as fr
from ...core.fec import p25p2 as fec
from ...core.fec.crc import crc_msb
from ...core.types import DemodResult, Payload
from ...stage2_verify.waveforms import p25_phase2_tdma_outbound as s2
from ..base import Demodulator, integrity_from

WAVEFORM_ID = s2.WAVEFORM_ID
OK_MIN_BITS = 16.0
SEED_STEPS = (0, 3, 6, 9)            # hexbits given up when the seed is sought ...
SEED_MIN_LEFT = 24.0                 # ... with at least so many equations left to check it
STEPS = (0, 3, 6, 9)                 # and when a block is decoded with a known seed
MAX_SEED_BLOCKS = 8
ESS_MAX_ERR = 13                     # symbols corrected (of the 28 parity symbols' 14), as op25
ALGIDS = {0x80: "unencrypted", 0x81: "DES-OFB", 0x84: "AES-256", 0xAA: "ADP (RC4)"}


def hard_bits(soft) -> np.ndarray:
    x = np.asarray(soft)
    out = np.empty(2 * len(x), dtype=np.uint8)
    out[0::2], out[1::2] = x < 0, np.abs(x) > np.pi / 2
    return out


def reliability(soft) -> np.ndarray:
    a = np.abs(np.asarray(soft))
    return np.minimum(np.minimum(a, np.abs(a - np.pi / 2)), np.pi - a)


def place_in_superframe(slots: list[dict]) -> int | None:
    """The superframe slot (0 .. 11) of grid slot 0, by the vote of the I-ISCH words: channel 0 / 1 and location 0 .. 2 stand before slot 4 location + channel."""
    votes = Counter()
    for h in slots:
        if not h["sync"] and h["word"]:
            f = fec.isch_fields(h["value"])
            if f["channel"] < 2 and f["channel"] == h["pair"] - 2:
                votes[(4 * f["location"] + f["channel"] - h["slot"]) % 12] += 1
    if not votes:
        return None
    (at, n), *rest = votes.most_common(2)
    return at if n > sum(v for _, v in rest) else None


def bursts(slots: list[dict]) -> list[dict]:
    """The complete bursts: {slot, i (index into slots), soft, bits, duid}."""
    out = []
    for i, h in enumerate(slots):
        x = h["_soft"][s2.ISCH:]
        if np.isnan(x).any() or h["copy"]:
            continue
        b = hard_bits(x)
        w = 0
        for p in fec.DUID_POS:
            w = w << 2 | int(b[2 * p]) << 1 | int(b[2 * p + 1])
        out.append({"slot": h["slot"], "i": i, "soft": x, "bits": b, "duid": fec.duid_decode(w)[0]})
    return out


def _order(kind: str, soft) -> np.ndarray:
    """The block's hexbits, least reliable first."""
    r = reliability(soft)[fec.BLOCKS[kind][0]].reshape(-1, 3).min(axis=1)
    return np.argsort(r, kind="stable")


SCRAMBLED = {3: "sacch", 9: "facch"}
OPEN = {12: "sacch", 13: "sacch", 15: "facch"}


def find_seed(bs: list[dict], base: int) -> tuple[int | None, dict]:
    """(seed, {burst index: check bits}) of the scrambled MAC blocks: each gives one of its own; the one most blocks agree on, else the one block's."""
    got: dict[int, dict] = {}
    n = 0
    for b in bs:
        if b["duid"] not in SCRAMBLED or n >= MAX_SEED_BLOCKS:
            continue
        n += 1
        kind = SCRAMBLED[b["duid"]]
        order, coded = _order(kind, b["soft"]), b["bits"][fec.block_bits(kind)]
        for t, g in enumerate(SEED_STEPS):
            seed, left = fec.solve_seed(kind, coded, base + b["slot"], [int(i) for i in order[:g]])
            if left < SEED_MIN_LEFT:
                break
            if seed is not None:
                got.setdefault(seed, {})[b["i"]] = left - math.log2(t + 1)
                break
        if any(len(v) >= 2 for v in got.values()):
            break
    if not got:
        return None, {}
    seed = max(got, key=lambda s: (len(got[s]), sum(got[s].values())))
    return seed, got[seed]


def mac_block(b: dict, seed: int | None, base: int | None) -> tuple[dict | None, float]:
    """(the MAC PDU of a signalling burst, its check bits); None when it does not decode."""
    kind = SCRAMBLED.get(b["duid"]) or OPEN[b["duid"]]
    bits = b["bits"] ^ fec.slot_sequence(seed, base + b["slot"]) if b["duid"] in SCRAMBLED else b["bits"]
    info, g, e, t = fec.decode_block(kind, bits[fec.block_bits(kind)], _order(kind, b["soft"]), STEPS)
    if info is None or not info.any():
        return None, 0.0
    _, n, k, _ = fec.BLOCKS[kind]
    lcch = b["duid"] == 13
    good = crc_msb([int(v) for v in info], 0x1021, 16) == 0xFFFF if lcch else fec.crc12_ok(info)
    strength = fec.rs_bits(n, k, g, e) - math.log2(t)
    if not good:
        return None, 0.0
    v = lambda i, m: int("".join(str(int(x)) for x in info[i: i + m]), 2)  # noqa: E731
    op = v(0, 3)
    out = {"type": fec.MAC_NAMES.get(op, f"MAC opcode {op}"), "channel": "LCCH" if lcch else kind.upper()}
    if op == 1 and not lcch:
        out.update(algid=v(80, 8), key_id=v(88, 16))
    return out, max(0.0, strength) + (16.0 if lcch else 12.0)


def ess(bs: list[dict], seed: int, base: int) -> list[tuple[int, dict, float]]:
    """[(slot index, {algid, key_id}, check bits)] of every 2V burst whose encryption sync decodes, with the 4V bursts before it on its channel."""
    seq: dict[int, list] = {0: [], 1: []}
    by = {base + b["slot"]: b for b in bs}
    if not by:
        return []
    for s in range(min(by), max(by) + 1):
        if s % 12 < 10:                                      # slots 10 and 11 carry the SACCHs
            seq[fec.SLOT_CHANNEL[s % 12]].append(by.get(s))
    out = []
    for q in seq.values():
        for i, b in enumerate(q):
            if b is None or b["duid"] != 6:
                continue
            clear = lambda x: x["bits"] ^ fec.slot_sequence(seed, base + x["slot"])  # noqa: E731
            pick = lambda x, d: clear(x)[np.stack([2 * d, 2 * d + 1], axis=1).reshape(-1)].astype(np.int64)  # noqa: E731
            four = []
            for j in range(i - 4, i):
                x = q[j] if j >= 0 else None
                four.append(pick(x, fec.ESS_B_DIBITS) if x is not None and x["duid"] == 0 else np.full(24, -1))
            v, lost, e = fec.ess_decode(np.stack(four), pick(b, fec.ESS_A_DIBITS))
            if v is not None and e <= ESS_MAX_ERR:
                out.append((b["i"], v, fec.rs_bits(44, 16, lost, e)))
            else:
                out.append((b["i"], None, 0.0))
    return out


def decode(handoff: dict, fc: float) -> DemodResult:
    t0 = time.time()
    slots, fe, info = handoff["_slots"], handoff["_front"], handoff["_info"]
    d = DemodResult(WAVEFORM_ID)
    events, ident = [], {}

    def add(i: int, kind: str, bits: float, **kw):
        d.n_ok += 1
        events.append(s2.slot_event(fe, slots[i], info, fc, kind=kind, bits=float(bits), identity=kw.get("identity", {}), stats={"slot": slots[i]["slot"], **kw.get("stats", {})}))
    lch, n_word = Counter(), 0
    for i, h in enumerate(slots):
        if h["sync"] or h["copy"]:
            continue
        d.n_tried += 1
        if h["word"]:
            n_word += 1
            add(i, "I-ISCH", fec.isch_bits(h["n_err"]))
            lch[fec.isch_fields(h["value"])["lch"]] += 1
    base = place_in_superframe(slots) if n_word else None
    bs = bursts(slots)
    use = Counter(fec.DUID_NAMES.get(b["duid"], "reserved") if b["duid"] >= 0 else "unread" for b in bs)
    seed, by_seed = find_seed(bs, base) if base is not None else (None, {})
    if seed is not None:
        ident = fec.seed_fields(seed)
    macs, algs = [], []
    for b in bs:
        if b["duid"] in OPEN or (b["duid"] in SCRAMBLED and seed is not None):
            d.n_tried += 1
            m, bits = mac_block(b, seed, base)
            if m is None and b["i"] not in by_seed:
                continue
            if b["i"] in by_seed and len(by_seed) < 2:       # the seed came from this very block: what was left over is its check
                bits = by_seed[b["i"]]
            elif m is None:
                bits = by_seed[b["i"]]
            add(b["i"], "MAC PDU", bits, identity=ident if b["duid"] in SCRAMBLED else {})
            if m is not None:
                macs.append(m)
                if "algid" in m:
                    algs.append({"algid": m["algid"], "key_id": m["key_id"], "from": "MAC_PTT"})
        elif b["duid"] in SCRAMBLED:
            d.n_tried += 1
    if seed is not None:
        for i, v, bits in ess(bs, seed, base):
            d.n_tried += 1
            if v is not None:
                add(i, "ESS", bits, identity=ident)
                algs.append({**v, "from": "ESS"})
    d.events, d.search = events, {"tried": max(d.n_tried, 1)}
    d.integrity_bits, d.ok, d.weak = DEMODULATOR.check_events(events, d.search)
    d.fields.update({"timeslots": len(slots), "isch_ok": f"{n_word}/{sum(1 for h in slots if not h['sync'] and not h['copy'])}", "channel_type": dict(lch), "bursts": dict(use),
                     "nac": ident.get("nac"), "wacn": ident.get("wacn"), "system_id": ident.get("system_id"), "mac": dict(Counter(m["type"] for m in macs)),
                     "encryption_sync": [{**a, "algorithm": ALGIDS.get(a["algid"], f"ALGID 0x{a['algid']:02X}")} for a in algs[:8]]})
    if not d.ok:
        d.payload, d.encryption, d.depth = Payload.NOT_ATTEMPTED, "not read (no check passed)", "D1" if slots else ""
        d.evidence = f"{len(slots)} timeslots, checks {d.n_ok}/{d.n_tried} ({d.integrity_bits:.1f} bits, below {OK_MIN_BITS:.0f})" if slots else "no P25 phase 2 timeslot"
    else:
        enc = [a for a in algs if a["algid"] != 0x80]
        if algs:
            a = enc[-1] if enc else algs[-1]
            d.payload, d.depth = Payload.ENCRYPTED if enc else Payload.CLEAR, "D4"
            d.encryption = (f"{a['from']}: {ALGIDS.get(a['algid'], 'ALGID 0x%02X' % a['algid'])}, key id 0x{a['key_id']:04X}" if enc else
                            f"none: ALGID 0x80 in the {a['from']} (voice AMBE+2 not decoded)")
        else:
            d.payload, d.encryption = Payload.UNKNOWN, "not read (no MAC_PTT or encryption sync decoded)"
            d.depth = "D3" if macs else "D2"
        d.variant = "P25_Phase2"
        d.evidence = (f"P25 phase 2: {d.fields['isch_ok']} I-ISCH words decode; bursts " + ", ".join(f"{k} x{v}" for k, v in use.most_common(4))
                      + (f"; NAC {ident['nac']}, WACN {ident['wacn']} system {ident['system_id']} from the scrambling" if ident else "")
                      + (f"; {', '.join(f'{k} x{v}' for k, v in d.fields['mac'].items())}" if macs else "") + f" ({d.integrity_bits:.0f} integrity bits)")
    d.seconds = time.time() - t0
    return d


class P25Phase2(fr.DeviceDemodRows, Demodulator):
    """P25 phase 2 outbound: I-ISCH, DUID, MAC PDUs and encryption sync."""

    waveform_id = WAVEFORM_ID
    name = "APCO P25 phase 2 TDMA, outbound"
    bandwidth_hz = s2.VERIFIER.bandwidth_hz
    oversample = s2.VERIFIER.oversample
    centre_rule = s2.VERIFIER.centre_rule
    min_snr_db = s2.VERIFIER.min_snr_db
    min_duration_s = s2.VERIFIER.min_duration_s
    integrity = ("I-ISCH (40, 9, 16) words (31 bits net of corrections), the equations left over when a scrambled MAC block gives the scrambling seed (88 for a SACCH), "
                 "Reed-Solomon RS(52, 30) / RS(45, 26) with CRC-12 of MAC PDUs, RS(44, 16) of the encryption sync; net of every check tried")
    open_fields = ("nac", "wacn", "system_id", "channel_type", "bursts", "mac", "encryption_sync", "timeslots", "isch_ok")
    encryption = "ALGID (0x80 clear) and key id of the MAC_PTT or of the encryption sync of the voice bursts; otherwise not read"
    sources = ("op25 p25p2_tdma.cc, p25p2_isch.cc, p25p2_duid.cc", "sdrtrunk module/decode/p25/phase2", "dsd-fme p25p2_frame.c (scrambling)")
    evidence_form = "events"
    occupied_hz = s2.VERIFIER.occupied_hz
    stage2 = s2.VERIFIER
    row_bytes_factor = s2.VERIFIER.row_bytes_factor

    def check_events(self, events, search):
        bits = integrity_from([e.bits for e in events], search.get("tried", len(events))) if events else 0.0
        return bits, bits >= OK_MIN_BITS, False

    def frames_of(self, batch, hs):
        return [None] * len(hs)               # the timeslots came with the search

    def demod_rows(self, X, fs, rows):
        hs = self._handoffs(X, fs, rows)
        out = []
        for r, h in enumerate(hs):
            if h is None or "_slots" not in h:
                h = self.stage2.verify_iq(X[r][: int(rows[r].n_valid)] if rows[r].n_valid else X[r], fs, rows[r].fc).handoff
            out.append(decode(h, rows[r].fc))
        return out

    def demod_iq(self, iq, fs, fc, ver=None):
        from ...core.types import StageRow
        return self.demod_rows([iq], fs, [StageRow(None, fc, 0.0, len(iq), ver=ver)])[0]


DEMODULATOR = P25Phase2()
