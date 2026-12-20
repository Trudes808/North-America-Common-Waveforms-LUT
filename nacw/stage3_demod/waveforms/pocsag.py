"""POCSAG 512 / 1200 / 2400: BCH(31,21) + even parity codewords after each verified sync -> addresses (RIC, function).

Stage-3 demodulator of POCSAG pagers. It takes the transmissions the verifier found (stage2_verify/waveforms/
pocsag.py: front end, sync codeword chains with their rate, bit phase and polarity) and, without searching again,
reads the 16 codewords of every batch whose sync codeword was matched, at that phase and polarity; each codeword is
checked by BCH(31,21) + even parity WITHOUT correction. Address codewords (flag 0) give the RIC (18 address bits +
the 3-bit frame position) and the 2 function bits; idle codewords are counted; message codewords (flag 1) are only
counted: their content is not decoded or retained. Without a verifier result it runs the stage-2 front end and
search itself and decodes every chain the search returns.

Integrity: 11 check bits (10 BCH + parity) per codeword that passes without correction, net of the codewords tried:
integrity_bits(11 n_ok, n_tried, n_ok). The all-zero and all-one words are valid codewords that a constant tone or a
stuck slicer produce, so they are neither tried nor counted. `ok` needs two passing codewords and 16 bits.
Events (phase 5F): one per codeword that passes (11 bits), over its 32 bits, on the carrier of its transmission;
search = the codewords tried; check_events applies the two-codeword / 16-bit rule to any subset.
Payload: POCSAG has no encryption indicator; message content is not decoded -> Payload.UNKNOWN, encryption "no
indicator in the protocol; message content not retained".
Legacy defect fixed here: the old decoder kept the best of every (segment, rate, phase, polarity) hypothesis by its
count of passing codewords, counted only the winner's codewords as tried, and netted 11 n_ok bits against log2 n_tried
(as if one codeword had passed) instead of log2 C(n_tried, n_ok); now the positions come from the verifier, every
codeword read is counted, and the constant words a dead carrier produces earn nothing.
"""
from __future__ import annotations

import time

import numpy as np

from ...core.fec.bch import BCH3121_GEN, bch3121_check
from ...core.events import span_event
from ...core.types import DemodResult, Payload
from ...stage2_verify.waveforms import pocsag as s2
from ..base import Demodulator, integrity_bits, integrity_from, usable_handoff  # noqa: F401

WAVEFORM_ID = s2.WAVEFORM_ID
POCSAG_GEN = BCH3121_GEN         # BCH(31,21) generator (core.fec.bch)
POCSAG_SYNC = s2.POCSAG_SYNC
POCSAG_IDLE = s2.POCSAG_IDLE
POCSAG_RATES = s2.POCSAG_RATES
OK_MIN_CODEWORDS = 2
OK_MIN_BITS = 16.0
_W32 = (1 << np.arange(31, -1, -1, dtype=np.uint64)).astype(np.uint64)


def _words(bits: np.ndarray) -> np.ndarray:
    """(n, 32) 0/1 -> (n,) uint64, MSB first."""
    return (bits.astype(np.uint64) * _W32[None, :]).sum(axis=1)


def decode_pocsag(y, fs: float, handoff: dict | None = None, fc: float = 0.0) -> DemodResult:
    """POCSAG batches: from the verifier's chains (handoff) or a fresh stage-2 search. Every codeword that passes is
    one event (11 bits, its 32 bits, the transmission's carrier at fc + the measured offset)."""
    t0 = time.time()
    d = DemodResult(WAVEFORM_ID)
    if handoff is not None and "_front_end" in handoff:
        fe, chains = handoff["_front_end"], handoff.get("chains", [])
    else:
        fe = s2.front_end(y, fs)
        chains, _ = s2.search(fe)
    d.fields["carrier_offset_hz"] = round(fe.f_off)
    soft_cache = {}
    addrs: dict[tuple[int, int], int] = {}
    n_ok = n_tried = n_idle = n_msg = n_degen = n_batches = 0
    rates = {}
    inverted = None
    events = []
    for c in chains[:64]:
        key = (c["sps"], c["step"])
        if key not in soft_cache:
            soft_cache[key] = s2.phases_soft(fe.f, c["sps"], c["step"])
        soft = soft_cache[key]
        starts = [s + 32 for s in c["syncs"]]
        v = s2.soft_at(soft, [c["row"]] * len(starts), starts, 16 * 32)
        c_ok = 0
        f_c = fc + s2.carrier_offset_hz(fe, int(c["sample"]))
        sps, ph = int(c["sps"]), int(c["sample"]) - int(c["sym"]) * int(c["sps"])
        for b in range(len(starts)):
            row = v[b]
            n_full = int(np.isfinite(row).sum() // 32)
            if n_full == 0:
                continue
            n_batches += 1
            bits = ((row[: 32 * n_full] > 0) ^ c["inverted"]).astype(np.uint8).reshape(n_full, 32)
            for j, cw in enumerate(_words(bits)):
                cw = int(cw)
                if cw in (0, 0xFFFFFFFF):
                    n_degen += 1
                    continue
                n_tried += 1
                if not bch3121_check(cw):
                    continue
                n_ok += 1
                c_ok += 1
                a = (starts[b] + 32 * j) * sps + ph
                events.append(span_event(a / fe.fs, min(a + 32 * sps, max(int(fe.n), a + 1)) / fe.fs, f_c, s2.OCCUPIED_HZ,
                                         "codeword", bits=11.0))
                if cw == POCSAG_IDLE:
                    n_idle += 1
                elif (cw >> 31) & 1:
                    n_msg += 1                       # message codeword: counted, content not decoded
                else:
                    ric = (((cw >> 13) & 0x3FFFF) << 3) | (j // 2)
                    func = (cw >> 11) & 3
                    addrs[(ric, func)] = addrs.get((ric, func), 0) + 1
        if c_ok:
            rates[c["rate"]] = rates.get(c["rate"], 0) + c_ok
            if inverted is None:
                inverted = c["inverted"]
    d.n_ok, d.n_tried = n_ok, n_tried
    d.events, d.search = events, {"tried": n_tried}
    # = integrity_bits(11 n_ok, n_tried, n_ok), ok with >= 2 codewords and >= 16 bits: the band and any subset alike
    d.integrity_bits, ok, d.weak = DEMODULATOR.check_events(events, d.search)
    rate = max(rates, key=rates.get) if rates else (chains[0]["rate"] if chains else None)
    d.fields.update({"baud": rate, "syncs": int(sum(len(c["syncs"]) for c in chains[:64])), "batches": n_batches,
                     "codewords_ok": n_ok, "codewords": n_tried, "idle": n_idle, "message_codewords": n_msg,
                     "constant_words": n_degen,
                     "addresses": [{"ric": r, "func": fn, "n": n}
                                   for (r, fn), n in sorted(addrs.items(), key=lambda kv: -kv[1])[:12]],
                     "inverted": inverted, "transmissions": len(chains)})
    d.ok = ok
    if d.ok:
        d.variant = f"POCSAG {rate:g}"
        d.evidence = (f"POCSAG {rate:g} bit/s: {n_batches} batch(es), {n_ok}/{n_tried} codewords pass BCH(31,21) + parity "
                      f"uncorrected ({n_idle} idle, {n_msg} message), {len(addrs)} address(es)"
                      + (f" e.g. RIC {next(iter(addrs))[0]}" if addrs else "") + f"; {d.integrity_bits:.0f} integrity bits")
        d.payload = Payload.UNKNOWN
        d.encryption = "no indicator in the protocol; message content not retained"
        d.depth = "D3" if addrs else "D2"
    else:
        d.depth = "D1" if chains else ""
        d.evidence = (f"{len(chains)} sync chain(s), {n_ok}/{n_tried} codewords pass" if chains else "no sync codeword")
    d.seconds = time.time() - t0
    return d


class Pocsag(Demodulator):
    """POCSAG paging at 512, 1200 and 2400 bps."""

    waveform_id = WAVEFORM_ID
    name = "POCSAG paging"
    bandwidth_hz = s2.VERIFIER.bandwidth_hz
    oversample = s2.VERIFIER.oversample
    centre_rule = s2.VERIFIER.centre_rule
    min_snr_db = 6.0
    integrity = ("BCH(31,21) + even parity, uncorrected, on the 16 codewords of every batch whose sync was matched: "
                 "11 bits per passing codeword net of the codewords tried (constant all-0 / all-1 words excluded)")
    open_fields = ("carrier_offset_hz", "baud", "syncs", "batches", "codewords_ok", "codewords", "idle", "message_codewords",
                   "addresses", "inverted")
    encryption = "no indicator in the protocol: payload UNKNOWN, message content is not decoded or retained"
    sources = ("ITU-R M.584-2 Annex 1", "multimon-ng pocsag.c (4b396ad)")
    evidence_form = "events"            # one event per codeword that passes BCH(31,21) + parity (11 bits)

    def check_events(self, events, search):
        """The integrity form over these codewords (11 bits each net of log2 C(codewords tried in the whole search,
        passed)); ok with at least OK_MIN_CODEWORDS of them and OK_MIN_BITS."""
        if not events:
            return 0.0, False, False
        bits = integrity_from([e.bits for e in events], search.get("tried", len(events)))
        return bits, len(events) >= OK_MIN_CODEWORDS and bits >= OK_MIN_BITS, False

    def demod_iq(self, iq, fs, fc, ver=None):
        return decode_pocsag(iq, fs, usable_handoff(ver, fc, fs), fc=fc)


DEMODULATOR = Pocsag()
