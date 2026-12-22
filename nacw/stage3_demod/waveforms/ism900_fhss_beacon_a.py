"""The unidentified 9.6 kBd FHSS beacon of ISM 900 ("beacon A"): the system's CRC preset, recovered and checked.

From the verifier's packets (stage2_verify/waveforms/ism900_fhss_beacon_a.py: located by preamble + sync, the body
de-stuffed into a 16-bit field and a 16-bit check) or a fresh search of the same band. The check is CRC-16 with the
reflected 0x8005 table over the field from a preset; the preset is not assumed (one value in every look so far, perhaps a
per-system value): each packet implies exactly one (core.fhss_beacon.implied_preset: the preset -> register map is a
bijection), so one packet alone checks nothing, and every further packet that implies the same preset passes a 16-bit
check. The preset is the system's identity (reported in fields["system_preset"], kept out of the evidence text that
pinned rows carry); the field is a slot count (0xFFFF minus the slot in a 60 s cycle, one per 31.25 ms).

Integrity, own packets (check_events): k distinct packets (distinct fields) implying one preset among the n complete
packets of the whole search: P <= C(n, k) 2^(-16 (k - 1)) under random bodies, so 16 (k - 1) - log2 C(n, k) bits (the
LE link form; no sync term: under the null of a genuine sync around random bodies the sync is no evidence, and this
figure needs none). ok from k = 2. One packet: 0 bits (its preset is unknown).

Identity-linked (check_linked, the joint form of the stage-3 base with its 16-bit floor): a packet whose preset is
one of n_known presets confirmed elsewhere in the recording is a packet the verifier located (its pattern term
-log2 p) whose own 16-bit check was tried against n_known presets (check_tries): c - log2 m = 16 - log2 n_known
reaches the floor only for n_known = 1, and then it is worth 16 - log2 p - log2 C(N, k) over the N windows of the
whole search. One packet with 0 pattern errors, N = 1.26e7: 16 + 63 - 23.6 = 55.4 bits; with 4 errors 16 + 43.7 - 23.6
= 36.1. Payload: none (the packet carries the slot count only); encryption: none to read.
"""
from __future__ import annotations

import collections
import math
import time

import numpy as np

from ...core import fhss_beacon as fb
from ...core.types import DemodResult, Event, OutOfSpan, Payload
from ...stage2_verify.waveforms import ism900_fhss_beacon_a as s2
from ..base import CONFIRM_BITS, Demodulator, joint_from, usable_handoff

WAVEFORM_ID = s2.WAVEFORM_ID


def _log2_comb(n: int, k: int) -> float:
    n, k = max(int(n), int(k)), int(k)
    return (math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)) / math.log(2)


def groups_of(events: list) -> dict:
    """{preset: [distinct packets]} of the complete packets among these events (identical fields once)."""
    out: dict = collections.defaultdict(dict)
    for e in events:
        p = e.stats.get("packet")
        if p is None or p.get("preset") is None:
            continue
        out[p["preset"]].setdefault(p["field"], p)
    return {g: list(v.values()) for g, v in out.items()}


def agreement_bits(k: int, n_tried: int) -> float:
    """k distinct packets on one preset among n_tried complete packets: 16 (k - 1) - log2 C(n_tried, k)."""
    if k < 2:
        return 0.0
    return max(0.0, fb.CHECK_BITS * (k - 1) - _log2_comb(max(n_tried, k), k))


def packet_events(pk: list[dict]) -> list[Event]:
    return [s2.packet_event(p) for p in pk if p["complete"]]


def decode(pk: list[dict], n_win: int, ks, fs: float, fc: float) -> DemodResult:
    t0 = time.time()
    d = DemodResult(WAVEFORM_ID)
    comp = [p for p in pk if p["complete"]]
    d.events = packet_events(pk)
    d.search = {"tried": len(comp), "windows": int(max(n_win, 1)), "channels": int(len(ks))}
    d.n_tried = len(comp)
    G = groups_of(d.events)
    best = max(G.items(), key=lambda kv: len(kv[1])) if G else (None, [])
    preset, members = best
    fields = {"packets": len(pk), "complete": len(comp), "channels_seen": len({p["k"] for p in pk}),
              "channels_searched": int(len(ks)), "systems": sum(1 for v in G.values() if len(v) >= 2)}
    if len(members) >= 2:
        fields["system_preset"] = f"0x{preset:04X}"            # the system's identity: in fields only, never in evidence
        ts = np.array([p["t"] for p in members])
        fs_ = np.array([p["field"] for p in members], dtype=np.float64)
        if len(members) >= 3 and np.ptp(ts) > 0:
            a = np.polyfit(ts, fs_, 1)[0]
            fields["field_change_per_s"] = round(float(a), 3)        # a measurement: -32.00 (one per 31.25 ms slot)
        fields["packets_of_system"] = len(members)
        fields["system_channels"] = sorted({p["k"] for p in members})
    d.fields.update(fields)
    d.integrity_bits, d.ok, d.weak = DEMODULATOR.check_events(d.events, d.search)
    d.n_ok = len(members) if d.ok else 0
    if pk:
        d.variant = s2.VARIANT                  # the located packets name the waveform's variant even before a check passes
    if d.ok:
        d.payload = Payload.NONE
        d.encryption = "none: the packet carries a slot count and its CRC-16 only"
        d.depth = "D3"
        slope = fields.get("field_change_per_s")
        d.evidence = (f"FHSS beacon A: {len(members)} of {len(comp)} packets on {len(fields['system_channels'])} channels imply one "
                      f"CRC-16 preset, {d.integrity_bits:.0f} integrity bits"
                      + (f"; slot count changes {slope:+.2f}/s" if slope is not None else ""))
    else:
        d.depth = "D1" if pk else ""
        d.evidence = (f"{len(pk)} FHSS beacon packets, {len(comp)} complete, no two on one CRC-16 preset" if pk
                      else "no FHSS beacon packet")
    d.seconds = time.time() - t0
    return d


class FhssBeacon(Demodulator):
    """The beacon's CRC preset agreement across packets and channels."""

    waveform_id = WAVEFORM_ID
    name = s2.VERIFIER.name
    bandwidth_hz = s2.VERIFIER.bandwidth_hz
    oversample = s2.VERIFIER.oversample
    centre_rule = s2.VERIFIER.centre_rule
    min_snr_db = -math.inf
    cost = 1.0
    integrity = ("CRC-16 (reflected 0x8005 table) agreement: distinct packets implying one preset, 16 (k - 1) - log2 C(n, k); "
                 "one packet under a preset confirmed elsewhere: joint form 16 - log2 p - log2 N")
    open_fields = ("packets", "complete", "channels_seen", "systems", "packets_of_system", "system_channels",
                   "field_change_per_s", "system_preset")
    encryption = "none to read: slot count and CRC only"
    sources = s2.VERIFIER.sources
    evidence_form = "events"
    occupied_hz = s2.VERIFIER.occupied_hz

    identity_linked = True

    def centres(self, em, ver=None):
        return s2.VERIFIER.centres(em)

    def check_events(self, events, search):
        if not events:
            return 0.0, False, False
        G = groups_of(events)
        k = max((len(v) for v in G.values()), default=0)
        bits = agreement_bits(k, int(search.get("tried", len(events))))
        return bits, k >= 2 and bits > 0.0, False

    def confirmed_identities(self, events, search):
        """{preset: preset} of the presets these events confirm on their own (agreement_bits >= CONFIRM_BITS)."""
        n = int(search.get("tried", len(events)))
        return {g: g for g, v in groups_of(events).items() if agreement_bits(len(v), n) >= CONFIRM_BITS}

    def check_linked(self, events, search, known, n_known):
        """The packets whose preset is known, in the joint form (module docstring): each a located packet (its pattern
        term) with a 16-bit check tried against n_known presets, over the windows of the whole search; ok with one."""
        pk = s2.linked_packets(events, known)
        if not pk:
            return 0.0, False, False
        evs = [Event(0.0, 0.0, 0.0, 0.0, log10_p=p["log10_p"], bits=float(fb.CHECK_BITS), stats={"check_tries": max(int(n_known), 1)})
               for p in pk]
        n_win = int(search.get("windows", len(pk)))
        return joint_from(evs, n_win, int(search.get("tried", len(pk)))), True, False

    def demod(self, em, ver=None):
        t0 = time.time()
        b = s2.band_of(em.source)
        if b is None:
            return DemodResult(WAVEFORM_ID, attempted=False, evidence="no channel of the hop grid in the source")
        fc, bw, _ = b
        h = ver.handoff if (ver is not None and ver.verified and "_packets" in ver.handoff) else None
        if h is not None:
            d = decode(h["_packets"], h["windows"], h.get("channels", []), h.get("fs_hz", 0.0), fc)
            ts = float(h.get("t_start", 0.0))  # the packets' times are relative to the verifier's cut
        else:
            try:
                iq, fs, ts = em.extract_cached(fc, bw, 1.0)
            except OutOfSpan:
                return DemodResult(WAVEFORM_ID, attempted=False, evidence="the hop band is not inside the source")
            pk, n_win, ks = s2.search(iq, fs, fc)
            d = decode(pk, n_win, ks, fs, fc)
        d.attempted = True
        d.fields.setdefault("fc_hz", fc)
        self.place(d, fc, float(ts or 0.0), 0, 1.0)
        d.seconds = time.time() - t0
        return d

    def demod_iq(self, iq, fs, fc, ver=None):
        h = usable_handoff(ver, fc, fs)
        if h is not None and "_packets" in h:
            return decode(h["_packets"], h["windows"], h.get("channels", []), fs, fc)
        pk, n_win, ks = s2.search(iq, fs, fc)
        return decode(pk, n_win, ks, fs, fc)

    def demod_batch(self, x, fs: float, fcs, n_valid=None) -> list[DemodResult]:
        """s2.search_batch, one DemodResult per row (times relative to each row)."""
        fcs = np.atleast_1d(np.asarray(fcs, dtype=np.float64))
        return [decode(pk, nw, ks, fs, float(fcs[min(b, len(fcs) - 1)])) for b, (pk, nw, ks) in enumerate(s2.search_batch(x, fs, fcs, n_valid))]


DEMODULATOR = FhssBeacon()
