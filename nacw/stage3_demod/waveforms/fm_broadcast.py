"""FM broadcast RDS / RBDS: groups from the verifier's block chains -> PI (call sign), PTY, TP, group types, PS, RadioText.

Stage-3 demodulator (conventions in nacw/stage3_demod/base.py). The verifier (stage2_verify/waveforms/fm_broadcast.py)
recovers the RDS bit stream (57 kHz subcarrier locked to 3 x the pilot, biphase + differential decoding at the
achieved multiplex rate) and finds the chains of valid offset words; this module reads the complete groups out of
those chains without searching again: four blocks A, B, C|C', D in sequence. Without a verifier result it runs the
stage-2 front end and search itself.

Integrity: each block carries a 10-bit check word (g(x) = 0x5B9 plus its offset word), so a complete group is 40
check bits; net of every alignment tried (26-bit windows x 2 clock hypotheses): integrity_bits(40 groups, n_tried,
groups). One group stays `weak` (VERIFIED): at least two groups are needed to confirm.
Events (phase 5F): one per complete group whose four checks passed (40 bits), placed in time from its bit position at
1187.5 bit/s, on the 200 kHz station channel, identity its PI (call sign) and PTY; group_check counts the band and any
subset.
Fields: PI (RBDS call sign, NRSC-4-A D.6.1: K = 4096 + 676 L2 + 26 L3 + L4, W = 21672 + ...), PTY (RBDS table),
TP, group types, PS (0A / 0B, two characters per group, segment address in B), RadioText (2A: four characters,
2B: two, segment address in B). RDS is broadcast in the clear (payload CLEAR); ODA / TMC content (3A / 8A) is not read.
Legacy defect fixed: the old decoder overwrote the rate resample() achieved with 228e3 (now FmFront.fs_mpx).
"""
from __future__ import annotations

import time

import numpy as np

from ...core.bits import bits_to_int
from ...core.events import span_event
from ...core.types import DemodResult, Payload
from ...stage2_verify.waveforms import fm_broadcast as s2
from ..base import Demodulator, integrity_from, usable_handoff

WAVEFORM_ID = s2.WAVEFORM_ID
RDS_GEN = s2.RDS_GEN
RDS_OFFSETS = s2.RDS_OFFSETS
RDS_SEQ = s2.RDS_SEQ
RDS_BIT_RATE = s2.RDS_BIT_RATE

RBDS_PTY = {0: "None", 1: "News", 2: "Information", 3: "Sports", 4: "Talk", 5: "Rock", 6: "Classic Rock", 7: "Adult Hits",
            8: "Soft Rock", 9: "Top 40", 10: "Country", 11: "Oldies", 12: "Soft", 13: "Nostalgia", 14: "Jazz",
            15: "Classical", 16: "Rhythm and Blues", 17: "Soft Rhythm and Blues", 18: "Language", 19: "Religious Music",
            20: "Religious Talk", 21: "Personality", 22: "Public", 23: "College", 29: "Weather", 30: "Emergency Test",
            31: "Emergency"}


def rds_pi_to_callsign(pi: int) -> str:
    """US RBDS PI code -> 4-letter call sign (K... 0x1000-0x54A7, W... 0x54A8-0x994F); '' otherwise."""
    if 0x1000 <= pi <= 0x54A7:
        n, first = pi - 0x1000, "K"
    elif 0x54A8 <= pi <= 0x994F:
        n, first = pi - 0x54A8, "W"
    else:
        return ""
    return first + chr(65 + n // 676) + chr(65 + (n // 26) % 26) + chr(65 + n % 26)


def _chr(v: int) -> str:
    v &= 0xFF
    return chr(v) if 0x20 <= v < 0x7F else "?"


def parse_groups(bits: np.ndarray, chains) -> list[dict]:
    """Complete groups (A, B, C|C', D consecutive in a chain) as dicts of their four 16-bit information words."""
    out = []
    for start, seq in chains:
        names = list(seq)
        b = 0
        while b + 3 < len(names):
            if names[b] == "A" and names[b + 1] == "B" and names[b + 2] in ("C", "C'") and names[b + 3] == "D":
                i = int(start) + 26 * b
                w = [bits_to_int(bits[i + 26 * j: i + 26 * j + 16]) for j in range(4)]
                out.append({"pos": i, "A": w[0], "B": w[1], "C": w[2], "D": w[3], "c_prime": names[b + 2] == "C'"})
                b += 4
            else:
                b += 1
    return out


def group_check(events, tried: int) -> tuple[float, bool, bool]:
    """(integrity bits, ok, weak) of a set of RDS groups (one Event each, 40 check bits): their bits net of the
    alignments of the whole search (integrity_from); ok with one group; weak with fewer than two groups or when no PI
    is heard twice. decode_rds and FmBroadcast.check_events (a track's own groups) count through here."""
    if not events:
        return 0.0, False, False
    bits = integrity_from([e.bits for e in events], tried)
    votes: dict = {}
    for e in events:
        votes[e.stats["pi"]] = votes.get(e.stats["pi"], 0) + 1
    return bits, True, len(events) < 2 or max(votes.values()) < 2


def decode_rds(y, fs: float, handoff: dict | None = None, fc: float = 0.0) -> DemodResult:
    """RDS groups from the verifier's chains (handoff) or a fresh stage-2 front end + search: PI, PTY, group types, PS.
    Every complete group is one event (40 bits, its span in the cut, the channel at fc)."""
    t0 = time.time()
    d = DemodResult(WAVEFORM_ID)
    if handoff is not None and "_rds_bits" in handoff:
        fe = handoff.get("_front_end")
        bits = np.asarray(handoff["_rds_bits"])
        chains = handoff.get("chains", [])
        n_align = int(handoff.get("n_alignments", 1))
        pilot = bool(handoff.get("pilot"))
        clock = {"rds_clock_offset": handoff.get("rds_clock_offset"), "rds_bit_period": handoff.get("rds_bit_period")}
        fs_mpx = handoff.get("mpx_fs_hz")
    else:
        fe = s2.front_end(y, fs)
        r = s2.search(fe)
        bits = r["_rds_bits"]
        chains = [[s, [s2.OFFSET_NAMES[i] for i in seq]] for s, seq in r["chains"]]
        n_align = int(r["n_windows"]) * s2.RDS_CLOCK_HYP
        pilot = r["pilot"] is not None
        clock = r["rds"]
        fs_mpx = fe.fs_mpx
    groups = parse_groups(bits, chains)
    n = len(groups)
    pi_votes, ptys, gtypes, ps_segs, rt_segs, tp = {}, {}, {}, {}, {}, {}
    events = []
    for g in groups:
        A, B, C, D = g["A"], g["B"], g["C"], g["D"]
        call_g = rds_pi_to_callsign(A)
        idn = {"pi": f"{A:04X}", **({"callsign": call_g} if call_g else {}), "pty": (B >> 5) & 0x1F}
        events.append(span_event(s2.rds_bit_time(clock, fs_mpx, g["pos"]), s2.rds_bit_time(clock, fs_mpx, g["pos"] + 104), fc,
                                 s2.CHANNEL_HZ, "RDS group", bits=40.0, identity=idn, stats={"pi": int(A)}))
        pi_votes[A] = pi_votes.get(A, 0) + 1
        gt_num, ver_b = B >> 12, (B >> 11) & 1
        gt = f"{gt_num}{'B' if ver_b else 'A'}"
        gtypes[gt] = gtypes.get(gt, 0) + 1
        pty = (B >> 5) & 0x1F
        ptys[pty] = ptys.get(pty, 0) + 1
        tp[(B >> 10) & 1] = tp.get((B >> 10) & 1, 0) + 1
        if gt_num == 0:
            ps_segs[B & 0x3] = _chr(D >> 8) + _chr(D)
        elif gt_num == 2:
            seg = B & 0xF
            rt_segs[seg] = (_chr(C >> 8) + _chr(C) + _chr(D >> 8) + _chr(D)) if not ver_b else (_chr(D >> 8) + _chr(D))
    d.n_tried = max(n_align, 1)
    d.n_ok = n
    d.fields = {"mpx_rate_hz": (fe.fs_mpx if fe is not None else None), "pilot": pilot, "groups": n,
                "blocks_ok": int(sum(len(seq) for _, seq in chains))}
    if fe is not None:
        d.fields["carrier_offset_hz"] = round(fe.f_off)
    d.events, d.search = events, {"tried": d.n_tried}
    d.integrity_bits, d.ok, d.weak = group_check(events, d.n_tried)
    if n >= 1:
        pi = max(pi_votes.items(), key=lambda kv: kv[1])[0]
        pty = max(ptys.items(), key=lambda kv: kv[1])[0]
        call = rds_pi_to_callsign(pi)
        d.fields.update({"pi": f"{pi:04X}", "callsign": call, "pty": pty, "pty_name": RBDS_PTY.get(pty, ""),
                         "tp": int(max(tp.items(), key=lambda kv: kv[1])[0]), "group_types": gtypes,
                         "pi_codes": {f"{k:04X}": v for k, v in pi_votes.items()}})
        ps = "".join(ps_segs.get(s, "??") for s in range(4)) if len(ps_segs) >= 2 else ""
        if ps:
            d.fields["ps"] = ps
        if rt_segs:
            d.fields["radiotext_segments"] = {int(k): v for k, v in sorted(rt_segs.items())}
        d.evidence = (f"RDS PI {pi:04X}" + (f" ({call})" if call else "") + f", {n} groups pass 4 x 10-bit checks ("
                      + ", ".join(f"{k} x{v}" for k, v in sorted(gtypes.items())) + ")" + (f", PS '{ps.strip()}'" if ps else "")
                      + (" (one group: not confirmed)" if d.weak else ""))
        d.variant = "stereo" if pilot else "mono"
        d.payload = Payload.CLEAR
        d.encryption = "none: RDS groups are broadcast in the clear (ODA / TMC content not read)"
        d.depth = "D4"
    else:
        d.depth = "D1" if chains else ""
        d.evidence = (f"{d.fields['blocks_ok']} RDS blocks in sync but no complete group" if chains
                      else ("19 kHz pilot, no RDS block chain" if pilot else "no RDS block chain"))
    d.seconds = time.time() - t0
    return d


class FmBroadcast(Demodulator):
    """RDS / RBDS on an FM broadcast station (200 kHz raster from 87.9 MHz)."""

    waveform_id = WAVEFORM_ID
    name = "FM broadcast (RDS / RBDS)"
    bandwidth_hz = s2.VERIFIER.bandwidth_hz
    oversample = s2.VERIFIER.oversample
    centre_rule = s2.VERIFIER.centre_rule
    min_snr_db = 0.0
    integrity = ("RDS block check words (10 bits, g(x) = 0x5B9 + offset word) of complete groups A B C|C' D: 40 bits per "
                 "group net of the 26-bit alignments x 2 clock hypotheses; two groups needed to confirm")
    open_fields = ("carrier_offset_hz", "mpx_rate_hz", "pilot", "groups", "blocks_ok", "pi", "callsign", "pty", "pty_name", "tp",
                   "group_types", "pi_codes", "ps", "radiotext_segments")
    encryption = "none: RDS is broadcast in the clear (ODA / TMC conditional access is not read)"
    sources = ("IEC 62106 / NRSC-4-A (RDS / RBDS), Annex D.6.1 (PI <-> call sign)", "47 CFR 73.322")

    evidence_form = "events"            # one event per complete RDS group (40 bits); two groups with one PI to confirm

    def check_events(self, events, search):
        """group_check over these groups with the alignments of the whole search."""
        return group_check(events, int(search.get("tried", len(events))))

    def demod_iq(self, iq, fs, fc, ver=None):
        return decode_rds(iq, fs, usable_handoff(ver, fc, fs), fc=fc)


DEMODULATOR = FmBroadcast()
