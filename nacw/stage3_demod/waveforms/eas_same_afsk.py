"""EAS / SAME: the header copies -> 2-of-3 bitwise vote -> header grammar -> originator, event, locations, valid time,
issue time, sender; the EOM bursts counted.

Stage-3 demodulator (conventions in nacw/stage3_demod/base.py). It takes the verifier's host audio and burst / sync
search (stage2_verify/waveforms/eas_same_afsk.py, nacw.core.dsp.same.search) and does not search again: the header
copies are the bursts whose sync was 'ZCZC'. Without a verifier result it runs the stage-2 front end and search on the
cut that the box width selects (as the verifier does).

Integrity (derivation in the docstring of nacw/core/dsp/same.py). No CRC exists. Per decoded message:
  check bits = GRAMMAR_ANY_BITS (about 158: uniform 7-bit characters parse as a header of any length with probability
               2^-158; ORG one of 4, EEE one of the 47 CFR 11.31(e) + NWSI A.4 codes, PSSCCC with SS in the 11.31(f)
               table, TTTT in quarter hours up to 99 h 45, JJJ 001-366, HH 00-23, MM 00-59, 8 sender characters, the
               dashes and the '+')
             + repetition bits (-log2 of the Chernoff bound on the agreement of the copies over the parsed span: 2 bits
               per position where three copies agree, 1 where two do; a header heard once adds nothing),
  integrity_bits = integrity_bits(check bits, groupings tried, 1): log2 of the ways the copies could be grouped is
  subtracted. The sync (preamble, 'ZCZC') is never counted. Confirmation needs 24 bits net: one grammatical copy
  already reaches it; bit errors in one copy of three are outvoted. An EOM ('NNNN') has nothing after its sync: it is
  reported (count) but never makes the result `ok`.
Fields: originator and its name, event code and name, the PSSCCC locations and their states, the valid time (+TTTT),
issue time (day of year, UTC HHMM), sender id, copies voted, bit errors per copy, eighth-bit state, host demodulation.
These identify the alert and the emitter; there is no other payload. `payload`: clear (the header is plain ASCII);
`encryption`: none (SAME is never encrypted). Depth D3.
Events (phase 5F): one per message that parses (every grouping of copies voted), spanning the bursts of its copies in
the host audio, on its host's channel, bits = its check bits, identity its originator and sender (same.message_events);
message_check takes the best message of a set, net of the groupings of the whole search (the figure decode_search
reports).
"""
from __future__ import annotations

import time

import numpy as np

from ...core.dsp import same
from ...core.types import DemodResult, Emission, OutOfSpan, Payload, VerifyResult
from ...stage2_verify.waveforms import eas_same_afsk as s2
from ..base import Demodulator, integrity_bits, usable_handoff

WAVEFORM_ID = s2.WAVEFORM_ID


def message_fields(m: same.Message, hosts: tuple) -> dict:
    f = m.fields
    return {"header": f["header"], "originator": f["originator"], "originator_name": f["originator_name"],
            "event": f["event"], "event_name": f["event_name"], "locations": f["locations"],
            "location_states": f["location_states"], "valid_time": f["valid_time"], "valid_minutes": f["valid_minutes"],
            "valid_time_in_rule_steps": f["valid_time_in_rule_steps"], "issue_day": f["issue_day"],
            "issue_hhmm": f["issue_hhmm"], "issue_time": f["issue_time"], "sender": f["sender"], "copies": m.copies,
            "copy_errors": m.copy_errors, "copy_parsed": m.copy_parsed, "repetition_bits": round(m.repetition_bits, 1),
            "grammar_bits": round(m.grammar_bits, 1), "eighth_bits": m.eighth_bits, "copy_times_s": m.t_s,
            "host": hosts[m.host_row % len(hosts)] if m.host_row >= 0 else None}


def message_check(events, tried: int) -> tuple[float, bool, bool]:
    """(integrity bits, ok, weak) of a set of decoded messages: the best one's check bits net of the copy groupings of
    the whole search, integrity_bits(bits, tried, 1) (one message is the claim; the others are other groupings of the
    same copies or other alerts); ok with one message, weak below 24 net bits. decode_search and a track's own subset
    (check_events) count through here (the NOAA Weather Radio demodulator has the same rule)."""
    if not events:
        return 0.0, False, False
    bits = max(integrity_bits(e.bits, max(int(tried), 1), 1) for e in events)
    return bits, True, bits < 24.0


def decode_same(iq, fs: float, host: str = "narrow", handoff: dict | None = None, fc: float = 0.0) -> DemodResult:
    t0 = time.time()
    d = DemodResult(WAVEFORM_ID)
    if handoff is not None and "_same" in handoff:
        fe, ss, b = handoff["_front_end"], handoff["_same"], int(handoff.get("_row", 0))
    else:
        fe = s2.front_end(iq, fs, host)
        ss = s2.search(fe)
        b = 0
    return decode_search(fe, ss, b, d, t0, fc=fc)


def decode_search(fe, ss, b: int = 0, d: DemodResult | None = None, t0: float | None = None, fc: float = 0.0) -> DemodResult:
    """Decode emission b of a (batched) stage-2 front end and search (events at the cut's centre fc)."""
    t0 = time.time() if t0 is None else t0
    d = DemodResult(WAVEFORM_ID) if d is None else d
    H = len(fe.hosts)
    copies = [c for c in same.header_copies(ss) if c.row // H == b]
    msgs, n_tried = same.decode_messages(copies)
    d.events = same.message_events(ss, msgs, fc, lambda row: s2.HOST_CHANNEL_HZ[fe.hosts[row % H]])
    d.search = {"tried": n_tried}
    mine = (ss.bursts.row // H) == b if ss.bursts.n else np.zeros(0, dtype=bool)
    n_eom = int((mine & (ss.kind == 2)).sum())
    d.fields = {"hosts_tried": list(fe.hosts), "bursts": int(mine.sum()), "header_syncs": int((mine & (ss.kind == 1)).sum()),
                "eom_bursts": n_eom}
    d.n_tried = n_tried if copies else 0
    d.integrity_bits, d.ok, d.weak = message_check(d.events, n_tried)
    if msgs:
        m = msgs[0]
        d.n_ok = 1
        d.fields.update(message_fields(m, fe.hosts))
        d.depth = "D3"
        d.payload = Payload.CLEAR
        d.encryption = "none (SAME is never encrypted)"
        d.variant = "header"
        d.evidence = (f"{m.fields['header']} ({m.fields['event_name']}), {m.copies} copies voted on the "
                      f"{d.fields['host']} audio, {d.integrity_bits:.0f} integrity bits (grammar {m.grammar_bits:.0f} + "
                      f"repetition {m.repetition_bits:.0f}, {n_tried} groupings)" + (f", {n_eom} EOM bursts" if n_eom else ""))
    else:
        d.depth = "D1" if (copies or n_eom) else ""
        if n_eom and not copies:
            d.variant = "eom"
            d.payload = Payload.CLEAR
            d.encryption = "none (SAME is never encrypted)"
            d.evidence = f"{n_eom} EOM bursts (NNNN): sync only, nothing to check"
        elif copies:
            d.evidence = f"{len(copies)} ZCZC bursts but no copy or vote parses as a header"
        else:
            d.evidence = f"no SAME sync in {int(mine.sum())} AFSK-like bursts"
    d.seconds = time.time() - t0
    return d


class EasSameAfsk(Demodulator):
    """SAME headers (2-of-3 vote, grammar) and EOMs in the audio of an analog host."""

    waveform_id = WAVEFORM_ID
    name = "EAS / SAME header decode"
    bandwidth_hz = s2.VERIFIER.bandwidth_hz
    oversample = s2.VERIFIER.oversample
    min_duration_s = s2.VERIFIER.min_duration_s      # cut what the verifier cut (Emission.extract_cached min_s)
    centre_rule = s2.VERIFIER.centre_rule
    min_snr_db = 0.0
    integrity = ("no CRC: header grammar (about 158 bits for a header of any length) + the 2-of-3 repetition agreement "
                 "(Chernoff tail: 2 bits per three-copy agreeing position, 1 per two-copy position), net of the copy "
                 "groupings tried; the preamble / ZCZC sync is not counted; an EOM carries nothing")
    open_fields = ("header", "originator", "originator_name", "event", "event_name", "locations", "location_states",
                   "valid_time", "valid_minutes", "issue_day", "issue_hhmm", "issue_time", "sender", "copies",
                   "copy_errors", "eighth_bits", "host", "eom_bursts")
    encryption = "none (SAME is never encrypted)"
    sources = ("47 CFR 11.31", "NWSI 10-1712 (April 2022) Appendix A, B.3", "multimon-ng demod_eas.c")

    evidence_form = "events"            # one event per decoded message (the bursts of its copies); the best one counts

    def check_events(self, events, search):
        """message_check over these messages with the groupings of the whole search."""
        return message_check(events, int(search.get("tried", 1)))

    def demod_iq(self, iq, fs, fc, ver=None, host: str = "narrow"):
        return decode_same(iq, fs, host, usable_handoff(ver, fc, fs), fc=fc)

    def demod_many(self, ems: list, vers: list | None = None) -> list:
        """demod() of each emission (phase 8F3): with the verifier's handoff the decode is host work on its search (the
        header copies of its bursts, grouping, vote, grammar), so the emissions are taken in turn on either engine."""
        vers = list(vers) if vers is not None else [None] * len(ems)
        return [self.demod(em, v) for em, v in zip(ems, vers)]

    def demod(self, em: Emission, ver: VerifyResult | None = None) -> DemodResult:
        """The verifier's band (its host cut) when it verified, else the cut the box width selects."""
        t_start = time.time()
        host, bw, os_ = s2.host_cut(em)
        if ver is not None and ver.verified and "host" in ver.handoff:
            host, bw, os_ = ver.handoff["host"], ver.handoff["cut_bw_hz"], ver.handoff["cut_oversample"]
            fcs = [float(ver.handoff["fc_hz"])]
        else:
            fcs = s2.host_centres(em, host)
        best = None
        for fc in fcs:
            try:
                iq, fs, ts = em.extract_cached(fc, bw, os_)
            except OutOfSpan:
                continue
            if len(iq) < 256:
                continue
            try:
                r = self.demod_iq(iq, fs, fc, ver, host)
            except Exception as ex:  # noqa: BLE001  one bad emission must not stop a capture
                r = DemodResult(self.waveform_id, attempted=True, evidence=f"error {type(ex).__name__}: {str(ex)[:80]}")
            r.attempted = True
            r.fields.setdefault("fc_hz", fc)
            self.place(r, fc, float(ts or 0.0), len(iq), fs)
            if best is None or (r.ok and not best.ok):
                best = r
            if r.ok and not r.weak:
                break
        if best is None:
            return DemodResult(self.waveform_id, attempted=False, evidence="the box's band is not in the source")
        best.seconds = time.time() - t_start
        return best


DEMODULATOR = EasSameAfsk()
