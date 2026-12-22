"""NOAA Weather Radio: discriminator audio -> 1050 Hz warning alarm tone measurement and the SAME decoder.

Stage-3 demodulator (conventions in nacw/stage3_demod/base.py). It reuses the verifier's front end (the channel
filter, discriminator and 12.5 kHz audio of stage2_verify/waveforms/noaa_weather_radio.py) and its search (the tone
track and the SAME burst / sync search over that audio): no second search. Without a verifier result it runs the
stage-2 front end and search itself.

  * WAT: the 1050 Hz tone tracked in 40 ms frames (nacw.core.dsp.same_audio.tone_track): present when it fills at
    least 3 frames within +-0.5 % of 1050 Hz (NWSI 10-1712 A.1.3: 1050 Hz +- 0.3 %, 8-10 s, +-4..5 kHz); its
    frequency, longest duration in the window and level (deviation, Hz) are reported. A measurement, not a check.
  * SAME (nacw.core.dsp.same): the header copies found by the verifier's sync search are grouped, voted bitwise
    (2-of-3), parsed by the header grammar; integrity = GRAMMAR_ANY_BITS (about 158) + the repetition bits of the
    copies' agreement, net of the groupings tried (integrity_bits); EOM bursts are counted (they carry nothing beyond
    their sync). The derivation is in the docstring of nacw/core/dsp/same.py.

Result: without a SAME header the analog signal has no check: `ok = False`, depth D1 (the carrier, deviation, audio
band and WAT are measured), VERIFIED is the ceiling. With a header that parses on an emission whose NWR signature
holds: `ok`, and CONFIRMED when the integrity reaches 24 bits net (a single grammatical copy already gives about
158), depth D3, the header fields (originator, event, locations, valid time, issue time, sender) reported.
Payload: the voice programme is analog NBFM in the clear and is never kept (`clear`); SAME is never encrypted.
Events (phase 5F): one per SAME message that parses on an emission whose NWR signature holds (a whole-window condition
kept on the whole result), spanning the bursts of its copies, on the 16 kHz channel, bits = its check bits, identity
its originator and sender (same.message_events); the best message counts (message_check, the rule of
eas_same_afsk). No SAME header: no event.
"""
from __future__ import annotations

import time

import numpy as np

from ...core.dsp import same
from ...core.types import DemodResult, Payload
from ...stage2_verify.waveforms import noaa_weather_radio as s2
from ..base import Demodulator, integrity_bits, usable_handoff

WAVEFORM_ID = s2.WAVEFORM_ID
WAT_MIN_FRAMES = 3


def wat_fields(r: dict, b: int = 0) -> dict:
    """The WAT measurement of row b of a stage-2 search."""
    w = r["_wat"]
    f = float(w.freq_hz[b]) if np.isfinite(w.freq_hz[b]) else None
    present = bool(w.n_on[b] >= WAT_MIN_FRAMES and f is not None and abs(f - s2.WAT_HZ) <= s2.WAT_TOL * s2.WAT_HZ)
    return {"wat_present": present, "wat_hz": (round(f, 2) if present else None),
            "wat_duration_s": (round(float(w.duration_s[b]), 2) if present else 0.0),
            "wat_deviation_hz": (round(float(w.level[b])) if present else None),
            "wat_in_rule": (bool(abs(f - s2.WAT_HZ) <= 0.003 * s2.WAT_HZ) if present else None)}


def message_fields(m: same.Message) -> dict:
    f = m.fields
    return {"same_header": f["header"], "originator": f["originator"], "originator_name": f["originator_name"],
            "event": f["event"], "event_name": f["event_name"], "locations": f["locations"],
            "location_states": f["location_states"], "valid_time": f["valid_time"], "valid_minutes": f["valid_minutes"],
            "issue_day": f["issue_day"], "issue_hhmm": f["issue_hhmm"], "issue_time": f["issue_time"], "sender": f["sender"],
            "same_copies": m.copies, "same_copy_errors": m.copy_errors, "same_copy_parsed": m.copy_parsed,
            "same_repetition_bits": round(m.repetition_bits, 1), "same_grammar_bits": round(m.grammar_bits, 1),
            "same_eighth_bits": m.eighth_bits, "same_copy_times_s": m.t_s}


def message_check(events, tried: int) -> tuple[float, bool, bool]:
    """(integrity bits, ok, weak) of a set of SAME messages: the best one's check bits net of the copy groupings of the
    whole search, integrity_bits(bits, tried, 1); ok with one, weak below 24 net bits (eas_same_afsk's rule: the
    stage-3 modules do not import each other). decode_nwr and a track's own subset count through here."""
    if not events:
        return 0.0, False, False
    bits = max(integrity_bits(e.bits, max(int(tried), 1), 1) for e in events)
    return bits, True, bits < 24.0


def decode_nwr(iq, fs: float, fc: float, handoff: dict | None = None) -> DemodResult:
    """WAT measurement and SAME decode on the NWR audio (module docstring); fc the channel (the events' centre)."""
    t0 = time.time()
    d = DemodResult(WAVEFORM_ID)
    if handoff is not None and "_search" in handoff:
        fe, r, b = handoff["_front_end"], handoff["_search"], int(handoff.get("_row", 0))   # b: the row of a batched search
    else:
        fe = s2.front_end(iq, fs)
        r = s2.search(fe)
        b = 0
    good, ok_list, bad = s2.decide(r, b)
    ss = r["_same"]
    d.fields = {"channel_mhz": round(fc / 1e6, 4), "carrier_offset_hz": round(float(r["f_off"][b])),
                "deviation_p999_hz": round(float(r["dev_p999"][b])), "deviation_p50_hz": round(float(r["dev_p50"][b])),
                "voice_band_db": round(10 * np.log10(max(float(r["band"][b]), 1e-12)), 1), "nwr_signature": good}
    d.fields.update(wat_fields(r, b))
    row0 = ss.bursts.row == b if ss.bursts.n else np.zeros(0, dtype=bool)
    d.fields["same_sync_bursts"] = int(((ss.kind > 0) & row0).sum())
    d.fields["same_eom_bursts"] = int(((ss.kind == 2) & row0).sum())
    copies = [c for c in same.header_copies(ss) if c.row == b]
    msgs, n_tried = same.decode_messages(copies)
    d.n_tried = n_tried if copies else 0
    m = msgs[0] if (msgs and good) else None
    # the NWR signature (`good`) is a statement about the whole window: it gates the whole result, the events are the
    # messages it lets count
    d.events = same.message_events(ss, msgs if good else [], fc, s2.CHANNEL_HZ)
    d.search = {"tried": n_tried}
    d.integrity_bits, d.ok, d.weak = message_check(d.events, n_tried)
    if m is not None:
        d.n_ok = 1
        d.fields.update(message_fields(m))
        d.depth = "D3"
        d.evidence = (f"SAME {m.fields['originator']}-{m.fields['event']} ({m.fields['event_name']}) from "
                      f"{m.fields['sender'].strip()}, {len(m.fields['locations'])} locations, {m.copies} copies voted, "
                      f"{d.integrity_bits:.0f} integrity bits (grammar {m.grammar_bits:.0f} + repetition "
                      f"{m.repetition_bits:.0f}, {n_tried} groupings)")
    else:
        d.depth = "D1" if good else ""
        parts = ["; ".join(ok_list) if good else "NWR signature not found: " + "; ".join(bad)]
        if d.fields["wat_present"]:
            parts.append(f"WAT {d.fields['wat_hz']} Hz for {d.fields['wat_duration_s']} s")
        if copies:
            parts.append(f"{len(copies)} SAME header copies, none parses" if not msgs else "SAME header without the NWR signature")
        elif d.fields["same_eom_bursts"]:
            parts.append(f"{d.fields['same_eom_bursts']} SAME EOM bursts (sync only)")
        parts.append("no SAME header: no check exists in the analog voice, VERIFIED is the ceiling")
        d.evidence = "; ".join(parts)
    if good:
        d.payload = Payload.CLEAR
        d.encryption = "none: analog NBFM voice and SAME are never encrypted (the audio is not kept)"
        d.variant = "SAME" if m is not None else ("WAT" if d.fields["wat_present"] else "")      # plain voice: no variant
    d.seconds = time.time() - t0
    return d


class NoaaWeatherRadio(Demodulator):
    """NWR: WAT measurement and SAME header decode on the discriminator audio."""

    waveform_id = WAVEFORM_ID
    name = "NOAA Weather Radio (WAT, SAME)"
    bandwidth_hz = s2.VERIFIER.bandwidth_hz
    oversample = s2.VERIFIER.oversample
    min_duration_s = s2.VERIFIER.min_duration_s      # cut what the verifier cut (Emission.extract_cached min_s)
    centre_rule = s2.VERIFIER.centre_rule
    min_snr_db = 0.0
    integrity = ("none in the analog voice; SAME header: 2-of-3 repetition agreement (Chernoff tail, 2 bits per agreeing "
                 "three-copy position, 1 per two-copy position) + the header grammar (about 158 bits for any length), net "
                 "of the copy groupings tried")
    open_fields = ("channel_mhz", "carrier_offset_hz", "deviation_p999_hz", "deviation_p50_hz", "voice_band_db",
                   "nwr_signature", "wat_present", "wat_hz", "wat_duration_s", "wat_deviation_hz", "wat_in_rule",
                   "same_sync_bursts", "same_eom_bursts", "same_header", "originator", "event", "event_name", "locations",
                   "location_states", "valid_time", "issue_day", "issue_hhmm", "issue_time", "sender", "same_copies")
    encryption = "none: analog NBFM voice and SAME are never encrypted"
    sources = ("NWSI 10-1712 (April 2022) A.1-A.4, B.3", "47 CFR 11.31", "multimon-ng demod_eas.c")

    evidence_form = "events"            # one event per SAME message (the bursts of its copies); the best one counts

    def check_events(self, events, search):
        """message_check over these messages with the groupings of the whole search."""
        return message_check(events, int(search.get("tried", 1)))

    def demod_iq(self, iq, fs, fc, ver=None):
        return decode_nwr(iq, fs, fc, usable_handoff(ver, fc, fs))


DEMODULATOR = NoaaWeatherRadio()
