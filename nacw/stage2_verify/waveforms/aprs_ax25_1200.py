"""AX.25 packets at 1200 baud (APRS), signature: a flag and an amateur address field in Bell 202 tones on a narrowband FM channel.

  carriers   the keyed stretches of the channel and their audio (nacw.core.dsp.nbfm)
  bits       1200 against 2200 Hz over one bit at ten bit phases (afsk_channel.tone_bits; the tones' levels evened out, radios emphasise the higher one), NRZI undone
  frames     what lies between two flags, or behind a stretch's last one, bit stuffing removed (nacw.core.dsp.hdlc)
  signature  the flag, and the address field behind it: twelve characters of a call sign's alphabet (A to Z, 0 to 9, space, sent shifted by one, so that bit 0 is 0), the
             first address marked as not the last. At most MAX_BAD characters wrong. One frame per place, the phase with the strongest tones

False alarm. A flag at one bit place of one phase: 2^-8. A character of random bits is one of the 37 with 37 / 256; with e of twelve wrong allowed the binomial tail, times the 1/2 of
the end mark: 10^-12.8, 10^-11.0 and 10^-9.4 a place for e = 0, 1, 2, the tier charged 3. N = bits x phases of all stretches; Poisson form over the frames. The flags repeated before
a frame (the transmitter's key-up delay) are counted and reported and not charged: any period of eight bits makes such a run.

The frame check sequence is stage 3's. Other uses of AX.25 at 1200 baud verify as well: that is what the waveform is; stage 3 says whether a frame has the form of APRS.
Sources: AX.25 2.2 sections 3.1, 3.12; direwolf demod_afsk.c, hdlc_rec.c; the catalogue record aprs_ax25_1200.
"""
from __future__ import annotations

import math

import numpy as np

from ...core.backend import to_host, xp_of
from ...core.dsp import hdlc, nbfm
from ...core.dsp.afsk_channel import nrzi, tone_bits
from ...core.events import span_event
from ...core.extent import NOT_STATED, STANDARD, Extent
from ..base import LOG10_2, Verifier

WAVEFORM_ID = "aprs_ax25_1200"

BAUD, TONES = 1200.0, (1200.0, 2200.0)
MIN_BYTES, MAX_BYTES = 17, 332                 # two addresses, control, check; ten addresses, 256 octets
MAX_BAD = 2                                     # of the twelve characters
OCCUPIED_HZ = 16e3
CALL = np.zeros(256, dtype=bool)
CALL[[ord(c) << 1 for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 "]] = True
CHARS = np.r_[0:6, 7:13]
P_CHAR = 37 / 256


def frame_log10_p(bad: int) -> float:
    """log10 P(a flag and an address field with at most `bad` wrong characters at one bit place of random bits), the choice of tier paid."""
    tail = sum(math.comb(12, i) * (1 - P_CHAR) ** i * P_CHAR ** (12 - i) for i in range(bad + 1))
    return math.log10(tail) - 9 * LOG10_2 + math.log10(MAX_BAD + 1)


def search(X, fs: float) -> tuple:
    """(stretches, [frames of each stretch], bit places searched per stretch). A frame: {t0, t1, bad, octets, n, closed, ok (its check sequence), tries, flags}."""
    a = nbfm.nbfm_rows(X, fs, min_s=0.08)
    b = tone_bits(a, *TONES, BAUD)
    out: list[list[dict]] = [[] for _ in range(len(a))]
    places = np.bincount(b.stretch, np.maximum(b.count, 0), minlength=len(a)) if len(a) else np.zeros(0)
    if not len(a):
        return a, out, places
    bits = nrzi(b.soft)
    f = hdlc.frames(bits, np.maximum(b.count - 1, 0), MIN_BYTES, MAX_BYTES, open_ended=True)
    if not len(f):
        return a, out, places
    bad = (~CALL[f.octets[:, CHARS]]).sum(axis=1)
    keep = np.flatnonzero((bad <= MAX_BAD) & (f.octets[:, 6] & 1 == 0))
    if not len(keep):
        return a, out, places
    # how clear the tones are over each frame, to choose among the phases before any check is looked at
    xp = xp_of(b.soft)
    mag = xp.concatenate([xp.zeros((b.soft.shape[0], 1)), xp.cumsum(xp.abs(b.soft), axis=1, dtype=xp.float64)], axis=1)
    r_x = xp.asarray(f.row[keep])
    eye = to_host(mag[r_x, xp.asarray(f.end[keep])] - mag[r_x, xp.asarray(f.start[keep])]) / (f.end[keep] - f.start[keep])
    hits = []
    for i, q in zip(keep, eye):
        r = int(f.row[i])
        hits.append({"stretch": int(b.stretch[r]), "row": r, "start": int(f.start[i]), "t0": float(b.t0[r] + (f.start[i] + 1) / BAUD), "t1": float(b.t0[r] + (f.end[i] + 1) / BAUD),
                     "bad": int(bad[i]), "octets": f.octets[i], "n": int(f.n_bytes[i]), "closed": bool(f.closed[i]), "ok": bool(f.fcs_ok[i]), "eye": float(q)})
    hits.sort(key=lambda h: (h["stretch"], h["t0"]))
    group: list[dict] = []
    for h in hits + [None]:
        if group and (h is None or h["stretch"] != group[0]["stretch"] or h["t0"] - group[0]["t0"] > 4 / BAUD):
            group.sort(key=lambda g: (g["bad"], not g["closed"], -g["eye"]))
            best = next((k for k, g in enumerate(group) if g["ok"]), 0)          # the checks are looked at in this order: so many were tried
            out[group[0]["stretch"]].append(dict(group[best], tries=best + 1, phases=len(group)))
            group = []
        if h is not None:
            group.append(h)
    rows = [g for s in out for g in s]
    if rows:
        host = to_host(bits[xp.asarray([g["row"] for g in rows])])
        for g, v in zip(rows, host):
            k, p = 1, g["start"] - 16
            while p >= 0 and tuple(v[p: p + 8]) == hdlc.FLAG:
                k, p = k + 1, p - 8
            g["flags"] = k
    return a, out, places


class AprsVerifier(Verifier):
    """AX.25 frames in 1200 baud AFSK on narrowband FM."""

    waveform_id = WAVEFORM_ID
    name = "APRS / AX.25 packet, 1200 baud AFSK"
    bandwidth_hz = 25e3
    oversample = 2.0
    centre_rule = "box"
    min_snr_db = 0.0
    min_duration_s = 0.15
    extra_try = True
    signature = (f"HDLC flag and an AX.25 address field (12 call-sign characters, at most {MAX_BAD} wrong, extension bit) in 1200 / 2200 Hz tones at 1200 baud, NRZI, on a narrowband FM "
                 "carrier")
    false_alarm = ("2^-8 for the flag x 1/2 for the extension bit x binomial tail of 12 characters at 37 / 256, 10^-9 to 10^-12 a place, over every bit place at 10 phases of the keyed "
                   "stretches; Poisson form over the frames")
    sources = ("AX.25 Link Access Protocol 2.2, 3.1, 3.12", "direwolf demod_afsk.c, hdlc_rec.c")
    evidence_form = "events"
    extent = Extent(STANDARD, 10.4e3, "Carson: 2 x (3.0 kHz deviation + 2.2 kHz tone)",
                    NOT_STATED, "the frame is placed; the flags sent before it (TXDELAY) have no fixed length")
    occupied_hz = OCCUPIED_HZ
    rows_native = True
    row_bytes_factor = 20.0            # 4.0 measured, 20 rows of one or two transmissions; more with many short ones

    def verify_rows(self, X, fs, rows):
        from ...core.ble.rows import by_length, stack_rows
        out = [None] * len(rows)
        for n, ids in by_length(rows, X).items():
            for i, r in zip(ids, self._many(stack_rows(X, ids, n), fs, [rows[i].fc for i in ids])):
                out[i] = r
        return out

    def verify_iq(self, iq, fs, fc):
        return self._many(iq[None, :], fs, [fc])[0]

    def _many(self, X, fs, fcs):
        a, found, places = search(X, fs)
        per, size = [[] for _ in fcs], np.zeros(len(fcs))
        for s, fr in enumerate(found):
            size[a.row[s]] += places[s]
            per[a.row[s]] += [(float(a.carrier[s]), g) for g in fr]
        return [self._result(fc, q, float(n)) for fc, q, n in zip(fcs, per, size)]

    def _result(self, fc, hits, places):
        size = {"n": max(places, 1.0)}
        if not hits:
            return self.result(None, evidence="no flag with an AX.25 address field behind it" + ("" if places else " (no carrier)"), events=[], search=size, handoff={"_frames": []})
        ev = [span_event(g["t0"], g["t1"], fc + f, OCCUPIED_HZ, "frame", log10_p=frame_log10_p(g["bad"]), stats={"bad_characters": g["bad"]}) for f, g in hits]
        pfa = self.bound_events(ev, size)
        meas = {"carrier_offset_hz": round(hits[0][0]), "frames": len(hits), "wrong_characters": sum(g["bad"] for _, g in hits), "flags_before": [g["flags"] for _, g in hits][:8]}
        return self.result(pfa, score=float(len(hits)), evidence=(f"{len(hits)} AX.25 address fields behind a flag ({12 * len(hits) - meas['wrong_characters']} of {12 * len(hits)} characters of a "
                           f"call sign's alphabet) in 1200 / 2200 Hz tones at 1200 baud, {size['n']:.0f} places, log10 Pfa {pfa:.1f}"), measurements=meas,
                           handoff={"_frames": [(f, g, e.log10_p) for (f, g), e in zip(hits, ev)]}, events=ev, search=size)


VERIFIER = AprsVerifier()
