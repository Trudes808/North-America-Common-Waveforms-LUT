"""InterMet iMet-4 radiosonde (and the iMet-1-RS before it; 400.15 to 406 MHz), signature: packets of known kind and length in asynchronous characters of Bell 202 tones on a narrow FM carrier.

  carriers   the keyed stretches of the channel and their audio (nacw.core.dsp.nbfm)
  bits       1200 against 2200 Hz over one bit at ten bit phases (afsk_channel.tone_bits)
  packets    the characters 0x01 and a kind (20 bits, all right), then the start and stop bits of all the octets a packet of that kind has (at most a fifth wrong); one a place, the phase with the
             fewest wrong; none inside another. A packet is found whole or not at all

False alarm, the weaker of two bounds:
  random bits                    5 / 2^20 x V(n, f) / 2^n for f of the n further start and stop bits, the tier charged; N = bits x phases; Poisson form
  another sender of characters   its start and stop bits fit for free: 5 / 2^16 at every place a character can begin (N / 100), Poisson form; of a packet right behind another (within two
                                 characters) 15 / 2^16, since its place is not free
One packet therefore verifies nothing (10^-2.0 in a second); the pair these sondes send every second does (10^-5.7).
A look of 20 to 30 ms holds two or three characters and never verifies: a pair takes 270 to 480 ms.

Sources: nacw/core/fec/imet.py; InterMet data sheet (1200 baud; read as a search summary); Bell 202 tones.
"""
from __future__ import annotations

import math

import numpy as np

from ...core.backend import to_host, xp_of
from ...core.dsp import nbfm
from ...core.dsp.afsk_channel import tone_bits
from ...core.events import span_event
from ...core.extent import NOT_STATED, Extent
from ...core.fec import imet as fr
from ..base import LOG10_2, Verifier, poisson_bound

WAVEFORM_ID = "radiosonde_imet4"
OCCUPIED_HZ = 12e3
HALF_HZ, AUDIO_HZ = 5.5e3, 3.2e3              # Carson: 3.2 kHz of deviation (measured) and the 2.2 kHz tone
BEHIND_BITS = 20                               # a packet this close behind another one is in its place
MAX_PACKETS = 4096


def random_log10_p(octets: int, bad: int) -> float:
    n = 2 * octets - 4
    return min(0.0, math.log10(5 * (n // 5 + 1)) - 20 * LOG10_2 + fr.log10_framing(n, bad))


CHARACTER_LOG10_P = math.log10(5) - 16 * LOG10_2
BEHIND_LOG10_P = math.log10(15) - 16 * LOG10_2


def _heads(bits, count: np.ndarray):
    """(rows, places) where the characters 0x01 and a kind begin."""
    xp = xp_of(bits)
    K = bits.shape[1] - 30
    if K < 1:
        return np.zeros(0, int), np.zeros(0, int)
    at = lambda j: bits[:, j: j + K]                                                                       # noqa: E731
    ok = at(1) & at(9) & at(19) & ~(at(0) | at(10) | at(14) | at(15) | at(16) | at(17) | at(18))
    for j in range(2, 9):
        ok &= ~at(j)
    one, two, four = at(11), at(12), at(13)
    ok &= (four & ~two) | (~four & (one | two))                                                            # 1 .. 5
    ok &= xp.arange(K)[None, :] + 30 <= xp.asarray(count)[:, None]
    r, p = xp.nonzero(ok)
    return to_host(r).astype(np.int64), to_host(p).astype(np.int64)


def search(X, fs: float) -> tuple:
    """(stretches, [packets of each stretch], bit places searched per stretch). A packet: {t0, t1, kind, n, bad, ok (its check), behind}."""
    a = nbfm.nbfm_rows(X, fs, min_s=0.1, half_hz=HALF_HZ, audio_hz=AUDIO_HZ)
    b = tone_bits(a, *fr.TONES, fr.BAUD)
    out: list[list[dict]] = [[] for _ in range(len(a))]
    places = np.bincount(b.stretch, np.maximum(b.count, 0), minlength=len(a)) if len(a) else np.zeros(0)
    if not len(a):
        return a, out, places
    bits = b.soft > 0
    r, p = _heads(bits, b.count)
    if not len(r):
        return a, out, places
    rows = np.unique(r)
    host = {int(k): v for k, v in zip(rows, to_host(bits[xp_of(bits).asarray(rows)]))}
    eye = {int(k): v for k, v in zip(rows, to_host(b.soft[xp_of(bits).asarray(rows)]))}
    hits: list[list[dict]] = [[] for _ in out]
    for i, s in zip(r, p):
        x = host[int(i)][s:]
        third = int(np.packbits(x[21: 29], bitorder="little")[0])
        n = fr.octets_of(int(np.packbits(x[11: 19], bitorder="little")[0]), third)
        if not n or s + 10 * n > b.count[i]:
            continue
        c = x[: 10 * n].reshape(n, 10)
        bad = int(c[:, 0].sum() + (~c[:, 9]).sum())
        if bad > (2 * n - 4) // 5:
            continue
        o = np.packbits(c[:, 1:9], axis=1, bitorder="little")[:, 0].tobytes()
        t = float(b.t0[i] + s / fr.BAUD)
        hits[int(b.stretch[i])].append({"t0": t, "t1": t + 10 * n / fr.BAUD, "kind": o[1], "n": n, "bad": bad, "octets": o, "eye": float(np.abs(eye[int(i)][s: s + 10 * n]).mean())})
    for st, hs in enumerate(hits):
        kept: list[dict] = []
        for h in sorted(hs, key=lambda h: (h["bad"] / h["n"], -round(h["eye"], 4), h["t0"])):              # chosen before any check is looked at
            if len(kept) < MAX_PACKETS and all(h["t0"] >= k["t1"] - 1.5 / fr.BAUD or h["t1"] <= k["t0"] + 1.5 / fr.BAUD for k in kept):
                kept.append(h)
        kept = sorted((h for h in kept if not fr.constant(h["octets"])), key=lambda h: h["t0"])            # a constant is no packet, and keeps its place from what a slipped bit makes of it
        for i, h in enumerate(kept):
            h["behind"] = bool(i and h["t0"] - kept[i - 1]["t1"] < BEHIND_BITS / fr.BAUD)
            o = h.pop("octets")
            h["ok"], h["same"] = fr.check(o), hash(o)                              # (in memory: tells copies of a packet apart)
        out[st] = kept
    return a, out, places


class Imet4Verifier(Verifier):
    """iMet packets in Bell 202 characters on a narrow FM carrier."""

    waveform_id = WAVEFORM_ID
    name = "InterMet iMet-4 radiosonde (Bell 202 packets)"
    bandwidth_hz = 25e3
    oversample = 2.0
    centre_rule = "box"
    min_snr_db = 0.0
    min_duration_s = 0.25
    signature = ("the characters 0x01 and a kind of 1 to 5, and the start and stop bits of the whole packet that kind has (at most a fifth wrong), at 1200 baud in 1200 / 2200 Hz tones on a narrow FM "
                 "carrier")
    false_alarm = ("the weaker of 5 / 2^20 x V(n, f) / 2^n over every bit at 10 phases for random bits, and 5 / 2^16 over every character's place (15 / 2^16 for a packet right behind another) for another "
                   "sender of characters; Poisson form")
    sources = ("NOAA, iMet-1-RSB Radiosonde Protocol 1.11 (2009)", "InterMet iMet-4 data sheet", "sondedump (MIT; start value of the check, tones)")
    evidence_form = "events"
    extent = Extent(NOT_STATED, 0.0, "the maker says 6 kHz without a definition, and no deviation", NOT_STATED, "the packets are placed; the carrier stays on around them")
    occupied_hz = OCCUPIED_HZ
    rows_native = True
    row_bytes_factor = 20.0            # as aprs_ax25_1200, which has the same front end; to be measured on a device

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
        dev = nbfm.deviation(a)
        per, size = [[] for _ in fcs], np.zeros(len(fcs))
        for s, hs in enumerate(found):
            size[a.row[s]] += places[s]
            per[a.row[s]] += [dict(h, carrier=float(a.carrier[s]), dev=float(dev[s])) for h in hs]
        return [self._result(fc, q, float(n)) for fc, q, n in zip(fcs, per, size)]

    def _result(self, fc, hits, places):
        size = {"n": max(places, 1.0)}
        if not hits:
            return self.result(None, evidence="no iMet packet in Bell 202 characters" + ("" if places else " (no carrier)"), events=[], search=size, handoff={"_packets": []})
        ev = [span_event(h["t0"], h["t1"], fc + h["carrier"], OCCUPIED_HZ, "packet", log10_p=random_log10_p(h["n"], h["bad"]), stats={"behind": h["behind"], "bad": h["bad"]}) for h in hits]
        pfa = self.bound_events(ev, size)
        n = {k: sum(h["kind"] == i for h in hits) for i, k in fr.KINDS.items()}
        meas = {"packets": len(hits), "kinds": {k: c for k, c in n.items() if c}, "framing_bits": sum(2 * h["n"] for h in hits), "framing_errors": sum(h["bad"] for h in hits),
                "carrier_offset_hz": round(float(np.median([h["carrier"] for h in hits]))), "deviation_hz": round(float(np.median([h["dev"] for h in hits])))}
        return self.result(pfa, score=float(len(hits)), evidence=(f"{len(hits)} iMet packets (" + ", ".join(f"{k} x{c}" for k, c in meas["kinds"].items()) + f") in 1200 baud Bell 202 characters, "
                           f"{meas['framing_errors']} of {meas['framing_bits']} start and stop bits wrong, {size['n']:.0f} places, log10 Pfa {pfa:.1f}"), measurements=meas,
                           handoff={"_packets": list(zip(hits, ev))}, events=ev, search=size)

    def bound_events(self, events, search):
        if not events:
            return None
        n = max(float(search["n"]), 1.0)
        rnd = poisson_bound([e.log10_p for e in events], n)
        free = [e for e in events if not e.stats.get("behind")]
        other = (poisson_bound([CHARACTER_LOG10_P] * len(free), n / 100) if free else 0.0) + (len(events) - len(free)) * BEHIND_LOG10_P
        return min(0.0, max(rnd, other))


VERIFIER = Imet4Verifier()
