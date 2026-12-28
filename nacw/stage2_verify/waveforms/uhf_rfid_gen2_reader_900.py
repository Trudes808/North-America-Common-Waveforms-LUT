"""EPC Gen2 (ISO/IEC 18000-63) UHF RFID reader, signature: commands keyed into a carrier by pulse-interval encoding, a 12.5 us delimiter, Tari, RTcal, TRcal, and a Query of 22 bits whose CRC-5 holds
or a longer command whose CRC-16 holds.

Stage-2 verifier (conventions in nacw/stage2_verify/base.py) on nacw/core/dsp/pie.py. Amplitude alone is read, so DSB-ASK, SSB-ASK and PR-ASK are one. What a tag answers is not looked at.
A command counts when its delimiter, its two calibration symbols and every symbol fit, its code and length are one of the standard's, and its check holds.

False alarm, the weaker of two bounds, over the k counted commands of different content:
  random notches     (N p)^k / k!, N notches of the row; p = P_HEAD x P_SYMBOL^bits x P_CODE x 2^-check. P_HEAD = 10^-2 (delimiter, Tari and RTcal each within a tenth or so of their place among
                     notches 6 to 60 us apart, with equal notch widths); P_SYMBOL = 0.5 (a symbol of random length falls on one of the two allowed ones: four tolerances of 0.08 Tari over 1.4 Tari = 0.23)
  another keyed transmitter with symbols of two lengths and equal gaps: its delimiter and calibration fit once by chance, P_HEAD; each content then code, length and check: P_CODE 2^-check
P_CODE = 2^-4 / 20: Query's code, or Select's and the access commands' (more bits), and one length among those from 4 to 23 bits.
A repeated command (QueryRep, ACK, a Query sent again) adds nothing. The carrier alone, however strong, verifies nothing.

Sources: GS1 EPC Gen2 v2.0.1 6.3.1.2 (PIE, preamble, frame-sync), table 6.28 (commands), annex F (CRC). No recording of one was available: proven on the test transmitter only.
"""
from __future__ import annotations

import math
from collections import Counter

import numpy as np

from ...core.backend import on_gpu
from ...core.dsp import fsk_rows as fr
from ...core.dsp import pie
from ...core.events import span_event
from ...core.extent import NOT_STATED, STANDARD, Extent
from ...core.fec import gen2
from ..base import LOG10_2, Verifier, poisson_bound

WAVEFORM_ID = "uhf_rfid_gen2_reader_900"
CHANNELS_HZ = tuple(902.75e6 + 500e3 * k for k in range(50))
P_HEAD, P_SYMBOL, LOG10_P_CODE = 1e-2, 0.5, -4 * LOG10_2 - math.log10(20)
CHECK_BITS = {"CRC-5": 5, "CRC-16": 16}


def search(X, nv, fs: float) -> list[tuple[list[dict], float, int]]:
    """Per row (the commands of the standard among its notches, carrier offset in Hz, notches)."""
    lows, f = pie.notches(X, nv, fs)
    out = []
    for low, n, f0 in zip(lows, nv, f):
        cs = [(c, gen2.command(c["bits"], c["trcal"] is not None)) for c in pie.frames(low, 1e6 * float(n) / fs)]
        out.append(([{**c, **m} for c, m in cs if m is not None], float(f0) * pie.FS, len(low)))
    return out


def command_event(c: dict, f_off: float, fc: float, **kw):
    n = CHECK_BITS[c["check"]]
    lp = math.log10(P_HEAD) + len(c["bits"]) * math.log10(P_SYMBOL) + LOG10_P_CODE - n * LOG10_2
    return span_event(c["t0"] * 1e-6, c["t1"] * 1e-6, fc + f_off, min(5e6 / c["tari"], 500e3), kw.pop("kind", c["name"]), log10_p=lp, group=hash(c["bits"].tobytes()),
                      stats={"check": n}, **kw)


def distinct(events: list) -> list:
    return list({e.group if e.group is not None else id(e): e for e in events}.values())


def bound_of(events: list, size: dict) -> float | None:
    es = distinct(events)
    if not es:
        return None
    return max(poisson_bound([e.log10_p for e in es], float(size.get("n", 1))), math.log10(P_HEAD) + sum(LOG10_P_CODE - int(e.stats.get("check", 0)) * LOG10_2 for e in es))


class Gen2ReaderVerifier(fr.DeviceRows, Verifier):
    """Commands of a Gen2 reader: delimiter, Tari, RTcal, TRcal, symbols of two lengths, command code, length and check."""

    waveform_id = WAVEFORM_ID
    name = "EPC Gen2 UHF RFID reader (ISO/IEC 18000-63)"
    bandwidth_hz = 1.0e6
    oversample = 1.6
    centre_rule = "box"
    min_snr_db = 0.0
    min_duration_s = 0.0
    signature = "pulse-interval encoded commands: 12.5 us delimiter, Tari, RTcal (2.5 to 3 Tari), TRcal before a Query, symbols of Tari or RTcal - Tari, a Query with its CRC-5 or a command with its CRC-16"
    false_alarm = ("the weaker of (N p)^k / k! for random notches (N of them, p = 10^-2 x 0.5^bits x 2^-4 / 20 x 2^-check) and, for another keyed transmitter with symbols of two lengths, 10^-2 once and "
                   "2^-4 / 20 x 2^-check for each content")
    sources = ("GS1 EPC Radio-Frequency Identity Protocols Generation-2 v2.0.1 6.3.1.2, table 6.28, annex F",)
    evidence_form = "events"
    extent = Extent(STANDARD, 250e3, "Gen2 v2 (6.3.1.2) commands at Tari 6.25 to 25 us: 99 % of the power of such a carrier lies within 0.2 to 0.35 MHz",
                    NOT_STATED, "commands are placed; the reader's carrier stays on between and after them to power the tags")
    occupied_hz = 500e3
    row_bytes_factor = 15.0            # measured: 12 to 14
    extra_try = True                   # it shares the ISM 900 record with Itron ERT: pipeline.cascade.uses_try

    def bound_events(self, events, search):
        return bound_of(events, search) if events else None

    def rows_on_device(self, X, nv, fs, rows):
        return [self._result(*res, row.fc) for res, row in zip(search(X, nv, fs), rows)]

    def verify_iq(self, iq, fs, fc):
        if on_gpu(iq):
            return self.one_row(iq, fs, fc)
        return self._result(*search([iq], [len(iq)], fs)[0], fc)

    def _result(self, found, f_off, notches, fc):
        checked = [c for c in found if c["ok"]]
        size = {"n": max(notches, 1)}
        events = [command_event(c, f_off, fc) for c in checked]
        pfa = self.bound_events(events, size)
        names = Counter(c["name"] for c in found if c["ok"] is not False)
        meas = {"commands": sum(names.values()), "checked": len(checked), "failed": sum(c["ok"] is False for c in found), "notches": notches}
        if checked:
            t = float(np.median([c["tari"] for c in checked]))
            meas.update(tari_us=round(t, 2), rtcal_us=round(float(np.median([c["rtcal"] for c in checked])), 2), carrier_offset_hz=round(f_off))
            ev = (f"{meas['commands']} reader commands (" + ", ".join(f"{k} x{v}" for k, v in names.most_common()) + f"), {len(checked)} with a check that holds, {len(distinct(events))} of different "
                  f"content; Tari {t:.2f} us; {notches} notches, log10 Pfa {pfa:.1f}")
        else:
            ev = f"no reader command with a check that holds ({meas['commands']} without a check, {notches} notches)"
        return self.result(pfa, score=float(len(checked)), evidence=ev, measurements=meas, handoff={"_commands": found, "_f_off": f_off, "notches": notches}, events=events, search=size)


VERIFIER = Gen2ReaderVerifier()
