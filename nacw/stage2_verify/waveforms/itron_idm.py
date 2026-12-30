"""Itron ERT interval data messages (IDM, and NetIDM of net meters), signature: on-off keyed Manchester at 32.768 kchip/s, the bits 0x5555 16A3, packet type 0x1C, length 0x5C, and 92 bytes
(1472 chips, 44.9 ms) of valid Manchester.

Stage-2 verifier (conventions in nacw/stage2_verify/base.py) on the receiver of itron_ert (core.dsp.ert_rx): its front end with longer bursts, its chip rate per burst, its Manchester bits at the best clock offset (host and
device), with long bursts cut in 150 ms pieces, 50 ms overlapping, so that a whole packet lies in one. This module looks in those bits, which are on the host.

  search      both polarities: 0x16A3 with at most 1 error, 0x5555 before it with at most 3, 0x1C5C after it exact; the packet inside its piece; at least 3/4 of its bits valid Manchester
  bound       the weaker of
    random bits                  (N p)^k / k!, N the 48-bit windows of the pieces, p of one with both polarities
    another ERT-like sender      which gives keying, preamble and 0x16A3 for free (SCM+ does, and its next byte is 0x1E): the 16 bits 0x1C5C, once

Why an id of its own and not a kind of `itron_ert`: a third sync word would enter that waveform's window count, and with it every bound and integrity figure it has; its demodulator returns
meter numbers and this one must not; and here one message confirms where there two are asked for. `itron_ert` no longer takes the exact word 0x16A31C for its 0x16A31E with an error.

Sources: rtlamr idm/idm.go, netidm/netidm.go (rate, 32-bit preamble and sync, 92 bytes, both checks); rtl_433 src/devices/ert_idm.c (sync 0x16A31C, layout, packet check, NetIDM told by the low
half of the endpoint type). The length byte's value: the example packet in rtlamr's documentation, also quoted by rtl_433.
"""
from __future__ import annotations

import math

import numpy as np

from ...core.backend import on_gpu, to_host, xp_of
from ...core.bits import int_to_bits
from ...core.dsp import ert_rx as ert
from ...core.dsp import fsk_rows as fr
from ...core.dsp.fsk import fsk_front_end
from ...core.events import span_event
from ...core.extent import BURST, STANDARD, Extent
from ..base import LOG10_2, Verifier, log10_pattern_p, poisson_bound

WAVEFORM_ID = "itron_idm"
BITS, BYTES = 736, 92
HEAD = int_to_bits(0x555516A31C5C, 48)
PRE_ERR, SYNC_ERR = 3, 1
PIECES = (0.15, 0.1)
# itron_ert's front end for a longer packet: bursts of 25 ms and more, from 3 dB above the floor (its own 8 dB takes a 45 ms packet apart at 12 dB of SNR)
FRONT = {**ert.FRONT, "pre_cut": 70e3, "post_cut": 45e3, "smooth_s": 0.8e-3, "min_len_s": 25e-3, "gap_s": 2e-3, "margin_db": 3.0}
LOG10_P = log10_pattern_p(16, PRE_ERR) + log10_pattern_p(16, SYNC_ERR) + log10_pattern_p(16, 0) + LOG10_2      # one window, both polarities
LOG10_OTHER = log10_pattern_p(16, 0)


def find(info: dict, fs: float) -> tuple[list[dict], int]:
    """(packets by time {sample, rate, bits, n_err, manchester}, windows) in the pieces' Manchester bits (ert_rx.search's info)."""
    out: list[dict] = []
    windows = 0
    for r, (bits, good) in enumerate(zip(info["_bits"], info["_valid"])):
        n = len(bits) - BITS + 1                                       # the whole packet lies in the piece
        if n <= 0:
            continue
        windows += n
        w = np.lib.stride_tricks.sliding_window_view(np.asarray(bits, dtype=np.uint8), 48)[:n] ^ HEAD
        for inv in (0, 1):
            e = w ^ inv
            ok = (e[:, 32:].sum(1) == 0) & (e[:, 16:32].sum(1) <= SYNC_ERR) & (e[:, :16].sum(1) <= PRE_ERR)
            for s in np.flatnonzero(ok).tolist():
                valid = float(np.mean(good[s: s + BITS]))
                if valid < ert.MANCHESTER_MIN:
                    continue
                spb = 2 * fs / float(info["rates"][r])
                out.append({"row": r, "bit": s, "inv": bool(inv), "rate": float(info["rates"][r]), "spb": spb, "bits": np.asarray(bits[s: s + BITS], dtype=np.uint8) ^ inv, "n_err": int(e[s].sum()),
                            "manchester": round(valid, 3)})
    return out, windows


def search(info: dict, fs: float) -> tuple[list[dict], int]:
    """(packets by time, one per place, windows searched) in the bits of the receiver."""
    hits, windows = find(info, fs)
    return place(hits, info), windows


def place(hits: list[dict], info: dict) -> list[dict]:
    """The packets' first samples (the clock offset is not in the bits: the row's start and the bit give it to within one bit), one packet per place."""
    for h in hits:
        h["sample"] = int(round(info["rows"][h["row"]][0] + (h["bit"] + 0.5) * h["spb"]))
    out: list[dict] = []
    for h in sorted(hits, key=lambda h: (h["n_err"], -h["manchester"])):
        if all(abs(x["sample"] - h["sample"]) > 0.25 * BITS * h["spb"] for x in out):
            out.append(h)
    return sorted(out, key=lambda h: h["sample"])


def span(h: dict, n: int) -> tuple[int, int]:
    return max(h["sample"], 0), min(h["sample"] + int(BITS * h["spb"]), n)


def carriers(fe, hits: list[dict]) -> None:
    """Each packet's span and carrier (the phase of the lag-1 product of its samples: the carrier's while it is on)."""
    if not hits:
        return
    xp = xp_of(fe.y)
    z = []
    for h in hits:
        h["span"] = a, b = span(h, int(fe.n))
        y = fe.y[a: b]
        z.append((y[1:] * xp.conj(y[:-1])).sum())
    for h, v in zip(hits, to_host(xp.stack(z))):
        h["f_hz"] = float(fe.f_off) + float(np.angle(v)) * fe.fs / (2 * math.pi)


def packet_event(h: dict, fc: float, fs: float, kind: str = "packet", **kw):
    a, b = h["span"]
    return span_event(a / fs, b / fs, fc + h["f_hz"], ert.OCCUPIED_HZ, kind, group=hash(h["bits"].tobytes()), stats={"n_err": h["n_err"], "manchester": h["manchester"]}, **kw)


def distinct(events: list) -> list:
    """The same packet twice says no more than once."""
    return list({e.group if e.group is not None else id(e): e for e in events}.values())


class ItronIdmVerifier(fr.DeviceRows, Verifier):
    """IDM and NetIDM packets: preamble, sync, type and length, 45 ms of Manchester keying."""

    waveform_id = WAVEFORM_ID
    name = "Itron ERT interval data (IDM / NetIDM)"
    bandwidth_hz = 150e3
    oversample = 2.0
    centre_rule = "box"
    min_snr_db = 0.0
    signature = (f"on-off keyed Manchester at 32.768 kchip/s (rate measured per burst): 0x5555 (<= {PRE_ERR} errors), 0x16A3 (<= {SYNC_ERR}), 0x1C5C exact, both polarities; 92 bytes with >= 75 % "
                 "Manchester-valid bits")
    false_alarm = ("the weaker of (N p)^k / k! for random bits over the 48-bit windows searched and, for another sender with ERT's keying, preamble and sync (SCM+), the 16 bits 0x1C5C once; the "
                   "Manchester validity is required and not counted; packets of equal content count once")
    sources = ("bemasher/rtlamr idm/idm.go, netidm/netidm.go", "merbanan/rtl_433 src/devices/ert_idm.c")
    evidence_form = "events"
    extent = Extent(STANDARD, 131e3, "on-off keyed 32.768 kchip/s Manchester: to the second nulls, 98 % of the power", BURST, "a packet: 92 bytes from its preamble")
    occupied_hz = ert.OCCUPIED_HZ
    row_bytes_factor = 5.0
    extra_try = True                   # it shares the ISM 900 record with Itron ERT: pipeline.cascade.uses_try

    def bound_events(self, events, search):
        es = distinct(events)
        return max(poisson_bound([LOG10_P] * len(es), float(search.get("n", 1))), LOG10_OTHER) if es else None

    def rows_on_device(self, X, nv, fs, rows):
        b = fr.front_end_rows(X, nv, fs, **FRONT)
        return [self._result(b.row(i), info, rows[i].fc) for i, (_, info) in enumerate(ert.search_rows(b, PIECES))]

    def verify_iq(self, iq, fs, fc):
        if on_gpu(iq):
            return self.one_row(iq, fs, fc)
        fe = fsk_front_end(iq, fs, **FRONT)
        return self._result(fe, ert.search(fe, PIECES)[1], fc)

    def _result(self, fe, info, fc):
        hits, windows = search(info, fe.fs)
        carriers(fe, hits)
        events = [packet_event(h, fc, fe.fs, log10_p=LOG10_P) for h in hits]
        size = {"n": max(windows, 1)}
        pfa = self.bound_events(events, size)
        meas = {"packets": len(hits), "windows": windows, "bursts": int(len(fe.start)), "head_errors": [h["n_err"] for h in hits[:12]], "manchester_valid": [h["manchester"] for h in hits[:12]]}
        if hits:
            meas["chip_rate_hz"] = round(float(np.median([h["rate"] for h in hits])), 1)
            ev = f"{len(hits)} ERT interval packets: 0x555516A3, type 0x1C, length 0x5C, Manchester-valid, chip rate {meas['chip_rate_hz']} Hz, in {windows} windows, log10 Pfa {pfa:.1f}"
        else:
            ev = f"no IDM packet in {len(info['rows'])} stretches"
        return self.result(pfa, score=float(len(hits)), evidence=ev, measurements=meas, handoff={"windows": size["n"], "_hits": hits, "_fs": fe.fs}, events=events, search=size)


VERIFIER = ItronIdmVerifier()
