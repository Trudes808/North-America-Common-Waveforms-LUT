"""The OFDM PHY of IEEE 802.11-2020 clause 17 at 10 and 5 MHz channel spacing (half and quarter clock): what `dsrc_80211p` (5.9 GHz) and `public_safety_4940` (4.9 GHz) share.

At a channel spacing of 10 (5) MHz every time of the 20 MHz PHY is doubled (quadrupled) and every frequency halved (quartered), and nothing else changes: symbols of 8 (16) us, guard
interval 1.6 (3.2) us, sub-carriers 156.25 (78.125) kHz apart, 3-27 (1.5-13.5) Mbit/s under the same eight RATE codes. Sampled at 20 MSps x clock a frame is, number for number, a 20 MHz
frame at 20 MSps. So the front end, the checks and the DATA decoder are the 20 MHz ones (`ppdu`, `ofdm_verify`, `psdu`), run at `fs / clock` (ofdm_verify.clocked_front_end).

    plan = Plan(((0.5, 10e6, centres), (0.25, 5e6, centres)))        # which clock is looked for on which channel centre
    ClockedRows        the verifier's half: one 10 MHz cut per centre, each clock of that centre searched in it
    ClockedDecode      the demodulator's half: the frame check sequence of every frame found

**The bound** (`bound_events`), over the k frames that pass, each with L-SIG (parity 1, RATE valid 1, reserved 1, tail 6: 9 bits) and the 9 reserved SERVICE bits zero behind the
descrambler. The N's are those of the whole search: every clock on every centre.
  A  noise, or an emission that is not of this PHY (a 20 MHz frame seen through half the clock is one): (N_lsig 2^-18)^k / k!.
  B  a later format at the same clock with a right L-SIG (HT, NGV): only the SERVICE bits stand against it, (N_low 2^-9)^k / k!. Every later format sends the lowest RATE code in its
     L-SIG (802.11-2020 19.3.9.3.5, 21.3.8.2.4), so B is about the frames at that code alone, N_low of them.
  All frames together are bounded by max(A(k), B(k)); the k' frames at the other seven codes alone by A(k'). The better of the two is stated, doubled for having two.
One frame at 3 Mbit/s therefore verifies nothing, and one at 6 Mbit/s, the rate vehicles use, verifies alone (10^-5.1 for one L-SIG decoded). The 20 MHz ids keep their own bound.

**Confirmed**: the CRC-32 of a whole frame, 32 bits net of log2 C(frames tried, passed). A frame of one repeated octet never counts (`psdu._constant`), and its scrambler state must not
be zero (ppdu._service_check).

**What leaves**: channel width, rates, lengths, counts, the carrier offset. A decoded frame stays in memory until its check is done; its header is not parsed, and no address, no
position and no body is read, returned or written: vehicles' messages carry where they are.
"""
from __future__ import annotations

import math
import time
from collections import Counter
from dataclasses import dataclass

import numpy as np

from ..types import DemodResult, Payload
from . import ofdm_demod, ofdm_verify, psdu

GROUP = "non_ht"
LOWEST = 6                             # the RATE code every later format sends (its rate at the 20 MHz clock)
CUT_HZ, MIN_FS = 10e6, 9.95e6          # one cut serves both clocks
MAX_CENTRES = 40                       # a box over the whole of a band
CONFIRM_BITS = 24.0
LOG10_2 = math.log10(2.0)


@dataclass(frozen=True)
class Plan:
    """The channel centres of a band, per clock: rows of (clock, spacing of the centres, centres)."""

    rows: tuple

    def centres(self, fc: float, bw: float) -> list:
        """Centres a box may hold: inside it less the channel's occupied half width, and at least the nearest; nearest first."""
        out: dict = {}
        for clock, step, cs in self.rows:
            tol = max(0.5 * bw - 8e6 * clock, 0.5 * step + 1.0)
            for c in cs:
                if abs(c - fc) <= tol:
                    out[c] = abs(c - fc)
        return sorted(out, key=lambda c: (out[c], c))[:MAX_CENTRES]

    def clocks(self, fc: float) -> tuple:
        """The clocks to look for around fc: those that have a channel there; for a carrier that is none of the plan's, all."""
        own = tuple(k for k, _, cs in self.rows if any(abs(c - fc) < 1.0 for c in cs))
        return own or tuple(k for k, _, _ in self.rows)


def width_mhz(clock: float) -> float:
    return 20.0 * clock


# ------------------------------------------------------------------------------------------ stage 2
def _bound(k: int, k_high: int, n_lsig: int, n_low: int) -> float | None:
    if k <= 0:
        return None
    tail = ofdm_verify.log10_poisson_tail
    a, b = ofdm_verify.BITS_A[GROUP], ofdm_verify.BITS_B[GROUP]
    k_low = k - k_high
    ln = math.log10(max(n_lsig, 1)) - a * LOG10_2
    every = tail(ln, k)
    if k_low:
        every = max(every, tail(math.log10(max(n_low, 1)) - b * LOG10_2, k_low))
    high = tail(ln, k_high) if k_high else 0.0
    return min(0.0, min(every, high) + LOG10_2)


def bound_events(events: list, search: dict) -> float | None:
    """log10 of the false-alarm bound of these frames within the whole search (module docstring)."""
    high = sum(1 for e in events if e.stats.get("code", LOWEST) != LOWEST)
    return _bound(len(events), high, int(search["n_lsig"]), int(search["n_low"]))


def search(plan: Plan, iq, fs: float, fc: float) -> list:
    """[(clock, front end)] of one cut around fc: every clock with a channel there (kept per array)."""
    return [(k, ofdm_verify.cached_front_end(iq, fs, k)) for k in plan.clocks(fc)]


def fronts(plan: Plan, X, fs: float, rows: list) -> list:
    """Per row the front ends of its centre's clocks, [(clock, front end)]; one batched call per clock."""
    out: list = [[] for _ in rows]
    for clock in sorted({k for r in rows for k in plan.clocks(r.fc)}, reverse=True):
        idx = [i for i, r in enumerate(rows) if clock in plan.clocks(r.fc)]
        for i, fe in zip(idx, ofdm_verify.front_ends([X[i] for i in idx], fs, [rows[i] for i in idx], clock, CUT_HZ)):
            out[i].append((clock, fe))
    return out


def lengths_of(v) -> dict:
    v = np.asarray(v)
    return {"min": int(v.min()), "median": int(np.median(v)), "max": int(v.max())} if v.size else {}


class ClockedRows:
    """The batched contract of the verifiers (mixed in before core.ble.rows.RowsThroughBatch and Verifier); the subclass gives `plan` and `search`."""

    plan: Plan
    bandwidth_hz = CUT_HZ
    oversample = 1.0
    min_fs = MIN_FS
    occupied_half_hz = ofdm_verify.OCCUPIED_HALF_HZ * 0.5
    centre_rule = ofdm_verify.CENTRE_RULE
    rows_native = True
    row_bytes_factor = ofdm_verify.FE_ROW_BYTES_FACTOR
    evidence_form = "events"
    all_channels = True
    search_constants = ("bits_a", "bits_b")

    def centres(self, em, cand=None):
        return self.plan.centres(em.fc, em.bw)

    def bound_events(self, events, search):
        return bound_events(events, search)

    def verify(self, em, cand=None):
        return ofdm_verify.verify_emission(self, em, cand)

    def verify_many(self, ems, cands=None):
        return ofdm_verify.verify_many(self, ems, cands)

    def verify_iq(self, iq, fs, fc):
        return self._judge(self.search(iq, fs, fc), fc)

    def verify_rows(self, X, fs, rows):
        return [self._judge(fes, r.fc) for fes, r in zip(fronts(self.plan, X, fs, rows), rows)]

    def _judge(self, fes: list, fc: float):
        """One row's result from its front ends (host work)."""
        events, idx, n_lsig, n_class, n_low, seen = [], [], 0, 0, 0, []
        for clock, fe in fes:
            ev = ofdm_verify.format_evidence(fe, GROUP)
            evs = ofdm_verify.ppdu_events(fe, ev["idx"], fc, log10_p=-ev["bits_a"] * LOG10_2)
            code = fe.hval("lsig", "rate_mbps") if fe.n else np.zeros(0, int)
            for e, i in zip(evs, ev["idx"]):
                e.stats.update(code=int(code[i]), width_mhz=width_mhz(clock))
            events += evs
            idx.append((clock, fe, ev["idx"]))
            n_lsig, n_class = n_lsig + ev["n_lsig"], n_class + ev["n_class"]
            n_low += int((code[ev["idx_class"]] == LOWEST).sum()) if ev["idx_class"] else 0
            if ev["k"]:
                m = ofdm_verify.measurements(fe, GROUP, ev)
                seen.append({"width_mhz": width_mhz(clock), "frames": ev["k"], "rates_mbps": m["rates_mbps"], "octets": lengths_of(fe.hval("lsig", "length")[ev["idx"]]),
                             "snr_db_median": m["snr_db_median"], "cfo_hz_median": m["cfo_hz_median"]})
        search = {"n_lsig": n_lsig, "n_class": n_class, "n_low": n_low, "bits_a": ofdm_verify.BITS_A[GROUP], "bits_b": ofdm_verify.BITS_B[GROUP]}
        pfa = bound_events(events, search)
        seen.sort(key=lambda s: -s["frames"])
        meas = {"ppdus": sum(fe.n for _, fe in fes), "plateaus": sum(fe.n_candidates for _, fe in fes), "lsig_decodes": n_lsig, "in_class": n_class, "passed": len(events),
                "widths": seen, **({k: seen[0][k] for k in ("width_mhz", "rates_mbps", "octets", "snr_db_median", "cfo_hz_median")} if seen else {})}
        tried = " and ".join(f"{width_mhz(k):g}" for k, _ in fes)
        if events:
            text = "; ".join(f"{s['frames']} frames at {s['width_mhz']:g} MHz spacing, {', '.join(f'{r:g}' for r in s['rates_mbps'])} Mbit/s" for s in seen)
            evid = f"{text} (L-SIG and SERVICE reserved bits) of {n_class} non-HT; {n_lsig} L-SIG decoded at {tried} MHz; log10 Pfa {pfa:.1f}"
        else:
            evid = f"no clause 17 frame at {tried} MHz ({meas['plateaus']} L-STF plateaus, {n_lsig} passed the L-LTF tests, {n_class} non-HT L-SIG)"
        return self.result(pfa, score=float(len(events)), evidence=evid, measurements=meas, handoff={"_clocked": idx, "channel_mhz": round(fc / 1e6, 3)}, events=events, search=search)


# ------------------------------------------------------------------------------------------ stage 3
def check_events(events, search) -> tuple:
    return ofdm_demod.check_events(events, search, CONFIRM_BITS)


class ClockedDecode:
    """The demodulators' half (mixed in before Demodulator); the subclass gives `plan` and `search`."""

    plan: Plan
    bandwidth_hz = CUT_HZ
    oversample = 1.0
    centre_rule = ofdm_verify.CENTRE_RULE
    rows_native = True
    row_bytes_factor = ofdm_demod.DecodeRows.row_bytes_factor
    evidence_form = "events"
    all_channels = True

    def centres(self, em, ver=None):
        ch = self.verified_channels(ver)
        return ch if ch is not None else self.plan.centres(em.fc, em.bw)

    def check_events(self, events, search):
        return check_events(events, search)

    def _handed(self, ver, fc, fs):
        from ...stage3_demod.base import usable_handoff
        h = usable_handoff(ver, fc, fs)
        return h if h is not None and "_clocked" in h else None

    def demod_iq(self, iq, fs, fc, ver=None):
        t0 = time.time()
        h = self._handed(ver, fc, fs)
        found = h["_clocked"] if h else [(k, fe, ofdm_verify.format_evidence(fe, GROUP)["idx"]) for k, fe in self.search(iq, fs, fc)]
        return self._decode([(found, h, fc)], t0)[0]

    def demod_rows(self, X, fs, rows):
        t0 = time.time()
        hs = [self._handed(r.ver, r.fc, fs) for r in rows]
        need = [i for i, h in enumerate(hs) if h is None]
        found = [h["_clocked"] if h else None for h in hs]
        if need:
            for i, fes in zip(need, fronts(self.plan, [X[i] for i in need], fs, [rows[i] for i in need])):
                found[i] = [(k, fe, ofdm_verify.format_evidence(fe, GROUP)["idx"]) for k, fe in fes]
        return self._decode([(f, h, r.fc) for f, h, r in zip(found, hs, rows)], t0)

    def _decode(self, items: list, t0: float) -> list:
        """Every row's result: the DATA fields of all rows and clocks go through one decode_many (they share the 20 MHz clock's units)."""
        parts, todo = [], []
        for i, (found, h, _) in enumerate(items):
            spans = h.get("box_spans") if h else None
            for clock, fe, idx in found:
                parts.append((i, clock, fe))
                todo.append((fe, ofdm_demod.pick_in_spans(fe, idx, ofdm_demod.MAX_PSDUS, spans) if idx else []))
        res = psdu.decode_many(todo) if todo else []
        out = []
        for i, (_, _, fc) in enumerate(items):
            out.append(self._finish([(k, fe, r) for (j, k, fe), r in zip(parts, res) if j == i], fc, t0))
        return out

    def _finish(self, got: list, fc: float, t0: float) -> DemodResult:
        d = DemodResult(self.waveform_id)
        d.events, tried, widths = [], 0, []
        for clock, fe, res in got:
            tried += sum(r.n_fcs_tried for r in res)
            ok = [r for r in res if r.fcs_ok]
            d.events += ofdm_verify.ppdu_events(fe, [r.index for r in ok], fc, kind="frame", bits=32.0, group="fcs")
            if res:
                n_all, n_ok = Counter(r.rate for r in res), Counter(r.rate for r in ok)
                widths.append({"width_mhz": width_mhz(clock), "frames_ok": len(ok), "frames_tried": len(res), "octets": lengths_of([r.psdu_len for r in ok]),
                               "fcs_per_rate": {f"{float(k.split()[0]) * clock:g} Mbit/s": f"{n_ok[k]}/{n}" for k, n in sorted(n_all.items(), key=lambda t: float(t[0].split()[0]))}})
        d.search = {"fcs_tried": tried, "tried": tried}
        d.n_ok, d.n_tried = len(d.events), tried
        d.integrity_bits, d.ok, d.weak = check_events(d.events, d.search)
        widths.sort(key=lambda w: -w["frames_ok"])
        d.fields = {"channel_mhz": round(fc / 1e6, 3), "widths": widths, **(widths[0] if widths else {})}
        d.payload = Payload.UNKNOWN if d.ok else Payload.NOT_ATTEMPTED
        d.encryption = "not read: neither the header nor the body of a frame is looked at"
        if d.ok:
            d.variant, d.depth = f"{widths[0]['width_mhz']:g}MHz", "D2"
            d.evidence = (f"frame check sequence CRC-32 right on {d.n_ok}/{tried} frames ({d.integrity_bits:.0f} bits net): "
                          + "; ".join(f"{w['width_mhz']:g} MHz spacing, " + ", ".join(f"{r} {n}" for r, n in w["fcs_per_rate"].items()) for w in widths))
        else:
            d.depth = "D1" if tried else ""
            d.evidence = f"no frame check sequence right among {tried} frames ({d.integrity_bits:.1f} bits net, {CONFIRM_BITS:.0f} needed)"
        d.seconds = time.time() - t0
        return d


__all__ = ["Plan", "ClockedRows", "ClockedDecode", "bound_events", "check_events", "search", "fronts", "width_mhz", "GROUP", "CONFIRM_BITS", "CUT_HZ", "MIN_FS"]
