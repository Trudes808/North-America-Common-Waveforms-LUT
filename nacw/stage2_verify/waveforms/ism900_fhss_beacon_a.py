"""The unidentified 9.6 kBd FHSS beacon of ISM 900 ("beacon A"), signature: its 63-bit preamble + sync at 9595.9 Bd
on its 53-channel grid.

The protocol has no name (docs/dev/reports/2026-12-21_wave3b_ism900_hopper.md: no catalog record or public source
matched); the id and the label claim nothing but this measured signature. One emitter sends one packet per 31.25 ms
slot, hopping over f_k = 900.156 MHz + k x 361.816 kHz (k = 15..67) in a fixed order, 2-FSK, +-20 kHz.

The search covers every grid channel the source holds, whatever box asked: the hopper visits a channel once every
1.66 s, so a box's own channel rarely holds two packets, and the identity the demodulator checks (the CRC preset)
is a property of the system, recovered across channels. The band of the source is cut once (Emission.extract_cached),
split into channel rows by one FFT (core.fhss_beacon.channel_rows) and searched on the arrays' device; the result is
remembered per source and window, so every track of a capture gets the one search.

False alarm. Every sample of every channel row is a window (N = search["n"]); a packet is a window whose 63 hard
decisions (one per symbol, at the window's symbol grid; windows of one symbol, independent under noise) lie within e
errors of the pattern: p = sum_{i<=e} C(63, i) 2^-63, with the packet's own e (<= MAX_ERR = 8). k packets: the Poisson
form prod (N p_i) / k! (poisson_bound), for a set on at least MIN_CHANNELS = 3 grid channels (a hopper hops: a set on
one or two channels, a single packet, do not verify on their own; this keeps a track that merely overlaps one or two hop
channels, a carrier always on beside them, from being verified by the packets at its edges: on the sweep look a 270 kHz
always-on line between two hop channels did, and lent the level to its 102 boxes). One packet with 0 errors among
N = 1.26e7 windows would be worth -11.9, with 8 errors -2.2; three with 0 errors on three channels -36.1. Identity-linked (bound_linked): a packet whose implied CRC preset is one of n_known presets
confirmed elsewhere in the recording passes, by chance, with p n_known 2^-16 per window.
"""
from __future__ import annotations

import collections
import dataclasses
import math

import numpy as np

from ...core import fhss_beacon as fb
from ...core.dsp.recent import RecentResults
from ...core.types import Event, OutOfSpan, VerifyResult
from ..base import LOG10_2, Verifier, poisson_bound

WAVEFORM_ID = "ism900_fhss_beacon_a"
VARIANT = "FHSS_FSK_beacon_A"
MIN_CHANNELS = 3                         # packets on this many grid channels before a set verifies on its own
CACHE = True                             # the per-source memo (the GPU audit turns it off to time every call)
_RECENT = RecentResults(size=2)


def band_of(source) -> tuple[float, float, np.ndarray] | None:
    """(centre, width, channel indices) of the cut that holds every grid channel inside the source; None if none."""
    ks = fb.channels_in(source.fc, 0.98 * source.rate)
    if len(ks) == 0:
        return None
    f = fb.GRID_F0 + ks * fb.GRID_STEP
    lo, hi = float(f.min() - fb.CH_GUARD_HZ), float(f.max() + fb.CH_GUARD_HZ)
    return 0.5 * (lo + hi), hi - lo, ks


def packet_list(pk: dict, fc_cut: float) -> list[dict]:
    """Host dicts, one per packet of search_cut: channel, time of the first preamble bit (s in the cut), errors, its
    pattern term, field, check, implied preset (complete bodies only)."""
    out = []
    lp = fb.log10_pattern_p(pk["errors"]) if len(pk["errors"]) else []
    for i in range(len(pk["row"])):
        k = int(pk["k"][i])
        out.append({"k": k, "f_hz": float(fb.GRID_F0 + k * fb.GRID_STEP), "t": float(pk["t"][i]), "corr": float(pk["corr"][i]),
                    "errors": int(pk["errors"][i]), "log10_p": float(lp[i]), "complete": bool(pk["complete"][i]),
                    "field": int(pk["field"][i]), "check": int(pk["check"][i]),
                    "preset": int(pk["preset"][i]) if pk["complete"][i] else None})
    return out


def packet_event(p: dict, **kw) -> Event:
    """A packet's event: the preamble start (less half the carrier lead-in) to the end of the check, on its channel."""
    t0 = p["t"] - 0.5 * fb.LEAD_S
    return Event(t0, p["t"] + fb.PACKET_S, p["f_hz"] - fb.EVENT_HALF_HZ, p["f_hz"] + fb.EVENT_HALF_HZ, kind="FHSS beacon packet",
                 log10_p=p["log10_p"], group=p["preset"], stats={"packet": p}, **kw)


def search(y, fs: float, fc: float, n_valid: int | None = None):
    """(packets, windows, channel indices) of one band cut (stage 3 calls this through the module)."""
    pk, n_win, ks = fb.search_cut(y, fs, fc, n_valid)
    return (packet_list(pk, fc) if pk is not None else []), int(n_win), ks


def search_batch(x, fs: float, fcs, n_valid=None) -> list[tuple[list[dict], int, np.ndarray]]:
    """The batched entry: rows of x (B, N) are band cuts at fs centred on fcs[b], n_valid[b] samples of each hold signal.
    Every grid channel of every row becomes one row of one channel batch (one FFT per cut row, one IFFT, one search,
    one transfer); the packets are split back per cut row."""
    from ...core.backend import xp_of
    xp = xp_of(x)
    B, N = x.shape
    fcs = np.atleast_1d(np.asarray(fcs, dtype=np.float64))
    if len(fcs) == 1:
        fcs = np.repeat(fcs, B)
    rows, owner, ks_all, nv, fs_c = [], [], [], [], None
    for b in range(B):
        ks = fb.channels_in(float(fcs[b]), fs)
        if len(ks) == 0:
            continue
        r, fs_c = fb.channel_rows(x[b], fs, float(fcs[b]), fb.GRID_F0 + ks * fb.GRID_STEP)
        rows.append(r)
        owner += [b] * len(ks)
        ks_all += list(ks)
        n = N if n_valid is None else int(np.atleast_1d(n_valid)[b])
        nv += [int(n * fs_c / fs)] * len(ks)
    out = [([], 0, np.zeros(0, np.int64)) for _ in range(B)]
    if not rows:
        return out
    R = xp.concatenate(rows, axis=0)
    pk, _ = fb.search_rows(R, fs_c, xp.asarray(np.array(nv, dtype=np.int64)))
    owner, ks_all, nv = np.array(owner), np.array(ks_all), np.array(nv)
    span = int(fb.taps(fs_c, fb.RAW_BODY, len(fb.PATTERN))[-1]) + 1 + int(round(fs_c / fb.RATE))
    for b in range(B):
        sel = np.flatnonzero(owner[pk["row"]] == b) if len(pk["row"]) else np.zeros(0, np.int64)
        sub = {k: v[sel] for k, v in pk.items()}
        sub["k"] = ks_all[sub["row"]]
        sub["t"] = sub["pos"] / fs_c
        mine = owner == b
        out[b] = (packet_list(sub, float(fcs[b])), int(np.maximum(nv[mine] - span, 0).sum()), ks_all[mine])
    return out


def linked_packets(events: list, known: dict) -> list[dict]:
    """The packets among these events whose implied preset is a known (confirmed) one; identical copies once."""
    seen, out = set(), []
    for e in events:
        p = e.stats.get("packet")
        if p is None or p.get("preset") is None or p["preset"] not in known:
            continue
        key = (p["preset"], p["field"])
        if key not in seen:
            seen.add(key)
            out.append(p)
    return out


class FhssBeaconVerifier(Verifier):
    """Preamble + sync of the unidentified 9.6 kBd ISM 900 beacon on every grid channel the source holds."""

    waveform_id = WAVEFORM_ID
    name = "Unidentified ISM 900 FHSS 2-FSK beacon A (9.6 kBd, 53 channels at 361.816 kHz)"
    bandwidth_hz = 120e3                 # one channel (what the negative sets size their cases by); verify() cuts the band
    oversample = 2.0
    centre_rule = "box"
    min_snr_db = -math.inf               # the search is the band's, not the box's
    cost = 4.0
    signature = ("63-bit preamble 1010... + 31-bit sync 1111101101110010101101011101110 at 9595.87 Bd, 2-FSK +-20 kHz, "
                 "on f_k = 900.156 MHz + k x 361.816 kHz, k = 15..67")
    false_alarm = ("every sample of every channel row a window; p = sum_{i<=e} C(63, i) 2^-63 per packet (own e <= 8), "
                   "Poisson form over the N windows; identity-linked: p n_known 2^-16")
    sources = ("measured: docs/dev/reports/2026-12-21_wave3b_ism900_hopper.md (protocol unidentified)",)
    evidence_form = "events"
    occupied_hz = 2 * fb.EVENT_HALF_HZ

    def centres(self, em, cand=None):
        b = band_of(em.source)
        return [b[0]] if b else []

    def bound_events(self, events, search):
        """The Poisson form over the packets, when they lie on at least MIN_CHANNELS grid channels (the signature is a
        hopper's: a set of packets on one or two channels, a single packet, does not verify on its own; one packet of a box
        verifies or confirms only through the identity confirmed across channels elsewhere, bound_linked). Requiring
        the hop only narrows what verifies, so the bound stays a bound."""
        if not events or len({e.stats.get("packet", {}).get("k") for e in events}) < MIN_CHANNELS:
            return None
        return poisson_bound([e.log10_p for e in events], search.get("n", 1.0))

    def bound_linked(self, events, search, known, n_known):
        """Packets whose implied preset is one of the n_known confirmed elsewhere: a random window passes the pattern
        test with p and then lands on one of n_known presets with n_known 2^-16; the Poisson form over the windows."""
        ps = [p["log10_p"] + math.log10(max(int(n_known), 1)) - fb.CHECK_BITS * LOG10_2 for p in linked_packets(events, known)]
        return poisson_bound(ps, float(search.get("n", 1.0))) if ps else None

    def verify(self, em, cand=None):
        b = band_of(em.source)
        if b is None:
            return self.skipped("no channel of the hop grid in the source")
        fc, bw, _ = b
        key = (em.t0, em.t1, round(fc, 1), round(bw, 1))
        r = _RECENT.get(em.source, key) if CACHE else None
        if r is None:
            try:
                iq, fs, ts = em.extract_cached(fc, bw, 1.0)
            except OutOfSpan:
                return self.skipped("the hop band is not inside the source")
            r = self.verify_iq(iq, fs, fc)
            r.attempted = True
            r.handoff.setdefault("fc_hz", fc)
            r.handoff.setdefault("fs_hz", fs)
            r.handoff["t_start"] = float(ts or 0.0)
            self.place(r, fc, float(ts or 0.0), len(iq), fs)
            if CACHE:
                _RECENT.put(em.source, key, r)
        return dataclasses.replace(r, handoff=dict(r.handoff), measurements=dict(r.measurements))

    def verify_iq(self, iq, fs, fc):
        pk, n_win, ks = search(iq, fs, fc)
        return self.result_of(pk, n_win, ks, fs, fc)

    def result_of(self, pk: list[dict], n_win: int, ks, fs: float, fc: float) -> VerifyResult:
        events = [packet_event(p) for p in pk]
        size = {"n": float(max(n_win, 1)), "channels": int(len(ks))}
        pfa = self.bound_events(events, size)
        comp = [p for p in pk if p["complete"]]
        groups = collections.Counter(p["preset"] for p in comp)
        best_n = groups.most_common(1)[0][1] if groups else 0
        meas = {"packets": len(pk), "complete": len(comp), "channels_searched": int(len(ks)),
                "channels_seen": len({p["k"] for p in pk}), "windows": int(n_win),
                "pattern_errors_median": float(np.median([p["errors"] for p in pk])) if pk else None,
                "largest_preset_group": int(best_n), "symbol_rate_hz": round(fb.RATE, 2)}
        if pk:
            ev = (f"{len(pk)} packets (preamble + sync, median {meas['pattern_errors_median']:.0f} of 63 bits wrong) on "
                  f"{meas['channels_seen']} of {len(ks)} grid channels; {best_n} of {len(comp)} complete bodies imply one CRC preset; "
                  f"log10 Pfa {pfa:.1f} over {n_win:.3g} windows")
        else:
            ev = f"no preamble + sync on {len(ks)} grid channels ({n_win:.3g} windows)"
        return self.result(pfa, score=float(len(pk)), evidence=ev, measurements=meas,
                           handoff={"fc_hz": fc, "fs_hz": fs, "windows": int(n_win), "channels": [int(k) for k in ks],
                                    "_packets": pk}, events=events, search=size)

    def verify_batch(self, x, fs: float, fcs, n_valid=None) -> list[VerifyResult]:
        """search_batch, one VerifyResult per row (times relative to each row)."""
        fcs = np.atleast_1d(np.asarray(fcs, dtype=np.float64))
        rows = search_batch(x, fs, fcs, n_valid)
        return [self.result_of(pk, nw, ks, fs, float(fcs[min(b, len(fcs) - 1)])) for b, (pk, nw, ks) in enumerate(rows)]


VERIFIER = FhssBeaconVerifier()
