"""The unidentified 9.6 kBd FHSS beacon of ISM 900 ("beacon A"), signature: its 63-bit preamble + sync at 9595.9 Bd
on its 53-channel grid.

The protocol has no name (docs/dev/reports/2026-12-21_wave3b_ism900_hopper.md: no catalog record or public source
matched); the id and the label claim nothing but this measured signature. One emitter sends one packet per 31.25 ms
slot, hopping over f_k = 900.156 MHz + k x 361.816 kHz (k = 15..67) in a fixed order, 2-FSK, +-20 kHz.

Carriers are grid tiles, not boxes. The hopper visits a channel once every 1.66 s, so a box's own channel rarely holds
two packets, and what the demodulator checks (the CRC preset) is the system's, recovered across channels. So every box
in the band is answered with the same carrier candidates: the TILES of 14 adjacent grid channels (5.4 MHz cuts) that lie
inside the source (`centres`). With all_channels, the base carrier loop tries every tile and merges the tiles that
verify (Verifier.merge_channels: their events, the sum of their searches), so the whole band's packets back every box.
A tile cut is split into its channel rows by one FFT and one batched IFFT (core.fhss_beacon.channel_rows) and searched
on the arrays' device; `verify_rows` (the batched contract, rows_native) does every row of a call in one channel batch.
A tile's result depends on its samples alone; the same tile asked for again by another box of the same recording is
taken from a memo (`row_result` / `verify_rows`, keyed by recording, window and tile).

False alarm. Every sample of every channel row of a tile is a window (N = search["n"], summed over the tiles merged);
a packet is a window whose 63 hard decisions (one per symbol, at the window's symbol grid; windows of one symbol,
independent under noise) lie within e errors of the pattern: p = sum_{i<=e} C(63, i) 2^-63, with the packet's own e
(<= MAX_ERR = 8). k packets: the Poisson form prod (N p_i) / k! (poisson_bound), for a set on at least MIN_CHANNELS = 3
grid channels (a hopper hops: a set on one or two channels, a single packet, do not verify on their own; this keeps a
track that merely overlaps one or two hop channels, a carrier always on beside them, from being verified by the packets
at its edges: on the sweep look a 270 kHz always-on line between two hop channels did, and lent the level to its 102
boxes). N = 1.26e7 windows (a 1 s look, 53 channels): one packet with 0 errors would be worth -11.9, with 8 errors -2.2;
three with 0 errors on three channels -36.4. Identity-linked (bound_linked): a packet whose implied CRC preset is one of
n_known presets confirmed elsewhere in the recording passes, by chance, with p n_known 2^-16 per window.
"""
from __future__ import annotations

import collections
import math

import numpy as np

from ...core import fhss_beacon as fb
from ...core.extent import BURST, STANDARD, Extent
from ...core.types import Event, VerifyResult
from ..base import LOG10_2, Verifier, poisson_bound

WAVEFORM_ID = "ism900_fhss_beacon_a"
VARIANT = "FHSS_FSK_beacon_A"
MIN_CHANNELS = 3                         # packets on this many grid channels before a set verifies on its own
TILE_CHANNELS = 14
TILES = tuple((k, min(k + TILE_CHANNELS - 1, fb.K_HI)) for k in range(fb.K_LO, fb.K_HI + 1, TILE_CHANNELS))
TILE_BW_HZ = 5.4e6                       # 14 x 361.8 kHz + one channel row (240 kHz) of margin
CACHE = True                             # the per-recording memo of tile results (the GPU audit turns it off)
_MEMO: dict = {}


def tile_centre(t: tuple[int, int]) -> float:
    return float(fb.GRID_F0 + 0.5 * (t[0] + t[1]) * fb.GRID_STEP)


def tile_channels(fc: float, fs: float) -> np.ndarray:
    """The grid channels a cut centred at fc (rate fs) searches: the tile centred there, else every channel inside."""
    for t in TILES:
        if abs(tile_centre(t) - fc) < 1e3:
            ks = np.arange(t[0], t[1] + 1)
            f = fb.GRID_F0 + ks * fb.GRID_STEP
            return ks[np.abs(f - fc) + 0.5 * fb.CH_FS <= 0.5 * fs]
    return fb.channels_in(fc, fs)


def tile_centres(source, bw: float = TILE_BW_HZ) -> list[float]:
    """Centres of the tiles whose whole cut lies inside the source."""
    half = 0.5 * source.rate * (1 + 1e-9)
    return [tile_centre(t) for t in TILES if abs(tile_centre(t) - source.fc) + 0.5 * bw <= half]


def packet_list(pk: dict) -> list[dict]:
    """Host dicts, one per packet of the search: channel, time of the first preamble bit (s in the cut), errors, its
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
                 log10_p=p["log10_p"], group=p["preset"], stats={"packet": p},
                 emission=(p["t"] - fb.LEAD_S, p["t"] - fb.LEAD_S + fb.ON_AIR_S, p["f_hz"] - fb.EVENT_HALF_HZ, p["f_hz"] + fb.EVENT_HALF_HZ), **kw)


def _span(fs_c: float) -> int:
    return int(fb.taps(fs_c, fb.RAW_BODY, len(fb.PATTERN))[-1]) + 1 + int(round(fs_c / fb.RATE))


def search_rows_of(X, fs: float, fcs, n_valid) -> list[tuple[list[dict], int, np.ndarray]]:
    """The packets of R band cuts at once: every grid channel of every cut a row of one channel batch (one FFT per cut,
    one IFFT, one search, one transfer per group of cuts of one length), split back per cut: [(packets, windows,
    channel indices)]. A cut's result depends on its own samples only."""
    from ...core.backend import xp_of
    R = len(X)
    out = [([], 0, np.zeros(0, np.int64)) for _ in range(R)]
    by_len: dict = {}
    for b in range(R):
        n = int(n_valid[b])
        if len(tile_channels(float(fcs[b]), fs)) and n >= 1024:
            by_len.setdefault(n, []).append(b)
    for n, ids in by_len.items():
        rows, owner, ks_all, fs_c = [], [], [], None
        for b in ids:
            ks = tile_channels(float(fcs[b]), fs)
            r, fs_c = fb.channel_rows(X[b][:n], fs, float(fcs[b]), fb.GRID_F0 + ks * fb.GRID_STEP)
            rows.append(r)
            owner += [b] * len(ks)
            ks_all += list(ks)
        xp = xp_of(rows[0])
        pk, _ = fb.search_rows(xp.concatenate(rows, axis=0) if len(rows) > 1 else rows[0], fs_c)
        owner, ks_all = np.array(owner), np.array(ks_all)
        per_row = max(rows[0].shape[1] - _span(fs_c), 0)
        for b in ids:
            sel = np.flatnonzero(owner[pk["row"]] == b) if len(pk["row"]) else np.zeros(0, np.int64)
            sub = {k: v[sel] for k, v in pk.items()}
            sub["k"] = ks_all[sub["row"]]
            sub["t"] = sub["pos"] / fs_c
            mine = owner == b
            out[b] = (packet_list(sub), int(per_row * mine.sum()), ks_all[mine])
    return out


def search(y, fs: float, fc: float, n_valid: int | None = None):
    """(packets, windows, channel indices) of one band cut (stage 3 calls this through the module)."""
    n = len(y) if n_valid is None else int(n_valid)
    return search_rows_of([y], fs, [fc], [n])[0]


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


def _memo_key(row) -> tuple | None:
    em = getattr(row, "em", None)
    if not CACHE or em is None:
        return None
    return (id(em.source), em.t0, em.t1, round(float(row.fc), 1), int(row.n_valid or 0))


def _memo_get(key):
    if key is None:
        return None
    hit = _MEMO.get(key)
    if hit is None or hit[0]() is None:
        return None
    return hit[1]


def _memo_put(key, row, r) -> None:
    import weakref
    if key is None:
        return
    try:
        ref = weakref.ref(row.em.source)
    except TypeError:
        return
    if len(_MEMO) > 256:
        for k in [k for k, v in _MEMO.items() if v[0]() is None] or list(_MEMO)[:128]:
            _MEMO.pop(k, None)
    _MEMO[key] = (ref, r)


def _copy(r: VerifyResult) -> VerifyResult:
    import dataclasses
    return dataclasses.replace(r, handoff=dict(r.handoff), measurements=dict(r.measurements),
                               events=None if r.events is None else list(r.events), search=dict(r.search))


class FhssBeaconVerifier(Verifier):
    """Preamble + sync of the unidentified 9.6 kBd ISM 900 beacon on every grid tile inside the source."""

    waveform_id = WAVEFORM_ID
    name = "Unidentified ISM 900 FHSS 2-FSK beacon A (9.6 kBd, 53 channels at 361.816 kHz)"
    bandwidth_hz = TILE_BW_HZ            # one tile of 14 grid channels
    oversample = 1.0
    centre_rule = "box"
    min_snr_db = -math.inf               # the search is the band's, not the box's
    cost = 4.0
    all_channels = True                  # every tile is tried; the tiles that verify are merged
    rows_native = True
    max_rows = 16
    row_bytes_factor = 24.0              # the FFT, the channel rows, two complex128 tone sums and the soft stream
    search_constants = ("min_channels",)
    signature = ("63-bit preamble 1010... + 31-bit sync 1111101101110010101101011101110 at 9595.87 Bd, 2-FSK +-20 kHz, "
                 "on f_k = 900.156 MHz + k x 361.816 kHz, k = 15..67, on at least 3 channels")
    false_alarm = ("every sample of every channel row a window; p = sum_{i<=e} C(63, i) 2^-63 per packet (own e <= 8), "
                   "Poisson form over the N windows, packets on >= 3 channels; identity-linked: p n_known 2^-16")
    sources = ("measured: docs/dev/reports/2026-12-21_wave3b_ism900_hopper.md (protocol unidentified)",)
    evidence_form = "events"
    extent = Extent(STANDARD, 66e3, "measured: 2-FSK, 9.6 kBd, 20 kHz deviation (docs/dev/reports, wave 3B); 99 % of the power",
                    BURST, "unmodulated lead-in, preamble and body as measured, 12.1 to 12.4 ms on the air")
    occupied_hz = 2 * fb.EVENT_HALF_HZ

    def centres(self, em, cand=None):
        return tile_centres(em.source, self.bandwidth_hz)

    def bound_events(self, events, search):
        """The Poisson form over the packets, when they lie on at least MIN_CHANNELS grid channels (the signature is a
        hopper's: a set of packets on one or two channels, a single packet, does not verify on its own; one packet of a
        box verifies or confirms only through the identity confirmed across channels elsewhere, bound_linked).
        Requiring the hop only narrows what verifies, so the bound stays a bound."""
        if not events or len({e.stats.get("packet", {}).get("k") for e in events}) < MIN_CHANNELS:
            return None
        return poisson_bound([e.log10_p for e in events], search.get("n", 1.0))

    def bound_linked(self, events, search, known, n_known):
        """Packets whose implied preset is one of the n_known confirmed elsewhere: a random window passes the pattern
        test with p and then lands on one of n_known presets with n_known 2^-16; the Poisson form over the windows."""
        ps = [p["log10_p"] + math.log10(max(int(n_known), 1)) - fb.CHECK_BITS * LOG10_2 for p in linked_packets(events, known)]
        return poisson_bound(ps, float(search.get("n", 1.0))) if ps else None

    def verify_iq(self, iq, fs, fc):
        pk, n_win, ks = search(iq, fs, fc)
        return self.result_of(pk, n_win, ks, fs, fc)

    def verify_rows(self, X, fs, rows):
        """The batched contract: every row a tile cut; rows already answered for their recording come from the memo, the
        others go through one channel batch (search_rows_of)."""
        out: list = [None] * len(rows)
        todo = []
        for i, row in enumerate(rows):
            hit = _memo_get(_memo_key(row))
            if hit is not None:
                out[i] = _copy(hit)
            else:
                todo.append(i)
        if todo:
            res = search_rows_of([X[i] for i in todo], fs, [rows[i].fc for i in todo],
                                 [int(rows[i].n_valid or len(X[i])) for i in todo])
            for i, (pk, nw, ks) in zip(todo, res):
                out[i] = self.result_of(pk, nw, ks, fs, rows[i].fc)
                _memo_put(_memo_key(rows[i]), rows[i], _copy(out[i]))
        return out

    def row_result(self, x, fs, row):
        """verify_iq on one row, remembered per recording, window and tile (another box asks for the same tile)."""
        key = _memo_key(row)
        hit = _memo_get(key)
        if hit is not None:
            return _copy(hit)
        r = super().row_result(x, fs, row)
        if not r.evidence.startswith("error"):
            _memo_put(key, row, _copy(r))
        return r

    def result_of(self, pk: list[dict], n_win: int, ks, fs: float, fc: float) -> VerifyResult:
        events = [packet_event(p) for p in pk]
        size = {"n": float(max(n_win, 1)), "channels": int(len(ks)), "min_channels": MIN_CHANNELS}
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
                  f"{meas['channels_seen']} of {len(ks)} grid channels; {best_n} of {len(comp)} complete bodies imply one CRC preset"
                  + (f"; log10 Pfa {pfa:.1f} over {n_win:.3g} windows" if pfa is not None else f"; fewer than {MIN_CHANNELS} channels"))
        else:
            ev = f"no preamble + sync on {len(ks)} grid channels ({n_win:.3g} windows)"
        return self.result(pfa, score=float(len(pk)), evidence=ev, measurements=meas,
                           handoff={"fc_hz": fc, "fs_hz": fs, "windows": int(n_win), "grid_channels": [int(k) for k in ks],
                                    "_packets": pk}, events=events, search=size)


VERIFIER = FhssBeaconVerifier()
