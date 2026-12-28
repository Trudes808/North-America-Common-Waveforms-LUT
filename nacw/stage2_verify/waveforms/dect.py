"""DECT (6.0), signature: the 32-bit S-field (16-bit preamble + sync word: RFP 0xAAAAE98A, PP 0x55551675) at
1.152 Mbit/s GFSK, with the bursts on the 10 ms frame / 24-slot grid.

Stage-2 verifier (conventions in nacw/stage2_verify/base.py, reference implementation bluetooth_le.py):

  front_end(iq, fs)   resample to 4.608 MSa/s (4 samples per bit), 1.3 MHz channel filter, bursts (2 us smoothing,
                      >= 60 us so that the 96-bit P00 short bursts count, 5 us gaps bridged), carrier centring,
                      0.9 MHz filter, discriminator, per-burst DC removed (nacw.core.dsp.fsk), NumPy or CuPy
  search(fe)          the RFP and the PP S-field (the PP word is the bit inverse of the RFP word, so the two patterns
                      also cover an inverted receiver) with at most 2 bit errors at every bit phase inside the bursts,
                      hits closer than 96 bits merged (one per packet); per hit the deviation (mean |discriminator|
                      over the 16 sync-word bits)
  VERIFIER            DectVerifier: verified when the S-field hits are too many for chance, strengthened by the hits
                      that fall on the slot grid of the first one (slot = 10 ms / 24 = 416.67 us = 480 bits)
  hit_events(fe, ..)  one core.types.Event per S-field hit (phase 5F): its packet (the burst holding it, from the
                      S-field, at most a double slot), on the burst's carrier, OCCUPIED_HZ wide; stats = sample and
                      errors, so bound_events recomputes the sync bound and the slot grid (relative to the first hit
                      of the set) for any subset

False alarm: only the 16-bit sync word (0xE98A / 0x1675) is counted as evidence: the 16-bit 1010... preamble before
it is what many FSK preambles look like, so a foreign preamble-led burst can supply it. P(>= k hits within e errors)
<= (N 2 ball(16, e) 2^-16)^k / k! with N = 32-bit windows inside bursts x 4 phases (union / Poisson bound, the 2 for
the two patterns), the best of e = 0, 1, 2 (k_e = hits with at most e errors over the 32 bits) times 3 for that
choice. One S-field in an isolated burst therefore does not verify (N 2 2^-16 ~ 0.05 for one P32 burst). Slot timing: for
hits at random times, each other hit lands within +- 2 bits of the slot grid of the first hit with probability
q = 4 bits / 480 bits; m of the k - 1 others on the grid: P <= C(k - 1, m) q^m, multiplied in (the positions of chance
hits are independent of their bit content). The deviation window (100-450 kHz; nominal 288 kHz, limits 202-403 kHz
for most patterns) is an extra test, not counted. Measured: at most 1 raw S-field hit on 50 noise records (32 ms) and
none on the other eleven waveforms' frames at 20 dB; none of the noise hits inside the deviation window.
Sources: ETSI EN 300 175-2 V2.9.1 (1.152 Msym/s GFSK BT 0.5, 288 kHz deviation, S-field RFP / PP patterns, 24 slots
of 480 bits in 10 ms, P32 = 420 bits, P00 = 96 bits, US carriers c = 23..27, Annex F), gr-dect2
lib/packet_receiver_impl.h (RFP sync 0xAAAAE98A).
"""
from __future__ import annotations

import math

import numpy as np

from ...core.backend import on_gpu, to_host, xp_of
from ...core.bits import int_to_bits
from ...core.dsp import fsk_rows as fr
from ...core.dsp.fsk import FskFront, find_sync, fsk_front_end, in_bursts, merge_hits, n_windows, phases_soft
from ...core.events import burst_index, span_event
from ...core.extent import BURST, STANDARD, Extent
from ..base import Verifier, log10_pattern_pfa

WAVEFORM_ID = "dect"

DECT_FS = 4.608e6                  # 4 samples per bit at 1.152 Mbps
DECT_SPS = 4
DECT_BIT_RATE = 1.152e6
DECT_SYNC_RFP = 0xAAAAE98A
DECT_SYNC_PP = 0x55551675
SYNC_BITS = {"RFP": int_to_bits(DECT_SYNC_RFP, 32), "PP": int_to_bits(DECT_SYNC_PP, 32)}
SYNC_MAX_ERR = 2
SYNC_WORD_BITS = 16                # the bits counted in the bound (the sync word after the 1010 preamble)
SLOT_BITS = 480                    # 10 ms / 24 slots at 1.152 Mbit/s
FRAME_BITS = 24 * SLOT_BITS
SLOT_TOL_BITS = 2.0                # a hit within +- 2 bits of the slot grid counts as "on the grid"
DEV_RANGE_HZ = (100e3, 450e3)
DECT_CARRIERS = (1921.536e6, 1923.264e6, 1924.992e6, 1926.72e6, 1928.448e6)
P32_BITS = 420                     # S 32 + A 64 + B 320 + X 4
OCCUPIED_HZ = 1.152e6              # an event's band: the GFSK main lobe, about the bit rate (carriers 1.728 MHz apart)
MAX_PACKET_BITS = 2 * SLOT_BITS    # a double-slot packet at most


def front_end(iq, fs: float) -> FskFront:
    """4.608 MSa/s, 1.3 MHz filter, bursts (2 us smoothing, >= 60 us, 5 us gaps), centring, 0.9 MHz filter, discriminator."""
    return fsk_front_end(iq, fs, DECT_FS, pre_cut=1.3e6, smooth_s=2e-6, min_len_s=60e-6, gap_s=5e-6, post_cut=0.9e6)


FRONT = dict(fs_out=DECT_FS, pre_cut=1.3e6, smooth_s=2e-6, min_len_s=60e-6, gap_s=5e-6, post_cut=0.9e6)      # front_end's


def search_rows(b: "fr.FskRows") -> list[tuple[list[dict], int]]:
    """search of every row of a device front end (nacw.core.dsp.fsk_rows.front_end_rows(X, nv, fs, **FRONT)): both S-fields
    in one hit table, one gather of every hit's deviation and carrier samples. Each row's result is search's; a hit also
    carries the mean discriminator over its S-field (`_res_hz`, what hit_offsets_hz reads)."""
    s = b.memo["soft"] = fr.soft_rows(b.f, b.n, DECT_SPS)
    tab = fr.sync_hits(s, [s.plane("pos")], np.stack(list(SYNC_BITS.values())), SYNC_MAX_ERR)
    out = []
    for i in range(b.B):
        t = tab.of(i)
        sample = t.sym * DECT_SPS + t.phase
        k = in_bursts(sample, 32 * DECT_SPS, b.bt.start[i], b.bt.end[i])
        hits = []
        for j, kind in enumerate(SYNC_BITS):
            q = k & (t.pat == j)
            hits += [dict(h, kind=kind) for h in merge_hits(t.phase[q], sample[q], t.sym[q], t.err[q], 96 * DECT_SPS)]
        out.append((_one_per_packet(hits), n_windows(b.bt.start[i], b.bt.end[i], DECT_SPS, DECT_SPS, 32)))
    flat = [(i, h) for i, (hs, _) in enumerate(out) for h in hs]
    if flat:
        row = [i for i, _ in flat]
        dev, res = fr.fetch(s.windows(row, [h["phase"] for _, h in flat], [h["sym"] + 16 for _, h in flat], 16),
                            fr.take_samples(b.f, row, [h["sample"] for _, h in flat], b.n, 32 * DECT_SPS))
        for (_, h), d, r in zip(flat, np.abs(dev).mean(axis=1), res.astype(np.float64).mean(axis=1)):
            h["dev_hz"], h["_res_hz"] = float(d), float(r)
    return out


def _one_per_packet(hits: list[dict]) -> list[dict]:
    """The hits of both patterns in time order, one per packet: an RFP and a PP hit of one burst cannot both be real."""
    hits.sort(key=lambda h: (h["sample"], h["n_err"]))
    merged: list[dict] = []
    for h in hits:
        if merged and h["sample"] - merged[-1]["sample"] < 96 * DECT_SPS:
            if h["n_err"] < merged[-1]["n_err"]:
                merged[-1] = h
            continue
        merged.append(h)
    return merged


def search(fe: FskFront) -> tuple[list[dict], int]:
    """S-field hits (RFP / PP) inside the bursts, one per packet, with their deviation. Returns (hits, windows)."""
    soft = phases_soft(fe.f, DECT_SPS)
    hard = soft > 0
    hits = []
    for kind, pat in SYNC_BITS.items():
        for h in find_sync(hard, pat, SYNC_MAX_ERR, DECT_SPS, fe.start, fe.end, min_sep_sym=96):
            h["kind"] = kind
            hits.append(h)
    merged = _one_per_packet(hits)
    if merged:
        xp = xp_of(soft)
        ph = xp.asarray(np.array([h["phase"] for h in merged]))
        sy = xp.asarray(np.array([h["sym"] for h in merged]))
        idx = sy[:, None] + xp.arange(16, 32)[None, :]
        vals = to_host(xp.abs(soft[ph[:, None], xp.minimum(idx, soft.shape[1] - 1)]).mean(axis=1))
        for h, v in zip(merged, vals):
            h["dev_hz"] = float(v)
    return merged, n_windows(fe.start, fe.end, DECT_SPS, DECT_SPS, 32)


def slot_timing(hits: list[dict]) -> dict:
    """Slot-grid coincidences relative to the first hit: per hit its offset from the grid (bits) and slot index
    (0..23 within the frame of the first hit); m = hits within SLOT_TOL_BITS of the grid; log10 C(k - 1, m) q^m."""
    if len(hits) < 2:
        return {"on_grid": 0, "log10_p": 0.0, "slots": [], "residual_bits": []}
    t0 = hits[0]["sample"] / DECT_SPS
    res, slots = [], []
    for h in hits[1:]:
        d = h["sample"] / DECT_SPS - t0
        k = round(d / SLOT_BITS)
        res.append(d - k * SLOT_BITS)
        slots.append(int(k % 24))
    m = sum(1 for r in res if abs(r) <= SLOT_TOL_BITS)
    q = 2 * SLOT_TOL_BITS / SLOT_BITS
    n = len(res)
    lp = (math.lgamma(n + 1) - math.lgamma(m + 1) - math.lgamma(n - m + 1)) / math.log(10) + m * math.log10(q) if m else 0.0
    frames = [abs(r) <= SLOT_TOL_BITS and s == 0 for r, s in zip(res, slots)]
    return {"on_grid": m, "log10_p": min(0.0, lp), "slots": slots[:24], "residual_bits": [round(r, 2) for r in res[:24]],
            "frame_repeats": int(sum(frames))}


def sync_log10_pfa(hits: list[dict], n_win: int) -> tuple[float, int]:
    """Best union / Poisson bound over e = 0..SYNC_MAX_ERR on the 16-bit sync word, x (SYNC_MAX_ERR + 1) for the
    choice: (log10 bound, e used), (0.0, -1) without hits."""
    best, tier = 0.0, -1
    for e in range(SYNC_MAX_ERR + 1):
        k = sum(1 for h in hits if h["n_err"] <= e)
        if k:
            pf = log10_pattern_pfa(SYNC_WORD_BITS, e, max(n_win, 1), k, 2)
            if pf < best:
                best, tier = pf, e
    return (min(0.0, best + math.log10(SYNC_MAX_ERR + 1)), tier) if tier >= 0 else (0.0, -1)


def hit_span(fe: FskFront, h: dict) -> tuple[int, int]:
    """[a, b) samples at fe.fs of the packet of hit h: from its S-field to the end of the burst holding it (at most
    MAX_PACKET_BITS; a P32 packet when it lies in no burst), clipped to the record."""
    a = int(h["sample"])
    i = burst_index(fe.start, fe.end, a)
    b = int(fe.end[i]) if i >= 0 else a + P32_BITS * DECT_SPS
    return a, max(min(b, a + MAX_PACKET_BITS * DECT_SPS, int(fe.n)), a + 1)


def hit_offsets_hz(fe: FskFront, hits: list[dict]) -> list[float]:
    """Each hit's carrier relative to the cut's centre: front-end offset + its burst's DC (the burst median) + the mean
    discriminator over its 32 S-field bits, which are balanced (16 preamble bits 1010..., sync word 8 ones / 8 zeros),
    so their mean is the carrier where the median of unbalanced data is not."""
    if not hits:
        return []
    if all("_res_hz" in h for h in hits):                # read with the search of a device batch (search_rows)
        res = [h["_res_hz"] for h in hits]
    else:
        xp = xp_of(fe.f)
        idx = xp.asarray(np.array([int(h["sample"]) for h in hits], dtype=np.int64))[:, None] + xp.arange(32 * DECT_SPS)[None, :]
        res = to_host(fe.f[xp.clip(idx, 0, fe.n - 1)].astype(xp.float64).mean(axis=1))
    out = []
    for h, r in zip(hits, res):
        i = burst_index(fe.start, fe.end, int(h["sample"]))
        out.append(float(fe.f_off) + (float(fe.dc[i]) if 0 <= i < len(fe.dc) else 0.0) + float(r))
    return out


def hit_events(fe: FskFront, hits: list[dict], fc: float, kind: str = "packet", bits: float = 0.0,
               identities: list[dict] | None = None) -> list:
    """One Event per hit: its packet (hit_span), its carrier (hit_offsets_hz), OCCUPIED_HZ wide; stats = sample,
    errors, RFP / PP."""
    out = []
    for j, (h, f_off) in enumerate(zip(hits, hit_offsets_hz(fe, hits))):
        a, b = hit_span(fe, h)
        out.append(span_event(a / fe.fs, b / fe.fs, fc + f_off, OCCUPIED_HZ, kind, bits=bits,
                              identity=dict(identities[j]) if identities else {},
                              stats={"sample": a, "n_err": int(h["n_err"]), "kind": h.get("kind", "")}))
    return out


def bound_of(hs: list[dict], n_win: int) -> float | None:
    """sync_log10_pfa + slot_timing over these hits (sorted by sample: the grid is the first one's), N of the whole
    search; None for no hit."""
    if not hs:
        return None
    pfa_sync, _ = sync_log10_pfa(hs, n_win)
    return pfa_sync + slot_timing(hs)["log10_p"]


class DectVerifier(fr.DeviceRows, Verifier):
    """DECT S-field (RFP / PP) on the five US carriers, with slot-grid timing."""

    waveform_id = WAVEFORM_ID
    name = "DECT 6.0"
    bandwidth_hz = 1.728e6
    oversample = 2.0
    centre_rule = "set:1921.536e6,1923.264e6,1924.992e6,1926.72e6,1928.448e6:0.9e6"      # DECT_CARRIERS, +- 0.9 MHz
    min_snr_db = 0.0
    signature = ("32-bit S-field RFP 0xAAAAE98A / PP 0x55551675 (<= 2 errors, every bit phase) at 1.152 Mbit/s GFSK, "
                 "deviation 100-450 kHz, bursts on the 10 ms / 24-slot grid (480 bits)")
    false_alarm = ("union / Poisson bound (N 2 ball(16, e) 2^-16)^k / k! on the 16-bit sync word only (the 1010 preamble is "
                   "not counted), best e of 0-2 (x3), N = 32-bit windows inside bursts x 4 phases, times the slot-grid "
                   "coincidences C(k-1, m) (4/480)^m of the other hits relative to the first; measured: <= 1 raw hit on 50 noise "
                   "records, 0 on the other waveforms at 20 dB, none in the deviation window")
    sources = ("ETSI EN 300 175-2 V2.9.1", "gr-dect2 lib/packet_receiver_impl.h")

    evidence_form = "events"            # one event per S-field (its packet, its carrier); stats for both bounds
    extent = Extent(STANDARD, 1.2e6, "GFSK at 1.152 Mbit/s, BT 0.5 (ETSI EN 300 175-2): 99 % of the power",
                    BURST, "S-field to the end of the packet type (EN 300 175-3)")

    def bound_events(self, events, search):
        """bound_of over these S-fields with the windows of the whole search (search["n"])."""
        hs = sorted((dict(e.stats) for e in events), key=lambda h: h["sample"])
        return bound_of(hs, int(search.get("n", 1)))

    row_bytes_factor = 4.0           # measured: device memory a call holds per byte of its rows

    def rows_on_device(self, X, nv, fs, rows):
        b = fr.front_end_rows(X, nv, fs, **FRONT)
        out = [self._result(b.row(i), *f, rows[i].fc) for i, f in enumerate(search_rows(b))]
        for i, r in enumerate(out):
            r.handoff.update(_batch=b, _row=i)
        return out

    def verify_iq(self, iq, fs, fc):
        if on_gpu(iq):
            return self.one_row(iq, fs, fc)
        fe = front_end(iq, fs)
        return self._result(fe, *search(fe), fc)

    def _result(self, fe, hits, n_win, fc):
        good = [h for h in hits if DEV_RANGE_HZ[0] <= h.get("dev_hz", 0.0) <= DEV_RANGE_HZ[1]]
        k = len(good)
        pfa_sync, e = sync_log10_pfa(good, n_win)
        tim = slot_timing(good)
        events = hit_events(fe, good, fc)
        size = {"n": int(n_win)}
        pfa = self.bound_events(events, size) if k else None          # = pfa_sync + tim["log10_p"]
        dev = float(np.median([h["dev_hz"] for h in good])) if good else None
        kinds = {}
        for h in good:
            kinds[h["kind"]] = kinds.get(h["kind"], 0) + 1
        meas = {"carrier_offset_hz": round(fe.f_off), "bursts": int(len(fe.start)), "sync_hits": len(hits), "packets": k,
                "kinds": kinds, "windows": n_win, "deviation_hz": (round(dev) if dev else None), "bit_rate_hz": DECT_BIT_RATE,
                "sync_errors": [h["n_err"] for h in good[:12]], "on_slot_grid": tim["on_grid"],
                "frame_repeats": tim.get("frame_repeats", 0), "slots": tim["slots"][:12],
                "slot_residual_bits": tim["residual_bits"][:12], "log10_pfa_sync": round(pfa_sync, 2),
                "log10_pfa_timing": round(tim["log10_p"], 2)}
        ev = (f"{k} S-fields ({', '.join(f'{a} x{b}' for a, b in sorted(kinds.items()))}, <= {e} errors) in {n_win} windows, "
              f"{tim['on_grid']} of the others on the 416.7 us slot grid, deviation {meas['deviation_hz']} Hz, "
              f"log10 Pfa {pfa:.1f}") if k else f"no S-field in {len(fe.start)} bursts"
        return self.result(pfa, score=float(k), evidence=ev, measurements=meas,
                           handoff={"hits": good, "_front_end": fe}, events=events, search=size)


VERIFIER = DectVerifier()
