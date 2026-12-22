"""UAT 978 MHz, signature: the 36-bit ADS-B sync 0xEACDDA4E2 or its complement, the ground-uplink sync 0x153225B1D, in
binary CPFSK at 1.041667 Mbit/s (+-312.5 kHz), with the bit rate, the deviation and the burst framing that go with it.

Stage-2 verifier (see nacw/stage2_verify/base.py for the conventions):

  front_end(iq, fs)   resample to 4.1667 MSps (4 samples per bit), 1.1 MHz channel filter, bursts (2 us smoothing,
                      >= 150 us, 10 us gaps bridged), 0.65 MHz filter, discriminator, per-burst DC by two-level means,
                      whole-bit means at the 4 sampling phases (the batched primitives of nacw.core.dsp); the DC is
                      measured again on each sync (below)
  search(fe)          both 36-bit patterns (<= SYNC_MAX_ERR errors) at every bit phase inside the bursts; one hit
                      per transmission; for every hit, on its own samples: the DC and deviation from the 20 one-bits
                      and 16 zero-bits of the sync, the bit rate (the rate whose bit grid best fits the zero crossings
                      of the burst after the sync, scanned over +-4 %) and the framing (sync at the burst start, burst
                      length 276 / 420 / 4452 bits)
  VERIFIER            Uat978Verifier; its handoff carries every hit, the front end and the windows searched (the
                      stage-3 joint form's N, path A's; HIT_LOG10_P is path A's per-window term)

A sync occurrence counts only when it is CONSISTENT: deviation inside DEV_RANGE_HZ and the measured bit rate within
RATE_TOL of 1.041667 Mbit/s with a crossing coherence >= COH_MIN (crossings off the bit grid give ~1 / sqrt(number),
below 0.1 here). One consistent occurrence is never enough on its own (the Inmarsat Std-C unique word
0x07EACDDA4E2F28C2 contains the ADS-B sync; any long bit stream can hold it):

  path A   >= 2 consistent hits: bound over every window searched, N = windows inside the (padded) bursts x 4 phases,
           4 patterns (two sync words x two polarities): P <= (4 N p(36, SYNC_MAX_ERR))^k / k!
  path B   >= 1 consistent hit that is also FRAMED (<= FRAMED_MAX_ERR errors, sync within FRAME_START_TOL bits of a
           burst start, burst length within FRAME_LEN_TOL bits of a UAT frame): the windows are only those at the
           burst starts, N_f = bursts x (2 FRAME_START_TOL + 1) x 4 phases: P <= (4 N_f p(36, FRAMED_MAX_ERR))^k / k!
  log10 Pfa = min(A, B) + log10 2 (either path may decide). The deviation, rate and length tests are extra, not counted.
Events (phase 5F): one per consistent sync (the only hits the bound counts): its frame (the frame class its burst
length names, else the detected burst holding it, at most an uplink frame), on its own carrier (the burst's DC + the
DC measured on the sync), OCCUPIED_HZ wide; stats = framed / errors, so bound_events = `bound` over any subset (path
A needs two of its syncs, path B one framed sync) with the windows and bursts of the whole search.

Measured: on noise (75 seeds x 50 ms) 1 sync hit in all, none consistent; on the other eleven waveforms' frames at
20 dB on 978 MHz (3 cases each) no sync hit at all; UAT frames sent at 1.0 Mbit/s (BLE's rate) fail the bit-rate test
(tests/test_wf_uat_978.py).
Sources: mutability/dump978 (uat.h, dump978.c: sync words, 36 bits MSB first, dphi > 0 = 1, frame lengths
240 / 384 / 4416 bits after the sync, 2.083334 MSps); RTCA DO-282B via dump978; the rate (1.041667 Mbit/s) and
deviation (+-312.5 kHz, h = 0.6; catalog: unverified) agree with the legacy decoder and synthetic scenes; the
deviation window here is wide (150-480 kHz) so the unverified value only sets a plausibility range.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from ...core.backend import to_host, xp_of
from ...core.bits import int_to_bits
from ...core.dsp.bursts import find_segments
from ...core.dsp.fm import inst_freq
from ...core.dsp.filters import moving_sum
from ...core.dsp.fsk import FskFront, find_sync, lowpass, n_windows
from ...core.dsp.resample import resample_to
from ...core.dsp.segments import run_labels, segment_median, segment_sum
from ...core.events import burst_index, span_event
from ..base import LOG10_2, Verifier, log10_pattern_p, log10_pattern_pfa

WAVEFORM_ID = "uat_978"

UAT_RATE = 1041666.67
UAT_FS = 4 * UAT_RATE
UAT_SPS = 4
UAT_SYNC_ADSB = 0xEACDDA4E2
UAT_SYNC_UPLINK = 0x153225B1D                  # = UAT_SYNC_ADSB ^ 0xFFFFFFFFF
SYNC_LEN = 36
SYNC_ADSB_BITS = int_to_bits(UAT_SYNC_ADSB, SYNC_LEN)
SYNC_UPLINK_BITS = int_to_bits(UAT_SYNC_UPLINK, SYNC_LEN)
SYNC_MAX_ERR = 3
FRAMED_MAX_ERR = 2
N_PATTERNS = 4                                  # two sync words x two polarities (complements coincide: conservative)
BASIC_BITS, LONG_BITS, UPLINK_BITS = 240, 384, 4416      # after the sync (dump978 uat.h)
FRAME_BITS = {"basic": SYNC_LEN + BASIC_BITS, "long": SYNC_LEN + LONG_BITS, "uplink": SYNC_LEN + UPLINK_BITS}
DEV_NOMINAL_HZ = 312.5e3
DEV_RANGE_HZ = (150e3, 480e3)
RATE_SCAN = 0.04                                # +-4 % bit-rate scan
RATE_STEP = 0.0005
RATE_TOL = 0.004                                # measured rate within 0.4 % of 1.041667 Mbit/s
COH_MIN = 0.3
POST_CUT_HZ = 0.65e6                            # discriminator filter (0.8 MHz in the legacy decoder: 3x the bit errors at 7 dB)
RATE_MAX_BITS = 640                             # bits of the burst used for the rate measurement
HEAD_BITS = 52                                  # the DC of a burst comes from its first 52 bits (sync: 20 ones, 16 zeros)
BURST_PAD_BITS = 16                             # search this far outside the detected bursts
FRAME_START_TOL = 6                             # bits between the burst start and the sync
FRAME_LEN_TOL = 10                              # bits between the burst length and a UAT frame length
MIN_SEP_SYM = 200                               # one hit per transmission
OCCUPIED_HZ = 1.3e6                             # an event's band: the UAT receive channel (bandwidth_hz)
# a hit's own per-window term in path A: 4 patterns x ball(36, SYNC_MAX_ERR) / 2^36 (21.1 bits); the stage-3 joint form's p
HIT_LOG10_P = log10_pattern_p(SYNC_LEN, SYNC_MAX_ERR) + math.log10(N_PATTERNS)


@dataclass
class UatFront(FskFront):
    det_start: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))   # bursts as detected
    det_end: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))     # (start / end: padded)


def front_end(iq, fs: float) -> UatFront:
    """4.1667 MSps, 1.1 MHz channel filter, bursts (2 us smoothing, >= 150 us, 10 us gaps bridged), 0.65 MHz filter,
    discriminator, per-burst DC removed: the two-level means of the burst's head (padding + sync + first data bits),
    not the PSD centroid nor the median nor the whole burst (UAT frames carry long runs of zero bits, which pull those
    towards the -312.5 kHz level; an uplink with little application data is ~95 % zeros). The search bursts `start / end` are the
    detected ones padded by BURST_PAD_BITS on both sides (at low SNR the detector starts after the sync); `f_off` is
    the median per-burst DC."""
    xp = xp_of(iq)
    yr, fsr = resample_to(iq, fs, UAT_FS, method="poly")
    yr = lowpass(yr, fsr, 1.1e6)
    st, en, cnt = find_segments(yr, fsr, 2e-6, 150e-6, margin_db=8.0, gap_s=10e-6)
    yr = lowpass(yr, fsr, POST_CUT_HZ)
    n = int(yr.shape[-1])
    k = int(to_host(cnt))
    det_s = to_host(st)[:k].astype(np.int64)
    det_e = to_host(en)[:k].astype(np.int64)
    whole = k == 1 and det_s[0] == 0 and det_e[0] == n
    start, end = _pad(det_s, det_e, BURST_PAD_BITS * UAT_SPS, n)
    k = len(start)
    f = inst_freq(yr, fsr, same_length=True)
    dcv = np.zeros(k)
    if k:
        row = xp.zeros(k, dtype=xp.int64)
        s_x, e_x = xp.asarray(start), xp.asarray(end)
        lab = run_labels(row, s_x, e_x, (1, n), xp)
        if whole:
            dc = two_level_dc(f, lab, row, s_x, e_x)
        else:                                          # DC of each burst from its head (sync + first data bits)
            hs = np.maximum(det_s - BURST_PAD_BITS * UAT_SPS, 0)
            he = np.minimum(det_s + HEAD_BITS * UAT_SPS, det_e)
            hrow = xp.zeros(len(hs), dtype=xp.int64)
            hs_x, he_x = xp.asarray(hs), xp.asarray(he)
            head_dc = two_level_dc(f, run_labels(hrow, hs_x, he_x, (1, n), xp), hrow, hs_x, he_x)
            dc = head_dc[xp.asarray(np.minimum(np.searchsorted(det_s, start), len(det_s) - 1))]
        f = xp.where(lab >= 0, f - dc[xp.maximum(lab, 0)], 0).astype(xp.float32)
        dcv = to_host(dc).astype(np.float64)
    f_off = float(np.median(dcv)) if k else 0.0
    return UatFront(yr, fsr, f, start, end, f_off, dcv, whole, det_s, det_e)


def _pad(start: np.ndarray, end: np.ndarray, pad: int, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Bursts widened by `pad` samples on both sides (clipped to the record), overlaps merged (host)."""
    if len(start) == 0:
        return start, end
    s = np.maximum(start - pad, 0)
    e = np.minimum(end + pad, n)
    out_s, out_e = [int(s[0])], [int(e[0])]
    for a, b in zip(s[1:], e[1:]):
        if a <= out_e[-1]:
            out_e[-1] = max(out_e[-1], int(b))
        else:
            out_s.append(int(a))
            out_e.append(int(b))
    return np.array(out_s, dtype=np.int64), np.array(out_e, dtype=np.int64)


def two_level_dc(f, lab, row, s_x, e_x, iters: int = 4):
    """Per-segment midpoint of the two FSK levels: start at the segment median, then `iters` rounds of
    (mean above + mean below) / 2 (two-means), on the backend."""
    xp = xp_of(f)
    m = segment_median(f[None, :], row, s_x, e_x).astype(xp.float64)
    inside = lab >= 0
    li = xp.maximum(lab, 0)
    f64 = f.astype(xp.float64)
    for _ in range(iters):
        up = inside & (f64 > m[li])
        lo = inside & ~up
        su = segment_sum(xp.where(up, f64, 0.0)[None, :], row, s_x, e_x)
        nu = segment_sum(up.astype(xp.float64)[None, :], row, s_x, e_x)
        sl = segment_sum(xp.where(lo, f64, 0.0)[None, :], row, s_x, e_x)
        nl = segment_sum(lo.astype(xp.float64)[None, :], row, s_x, e_x)
        m = xp.where((nu > 0) & (nl > 0), 0.5 * (su / xp.maximum(nu, 1) + sl / xp.maximum(nl, 1)), m)
    return m.astype(xp.float32)


def _rate_fit(x: np.ndarray, n: int) -> tuple[float, float, float]:
    """Bit-rate fit on one discriminator slice (host, DC removed, n valid samples at UAT_FS): zero crossings
    (interpolated) against the bit grids of rates nominal x (1 +- RATE_SCAN). Returns (rate factor of the best grid,
    its coherence |mean exp(2 pi i t / T)|, coherence at the nominal rate)."""
    x = x[:n]
    s = np.signbit(x)
    j = np.flatnonzero(s[1:] != s[:-1])
    if len(j) < 8:
        return 1.0, 0.0, 0.0
    t = j + x[j] / (x[j] - x[j + 1] + 1e-30)
    rho = np.arange(1.0 - RATE_SCAN, 1.0 + RATE_SCAN + 0.5 * RATE_STEP, RATE_STEP)
    ph = (2 * np.pi / UAT_SPS) * np.outer(rho, t)
    coh = np.abs(np.exp(1j * ph).mean(axis=1))
    i = int(np.argmax(coh))
    nom = int(np.argmin(np.abs(rho - 1.0)))
    return float(rho[i]), float(coh[i]), float(coh[nom])


def bit_soft(f):
    """Whole-bit means of the discriminator at the 4 sampling phases: (4, n_sym), soft[p, k] = mean f[p + 4k : p + 4k + 4]
    (integrate and dump over the full bit: half the bit errors of the middle-half means at low SNR)."""
    xp = xp_of(f)
    n = int(f.shape[-1])
    n_sym = max((n - UAT_SPS) // UAT_SPS, 0)
    ms = moving_sum(f[None, :], UAT_SPS)[0] / UAT_SPS
    idx = xp.arange(UAT_SPS)[:, None] + UAT_SPS * xp.arange(n_sym)[None, :]
    return ms[idx].astype(xp.float32)


def search(fe: UatFront) -> tuple[list[dict], int]:
    """Sync hits of both patterns inside the bursts, one per transmission, each measured (DC, deviation, bit rate,
    framing). Returns (hits, windows searched per pattern)."""
    soft = bit_soft(fe.f)
    bits = soft > 0
    hits = []
    for kind, pat in (("adsb", SYNC_ADSB_BITS), ("uplink", SYNC_UPLINK_BITS)):
        for h in find_sync(bits, pat, SYNC_MAX_ERR, UAT_SPS, fe.start, fe.end, min_sep_sym=MIN_SEP_SYM):
            h["pattern"] = kind
            hits.append(h)
    hits.sort(key=lambda h: (h["sample"], h["n_err"]))
    merged: list[dict] = []
    for h in hits:                                   # the two patterns never both match one window; keep the better
        if merged and h["sample"] - merged[-1]["sample"] < MIN_SEP_SYM * UAT_SPS:
            if h["n_err"] < merged[-1]["n_err"]:
                merged[-1] = h
            continue
        merged.append(h)
    hits = merged
    n_win = search_windows(fe)
    if hits:
        _measure(fe, soft, hits)
    return hits, n_win


def search_windows(fe: UatFront) -> int:
    """The windows `search` tests on this front end: 36-bit windows inside the (padded) bursts x 4 bit phases."""
    return n_windows(fe.start, fe.end, UAT_SPS, UAT_SPS, SYNC_LEN)


def _measure(fe: UatFront, soft, hits: list[dict]) -> None:
    """DC, deviation (sync bits), bit rate (zero crossings) and framing of every hit; one gather, one transfer."""
    xp = xp_of(soft)
    n_sym = soft.shape[1]
    ph = xp.asarray(np.array([h["phase"] for h in hits], dtype=np.int64))
    sy = xp.asarray(np.array([h["sym"] for h in hits], dtype=np.int64))
    sv = to_host(soft[ph[:, None], xp.minimum(sy[:, None] + xp.arange(SYNC_LEN)[None, :], n_sym - 1)]).astype(np.float64)
    n = fe.n
    W = RATE_MAX_BITS * UAT_SPS
    i0 = np.array([h["sample"] for h in hits], dtype=np.int64)
    ds, de = fe.det_start, fe.det_end                 # framing against the bursts as detected
    pad = BURST_PAD_BITS * UAT_SPS
    bi = np.clip(np.searchsorted(ds, i0 + pad, side="right") - 1, 0, max(len(ds) - 1, 0))
    b_start = ds[bi] if len(ds) else np.zeros(len(hits), dtype=np.int64)
    b_end = de[bi] if len(de) else np.full(len(hits), n, dtype=np.int64)
    idx = xp.asarray(i0)[:, None] + xp.arange(W)[None, :]
    fx = to_host(fe.f[xp.minimum(idx, n - 1)]).astype(np.float64)
    for r, h in enumerate(hits):
        pat = SYNC_ADSB_BITS if h["pattern"] == "adsb" else SYNC_UPLINK_BITS
        one, zero = sv[r][pat == 1], sv[r][pat == 0]
        dc = 0.5 * (one.mean() + zero.mean())
        dev = 0.5 * (one.mean() - zero.mean())
        n_valid = int(max(0, min(W, b_end[r] - i0[r], n - i0[r])))
        rho, coh, coh_nom = _rate_fit(fx[r] - dc, n_valid)
        burst_bits = (b_end[r] - i0[r]) / UAT_SPS
        start_err = (i0[r] - b_start[r]) / UAT_SPS
        cls, len_err = min(((k, abs(burst_bits - v)) for k, v in FRAME_BITS.items()), key=lambda kv: kv[1])
        whole = bool(fe.whole) or len(fe.start) == 0
        h.update({"dc_hz": round(float(dc), 1), "dev_hz": round(float(dev), 1), "rate_hz": round(rho * UAT_RATE, 1),
                  "coherence": round(coh, 3), "coherence_nominal": round(coh_nom, 3), "burst_bits": round(float(burst_bits), 1),
                  "start_err_bits": round(float(start_err), 1), "frame_class": cls if len_err <= FRAME_LEN_TOL else ""})
        h["consistent"] = bool(DEV_RANGE_HZ[0] <= dev <= DEV_RANGE_HZ[1] and abs(rho - 1.0) <= RATE_TOL and coh >= COH_MIN)
        h["framed"] = bool(h["consistent"] and not whole and h["n_err"] <= FRAMED_MAX_ERR
                           and abs(start_err) <= FRAME_START_TOL and len_err <= FRAME_LEN_TOL)


def bound(hits: list[dict], n_win: int, n_bursts: int) -> tuple[float | None, str]:
    """log10 Pfa of the consistent hits (path A: >= 2 anywhere; path B: >= 1 framed), the better path + log10 2."""
    k = sum(h["consistent"] for h in hits)
    kf = sum(h["framed"] for h in hits)
    paths = []
    if k >= 2:
        paths.append((log10_pattern_pfa(SYNC_LEN, SYNC_MAX_ERR, max(n_win, 1), k, N_PATTERNS), f"{k} consistent syncs"))
    if kf >= 1:
        n_f = max(n_bursts, 1) * (2 * FRAME_START_TOL + 1) * UAT_SPS
        paths.append((log10_pattern_pfa(SYNC_LEN, FRAMED_MAX_ERR, n_f, kf, N_PATTERNS), f"{kf} framed syncs"))
    if not paths:
        return None, ""
    p, why = min(paths)
    return p + LOG10_2, why


def frame_span(fe: UatFront, h: dict, n_bits: int | None = None) -> tuple[int, int]:
    """[a, b) samples at fe.fs of hit h's frame from its sync: n_bits (sync included) when given, else the length of
    its frame class, else to the end of the detected burst holding it (at most an uplink frame; a long ADS-B frame
    when it lies in none), clipped to the record."""
    a = int(h["sample"])
    if n_bits is None and h.get("frame_class"):
        n_bits = FRAME_BITS[h["frame_class"]]
    if n_bits is not None:
        b = a + int(n_bits) * UAT_SPS
    else:
        i = burst_index(fe.det_start, fe.det_end, a + BURST_PAD_BITS * UAT_SPS)
        b = int(fe.det_end[i]) if i >= 0 else a + FRAME_BITS["long"] * UAT_SPS
        b = min(b, a + FRAME_BITS["uplink"] * UAT_SPS)
    a = min(max(a, 0), int(fe.n))
    return a, max(min(b, int(fe.n)), a + 1)


def hit_offset_hz(fe: UatFront, h: dict) -> float:
    """A hit's carrier relative to the cut's centre: the DC removed from its (padded) burst + the DC of its sync."""
    i = burst_index(fe.start, fe.end, int(h["sample"]))
    return (float(fe.dc[i]) if 0 <= i < len(fe.dc) else float(fe.f_off)) + float(h.get("dc_hz", 0.0))


def hit_events(fe: UatFront, hits: list[dict], fc: float, kind: str = "frame", bits: list[float] | None = None,
               n_bits: list[int] | None = None) -> list:
    """One Event per hit: its frame (frame_span), its carrier, OCCUPIED_HZ wide; stats = what `bound` reads."""
    out = []
    for j, h in enumerate(hits):
        a, b = frame_span(fe, h, n_bits[j] if n_bits is not None else None)
        out.append(span_event(a / fe.fs, b / fe.fs, fc + hit_offset_hz(fe, h), OCCUPIED_HZ, kind,
                              bits=float(bits[j]) if bits is not None else 0.0,
                              stats={"consistent": bool(h.get("consistent")), "framed": bool(h.get("framed")),
                                     "n_err": int(h["n_err"]), "pattern": h.get("pattern", "")}))
    return out


class Uat978Verifier(Verifier):
    """UAT ADS-B and ground-uplink sync words with the bit rate, deviation and framing of UAT."""

    waveform_id = WAVEFORM_ID
    name = "UAT 978 MHz"
    bandwidth_hz = 1.3e6
    oversample = 2.0
    centre_rule = "fixed:978e6"
    min_snr_db = 6.0
    signature = (f"36-bit sync 0xEACDDA4E2 (ADS-B) / 0x153225B1D (ground uplink), <= {SYNC_MAX_ERR} errors, either "
                 "polarity, in CPFSK with deviation 150-480 kHz (nominal 312.5) and a measured bit rate within 0.4 % of "
                 "1.041667 Mbit/s; >= 2 such syncs, or one at the start of a burst of UAT frame length (276 / 420 / 4452 bits)")
    false_alarm = ("union bound, 4 patterns (2 words x 2 polarities) x 4 bit phases: path A P(>= k consistent syncs) <= "
                   "(4 N 7807 / 2^36)^k / k!, N = 36-bit windows inside bursts, k >= 2; path B (framed) P <= "
                   "(4 N_f 667 / 2^36)^k / k!, N_f = bursts x 13 positions x 4 phases; min of the two + log10 2. Rate, "
                   "deviation and burst-length tests are extra (not counted). Measured: noise 75 seeds 1 hit, 0 "
                   "consistent; the other 11 waveforms at 20 dB: no hit")
    sources = ("mutability/dump978 uat.h, dump978.c", "RTCA DO-282B (through dump978)")

    evidence_form = "events"            # one event per consistent sync (its frame, its carrier); stats for both paths

    def bound_events(self, events, search):
        """`bound` (path A: >= 2 consistent syncs anywhere; path B: >= 1 framed) over these syncs, with the windows and
        the detected bursts of the whole search (search["n"], search["n_bursts"]); None when neither path holds."""
        return bound([dict(e.stats) for e in events], int(search.get("n", 1)), int(search.get("n_bursts", 0)))[0]

    def verify_iq(self, iq, fs, fc):
        fe = front_end(iq, fs)
        hits, n_win = search(fe)
        _, why = bound(hits, n_win, len(fe.det_start))
        cons = [h for h in hits if h["consistent"]]
        events = hit_events(fe, cons, fc, kind="sync")
        size = {"n": int(n_win), "n_bursts": int(len(fe.det_start))}
        pfa = self.bound_events(events, size)           # = bound(hits, ...): only consistent hits count in it
        kinds: dict[str, int] = {}
        for h in cons:
            key = h["frame_class"] or h["pattern"]
            kinds[key] = kinds.get(key, 0) + 1
        meas = {"carrier_offset_hz": round(fe.f_off), "sync_hits": len(hits), "consistent": len(cons),
                "framed": sum(h["framed"] for h in hits), "windows": n_win * N_PATTERNS, "bursts": int(len(fe.start)),
                "bit_rate_hz": (round(float(np.median([h["rate_hz"] for h in cons]))) if cons else None),
                "deviation_hz": (round(float(np.median([abs(h["dev_hz"]) for h in cons]))) if cons else None),
                "frame_classes": kinds, "sync_errors": [h["n_err"] for h in hits[:12]]}
        if pfa is not None:
            ev = (f"{why} ({', '.join(f'{k} x{v}' for k, v in sorted(kinds.items()))}) of {len(hits)} UAT sync hits, bit "
                  f"rate {meas['bit_rate_hz']} Hz, deviation {meas['deviation_hz']} Hz, log10 Pfa {pfa:.1f}")
        elif hits:
            ev = f"{len(hits)} UAT sync hit(s), {len(cons)} consistent: not enough (one sync occurrence never verifies)"
        else:
            ev = f"no UAT sync in {len(fe.start)} bursts"
        return self.result(pfa, score=float(len(cons)), evidence=ev, measurements=meas,
                           handoff={"hits": hits, "_front_end": fe, "windows": max(int(n_win), 1)}, events=events, search=size)


VERIFIER = Uat978Verifier()
