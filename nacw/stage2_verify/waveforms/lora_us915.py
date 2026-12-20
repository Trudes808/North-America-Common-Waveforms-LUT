"""LoRa CSS (Semtech chirp spread spectrum: LoRaWAN US915 and every other LoRa user of 902-928 MHz), signature: runs of
consecutive symbol windows whose dechirped spectrum collapses into one bin, at one bandwidth / spreading-factor pair and
on one symbol grid; then, inside a run, the preamble (identical symbols), the sync word (two symbols offset by multiples
of 8 bins) and the start-of-frame down-chirps.

Stage-2 verifier (conventions: nacw/stage2_verify/base.py; front end: nacw/core/dsp/css.py):

  search(iq, fs)      the cut's carrier from its spectrum (the box centre when no band stands out); for every bandwidth
                      BW in 62.5 / 125 / 250 / 500 kHz the cut at 2 x BW, and for every SF 5..12 whose symbol fits the
                      record 4 times: windows of one symbol at 8 offsets of the symbol grid, folded dechirp spectra,
                      each window's p-value under noise (css.window_scores) and its purity (css.window_purity: share of
                      its power over the noise in the peak bin +-1); a HIT is a window with log10 p <= -3 and purity
                      >= 0.45; a RUN is >= 3 consecutive hits on one grid. Runs of one emission found under several grids
                      or hypotheses are one packet (the band it occupies picks the bandwidth, then the best bound); a
                      run of data symbols after a framed run's preamble / sync windows joins it. A packet counts only
                      when LoRa-structured: a frame (preamble + SFD) or >= 16 data symbols. Returns (packets, size).
  frame(...)          inside a packet: preamble (>= 4 identical symbols), sync word (the next two symbols, 8 x nibble
                      bins after the preamble bin), SFD (the next two windows dechirp as down-chirps) -> where the data
                      symbols start, for stage 3.
  VERIFIER            LoraVerifier: verified when the Poisson bound over the packets is below 1e-4.

False alarm, noise: the folded FFT bins of white Gaussian noise are i.i.d. Gamma(2); css.log10_p_window is exact for one
window and takes the union over its 2^SF bins (measured on 1.3e5 noise windows: 0.0096 of them at p <= 0.01). A packet of
n windows whose p-values multiply to pi has, at one start position and length, probability log10_gamma_tail(n, -ln pi)
(the product of n independent uniform p-values). Over the search: poisson_bound with N = sum over the hypotheses (BW, SF,
8 grid offsets) of W^2 (start positions x run lengths, W the windows of that hypothesis). The purity gate and the
structure rule only remove hits, so the bound holds as stated.
Other waveforms: a strong signal that follows the chirp for part of a window (FM with tone modulation, FSK, pulses) beats
the noise model, so the noise bound alone does not protect against it (without the two rules below 7 of the 31 other test
transmitters verified at 20 dB: BR/EDR, DMR, FLEX, FM broadcast, HD Radio, ERT, Mode S). What they do not have: (1) a
dechirped symbol is ONE tone, so most of a window's power over the noise sits in the peak bin and its neighbours (purity
0.42-0.9 for LoRa at -5 to 30 dB; most foreign hits 0.3 or less); (2) a LoRa packet is a frame (identical up-chirps, then
two down-chirps) or a long run of data symbols. Measured on the negative sets (tests/test_negative_sets.py: 0 of 31 at 20
dB, 0 of 25 noise records) and on the real ISM 900 tracks (none of the 9.6 kbit/s FSK hopper's bursts verifies).

Measured: bandwidth, SF, symbol count, carrier offset (spectrum), preamble length, sync word, SFD.

Sources: Semtech AN1200.22 (LoRa modulation basics: symbol = 2^SF / BW, chirp slope BW^2 / 2^SF); LoRa Alliance RP002-1.0.4
(US902-928 channel plan); gr-lora_sdr (EPFL, J. Tapparel; lib/modulate_impl.cc: preamble up-chirps, sync word symbols
((sw & 0xF0) >> 4) << 3 and (sw & 0x0F) << 3, 2.25 down-chirps; lib/fft_demod_impl.cc: dechirp by the conjugate base
chirp, value = argmax - 1); checked on two real transmissions (62.5 kHz SF7, sync 0x12, 32-symbol preamble).
"""
from __future__ import annotations

import math

import numpy as np

from ...core.backend import to_host, xp_of
from ...core.dsp import css
from ...core.events import span_event
from ..base import VERIFY_MAX_LOG10_PFA, Verifier, log10_gamma_tail, poisson_bound

WAVEFORM_ID = "lora_us915"

BWS = (62.5e3, 125e3, 250e3, 500e3)
SFS = tuple(range(5, 13))
GRID = 8                          # symbol-grid offsets tried per hypothesis
HIT_LOG10_P = -3.0                # a window is a hit at or below this
RUN_MIN = 3                       # windows in a run
WINDOW_FLOOR = -300.0             # numerical floor of a window's log10 p inside a packet bound
PRE_MIN = 4                       # identical symbols that make a preamble
PURITY_MIN = 0.45                 # css.window_purity of a hit (LoRa symbols: 5th percentile 0.42-0.44, median 0.7-0.8)
LONG_RUN = 16                     # data symbols an unframed run needs
SYNC_WORDS = {0x34: "LoRaWAN public", 0x12: "private / plain LoRa", 0x2B: "Meshtastic"}


def ldro(sf: int, bw: float) -> bool:
    """Low-data-rate optimisation, on when a symbol lasts at least 16 ms (Semtech default; LoRaWAN mandates it)."""
    return (1 << sf) / bw >= 16e-3


def carrier_offset(iq, fs: float, max_bw: float = 500e3) -> float:
    """Middle of the occupied band around the cut's centre: the PSD of the whole cut (about 1 kHz bins) smoothed over
    ~8 kHz; the contiguous region around the strongest point within +-max_bw/2 that stays above half the way from the
    floor to that point (a LoRa spectrum is flat-topped, its half-power edges are its band); 0.0 when the strongest
    point is less than 3 dB over the floor or the region is narrower than 30 kHz."""
    xp = xp_of(iq)
    nfft = 1 << max(8, int(math.ceil(math.log2(fs / 1e3))))
    n = (iq.shape[-1] // nfft) * nfft
    if n < nfft:
        return 0.0
    from ...core.dsp._util import fft_of
    X = fft_of(iq).fft(iq[:n].reshape(-1, nfft), axis=-1)
    P = np.fft.fftshift(to_host(xp.mean(X.real ** 2 + X.imag ** 2, axis=0)).astype(np.float64))
    f = np.fft.fftshift(np.fft.fftfreq(nfft, 1.0 / fs))
    k_s = max(1, int(round(8e3 / (fs / nfft))))
    Ps = np.convolve(P, np.ones(k_s) / k_s, mode="same")
    floor = float(np.median(Ps))
    band = np.abs(f) <= 0.5 * max_bw
    k = int(np.argmax(np.where(band, Ps, 0.0)))
    if Ps[k] < 2.0 * floor:
        return 0.0
    thr = floor + 0.5 * (Ps[k] - floor)
    a = k
    while a > 0 and Ps[a - 1] >= thr:
        a -= 1
    b = k
    while b < len(Ps) - 1 and Ps[b + 1] >= thr:
        b += 1
    if f[b] - f[a] < 30e3:
        return 0.0
    return float(0.5 * (f[a] + f[b]))


def _runs(hit: np.ndarray, min_len: int):
    """(start, stop) of the runs of True of at least min_len."""
    out = []
    i, n = 0, len(hit)
    while i < n:
        if hit[i]:
            j = i
            while j < n and hit[j]:
                j += 1
            if j - i >= min_len:
                out.append((i, j))
            i = j
        else:
            i += 1
    return out


def packet_log10_p(lps) -> float:
    """The bound of one packet at one start and length: n windows whose p-values multiply to pi (each floored at
    WINDOW_FLOOR): P(product of n uniform <= pi) = gamma tail (module docstring)."""
    lps = np.maximum(np.asarray(lps, dtype=np.float64), WINDOW_FLOOR)
    if len(lps) == 0:
        return 0.0
    return log10_gamma_tail(len(lps), -math.log(10.0) * float(lps.sum()))


def _hypotheses(n_cut: int, fs: float):
    for bw in BWS:
        if fs < css.OS * bw * 0.999:
            continue
        for sf in SFS:
            if (1 << sf) / bw * 4 * fs > n_cut:
                continue
            yield bw, sf


def frame(z, sf: int, grid: int, am: np.ndarray, lp: np.ndarray, a: int, b: int, var: float = 0.0):
    """Preamble / sync word / SFD inside a run [a, b) of windows on grid offset `grid` (windows of OS * 2^sf samples):
    returns a dict, with "data_start" (sample of z) when the SFD was found."""
    M = 1 << sf
    N = css.OS * M
    out = {"preamble": 0}
    i = a
    while i < b - PRE_MIN + 1:
        seg = am[i: i + PRE_MIN]
        d = (seg - seg[0] + 1) % M
        if np.all(d <= 2):                                  # PRE_MIN identical symbols (+-1 bin)
            break
        i += 1
    else:
        return out
    pre_bin = int(np.bincount(am[i: i + PRE_MIN]).argmax())
    j = i
    while j < b and ((am[j] - pre_bin + 1) % M) <= 2:
        j += 1
    out.update(preamble=int(j - i), preamble_bin=pre_bin, preamble_start=int(grid + i * N))
    if j + 1 >= len(am):
        return out
    # SFD: the first of two consecutive windows that dechirp as down-chirps, searched in N/16 steps from 1 to 3 symbols
    # after the preamble run (the preamble's own grid can be off by up to half a symbol: identical chirps dechirp to one
    # bin at any offset); the sync word and the preamble bin are then read on that aligned grid
    xp = xp_of(z)
    base = grid + j * N
    cands = base + np.arange(N, 3 * N + 1, max(1, N // 16))
    cands = cands[(cands >= 0) & (cands + 2 * N <= z.shape[-1])]
    if len(cands) == 0:
        return out
    st = np.concatenate([cands, cands + N])
    Pd = css.folded_spectra(z, sf, xp.asarray(st), ref=css.base_upchirp_ref(sf, xp))
    amd, lpd = css.window_scores(Pd)
    pud = to_host(css.window_purity(Pd, amd, var)).reshape(2, len(cands))
    lpd = to_host(lpd).reshape(2, len(cands))
    lpd = np.where(pud >= PURITY_MIN, lpd, 0.0)             # a down-chirp window must be pure too
    k = int(np.argmin(lpd.max(axis=0)))
    if float(lpd[:, k].max()) > HIT_LOG10_P:
        return out
    s0 = int(cands[k])                                       # first full down-chirp
    if s0 - 2 * N < 0:
        return out
    n_pre = max(1, min(int(j - i), 8))
    st_up = np.array([s0 - (2 + m) * N for m in range(1, n_pre + 1) if s0 - (2 + m) * N >= 0] + [s0 - 2 * N, s0 - N])
    Pu = css.folded_spectra(z, sf, xp.asarray(st_up))
    amu, lpu = css.window_scores(Pu)
    amu, lpu = to_host(amu).astype(np.int64), to_host(lpu)
    pre_al = int(np.bincount(amu[:-2] % M).argmax())
    s1, s2 = int((amu[-2] - pre_al) % M), int((amu[-1] - pre_al) % M)
    out["sync_bins"] = (s1, s2)
    if s1 % 8 == 0 and s2 % 8 == 0 and lpu[-2] <= HIT_LOG10_P and lpu[-1] <= HIT_LOG10_P:
        out["sync_word"] = ((s1 // 8) << 4) | (s2 // 8)
    out.update(sfd=True, data_start=int(s0 + 2 * N + N // 4), preamble_start=int(s0 - (2 + n_pre) * N), preamble_windows=n_pre,
               preamble_bin=pre_al, sfd_log10_p=[float(x) for x in lpd[:, k]])
    return out


def search(iq, fs: float, hyps=None):
    """Packets (best bound first) and the search size; module docstring."""
    xp = xp_of(iq)
    f_off = carrier_offset(iq, fs)
    packets: list[dict] = []
    n_search = 0.0
    zs: dict = {}
    var: dict = {}
    for bw, sf in (hyps or list(_hypotheses(iq.shape[-1], fs))):
        if bw not in zs:
            zs[bw] = css.to_chip_rate(iq, fs, f_off, bw)
            var[bw] = css.noise_variance(zs[bw][0])
        z, fz = zs[bw]
        M = 1 << sf
        N = css.OS * M
        W = (z.shape[-1] - N) // N
        if W < RUN_MIN:
            continue
        n_search += GRID * float(W) * float(W)
        offs = [g * N // GRID for g in range(GRID)]
        starts = xp.asarray(np.concatenate([o + N * np.arange(W) for o in offs]))
        P = css.folded_spectra(z, sf, starts)
        am_d, lp_d = css.window_scores(P)
        pur = to_host(css.window_purity(P, am_d, var[bw])).reshape(GRID, W)
        am = to_host(am_d).reshape(GRID, W).astype(np.int64)
        lp = to_host(lp_d).reshape(GRID, W).astype(np.float64)
        for g, o in enumerate(offs):
            for a, b in _runs((lp[g] <= HIT_LOG10_P) & (pur[g] >= PURITY_MIN), RUN_MIN):
                packets.append({"bw": bw, "sf": sf, "fs_z": fz, "grid": int(o), "w0": a, "w1": b, "t0": (o + a * N) / fz,
                                "t1": (o + b * N) / fz, "lp": lp[g, a:b].copy(), "am": am[g, a:b].copy(),
                                "log10_p": packet_log10_p(lp[g, a:b]), "_am_row": am[g], "_lp_row": lp[g]})
    packets = _dedupe(packets, _occupancy_of(iq, fs, f_off))
    for p in packets:                                     # frame sync on the kept runs
        z = zs[p["bw"]][0]
        p["frame"] = frame(z, p["sf"], p["grid"], p.pop("_am_row"), p.pop("_lp_row"), p["w0"], p["w1"], var[p["bw"]])
    packets = _link(packets)
    n_runs = len(packets)
    packets = [p for p in packets if lora_structured(p)]
    packets.sort(key=lambda p: p["log10_p"])
    return packets, {"n": n_search, "f_off": f_off, "_z": {bw: v for bw, v in zs.items()}, "runs": n_runs}


def lora_structured(p: dict) -> bool:
    """What makes a run of dechirped windows a LoRa packet and not a strong signal that follows the chirp for a while: a
    frame (>= PRE_MIN identical symbols, then two down-chirp windows: the SFD), or a run of at least LONG_RUN data symbols
    (not one repeated value)."""
    if p["frame"].get("sfd"):
        return True
    am = np.asarray(p["am"])
    return len(am) >= LONG_RUN and float(np.mean(am[1:] == am[:-1])) <= 0.5


def _occupancy_of(iq, fs: float, f_off: float):
    """A function (t0, t1, bw) -> True when, over [t0, t1), an emission of bandwidth bw explains the spectrum: the excess
    power density (over the cut's median) in the band bw / 2 .. bw from the emission's centre is under a quarter of the
    density inside +-bw / 2 (a narrower hypothesis than the signal leaves signal in that annulus; the median's bias is
    common to both densities)."""
    xp = xp_of(iq)
    nfft = 1 << max(7, int(math.ceil(math.log2(fs / 2e3))))
    from ...core.dsp._util import fft_of
    f = np.fft.fftfreq(nfft, 1.0 / fs)
    cache = {}

    def explains(t0: float, t1: float, bw: float) -> bool:
        a, b = int(t0 * fs), int(t1 * fs)
        n = ((b - a) // nfft) * nfft
        if n < nfft:
            return True
        key = (a, b)
        if key not in cache:
            X = fft_of(iq).fft(iq[a: a + n].reshape(-1, nfft), axis=-1)
            P = to_host(xp.mean(X.real ** 2 + X.imag ** 2, axis=0)).astype(np.float64)
            ex = P - np.median(P)
            pos = np.maximum(ex, 0.0)
            c = float((pos * f).sum() / pos.sum()) if pos.sum() > 0 else 0.0
            cache[key] = (ex, c)
        ex, c = cache[key]
        d = np.abs(f - c)
        inner, ring = ex[d <= 0.5 * bw], ex[(d > 0.5 * bw) & (d <= bw)]
        if len(inner) == 0 or len(ring) == 0:
            return True
        return bool(ring.mean() < 0.25 * max(inner.mean(), 1e-30))
    return explains


def _dedupe(packets: list[dict], occupancy=None) -> list[dict]:
    """One run per emission. Runs overlapping in time by more than half the shorter are one emission. Its bandwidth is
    the smallest one tried that explains the emission's spectrum (a chirp of the same slope at
    half the bandwidth and SF - 2 dechirps nearly as well inside a wider LoRa signal; the occupied band tells them
    apart: _occupancy_of); among that bandwidth's runs the best bound is kept (the best bound overall when no bandwidth
    explains it)."""
    groups: list[list[dict]] = []
    for p in sorted(packets, key=lambda p: p["log10_p"]):
        for g in groups:
            q = g[0]
            ov = min(p["t1"], q["t1"]) - max(p["t0"], q["t0"])
            if ov > 0.5 * min(p["t1"] - p["t0"], q["t1"] - q["t0"]):
                g.append(p)
                break
        else:
            groups.append([p])
    kept = []
    for g in groups:
        best = g[0]
        if occupancy is not None:
            for bw in sorted({q["bw"] for q in g}):
                if occupancy(best["t0"], best["t1"], bw):
                    best = min((q for q in g if q["bw"] == bw), key=lambda q: q["log10_p"])
                    break
        kept.append(best)
    return kept


def _link(packets: list[dict]) -> list[dict]:
    """A run of data symbols that starts after a framed run's preamble / sync windows and at most 4 symbols past its data
    start (same BW / SF) is that frame's data: it joins the framed packet (no window of the two is shared)."""
    used: set[int] = set()
    merged: dict[int, dict] = {}
    for i, p in enumerate(packets):
        ds = p["frame"].get("data_start")
        if ds is None:
            continue
        N = css.OS * (1 << p["sf"])
        p_end = p["grid"] + p["w1"] * N                     # past the preamble / sync run
        for j, q in enumerate(packets):
            if j == i or j in used or j in merged or q["bw"] != p["bw"] or q["sf"] != p["sf"] or q["frame"].get("data_start") is not None:
                continue
            q_start = q["grid"] + q["w0"] * N               # the data run's first window
            if p_end <= q_start <= ds + 4 * N:
                used.add(j)
                p = dict(p, t1=max(p["t1"], q["t1"]), lp=np.concatenate([p["lp"], q["lp"]]), data_run=q)
                p["log10_p"] = packet_log10_p(p["lp"])
                break
        merged[i] = p
    return [merged.get(i, p) for i, p in enumerate(packets) if i not in used]


def packet_events(packets: list[dict], fc: float, f_off: float) -> list:
    out = []
    for k, p in enumerate(packets):
        fr = p["frame"]
        out.append(span_event(p["t0"], p["t1"], fc + f_off, p["bw"], "LoRa packet", log10_p=float(p["log10_p"]), group=k,
                              stats={"bw": p["bw"], "sf": p["sf"], "windows": int(len(p["lp"])),
                                     "preamble": int(fr.get("preamble", 0)), "sfd": bool(fr.get("sfd", False))}))
    return out


class LoraVerifier(Verifier):
    """LoRa CSS: dechirped symbol runs at one BW / SF, preamble, sync word, SFD."""

    waveform_id = WAVEFORM_ID
    name = "LoRa CSS (LoRaWAN US915 and other LoRa in 902-928 MHz)"
    bandwidth_hz = 500e3
    oversample = 2.5
    centre_rule = "box"
    min_snr_db = -10.0
    cost = 6.0
    signature = ("runs of >= 3 consecutive symbol windows whose dechirped spectrum (2 samples per chip, pre- and post-wrap "
                 "halves folded) puts its power in one of 2^SF bins, at one BW (62.5 / 125 / 250 / 500 kHz) and SF (5-12), "
                 "on one symbol grid; inside a run the preamble, sync word and the 2.25 down-chirps")
    false_alarm = ("per window: union over 2^SF bins of P(Gamma(2) / mean of 2^SF - 1 other Gamma(2) > x) (exact for white "
                   "noise); per packet: gamma tail of the product of its window p-values; poisson_bound over the packets "
                   "with N = sum over BW x SF x 8 grid offsets of W^2 (starts x lengths). Other waveforms: hits need purity "
                   ">= 0.45 and a packet a frame (preamble + SFD) or >= 16 data symbols; 0 verified of 31 other test "
                   "transmitters at 20 dB and of 25 noise records")
    sources = ("Semtech AN1200.22 LoRa modulation basics", "LoRa Alliance RP002-1.0.4 US902-928",
               "gr-lora_sdr (EPFL): modulate_impl.cc, fft_demod_impl.cc")
    evidence_form = "events"            # one event per LoRa packet (run of dechirped symbols), log10_p its own bound

    def verify_iq(self, iq, fs, fc):
        packets, size = search(iq, fs)
        f_off = size["f_off"]
        events = packet_events(packets, fc, f_off)
        search_size = {"n": float(size["n"])}
        meas = {"carrier_offset_hz": round(f_off), "packets": len(packets), "dechirp_runs": int(size.get("runs", 0))}
        if not packets:
            return self.result(None, 0.0, "no dechirped symbol run", meas, {"_packets": [], "f_off": f_off},
                               events=events, search=search_size)
        best = packets[0]
        fr = best["frame"]
        sw = fr.get("sync_word")
        good = [p for p in packets if poisson_bound([p["log10_p"]], search_size["n"]) <= VERIFY_MAX_LOG10_PFA]
        meas.update({"bw_hz": best["bw"], "sf": best["sf"], "symbols": int(len(best["lp"])), "preamble_symbols": fr.get("preamble", 0),
                     "sync_word": (f"0x{sw:02X}" if sw is not None else None), "sfd": bool(fr.get("sfd", False)),
                     "t_s": round(best["t0"], 4), "verified_packets": len(good)})
        pfa = self.bound_events(events, search_size)
        ev = (f"LoRa {best['bw'] / 1e3:g} kHz SF{best['sf']}: {len(best['lp'])} dechirped symbols"
              + (f", preamble of {fr['preamble']}" if fr.get("preamble") else "")
              + (f", sync word 0x{sw:02X} ({SYNC_WORDS.get(sw, 'other')})" if sw is not None else "")
              + (", SFD" if fr.get("sfd") else "") + f"; {len(packets)} packet(s), log10 Pfa {pfa:.1f}")
        handoff = {"_packets": packets, "f_off": f_off, "packets": len(packets), "runs": size["runs"], "_z": size["_z"]}
        return self.result(pfa, score=float(-pfa), evidence=ev, measurements=meas, handoff=handoff, events=events,
                           search=search_size)


VERIFIER = LoraVerifier()
