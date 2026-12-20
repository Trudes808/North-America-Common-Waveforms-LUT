"""FM broadcast, signature: the 19 kHz stereo pilot line in the FM-demodulated multiplex and RDS block synchronisation.

Stage-2 verifier (conventions in nacw/stage2_verify/base.py, reference implementation bluetooth_le.py):

  front_end(iq, fs)   110 kHz channel filter, frequency discriminator, mean removed (the carrier offset), the
                      multiplex (MPX) resampled to about 228 kHz: the rate `resample_to` ACHIEVED is kept and used
                      everywhere after (the legacy decoder overwrote it with 228e3), NumPy or CuPy
  search(fe)          (a) the pilot: Hann periodogram of the whole MPX, the strongest bin within 19 kHz +- 6 Hz
                      against the mean of the 16-22 kHz guard band (median / ln 2), its frequency, level and
                      phase; the 38 kHz (L-R) and 57 kHz (RDS) suppressed carriers measured by squaring their
                      bands, as offsets from 2 x and 3 x the measured pilot;
                      (b) RDS: the 57 kHz subcarrier brought to baseband (locked to 3 x the pilot when there is
                      one, else by the squared-spectrum line), phase-tracked, biphase-integrated at 1187.5 bit/s
                      at the best of 32 clock offsets (an eye metric on magnitudes only), differentially decoded;
                      the 10-bit syndrome of every 26-bit window compared with the five offset words; chains of
                      >= 3 valid blocks 26 bits apart in the cyclic order A B C|C' D A (IEC 62106 Annex C)
  VERIFIER            FmBroadcastVerifier: verified when pilot and / or RDS chains are too strong for chance

Events (phase 5F): the pilot is a statement about the whole analysed MPX, one window event (the 200 kHz channel) that
carries the pilot term; every disjoint RDS block chain is one event placed in time from its bit position at
1187.5 bit/s (the bit clock the search chose) on the same channel, carrying log10 s(m) 2^-10m. bound_events adds the
pilot term when the window event is in the set and the RDS term over the chains in it, with N of the whole search.

False alarm (log10_pfa = pilot term + RDS term, independent spectral regions of the MPX under noise):
  * pilot: a periodogram bin of Gaussian noise is exponential (chi-square, 2 degrees of freedom), so
    P(max of n bins > r x mean) <= n e^-r, n = the bins searched (zero-padded bins counted as independent:
    conservative). A 19.000 kHz tone from something that is not a broadcast station is not noise: the term is
    floored at 1e-12 (PILOT_LOG10_FLOOR). Measured (0.6 s records): on 1000 noise seeds P(max ratio > 8) = 0.005
    and P(> 10) = 0.001 against the bound's 0.0094 and 0.0013 (28 bins searched); the strongest term was -1.06 on 50
    noise records of the negative set and -1.53 on the other eleven waveforms' frames at 20 dB on the FM channel
    (3 records each); the RDS term stayed 0 on all of them (no chain of 3 blocks).
  * RDS: a 26-bit window of random bits has its syndrome equal to one given offset word with p = 2^-10; a chain of
    m blocks in a valid cyclic order has p = s(m) 2^-10m, s(m) = the number of valid offset sequences of length m
    (5 starts, two choices after B). For the disjoint chains found, P <= prod_i (N s(m_i) 2^-10 m_i), N = windows
    searched x 2 clock (half-bit) hypotheses. The clock offset is chosen on |soft| only, which is independent of
    the bit signs under noise, so it does not enter N beyond the half-bit choice.
Sources: 47 CFR 73.322 (pilot 19 kHz +- 2 Hz, 8-10 % injection, 38 kHz DSB-SC), IEC 62106 / NRSC-4-A 1.1-1.6 and
Annexes A-C (57 kHz = 3 x pilot, 1187.5 bit/s, differential + biphase coding, g(x) = 0x5B9, offset words
A 0FC, B 198, C 168, C' 350, D 1B4, block synchronisation); the division syndromes x^10 d(x) mod g(x) of these
offset words are 383, 14, 303, 748, 663, the constants of gr-rds lib/constants.h (checked in tests/test_wf_fm_broadcast.py).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ...core.backend import to_host, xp_of
from ...core.dsp.filters import fir_filter, lowpass_taps
from ...core.dsp.fm import inst_freq
from ...core.dsp.fsk import lowpass
from ...core.dsp.resample import decimate_fir, mix, resample_to
from ...core.dsp.segments import row_percentiles
from ...core.events import span_event
from ...core.fec.gf2 import bits_to_uint, poly_remainder_batch
from ..base import LOG10_2, VERIFY_MAX_LOG10_PFA, Verifier, log10_exp_tail

WAVEFORM_ID = "fm_broadcast"

RDS_GEN = 0x5B9                                                 # x^10 + x^8 + x^7 + x^5 + x^4 + x^3 + 1
RDS_OFFSETS = {"A": 0x0FC, "B": 0x198, "C": 0x168, "C'": 0x350, "D": 0x1B4}
RDS_SEQ = {"A": ("B",), "B": ("C", "C'"), "C": ("D",), "C'": ("D",), "D": ("A",)}
RDS_BIT_RATE = 1187.5                                           # 57 kHz / 48
OFFSET_NAMES = ("A", "B", "C", "C'", "D")
_SUCC = {i: tuple(OFFSET_NAMES.index(s) for s in RDS_SEQ[n]) for i, n in enumerate(OFFSET_NAMES)}

PILOT_HZ = 19e3
PILOT_SEARCH_HZ = 6.0               # 73.322: 19 kHz +- 2 Hz; the rest absorbs a receiver clock error up to ~200 ppm
PILOT_FLOOR_BAND = ((16.0e3, 18.6e3), (19.4e3, 22.0e3))       # the stereo guard band around the pilot
PILOT_LOG10_FLOOR = -12.0
MPX_FS = 228e3                      # nominal multiplex rate (4 x 57 kHz)
RDS_DECIM = 6                       # 57 kHz baseband decimated to ~38 kHz (32 samples per bit)
RDS_CLOCK_OFFSETS = 32              # bit-clock offsets tried (1/32 bit apart), chosen on |soft| only
RDS_CLOCK_HYP = 2                   # counted in the bound: the half-bit ambiguity of the biphase symbol
MIN_CHAIN = 3                       # blocks in a chain before it counts (catalog: >= 3)
MIN_FS = 300e3                      # the band must hold the 57 kHz subcarrier on both sides of the carrier
CHANNEL_HZ = 200e3                  # an event's band: the 200 kHz FM channel


@dataclass
class FmFront:
    mpx: object                     # FM-demodulated multiplex (Hz of deviation), mean removed, at fs_mpx (backend)
    fs_mpx: float                   # the rate resample_to achieved (exactly fs_in * up / down)
    fs_in: float
    f_off: float                    # carrier offset (mean of the discriminator), Hz
    peak_dev_hz: float              # 99.9th percentile of |discriminator - mean|


def front_end(iq, fs: float) -> FmFront:
    """Channel filter (110 kHz), discriminator, mean removed, MPX resampled to ~228 kHz (achieved rate kept)."""
    xp = xp_of(iq)
    y = lowpass(iq, fs, 110e3)
    f = inst_freq(y, fs, same_length=True)
    f_off = float(to_host(f.mean(dtype=xp.float64)))
    mpx = (f - xp.float32(f_off)).astype(xp.float32)
    pk = float(to_host(row_percentiles(xp.abs(mpx[None, ::4]), (99.9,))[0][0])) if mpx.shape[-1] >= 16 else 0.0
    m, fs_m = resample_to(mpx, fs, MPX_FS, method="poly")
    return FmFront(m.astype(xp.float32), float(fs_m), float(fs), f_off, pk)


# ------------------------------------------------------------------------------------------ helpers
def _parabolic(y_m1: float, y0: float, y_p1: float) -> float:
    d = y_m1 - 2 * y0 + y_p1
    return 0.0 if d == 0 else 0.5 * (y_m1 - y_p1) / d


def _line(x, fs: float, f_lo: float, f_hi: float, floor_bands, pad: int = 2):
    """Strongest periodogram bin of x (Hann window, zero-padded) in [f_lo, f_hi] against the mean noise bin of
    floor_bands (median / ln 2). Returns dict(freq, ratio, n_bins, amp, phase) on the host, or None."""
    xp = xp_of(x)
    n = int(x.shape[-1])
    if n < 64:
        return None
    nfft = 1 << int(math.ceil(math.log2(n * pad)))
    w = xp.asarray(np.hanning(n).astype(np.float32))
    X = xp.fft.fft(x * w, nfft) if xp.iscomplexobj(x) else xp.fft.rfft(x * w, nfft)
    df = fs / nfft
    k_lo, k_hi = int(math.ceil(f_lo / df)), int(math.floor(f_hi / df))
    if xp.iscomplexobj(x):
        k = np.arange(k_lo, k_hi + 1) % nfft
    else:
        k = np.arange(max(k_lo, 1), min(k_hi, nfft // 2 - 1) + 1)
    if len(k) == 0:
        return None
    P = (xp.abs(X) ** 2).astype(xp.float64)
    sel = to_host(P[xp.asarray(k)])
    j = int(np.argmax(sel))
    kk = int(k[j])
    fl = []
    for a, b in floor_bands:
        ka, kb = int(math.ceil(a / df)), int(math.floor(b / df))
        idx = np.arange(ka, kb + 1) % nfft
        fl.append(idx)
    fidx = np.concatenate(fl)
    floor = float(to_host(xp.median(P[xp.asarray(fidx)]))) / math.log(2.0)
    nb = len(k)
    pm1, p0, pp1 = (float(v) for v in to_host(P[xp.asarray(np.array([kk - 1, kk, kk + 1]) % nfft)]))
    dk = _parabolic(math.log(pm1 + 1e-30), math.log(p0 + 1e-30), math.log(pp1 + 1e-30))
    fk = kk if kk < nfft // 2 or not xp.iscomplexobj(x) else kk - nfft
    xk = complex(to_host(X[kk]))
    amp = 4.0 * abs(xk) / n                           # Hann coherent gain 0.5: a cosine of amplitude A peaks at A n / 4
    return {"freq": (fk + dk) * df, "ratio": p0 / max(floor, 1e-30), "n_bins": nb, "amp": amp,
            "phase": math.atan2(xk.imag, xk.real), "df": df}


def _cumsum0(x):
    xp = xp_of(x)
    return xp.concatenate([xp.zeros(x.shape[:-1] + (1,), dtype=xp.float64), xp.cumsum(x, axis=-1, dtype=xp.float64)], axis=-1)


def _interp_cum(c, t):
    """The cumulative sum c (..., N + 1) at fractional sample positions t (any shape broadcasting to c's batch)."""
    xp = xp_of(c)
    n = c.shape[-1] - 1
    i = xp.clip(xp.floor(t).astype(xp.int64), 0, n - 1)
    fr = xp.clip(t - i, 0.0, 1.0)
    return c[..., i] + fr * (c[..., i + 1] - c[..., i])


def chain_count(m: int) -> int:
    """s(m): the number of offset-word sequences of length m in a valid cyclic order (any start)."""
    ways = [1] * 5
    for _ in range(m - 1):
        nxt = [0] * 5
        for i in range(5):
            for j in _SUCC[i]:
                nxt[j] += ways[i]
        ways = nxt
    return int(sum(ways))


def log10_chain_p(m: int) -> float:
    """log10 P(a given 26-bit-aligned position of random bits starts a valid chain of m blocks)."""
    return math.log10(chain_count(m)) - 10 * m * LOG10_2


def _syndrome_names(bits):
    """Offset-word index (0..4 for A B C C' D, -1 none) of the syndrome of every 26-bit window (backend -> host)."""
    xp = xp_of(bits)
    n = int(bits.shape[-1])
    if n < 26:
        return np.zeros(0, dtype=np.int8)
    idx = xp.arange(n - 25)[:, None] + xp.arange(26)[None, :]
    syn = bits_to_uint(poly_remainder_batch(bits[idx], RDS_GEN, 10)).astype(xp.int64)
    lut = np.full(1024, -1, dtype=np.int8)
    for i, nme in enumerate(OFFSET_NAMES):
        lut[RDS_OFFSETS[nme]] = i
    return to_host(xp.asarray(lut)[syn]).astype(np.int8)


def find_chains(names: np.ndarray) -> list[tuple[int, list[int]]]:
    """Maximal chains of valid offset words 26 bits apart in cyclic order, (start bit, offset indexes), host."""
    n = len(names)
    out = []
    for i in range(n):
        a = int(names[i])
        if a < 0:
            continue
        if i >= 26 and int(names[i - 26]) >= 0 and a in _SUCC[int(names[i - 26])]:
            continue                                  # continues a chain that started earlier
        seq = [a]
        j = i
        while j + 26 < n and int(names[j + 26]) in _SUCC[seq[-1]]:
            j += 26
            seq.append(int(names[j]))
        out.append((i, seq))
    return out


def disjoint_chains(chains, min_len: int = MIN_CHAIN):
    """The chains of >= min_len blocks, longest first, that share no bit with a longer one (host)."""
    keep, taken = [], []
    for s, seq in sorted([c for c in chains if len(c[1]) >= min_len], key=lambda c: (-len(c[1]), c[0])):
        e = s + 26 * len(seq)
        if any(s < b and a < e for a, b in taken):
            continue
        keep.append((s, seq))
        taken.append((s, e))
    return sorted(keep)


# ------------------------------------------------------------------------------------------ search
def _rds_bits(fe: FmFront, pilot: dict | None):
    """57 kHz subcarrier -> baseband (pilot-locked when there is a pilot), phase tracked, biphase-integrated at the
    best clock offset, differentially decoded. Returns (bits backend uint8, info dict) or (None, info)."""
    m, fs = fe.mpx, fe.fs_mpx
    xp = xp_of(m)
    n = int(m.shape[-1])
    fs_d = fs / RDS_DECIM
    tb = fs_d / RDS_BIT_RATE                           # samples per bit at the decimated rate (not an integer in general)
    if n < RDS_DECIM * tb * 60:                     # fewer than 60 bits: no chain of 3 blocks can be framed
        return None, {}
    h = lowpass_taps(301, 3.0e3, fs, xp=xp)
    r = decimate_fir(mix(m, -57e3, fs), RDS_DECIM, h)
    info = {}
    if pilot is not None:
        hp = lowpass_taps(801, 300.0, fs, xp=xp)
        p = decimate_fir(mix(m, -PILOT_HZ, fs), RDS_DECIM, hp)
        ph = xp.angle(p)
        z = r * xp.exp(-3j * ph).astype(xp.complex64)
    else:
        z = r
    # residual carrier: the BPSK line of z^2 within +- 100 Hz (2 x 50 Hz), removed when the pilot did not lock it
    ln = _line(z * z, fs_d, -100.0, 100.0, ((-400.0, -150.0), (150.0, 400.0)), pad=2)
    f_res = 0.0
    if ln is not None and pilot is None:
        f_res = 0.5 * ln["freq"]
        z = mix(z, -f_res, fs_d)
    info["rds_57k_offset_hz"] = round(f_res + (3 * (pilot["freq"] - PILOT_HZ) if pilot else 0.0), 2)
    info["rds_line_ratio"] = ln["ratio"] if ln else 0.0
    # phase tracking: half the unwrapped angle of z^2 averaged over 40 ms
    w = max(int(round(0.04 * fs_d)), 1)
    z2 = fir_filter(z * z, xp.ones(w, dtype=xp.float32) / w, mode="same")
    theta = 0.5 * xp.unwrap(xp.angle(z2))
    b = xp.real(z * xp.exp(-1j * theta)).astype(xp.float32)
    # biphase: half-bit integrals at 32 clock offsets over one bit; v = first half - second half
    nb = int((len(b) - tb) // tb) - 1
    c = _cumsum0(b)
    offs = xp.arange(RDS_CLOCK_OFFSETS, dtype=xp.float64) * (tb / RDS_CLOCK_OFFSETS)
    edges = offs[:, None] + xp.arange(2 * nb + 1, dtype=xp.float64)[None, :] * (tb / 2)
    hs = _interp_cum(c, edges)
    half = hs[:, 1:] - hs[:, :-1]                     # (32, 2 nb)
    v = (half[:, 0::2] - half[:, 1::2]).astype(xp.float32)
    a = xp.abs(v)
    p20, p80 = row_percentiles(a, (20, 80))
    eye = p20 / (p80 + 1e-9)
    k = int(to_host(xp.argmax(eye)))
    info["rds_eye"] = round(float(to_host(eye[k])), 3)
    info["rds_clock_offset"] = float(to_host(offs[k]))
    info["rds_bit_period"] = tb
    raw = (v[k] > 0).astype(xp.uint8)
    bits = raw[1:] ^ raw[:-1]
    return bits, info


def search(fe: FmFront) -> dict:
    """Pilot line, harmonic suppressed carriers and RDS block chains. Returns a host dict (plus `_rds_bits`)."""
    m, fs = fe.mpx, fe.fs_mpx
    xp = xp_of(m)
    out = {"pilot": None, "chains": [], "n_windows": 0, "_rds_bits": np.zeros(0, dtype=np.uint8), "rds": {}}
    if fe.fs_in < MIN_FS or m.shape[-1] < int(0.1 * fs):
        return out
    pl = _line(m, fs, PILOT_HZ - PILOT_SEARCH_HZ, PILOT_HZ + PILOT_SEARCH_HZ, PILOT_FLOOR_BAND)
    if pl is not None:
        pl["log10_pfa"] = max(math.log10(pl["n_bins"]) + log10_exp_tail(pl["ratio"]), PILOT_LOG10_FLOOR)
        out["pilot_line"] = pl
        if pl["log10_pfa"] <= VERIFY_MAX_LOG10_PFA and abs(pl["freq"] - PILOT_HZ) <= PILOT_SEARCH_HZ:
            out["pilot"] = pl
            # L-R: the 38 kHz DSB-SC band (23-53 kHz) at 2 x pilot, squared: a line at twice its carrier error
            h = lowpass_taps(201, 14.0e3, fs, xp=xp)
            d38 = decimate_fir(mix(m, -2 * pl["freq"], fs), 4, h)
            l38 = _line(d38 * d38, fs / 4, -40.0, 40.0, ((-400.0, -100.0), (100.0, 400.0)))
            if l38 is not None and l38["ratio"] > 30:
                out["lmr_38k_offset_hz"] = round(0.5 * l38["freq"], 2)
    bits, info = _rds_bits(fe, out["pilot"])
    out["rds"] = info
    if bits is None:
        return out
    names = _syndrome_names(bits)
    chains = find_chains(names)
    out["chains"] = [(s, seq) for s, seq in disjoint_chains(chains)]
    out["n_windows"] = int(len(names))
    out["_rds_bits"] = to_host(bits).astype(np.uint8)
    out["_names"] = names
    return out


def rds_term(log10_ps, n_windows: int) -> float:
    """The RDS term over chains whose own terms are log10_ps (log10 s(m) 2^-10m each): prod_i N s(m_i) 2^-10 m_i,
    N = windows x clock hypotheses of the whole search (each term capped at 1); 0 for no chain."""
    ps = list(log10_ps)
    if not ps:
        return 0.0
    ln = math.log10(max(n_windows, 1) * RDS_CLOCK_HYP)
    return float(sum(min(0.0, ln + p) for p in ps))


def rds_log10_pfa(chains, n_windows: int) -> float:
    """prod_i N s(m_i) 2^-10 m_i over the disjoint chains, N = windows x clock hypotheses (each term capped at 1)."""
    return rds_term([log10_chain_p(len(seq)) for _, seq in chains], n_windows)


def rds_bit_time(info: dict, fs_mpx: float, bit: float) -> float:
    """Seconds from the cut's start at which bit `bit` of the decoded RDS stream begins. The biphase symbol j spans
    [offset + j T, offset + (j + 1) T) samples at the decimated rate fs_mpx / RDS_DECIM (T = rds_bit_period, offset =
    rds_clock_offset of the search's info); decoded bit i comes from symbols i and i + 1 and is placed on i + 1. Every
    filter on the way is zero-phase ('same' convolutions, decimation keeping sample 0). Without the clock (a hand-made
    handoff), the nominal rate from the stream's first bit."""
    if not fs_mpx or info.get("rds_clock_offset") is None or not info.get("rds_bit_period"):
        return (float(bit) + 1.0) / RDS_BIT_RATE
    fs_d = float(fs_mpx) / RDS_DECIM
    return (float(info["rds_clock_offset"]) + (float(bit) + 1.0) * float(info["rds_bit_period"])) / fs_d


def chain_events(chains, info: dict, fs_mpx: float, fc: float) -> list:
    """One Event per disjoint RDS block chain (phase 5F): its 26 m bits placed in time (rds_bit_time), the 200 kHz
    station channel, log10_p = log10 s(m) 2^-10m (log10_chain_p); FmBroadcastVerifier.bound_events applies the N of
    the whole search."""
    out = []
    for s, seq in chains:
        m = len(seq)
        out.append(span_event(rds_bit_time(info, fs_mpx, s), rds_bit_time(info, fs_mpx, s + 26 * m), fc, CHANNEL_HZ,
                              "RDS chain", log10_p=log10_chain_p(m), stats={"blocks": m, "start_bit": int(s)}))
    return out


class FmBroadcastVerifier(Verifier):
    """19 kHz stereo pilot line and / or RDS block synchronisation on a 200 kHz-raster FM channel."""

    waveform_id = WAVEFORM_ID
    name = "FM broadcast (stereo pilot / RDS)"
    bandwidth_hz = 240e3
    oversample = 1.6
    centre_rule = "raster:200e3:87.9e6"
    min_snr_db = 0.0
    min_duration_s = 0.1
    signature = ("19 kHz +- 6 Hz pilot line in the FM-demodulated multiplex (exponential bin tail x bins searched) with its "
                 "level and the 38 / 57 kHz suppressed carriers as its harmonics; RDS block sync: >= 3 offset-word "
                 "syndromes A B C|C' D 26 bits apart in cyclic order at 1187.5 bit/s")
    false_alarm = ("pilot: n_bins x e^-ratio (periodogram bin of noise is exponential), floored at 1e-12; measured on 1000 "
                   "noise seeds P(ratio > 8) = 0.005 vs bound 0.0094; strongest term -1.06 on 50 noise records, -1.53 on the "
                   "other eleven waveforms at 20 dB; RDS: prod over disjoint chains of N s(m) 2^-10m, N = 26-bit windows x 2 "
                   "clock hypotheses (no chain of 3 on any negative record); the two terms add (independent bands)")
    sources = ("47 CFR 73.322", "IEC 62106 / NRSC-4-A (RDS / RBDS) 1.1-1.6, Annexes A-C", "gr-rds lib/constants.h")

    evidence_form = "events"            # a window event for the pilot (its term) + one event per RDS block chain
    occupied_hz = CHANNEL_HZ

    def bound_events(self, events, search):
        """Pilot term + RDS term of a set of this verifier's events: the window event's log10_p (the pilot line over the
        whole analysed MPX) when it is in the set, plus rds_term over the chain events in it with the 26-bit windows of
        the whole search (search["n_windows"]). None when the set holds neither."""
        win = [e for e in events if e.window and e.log10_p is not None]
        chains = [e for e in events if not e.window]
        if not win and not chains:
            return None
        l_pilot = float(win[0].log10_p) if win else 0.0
        return l_pilot + rds_term([e.log10_p for e in chains], int(search.get("n_windows", 0)))

    def verify_iq(self, iq, fs, fc):
        fe = front_end(iq, fs)
        r = search(fe)
        pl = r["pilot"]
        chains = r["chains"]
        l_pilot = pl["log10_pfa"] if pl else 0.0
        l_rds = rds_log10_pfa(chains, r["n_windows"])
        events = [self.window_event(fc, 0.0, int(iq.shape[-1]) / fs, log10_p=l_pilot)] if pl else []
        events += chain_events(chains, r["rds"], fe.fs_mpx, fc)
        size = {"n_windows": int(r["n_windows"]), "n": int(r["n_windows"]) * RDS_CLOCK_HYP}
        pfa = self.bound_events(events, size)
        n_blocks = sum(len(seq) for _, seq in chains)
        line = r.get("pilot_line")
        meas = {"carrier_offset_hz": round(fe.f_off), "peak_deviation_hz": round(fe.peak_dev_hz), "mpx_rate_hz": fe.fs_mpx,
                "pilot": bool(pl), "pilot_offset_hz": (round(pl["freq"] - PILOT_HZ, 2) if pl else None),
                "pilot_snr_db": (round(10 * math.log10(max(line["ratio"], 1e-12)), 1) if line else None),
                "pilot_injection_pct": (round(100 * pl["amp"] / 75e3, 1) if pl else None),
                "lmr_38k_offset_hz": r.get("lmr_38k_offset_hz"), "rds_57k_offset_hz": r["rds"].get("rds_57k_offset_hz") if chains else None,
                "rds_blocks": n_blocks, "rds_chains": [len(seq) for _, seq in chains][:12], "rds_windows": r["n_windows"],
                "rds_bit_rate": RDS_BIT_RATE, "rds_eye": r["rds"].get("rds_eye"),
                "log10_pfa_pilot": round(l_pilot, 2), "log10_pfa_rds": round(l_rds, 2)}
        parts = []
        if pl:
            parts.append(f"pilot {pl['freq']:.1f} Hz at {meas['pilot_snr_db']} dB over the guard band, injection "
                         f"{meas['pilot_injection_pct']} %")
        if chains:
            parts.append(f"RDS {n_blocks} blocks in {len(chains)} chains (longest {max(len(s) for _, s in chains)})")
        ev = ("; ".join(parts) + f", log10 Pfa {pfa:.1f}") if parts else "no 19 kHz pilot line and no RDS block chain"
        handoff = {"pilot": bool(pl), "pilot_hz": (pl["freq"] if pl else None), "pilot_phase": (pl["phase"] if pl else None),
                   "mpx_fs_hz": fe.fs_mpx, "rds_clock_offset": r["rds"].get("rds_clock_offset"),
                   "rds_bit_period": r["rds"].get("rds_bit_period"),
                   "chains": [[int(s), [OFFSET_NAMES[i] for i in seq]] for s, seq in chains],
                   "n_alignments": int(r["n_windows"]) * RDS_CLOCK_HYP,
                   "_front_end": fe, "_rds_bits": r["_rds_bits"]}
        return self.result(pfa, score=-(l_pilot + l_rds), evidence=ev, measurements=meas, handoff=handoff, events=events,
                           search=size)


VERIFIER = FmBroadcastVerifier()
