"""Mode S / ADS-B 1090ES, signature: the 8 us four-pulse preamble with quiet between, then a valid pulse-position
data block (in every 1 us bit exactly one half chip carries the pulse) of 56 or 112 bits, with a plausible DF.

Stage-2 verifier (see nacw/stage2_verify/base.py for the conventions):

  front_end(iq, fs)   resample to 8 MSps, 2.6 MHz low-pass (the legacy decoder's), |y|^2 and the half-chip
                      energies e[i] = sum |y[i : i + 4]|^2 (4 samples = 0.5 us), on NumPy or CuPy
  search(fe)          preamble candidates: pulses at 0, 1, 3.5, 4.5 us at least PRE_MIN_RATIO x the half-chip floor
                      (median), quiet half chips (0.5, 1.5, 2.0, 2.5, 3.0, 5.0-7.0 us) below a quarter of the pulse
                      level, local maximum of the preamble score within +-6 samples; then, on every candidate at
                      once, the PPM test of its 112 data bits against the preamble's pulse level; one message per
                      preamble (no overlap)
  VERIFIER            ModeSVerifier: verified when the PPM-valid messages are too many for chance
  msg_events(fe, ..)  one core.types.Event per accepted message (phase 5F): preamble + data block (8 + 56 / 112 us),
                      on its own carrier (the energy-weighted discriminator over its pulses: transponders may be
                      +-1 MHz off), OCCUPIED_HZ wide, term LOG10_Q; bound_events = the Poisson form (N = candidates).
                      The ICAO address is a device address and is never an event identity.

The PPM test of one bit: the stronger half chip is at least PPM_MIN_HI of the preamble pulse level (and at most
1 / PPM_MIN_HI of it) and at least PPM_MIN_RATIO times the weaker one. The DF (first 5 bits, first half chip
stronger = 1) gives the length: DF < 16 short (56 bits), else long (112). A message is accepted when its DF is one
of MODES_DF_PLAUSIBLE and at most MAX_BAD_SHORT / MAX_BAD_LONG of its bits fail the PPM test.

False alarm: under noise, given a preamble candidate, each data bit passes the PPM test independently with a
probability MEASURED 0.261 on noise (75 seeds x 0.12 s: 250 candidates, 28000 bits) and 0.26-0.30 at the few candidates
found on the other waveforms' frames at 20 dB (burst edges of BLE / DECT / UAT / ERT, the LTE envelope; DMR, FLEX,
FM, 802.15.4, P25 and POCSAG give none); P_BIT = 0.5 is used, well above. P(one candidate accepted) <=
q = max over the two lengths of the binomial tail P(Bin(n, P_BIT) >= n - max_bad) (short: 6.4e-11, long: 1.2e-19);
over the N candidates tried, P(>= k accepted) <= (N q)^k / k!. The DF plausibility test is not counted.
Sources: ICAO Annex 10 Vol IV 3.1.2.1 (preamble pulses at 0, 1.0, 3.5, 4.5 us, 0.5 us pulses, PPM data from 8 us,
1 Mbit/s), RTCA DO-260B (1090ES), dump1090 (mode_s.c: preamble test, DF lengths).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from ...core.backend import to_host, xp_of
from ...core.dsp.filters import moving_sum
from ...core.dsp.fsk import lowpass
from ...core.dsp.resample import resample_to
from ...core.events import span_event
from ..base import Verifier, log10_poisson_tail

WAVEFORM_ID = "mode_s_adsb_1090"

MODES_FS = 8e6                         # 8 samples per 1 us bit, 4 per half chip
HALF = 4
BIT = 8
DATA_OFFSET = 64                       # data begins 8 us after the first preamble pulse
PULSES_US = (0.0, 1.0, 3.5, 4.5)
QUIET_US = (0.5, 1.5, 2.0, 2.5, 3.0, 5.0, 5.5, 6.0, 6.5, 7.0)
PULSE_IDX = tuple(int(round(t * 8)) for t in PULSES_US)
QUIET_IDX = tuple(int(round(t * 8)) for t in QUIET_US)
PRE_MIN_RATIO = 2.0                    # mean preamble pulse >= 2 x the half-chip floor (the legacy 8 x floor over 4 pulses)
PRE_EACH = 0.4                         # every preamble pulse >= 0.4 x their mean
QUIET_MAX = 0.25                       # mean quiet half chip <= 0.25 x the mean pulse
PPM_MIN_HI = 0.2                       # pulse half chip of a data bit within [0.2, 5] x the preamble pulse level
PPM_MIN_RATIO = 2.5                    # ... and >= 2.5 x the other half chip
MAX_BAD_SHORT, MAX_BAD_LONG = 5, 10    # bits allowed to fail the PPM test in a 56 / 112-bit message
N_LONG, N_SHORT = 112, 56
MODES_DF_PLAUSIBLE = (0, 4, 5, 11, 16, 17, 18, 19, 20, 21, 24)
P_BIT = 0.5                            # bound on P(a noise bit passes the PPM test | a preamble candidate)
MAX_CANDIDATES = 20000
OCCUPIED_HZ = 2.6e6                    # an event's band: the receive low-pass of the front end (0.5 us pulses)


def log10_binom_tail(n: int, k: int, p: float) -> float:
    """log10 P(Bin(n, p) >= k)."""
    if k <= 0:
        return 0.0
    terms = [math.lgamma(n + 1) - math.lgamma(j + 1) - math.lgamma(n - j + 1) + j * math.log(p) + (n - j) * math.log1p(-p)
             for j in range(k, n + 1)]
    mx = max(terms)
    return (mx + math.log(sum(math.exp(t - mx) for t in terms))) / math.log(10)


LOG10_Q_SHORT = log10_binom_tail(N_SHORT, N_SHORT - MAX_BAD_SHORT, P_BIT)
LOG10_Q_LONG = log10_binom_tail(N_LONG, N_LONG - MAX_BAD_LONG, P_BIT)
LOG10_Q = max(LOG10_Q_SHORT, LOG10_Q_LONG)


@dataclass
class ModeSFront:
    y: object                    # complex baseband at 8 MSps after the 2.6 MHz low-pass (backend of the input)
    fs: float
    m: object                    # |y|^2
    e: object                    # half-chip energies, e[i] = sum m[i : i + 4] (0 past the end)
    floor: float                 # half-chip floor: 4 x median(m)
    f_off: float = 0.0
    extra: dict = field(default_factory=dict)

    @property
    def n(self) -> int:
        return int(self.m.shape[-1])


def front_end(iq, fs: float) -> ModeSFront:
    """8 MSps, 2.6 MHz low-pass (65 taps), |y|^2, half-chip energies, the median floor."""
    xp = xp_of(iq)
    y8, fs8 = resample_to(iq, fs, MODES_FS, method="poly")
    y8 = lowpass(y8, fs8, 2.6e6, 65)
    m = (xp.abs(y8) ** 2).astype(xp.float32)
    n = int(m.shape[-1])
    e = xp.zeros(n, dtype=xp.float32)
    if n >= HALF:
        e[: n - HALF + 1] = moving_sum(m[None, :], HALF)[0].astype(xp.float32)
    floor = float(to_host(xp.median(m))) * HALF if n else 0.0
    return ModeSFront(y8, fs8, m, e, max(floor, 1e-30))


def _preamble_candidates(fe: ModeSFront):
    """Candidate preamble positions (backend int64), their pulse level (mean of the 4 pulse half chips)."""
    xp = xp_of(fe.e)
    e, n = fe.e, fe.n
    span = DATA_OFFSET
    if n < span + N_SHORT * BIT + 8:
        return xp.zeros(0, dtype=xp.int64), xp.zeros(0, dtype=xp.float32)
    L = n - span
    pul = xp.stack([e[i: i + L] for i in PULSE_IDX])
    pre = pul.mean(axis=0)
    quiet = xp.stack([e[i: i + L] for i in QUIET_IDX]).mean(axis=0)
    ok = (pre >= PRE_MIN_RATIO * fe.floor) & (quiet <= QUIET_MAX * pre) & (pul.min(axis=0) >= PRE_EACH * pre)
    cand = xp.nonzero(ok)[0]
    if cand.shape[0] == 0:
        return cand.astype(xp.int64), xp.zeros(0, dtype=xp.float32)
    score = pre - quiet
    d = xp.arange(-6, 7)
    nb = xp.clip(cand[:, None] + d[None, :], 0, L - 1)
    keep = score[cand] >= score[nb].max(axis=1)
    cand = cand[keep]
    return cand.astype(xp.int64), pre[cand]


def _ppm(fe: ModeSFront, pos, level):
    """PPM test of 112 data bits at every candidate (backend): (bits, valid) as (K, 112) arrays."""
    xp = xp_of(fe.e)
    n = fe.n
    k = xp.arange(N_LONG, dtype=xp.int64)
    i1 = pos[:, None] + DATA_OFFSET + BIT * k[None, :]
    inside = (i1 + BIT) <= n
    a = fe.e[xp.clip(i1, 0, n - 1)]
    b = fe.e[xp.clip(i1 + HALF, 0, n - 1)]
    hi, lo = xp.maximum(a, b), xp.minimum(a, b)
    lv = level[:, None]
    valid = inside & (hi >= PPM_MIN_HI * lv) & (hi <= lv / PPM_MIN_HI) & (hi >= PPM_MIN_RATIO * lo)
    return (a > b).astype(xp.uint8), valid


def search(fe: ModeSFront) -> tuple[list[dict], int]:
    """Preamble candidates and their PPM test; one message per preamble, no overlap. Returns (messages, candidates
    tried). Every message dict: sample (first preamble pulse, at 8 MSps), df, n_bits, n_valid, accepted (the
    verifier's PPM threshold), level (pulse half-chip energy) and snr_db (pulse level over the floor)."""
    xp = xp_of(fe.e)
    pos, level = _preamble_candidates(fe)
    n_cand = int(pos.shape[0])
    if n_cand == 0:
        return [], 0
    if n_cand > MAX_CANDIDATES:                        # keep the strongest (a capture full of pulses)
        top = xp.argsort(-level)[:MAX_CANDIDATES]
        top = xp.sort(top)
        pos, level = pos[top], level[top]
        n_cand = MAX_CANDIDATES
    bits, valid = _ppm(fe, pos, level)
    df = (bits[:, :5].astype(xp.int64) * xp.asarray(np.array([16, 8, 4, 2, 1]))[None, :]).sum(axis=1)
    cum = xp.cumsum(valid.astype(xp.int32), axis=1)
    n_bits = xp.where(df >= 16, N_LONG, N_SHORT)
    n_valid = xp.where(df >= 16, cum[:, N_LONG - 1], cum[:, N_SHORT - 1])
    pos_h, df_h, nb_h, nv_h, lv_h = (to_host(v) for v in (pos, df, n_bits, n_valid, level))
    plaus = np.isin(df_h, MODES_DF_PLAUSIBLE)
    worth = plaus & (nv_h >= 0.75 * nb_h)               # handed to stage 3 (CRC); accepted ones count here
    out: list[dict] = []
    busy_until = -1
    for j in np.flatnonzero(worth):
        p = int(pos_h[j])
        if p < busy_until or (out and p - out[-1]["sample"] < BIT):
            continue
        nb, nv = int(nb_h[j]), int(nv_h[j])
        acc = nv >= nb - (MAX_BAD_LONG if nb == N_LONG else MAX_BAD_SHORT)
        out.append({"sample": p, "df": int(df_h[j]), "n_bits": nb, "n_valid": nv, "accepted": bool(acc),
                    "level": float(lv_h[j]), "snr_db": round(10 * math.log10(max(float(lv_h[j]) / fe.floor, 1e-12)), 1)})
        if acc:
            busy_until = p + DATA_OFFSET + nb * BIT
    return out, n_cand


def carrier_offset(fe: ModeSFront, msgs: list[dict]) -> float:
    """Mean discriminator over the pulse samples of the accepted messages (energy-weighted), Hz."""
    acc = [m for m in msgs if m["accepted"]][:64]
    if not acc:
        return 0.0
    xp = xp_of(fe.y)
    n = fe.n
    idx = np.concatenate([np.arange(m["sample"], min(m["sample"] + DATA_OFFSET + m["n_bits"] * BIT, n - 1)) for m in acc])
    ix = xp.asarray(idx)
    z = fe.y[ix + 1] * xp.conj(fe.y[ix])
    w = fe.m[ix]
    thr = 0.25 * float(np.median([m["level"] for m in acc])) / HALF
    zz = xp.where(w >= thr, z, 0).sum()
    return float(np.angle(complex(to_host(zz)))) * fe.fs / (2 * np.pi)


def msg_offsets_hz(fe: ModeSFront, msgs: list[dict]) -> list[float]:
    """Each message's carrier relative to the cut's centre: carrier_offset's energy-weighted discriminator over the
    samples of that message alone (fe.f_off when none is above its threshold); one gather, one transfer."""
    if not msgs:
        return []
    xp = xp_of(fe.y)
    n = fe.n
    spans = [(int(m["sample"]), min(int(m["sample"]) + DATA_OFFSET + int(m["n_bits"]) * BIT, n - 1)) for m in msgs]
    lens = np.array([max(b - a, 0) for a, b in spans], dtype=np.int64)
    if not lens.sum():
        return [float(fe.f_off)] * len(msgs)
    idx = np.concatenate([np.arange(a, a + ln) for (a, _), ln in zip(spans, lens)])
    thr = np.repeat(np.array([0.25 * float(m["level"]) / HALF for m in msgs]), lens)
    ix = xp.asarray(idx)
    z = xp.where(fe.m[ix] >= xp.asarray(thr), fe.y[ix + 1] * xp.conj(fe.y[ix]), 0)
    zs = to_host(z).astype(np.complex128)
    out = []
    pos = 0
    for ln in lens.tolist():
        zz = complex(zs[pos: pos + ln].sum()) if ln else 0j
        pos += ln
        out.append(float(np.angle(zz)) * fe.fs / (2 * np.pi) if zz != 0 else float(fe.f_off))
    return out


def msg_events(fe: ModeSFront, msgs: list[dict], fc: float, kind: str = "message", log10_p: float | None = None,
               bits: list[float] | None = None, stats: list[dict] | None = None) -> list:
    """One Event per message: its preamble and data block, its carrier (msg_offsets_hz), OCCUPIED_HZ wide."""
    out = []
    for j, (m, f) in enumerate(zip(msgs, msg_offsets_hz(fe, msgs))):
        a = int(m["sample"])
        b = max(min(a + DATA_OFFSET + int(m["n_bits"]) * BIT, fe.n), a + 1)
        out.append(span_event(a / fe.fs, b / fe.fs, fc + f, OCCUPIED_HZ, kind, log10_p=log10_p,
                              bits=float(bits[j]) if bits is not None else 0.0, stats=dict(stats[j]) if stats else {}))
    return out


class ModeSVerifier(Verifier):
    """Mode S replies / 1090ES squitters: four-pulse preamble and a valid PPM data block."""

    waveform_id = WAVEFORM_ID
    name = "Mode S / ADS-B 1090ES"
    bandwidth_hz = 4e6
    oversample = 2.0
    centre_rule = "fixed:1090e6"
    min_snr_db = 6.0
    signature = ("8 us preamble (0.5 us pulses at 0, 1, 3.5, 4.5 us, quiet between) followed by a pulse-position data "
                 f"block at 1 Mbit/s: per bit exactly one half chip carries the pulse (<= {MAX_BAD_SHORT} / {MAX_BAD_LONG} "
                 "failing bits of 56 / 112), DF plausible")
    false_alarm = (f"union bound over the preamble candidates N: P(>= k messages) <= (N q)^k / k!, q = P(Bin(n, {P_BIT}) >= "
                   f"n - max_bad) = 10^{LOG10_Q:.1f} (short message; long 10^{LOG10_Q_LONG:.1f}); per-bit PPM pass rate "
                   "measured 0.26 on noise (250 candidates, 75 seeds) and <= 0.30 on the other waveforms' frames at 20 dB, "
                   "none accepted; DF plausibility not counted")
    sources = ("ICAO Annex 10 Vol IV 3.1.2.1", "RTCA DO-260B", "dump1090 mode_s.c")

    evidence_form = "events"            # one event per accepted message (its 64-176 us, its carrier), term LOG10_Q

    def bound_events(self, events, search):
        """(N q)^k / k! over these k messages, N the preamble candidates of the whole search: the base Poisson form over
        their equal terms LOG10_Q, computed as log10_poisson_tail(log10 N + LOG10_Q, k) (the same figure to the last bit)."""
        if not events:
            return None
        return log10_poisson_tail(math.log10(max(search.get("n", 1), 1)) + LOG10_Q, len(events))

    def verify_iq(self, iq, fs, fc):
        fe = front_end(iq, fs)
        msgs, n_cand = search(fe)
        acc = [m for m in msgs if m["accepted"]]
        k = len(acc)
        events = msg_events(fe, acc, fc, log10_p=LOG10_Q)
        size = {"n": max(n_cand, 1)}
        # (N q)^k / k! = log10_poisson_tail(log10 N + LOG10_Q, k): bound_events of all the accepted messages
        pfa = self.bound_events(events, size) if k else None
        f_off = carrier_offset(fe, msgs) if k else 0.0
        fe.f_off = f_off
        dfs: dict[int, int] = {}
        for m in acc:
            dfs[m["df"]] = dfs.get(m["df"], 0) + 1
        meas = {"carrier_offset_hz": round(f_off), "messages": k, "candidates": n_cand, "df_counts": dfs,
                "chip_rate_hz": 2e6, "bit_rate_hz": 1e6,
                "ppm_valid_frac": (round(float(np.mean([m["n_valid"] / m["n_bits"] for m in acc])), 3) if acc else None),
                "pulse_snr_db": (float(np.median([m["snr_db"] for m in acc])) if acc else None)}
        if k:
            ev = (f"{k} Mode S messages with preamble + valid PPM (" + ", ".join(f"DF{d} x{c}" for d, c in sorted(dfs.items()))
                  + f") among {n_cand} preamble candidates, log10 Pfa {pfa:.1f}")
        else:
            ev = f"no PPM-valid message after {n_cand} preamble candidates"
        return self.result(pfa, score=float(k), evidence=ev, measurements=meas,
                           handoff={"messages": msgs, "candidates": n_cand, "_front_end": fe}, events=events, search=size)


VERIFIER = ModeSVerifier()
