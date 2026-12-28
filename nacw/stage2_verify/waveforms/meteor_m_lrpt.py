"""LRPT downlink of the Meteor-M weather satellites (137.1 and 137.9 MHz), signature: QPSK or offset QPSK of 72,000 symbols/s whose two axes are the two outputs of the CCSDS
convolutional code, and in what that code carries the attached sync marker every 1024 bytes.

Stage-2 verifier (conventions in nacw/stage2_verify/base.py); core/dsp/cqpsk.py reads the symbols, core/fec/ccsds.py holds the coding.
A frame lasts 113.8 ms, longer than a short look; the code is there in every symbol. Its two outputs obey one parity equation of ten bits at every step (c1 through the second
connection vector equals c2 through the first), in random bits a fair coin each time and all of them independent. So with g of n equations right the bound is Hoeffding's:

    log10 Pfa = log10 H - 2 n (g / n - 1/2)^2 / ln 10,     H = 4 carriers x (QPSK: 2 orders of the axes; offset QPSK: 2 orders x 2 pairings) x 2 senses = 48

(the sense: one axis inverted turns every equation round). 20 ms at 10 dB give 10^-30 to 10^-250. The bound is against bits that are not coded. Four things it does not cover are refused:
  * structure that favours the equations a little: over a long look 52 % right would do for the bound. At least RIGHT of them must be.
  * the same code at another rate: symbols taken at 72,000 a second agree with those of 70,000 or 80,000 for runs that hold whole equations. The line of the symbol clock is sought from
    0.6 to 1.4 times the rate; one elsewhere of OTHER_CLOCK times the power is refused, and over more than a frame a clock CLOCK off.
  * bits that repeat: a carrier, a tone or an idle pattern obeys many equations. The downlink is randomised, so its symbols are balanced and unlike themselves at lags of 1 to 64; a
    correlation above LIKE is refused.
  * another link with this code at this rate (it is a common one): a look long enough for two markers is refused if it shows none, or fewer than half of those due while the code is
    read with few errors. In a shorter look the code, the rate and the band are the evidence, and `markers` says 0.
The mode at 80,000 symbols/s, which interleaves the coded bits over 16 s, is not read.
Sources: CGMS 04, LRPT/AHRPT Global Specification 1.0 (1998): 3 (VCDU-ID), 4.5-4.8 (Reed-Solomon depth 4, randomiser, marker 1ACFFC1D, frame of 8192 bits, 72 kbit/s), 5.1.1 (code), 5.1.5
(QPSK, Gray mapping, root raised cosine 0.6); CCSDS 131.0-B-5 3.3, 4.3, 9.3, 10.4; WMO OSCAR (137.1, 137.9, 137.9125 MHz, 150 kHz); URSI GASS 2026 paper 0572 (offset QPSK and NRZ-M of the
satellites in use).
"""
from __future__ import annotations

import math

import numpy as np

from ...core.backend import to_host, xp_of
from ...core.dsp import cqpsk
from ...core.extent import STANDARD, STRETCH, Extent
from ...core.fec import ccsds
from ..base import VERIFY_MAX_LOG10_PFA, Verifier

WAVEFORM_ID = "meteor_m_lrpt"
RATE = 72e3
ROLL = 0.6
OCCUPIED_HZ = RATE * (1 + ROLL)
REACH_HZ = 5000.0                   # 3.4 kHz of Doppler shift, the rest for the receiver's oscillator or the box
CHANNELS = (137.1e6, 137.9e6, 137.9125e6)
CARRIERS = len(CHANNELS) + 1        # the box's own centre where it holds none of them
WAYS = {"QPSK": ((0, 1, 0), (1, 0, 0)), "OQPSK": ((0, 1, 0), (1, 0, 0), (0, 1, 1), (1, 0, 1))}      # (axis of c1, axis of c2, the in-phase axis one symbol later)
HYPOTHESES = 2 * CARRIERS * sum(len(w) for w in WAYS.values())
LAGS = 64
LIKE = 0.3                          # correlation of an axis with itself or the other: randomised bits over 1,400 symbols stay below 0.13
OTHER_CLOCK = 4.0                   # 15 ms of the downlink at 2 dB stay below 3.3, 20 ms below 2.0; the same frames at 57.6 to 80 thousand symbols/s that pass the code reach 9.6 and more
CLOCK = 300e-6
FRAME_BITS = 8 * ccsds.FRAME
PIECE_S, STEP_S = 0.4, 0.28         # a longer look is read in pieces, each at its own carrier (it drifts by 45 Hz a second) and clock; every frame lies whole in one
ROWS = 32
MARKER_ERRORS = 2                   # of 32 bits
RIGHT = 0.54                        # of the equations at least: coded bits 11 % wrong, 0 dB, where Reed-Solomon frames end too (sweeps in noise: right in 0.52 of 18,711)
FEW_ERRORS = 0.05                   # coded bits wrong below which the decoder reads without error


def carriers(fc: float, bw: float) -> list:
    """Channels that a box holds or touches; its own centre where it holds none."""
    got = [c for c in CHANNELS[:2] if abs(c - fc) <= 0.5 * bw + REACH_HZ]
    if abs(fc - CHANNELS[2]) < 4e3:                     # drawn on the third, 12.5 kHz from the second
        got = [CHANNELS[2]]
    return got or [fc]


def likeness(a) -> float:
    """The largest correlation of two rows of +-1 (2, n) with themselves at lags of 1 to LAGS, with each other, and with a constant."""
    xp = xp_of(a)
    n = a.shape[1]
    v = [abs(float(x)) for x in to_host(a.mean(axis=1))]
    r = [xp.abs((a[:, :-k] * a[:, k:]).mean(axis=1)).max() for k in range(1, min(LAGS, n // 2) + 1)]
    r += [xp.abs((a[0, k:] * a[1, : n - k]).mean()) for k in range(9)] + [xp.abs((a[1, k:] * a[0, : n - k]).mean()) for k in range(1, 9)]
    return max(v + [float(to_host(xp.stack(r).max()))])


def log10_chance(good: float, n: int) -> float:
    """Hoeffding's bound for one side, over everything tried."""
    return min(0.0, math.log10(HYPOTHESES) - 2 * n * (good / n - 0.5) ** 2 / math.log(10)) if n > 0 else 0.0


def markers(bits) -> tuple:
    """((first place modulo a frame, sense, differential), places) of the frame grid with most markers in decoded bits (n,); (None, []) without one."""
    xp = xp_of(bits)
    best: tuple = (None, [])
    for diff in (0, 1):
        u = bits[1:] ^ bits[:-1] if diff else bits
        n = int(u.shape[0]) - 31
        if n < 1:
            break
        wrong = xp.zeros(n, dtype=xp.uint8)
        for j in range(32):
            wrong += u[j: j + n] ^ (ccsds.MARKER >> (31 - j) & 1)
        for sense in ((0,) if diff else (0, 1)):                      # the differential code reads the same either way up
            hit = to_host(xp.nonzero((wrong >= 32 - MARKER_ERRORS) if sense else (wrong <= MARKER_ERRORS))[0])
            for p in np.unique(hit % FRAME_BITS).tolist():
                at = hit[hit % FRAME_BITS == p].tolist()
                if len(at) > len(best[1]):
                    best = ((p, sense, diff), at)
    return best


def pieces(n: int, fs: float) -> tuple:
    """(first samples, length) of the pieces that n samples are read in."""
    size, step = int(PIECE_S * fs), int(STEP_S * fs)
    if n <= 1.25 * size:
        return [0], n
    m = -(-(n - size) // step)
    return [min(k * step, n - size) for k in range(m + 1)], size


def search(X, fs: float) -> list:
    """Per row of X (B, N): (its best reading: equations right, whether the sense is turned, their number, modulation, axis of c1, of c2, pairing, carrier in Hz, clock over the nominal one,
    the clock's line elsewhere), {modulation: (soft values in phase, in quadrature)}."""
    xp = xp_of(X)
    B = X.shape[0]
    copies, sps, f0 = cqpsk.front(X, fs, RATE, ROLL, REACH_HZ)
    tried: list = [[] for _ in range(B)]
    read = {}
    for mode, y, f in zip(("QPSK", "OQPSK"), copies, f0):
        I, Q, k = cqpsk.symbols(y, sps, mode == "OQPSK")
        read[mode] = (I, Q)
        k, other = to_host(k), to_host(cqpsk.elsewhere(y, sps, RATE, mode == "OQPSK"))
        hard = ((I < 0).astype(xp.uint8), (Q < 0).astype(xp.uint8))
        for a, b, late in WAYS[mode]:
            pair = (hard[0][:, 1:], hard[1][:, :-1]) if late else hard
            v = ccsds.parity(pair[a], pair[b])
            n = int(v.shape[1])
            for r, g in enumerate(to_host(v.sum(axis=1, dtype=xp.int64)).tolist()):
                tried[r].append((max(g, n - g), g < n - g, n, mode, a, b, late, float(f[r]), float(k[r]), float(other[r])))
    return [(max(t, key=lambda q: q[0] / q[2]), {m: (x[0][r], x[1][r]) for m, x in read.items()}) for r, t in enumerate(tried)]


class MeteorLrptVerifier(Verifier):
    """The convolutional code in every symbol, the marker once a frame."""

    waveform_id = WAVEFORM_ID
    name = "Meteor-M LRPT downlink, 72,000 symbols/s"
    bandwidth_hz = 150e3
    oversample = 2.0
    centre_rule = "box"                                                       # (centres: the channels in it)
    min_snr_db = 0.0
    min_duration_s = 0.01
    signature = "QPSK or offset QPSK at 72,000 symbols/s whose axes obey the parity of the rate-1/2 K = 7 code (171, 133) at every symbol, with the marker 1ACFFC1D every 8192 bits of it"
    false_alarm = "Hoeffding's bound on fair coins, one a symbol, over 48 hypotheses (carriers, modulation, order and pairing of the axes, sense); symbols that repeat are refused"
    sources = ("CGMS 04 LRPT/AHRPT Global Specification 1.0, 3, 4.5-4.8, 5.1", "CCSDS 131.0-B-5 3.3, 4.3, 9.3, 10.4", "WMO OSCAR (channels, 150 kHz)", "URSI GASS 2026 paper 0572 (offset QPSK, NRZ-M)")
    evidence_form = "window"
    extent = Extent(STANDARD, OCCUPIED_HZ, "72,000 symbols/s x (1 + 0.6), CGMS 04 5.1.5", STRETCH, "sent without a pause through a pass")
    occupied_hz = OCCUPIED_HZ
    all_channels = True
    rows_native = True
    row_bytes_factor = 24.0

    def centres(self, em, cand=None):
        return carriers(em.fc, em.bw)

    def verify_rows(self, X, fs, rows):
        from ...core.ble.rows import by_length, stack_rows
        out = [None] * len(rows)
        for n, ids in by_length(rows, X).items():
            for i, r in zip(ids, self._many(stack_rows(X, ids, n), fs)):
                out[i] = r
        return out

    def verify_iq(self, iq, fs, fc):
        return self._many(iq[None, :], fs)[0]

    def _many(self, X, fs):
        starts, size = pieces(X.shape[1], fs)
        if len(starts) == 1:
            return [self._whole([(0.0, self._one(*r))]) for r in search(X, fs)]
        rows = xp_of(X).concatenate([X[:, s: s + size] for s in starts])
        got = []
        for a in range(0, rows.shape[0], ROWS):                              # (memory: a row is read at 8 samples a symbol, twice)
            got += [self._one(*r) for r in search(rows[a: a + ROWS], fs)]
        B = X.shape[0]
        return [self._whole([(s / fs, got[i * B + r]) for i, s in enumerate(starts)]) for r in range(B)]

    def _whole(self, parts):
        """One result from those of the pieces: the best one's, its bound paid for the choice; every piece that stands on its own goes on to stage 3."""
        good = [(t, r) for t, r in parts if r.verified]
        t, best = min(good or parts, key=lambda q: 0.0 if q[1].log10_pfa is None else q[1].log10_pfa)
        lp = None if best.log10_pfa is None else min(0.0, best.log10_pfa + math.log10(len(parts)))
        h = {"_pieces": [(u, r.handoff) for u, r in good]} if good else {}
        said = best.evidence + (f"; {len(good)} of {len(parts)} pieces of {PIECE_S:g} s" if len(parts) > 1 else "")
        return self.result(lp, score=best.score, evidence=said, measurements=dict(best.measurements), handoff=h)

    def _one(self, best, read):
        good, turned, n, mode, a, b, late, f0, clock, other = best
        xp = xp_of(read[mode][0])
        lp = log10_chance(good, n)
        wrong = 0.5 * (1 - max(2 * good / n - 1, 0.0) ** 0.1)
        meas = {"carrier_offset_hz": round(f0), "modulation": mode, "code_right": round(good / n, 3), "coded_bit_errors": round(wrong, 3), "other_clock": round(other, 3)}
        said = f"{mode} at 72 ksym/s: {good} of {n} equations of the K = 7 code right"
        if good < RIGHT * n:                                                 # a look below 0 dB, or something structured that is right a little too often
            lp = 0.0
        if lp > VERIFY_MAX_LOG10_PFA:
            return self.result(lp if lp < 0 else None, score=good / n, evidence=said, measurements=meas)
        if other > OTHER_CLOCK or n > FRAME_BITS and abs(clock - 1) > CLOCK:
            return self.result(None, score=good / n, evidence=said + f", but its symbol clock is another (line elsewhere {other:.1f} times the one at 72 kHz, clock off by {1e6 * (clock - 1):.0f} ppm)", measurements=meas)
        I, Q = read[mode]
        ax = (I[1:], Q[:-1]) if late else (I, Q)
        like = likeness(xp.stack([xp.where(v < 0, -1.0, 1.0).astype(xp.float32) for v in (ax[0], ax[1])]))
        if like > LIKE:
            return self.result(None, score=good / n, evidence=said + f", but its symbols repeat (correlation {like:.2f}): a carrier, a tone or an idle pattern", measurements=meas)
        soft = xp.stack([-ax[a] if turned else ax[a], ax[b]], axis=-1)
        soft = (soft / xp.maximum(xp.abs(soft).mean(), 1e-30)).astype(xp.float32)
        bits = ccsds.decode(soft[None])[0]
        grid, at = markers(bits)
        due = (len(bits) - 32) // FRAME_BITS                               # at least so many stand in the look, wherever it begins
        meas.update(symbol_rate_hz=round(RATE * clock, 1), markers=len(at), markers_due=due)
        if due >= 2 and (not at or 2 * len(at) < due and wrong < FEW_ERRORS):
            return self.result(None, score=good / n, evidence=said + f", but {len(at)} markers where {due} are due: another link with this code", measurements=meas)
        return self.result(lp, score=good / n, evidence=said + f", {len(at)} sync markers on one frame grid ({due} due), log10 Pfa {lp:.0f}", measurements=meas,
                           handoff={"_bits": bits, "_grid": grid, "_at": at, "_measured": dict(meas)})


VERIFIER = MeteorLrptVerifier()
