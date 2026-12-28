"""AX.25 packets at 9600 bit/s through the G3RUH scrambler, signature: what only that scrambler turns back into HDLC. A run of flags, or a flag and an amateur address field.

  carriers   the keyed stretches of the channel and their discriminator output (nacw.core.dsp.nbfm)
  bits       two-level FSK, low-passed, read at eight bit phases about the stretch's mean frequency
  line       descrambled (each bit plus the ones 12 and 17 before it) and NRZI undone, which is one sum of six bits: x[n] = 1 + s[n] + s[n-1] + s[n-12] + s[n-13] + s[n-17] + s[n-18].
             The number of terms is even: the polarity of the discriminator cancels and is no second hypothesis
  signature  a) a flag and the address field behind it, as for aprs_ax25_1200 (twelve characters of a call sign's alphabet, at most MAX_BAD wrong, the first address not the last)
             b) RUN flags or more one behind the other: the transmitter's key-up delay, or a downlink's fill between frames

False alarm. a) 2^-8 x 1/2 x the binomial tail of twelve characters at 37 / 256, the tier charged 3; b) 2^-8k for k flags in a row; either charged 2 for there being two kinds. N = bits x
phases of all stretches. The bound is that of the best single event times N: a record that repeats itself (periodic noise) repeats a chance find, so finds are not multiplied.
Structure. A line that descrambles to flags is either periodic in 8 bits (a tone of 1200 Hz and its like) or that plus the scrambler's own sequence of period 131,071: the first is
refused, the second is the scrambler. An address of all spaces, of zeros or of fewer than MIN_KINDS different characters is refused: a constant octet makes it.

Not read: IL2P (no scrambler, its own sync word), FX.25, frames that share the 0 between two flags, frames longer than the 256 octets of AX.25's default N1.
Sources: J. Miller G3RUH, "9600 Baud Packet Radio Modem Design" (polynomial, deviation, spectrum); AX.25 2.2 sections 3.1 to 3.12; the catalogue record packet_9600_g3ruh.
"""
from __future__ import annotations

import math

import numpy as np

from ...core.backend import to_host, xp_of
from ...core.dsp import hdlc, nbfm
from ...core.dsp._util import fft_len, fft_of
from ...core.dsp.ax25 import CALL, CHARS, MAX_BAD, MAX_BYTES, MIN_BYTES
from ...core.dsp.ax25 import frame_log10_p as address_log10_p
from ...core.events import span_event
from ...core.extent import NOT_STATED, STANDARD, Extent
from ..base import LOG10_2, Verifier

WAVEFORM_ID = "packet_9600_g3ruh"

BAUD = 9600.0
PHASES = 8
TAPS = (1, 12, 13, 17, 18)
MEMORY = 18                                    # bits before the first one that can be read
RUN = 6
MIN_KINDS = 3
MIN_S = 0.015
HALF_HZ, AUDIO_HZ = 9.0e3, 6.0e3               # the article's receive filter: 6 kHz
OCCUPIED_HZ = 16e3


def frame_log10_p(bad: int) -> float:
    return address_log10_p(bad) + LOG10_2


def run_log10_p(k: int) -> float:
    return (1 - 8 * k) * LOG10_2


def soft_bits(a: nbfm.NbfmRows) -> tuple:
    """(soft (S * PHASES, K) Hz about the stretch's mean frequency, count, t0 of bit 0): one row a stretch and phase. The clock is the nominal one."""
    xp = xp_of(a.audio)
    S, N = a.audio.shape
    M = fft_len(N + 64, real=True)
    L = fft_len(int(math.ceil(M * PHASES * BAUD / a.fa)), real=True)
    L += L % 2
    F = fft_of(a.audio)
    A = F.rfft(a.audio, M, axis=1)
    B = xp.zeros((S, L // 2 + 1), dtype=A.dtype)
    k = min(A.shape[1], L // 2 + 1)
    B[:, :k] = A[:, :k]
    y = F.irfft(B, L, axis=1) * np.float32(L / M)
    fy = a.fa * L / M
    K = max(int(math.ceil((a.t1 - a.t0).max() * BAUD)), 1)
    t = (a.t0[:, None, None] + (np.arange(PHASES)[None, :, None] / PHASES + 0.5 + np.arange(K)[None, None, :]) / BAUD) * fy
    i = np.minimum(np.floor(t).astype(np.int64), L - 2)
    f = xp.asarray((t - i).astype(np.float32))
    r = xp.arange(S)[:, None, None]
    j = xp.asarray(i)
    v = y[r, j] * (1 - f) + y[r, j + 1] * f
    count = np.clip(np.floor((a.t1 - a.t0)[:, None] * BAUD - np.arange(PHASES)[None, :] / PHASES).astype(np.int64), 0, K)
    return v.reshape(S * PHASES, K).astype(xp.float32), count.reshape(-1), (a.t0[:, None] + np.arange(PHASES)[None, :] / PHASES / BAUD).reshape(-1)


def descrambled(s):
    """(R, K - MEMORY) uint8 of the line bits s (R, K): scrambler and NRZI undone; bit j belongs to line bit j + MEMORY."""
    K = s.shape[1]
    x = s[:, MEMORY:] ^ 1
    for d in TAPS:
        x = x ^ s[:, MEMORY - d: K - d]
    return x


def flag_runs(bits, line, count) -> list:
    """[(row, first bit, flags)] of every RUN or more flags in a row whose line does not itself repeat after 8 bits."""
    xp = xp_of(bits)
    R, K = bits.shape
    if K < 8 * RUN:
        return []
    bad = xp.zeros((R, K - 7), dtype=xp.uint8)
    for j, v in enumerate(hdlc.FLAG):
        bad |= bits[:, j: K - 7 + j] ^ v
    n = K - 8 * RUN + 1
    any_bad = bad[:, :n].copy()
    for k in range(1, RUN):
        any_bad |= bad[:, 8 * k: 8 * k + n]
    rw, ps = (to_host(v).astype(np.int64) for v in xp.nonzero(any_bad == 0))
    ok = ps + 8 * RUN <= count[rw]
    rw, ps = rw[ok], ps[ok]
    order = np.lexsort((ps, ps % 8, rw))
    rw, ps = rw[order], ps[order]
    if not len(rw):
        return []
    new = np.r_[True, (rw[1:] != rw[:-1]) | (np.diff(ps) != 8)]
    a = np.flatnonzero(new)
    k = np.diff(np.r_[a, len(ps)]) + RUN - 1
    rw, ps = rw[a], ps[a]
    same = xp.concatenate([xp.zeros((R, 1), dtype=xp.int32), xp.cumsum(line[:, 8:] == line[:, :-8], axis=1, dtype=xp.int32)], axis=1)
    e = np.minimum(ps + MEMORY + 8 * k - 8, same.shape[1] - 1)
    share = to_host(same[xp.asarray(rw), xp.asarray(e)] - same[xp.asarray(rw), xp.asarray(ps)]) / np.maximum(e - ps, 1)
    return [(int(r), int(p), int(n)) for r, p, n, q in zip(rw, ps, k, share) if q < 0.9]


def search(X, fs: float) -> tuple:
    """(stretches, [frames of each stretch], [flag runs of each stretch], bit places searched per stretch). A frame as in aprs_ax25_1200; a run: {t0, t1, flags}."""
    a = nbfm.nbfm_rows(X, fs, min_s=MIN_S, half_hz=HALF_HZ, audio_hz=AUDIO_HZ, grow_s=nbfm.TRACK_S)
    S = len(a)
    frames, runs = [[] for _ in range(S)], [[] for _ in range(S)]
    if not S:
        return a, frames, runs, np.zeros(0)
    soft, count, t0 = soft_bits(a)
    xp = xp_of(soft)
    count = np.maximum(count - MEMORY, 0)
    places = count.reshape(S, PHASES).sum(axis=1).astype(float)
    if soft.shape[1] <= MEMORY + 8 * RUN:
        return a, frames, runs, places
    line = (soft > 0).astype(xp.uint8)
    bits = descrambled(line)
    for r, p, k in sorted(flag_runs(bits, line, count), key=lambda h: -h[2]):
        t = float(t0[r] + (p + MEMORY) / BAUD)
        q = {"t0": t, "t1": t + 8 * k / BAUD, "flags": k}
        if all(q["t0"] >= o["t1"] or q["t1"] <= o["t0"] for o in runs[r // PHASES]):
            runs[r // PHASES].append(q)
    f = hdlc.frames(bits, count, MIN_BYTES, MAX_BYTES, open_ended=True)
    if not len(f):
        return a, frames, runs, places
    c = f.octets[:, CHARS]
    kinds = (np.diff(np.sort(c, axis=1), axis=1) != 0).sum(axis=1) + 1
    keep = np.flatnonzero(((~CALL[c]).sum(axis=1) <= MAX_BAD) & (f.octets[:, 6] & 1 == 0) & (kinds >= MIN_KINDS) & (c[:, 0] != 0x40) & (c[:, 6] != 0x40))
    if not len(keep):
        return a, frames, runs, places
    # how open the eye is over each frame, to choose among the phases before any check is looked at
    mag = xp.concatenate([xp.zeros((soft.shape[0], 1)), xp.cumsum(xp.abs(soft), axis=1, dtype=xp.float64)], axis=1)
    r_x = xp.asarray(f.row[keep])
    eye = to_host(mag[r_x, xp.asarray(f.end[keep] + MEMORY)] - mag[r_x, xp.asarray(f.start[keep] + MEMORY)]) / (f.end[keep] - f.start[keep])
    hits = []
    for i, q in zip(keep, eye):
        r = int(f.row[i])
        hits.append({"stretch": r // PHASES, "t0": float(t0[r] + (f.start[i] + MEMORY) / BAUD), "t1": float(t0[r] + (f.end[i] + MEMORY) / BAUD), "bad": int((~CALL[c[i]]).sum()),
                     "octets": f.octets[i], "n": int(f.n_bytes[i]), "closed": bool(f.closed[i]), "ok": bool(f.fcs_ok[i]), "eye": float(q)})
    hits.sort(key=lambda h: (h["stretch"], h["t0"]))
    group: list[dict] = []
    for h in hits + [None]:
        if group and (h is None or h["stretch"] != group[0]["stretch"] or h["t0"] - group[0]["t0"] > 4 / BAUD):
            group.sort(key=lambda g: (g["bad"], not g["closed"], -g["eye"]))
            best = next((k for k, g in enumerate(group) if g["ok"]), 0)          # the checks are looked at in this order: so many were tried
            frames[group[0]["stretch"]].append(dict(group[best], tries=best + 1, phases=len(group)))
            group = []
        if h is not None:
            group.append(h)
    for fr, ru in zip(frames, runs):                                             # the flags in front of a frame are that frame's
        for g in fr:
            mine = [q for q in ru if abs(q["t1"] - g["t0"]) < 4 / BAUD]
            g["flags"] = mine[0]["flags"] if mine else 1
            ru[:] = [q for q in ru if q not in mine]
    return a, frames, runs, places


class G3ruhVerifier(Verifier):
    """AX.25 frames and flags in 9600 bit/s FSK behind the scrambler 1 + X^12 + X^17."""

    waveform_id = WAVEFORM_ID
    name = "AX.25 packet, 9600 bit/s G3RUH FSK"
    bandwidth_hz = 25e3
    oversample = 2.0
    centre_rule = "box"
    min_snr_db = 0.0
    min_duration_s = 0.02
    extra_try = True
    signature = (f"after the descrambler 1 + X^12 + X^17 and NRZI at 9600 bit/s: an HDLC flag and an AX.25 address field (12 call-sign characters, at most {MAX_BAD} wrong, extension bit), or "
                 f"{RUN} or more HDLC flags in a row")
    false_alarm = ("the address field: 2^-8 x 1/2 x binomial tail of 12 characters at 37 / 256; k flags in a row: 2^-8k; x 2 kinds, over every bit place at 8 phases of the keyed stretches; the "
                   "best single event, repeats are not multiplied; polarity cancels in the descrambler")
    sources = ("J. Miller G3RUH, 9600 Baud Packet Radio Modem Design (AMSAT)", "AX.25 Link Access Protocol 2.2, 3.1 to 3.12")
    evidence_form = "events"
    extent = Extent(STANDARD, 15.6e3, "Carson: 2 x (3.0 kHz deviation + 4.8 kHz, half the bit rate)",
                    NOT_STATED, "frames and flags are placed; the key-up delay before them has no fixed length")
    occupied_hz = OCCUPIED_HZ
    rows_native = True
    row_bytes_factor = 40.0

    def verify_rows(self, X, fs, rows):
        from ...core.ble.rows import by_length, stack_rows
        out = [None] * len(rows)
        for n, ids in by_length(rows, X).items():
            for i, r in zip(ids, self._many(stack_rows(X, ids, n), fs, [rows[i].fc for i in ids])):
                out[i] = r
        return out

    def verify_iq(self, iq, fs, fc):
        return self._many(iq[None, :], fs, [fc])[0]

    def _many(self, X, fs, fcs):
        a, frames, runs, places = search(X, fs)
        per, idle, size = [[] for _ in fcs], [[] for _ in fcs], np.zeros(len(fcs))
        for s in range(len(a)):
            size[a.row[s]] += places[s]
            per[a.row[s]] += [(float(a.carrier[s]), g) for g in frames[s]]
            idle[a.row[s]] += [(float(a.carrier[s]), g) for g in runs[s]]
        return [self._result(fc, p, q, float(n)) for fc, p, q, n in zip(fcs, per, idle, size)]

    def _result(self, fc, hits, idle, places):
        size = {"n": max(places, 1.0)}
        if not hits and not idle:
            return self.result(None, evidence="no flags and no AX.25 address field behind the descrambler" + ("" if places else " (no carrier)"), events=[], search=size, handoff={"_frames": []})
        ev = [span_event(g["t0"], g["t1"], fc + f, OCCUPIED_HZ, "frame", log10_p=frame_log10_p(g["bad"]), stats={"bad_characters": g["bad"], "flags": g["flags"]}) for f, g in hits]
        fl = [span_event(g["t0"], g["t1"], fc + f, OCCUPIED_HZ, "flags", log10_p=run_log10_p(g["flags"]), stats={"flags": g["flags"]}) for f, g in idle]
        pfa = self.bound_events(ev + fl, size)
        meas = {"carrier_offset_hz": round((hits or idle)[0][0]), "frames": len(hits), "wrong_characters": sum(g["bad"] for _, g in hits), "flags_before": [g["flags"] for _, g in hits][:8],
                "flag_runs": [g["flags"] for _, g in idle][:8]}
        return self.result(pfa, score=float(len(hits) + len(idle)), evidence=(f"{len(hits)} AX.25 address fields behind a flag ({12 * len(hits) - meas['wrong_characters']} of {12 * len(hits)} "
                           f"characters of a call sign's alphabet) and {len(idle)} runs of flags (longest {max([g['flags'] for _, g in idle], default=0)}) at 9600 bit/s behind the G3RUH scrambler, "
                           f"{size['n']:.0f} places, log10 Pfa {pfa:.1f}"), measurements=meas,
                           handoff={"_frames": [(f, g, e.log10_p) for (f, g), e in zip(hits, ev)]}, events=ev + fl, search=size)

    def bound_events(self, events, search):
        """The best single event times the places (module docstring); a frame counts by its address field or by the flags in front of it, whichever is the less likely."""
        ps = [min(e.log10_p, run_log10_p(e.stats["flags"]) if e.stats.get("flags", 0) >= RUN else 0.0) for e in events if e.log10_p is not None]
        return min(0.0, min(ps) + math.log10(max(search.get("n", 1.0), 1.0))) if ps else None


VERIFIER = G3ruhVerifier()
