"""Keyed frames that repeat themselves at 433.92 MHz (remote controls and weather, temperature and contact sensors), signature: an on-off-keyed train of pulses on a constant grid
that sends one frame of a listed length three or more times, the copies equal bit for bit. **That is all it proves: a keyed frame, repeated.** A gate remote or an alarm fob of 32, 40 or 48 bits verifies as a sensor does (30 of 30, audit of
2026-12-28), so name, signature and evidence say "remote control or sensor"; the id keeps its old name.

These devices have no common standard; what they share is the physical layer FCC rule 15.231(e) and a very cheap transmitter lead to: a keyed carrier, one
bit per pulse and gap, a frame of 32 to 88 bits, copies of the same frame a few milliseconds apart, then silence for ten seconds or more.

  front_end(iq, fs)   200 kSa/s, 70 kHz filter, carrier centring on what is above the noise, 9 kHz filter, envelope (nacw.core.dsp.fsk)
  transmissions(e)    stretches with pulses, gaps up to 12 ms bridged, >= 40 ms
  slice_burst(e)      on and off level, crossings of the middle with hysteresis: the pulse and gap widths
  frames_of(...)      three codings, each read off the burst itself:
                        PWM  pulse + gap constant, the pulse short or long (long = 1)
                        PPM  pulse constant, the gap short or long (long = 1)
                        MC   Manchester: pulses and gaps of one or two half bits (high first = 1); its copies follow without a gap, 65 bits each
                      every symbol within GRID_TOL of its class; whatever does not fit (sync pulses, packet gaps) parts one frame from the next
  search_fsk(iq, fs)  the one published format that is not keyed (Inkbird ITH-20R: 2-FSK, 10 kbit/s, one frame a report): discriminator, bit means at ten phases, the last
                      preamble octet, sync 2DD4 and the constant octets D3 91 0F (48 bits, at most 2 wrong and none of them in the constant octets, either polarity)
  VERIFIER            verified when three frames of a published length (LENGTHS) of one burst are equal

The FSK format is verified by its 48 bits: N P(at most 2 wrong), N every bit position, phase and polarity. AA 2DD4 is also
the default sync of a common radio chip, so other links send it: against those only the 24 constant bits speak, and the bound is never better than 2^-24 times the syncs
found. The keyed and the FSK bound are never added to one another.

The bound. Equal copies of one frame are one frame: the evidence is ONE agreement of its bits, however often it is sent. A bit of an unrelated frame agrees by
chance with the collision probability q of the frame's own statistics, the larger of the independent and of the first-order (previous bit known) figure, so a
constant, a square wave or a frame of nearly equal bits gives nothing. p = q^L, times every pair of frames compared, in each coding, and two masks: the whole
frame, or all but its first and last octet (stations that number their copies in the first octet change the checksum in the last). A frame that is
periodic (equal to itself shifted by 1 to 16 bits) is refused. The same frame in a later transmission adds nothing.

What it cannot say: a device that is not a sensor and repeats a frame of one of these lengths on such a grid looks the same. LENGTHS leaves out every length no
sensor is published with (24 and 25 bits among them), and no more can be done without a check: only stage 3 names a sensor format. The level by the repeats alone
is VERIFIED, as "433 MHz keyed frame, repeated (remote control or sensor)", never a format and never a kind of device.
"""
from __future__ import annotations

import math

import numpy as np

from ...core.backend import to_host
from ...core.dsp.fsk import fsk_front_end
from ...core.extent import FRAMES, NOT_STATED, Extent
from ...core.types import Event
from ..base import Verifier, LOG10_2, log10_pattern_p, poisson_bound

WAVEFORM_ID = "sensor_telemetry_433"
FS = 200e3
LENGTHS = (32, 36, 37, 40, 41, 42, 44, 48, 52, 56, 64, 65, 72, 73, 74, 80, 88)      # bits of the published sensor frames (docs/catalog/06: acurite_433, lacrosse_tx141_433, consumer_433_sensors_misc)
MIN_COPIES = 3
GRID_TOL = 0.4                     # a width lies within this share of (long - short) of its class ...
CONST_TOL = 0.2                    # ... and the constant part (period of PWM, pulse of PPM) within this share of itself
RATIO = (1.4, 3.6)                 # long / short
PULSE_S = (120e-6, 2.6e-3)         # pulses these sensors use
MAX_PERIODIC = 0.9
POST_CUT = 9e3                     # Hz: a 200 us pulse keeps its width at half height
GLITCH_S = 60e-6                   # a pulse or a gap shorter than this is noise on an edge
GAP_S, MIN_LEN_S = 12e-3, 40e-3    # the longest gap inside a transmission (packet gaps up to 9 ms), the shortest transmission
MC_BITS, MC_COPIES = 65, 3          # the one published format whose copies follow without a gap (docs/catalog/06, ambient_f007th_433; github.com/floone/weathermon)
HALF_S = (0.35e-3, 0.65e-3)        # its half bit, 0.48 to 0.5 ms
FSK_WORD, FSK_RATE = 0xAA2DD4D3910F, 10e3      # preamble end, sync, three constant octets; bit/s
FSK_FRAME = 144                    # bits after the sync: 3 constant octets, 13 of content, CRC-16
FSK_MAX_ERR, FSK_PHASES = 2, 10
FSK_MIN_SHIFT = 5e3                # Hz between the two levels of the bit means (the deviation is not published)
FSK_LOG10_P = log10_pattern_p(48, FSK_MAX_ERR)
MASKS = 2                          # the whole frame; without its first and last octet
OCCUPIED_HZ = 20e3                 # an event's band for attribution: the first two lobes of a 200 us pulse


def front_end(iq, fs: float):
    return fsk_front_end(iq, fs, FS, pre_cut=70e3, smooth_s=0.5e-3, min_len_s=40e-3, gap_s=12e-3, post_cut=POST_CUT, envelope=True)


def transmissions(e: np.ndarray) -> list[tuple[int, int]]:
    """Stretches of the filtered envelope that hold pulses with no gap above GAP_S: three times the rms of the noise, which is read off the lowest fifth (Rayleigh)."""
    if len(e) < 256:
        return []
    k = np.flatnonzero(e > max(3.0 * float(np.percentile(e, 20)) / 0.472, 0.05 * float(e.max())))
    if not len(k):
        return []
    c = np.flatnonzero(np.diff(k) > GAP_S * FS)
    a, b = k[np.concatenate([[0], c + 1])], k[np.concatenate([c, [len(k) - 1]])] + 1
    return [(int(i), int(j)) for i, j in zip(a, b) if j - i >= MIN_LEN_S * FS]


def slice_burst(e: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """(rising, falling) sample positions of the pulses of one burst's envelope; None where it is not keyed."""
    if len(e) < 64:
        return None
    on = float(np.percentile(e, 95))
    low = e[e < 0.5 * on]
    if len(low) < 0.2 * len(e):                      # a constant envelope is not keyed
        return None
    off = float(np.median(low))
    thr, h = 0.5 * (on + off), 0.12 * (on - off)
    known = np.where(e > thr + h, 1, np.where(e < thr - h, 0, -1))
    known[0] = known[-1] = 0
    i = np.maximum.accumulate(np.where(known >= 0, np.arange(len(e)), 0))
    x = known[i].astype(np.int8)
    for v in (0, 1):                                 # first the notches in a pulse, then the spikes in a gap
        d = np.flatnonzero(np.diff(x)) + 1
        for a, b in zip(d[:-1], d[1:]):
            if x[a] == v and b - a < GLITCH_S * FS:
                x[a:b] = 1 - v
    d = np.diff(x)
    return np.flatnonzero(d == 1) + 1, np.flatnonzero(d == -1) + 1


def _classes(v: np.ndarray) -> tuple[float, float] | None:
    """The short and the long width of a set that has two; None where it has one or is spread."""
    if len(v) < 8:
        return None
    mid = 0.5 * (np.percentile(v, 5) + np.percentile(v, 95))
    a, b = v[v <= mid], v[v > mid]
    if len(a) < 2 or len(b) < 2:
        return None
    s, l = float(np.median(a)), float(np.median(b))
    return (s, l) if RATIO[0] <= l / s <= RATIO[1] else None


def _runs(ok: np.ndarray) -> list[tuple[int, int]]:
    d = np.flatnonzero(np.diff(np.concatenate([[0], ok.astype(np.int8), [0]])))
    return list(zip(d[::2].tolist(), d[1::2].tolist()))


def frames_of(p: np.ndarray, g: np.ndarray) -> list[dict]:
    """The frames of one burst in each coding it fits: p, g pulse and following gap in s (the last gap is the silence)."""
    out = []
    # PWM: the period is constant
    T = float(np.median(p + g))
    fit = np.abs(p + g - T) < CONST_TOL * T
    c = _classes(p[fit])
    if c and PULSE_S[0] <= c[0] and c[1] <= PULSE_S[1]:
        s, l = c
        near = np.minimum(np.abs(p - s), np.abs(p - l)) < GRID_TOL * (l - s)
        fr = []
        for a, b in _runs(fit & near):
            if b < len(p) and near[b] and g[b] > T - p[b]:           # the last bit's gap runs into the packet gap
                b += 1
            fr.append((a, b))
        out.append({"coding": "PWM", "short": s, "long": l, "period": T, "frames": [((p[a:b] > 0.5 * (s + l)).astype(np.uint8), a, b) for a, b in fr]})
    # PPM: the pulse is constant
    w = float(np.median(p))
    fit = np.abs(p - w) < CONST_TOL * w + 20e-6
    if PULSE_S[0] <= w <= PULSE_S[1] and fit.mean() > 0.8:
        c = _classes(g[fit & (g < 3.6 * np.percentile(g, 10))])
        if c and c[0] > 0.8 * w:
            s, l = c
            near = np.minimum(np.abs(g - s), np.abs(g - l)) < GRID_TOL * (l - s)
            out.append({"coding": "PPM", "short": s, "long": l, "period": w + 0.5 * (s + l),
                        "frames": [((g[a:b] > 0.5 * (s + l)).astype(np.uint8), a, b) for a, b in _runs(fit & near)]})
    # Manchester: a pulse and a gap have their own short width (the receiver's threshold moves time from one to the other), together one bit
    c, k = _classes(p), _classes(g[g < 3.6 * np.percentile(g, 10)])
    if c and k and 2 * HALF_S[0] <= c[0] + k[0] <= 2 * HALF_S[1] and abs((c[1] + k[1]) / (c[0] + k[0]) - 2) < 0.4:
        T = c[0] + k[0]
        np_, ng = np.where(p > 0.5 * sum(c), 2, 1), np.where(g > 0.5 * sum(k), 2, 1)
        near = np.minimum(np.abs(p - c[0]), np.abs(p - c[1])) < GRID_TOL * (c[1] - c[0])
        nearg = np.minimum(np.abs(g - k[0]), np.abs(g - k[1])) < GRID_TOL * (k[1] - k[0])
        fr = []
        for a, b in _runs(near):
            for i, j in _runs(nearg[a:b]):
                i, j = a + i, min(a + j + 1, b)                      # the last pulse of a run may end in the silence
                ng_ = ng[i:j].copy()
                if not nearg[j - 1]:
                    ng_[-1] = 1
                chips = np.repeat(np.tile([1, 0], j - i), np.stack([np_[i:j], ng_], 1).ravel()).astype(np.uint8)
                rows = [chips[o:][: (len(chips) - o) // 2 * 2].reshape(-1, 2) for o in (0, 1)]
                bits = min(rows, key=lambda r: int(np.sum(r[:, 0] == r[:, 1])))
                for u, w in _runs(bits[:, 0] != bits[:, 1]):
                    if w - u >= MC_BITS * MC_COPIES:
                        fr += [(bits[u + q * MC_BITS: u + (q + 1) * MC_BITS, 0], i, j) for q in range((w - u) // MC_BITS)]
        out.append({"coding": "MC", "short": 0.5 * T, "long": T, "period": T, "frames": fr})
    return out


def log10_agreement(b: np.ndarray) -> float:
    """log10 P(an unrelated frame with this one's statistics equals it): 0 for a constant, a square wave or any short period."""
    b = np.asarray(b, dtype=np.int64)
    n = len(b)
    if n < 16:
        return 0.0
    for d in range(1, 17):
        if n - d >= 16 and np.mean(b[d:] == b[:-d]) >= MAX_PERIODIC:
            return 0.0
    p1 = b.mean()
    q = p1 * p1 + (1 - p1) ** 2
    q1 = 0.0
    for v in (0, 1):                                 # the next bit, the one before known
        nxt = b[1:][b[:-1] == v]
        if len(nxt):
            r = nxt.mean()
            q1 += len(nxt) / (n - 1) * (r * r + (1 - r) ** 2)
    return n * math.log10(max(q, q1))


def agreement(frames: list[np.ndarray]) -> dict | None:
    """The best set of MIN_COPIES or more equal frames of a published length: {bits, copies, log10_p, counter}."""
    best = None
    for L in LENGTHS:
        fr = [f for f in frames if len(f) == L]
        if len(fr) < MIN_COPIES:
            continue
        for counter in (False, True):
            if counter and L < 48:
                continue
            keys: dict[bytes, list] = {}
            for f in fr:
                k = f[8:-8] if counter else f
                keys.setdefault(k.tobytes(), []).append(f)
            top = max(keys.values(), key=len)
            if len(top) < MIN_COPIES:
                continue
            k = top[0][8:-8] if counter else top[0]
            lp = log10_agreement(k)
            if best is None or lp < best["log10_p"] - 1e-9:
                best = {"bits": L, "copies": len(top), "log10_p": lp, "counter": counter, "_key": k.tobytes()}
    return best


def search(fe) -> tuple[list[dict], int]:
    """One entry per keyed burst with frames, and the pairs of frames compared (codings and masks counted)."""
    e = to_host(fe.f)                                # one transfer: the envelope at 200 kSa/s
    out, n = [], 0
    for a, b in transmissions(e):
        a, b = max(a - 100, 0), min(b + 100, len(e))
        ed = slice_burst(e[a:b])
        if ed is None or len(ed[0]) < 32 * MIN_COPIES:
            continue
        up, dn = ed
        p, g = (dn - up) / FS, np.concatenate([up[1:] - dn[:-1], [b - a]]) / FS
        got = [c for c in frames_of(p, g) if c["frames"]]
        for c in got:
            k = sum(len(f) in LENGTHS for f, _, _ in c["frames"])
            n += MASKS * k * (k - 1) // 2
            c["agree"] = agreement([f for f, _, _ in c["frames"]])
        if not got:
            continue
        c = min(got, key=lambda c: (c["agree"]["log10_p"] if c["agree"] else 0.0, -max(len(f) for f, _, _ in c["frames"])))
        out.append(dict(c, t0=(a + int(up[0])) / FS, t1=(a + int(dn[-1])) / FS, on=np.stack([a + up, a + dn], 1) / FS))
    return out, n


def search_fsk(iq, fs: float) -> tuple[list[dict], int, float]:
    """The FSK frames by their preamble end, sync and constant octets, the windows compared, and log10 of one frame's term (module docstring)."""
    fe = fsk_front_end(iq, fs, FS, pre_cut=75e3, smooth_s=1e-3, min_len_s=15e-3, gap_s=2e-3, post_cut=60e3, dc="none")
    d = to_host(fe.f)
    out, n, syncs = [], 0, 0
    sps = int(FS / FSK_RATE)
    pat = 2.0 * np.array([FSK_WORD >> (47 - i) & 1 for i in range(48)]) - 1
    for a, b in zip(fe.start.tolist(), fe.end.tolist()):
        c = np.concatenate([[0.0], np.cumsum(d[int(a):int(b)], dtype=np.float64)])
        m = (c[sps:] - c[:-sps]) / sps                               # the mean over a bit, at every sample
        if len(m) < FSK_FRAME * sps // 2:
            continue
        lo, hi = np.percentile(m, 10), np.percentile(m, 90)
        if hi - lo < FSK_MIN_SHIFT:
            continue
        got = []
        for ph in range(0, sps, sps // FSK_PHASES):
            v = m[ph::sps] - 0.5 * (lo + hi)
            x = np.where(v > 0, 1.0, -1.0)
            if len(x) < 48:
                continue
            r = np.correlate(x, pat, "valid")
            n += 2 * len(r)
            syncs += int(np.sum(np.abs(np.correlate(x, pat[:24], "valid")) >= 24 - 2 * FSK_MAX_ERR))       # (every phase that sees one: more than there are)
            for i in np.flatnonzero(np.abs(r) >= 48 - 2 * FSK_MAX_ERR):
                if abs(np.dot(x[i + 24: i + 48], pat[24:])) < 24:
                    continue
                w = v[i: i + 48] * pat
                got.append((ph + int(i) * sps, float(abs(w.sum())), r[i] < 0, (x[i + 24: i + 24 + FSK_FRAME] > 0).astype(np.uint8)))
        last = -10 * sps
        for at, q, inv, bits in sorted(got, key=lambda g: g[0]):     # one hit a frame: the phase with the widest eye
            if at - last > 4 * sps:
                out.append({"at": at, "q": q, "t0": int(a) / FS, "t1": int(b) / FS, "bits": 1 - bits if inv else bits, "on": np.array([[(int(a) + at) / FS, min(int(a) + at + (24 + len(bits)) * sps, int(b)) / FS]])})
            elif q > out[-1]["q"]:
                out[-1].update(q=q, bits=1 - bits if inv else bits)
            last = at
    return out, n, max(FSK_LOG10_P, -24 * LOG10_2 + math.log10(max(syncs, 1)) - math.log10(max(n, 1)))


def pulse_events(b: dict, f: float, **kw) -> list[Event]:
    """One event per pulse, each standing for its whole transmission (`emission`; one `group`, which counts once): a detector whose rows are shorter than a gap draws a box
    on every pulse, and none of those holds the transmission."""
    lo, hi = f - 0.5 * OCCUPIED_HZ, f + 0.5 * OCCUPIED_HZ
    return [Event(float(x), float(y), lo, hi, kind="pulse", emission=(b["t0"], b["t1"], lo, hi), **{k: dict(v) if isinstance(v, dict) else v for k, v in kw.items()}) for x, y in b["on"]]


class SensorTelemetryVerifier(Verifier):
    """Three equal copies of one keyed frame on a constant pulse grid: a remote control or a sensor."""

    waveform_id = WAVEFORM_ID
    name = "433 MHz keyed frame, repeated (remote control or sensor)"
    bandwidth_hz = 160e3
    oversample = 2.0
    centre_rule = "box"
    min_snr_db = 6.0
    min_duration_s = 0.05
    signature = "OOK pulses on a constant grid (PWM with constant period, PPM with constant pulse, 120 us to 2.6 ms, or Manchester at 1 ms a bit), a keyed frame of a listed length sent three or more times, the copies equal bit for bit; or 2-FSK at 10 kbit/s with AA 2DD4 D3910F (48 bits, <= 2 wrong, none in the last 24)"
    false_alarm = ("the better of two, doubled. FSK: N x 1177 / 2^48 (positions x 10 phases x 2 polarities), never better than 2^-24 x the syncs AA 2DD4 found. Keyed: one agreement of L bits: N q^L, q the frame's own collision probability (independent or first order, the larger), N every pair of frames compared in each coding x 2 masks; "
                   "periodic frames refused; equal frames of later transmissions not counted. A device that is not a sensor but repeats a frame of such a length is not told apart")
    sources = ("47 CFR 15.231(e)", "docs/catalog/06_subghz_ism_devices.yaml: acurite_433, lacrosse_tx141_433, ambient_f007th_433, consumer_433_sensors_misc", "github.com/floone/weathermon")
    evidence_form = "events"
    occupied_hz = OCCUPIED_HZ
    extent = Extent(NOT_STATED, 0.0, "no standard: the width follows each maker's pulse edges", FRAMES, "each transmission from its first pulse to its last, sync pulses included", join_s=12e-3)

    def bound_events(self, events, search):
        first: dict = {}
        for e in events or []:
            if e.log10_p is not None and (e.group not in first or e.log10_p < first[e.group].log10_p):
                first[e.group] = e
        parts = [poisson_bound([e.log10_p for e in first.values() if (e.stats.get("coding") == "FSK") == fsk], search.get(k, 1.0)) for fsk, k in ((False, "n"), (True, "n_fsk"))]
        parts = [p for p in parts if p is not None]
        return min(0.0, min(parts) + LOG10_2) if parts else None                    # the better of two searches

    def verify_iq(self, iq, fs, fc):
        fe = front_end(iq, fs)
        bursts, n = search(fe)
        f = fc + fe.f_off
        own = [b for b in bursts if b["agree"] and b["agree"]["log10_p"] < 0]
        events = [e for b in own for e in pulse_events(b, f, log10_p=b["agree"]["log10_p"], group=b["agree"]["_key"], stats={"frame_bits": b["agree"]["bits"], "copies": b["agree"]["copies"]})]
        packets, m, lq = search_fsk(iq, fs)
        fsk = [e for q in packets for e in pulse_events(q, f, log10_p=lq, group=q["bits"].tobytes(), stats={"coding": "FSK", "frame_bits": FSK_FRAME})]
        events += fsk
        size = {"n": max(n, 1), "n_fsk": max(m, 1)}
        lp = self.bound_events(events, size)
        handoff = {"carrier_offset_hz": fe.f_off, "_bursts": bursts, "_packets": packets}
        if not events:
            return self.result(None, evidence=f"{len(bursts)} keyed bursts on a grid, none sends a frame of a published length three times", handoff=handoff, events=[], search=size,
                               measurements={"transmissions": 0})
        if not own:
            meas = {"transmissions": len(packets), "coding": "FSK", "bit_rate_bps": round(FSK_RATE), "frame_bits": FSK_FRAME, "distinct_frames": len({e.group for e in fsk}), "carrier_offset_hz": round(fe.f_off)}
            return self.result(lp, score=float(len(packets)), evidence=f"{len(packets)} frame(s) at 10 kbit/s FSK with sync 2DD4 and the constant octets of the Inkbird ITH-20R", measurements=meas,
                               handoff=handoff, events=events, search=size)
        b = min(own, key=lambda b: b["agree"]["log10_p"])
        a = b["agree"]
        meas = {"transmissions": len(own), "coding": b["coding"], "short_us": round(b["short"] * 1e6), "long_us": round(b["long"] * 1e6), "bit_rate_bps": round(1 / b["period"]),
                "frame_bits": a["bits"], "copies": a["copies"], "copies_numbered": a["counter"], "distinct_frames": len({e.group for e in events}), "carrier_offset_hz": round(fe.f_off)}
        ev = (f"{len(own)} transmission(s), {b['coding']} {meas['short_us']} / {meas['long_us']} us, {meas['bit_rate_bps']} bit/s: a {a['bits']}-bit frame sent {a['copies']} times, equal"
              + (" but for the first and last octet" if a["counter"] else "") + "; a remote control or a sensor, neither the kind of device nor the format is told by this")
        return self.result(lp, score=float(len(own)), evidence=ev, measurements=meas, handoff=handoff, events=events, search=size)


VERIFIER = SensorTelemetryVerifier()
