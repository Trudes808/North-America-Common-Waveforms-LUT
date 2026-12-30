"""The receiver's image of an emission is not a second emitter (phase 17A).

A quadrature receiver whose two arms are not equal in gain and phase shows every signal twice: at its place f, and 25 to 60 dB weaker at the
mirrored place 2 fc - f about the tuned frequency fc, with its spectrum reversed. A strong packet's image is strong enough to decode: P25, DMR,
FLEX, Bluetooth BR/EDR, 802.11b and FM with RDS verify and confirm on it (phase 16F). The waveform is right, the frequency is not.

`find_images` asks the results of the stages, for every waveform alike, one question a find: what lies at the mirrored place at that instant?

  * The answer is read from the recording, not from the decoders: few events carry an identity, two channels of one trunked system carry the same one, and
    a third of the images on the recorded looks have no twin among the finds (the packet itself was not decoded). The spectrum X of the find's first
    instant holds X(-k) = a conj(X(k)) over the channel when one place is the image of the other. The share of the find's power that is the mirrored copy
    of what lies there, |sum X(k) X(-k)|^2 / (sum |X(k)|^2 sum |X(-k)|^2), is SAME or more for an image (0.86 to 0.99 on 23 images of one look; no
    other find of it had more than 0.27), and over the whole event WHOLE or more (an event is the burst, and a burst can begin with an image and
    go on with a packet of its own).
  * The image is at least MARGIN_DB weaker.

Two emitters at mirrored frequencies with content of their own keep their labels, whatever their powers and identities. Where the twin was found and the
waveform's search reports the sense of the spectrum (`stats["pol"]`: Bluetooth BR/EDR, P25), the evidence says whether it is reversed. A find whose
first instant is long (a narrow channel's) is asked FEW times a channel first, and every time only where one of these was an image.

A relative, the edge of the band: in a complex recording of rate r the frequencies fc - r/2 and fc + r/2 are one and the same, and what lies there is
found at both ends. The recording cannot say which end is right. One find is kept, at the lower end, its evidence names both; the other is a copy.

Places to ask about that are no finds (phase 18I). A search may decode a packet it does not count (Bluetooth LE data: an access address no link may have). Its
place is asked too (`VerifyResult.places`): what is an image there is one whatever the packet was. It is never counted, labelled or part of a bound
(`Copy.listed` False: no event is taken out for it).

Where only cut-outs of the band were delivered (ARGUS's frequency-mode snippets) the source answers `compare` itself, from the two cut-outs at the mirrored
places (integrations.argus.mirror: the same statistic); a place whose mirrored side was not delivered has no answer (`missing`).

A second relative, the products of a strong message (audit of 2026-12-28; `find_products`). A front end that clips, or mixes strong emissions with one another, puts a
message on frequencies where nobody sends, and it decodes there. Such a place is not the mirrored one, so the question is put to two finds of one waveform that
overlap in time: is it one signal, and is the second much weaker?

  * One signal: by the frames where both passed their check and the waveform's events are keyed by the frame's bits (KEYED; the key is compared in memory and
    never written) and began together; else by the recording: y_b conj(y_a), of the two bands' samples, is one line (`line_share`) for SAME_SIGNAL of the power or
    more. Clean products have 0.9 and more, two on-off keyed messages of their own that begin together 0.53 at most, frequency or phase keyed ones 0.42. A frame of
    a keyed waveform that did not pass (a product near the noise) is asked for SAME_FRAME, and only where the two began together. A
    waveform with a strong carrier (ACARS, an RFID reader) shows a line whatever it says, and has no answer (CARRIER). Nor have the waveforms that are on all the
    time (emitters.ALWAYS): the carriers of one site send the same reference signals on purpose.
  * Much weaker: MARGIN_DB, as an image. Clipping of the message alone gives less than that, a hard limiter's product of order m being 20 log10 |m| dB down (-3: 9.5 dB,
    measured 10.3 to 37.7 from hard to slight clipping). So at the places where clipping of the two arms puts the message itself, fc + m (f - fc) for m = -3, 5, -7, 9 folded
    into the band, that is the margin (`margin_of`), and the phase of the message times m is looked for as well. Mixing with two carriers of like level gives 21 to 26 dB
    where both arms are clipped at 0.6 of their peak; at 0.3 it gives 10 to 13 dB, and that stays: channels of one site send one frame at one time by themselves (a recorded
    P25 site: 6.5 ms on three channels, 4 to 11.5 dB apart).
  * In step: where the recording decides, IN_STEP of the frames the two channels send at one time are one signal. A product copies all of them.

Alone, a clipped message decodes at such a place when it is keyed on and off, or is O-QPSK (its phase steps of a quarter turn times -3 are steps of a quarter turn); mixed
with two other strong carriers any narrow waveform does, at f + a - b. The strongest find is the message; its evidence names the products (`note`).

What becomes of a copy: its events leave the pool, the emitters and the tracks that rest on them (`clean`, `settle_again`), so no box, track or
identity counts them; a box they fill gets the best guess `~receiver_image` (how = "receiver artefact"), its evidence says of what and by how many dB.
The spectra are made on the arrays of the recording's backend, all finds of one transform length together; four sums a find come back.
"""
from __future__ import annotations

import math
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from dataclasses import dataclass, field, replace

import numpy as np

from ..core.backend import to_host
from ..core.dsp import box_spectra as bs
from ..core.types import Event, Level

MARGIN_DB = 20.0              # an image is this much weaker at least (N320: 36 to 37 dB, X410: none seen)
SAME, WHOLE = 0.5, 0.1        # of the power at a find's first instant, and over its whole event, that is the mirrored copy of what lies there
FIRST_BT, FIRST_S = 64.0, 20e-6    # the first instant: this many independent values of the channel, at least so long
LONG_S, FEW = 1e-3, 4         # a first instant longer than this is asked about FEW times a channel, spread over the finds there
TOL_WIDTH, TOL_HZ = 0.4, 0.4e6    # how far two finds may be from one place, or from mirrored ones: of the channel's width, and at most
MIN_OVERLAP = 0.5             # ... and how much of the shorter one's time they share
MIN_FFT, MAX_FFT, PLACES = 1024, 1 << 20, 4        # one transform holds a packet; an emission that goes on is asked at four places
BATCH_SAMPLES = 1 << 24
SAME_SIGNAL, CARRIER = 0.7, 0.6    # line_share of two finds that are one signal; more of the message's own power in one line than this: no answer
SAME_FRAME = 0.5              # ... of two finds of a KEYED waveform that began together, one of which did not pass its check
IN_STEP = 0.5                 # of the frames two channels send at one time, that must be one signal
ORDERS, LIMITER_DB = (-3, 5, -7, 9), 1.0           # what clipping of each arm makes of a tone; so much less than a hard limiter's level is allowed for
SAME_START_S = 1e-4           # two finds of one frame begin together (27 of 27: within 36 us, a chip of the slowest)
KEYED = ("neptune_r900", "itron_idm", "itron_ert")      # Event.group of a frame that passed its check is a key of the frame's bits
ENTRY = "receiver_image"      # the record of the label


@dataclass
class Find:
    """One event of one waveform, wherever it was listed."""

    waveform: str
    e: Event
    listed: bool = True             # False: a place a search asks about, no find of it
    key: object = field(default=None, repr=False)       # what it said, where its check passed (KEYED); in memory only

    @property
    def fc(self) -> float:
        return self.e.fc

    @property
    def width(self) -> float:
        return self.e.f_hi - self.e.f_lo


@dataclass
class Copy:
    """A find that is a copy of another one: the receiver's image of it ("image"), the same samples at the other end of the band ("edge"), or
    what clipping or mixing made of it ("product")."""

    waveform: str
    t0: float
    t1: float
    f_lo: float
    f_hi: float
    window: bool
    of_hz: float                    # where the emission is
    about_hz: float                 # the tuned frequency
    kind: str = "image"
    db: float = 0.0                 # weaker than the original by
    share: float = 1.0              # of its power that is the copy
    reversed: bool | None = None    # the sense of its spectrum against the original's, where the waveform reports it
    twin: bool = True               # the original was found too, as the same waveform
    listed: bool = True             # a find is this copy (False: a packet no search counts pointed at it)

    @property
    def fc(self) -> float:
        return 0.5 * (self.f_lo + self.f_hi)

    def event(self) -> Event:
        return Event(self.t0, self.t1, self.f_lo, self.f_hi, window=self.window)

    def why(self) -> str:
        if self.kind == "edge":
            return (f"the edge of the band: the same samples as the {self.waveform} emission at {self.of_hz / 1e6:.2f} MHz, which carries the label; the "
                    "recording cannot say which of the two frequencies is right")
        if self.kind == "product":
            return (f"a product of the receiver (clipping or mixing), no second emitter: the same signal as the {self.waveform} emission at {self.of_hz / 1e6:.3f} MHz at the "
                    f"same instant, {(self.fc - self.of_hz) / 1e6:+.3f} MHz from it, {self.db:.1f} dB weaker")
        sense = "" if self.reversed is None else ", its spectrum reversed" if self.reversed else ", its spectrum not reversed"
        what = f"the {self.waveform} emission" if self.twin else "what lies"
        return (f"the receiver's image of {what} at {self.of_hz / 1e6:.2f} MHz at the same instant, mirrored about the tuned "
                f"{self.about_hz / 1e6:.4f} MHz, {self.db:.1f} dB weaker{sense}")


def tolerance(width: float) -> float:
    return min(TOL_WIDTH * width, TOL_HZ)


# ------------------------------------------------------------------------------------------------ pairs of finds
def finds_of(results) -> list[Find]:
    """Every event of (waveform, verifier's result, demodulator's result), each place in time and frequency once per waveform."""
    seen, out = {}, []
    for w, *rs in results:
        for r in rs:
            for e in (r.events or []) if r is not None else []:
                k = (w, round(e.t0, 5), round(e.t1, 5), round(e.fc / 1e4))
                if k not in seen and e.t1 > e.t0 and e.f_hi > e.f_lo:
                    seen[k] = Find(w, e)
                    out.append(seen[k])
                if k in seen and w in KEYED and e.bits > 0 and e.group is not None:
                    seen[k].key = e.group                     # (stage 2 lists the frame first, stage 3 says that it passed)
    for w, *rs in results:                                 # ... and the places a search names without counting what it found there
        for r in rs:
            for e in getattr(r, "places", None) or []:
                k = (w, round(e.t0, 5), round(e.t1, 5), round(e.fc / 1e4))
                if k not in seen and e.t1 > e.t0 and e.f_hi > e.f_lo:
                    seen[k] = Find(w, e, False)
                    out.append(seen[k])
    return out


def _pairs(finds: list[Find], partner, least: float) -> list[tuple[int, int]]:
    """(i, j), once each, of finds of one waveform that overlap in time where j lies at `partner(fc of i)` and at least `least` widths from i."""
    out = set()
    by: dict[str, list[int]] = defaultdict(list)
    for i, f in enumerate(finds):
        by[f.waveform].append(i)
    for ids in by.values():
        cell = TOL_HZ
        grid: dict[int, list[tuple[float, int]]] = defaultdict(list)
        for i in ids:
            grid[round(finds[i].fc / cell)].append((finds[i].e.t0, i))
        longest = {k: max(finds[i].e.t1 - t for t, i in v) for k, v in grid.items()}
        for v in grid.values():
            v.sort()
        for i in ids:
            a = finds[i]
            for f in partner(a.fc):
                for k in range(round(f / cell) - 1, round(f / cell) + 2):
                    v = grid.get(k)
                    if not v:
                        continue
                    for t, j in v[bisect_left(v, (a.e.t0 - longest[k], -1)): bisect_right(v, (a.e.t1, len(finds)))]:
                        b = finds[j]
                        w = min(a.width, b.width)
                        if (i != j and abs(b.fc - f) <= tolerance(w) and abs(a.fc - b.fc) >= least * w
                                and min(a.e.t1, b.e.t1) - max(a.e.t0, b.e.t0) >= MIN_OVERLAP * min(a.e.t1 - a.e.t0, b.e.t1 - b.e.t0)):
                            out.add((min(i, j), max(i, j)))
    return sorted(out)


# ------------------------------------------------------------------------------------------------ what the recording says
def compare(iq, places: list[tuple[float, float, float, float]], until: list | None = None, missing: set | None = None) -> list[tuple[float, float] | None]:
    """compare_band, or the answer of a source that holds cut-outs of the band (`mirrored`: integrations.argus.stream). For those: `until`, the end of each
    find, up to which a stretch may move to where both places were delivered; `missing` takes the indices of the places whose mirrored side was not."""
    f = getattr(iq, "mirrored", None)
    return compare_band(iq, places) if f is None else f(places, until, missing)


def compare_band(iq, places: list[tuple[float, float, float, float]]) -> list[tuple[float, float] | None]:
    """For (t0, t1, offset, width): (power at fc + offset over that at fc - offset in dB, the share of the power at either place that is the mirrored
    copy of the other). None where the recording does not hold the time or the band."""
    from .artefacts import arrays_of, held
    xp = arrays_of(iq)
    out: list = [None] * len(places)
    groups: dict[int, list] = defaultdict(list)
    for i, (t0, t1, off, w) in enumerate(places):
        s, n = int(math.ceil(t0 * iq.rate)), int((t1 - t0) * iq.rate)
        if n >= 64 and held(iq, s, n) and abs(off) + 0.5 * w <= 0.5 * iq.rate and abs(off) > 0.5 * w:
            nfft = bs.padded_nfft(n, MIN_FFT, MAX_FFT)
            starts, m = bs.places(s, n, nfft, PLACES)
            groups[nfft] += [(i, a, m) for a in starts]
    got: dict[int, list] = defaultdict(list)
    for nfft, rows in sorted(groups.items()):
        step = 1 if xp is np else max(1, BATCH_SAMPLES // nfft)
        for q in range(0, len(rows), step):
            here = rows[q: q + step]
            X = bs.transform(bs._windowed(iq.read_rows([r[1] for r in here], [r[2] for r in here], nfft, xp), [r[2] for r in here], xp), xp)
            by_k: dict[int, list] = defaultdict(list)                       # finds of one width are summed together: bins a to a + K - 1, and their mirrors
            for r, (i, _, _) in enumerate(here):
                _, _, off, w = places[i]
                k = max(2, int(w / iq.rate * nfft))
                by_k[k].append((r, i, min(max(1, int(round(abs(off) / iq.rate * nfft - 0.5 * k))), nfft // 2 - k)))
            for k, v in by_k.items():
                at = xp.asarray(np.array([a for _, _, a in v]))[:, None] + xp.arange(k)[None, :]
                r = xp.asarray(np.array([x[0] for x in v]))[:, None]
                up, down = X[r, at], X[r, nfft - at]
                c = (up * down).sum(axis=1)
                sums = to_host(xp.stack([(up.real ** 2 + up.imag ** 2).sum(axis=1), (down.real ** 2 + down.imag ** 2).sum(axis=1), c.real, c.imag]))
                for n, (_, i, _) in enumerate(v):
                    got[i].append(sums[:, n])
    for i, v in got.items():
        up, down = (float(sum(x[k] for x in v)) for k in (0, 1))
        c = sum(math.hypot(float(x[2]), float(x[3])) for x in v)            # each place by itself: the image's phase may drift
        if up > 0 and down > 0:
            db = 10 * math.log10(up / down)
            out[i] = (db if places[i][2] > 0 else -db, min(1.0, c * c / (up * down)))
    return out


def _sense(e: Event) -> int | None:
    p = (e.stats or {}).get("pol")
    return int(p) if p is not None else None


def is_image(m: tuple[float, float] | None, share: float) -> bool:
    return m is not None and m[0] <= -MARGIN_DB and m[1] >= share


def find_images(iq, results, asked: dict | None = None) -> list[Copy]:
    """The copies among the finds of `results` [(waveform, VerifyResult | None, DemodResult | None)] in the recording `iq` (module docstring). `asked` takes
    what became of the question where cut-outs are read: {"answered": finds, "missing": finds whose mirrored side was not delivered}."""
    finds = finds_of(results)
    fc, rate = float(iq.fc), float(iq.rate)
    spots: dict[tuple, list[int]] = defaultdict(list)          # one place in time and frequency, whatever waveforms were found there
    for i, f in enumerate(finds):
        if abs(f.fc - fc) > 0.5 * f.width:
            spots[(round(f.e.t0, 5), round(f.fc / 1e4), round(f.width / 1e3))].append(i)
    first = {k: max(FIRST_BT / finds[v[0]].width, FIRST_S) for k, v in spots.items()}
    channel: dict[tuple, list[tuple]] = defaultdict(list)
    for k in sorted(spots):
        channel[(round(k[1] * 10.0 / max(k[2], 10)), k[2])].append(k)
    now, later = [], {}
    for c, ks in channel.items():
        some = ks if first[ks[0]] <= LONG_S or len(ks) <= FEW else [ks[int(n)] for n in np.linspace(0, len(ks) - 1, FEW)]
        now += some
        later[c] = [k for k in ks if k not in set(some)] if len(some) < len(ks) else []

    def ask(ks: list[tuple]) -> dict[tuple, tuple[float, float]]:
        def place(k, whole):
            f = finds[spots[k][0]]
            return f.e.t0, f.e.t1 if whole else min(f.e.t1, f.e.t0 + first[k]), f.fc - fc, f.width
        gone: set = set()
        ms = compare(iq, [place(k, False) for k in ks], [finds[spots[k][0]].e.t1 for k in ks], gone)
        if asked is not None:
            asked["answered"] = asked.get("answered", []) + [finds[spots[k][0]].e for k, m in zip(ks, ms) if m is not None]
            asked["missing"] = asked.get("missing", []) + [finds[spots[ks[i]][0]].e for i in sorted(gone)]
        got = {k: m for k, m in zip(ks, ms) if is_image(m, SAME)}
        whole = compare(iq, [place(k, True) for k in got])
        return {k: m for (k, m), w in zip(got.items(), whole) if is_image(w, WHOLE)}
    images = ask(now)
    hit = {(round(k[1] * 10.0 / max(k[2], 10)) + d, k[2]) for k in images for d in (-1, 0, 1)}
    images.update(ask([k for c in sorted(hit) for k in later.get(c, ())]))
    copies = {i: m for k, m in images.items() for i in spots[k]}
    twin = {}
    for i, j in _pairs(finds, lambda f: (2 * fc - f,), 1.0) if copies else []:
        twin.update({a: b for a, b in ((i, j), (j, i)) if a in copies and b not in copies and finds[b].listed})
    out = []
    for i, (db, share) in sorted(copies.items()):
        e, of = finds[i].e, finds[twin[i]].e if i in twin else None
        p, q = _sense(e), _sense(of) if of is not None else None
        out.append(Copy(finds[i].waveform, e.t0, e.t1, e.f_lo, e.f_hi, e.window, of.fc if of is not None else 2 * fc - e.fc, fc, "image", -db, share,
                        None if p is None or q is None else p != q, of is not None, finds[i].listed))
    # the edge of the band: of two finds of the same samples the lower one keeps the label
    for i, j in _pairs(finds, lambda f: (f - rate, f + rate), 1.0):
        hi, lo = (i, j) if finds[i].fc > finds[j].fc else (j, i)
        if hi in copies or lo in copies or not (finds[hi].listed and finds[lo].listed):
            continue
        copies[hi] = (0.0, 1.0)
        e = finds[hi].e
        out.append(Copy(finds[hi].waveform, e.t0, e.t1, e.f_lo, e.f_hi, e.window, finds[lo].fc, fc, "edge"))
    return out + find_products(iq, [f for i, f in enumerate(finds) if f.listed and i not in copies])


# ------------------------------------------------------------------------------------------------ products of the receiver: one signal at two places
def line_share(iq, pairs: list[tuple]) -> list[tuple[float, float | None] | None]:
    """For (t0, t1, offset a, offset b, width, m of b if a is the stronger, m of a if b is): (the power at fc + b over that at fc + a in dB, the share of the power at either place that is the other's
    signal moved in frequency, mirrored or not, or what clipping makes of it at order m: its phase times m; 0: not at such a place). y_b conj(y_a), of the two bands' samples, is one line when b is a at another carrier: its share is
    |line|^2 / (sum |y_a|^2 sum |y_b|^2), 1 for a clean copy, one over the number of symbols for two keyed messages of their own. No share (None) where the
    stronger one is mostly a carrier, which is a line beside any other; None alone where the recording does not hold the time or the band."""
    from .artefacts import arrays_of, held
    xp = arrays_of(iq)
    out: list = [None] * len(pairs)
    groups: dict[tuple, list] = defaultdict(list)
    for i, (t0, t1, a, b, w, *_) in enumerate(pairs):
        s, n = int(math.ceil(t0 * iq.rate)), int((t1 - t0) * iq.rate)
        if n >= 64 and held(iq, s, n) and max(abs(a), abs(b)) + 0.5 * w <= 0.5 * iq.rate:
            nfft = bs.padded_nfft(n, MIN_FFT, MAX_FFT)
            starts, m = bs.places(s, n, nfft, PLACES)
            groups[nfft, max(4, int(w / iq.rate * nfft))] += [(i, q, m) for q in starts]
    got: dict[int, list] = defaultdict(list)
    carrier: dict[int, float] = {}
    for (nfft, k), rows in sorted(groups.items()):
        step = 1 if xp is np else max(1, BATCH_SAMPLES // nfft)
        size = 1 << math.ceil(math.log2(2 * k))                               # (both bands' samples at twice their rate: their product has twice the width)
        for q in range(0, len(rows), step):
            here = rows[q: q + step]
            X = bs.transform(bs._windowed(iq.read_rows([r[1] for r in here], [r[2] for r in here], nfft, xp), [r[2] for r in here], xp), xp)
            at = [[int(round(pairs[i][c] / iq.rate * nfft - 0.5 * k)) for i, _, _ in here] for c in (2, 3)]
            ya, yb = (bs.fft_of(X).ifft(xp.concatenate([X[xp.arange(len(here))[:, None], (xp.asarray(np.array(a))[:, None] + xp.arange(k)[None, :]) % nfft],
                                                        xp.zeros((len(here), size - k), dtype=X.dtype)], axis=1), axis=-1) for a in at)
            pa, pb = ((y.real.astype(xp.float64) ** 2 + y.imag.astype(xp.float64) ** 2).sum(axis=1) for y in (ya, yb))
            top = [bs.power(bs.fft_of(X).fft(yb * y, n=2 * size, axis=-1)).max(axis=1) for y in (ya.conj(), ya)]
            up = (pa > pb)[:, None]
            own = bs.power(bs.fft_of(X).fft(xp.where(up, ya, yb), n=2 * size, axis=-1)).max(axis=1)
            sums = to_host(xp.stack([pa, pb, own, *top]))
            for n, (i, _, _) in enumerate(here):                                  # ... and where clipping puts order m of the stronger, that
                c = 0 if sums[0, n] > sums[1, n] else 1
                if m := pairs[i][5 + c]:
                    sums[3:5, n] = np.maximum(sums[3:5, n], _share_of_order(X[n], at[c][n], at[1 - c][n], k, m, xp) * sums[0, n] * sums[1, n])
            for n, (i, _, m) in enumerate(here):
                carrier[i] = size * m / nfft * 2 / 3               # a line alone under the Hann window: (sum h)^2 / (N sum h^2) = 2/3
                got[i].append(sums[:, n])
    for i, v in got.items():
        a, b = (float(sum(x[k] for x in v)) for k in (0, 1))
        if a > 0 and b > 0:
            c = max(sum(math.sqrt(float(x[k])) for x in v) for k in (3, 4))   # each place by itself: the two carriers need not keep step
            line = sum(float(x[2]) for x in v) / (carrier[i] * max(a, b))
            out[i] = (10 * math.log10(b / a), min(1.0, c * c / (a * b)) if line <= CARRIER else None)
    return out


def _share_of_order(X, a: int, b: int, k: int, m: int, xp) -> float:
    """The share of the k bins of spectrum X from b on that is what clipping of each arm makes, at order m, of the k bins from a on: their phase times m, as much of it
    as lies in the band at b (it is |m| times as wide)."""
    n, F = len(X), bs.fft_of(X)
    bins = xp.arange(k) - k // 2
    size = 1 << math.ceil(math.log2(2 * abs(m) * k))

    def wave(v, size):
        y = xp.zeros(size, dtype=X.dtype)
        y[bins % size] = v
        return F.ifft(y)
    s = wave(X[(bins + a + k // 2) % n], size)
    off = (b + k // 2 - m * (a + k // 2) + n // 2) % n - n // 2
    like = F.fft((xp.abs(s) * xp.exp(1j * m * xp.angle(s))).astype(X.dtype))
    size = 1 << math.ceil(math.log2(2 * k))
    y, z = wave(X[(bins + b + k // 2) % n], size), wave(like[(bins + off) % len(like)], size)
    p = [float(bs.power(v).sum()) for v in (y, z)]
    return float(bs.power(F.fft(y * z.conj(), n=2 * size)).max()) / (p[0] * p[1]) if min(p) > 0 else 0.0


def order_at(a: float, b: float, rate: float, width: float) -> int:
    """The order of the product that clipping of the two arms puts at offset b from the tuned frequency for a message at offset a (-1: the mirrored place), 0 for none."""
    return next((m for m in (-1, *ORDERS) if abs(b - m * a - rate * round((b - m * a) / rate)) <= tolerance(width)), 0)


def margin_of(m: int) -> float:
    """How much weaker than its message a product of order m is at least (at the mirrored place: what an image is)."""
    return min(MARGIN_DB, 20 * math.log10(abs(m)) - LIMITER_DB) if m in ORDERS else MARGIN_DB


def _together(finds: list[Find]) -> list[tuple[int, int]]:
    """(i, j), once each, of finds of one waveform that overlap in time (MIN_OVERLAP of the shorter) a width or more apart."""
    by: dict[str, list[int]] = defaultdict(list)
    for i, f in enumerate(finds):
        by[f.waveform].append(i)
    out = []
    for ids in by.values():
        ids.sort(key=lambda i: finds[i].e.t0)
        live: list[int] = []
        for i in ids:
            a = finds[i]
            live = [j for j in live if finds[j].e.t1 > a.e.t0]
            out += [(j, i) for j in live if abs(finds[j].fc - a.fc) >= min(finds[j].width, a.width)
                    and min(a.e.t1, finds[j].e.t1) - a.e.t0 >= MIN_OVERLAP * min(a.e.t1 - a.e.t0, finds[j].e.t1 - finds[j].e.t0)]
            live.append(i)
    return out


def find_products(iq, finds: list[Find]) -> list[Copy]:
    """The finds that are a stronger find's product in the receiver (module docstring)."""
    from .emitters import ALWAYS
    fc, rate = float(iq.fc), float(iq.rate)
    keyed, asked = [], defaultdict(list)
    for i, j in _together(finds):
        a, b = finds[i], finds[j]
        if a.key is not None and b.key is not None:
            if a.key == b.key and abs(a.e.t0 - b.e.t0) <= SAME_START_S:
                keyed.append((i, j))                           # (two frames that passed and differ are two messages)
        elif a.waveform not in ALWAYS and (a.waveform not in KEYED or abs(a.e.t0 - b.e.t0) <= SAME_START_S):
            w = max(min(a.width, b.width), 1.0)
            asked[a.waveform, *sorted((round(a.fc / w), round(b.fc / w)))].append((i, j))

    def ask(pairs, whole):
        out = []
        for i, j in pairs:
            a, b = finds[i], finds[j]
            t0, t1, w = max(a.e.t0, b.e.t0), min(a.e.t1, b.e.t1), min(a.width, b.width)
            x, y, cut = a.fc - fc, b.fc - fc, 0.0 if whole else 0.5 * max(0.0, t1 - t0 - max(FIRST_BT / w, FIRST_S))
            out.append((t0 + cut, t1 - cut, x, y, w, order_at(x, y, rate, w), order_at(y, x, rate, w)))
        return [(p, m) for p, q, m in zip(pairs, out, line_share(iq, out)) if m is not None and abs(m[0]) >= margin_of(q[5] if m[0] < 0 else q[6])]
    now, later = [], {}
    for c, ps in asked.items():                               # a pair of channels with long frames is asked FEW times, and every time where one of these was a product
        w = min(finds[ps[0][0]].width, finds[ps[0][1]].width)
        some = ps if FIRST_BT / w <= LONG_S or len(ps) <= FEW else [ps[int(n)] for n in np.linspace(0, len(ps) - 1, FEW)]
        now += [(c, p) for p in some]
        later[c] = [p for p in ps if p not in set(some)] if len(some) < len(ps) else []
    of_pair = {p: c for c, ps in asked.items() for p in ps}

    def good(got, whole=True):                                # (asked first of the middle of the frame; a steady tone there has no answer yet)
        return [x for x in got if (not whole if x[1][1] is None else x[1][1] >= (SAME_FRAME if finds[x[0][0]].waveform in KEYED else SAME_SIGNAL))]
    first = [p for p, _ in good(ask([p for _, p in now], False), False)]
    first += [p for p, _ in good(ask([p for c in dict.fromkeys(of_pair[p] for p in first) for p in later[c]], False), False)]
    best: dict[int, tuple] = {}
    same = good(ask(first, True))
    hits = Counter(of_pair[p] for p, _ in same)
    for (i, j), (db, share) in ask(keyed, True) + [x for x in same if hits[of_pair[x[0]]] >= IN_STEP * len(asked[of_pair[x[0]]])]:
        strong, weak = (i, j) if db < 0 else (j, i)
        if weak not in best or abs(db) > best[weak][0]:        # the strongest of them is the message
            best[weak] = (abs(db), strong, share)
    out = []
    for i, (db, k, share) in sorted(best.items()):
        e = finds[i].e
        out.append(Copy(finds[i].waveform, e.t0, e.t1, e.f_lo, e.f_hi, e.window, finds[k].fc, fc, "product", db, 1.0 if share is None else share))
    return out


# ------------------------------------------------------------------------------------------------ what becomes of them
class Copies:
    """The copies of one recording, asked by time and frequency (a packet is listed by several results, some of them in a window's own time)."""

    def __init__(self, copies: list[Copy]):
        self.copies = sorted(copies, key=lambda c: c.t0)
        self.t0 = [c.t0 for c in self.copies]
        self.longest = max((c.t1 - c.t0 for c in copies), default=0.0)
        self._cleaned: tuple | None = None                  # (pool, results in it, the pool without the copies): asked for tracks, then for boxes

    def __bool__(self) -> bool:
        return bool(self.copies)

    def counts(self) -> dict:
        """{"image:<waveform>" or "edge:<waveform>": finds}, and how many of the images had a twin among the finds."""
        n = Counter(f"{c.kind}:{c.waveform}" for c in self.copies)
        return {**dict(sorted(n.items())), "with_twin": sum(c.kind == "image" and c.twin for c in self.copies)}

    def of(self, waveform: str, e: Event) -> Copy | None:
        """The copy this event is, None when it is none."""
        for c in self.copies[bisect_left(self.t0, e.t0 - self.longest - 1e-5): bisect_right(self.t0, e.t1)]:
            if (c.listed and c.waveform == waveform and abs(c.fc - e.fc) <= tolerance(min(c.f_hi - c.f_lo, e.f_hi - e.f_lo))
                    and min(c.t1, e.t1) - max(c.t0, e.t0) >= MIN_OVERLAP * min(c.t1 - c.t0, e.t1 - e.t0)):
                return c
        return None

    def without(self, waveform: str, v, d):
        """(v, d) without the events that are copies, their bound and integrity bits counted again; the same objects when none is one."""
        from .attribution import restrict_demod, restrict_verify
        out = []
        for r, restrict in ((v, restrict_verify), (d, restrict_demod)):
            keep = [e for e in r.events if self.of(waveform, e) is None] if r is not None and r.events else None
            if keep is not None and len(keep) < len(r.events):
                n = restrict(r, keep, "without the receiver's copies")
                r = replace(n, evidence=r.evidence) if keep else n
            out.append(r)
        return tuple(out)

    def clean(self, pool):
        """The pool without the copies (the pool itself when it holds none)."""
        from .boxes import ResultPool
        if pool is None or not self.copies:
            return pool
        if self._cleaned is not None and self._cleaned[0] is pool and self._cleaned[1] == len(pool.items):
            return self._cleaned[2]
        new = ResultPool(pool.looks)
        for it in pool.items:
            v, d = self.without(it.waveform, it.v, it.d)
            new.add(it.waveform, it.entry, v, d, it.role, it.looks)
        self._cleaned = (pool, len(pool.items), new)
        return new

    def is_copy(self, em) -> bool:
        """Does an emitter (pipeline.emitters.Emitter) rest on copies alone?"""
        es = [e for r in (em.v, em.d) if r is not None for e in r.events or []]
        return bool(es) and all(self.of(em.waveform, e) is not None for e in es)

    def settle_found(self, found: list) -> list:
        """The emitters (pipeline.emitters.Emitter) without those that rest on copies alone. One that a search of channels found and that rests on copies in part is
        judged on what is left."""
        from .emitters import _judge
        out = []
        for em in found:
            if self.is_copy(em):
                continue
            v, d = self.without(em.waveform, em.v, em.d)
            if (v is not em.v or d is not em.d) and not em.source.startswith("track"):
                own = _judge(em.waveform, v, d, em.tried, em.entry, em.fc, em.source)
                if own is None:
                    continue
                if own.level <= em.level:
                    em.level, em.confidence, em.log10_pfa, em.bits = own.level, own.confidence, own.log10_pfa, own.bits
                em.v, em.d = v, d
            out.append(em)
        return out

    def seen_of(self, waveform: str, events: list, f_lo: float, f_hi: float) -> str:
        """What a message's own evidence says of its products: "" when none was seen."""
        ps = [c for c in self.copies if c.kind == "product" and c.waveform == waveform and f_lo <= c.of_hz <= f_hi and any(e.t0 < c.t1 and e.t1 > c.t0 for e in events)]
        if not ps:
            return ""
        at: dict[int, Copy] = {}
        for c in sorted(ps, key=lambda c: c.db):               # each place once, the strongest first
            if all(abs(c.fc - o.fc) > tolerance(c.f_hi - c.f_lo) for o in at.values()):
                at[len(at)] = c
        few = ", ".join(f"{c.fc / 1e6:.3f} MHz ({(c.fc - c.of_hz) / 1e6:+.3f} MHz, {c.db:.1f} dB weaker)" for c in list(at.values())[:3])
        return f"; the receiver's products of it were seen at {few}" + (f" and {len(at) - 3} more places" if len(at) > 3 else "")

    def note(self, found: list) -> None:
        """An emitter whose products were seen says so (within the 300 characters its row holds)."""
        for em in found:
            t = self.seen_of(em.waveform, [e for r in (em.v, em.d) if r is not None for e in r.events or []], em.f_lo, em.f_hi)
            if t:
                em.evidence = em.evidence[:300 - len(t)] + t

    def settle_again(self, tracks: list, rows: list[dict], pool, observed) -> int:
        """A track whose label rests on copies: what its own evidence without them (`pool`, cleaned) reaches is its level; below verified it is open
        again. Returns how many rows changed."""
        from .attribution import Support, attribute
        from .cascade import back_to_signal
        from .confidence import ladder
        from .windows import pay
        n = 0
        for t, r in zip(tracks, rows):
            cl = r.get("_class")
            if cl is None or cl.level < Level.VERIFIED or not t.regions:
                continue
            sup = Support.of(t, observed)
            mine = [c for c in self.copies if c.listed and c.waveform == cl.waveform_id and c.f_hi > t.f_lo and c.f_lo < t.f_hi and sup.owns(c.event())]
            if not mine:
                continue
            best = (Level.DETECTED, 0.0, 0.0, "")
            for it in pool.items:
                if it.waveform == cl.waveform_id:
                    a = attribute(sup, it.v, it.d)
                    v, d = pay(a.v, a.d, it.looks)
                    lv, conf, _ = ladder(0.0, v, d)
                    best = max(best, (lv, conf, float(d.integrity_bits) if d is not None and d.ok else 0.0, v.evidence if v is not None else ""), key=lambda x: x[:3])
            if best[0] >= cl.level:
                continue
            n += 1
            if best[0] < Level.VERIFIED:
                back_to_signal(r, f"its {cl.waveform_id} finds are copies the receiver made: {mine[0].why()}")
                continue
            cl.level, cl.confidence, cl.integrity_bits = best[:3]
            cl.verified_by = f"{cl.waveform_id}: {best[3]}"
            r.update(level=cl.level.name.lower(), confidence=round(cl.confidence, 3), integrity_bits=round(cl.integrity_bits, 1), verified_by=cl.verified_by[:300],
                     estimate="~" + cl.label if cl.level < Level.CONFIRMED else cl.label)
        return n

    def label(self, by_tid: dict, observed, library: dict, guess: bool = True) -> int:
        """The boxes a copy fills that nothing else labelled at verified or better: `~receiver_image`, a best guess (`guess` False: open); narrower packets
        in such a box stay listed as its contents, and a box that is one piece of a copy the detector split is the copy's too. A box over what was kept at the edge of the band says so. Returns how many boxes are a copy's."""
        from .artefacts import GUESS, how_of_record
        from .attribution import PAD_BINS, PAD_ROWS
        from .boxes import BAND_COVER_MIN, HOW_NONE, _piece_of, band_cover, box_support
        from .confidence import CANDIDATE_CONF_CAP
        if not self.copies:
            return 0
        label = next(e["label"] for e in library["entries"] if e["id"] == ENTRY)
        n = 0
        for bs_ in by_tid.values():
            for i, b in enumerate(bs_):
                r = b.region
                pt, pf = PAD_ROWS * float(r.row_s), PAD_BINS * float(r.bin_hz)
                here = [c for c in self.copies[bisect_left(self.t0, r.t0 - pt - self.longest): bisect_right(self.t0, r.t0 + r.dur + pt)] if c.t1 > r.t0 - pt]
                if not here:
                    continue
                if b.level >= Level.VERIFIED:
                    c = next((c for c in here if c.kind == "edge" and c.waveform == b.waveform and r.f_lo - pf <= c.of_hz <= r.f_hi + pf), None)
                    t = self.seen_of(b.waveform, [Event(r.t0, r.t0 + r.dur, r.f_lo, r.f_hi)], r.f_lo - pf, r.f_hi + pf)
                    if t:
                        bs_[i] = b = replace(b, evidence=b.evidence + t)
                    if c is not None:
                        bs_[i] = replace(b, evidence=f"{b.evidence}; at the edge of the band: {c.of_hz / 1e6:.2f} and {c.fc / 1e6:.2f} MHz are one frequency here")
                    continue
                sup = box_support(r, observed)
                mine = [c for c in here if c.f_hi > r.f_lo - pf and c.f_lo < r.f_hi + pf and (sup.owns(c.event()) or _piece_of(c.event(), sup.boxes[0], sup.observed)
                                                                                               and min(c.t1, r.t0 + r.dur) - max(c.t0, r.t0) >= 0.5 * r.dur)]
                if not mine or band_cover([c.event() for c in mine], r.f_lo, r.f_hi, float(r.bin_hz)) < BAND_COVER_MIN:
                    continue
                c = max(mine, key=lambda c: (min(c.f_hi, r.f_hi) - max(c.f_lo, r.f_lo), c.t1 - c.t0))      # the one that fills most of it
                n += 1
                if guess:
                    bs_[i] = replace(b, label="~" + label, level=Level.CANDIDATE, confidence=min(GUESS, CANDIDATE_CONF_CAP), waveform="", entry=ENTRY,
                                     how=how_of_record(ENTRY), evidence=c.why())
                elif b.level > Level.DETECTED:
                    bs_[i] = replace(b, label="signal", level=Level.DETECTED, confidence=0.0, waveform="", entry="", how=HOW_NONE, evidence=c.why())
        return n
