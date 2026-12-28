"""Stage 2, signature verification: is this emission really the waveform stage 1 thinks it could be?

A verifier tests what only that waveform has: its sync word or preamble (by correlation against the
modulated template), its pilot or reference structure, its exact symbol or chip rate, its frame, slot and
turnaround timing, its deviation or constellation. It does not decode. It answers with a `VerifyResult`
that carries a false-alarm bound and hands stage 3 what it measured (carrier offset, symbol timing, where
the frames start), so the demodulator does not search again.

One file per waveform in `waveforms/`, named by the waveform id, each with a module-level `VERIFIER`.

Conventions every verifier follows (the reference implementation is `waveforms/bluetooth_le.py`):

  * `verify_iq(iq, fs, fc)` works on one band cut around a carrier candidate, NumPy or CuPy (the batched
    primitives of nacw.core.dsp); `verify(em, cand)` (here) loops over the carrier candidates, cutting each band
    once through `Emission.extract_cached` with the demodulator's own band and oversampling, so stage 3 reuses it.
  * `verified` is True only when `log10_pfa <= VERIFY_MAX_LOG10_PFA`. `log10_pfa` bounds the probability that
    noise or another waveform produces the result: pattern length, errors allowed, every position, phase,
    polarity and template searched (`log10_pattern_pfa`); where a threshold is empirical the class states the
    rate measured on noise and on the other waveforms.
  * `handoff`: `fc_hz`, `fs_hz` and what stage 3 needs to decode without searching again (sync positions, bit
    phase, polarity, rate, carrier offset). Keys starting with `_` are in-process only (front-end arrays) and are
    dropped by the cascade once stage 3 has run.
  * `evidence_form` (phase 5F): "events" when the result lists what it found (`VerifyResult.events`: one
    `core.types.Event` per packet / frame / field sync, its time span in the cut, its frequency span, its own
    false-alarm term `log10_p`) and the bound is computed by `bound_events(events, search)` from the events and the
    size of the whole search (`VerifyResult.search`); "window" when the test is a statement about the whole analysed
    window. The file pipeline (nacw.pipeline.attribution) labels a track only from the events inside its own regions,
    with the bound recomputed by the same `bound_events`. Helpers: `poisson_bound` (the (N p)^k / k! form) here,
    `integrity_from` (sum of bits - log2 C(tried, passed)) in the stage-3 base.
"""
from __future__ import annotations

import math
import time

from ..core.channels import centres_for
from ..core.types import Candidate, Emission, Event, Level, OutOfSpan, VerifyResult

VERIFY_MAX_LOG10_PFA = -4.0           # a verifier claims "verified" only below this false-alarm bound
LOG10_2 = math.log10(2.0)


# ------------------------------------------------------------------------------------------ false-alarm bounds
def log10_ball(n: int, e: int) -> float:
    """log10 of the number of n-bit words within Hamming distance e of a given word."""
    return math.log10(sum(math.comb(int(n), i) for i in range(int(e) + 1)))


def log10_pattern_p(n_bits: int, max_err: int) -> float:
    """log10 P(one window of random bits matches an n-bit pattern with at most max_err errors)."""
    return log10_ball(n_bits, max_err) - n_bits * LOG10_2


def log10_poisson_tail(log10_lam: float, k: int) -> float:
    """log10 of the union bound on P(at least k chance events) given log10 of their expected number:
    C(N, k) p^k <= (N p)^k / k!. Capped at 0 (a bound above 1 says nothing)."""
    k = max(int(k), 1)
    return min(0.0, k * log10_lam - math.lgamma(k + 1) / math.log(10))


def log10_pattern_pfa(n_bits: int, max_err: int, n_positions: float, n_hits: int = 1, n_patterns: int = 1) -> float:
    """Bound on P(at least n_hits distinct, non-overlapping windows match one of n_patterns n-bit patterns with at
    most max_err errors) when n_positions windows (every position x phase x polarity) of random bits are searched."""
    lam = math.log10(max(float(n_positions) * n_patterns, 1.0)) + log10_pattern_p(n_bits, max_err)
    return log10_poisson_tail(lam, n_hits)


def poisson_bound(log10_ps, n_positions: float) -> float | None:
    """The Poisson / union form most burst verifiers use, over a set of events: k distinct events among n_positions
    windows searched, event i alone passing with p_i, are bounded by C(N, k) prod p_i <= prod_i (N p_i) / k!
    (log10, capped at 0; None for no event). With one p for every event this is log10_poisson_tail(log10(N p), k),
    i.e. log10_pattern_pfa. A waveform computes its whole-band bound and any track's own subset through it, with the
    N of the whole search, so restricting the events to a track never makes the bound better than the search allows."""
    ps = [float(p) for p in log10_ps if p is not None]
    if not ps:
        return None
    ln = math.log10(max(float(n_positions), 1.0))
    k = len(ps)
    return min(0.0, k * ln + sum(ps) - math.lgamma(k + 1) / math.log(10))


def log10_gauss_q(z: float) -> float:
    """log10 Q(z), the upper tail of a standard normal (asymptotic form for large z)."""
    if z < 5:
        return math.log10(max(0.5 * math.erfc(z / math.sqrt(2)), 1e-300))
    return -0.5 * z * z / math.log(10) - math.log10(z * math.sqrt(2 * math.pi))


def log10_exp_tail(ratio: float) -> float:
    """log10 P(X > ratio * mean) for an exponential (chi-square, 2 degrees of freedom) power bin: -ratio / ln 10."""
    return -float(ratio) / math.log(10)


def log10_gamma_tail(k: int, x: float) -> float:
    """log10 P(sum of k unit-mean exponentials > x) = log10 of the Erlang tail e^-x sum_{i<k} x^i / i!."""
    k = int(k)
    terms = [i * math.log(x) - math.lgamma(i + 1) for i in range(k)] if x > 0 else [0.0]
    mx = max(terms)
    lse = mx + math.log(sum(math.exp(t - mx) for t in terms))
    return min(0.0, (-x + lse) / math.log(10))


# ------------------------------------------------------------------------------------------ base class
class Verifier:
    """Base class. Subclasses set the class attributes and implement `verify_iq` (or `verify` when the default
    carrier-candidate loop does not fit)."""

    waveform_id: str = ""
    name: str = ""

    # what to cut from the source for one carrier candidate (the demodulator's values, so the cut is shared)
    bandwidth_hz: float = 0.0
    oversample: float = 2.0
    centre_rule: str = "box"          # see core.channels.centres_for
    centre_tolerance: float | None = None     # share of bandwidth_hz an emission may lie off the centre given and still be found (phase 23E: how close together pipeline.thorough
    #                                   asks a waveform that has no channels of its own). None: 0.1, or what was measured (thorough.TOLERANCE)
    min_snr_db: float = 0.0           # below this the signature cannot be found: skip, do not fail
    min_duration_s: float = 0.0
    cost: float = 1.0                 # relative GPU cost, used to order work inside a time budget
    ceiling: Level | None = None      # the best level this waveform can reach by design (None: derived, see pipeline.ledger)

    # what the catalog table says about this verifier
    signature: str = ""               # the thing that is correlated or measured, in words
    false_alarm: str = ""             # how log10_pfa is bounded (and what was measured, where empirical)
    sources: tuple[str, ...] = ()     # standards the constants come from

    # what the result says about time (phase 5F: the file pipeline labels a track only from its own evidence).
    # "events": verify_iq lists what it found (VerifyResult.events, times relative to its cut, absolute frequencies)
    # and its bound goes through bound_events, so a track's own subset is bounded by the same code; "window": the
    # test is a statement about the whole analysed window (a pilot line, a PSS fold): a track owns it only when it
    # covers most of that window. Every waveform declares one (tests/test_own_evidence.py).
    evidence_form: str = ""
    occupied_hz: float = 0.0          # where one event's energy lies (default bandwidth_hz): the window event's band

    # a box over several channels of this waveform (adjacent TV stations merged into one detector box, a box over two
    # Wi-Fi networks; phase 6G): with `all_channels` every carrier candidate is tried and every channel that verifies
    # is reported, in one result (merge_channels); otherwise the first channel that verifies ends the search
    all_channels: bool = False
    search_constants: tuple[str, ...] = ()   # keys of VerifyResult.search that are not sizes (merge_search keeps them)

    def __init_subclass__(cls, **kw):
        """Phase 8P: every waveform's verify_iq is guarded (core.stage_engine.guarded): an exception that leaves it is
        counted (stage_engine.FALLBACKS), and a device call that raises is re-run on host arrays; the caller's handler
        (the "error ..." result below) is unchanged."""
        super().__init_subclass__(**kw)
        fn = cls.__dict__.get("verify_iq")
        if fn is not None and not getattr(fn, "_stage_guarded", False):
            from ..core.stage_engine import guarded
            cls.verify_iq = guarded(fn, "verify_iq")

    def centres(self, em: Emission, cand: Candidate | None = None) -> list[float]:
        """Carrier centres worth trying for this detector box."""
        return centres_for(self.centre_rule, em.fc, em.bw, em.source.rate)

    @staticmethod
    def engine_key() -> str:
        """The stage engine whose arrays a result is computed from (core.stage_engine.array_kind): the part of the key of
        every cache of results a waveform keeps across calls, so a host result never answers the device engine."""
        from ..core.stage_engine import array_kind
        return array_kind()

    def merge_search(self, searches: list[dict]) -> dict:
        """The size of one search over several channels: every size summed (counts of windows, candidates or tries add
        under the union bound; log10 hypothesis counts add because each channel chose its own), the keys named in
        `search_constants` kept as they are (equal in every channel)."""
        return merge_search(searches, self.search_constants)

    def channel_summary(self, r: VerifyResult) -> dict:
        """What measurements["channels"] lists for one verified channel besides its centre and bound (waveforms add
        their own figures)."""
        return {}

    def distinct_channels(self, verified: list[VerifyResult]) -> list[tuple[VerifyResult, list[Event]]]:
        """Each verified channel with the events it adds: best bound first, an event that overlaps in time and band one
        already kept from another channel is the same emission seen in a neighbouring cut and is not counted twice; a
        channel left with no event of its own is dropped. Returned in the centre order. (On the 100 MSps 2.4 GHz
        capture no Wi-Fi PPDU passes in two of the overlapping 5 MHz-raster cuts; this guards the bound all the same.)"""
        kept: list[tuple[VerifyResult, list[Event]]] = []
        for r in sorted(verified, key=lambda r: 0.0 if r.log10_pfa is None else r.log10_pfa):
            prior = [e for _, evs in kept for e in evs]
            own = [e for e in (r.events or []) if not any(e.t0 < x.t1 and x.t0 < e.t1 and e.f_lo < x.f_hi and x.f_lo < e.f_hi
                                                         for x in prior)]
            if own or not r.events:
                kept.append((r, own))
        order = {id(r): i for i, r in enumerate(verified)}
        return sorted(kept, key=lambda k: order[id(k[0])])

    def merge_channels(self, verified: list[VerifyResult], tried: list[VerifyResult]) -> VerifyResult:
        """One result for a box whose `verified` channels (in centre order; each already placed in the source) passed
        among the `tried` ones: the events of every verified channel (an emission seen in two cuts once: distinct_channels),
        the search of every
        channel tried, so the bound of the whole and of any track's subset (bound_events) carries the penalty of the
        whole search. The first of them keeps the handoff, the measurements and its evidence; measurements["channels"]
        and handoff["channels"] list every one, handoff["_per_channel"] their own handoffs (stage 3 decodes each with
        its own, usable_handoff)."""
        kept = self.distinct_channels(verified)
        if len(kept) == 1:
            return kept[0][0]
        verified = [r for r, _ in kept]
        first = verified[0]
        events = [e for _, evs in kept for e in evs]
        search = self.merge_search([r.search for r in tried if r.search])
        lp = self.bound_events(events, search)
        if lp is None or lp > VERIFY_MAX_LOG10_PFA:
            return first
        chans = [{"fc_hz": float(r.handoff.get("fc_hz", 0.0)), "log10_pfa": None if r.log10_pfa is None else round(r.log10_pfa, 1),
                  "score": r.score, **self.channel_summary(r)} for r in verified]
        meas = dict(first.measurements, channels=chans)
        handoff = dict(first.handoff, channels=[c["fc_hz"] for c in chans],
                       _per_channel={float(r.handoff.get("fc_hz", 0.0)): r.handoff for r in verified})
        ev = (f"{len(verified)} channels verified (" + ", ".join(f"{c['fc_hz'] / 1e6:.3f} MHz log10 Pfa {c['log10_pfa']}" for c in chans)
              + f"), log10 Pfa {lp:.1f} over the {len(tried)} searched; {first.handoff.get('fc_hz', 0.0) / 1e6:.3f} MHz: {first.evidence}")
        return VerifyResult(self.waveform_id, attempted=True, verified=True, score=float(sum(r.score for r in verified)),
                            log10_pfa=float(lp), measurements=meas, handoff=handoff, evidence=ev, events=events, search=search,
                            places=[e for r in verified for e in r.places])

    def verify_iq(self, iq, fs: float, fc: float) -> VerifyResult:
        """Test the signature in one band (complex baseband at `fs`, carrier nominally at 0 Hz)."""
        raise NotImplementedError

    # ---------------------------------------------------------------------------------- the batched contract (phase 8P)
    # The pipeline asks a waveform about many (emission, carrier) rows at once: the file ladder's rounds
    # (pipeline.cascade, one call per waveform and decimation class) and the live loop's steps. `verify_rows` returns one
    # result per row, each equal to what verify_iq returns on that row alone; the default is exactly that loop. A
    # waveform with a batched implementation of its own sets rows_native (tests/test_stage_rows.py checks every one that
    # does against verify_iq row by row); the pipeline uses it on the device engine only (run_rows), so the host engine
    # stays the exact reference. A row's result must depend on that row's samples alone, never on the rows it shares a
    # call with, and its `search` holds the size of that row's search (the bound of a track's own events,
    # pipeline.attribution, carries the penalty of its own search, never of the batch's).
    rows_native: bool = False         # verify_rows is this waveform's own batched implementation
    max_rows: int = 64                # rows per verify_rows call ...
    row_bytes_factor: float = 1.0     # ... and at most MAX_BATCH_BYTES of device memory: a call holds about this many
                                      # bytes per byte of its rows (tools/audit_gpu_stages.py: pool_peak_mb / row bytes)

    def verify_rows(self, X, fs: float, rows: list) -> list[VerifyResult]:
        """Stage 2 on R rows at once. X: an (R, N) array or a sequence of R one-dimensional arrays, every row at the same
        rate fs; row r's samples are X[r][:rows[r].n_valid] (core.types.StageRow). Returns one VerifyResult per row, in row
        order, equal to verify_iq(X[r][:n_valid], fs, rows[r].fc) (events relative to the row's cut: the caller applies
        place()); an exception in a row gives that row the "error ..." result verify() makes. Default: that loop."""
        return [self.row_result(X[r], fs, row) for r, row in enumerate(rows)]

    def row_result(self, x, fs: float, row) -> VerifyResult:
        """verify_iq on one row (its first n_valid samples), an exception turned into verify()'s "error ..." result."""
        try:
            return self.verify_iq(x if not row.n_valid or len(x) == row.n_valid else x[: row.n_valid], fs, row.fc)
        except Exception as ex:  # noqa: BLE001  one bad emission must not stop a capture (counted: core.stage_engine)
            return self.error_result(ex)

    def error_result(self, ex: Exception) -> VerifyResult:
        return VerifyResult(self.waveform_id, attempted=True, evidence=f"error {type(ex).__name__}: {str(ex)[:80]}")

    def run_rows(self, X, fs: float, rows: list) -> list[VerifyResult]:
        """What the pipeline calls for a group of rows (core.stage_engine): on the host engine, or for a waveform without a
        batched implementation, verify_iq row by row (row_result: the very call verify() makes per carrier); on the
        device engine a rows_native waveform gets verify_rows in calls of at most max_rows rows and MAX_BATCH_BYTES (rows
        x their longest length x 8 bytes x row_bytes_factor). A batch that raises is re-run row by row on host arrays,
        every row recorded (stage_engine.FALLBACKS, site verify_rows)."""
        return _run_rows(self, X, fs, rows, self.verify_rows, "verify_rows")

    def bound_events(self, events: list[Event], search: dict) -> float | None:
        """log10 Pfa of a set of this waveform's events found by a search of size `search` (VerifyResult.search). The
        whole-band result and a track's own subset both come from here, with the whole search's penalty. Default: the
        Poisson form over the events' log10_p terms, N = search["n"] (poisson_bound). Waveforms whose bound has another
        form (groups, a binomial tail, extra conditions) override it; None = the subset cannot verify."""
        if self.evidence_form == "window":            # a window result: its window event carries the whole bound
            ps = [e.log10_p for e in events if e.window and e.log10_p is not None]
            return min(ps) if ps else None
        return poisson_bound([e.log10_p for e in events], search.get("n", 1.0)) if events else None

    def bound_linked(self, events: list[Event], search: dict, known: dict, n_known: int) -> float | None:
        """Identity-linked evidence (phase 6B, the file pipeline's box labels; see nacw/pipeline/boxes.py): log10 Pfa of
        these events re-scored against identities (Event.group: a LAP, an access address) confirmed elsewhere in the
        recording, `known` {identity: what the waveform needs to check it} of `n_known` in all; only the events whose
        identity is known count. A packet that must carry one of n_known known identities is far less likely by chance
        than one with any identity. Default: no identity-linked scoring (None)."""
        return None

    def window_event(self, fc: float, t0: float, t1: float, **kw) -> Event:
        """The one event of a "window" result: the analysed window [t0, t1) on the channel at fc."""
        w = self.occupied_hz or self.bandwidth_hz
        return Event(t0, t1, fc - 0.5 * w, fc + 0.5 * w, kind="window", window=True, **kw)

    def place(self, r: VerifyResult, fc: float, t_start: float, n: int, fs: float) -> VerifyResult:
        """Put a verify_iq result into the source: event times move by the cut's start time; a "window" verifier that
        listed none gets one window event over the cut (or over r.search["window_s"] when it analysed less)."""
        r.places = [e.shifted(t_start) for e in r.places]
        if r.events is not None:
            r.events = [e.shifted(t_start) for e in r.events]
        elif self.evidence_form == "window" and r.attempted:
            dur = min(float(r.search.get("window_s", n / fs)), n / fs) if fs else 0.0
            r.events = [self.window_event(fc, t_start, t_start + dur, log10_p=r.log10_pfa)]
        return r

    def verify(self, em: Emission, cand: Candidate | None = None) -> VerifyResult:
        """Try each carrier candidate; return the first verified result, else the one with the lowest bound."""
        t_start = time.time()
        if em.snr_db is not None and em.snr_db < self.min_snr_db:
            r = self.skipped(f"SNR {em.snr_db:.0f} dB")
            r.seconds = time.time() - t_start
            return r
        best: VerifyResult | None = None
        short = None                                   # seconds of the longest cut too short for the signature
        tried: list[VerifyResult] = []
        verified: list[VerifyResult] = []
        for fc in self.centres(em, cand):
            try:
                iq, fs, ts = em.extract_cached(fc, self.bandwidth_hz, self.oversample, min_s=self.min_duration_s)
            except OutOfSpan:
                continue
            if len(iq) < 256 or len(iq) < self.min_duration_s * fs:
                short = max(short or 0.0, len(iq) / fs if fs else 0.0)
                continue
            # the per-row entry point run_rows uses (verify_iq, an exception turned into the "error ..." result), with the
            # row's emission: a waveform that keeps results per cut (phase 8F1, Bluetooth) sees the same rows here
            from ..core.types import StageRow
            r = self.row_result(iq, fs, StageRow(em, fc, float(ts or 0.0), len(iq), cand))
            r.attempted = True
            r.handoff.setdefault("fc_hz", fc)
            r.handoff.setdefault("fs_hz", fs)
            self.place(r, fc, float(ts or 0.0), len(iq), fs)
            tried.append(r)
            if best is None or _better(r, best):
                best = r
            if r.verified:
                verified.append(r)
                if not self.all_channels:
                    break
        if len(verified) > 1:
            best = self.merge_channels(verified, tried)
        if best is None:
            best = self.skipped("box centre not on a channel of this waveform" if short is None else
                                f"a cut of {short:.3f} s, the signature needs {self.min_duration_s:g} s")
        best.seconds = time.time() - t_start
        return best

    def verify_many(self, ems: list, cands: list | None = None) -> list[VerifyResult]:
        """verify() of many emissions at once (phase 8P: the file ladder's rounds, the live loop's steps): one result per
        emission, equal to verify(em, cand). A waveform that keeps the base carrier loop gets it run over all emissions
        together: in each pass, the next carrier of every emission still open is cut (one Channelizer.extract_many per
        recording on the device engine, core.capture.prefetch_cuts) and the rows of one rate go through one run_rows call;
        each emission's results are then taken in its carrier order exactly as verify() takes them (first verified, else
        the lowest bound; all_channels: every verified channel merged). A waveform with its own verify() is called on
        each emission in turn. `seconds` of each result: the whole call's time shared equally."""
        cands = list(cands) if cands is not None else [None] * len(ems)
        if type(self).verify is not Verifier.verify:
            return [self.verify(em, c) for em, c in zip(ems, cands)]
        return self.carrier_loop_many(ems, cands)

    def carrier_loop_many(self, ems: list, cands: list | None = None) -> list[VerifyResult]:
        """The base carrier loop of verify() over many emissions (verify_many's body; phase 8F2: also called by a waveform
        whose own verify() wraps the base loop, LTE's memo, from its own verify_many)."""
        cands = list(cands) if cands is not None else [None] * len(ems)
        from ..core.capture import prefetch_cuts
        t_start = time.time()
        out: list = [None] * len(ems)
        sts = []
        for i, (em, cand) in enumerate(zip(ems, cands)):
            if em.snr_db is not None and em.snr_db < self.min_snr_db:
                out[i] = self.skipped(f"SNR {em.snr_db:.0f} dB")
                continue
            sts.append({"i": i, "em": em, "fcs": self.centres(em, cand), "k": 0, "best": None, "short": None, "tried": [],
                        "verified": [], "done": False})
        live = [st for st in sts if st["fcs"]]
        while live:
            prefetch_cuts([(st["em"], st["fcs"][st["k"]], self.bandwidth_hz, self.oversample) for st in live])
            rows = []                                   # (state, iq, fs, ts, fc)
            for st in live:
                while st["k"] < len(st["fcs"]):
                    fc = st["fcs"][st["k"]]
                    st["k"] += 1
                    try:
                        iq, fs, ts = st["em"].extract_cached(fc, self.bandwidth_hz, self.oversample, min_s=self.min_duration_s)
                    except OutOfSpan:
                        continue
                    if len(iq) < 256 or len(iq) < self.min_duration_s * fs:
                        st["short"] = max(st["short"] or 0.0, len(iq) / fs if fs else 0.0)
                        continue
                    rows.append((st, iq, fs, ts, fc))
                    break
            for fs, grp in _by_rate(rows).items():
                from ..core.types import StageRow
                res = self.run_rows([g[1] for g in grp], fs, [StageRow(g[0]["em"], g[4], float(g[3] or 0.0), len(g[1])) for g in grp])
                for (st, iq, _, ts, fc), r in zip(grp, res):
                    r.attempted = True
                    r.handoff.setdefault("fc_hz", fc)
                    r.handoff.setdefault("fs_hz", fs)
                    self.place(r, fc, float(ts or 0.0), len(iq), fs)
                    st["tried"].append(r)
                    if st["best"] is None or _better(r, st["best"]):
                        st["best"] = r
                    if r.verified:
                        st["verified"].append(r)
                        if not self.all_channels:
                            st["done"] = True
            live = [st for st in live if not st["done"] and st["k"] < len(st["fcs"])]
        for st in sts:
            best = st["best"]
            if len(st["verified"]) > 1:
                best = self.merge_channels(st["verified"], st["tried"])
            if best is None:
                best = self.skipped("box centre not on a channel of this waveform" if st["short"] is None else
                                    f"a cut of {st['short']:.3f} s, the signature needs {self.min_duration_s:g} s")
            out[st["i"]] = best
        dt = (time.time() - t_start) / max(len(ems), 1)
        for r in out:
            r.seconds = dt
        return out

    def result(self, log10_pfa: float | None, score: float = 0.0, evidence: str = "", measurements: dict | None = None,
               handoff: dict | None = None, events: list[Event] | None = None, search: dict | None = None) -> VerifyResult:
        """A VerifyResult whose `verified` follows the bound: log10_pfa <= VERIFY_MAX_LOG10_PFA. `events` (times relative
        to the cut) and `search` are what bound_events needs to bound any subset of them."""
        ok = log10_pfa is not None and log10_pfa <= VERIFY_MAX_LOG10_PFA
        return VerifyResult(self.waveform_id, attempted=True, verified=bool(ok), score=float(score),
                            log10_pfa=None if log10_pfa is None else float(log10_pfa), measurements=measurements or {},
                            handoff=handoff or {}, evidence=evidence, events=events, search=dict(search or {}))

    def skipped(self, why: str) -> VerifyResult:
        return VerifyResult(self.waveform_id, attempted=False, evidence=f"skipped ({why})")


MAX_BATCH_BYTES = 256 << 20          # device memory one verify_rows / demod_rows call may hold (the channelizer's batch cap)


def _by_rate(rows: list) -> dict:
    """Rows (state, iq, fs, ts, fc) by their rate (one decimation class of a recording), in row order."""
    out: dict = {}
    for g in rows:
        out.setdefault(float(g[2]), []).append(g)
    return out


def rows_per_call(stage, rows: list, n_samples: int) -> int:
    """Rows of one batched call: at most stage.max_rows, and MAX_BATCH_BYTES over (n_samples x 8 x row_bytes_factor)."""
    per = max(1, int(n_samples)) * 8 * max(float(getattr(stage, "row_bytes_factor", 1.0) or 1.0), 1e-6)
    return max(1, min(int(getattr(stage, "max_rows", 64) or 64), int(MAX_BATCH_BYTES // per), len(rows)))


def _run_rows(stage, X, fs: float, rows: list, batched, site: str) -> list:
    """Verifier.run_rows / Demodulator.run_rows."""
    from ..core import stage_engine
    if not (getattr(stage, "rows_native", False) and stage_engine.current_engine() == "device") or len(rows) <= 1:
        return [stage.row_result(X[r], fs, row) for r, row in enumerate(rows)]
    out: list = [None] * len(rows)
    order = sorted(range(len(rows)), key=lambda r: -int(rows[r].n_valid or len(X[r])))     # longest first: similar lengths share a call
    i = 0
    while i < len(order):
        n = int(rows[order[i]].n_valid or len(X[order[i]]))
        ids = order[i: i + rows_per_call(stage, order[i:], n)]
        i += len(ids)
        try:
            res = batched([X[r] for r in ids], fs, [rows[r] for r in ids])
            if len(res) != len(ids):
                raise RuntimeError(f"{site} returned {len(res)} results for {len(ids)} rows")
        except Exception as ex:  # noqa: BLE001  re-run row by row on host arrays, every row recorded
            if stage_engine.strict_mode():
                raise stage_engine.StageFailure(f"{stage.waveform_id} {site}: {type(ex).__name__}: {str(ex)[:200]}") from ex
            from ..core.backend import to_host
            res = []
            for r in ids:
                res.append(stage.row_result(to_host(X[r]), fs, rows[r]))
                stage_engine.record(site, stage.waveform_id, 1, ex, rerun="host ok" if not stage_engine.is_error(res[-1]) else
                                    f"host failed: {res[-1].evidence[:120]}")
        for r, v in zip(ids, res):
            out[r] = v
    return out


def merge_search(searches: list[dict], constants: tuple[str, ...] = ()) -> dict:
    """Verifier.merge_search / Demodulator.merge_search: numbers summed over the channels, `constants` and anything
    that is not a number kept from the first channel that has it."""
    out: dict = {}
    for s in searches:
        for k, v in (s or {}).items():
            if k not in constants and isinstance(v, (int, float)) and not isinstance(v, bool):
                out[k] = out.get(k, 0) + v
            else:
                out.setdefault(k, v)
    return out


def _better(a: VerifyResult, b: VerifyResult) -> bool:
    if a.verified != b.verified:
        return a.verified
    pa = 0.0 if a.log10_pfa is None else a.log10_pfa
    pb = 0.0 if b.log10_pfa is None else b.log10_pfa
    return pa < pb or (pa == pb and a.score > b.score)
