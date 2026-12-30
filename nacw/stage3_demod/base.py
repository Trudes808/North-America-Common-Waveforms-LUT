"""Stage 3, demodulation and decode: the proof.

What CONFIRMED says: at least 24 bits jointly from the structure stage 2 located (a sync word, reference symbols, a preamble) and a
check of demodulated bits, net of everything tried, of which the check alone gives at least 12, in most waveforms 16 or more. It does not
say that the demodulated check alone has 24: cv2x_pc5 and zwave_lr_912 (16), packet_9600_g3ruh and aprs_ax25_1200 (13 to 16) reach the 24 with
the term of the packet they are part of (the joint form below), as bluetooth_le does in a long look (22.4).

A demodulator recovers the bits of one waveform and decodes everything that is open: identities, system
information, addresses, message types. It ends in an integrity check that noise cannot pass (CRC, BCH,
Reed-Solomon, a parity structure, a repeated identity); when that passes, the identification is certain and
the cascade reports the emission as CONFIRMED. It also says what it learned about the payload: readable,
encrypted according to the protocol's own indicator, proprietary, or not attempted.

One file per waveform in `waveforms/`, named by the waveform id, each with a module-level `DEMODULATOR`.

Conventions (the reference implementation is `waveforms/bluetooth_le.py`):

  * After a verifier ran, `demod(em, ver)` decodes the band the verifier cut (`Emission.extract_cached`) at the
    carrier, phase and sync positions of `ver.handoff`: no second search. Without `ver` it still works on its
    own, by calling the same waveform's stage-2 search (`from ...stage2_verify.waveforms import <id> as s2`;
    call `s2.<function>` through the module so tests can count searches).
  * `ok` = an integrity check passed; `integrity_bits` = the check bits of the frames that passed, net of
    log2 of every alignment / hypothesis tried (`integrity_bits()` below; Golay / RS / Hamming decodes count
    their bits net of the corrections made: `nacw.core.fec.*.decode_bits`). The cascade confirms only when
    `ok and not weak and integrity_bits >= 24` (pipeline.confidence.CONFIRM_MIN_INTEGRITY_BITS).
  * `payload` / `encryption` only from the protocol's own clear-text indicator; "not read" when the field that
    carries it was not decoded. `depth`: D1 physical, D2 link (checks pass), D3 content, D4 payload state.
"""
from __future__ import annotations

import math
import time

from ..core.channels import centres_for
from ..core.types import DemodResult, Emission, Event, Level, OutOfSpan, VerifyResult

CONFIRM_BITS = 24.0                  # pipeline.confidence.CONFIRM_MIN_INTEGRITY_BITS (an identity is confirmed at this)


def integrity_bits(check_bits: float, n_tried: int, n_ok: int = 1) -> float:
    """DemodResult.integrity_bits: the check bits of the n_ok frames that passed (a CRC-24 is 24, two CRC-16 frames
    32) net of the search: log2 of the number of ways n_ok passes could fall among the n_tried candidate frames /
    alignments / hypotheses checked, log2 C(n_tried, n_ok) (log2 n_tried for one frame). Then
    2^-integrity_bits bounds the probability that random candidates pass that often. Floored at 0."""
    n = max(int(n_tried), 1)
    k = min(max(int(n_ok), 1), n)
    log2_ways = (math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)) / math.log(2)
    return max(0.0, float(check_bits) - log2_ways)


def integrity_from(bits, n_tried: int) -> float:
    """The integrity form over a set of passed checks (one Event each, `bits` the check bits of that pass): the sum of
    their bits net of log2 C(n_tried, passed), n_tried the checks of the WHOLE search (integrity_bits). 0 for none.
    A demodulator computes its whole-band figure and a track's own subset through it, so the subset never escapes
    the penalty of the search that found it."""
    b = [float(x) for x in bits]
    return integrity_bits(sum(b), max(int(n_tried), len(b)), len(b)) if b else 0.0


# ------------------------------------------------------------------------------------------ the joint form (phase 6B, round 2)
# A check that passed on a packet the verifier LOCATED (its sync word, access address or preamble matched at that very
# position) is one joint event with that sync. Under the null (noise or another waveform's random-looking bits) a window
# of the verifier's search passes the sync test with p_i (the verifier's own per-window term of that packet,
# Event.log10_p) and then a check of c_i bits at one of m_i hypotheses tried at that position (bit phases, lengths:
# Event.stats["check_tries"]) with m_i 2^-c_i; so k such packets among the N windows of the verifier's search
# (DemodResult.search["windows"]) occur with probability
#     P <= C(N, k) prod_i p_i m_i 2^-c_i,      joint bits = sum_i (c_i - log2 m_i - log2 p_i) - log2 C(N, k).
# The window penalty log2 C(N, k) REPLACES the tries penalty log2 C(tried, k) of integrity_from (the m_i hypotheses at
# each window are in the per-packet term); the sync term is counted here once: the ladder takes the better of the
# verifier's bound and the demodulator's bits, it never adds them. One BLE advertising packet: c = 24, m = 3 (the hit's
# bit phase and its two neighbours), -log2 p = 40 - log2(2 x 821) = 29.3, so 24 - 1.6 + 29.3 - log2 N, about 34 bits
# for N = 2^18 windows, where integrity_from gives 24 - log2(tried) = 13 to 20.
#
# Two nulls, and the floor (phase 6B round 3). The bound above is derived under the null of RANDOM BITS, where a sync
# hit is itself unlikely. Under the other null that matters, a transmitter that sends the genuine sync pattern around
# content that is not a valid packet of this waveform (another waveform whose unique word contains this sync, Inmarsat
# Std-C's containing the UAT sync; a DMR sync around a random payload), every packet passes the sync test and the sync
# is no evidence at all: the check is the only discriminator, and K such packets pass a check of c bits by chance with
# about K m 2^-c. So the sync term is credited to a packet only when that packet's own checks, net of the hypotheses
# they were tried at (c - log2 m, several checks of one packet summed first), reach JOINT_MIN_CHECK_BITS: a CRC-16-class
# check or stronger passed on the located packet, which is what "the demodulator succeeded on this packet" means. Under
# the second null a credited packet occurs with at most 2^-16 per located packet tried. A packet below the floor counts
# as before the joint form: its check bits alone, net of log2 C(tried, n) over every check of the whole search
# (integrity_from); the two parts are over distinct packets, so their bounds multiply (bits add). A FLEX FIW alone
# (15 bits) and one POCSAG codeword (11) stay below; three POCSAG codewords of one batch, a BLE CRC-24 (22.4 at 3
# phases), an 802.15.4 FCS-16, a Mode S CRC-24 pass it.
JOINT_MIN_CHECK_BITS = 16.0


def joint_term(e: Event) -> float:
    """The bits one located packet's passed check is worth before the window penalty: c - log2 m - log2 p."""
    m = max(int(e.stats.get("check_tries", 1) or 1), 1)
    lp = float(e.log10_p) if e.log10_p is not None else 0.0
    return float(e.bits) - math.log2(m) - lp / math.log10(2.0)


def check_term(e: Event) -> float:
    """A located packet's own check net of the hypotheses it was tried at, c - log2 m (what the floor is applied to)."""
    return float(e.bits) - math.log2(max(int(e.stats.get("check_tries", 1) or 1), 1))


def joint_from(events: list[Event], n_windows: float, n_tried: float | None = None,
               min_check_bits: float = JOINT_MIN_CHECK_BITS) -> float:
    """The joint form over a set of passed checks of located packets, one event per packet (module notes above): the
    events that carry a sync term and whose own check reaches the floor (check_term >= min_check_bits) give
    sum joint_term - log2 C(N, k), N the windows of the WHOLE search (at least k); the others count their check bits
    alone net of log2 C(n_tried, n) (integrity_from; n_tried = the checks of the whole search, default their number).
    0 for none. A demodulator in the joint form computes its whole-band figure and any subset (a track's, a box's)
    through it."""
    if not events:
        return 0.0
    strong = [e for e in events if e.log10_p is not None and check_term(e) >= min_check_bits]
    weak = [e for e in events if not (e.log10_p is not None and check_term(e) >= min_check_bits)]
    out = 0.0
    if strong:
        k = len(strong)
        out += integrity_bits(sum(joint_term(e) for e in strong), max(int(n_windows), k), k)
    if weak:
        out += integrity_from([e.bits for e in weak], int(n_tried) if n_tried is not None else len(weak))
    return out


def usable_handoff(ver: VerifyResult | None, fc: float, fs: float) -> dict | None:
    """The verifier's handoff when it verified this very band (same carrier and rate), else None (search again). A
    result over several channels (Verifier.merge_channels) hands over each verified channel's own."""
    if ver is None or not ver.verified:
        return None
    h = ver.handoff
    per = h.get("_per_channel") or {}
    h = next((x for c, x in per.items() if abs(float(c) - fc) <= 1e-3), h)
    if abs(float(h.get("fc_hz", float("nan"))) - fc) > 1e-3 or abs(float(h.get("fs_hz", float("nan"))) - fs) > 1e-6 * max(fs, 1.0):
        return None
    return h


class Demodulator:
    """Base class. Subclasses set the class attributes and implement `demod_iq` (and `demod` when the
    default carrier-candidate loop does not fit, as for LTE)."""

    waveform_id: str = ""
    name: str = ""

    bandwidth_hz: float = 0.0
    oversample: float = 2.0
    centre_rule: str = "box"
    min_snr_db: float = 0.0
    min_duration_s: float = 0.0       # seconds of signal the decode needs (Emission.extract_cached min_s)
    cost: float = 1.0
    ceiling: Level | None = None      # the best level this waveform can reach by design (None: derived, see pipeline.ledger)

    # what the catalog table says about this demodulator
    integrity: str = ""               # the check that proves a decode
    open_fields: tuple[str, ...] = ()  # what comes out in the clear
    encryption: str = ""              # how encryption shows in this protocol, in words
    sources: tuple[str, ...] = ()

    # phase 5F, as the verifier's (nacw/stage2_verify/base.py): "events" when DemodResult.events lists the checks that
    # passed (one Event each, `bits` its check bits, times relative to the cut) and check_events turns any subset into
    # (integrity bits, ok, weak); "window" when the decode is a statement about the whole window
    evidence_form: str = ""
    occupied_hz: float = 0.0
    min_checks: int = 1               # passed checks the default check_events needs for `ok`
    # the joint form (phase 6B round 2, joint_from above): each passed check is an Event placed on the packet the verifier
    # located, carrying that packet's sync term (log10_p) and stats["check_tries"]; search["windows"] = the verifier's N
    joint_form: bool = False

    # phase 6G, as the verifier's: with `all_channels` a verifier result over several channels (handoff["channels"]) is
    # decoded on every one of them and the decodes merged (merge_channels); otherwise on its first channel only
    all_channels: bool = False
    search_constants: tuple[str, ...] = ()

    def __init_subclass__(cls, **kw):
        """Phase 8P: every waveform's demod_iq is guarded as the verifiers' verify_iq is (core.stage_engine.guarded)."""
        super().__init_subclass__(**kw)
        fn = cls.__dict__.get("demod_iq")
        if fn is not None and not getattr(fn, "_stage_guarded", False):
            from ..core.stage_engine import guarded
            cls.demod_iq = guarded(fn, "demod_iq")

    def verified_channels(self, ver: VerifyResult | None) -> list[float] | None:
        """The carriers stage 3 decodes after a verification: every verified channel (all_channels, a merged result), else
        the verifier's one carrier; None without a verified result."""
        if ver is None or not ver.verified or "fc_hz" not in ver.handoff:
            return None
        if self.all_channels and ver.handoff.get("channels"):
            return [float(c) for c in ver.handoff["channels"]]
        return [float(ver.handoff["fc_hz"])]

    def centres(self, em: Emission, ver: VerifyResult | None = None) -> list[float]:
        """The verifier's carrier(s) when it verified, else the carrier candidates of the box."""
        ch = self.verified_channels(ver)
        if ch is not None:
            return ch
        return centres_for(self.centre_rule, em.fc, em.bw, em.source.rate)

    def channel_summary(self, r: DemodResult) -> dict:
        """What fields["channels"] lists for one decoded channel besides its counts (waveforms add their own figures)."""
        return {}

    def merge_search(self, searches: list[dict]) -> dict:
        """The tries of one decode over several channels: every count summed, `search_constants` kept."""
        from ..stage2_verify.base import merge_search
        return merge_search(searches, self.search_constants)

    def merge_channels(self, results: list[DemodResult]) -> DemodResult:
        """One result for the decodes of several verified channels (in the verifier's order, each placed in the source):
        every passed check of every channel, the tries of all of them (merge_search), check_events over the union; the
        first channel that decoded (else the first) keeps its fields, payload, encryption, variant and depth, and
        fields["channels"] lists each channel's own figures."""
        from dataclasses import replace
        lead = next((r for r in results if r.ok), results[0])
        events = [e for r in results for e in (r.events or [])]
        search = self.merge_search([r.search for r in results if r.search])
        bits, ok, weak = self.check_events(events, search)
        chans = [{"fc_hz": float(r.fields.get("fc_hz", 0.0)), "ok": bool(r.ok), "integrity_bits": round(float(r.integrity_bits), 1),
                  "n_ok": int(r.n_ok), "n_tried": int(r.n_tried),
                  # each channel's own payload state (phase 6B round 2: a box or track takes the one of the channel its
                  # own checks lie on, pipeline.attribution.own_channel_payload, not the first channel's)
                  "payload": getattr(r.payload, "value", str(r.payload)), "encryption": r.encryption or "",
                  **self.channel_summary(r)} for r in results]
        fields = dict(lead.fields, channels=chans)
        ev = (f"{len(results)} channels decoded (" + ", ".join(f"{c['fc_hz'] / 1e6:.3f} MHz {c['n_ok']}/{c['n_tried']}" for c in chans)
              + f"), {bits:.1f} integrity bits net of all; {lead.fields.get('fc_hz', 0.0) / 1e6:.3f} MHz: {lead.evidence}")
        return replace(lead, ok=bool(ok), weak=bool(weak), integrity_bits=float(bits), n_ok=sum(r.n_ok for r in results),
                       n_tried=sum(r.n_tried for r in results), events=events, search=search, fields=fields, evidence=ev)

    def demod_iq(self, iq, fs: float, fc: float, ver: VerifyResult | None = None) -> DemodResult:
        """Demodulate one extracted band (complex baseband at `fs`, carrier nominally at 0 Hz)."""
        raise NotImplementedError

    # ---------------------------------------------------------------------------------- the batched contract (phase 8P)
    # As the verifier's (nacw/stage2_verify/base.py): demod_rows returns one result per row, each equal to demod_iq on that
    # row alone with the row's own verify result (StageRow.ver); the default is that loop; run_rows is what the pipeline
    # calls (native batches on the device engine only).
    rows_native: bool = False
    max_rows: int = 64
    row_bytes_factor: float = 1.0

    def demod_rows(self, X, fs: float, rows: list) -> list[DemodResult]:
        """Stage 3 on R rows at once (layout as Verifier.verify_rows); rows[r].ver is the row's verify result. Returns one
        DemodResult per row, equal to demod_iq(X[r][:n_valid], fs, rows[r].fc, rows[r].ver). Default: that loop."""
        return [self.row_result(X[r], fs, row) for r, row in enumerate(rows)]

    def row_result(self, x, fs: float, row) -> DemodResult:
        """demod_iq on one row, an exception turned into demod()'s "error ..." result."""
        try:
            return self.demod_iq(x if not row.n_valid or len(x) == row.n_valid else x[: row.n_valid], fs, row.fc, row.ver)
        except Exception as ex:  # noqa: BLE001  one bad emission must not stop a capture (counted: core.stage_engine)
            return self.error_result(ex)

    def error_result(self, ex: Exception) -> DemodResult:
        return DemodResult(self.waveform_id, attempted=True, evidence=f"error {type(ex).__name__}: {str(ex)[:80]}")

    def run_rows(self, X, fs: float, rows: list) -> list[DemodResult]:
        """Verifier.run_rows for stage 3 (site demod_rows)."""
        from ..stage2_verify.base import _run_rows
        return _run_rows(self, X, fs, rows, self.demod_rows, "demod_rows")

    def check_events(self, events: list[Event], search: dict) -> tuple[float, bool, bool]:
        """(integrity bits, ok, weak) of a set of this waveform's passed checks, found by a search of size `search`
        (DemodResult.search: "tried"). The whole-band result and a track's own subset both come from here. Default: the
        integrity form (integrity_from), or the joint form (joint_from, search["windows"]) when joint_form is set; ok
        with at least min_checks passes; waveforms with other rules override it."""
        if not events:
            return 0.0, False, False
        if self.evidence_form == "window":            # a window result: its window event carries the whole figure
            w = [e.bits for e in events if e.window]
            return (max(w), True, False) if w else (0.0, False, False)
        if self.joint_form:
            return (joint_from(events, search.get("windows", len(events)), search.get("tried", len(events))),
                    len(events) >= self.min_checks, False)
        bits = integrity_from([e.bits for e in events], search.get("tried", len(events)))
        return bits, len(events) >= self.min_checks, False

    # phase 6B (file mode labels every box, nacw/pipeline/boxes.py): a waveform that confirms only across packets (one
    # LAP on distinct packets, one access address on distinct PDUs) names the identities its events confirm, and a box
    # holding a single packet of a known identity is re-scored against them (Verifier.bound_linked, check_linked)
    identity_linked: bool = False

    def confirmed_identities(self, events: list[Event], search: dict, owed: float = 0.0) -> dict:
        """{identity: what check_linked needs} of the identities these events confirm on their own (at least
        CONFIRM_BITS net of the whole search). `owed`: bits a search over several windows of a recording still has to pay
        (log2 of their number, pipeline.windows). Default: none."""
        return {}

    def check_linked(self, events: list[Event], search: dict, known: dict, n_known: int) -> tuple[float, bool, bool]:
        """(integrity bits, ok, weak) of these events re-scored against `known` identities confirmed elsewhere in the
        recording (n_known of them; the bits are net of log2 n_known per event and of the whole search). Default: none."""
        return 0.0, False, False

    def window_event(self, fc: float, t0: float, t1: float, **kw) -> Event:
        """The one event of a "window" result: the analysed window [t0, t1) on the channel at fc."""
        w = self.occupied_hz or self.bandwidth_hz
        return Event(t0, t1, fc - 0.5 * w, fc + 0.5 * w, kind="window", window=True, **kw)

    def place(self, r: DemodResult, fc: float, t_start: float, n: int, fs: float) -> DemodResult:
        """Put a demod_iq result into the source: event times move by the cut's start; a "window" demodulator that
        passed and listed none gets one window event over the cut (r.search["window_s"] when it decoded less), carrying
        the result's bits."""
        if r.events is not None:
            r.events = [e.shifted(t_start) for e in r.events]
        elif self.evidence_form == "window" and r.attempted and r.ok:
            dur = min(float(r.search.get("window_s", n / fs)), n / fs) if fs else 0.0
            r.events = [self.window_event(fc, t_start, t_start + dur, bits=float(r.integrity_bits))]
        return r

    def demod_many(self, ems: list, vers: list | None = None) -> list[DemodResult]:
        """demod() of many emissions at once (phase 8P; Verifier.verify_many for stage 3): one result per emission, equal to
        demod(em, ver). The base carrier loop runs over all emissions together (one run_rows call per pass and rate, each
        row with its emission's verify result); a waveform with its own demod() is called on each emission in turn."""
        vers = list(vers) if vers is not None else [None] * len(ems)
        if type(self).demod is not Demodulator.demod:
            return [self.demod(em, v) for em, v in zip(ems, vers)]
        from ..core.capture import prefetch_cuts
        from ..core.types import StageRow
        from ..stage2_verify.base import _by_rate
        t_start = time.time()
        out: list = [None] * len(ems)
        sts = []
        for i, (em, ver) in enumerate(zip(ems, vers)):
            if em.snr_db is not None and em.snr_db < self.min_snr_db:
                out[i] = DemodResult(self.waveform_id, attempted=False, evidence=f"skipped (SNR {em.snr_db:.0f} dB)")
                continue
            chans = self.verified_channels(ver)
            sts.append({"i": i, "em": em, "ver": ver, "fcs": self.centres(em, ver), "k": 0, "best": None, "done_r": [],
                        "every": chans is not None and len(chans) > 1, "done": False})
        live = [st for st in sts if st["fcs"]]
        while live:
            prefetch_cuts([(st["em"], st["fcs"][st["k"]], self.bandwidth_hz, self.oversample) for st in live])
            rows = []
            for st in live:
                while st["k"] < len(st["fcs"]):
                    fc = st["fcs"][st["k"]]
                    st["k"] += 1
                    try:
                        iq, fs, ts = st["em"].extract_cached(fc, self.bandwidth_hz, self.oversample, min_s=self.min_duration_s)
                    except OutOfSpan:
                        continue
                    if len(iq) < 256:
                        continue
                    rows.append((st, iq, fs, ts, fc))
                    break
            for fs, grp in _by_rate(rows).items():
                res = self.run_rows([g[1] for g in grp], fs,
                                    [StageRow(g[0]["em"], g[4], float(g[3] or 0.0), len(g[1]), ver=g[0]["ver"]) for g in grp])
                for (st, iq, _, ts, fc), r in zip(grp, res):
                    r.attempted = True
                    r.fields.setdefault("fc_hz", fc)
                    self.place(r, fc, float(ts or 0.0), len(iq), fs)
                    st["done_r"].append(r)
                    best = st["best"]
                    if best is None or (r.ok and not best.ok) or (r.ok == best.ok and r.n_ok > best.n_ok):
                        st["best"] = r
                    if r.ok and not r.weak and not st["every"]:
                        st["done"] = True
            live = [st for st in live if not st["done"] and st["k"] < len(st["fcs"])]
        dt = (time.time() - t_start) / max(len(ems), 1)
        for st in sts:
            best = st["best"]
            if st["every"] and len(st["done_r"]) > 1:
                best = self.merge_channels(st["done_r"])
            if best is None:
                out[st["i"]] = DemodResult(self.waveform_id, attempted=False, evidence="box centre not on a decodable channel")
                continue
            best.seconds = dt
            out[st["i"]] = best
        for i, r in enumerate(out):
            if r is not None and r.seconds == 0.0 and not r.attempted and "SNR" in r.evidence:
                r.seconds = dt
        return out

    def demod(self, em: Emission, ver: VerifyResult | None = None) -> DemodResult:
        """Try each carrier candidate; return the first full decode, else the best partial result. `seconds` of the
        result is the time of the whole call (extraction and every candidate)."""
        t_start = time.time()
        if em.snr_db is not None and em.snr_db < self.min_snr_db:
            return DemodResult(self.waveform_id, attempted=False, evidence=f"skipped (SNR {em.snr_db:.0f} dB)",
                               seconds=time.time() - t_start)
        best: DemodResult | None = None
        chans = self.verified_channels(ver)
        every = chans is not None and len(chans) > 1          # a merged verification: decode each of its channels
        done: list[DemodResult] = []
        for fc in self.centres(em, ver):
            try:
                iq, fs, ts = em.extract_cached(fc, self.bandwidth_hz, self.oversample, min_s=self.min_duration_s)
            except OutOfSpan:
                continue
            if len(iq) < 256:
                continue
            try:
                r = self.demod_iq(iq, fs, fc, ver)
            except Exception as ex:  # noqa: BLE001  one bad emission must not stop a capture (counted: core.stage_engine)
                r = self.error_result(ex)
            r.attempted = True
            r.fields.setdefault("fc_hz", fc)
            self.place(r, fc, float(ts or 0.0), len(iq), fs)
            done.append(r)
            if best is None or (r.ok and not best.ok) or (r.ok == best.ok and r.n_ok > best.n_ok):
                best = r
            if r.ok and not r.weak and not every:
                break
        if every and len(done) > 1:
            best = self.merge_channels(done)
        if best is None:
            return DemodResult(self.waveform_id, attempted=False, evidence="box centre not on a decodable channel")
        best.seconds = time.time() - t_start
        return best
