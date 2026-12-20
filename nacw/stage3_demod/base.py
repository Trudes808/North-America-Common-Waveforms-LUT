"""Stage 3, demodulation and decode: the proof.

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
# verifier's bound and the demodulator's bits, it never adds them. A packet without a located sync (log10_p None)
# contributes its check alone, still net of the window penalty. One BLE advertising packet: c = 24, m = 3 (the hit's
# bit phase and its two neighbours), -log2 p = 40 - log2(2 x 821) = 29.3, so 24 - 1.6 + 29.3 - log2 N, about 34 bits
# for N = 2^18 windows, where integrity_from gives 24 - log2(tried) = 13 to 20.
def joint_term(e: Event) -> float:
    """The bits one located packet's passed check is worth before the window penalty: c - log2 m - log2 p."""
    m = max(int(e.stats.get("check_tries", 1) or 1), 1)
    lp = float(e.log10_p) if e.log10_p is not None else 0.0
    return float(e.bits) - math.log2(m) - lp / math.log10(2.0)


def joint_from(events: list[Event], n_windows: float) -> float:
    """The joint form over a set of passed checks of located packets (module notes above): sum of joint_term net of
    log2 C(N, k), N the windows of the WHOLE search (at least k). 0 for none. A demodulator in the joint form computes
    its whole-band figure and any subset (a track's, a box's) through it."""
    if not events:
        return 0.0
    k = len(events)
    return integrity_bits(sum(joint_term(e) for e in events), max(int(n_windows), k), k)


def usable_handoff(ver: VerifyResult | None, fc: float, fs: float) -> dict | None:
    """The verifier's handoff when it verified this very band (same carrier and rate), else None (search again)."""
    if ver is None or not ver.verified:
        return None
    h = ver.handoff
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

    def centres(self, em: Emission, ver: VerifyResult | None = None) -> list[float]:
        """The verifier's carrier when it verified one, else the carrier candidates of the box."""
        if ver is not None and ver.verified and "fc_hz" in ver.handoff:
            return [float(ver.handoff["fc_hz"])]
        return centres_for(self.centre_rule, em.fc, em.bw, em.source.rate)

    def demod_iq(self, iq, fs: float, fc: float, ver: VerifyResult | None = None) -> DemodResult:
        """Demodulate one extracted band (complex baseband at `fs`, carrier nominally at 0 Hz)."""
        raise NotImplementedError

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
            return joint_from(events, search.get("windows", len(events))), len(events) >= self.min_checks, False
        bits = integrity_from([e.bits for e in events], search.get("tried", len(events)))
        return bits, len(events) >= self.min_checks, False

    # phase 6B (file mode labels every box, nacw/pipeline/boxes.py): a waveform that confirms only across packets (one
    # LAP on distinct packets, one access address on distinct PDUs) names the identities its events confirm, and a box
    # holding a single packet of a known identity is re-scored against them (Verifier.bound_linked, check_linked)
    identity_linked: bool = False

    def confirmed_identities(self, events: list[Event], search: dict) -> dict:
        """{identity: what check_linked needs} of the identities these events confirm on their own (at least
        CONFIRM_BITS net of the whole search). Default: none."""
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

    def demod(self, em: Emission, ver: VerifyResult | None = None) -> DemodResult:
        """Try each carrier candidate; return the first full decode, else the best partial result. `seconds` of the
        result is the time of the whole call (extraction and every candidate)."""
        t_start = time.time()
        if em.snr_db is not None and em.snr_db < self.min_snr_db:
            return DemodResult(self.waveform_id, attempted=False, evidence=f"skipped (SNR {em.snr_db:.0f} dB)",
                               seconds=time.time() - t_start)
        best: DemodResult | None = None
        for fc in self.centres(em, ver):
            try:
                iq, fs, ts = em.extract_cached(fc, self.bandwidth_hz, self.oversample)
            except OutOfSpan:
                continue
            if len(iq) < 256:
                continue
            try:
                r = self.demod_iq(iq, fs, fc, ver)
            except Exception as ex:  # noqa: BLE001  one bad emission must not stop a capture
                r = DemodResult(self.waveform_id, attempted=True, evidence=f"error {type(ex).__name__}: {str(ex)[:80]}")
            r.attempted = True
            r.fields.setdefault("fc_hz", fc)
            self.place(r, fc, float(ts or 0.0), len(iq), fs)
            if best is None or (r.ok and not best.ok) or (r.ok == best.ok and r.n_ok > best.n_ok):
                best = r
            if r.ok and not r.weak:
                break
        if best is None:
            return DemodResult(self.waveform_id, attempted=False, evidence="box centre not on a decodable channel")
        best.seconds = time.time() - t_start
        return best
