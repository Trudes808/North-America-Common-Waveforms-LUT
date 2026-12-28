"""The live loop (PLAN 3.6): label channels, not packets.

`LiveClassifier` takes detections as they come (`submit`), works a backlog inside a time budget (`step`) and keeps
what it found in a `Ledger`. It does not care where detections come from: a recording replayed in time order
(`Detection.kind == "recording"`, IQ cut from a `CaptureIQ` or any IQSource that holds more than the box) or one
in-memory snippet per detection, as ARGUS delivers them (`kind == "snippet"`, a `SnippetSource` per detection).

    live = LiveClassifier(library)
    live.submit(detections, now)         # cheap: the geometry gate only, never a measurement or a decode (its time is charged)
    live.step(budget_s)                  # works the backlog until the budget is spent (checked between attempts)
    live.idle()                          # nothing left that can be worked now
    live.snapshot()                      # ledger + counters (JSON-able)

The gate, cheapest first
  1. Box geometry against settled and parked entries (`Ledger.geometry_match`, no measurement): the detection is
     explained, labelled "~<entry label>" with `explained_by`, and costs nothing. Every `spot_check_every`-th
     explained detection of an entry (or one per `spot_check_interval_s`) is measured anyway: a box with a settled
     entry's footprint can still be another waveform (a 1 MHz BR/EDR burst on a BLE advertising channel).
  2. A box with a pending entry's footprint joins it (one pending entry per channel and parameter set).
  2a. In a band with stations, cells or narrow carriers (pipeline.live_emitters, phase 11L): a box that emitters found on their own
     channels explain (a piece of one, or a merged box most of whose power they hold) is explained as in 1; another box in
     columns that are on most of the time waits for the search of the channels under it.
  3. A box no entry was seen with (recordings; pipeline.intake, phase 9L): the look-up on its geometry alone says which
     waveforms it admits. Nothing left to look for at its spot: a re-sighting, explained as in 1. Packet waveforms on a
     raster (Bluetooth, 802.15.4, P25, DMR, Wi-Fi): a `sighted` entry that waits for a batched search of its channels
     and is folded into what the search finds. Nothing a stage could test: `unmeasured`, measured last.
  4. Anything else becomes a pending entry, `unmeasured`. Its first work item is the stage-1 measurement and look-up
     (`intake`), then the novelty test with the descriptor (`Ledger.novelty`): an entry that explains it absorbs it
     (and learns the new footprint), otherwise it stays pending with its parameter set and stage-1 candidates.

The backlog (stage 2 / 3, `pipeline.cascade.apply_ladder` on a window of the entry's signal) is ordered by one
formula, the expected channels labelled per second of work:

      score = V x P / C
      V = novelty x (0.5 + 0.5 x persistence)     novelty 1 for a spot no settled entry labels, 0.5 for a second look;
                                                  persistence = frames with a detection / frames since first seen
                                                  (an always-on emitter: one decode labels the channel for good)
      P = 1 - prod_w (1 - p_w),  p_w = logistic((SNR - min_snr_w) / 3 dB) x (wins_w + 1) / (tries_w + 2) x 0.7^attempt
      C = sum_w learned seconds per second of signal of waveform w x the window of the next attempt (CostModel:
          exponential average of the times this scheduler measured; prior: the stage class's `cost`)

Channel searches are scored by the same formula and go first when they label more per second than a measurement
(Intake._sweep_first). Stage-1 intake (and spot checks, stale re-checks) has first claim on `intake_share` of the time spent
in a step; the backlog takes the rest and whatever intake leaves. Splitting wide boxes into sub-channels
(`pipeline.subchannels`) runs only when neither has anything ready, and children stay behind ordinary work; then the
measurements that can only describe (Intake._low), which go before repeated probes for coexisting waveforms.

Budget: everything the loop does is charged to it: the items, the gate (`submit`) and the choice of the next item
(seconds["gate"], seconds["scheduling"]; phase 9L). `step(budget_s)` adds the budget to a credit (unused budget carries over, up to `max_credit_s`) and starts
an item only when its expected cost fits the credit (an item that cannot fit even a full credit runs when the credit
is full). Verifiers are not interruptible, so the budget is checked between items: an item that runs past the credit
leaves a debt that the next steps pay back (an overrun, counted). Items that wait for credit are counted as deferred;
entries that leave the backlog unworked (bounded backlog, expired evidence) are counted as dropped.
What the budget decides is how much of the work is done by when, not what it finds: a channel search that comes late reads the signal it
was due on (Intake._sweep_window), as long as that is held (iq_horizon_s). So once the backlog is worked the names do not depend on how
busy the machine was, nor on searches for waveforms that are nowhere. A loop behind its budget has said less so far; one that stays
behind for longer than the horizon searches other signal than one that keeps up.

More signal over time: attempt k of a pending entry presents a window of first_window x growth^k (at least the
verifiers' min_duration_s x 1.5, at most max_window_s). On a recording it is one contiguous window of the same
band, ending near the newest detection, never past the time the replay has reached (causal), never across two
sources. On snippets it is a bounded set of snippets (`max_snippets_per_entry` per entry, `max_snippet_bytes` over
all entries), each handed to the stages alone: snippets are never joined (zero-filled gaps let demodulators
"confirm" frames read from zeros). What snippets cannot do (RDS over seconds, two BR/EDR packets of one LAP, a 40 ms
LTE MIB when a snippet holds one 21 ms frame) stays unsolved until the snipper can be tasked for a longer cut
(PLAN idea 6).

Last best guesses (pipeline.live_guesses, phase 15L): an entry every stage left open is asked file mode's last rules (pipeline.artefacts, pipeline.leftovers):
a line of the receiver or of a clock, a burst in a band licensed to one service, a guess on nothing but noise. Behind all other work but the measurements
that can only describe; never above CANDIDATE; what the loop does with the entry stays decided by what the stages said of it (Entry.stage_level).

Failure: an attempt that reaches nothing is retried after a back-off (backoff_s x 2^k of stream time) when the next
window would present clearly more signal, up to max_attempts; then the entry is parked: an unknown (or a candidate
that never verified) that keeps its parameter set and explains later detections, so it does not eat the budget for
ever. A VERIFIED result settles when the waveform's ceiling is VERIFIED; otherwise the entry stays pending for more
signal and settles at VERIFIED when the attempts are spent.

Labels (pipeline.live_names: the rule that names a box): a detection the ledger explains is written "~label" (an estimate) naming the entry; only a detection whose
own IQ passed a demodulator (the confirming attempt's window was that detection's own window) is written bare at 1.0.
"""
from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from ..core import registry, stage_engine
from ..core.blas import blas_threads
from ..core.capture import CaptureIQ, SnippetSource
from ..core.channelizer import Channelizer
from ..core.tracks import Region, Track, _track_stats
from ..core.types import Level, OutOfSpan
from ..stage1_lut.band_score import iq_features, pilot_grids_from_manifest
from ..stage1_lut.decide import decide_v2
from ..stage1_lut import measure_batch as mb
from ..stage1_lut.measure import measure_band, measure_track
from . import cascade
from .confidence import CANDIDATE_CONF_CAP, candidate_confidence
from .due import AsOf, LiveDue
from .emitters import BAND
from .intake import Intake
from .live_average import LiveAverage
from .beside import LiveBeside
from .beside import split as split_library
from .live_basis import LiveBasis
from .live_emitters import LiveEmitters, paid, spot_window
from .live_guesses import LiveGuesses
from .live_images import LiveImages
from .live_names import LiveNames
from .live_tight import LiveTight
from .ledger import (CARRIER_MAX_HZ, WAVEFORM_CLASS, Entry, Footprint, Ledger, Params, carrier_channel, class_disagreements,
                     compare_params, keep_identity, merge_params, params_from_sdw, waveform_ceiling)


# =========================================================================================== inputs and outputs
@dataclass
class Detection:
    """One detector box in one frame. Times are stream seconds (a replay that loops or retunes keeps counting);
    `src_t0` is the stream time of sample 0 of `source`, so the box sits at t0 - src_t0 inside the source."""

    f_lo: float
    f_hi: float
    t0: float
    dur: float
    source: object = None                 # an IQSource (CaptureIQ, SnippetSource, ...), or None (geometry only)
    src_t0: float = 0.0
    kind: str = "recording"               # recording: the source holds more than the box; snippet: only its own cut
    frame: int = 0
    bin_hz: float = 0.0
    row_s: float = 0.0
    frame_s: float = 0.0
    look: str = ""                        # the tuned band (capture name, or centre / rate)
    rate: float = 0.0                     # sample rate of the tuned band (the detector's input)
    fc_cap: float = 0.0                   # centre of the tuned band
    data_path: object = None              # recording file (band-only IQ features of stage 1), optional
    dtype: str = ""
    parent: str = ""                      # sub-channel: entry id of the wide box it was cut from
    det_id: int = -1
    meta: dict = field(default_factory=dict)

    @property
    def fc(self) -> float:
        return 0.5 * (self.f_lo + self.f_hi)

    @property
    def bw(self) -> float:
        return self.f_hi - self.f_lo

    @property
    def end(self) -> float:
        return self.t0 + self.dur

    def nbytes(self) -> int:
        iq = getattr(self.source, "iq", None)
        return int(iq.nbytes) if (self.kind == "snippet" and iq is not None) else 0


@dataclass
class DetectionLabel:
    """What a detection is labelled with. `label` is "~<entry label>" for a detection the ledger explains (an
    estimate that names its entries in `explained_by`; `entry_level` is the level the entry proved) and bare only for
    a detection whose own IQ passed a demodulator (`status` own_decode, confidence 1.0)."""

    det_id: int
    label: str = "signal"
    status: str = "pending"               # explained | pending | own_decode | dropped
    entry_level: str = "detected"         # the level of the entry that labels it
    confidence: float = 0.0
    explained_by: list = field(default_factory=list)
    library_entry: str = ""
    t: float = 0.0
    coresident: list = field(default_factory=list)       # labels of the other waveforms found at the same time on this channel
    contains: list = field(default_factory=list)         # [(waveform, level, entries)] held inside the box's band and not what it is (pipeline.live_names)


@dataclass
class LiveConfig:
    margin: float = 0.10                  # stage-1 ambiguity margin (as nacw classify)
    measure_engine: str | None = None     # stage-1 measurement: "batch" (stage1_lut.measure_batch, NumPy or CuPy per
                                          # NACW_BACKEND), "legacy" (measure_track per entry); None follows NACW_MEASURE
    measure_batch_max: int = 256          # pending entries measured together in one batched stage-1 call
    measure_min_batch: int = 32           # a stage-1 batch takes at least this many waiting entries, whatever the credit (phase 7S
                                          # round 2: bulk batches measure several times more per second than batches of one)
    measure_max_debt_s: float = 1.0       # ... with at most this much debt at what bulk batches cost per entry
    measure_debt_skip_inside: bool = True # ... and past the credit, not a box inside a measured pending entry (a carrier's
                                          # fragments wait to be folded when it settles instead of being measured and tried)
    measure_windows: str = "pow2"         # batch engine, the length of a stage-1 window: "pow2" (2^k samples of the measured
                                          # band, k between log2 of measure_min_samples and of measure_max_samples: the newest
                                          # part of a long evidence, a short one lengthened backwards), "grid" (round 1: 4-7 x
                                          # 2^k base-rate samples, at most 25 % longer, capped at measure_max_samples), "exact"
    measure_min_samples: int = 1 << 12    # (phase 7S round 2: windows of one decimation and length share a batch; on 2.4 GHz
    measure_max_samples: int | None = 1 << 20   # at 100 MSps the first loop's 370 new entries held 245M samples in 107 batches)
    max_protocols: int = 4                # waveforms one attempt may try (as nacw classify)
    spot_check_every: int = 50            # measure every Nth explained detection of an entry anyway (0: never)
    spot_check_interval_s: float | None = None   # ... or at most one per entry per this many stream seconds
    spot_verify: bool = True              # a spot check also runs the entry's verifier on a strong detection (stage 2 only)
    spot_verify_margin_db: float = 6.0    # "strong": measured SNR at least this far above the verifier's min_snr_db
    spot_verify_min_s: float = 0.2        # the verifier's window: at least this long (a P25 frame sync comes every 180 ms)
    child_check_every: int = 50           # every Nth sighting of a split parent, one of its settled sub-channels is checked by
                                          # its own verifier on a window ending at that sighting (0: never)
    spot_confirm: int = 2                 # consecutive spot checks of an entry that must find new parameters before a new
                                          # entry opens (one burst's descriptor contradicts its own entry 3-6 % of the time)
    intake_share: float = 0.5             # share of a step's time that stage-1 intake may claim first
    check_min_share: float = 0.02         # ... and this much whatever else is due; beyond it they wait while anything that may
                                          # label a channel (a search, an attempt, a coexisting waveform) is due
    check_share: float = 0.1              # spot checks and child checks (re-examining what is settled) take at most this
                                          # share of the budget given so far; they wait while it is used up (phase 7S: on
                                          # LMR 800 at 2x real time they took the whole stream and splitting never ran)
    max_credit_s: float = 30.0            # unused budget carried over, at most this
    first_window_s: float = 0.02          # attempt 0 window (at least)
    window_growth: float = 4.0            # x per attempt
    max_window_s: float = 1.0
    max_attempts: int = 3
    backoff_s: float = 0.2                # stream seconds before attempt k+1: backoff_s x 2^k
    measure_window_s: float = 0.25        # stage-1 intake measures at most this much of a pending entry's detections
    measure_pad_s: float = 1e-3           # around the boxes measured
    first_pad_s: float = 0.05             # attempts may reach this far before an entry's first detection, no further
    max_evidence: int = 64                # detections kept per pending entry (references; no IQ for recordings)
    max_snippets_per_entry: int = 8       # snippets (with their IQ) kept per pending entry
    max_snippet_bytes: int = 256 << 20    # IQ kept over all pending entries
    max_snippets_per_attempt: int = 2     # snippets handed to the stages per attempt (each alone)
    max_pending: int = 5000               # bounded backlog: the lowest-scored pending entries beyond this are dropped
    stale_after_s: float = 60.0
    expire_after_s: float | None = None
    split_wide: bool = True               # background splitting of wide / unexplained boxes (pipeline.subchannels)
    split_ratio: float = 4.0              # a box this many times wider than the widest channel of the records there
    split_parked_candidates: bool = False # also split a parked candidate box that is not wide (round 1's rule: on 2.4 GHz it
                                          # cost half the work and labelled nothing)
    max_children: int = 24
    max_child_work_s: float = 20.0        # stage 1 + 2 + 3 seconds spent on one parent's children per split
    child_stop_after: int = 3             # a parent's remaining children are dropped after this many in a row (0: never)
    identity_links: bool = True           # an attempt's lone BR/EDR / LE-data packets are scored against identities other entries
                                          # confirmed (phase 6B hooks: Verifier.bound_linked, Demodulator.check_linked)
    linked_ungated: bool = True           # ... searching a waveform skipped on the stage-1 SNR again without that gate
    split_share: float = 0.0              # splits run ahead of other work while they have used less than this share of the
                                          # budget given so far (else only when nothing else is ready). Off: at 0.05 on LMR 800
                                          # at 1x the children it found starved in the intake queue (0 of 13, against 12 of 13)
    resplit_after_s: float | None = None  # split a parent again after this many stream seconds (None: once)
    keep_labels: bool = True              # keep every detection's label (replay); a live wrapper pops them
    persistence_min_frames: int = 4       # persistence of a new entry counts at least this many frames
    iq_horizon_s: float | None = 5.0      # IQ older than this (stream seconds) is gone (a receiver's ring buffer); None: kept
    identity_followups: int = 2           # follow-up decodes of a confirmed entry (longer windows, lowest priority) while its
                                          # demodulator still lists identity fields the entry has not got; 0: off
    siblings: bool = True                 # after an entry settles, try the other waveforms its library record lists
    rare_retry_s: float = 600.0           # an absent co-resident waveform its record marks rare (`coexist_rare:`, SAME):
                                          # probed again after this many stream seconds
    coexist_retry_s: float | None = None  # any other absent co-resident waveform (None: never again)
    group_attempts: bool = True           # phase 8P: the attempts due next that fit the credit run their first ladders together
                                          # (one batched stage call per waveform and round, pipeline.grouped); False: one by one
    attempt_group_max: int = 32           # ... at most this many entries per group
    sweeps: bool = True                   # phase 9L (pipeline.intake): a new box whose geometry admits a packet waveform below is not
                                          # measured: one search per channel and waveform answers for every box waiting there
    sweep_waveforms: tuple = ("bluetooth_classic", "bluetooth_le", "bluetooth_le_data", "ieee802154_oqpsk", "p25_phase1", "p25_phase1_lsm", "dmr", "nxdn", "ysf_c4fm", "dstar",
                              "p25_phase2_tdma_outbound",
                              "wifi_ofdm_80211ag", "wifi_80211b_dsss")
                                          # verifiers that list every packet of a channel cut, on the channels of a raster
    sweep_windows_s: tuple = (0.1, 0.4, 1.0)    # the windows of a channel's successive searches (at most the recording; one less
                                          # than 1.5 x the last is not worth another search) ...
    sweep_windows_wide_s: tuple = (0.025, 0.1, 0.4)   # ... of a waveform 5 MHz wide or wider (Wi-Fi: 0.3-0.5 s of work per second)
    sweep_windows_narrow_s: tuple = (0.25, 1.0)       # ... narrower than 100 kHz (P25: one frame sync every 180 ms; 5-10 ms a channel)
    sweep_min_per_s: float = 2.0          # a longer search is made when it is expected to find this many channels per second of work
                                          # (802.15.4 on a band that has shown none: 1.7; LE data 7, P25 5 and more)
    sweep_backoff_s: float = 0.1          # stream seconds before search k+1: sweep_backoff_s x 2^k
    sweep_group_max: int = 64             # channels per batched search ...
    sweep_max_debt_s: float = 0.3         # ... which may run this far past the credit (a batch costs a third per channel of single
                                          # searches; the debt is paid back by the next steps, an overrun)
    beside_share: float = 0.05            # searches for waveforms no box waits for (pipeline.beside) take this share of the budget given so far before
                                          # other work, as far as the credit pays for them, and what is left when nothing else is due
    resweep_after_s: float | None = 10.0  # a waveform searched for without success is looked for again after this many stream
                                          # seconds while boxes that admit it keep coming (lowest priority; None: never)
    le_accumulate: bool = True            # LE-data searches analyse only new signal and are judged with the channel's earlier ones
                                          # (phase 11L, pipeline.accumulate) ...
    le_again_s: float = 1.0               # ... and a channel without a find is looked at again after this long, doubling up to
                                          # resweep_after_s, while boxes that admit it keep coming (lowest priority)
    emitters: bool = True                 # phase 11L (pipeline.live_emitters): the channels under always-on and merged boxes are searched
                                          # by the waveforms of the band (stations, cells, narrow peaks) before any box there is measured
    emit_spot_interval_s: float = 1.0     # an entry found that way is spot-checked at most this often
    images: bool = True                   # phase 17A (pipeline.live_images): a result that would open or raise an entry is asked whether it rests on the
                                          # receiver's image of another emission (the mirrored frequency)
    nr_average: bool = True               # phase 19L (pipeline.live_average): an NR carrier in 3700-3980 or 2496-2690 MHz whose block does not stand out in 0.1 s is searched for by
                                          # averaging the block over a second of stream; it verifies, never confirms
    tighten: bool = True                  # phase 21T (pipeline.live_tight): a detection clearly too wide for what lies in it carries that as children with extents of their own
    tighten_level: str = "confirmed"      # ... the least one of them must have reached: confirmed or verified (its entry's level, or its own decode)
    guesses: bool = True                  # phase 15L (pipeline.live_guesses): entries every stage left open are asked file mode's last rules (a line of the
                                          # receiver or of a clock, a burst in a licensed band, a guess on nothing but noise)
    guess_boxes: int = 4                  # ... by what two of their boxes measured, or up to this many when the two do not agree (one more every
                                          # resweep_after_s after that)
    guess_min_share: float = 0.0          # ... behind all stage work; with a share, whatever else is due while they have used less than this of the budget
                                          # given so far (a stream whose stages take the whole budget never gets to them otherwise)
    receiver_profile: str | None = None   # as `nacw classify --receiver-profile`: a file, a folder or "none"
    receiver: dict | None = None          # SigMF global fields of the receiver, for a source without metadata ({"core:hw": "USRP N320"})
    low_max_samples: int = 1 << 16        # window of a measurement that can only describe (the box names no waveform to test)


class WindowSource:
    """An IQSource over [w0, w1) of another source (local time: 0 = w0). Stages and stage-1 measurement see only
    this window, whatever they ask for."""

    def __init__(self, base, w0: float, w1: float):
        self.base, self.w0, self.w1 = base, max(0.0, float(w0)), float(w1)
        self.rate, self.fc = base.rate, base.fc

    @property
    def duration(self) -> float:
        return max(0.0, self.w1 - self.w0)

    def extract(self, f_center: float, bw: float, oversample: float = 2.5, t0: float = 0.0, t1: float | None = None):
        a = self.w0 + max(0.0, t0)
        b = self.w1 if t1 is None else min(self.w0 + t1, self.w1)
        y, fs, ts = self.base.extract(f_center, bw, oversample, a, max(a, b))
        return y, fs, ts - self.w0


# =========================================================================================== learned costs
class CostModel:
    """Seconds of work, learned from what the scheduler measures: stage-1 seconds per measurement, and per waveform
    stage-2 + 3 seconds per second of signal presented (exponential average, alpha). Priors from the stage class's
    relative `cost` until a waveform has been timed."""

    def __init__(self, alpha: float = 0.3, prior_s_per_s: float = 3.0, prior_stage1_s: float = 0.5, floor_s: float = 0.02):
        self.alpha, self.prior_s_per_s, self.floor_s = alpha, prior_s_per_s, floor_s
        self.stage1_s = prior_stage1_s
        self.n_stage1 = 0
        self.stage1_batch_s = prior_stage1_s      # wall seconds of one batched stage-1 call (the batch engine)
        self.n_stage1_batch = 0
        self.decide_s = 0.005                     # an entry measured ahead in a batch: the rest of its intake (look-up)
        self.stage1_entry_s = 0.05                # batched stage 1: seconds per entry of a batch (the batch is sized by it)
        self.stage1_bulk_s: float | None = None   # ... of batches of BULK_N entries or more (launches amortised): the debt bound
        self.wf: dict[str, list] = {}       # waveform -> [n timed, seconds per signal-second, wins, tries]
        self.sweep: dict[str, list] = {}    # the same for batched channel searches (pipeline.intake), per channel

    def _row(self, w: str) -> list:
        if w not in self.wf:
            obj = registry.verifier(w) or registry.demodulator(w)
            self.wf[w] = [0, self.prior_s_per_s * float(getattr(obj, "cost", 1.0) or 1.0), 0, 0]
        return self.wf[w]

    def attempt_s(self, waveforms: list[str], window_s: float) -> float:
        return sum(max(self.floor_s, self._row(w)[1] * window_s) for w in waveforms) if waveforms else self.floor_s

    def sibling_s(self, w: str, window_s: float) -> float:
        """A probe for a coexisting waveform on a channel already placed: a few to 20 ms measured, where the prior of an attempt (a
        box to be placed) is ten times that. Until one was timed, SIBLING_PRIOR_S."""
        c = self.attempt_s([w], window_s)
        return c if self._row(w)[0] else min(c, self.SIBLING_PRIOR_S)

    SIBLING_PRIOR_S = 0.015

    def learn_attempt(self, w: str, seconds: float, window_s: float, won: bool) -> None:
        r = self._row(w)
        x = seconds / max(window_s, 1e-3)
        # the first timing of a waveform may hold the compilation of its kernels: the second replaces it when it is cheaper
        r[1] = x if r[0] == 0 else min(r[1], x) if r[0] == 1 else (1 - self.alpha) * r[1] + self.alpha * x
        r[0] += 1
        r[3] += 1
        r[2] += 1 if won else 0

    def learn_stage1(self, seconds: float) -> None:
        self.stage1_s = seconds if self.n_stage1 == 0 else (1 - self.alpha) * self.stage1_s + self.alpha * seconds
        self.n_stage1 += 1

    def learn_decide(self, seconds: float) -> None:
        self.decide_s = (1 - self.alpha) * self.decide_s + self.alpha * seconds

    BULK_N = 16

    def learn_stage1_batch(self, seconds: float, n: int = 1) -> None:
        self.stage1_batch_s = seconds if self.n_stage1_batch == 0 else (1 - self.alpha) * self.stage1_batch_s + self.alpha * seconds
        x = seconds / max(n, 1)
        self.stage1_entry_s = x if self.n_stage1_batch == 0 else (1 - self.alpha) * self.stage1_entry_s + self.alpha * x
        if n >= self.BULK_N:
            self.stage1_bulk_s = x if self.stage1_bulk_s is None else (1 - self.alpha) * self.stage1_bulk_s + self.alpha * x
        self.n_stage1_batch += 1

    def p_success(self, w: str, snr_db: float | None, attempt: int) -> float:
        r = self._row(w)
        obj = registry.verifier(w) or registry.demodulator(w)
        min_snr = float(getattr(obj, "min_snr_db", 0.0) or 0.0)
        p_snr = 1.0 / (1.0 + math.exp(-((snr_db if snr_db is not None else min_snr) - min_snr) / 3.0))
        return p_snr * (r[2] + 1.0) / (r[3] + 2.0) * 0.7 ** attempt

    def _sweep_row(self, w: str) -> list:
        if w not in self.sweep:
            self.sweep[w] = [0, 0.1 * float(getattr(registry.verifier(w), "cost", 1.0) or 1.0), 0, 0]
        return self.sweep[w]

    def sweep_cost(self, w: str, window_s: float) -> float:
        """Seconds of one channel of a batched search of this window."""
        return max(1e-3, self._sweep_row(w)[1] * window_s)

    def learn_sweep(self, w: str, seconds: float, window_s: float, won: bool) -> None:
        r = self._sweep_row(w)
        x = seconds / max(window_s, 1e-3)
        r[1] = x if r[0] == 0 else (1 - 0.1 * self.alpha) * r[1] + 0.1 * self.alpha * x      # one call per channel of the batch
        r[0], r[2], r[3] = r[0] + 1, r[2] + (1 if won else 0), r[3] + 1

    def p_sweep(self, w: str, n: int, prior: float | None = None) -> float:
        """The chance that one more search of a channel finds the waveform, after n; `prior`: the chance before any was searched (four searches' weight), else even."""
        r = self._sweep_row(w)
        if prior is not None:
            return (r[2] + 4.0 * prior) / (r[3] + 4.0) * 0.7 ** n
        return (r[2] + 1.0) / (r[3] + 2.0) * 0.7 ** n

    def table(self) -> dict:
        return {"stage1_s": round(self.stage1_s, 4), "n_stage1": self.n_stage1, "stage1_batch_s": round(self.stage1_batch_s, 4),
                "n_stage1_batch": self.n_stage1_batch, "decide_s": round(self.decide_s, 4), "stage1_entry_s": round(self.stage1_entry_s, 4),
                "waveforms": {w: {"timed": r[0], "s_per_signal_s": round(r[1], 3), "wins": r[2], "tries": r[3]} for w, r in sorted(self.wf.items())},
                "sweeps": {w: {"channels": r[0], "s_per_signal_s": round(r[1], 4), "wins": r[2]} for w, r in sorted(self.sweep.items())}}


def ladder_waveforms(t: Track, best, matches: list, rate: float, max_protocols: int = 4) -> list[str]:
    """The waveforms apply_ladder would try for this track, in its order (same rule: the chosen entry, runners-up at
    confidence >= 0.2, entries whose fixed channel the box sits on), at most max_protocols."""
    order = ([best.entry] if best else []) + [m.entry for m in matches if m.conf >= 0.2 and (not best or m.entry["id"] != best.entry["id"])]
    for m in matches:
        if m.entry not in order and m.entry.get("waveforms") and any(
                cascade._fixed_channel(pr) and cascade.centre_for(pr, t.fc, t.bw, rate) for pr in cascade.protocols_for_entry(m.entry["id"], m.entry)):
            order.append(m.entry)
    protos: list[str] = []
    n = 0
    for e in order:
        for pr in cascade.protocols_for_entry(e["id"], e):
            if pr not in protos:
                if n >= max_protocols:
                    return protos
                protos.append(pr)
                n += cascade.uses_try(pr)
    return protos


IN_BOX_MIN = 0.3               # an event lies in a box when the two share this much of the narrower one's width


def _channelized(obj) -> bool:
    """A stage that places its waveform on a channel of its own: a raster / set / fixed centre rule, or its own
    `centres()` (Wi-Fi's 20 MHz channels, LTE's carriers on the 100 kHz raster) rather than the box centre."""
    if obj is None:
        return False
    if getattr(obj, "centre_rule", "box").split(":")[0] != "box":
        return True
    from ..stage2_verify.base import Verifier
    from ..stage3_demod.base import Demodulator
    base = Verifier if isinstance(obj, Verifier) else Demodulator if isinstance(obj, Demodulator) else None
    return base is not None and type(obj).centres is not base.centres


def quantized_window(w0: float, w1: float, rate: float) -> tuple[float, float]:
    """[w0, w1) moved to sample boundaries and lengthened backwards to the next length on the grid m x 2^k samples
    (m = 4..7: at most 25 % longer), never before 0. Two windows of one source on the same grid length cut bands of the
    same length at every decimation, so the batched stage 1 measures them in one batch; the window still ends where it
    ended (causal). The returned times sit half a sample inside the boundaries (int(t x rate) is the sample exactly)."""
    n1 = int(w1 * rate)
    need = max(1, n1 - int(w0 * rate))
    k = max(0, need.bit_length() - 3)
    m = -(-need // (1 << k))                     # ceil: 4..8
    n_len = m << k
    n0 = max(0, n1 - n_len)
    return (n0 + 0.5) / rate, (n1 + 0.5) / rate


def pow2_window(w0: float, w1: float, rate: float, q: int, min_samples: int, max_samples: int | None) -> tuple[float, float]:
    """[w0, w1) as 2^k samples of a band decimated by q, 2^k the power of two that holds the window, at least min_samples
    and at most max_samples: a short window starts earlier, a long one keeps its newest part; it still ends where it
    ended (causal), never before 0, on sample boundaries (times half a sample inside, as quantized_window)."""
    n1 = int(w1 * rate)
    need = max(1, -(-(n1 - int(w0 * rate)) // q))                      # samples of the decimated band
    k = max(int(min_samples), 1 << int(math.ceil(math.log2(need))))
    if max_samples:
        k = min(k, int(max_samples))
    n0 = max(0, n1 - k * q)
    return (n0 + 0.5) / rate, (n1 + 0.5) / rate


def _min_duration(waveforms: list[str]) -> float:
    return max([float(getattr(registry.verifier(w), "min_duration_s", 0.0) or 0.0) for w in waveforms] + [0.0])


# =========================================================================================== the live classifier
class LiveClassifier(Intake, LiveEmitters, LiveAverage, LiveGuesses, LiveImages, LiveBasis, LiveNames, LiveTight, LiveBeside, LiveDue):
    """The live loop behind one small API (module docstring)."""

    def __init__(self, library: dict, ledger: Ledger | None = None, config: LiveConfig | None = None, splitter=None):
        self.cfg = config or LiveConfig()
        # what the boxes are matched with, and what is looked for beside them (pipeline.beside)
        self._whole = library
        self.library, self._beside = split_library(library, self.cfg.sweep_waveforms) if self.cfg.sweeps else (library, {})
        library = self.library
        self.ledger = ledger or Ledger(stale_after_s=self.cfg.stale_after_s, expire_after_s=self.cfg.expire_after_s)
        self.cost = CostModel()
        self.grids = pilot_grids_from_manifest(library)
        self.now = 0.0
        self._init_due()
        self.credit = 0.0
        self.labels: dict[int, DetectionLabel] = {}
        self._next_det = 0
        self._evidence: dict[str, deque] = {}        # pending entry -> recent detections (bounded)
        self._members: dict[str, list] = {}          # entry -> detection ids labelled pending on it (keep_labels)
        self._s1: dict[str, tuple] = {}              # measured pending entry -> (track, sdw, decision)
        self._pre: dict[str, tuple] = {}             # unmeasured entry -> (detections measured, stage-1 result measured ahead)
        self._next_ok: dict[str, float] = {}         # pending entry -> stream time of its next attempt
        self._frame0: dict[str, int] = {}            # entry -> look frame counter at first sighting
        self._last_frame: dict[str, tuple] = {}      # entry -> (look, frame) last counted
        self._explained_n: dict[str, int] = {}       # entry -> explained detections since the last spot check
        self._last_spot: dict[str, float] = {}
        self._spots: deque = deque(maxlen=1000)      # (detection, entry id) to measure (oldest dropped beyond 1000)
        self._child_checks: deque = deque(maxlen=200)  # (parent's detection, settled child entry id) to verify
        self._child_n: dict[str, int] = {}           # split parent -> sightings since its last child check
        self._child_rr: dict[str, int] = {}          # split parent -> round-robin position among its children
        self._child_miss: dict[str, int] = {}        # child -> consecutive checks that missed its signature
        self._child_rank: dict[str, tuple] = {}      # child entry -> (0 raster / 1 blind, -energy): the likely ones first
        self._won_view: dict[str, object] = {}       # entry -> the window its best verifying attempt ran on (coexist probes)
        self._known: dict[str, dict] = {}            # identity-linked waveform -> {identity: [info, entries that confirmed it]}
        self._child_drops: dict[str, int] = {}       # split parent -> its children dropped in a row
        self._rechecks: dict[str, Detection] = {}    # stale settled entry -> the detection that saw it again
        self._split_queue: dict[str, float] = {}     # parent entry -> stream time it was queued
        self._split_done: dict[str, float] = {}
        self._child_work: dict[str, float] = {}      # parent -> seconds spent on its children
        self.look_frames: dict[str, int] = {}
        self._band: dict[str, dict] = {}             # look -> {(eid, t): (t, dur, fc, bw, duty)} recent coarse bursts
        if splitter is None and self.cfg.split_wide:
            from .subchannels import split_entry
            splitter = split_entry
        self.splitter = splitter
        self._last_det = AsOf(self)                  # entry -> its newest detection (what a split cuts), as of the time the loop works at
        self._sib_queue: dict[tuple, float] = {}     # (settled entry, co-resident waveform) -> stream time it is due
        self._sib_tries: dict[tuple, tuple] = {}     # (an entry's waveform, coexisting waveform) -> (found, tried)
        self._follow_queue: dict[str, float] = {}    # confirmed entry with identity fields still empty -> stream time due
        self._records = {x["id"]: x for x in library.get("entries", []) if "id" in x}   # library records by id (+ seen in decisions)
        self.stats = {k: 0 for k in ("found_beside_box", "detections", "explained", "joined", "new_entries", "measured", "merged_into_entry",
                                      "merged_pending", "parked_taken", "attempts", "verified", "confirmed", "settled", "parked", "children_dropped",
                                      "spot_checks", "spot_ok", "spot_other", "spot_new", "spot_suspect", "spot_verify_runs",
                                      "spot_verify_weak", "spot_verify_opens", "spot_false_opens", "rechecks", "reopened", "deferred",
                                      "siblings_tried", "siblings_found", "siblings_absent", "followups",
                                      "followup_fields",
                                      "overruns", "dropped", "steps", "splits", "children", "merged_on_verify", "stage1_batches",
                                      "stage1_earlier", "carrier_explained", "merged_into_carrier", "merged_into_channel", "child_checks", "child_check_ok",
                                      "child_check_weak", "child_check_misses", "child_reopened", "child_check_runs",
                                      "children_stopped", "linked_verified", "linked_confirmed", "linked_searches", "linked_own",
                                      "grouped_steps", "grouped_attempts", "grouped_redone",
                                      "sighted", "sweeps", "sweep_channels", "sweep_found", "stacked", "swept_nothing", "folded_packets",
                                      "folded_channel", "known_channel", "known_fragment", "described", "spot_batches", "sweep_neighbours",
                                      "known_emitter", "emit_scans", "emit_searches", "emit_channels", "emit_found", "folded_emitter", "emit_released",
                                      "sweep_named", "emit_relisted", "emit_skirt_tests", "emit_skirts",
                                      "guess_averages", "guess_batches", "guess_boxes", "copies", "copies_refused", "images_asked", "images_unasked", "guessed_copy", "guessed_line", "guessed_band", "guess_withdrawn", "guess_undone")}
        self.seconds = {"stage1": 0.0, "stage23": 0.0, "spot": 0.0, "spot_verify": 0.0, "recheck": 0.0, "split": 0.0, "children": 0.0,
                        "siblings": 0.0, "followups": 0.0, "child_checks": 0.0, "guesses": 0.0, "beside": 0.0, "gate": 0.0, "scheduling": 0.0}
        self.sweep_s = 0.0                           # of stage23 and children: the batched channel searches (pipeline.intake)
        self.linked_s = 0.0                          # of stage23: the identity-linked searches and decodes (_linked)
        self.overrun_s = 0.0
        self.trace: list[dict] = []                  # one row per worked item (replay reports)
        self.spot_log: list[dict] = []               # spot checks that found new parameters (what contradicted)
        self._spot_suspect: dict[str, int] = {}      # entry -> consecutive spot checks that found new parameters
        self._spot_origin: dict[str, tuple] = {}     # entry opened by a spot check -> (entry checked, by what, stream time)
        self._share = {"intake_s": 0.0, "backlog_s": 0.0}   # time spent per queue (the intake share is kept over the run)
        self.warm_up_s = 0.0
        self._budget_total = 0.0                     # seconds of budget given to step() so far (check_share)
        self._back_class = 0.0                       # queue class of the first item _backlog_items listed last
        self._init_beside()
        self._init_intake()
        self._init_emitters()
        self._init_guesses()
        self._init_images()
        self._init_average()
        self._init_basis()
        self._init_names()
        self._init_tight()
        if ledger is not None:                       # a saved one: what was being worked lost its samples and measurements
            ledger.resume()

    # ------------------------------------------------------------------ warm-up
    def warm_up(self, source) -> float:
        """Compile what the batched stage 1 runs on the device (CuPy kernels, FFT plans) before the stream starts, on
        windows of `source` (a recording): a live receiver does this at start-up, so the first frames do not pay for
        it. Nothing reaches the ledger or the learned costs. Returns the seconds it took (also `warm_up_s`)."""
        t0 = time.perf_counter()
        ch = self._channelizer_of(source) if self._engine() == "batch" else None
        if ch is not None:
            from ..core.tracks import Region
            dur = min(0.05, 0.5 * ch.duration)
            for frac, n in ((1 / 64, 4), (1 / 8, 2), (1 / 512, 1)):
                bw = max(frac * ch.rate, 1e3)
                regs = [Region("warm-up", ch.fc - 0.5 * bw, ch.fc + 0.5 * bw, 0.1 * dur, 0.5 * dur, 0, ch.rate, ch.fc, bw / 8, dur / 64, dur)]
                t = Track(0, regs)
                t.core = list(regs)
                _track_stats(t, 1)
                try:
                    mb.measure_windows([(t, 0.0, dur)] * n, ch)
                except Exception:  # noqa: BLE001  (a warm-up that fails changes nothing)
                    pass
        if self.cfg.sweeps:
            self._warm_up_sweeps(source)
            self._warm_up_emitters(source)
        self._warm_up_guesses(source)
        self.warm_up_s = time.perf_counter() - t0
        return self.warm_up_s

    # ------------------------------------------------------------------ submit: the gate without measurement
    def submit(self, detections: list[Detection], now: float | None = None, look: str | None = None, count_frame: bool = True) -> list[DetectionLabel]:
        """Take one frame's detections. Never measures or decodes: explained detections are labelled at once, the
        rest join or open pending entries. `look` (optional) counts a frame of that band even without detections;
        count_frame False for detections that are not a new frame (sub-channels cut from an earlier one). The time it
        takes is work like any other (phase 9L): charged to the credit and counted in seconds["gate"]."""
        t0 = time.perf_counter()
        try:
            return self._submit(detections, now, look, count_frame)
        finally:
            dt = time.perf_counter() - t0
            self.seconds["gate"] += dt
            self.credit -= dt

    def _submit(self, detections: list[Detection], now: float | None, look: str | None, count_frame: bool) -> list[DetectionLabel]:
        if now is None:
            now = max([d.end for d in detections] + [self.now])
        self.now = max(self.now, float(now))
        self._stream = max(self._stream, self.now)
        self._note_time()
        for lk in (({look} if look else set()) | {d.look for d in detections}) if count_frame else ():
            self.look_frames[lk] = self.look_frames.get(lk, 0) + 1
        if count_frame and self.cfg.emitters:
            self._emit_frame(detections, look)
        if count_frame and self.cfg.guesses:
            self._guess_frame(detections, look)
        out = []
        if not detections:
            return out
        # the frame's boxes against every footprint in one array comparison; entries this frame opens are asked one by one
        self._fresh: list[Entry] = []
        self._carriers = [e for e in self.ledger.entries.values() if e.carrier]
        same = self.ledger.footprint_index().match([d.f_lo for d in detections], [d.f_hi for d in detections], [d.bin_hz for d in detections])
        for d, hits in zip(detections, same):
            d.det_id = self._next_det
            self._next_det += 1
            d.meta.setdefault("look_frame", self.look_frames.get(d.look, 0))
            d.meta["at"] = self.now
            self.stats["detections"] += 1
            if self._sweepable(d) and not d.parent:
                self._box_asks(d)
            if self._beside and self._sweepable(d):
                self._beside_ask(d)
            out.append(self._gate(d, hits))
        if count_frame and self.cfg.emitters and self.cfg.nr_average:
            self._avg_note(detections)
        if count_frame and self.cfg.keep_labels:
            self._basis_frame(detections)
        if self.cfg.keep_labels:
            self._name_new(detections)
            out = [self.label_of(x.det_id) or x for x in out]
        return out

    def _count_frame(self, e: Entry, d: Detection) -> bool:
        key = (d.look, d.meta.get("look_frame", d.frame))
        new = self._last_frame.get(e.eid) != key
        self._last_frame[e.eid] = key
        return new

    def _label(self, d: Detection, lab: DetectionLabel) -> DetectionLabel:
        lab.t = self.now
        if self.cfg.keep_labels:
            self.labels[d.det_id] = lab
        return lab

    def _explained_label(self, d: Detection, hits: list[Entry]) -> DetectionLabel:
        if len(hits) == 1:                               # the common case, four of five detections of a busy band
            e = hits[0]
            text = e.label_text
            if text != "signal" and text[0] != "~":
                text = "~" + text                        # an inherited label is an estimate, never bare
            return DetectionLabel(d.det_id, text, "explained", e.level.name.lower(), min(e.confidence, CANDIDATE_CONF_CAP), [e.eid], e.library_entry)
        ids = {h.eid for h in hits}
        co = [h for h in hits if h.kind == "sibling" and h.parent in ids]      # found at the same time: not alternatives
        main = [h for h in hits if h not in co] or hits
        e = main[0]
        labels = list(dict.fromkeys(h.label for h in main if h.label != "signal" and not h.was))
        if not labels:                               # no stage named one of them: the first that a last rule did
            e = next((h for h in main if h.label != "signal"), e)
        text = e.label_text
        if len(labels) > 1:                          # several emitters share this footprint: name them all
            text = "~" + "|".join(labels)
        elif text != "signal" and not text.startswith("~"):
            text = "~" + text                        # an inherited label is an estimate, never bare
        return DetectionLabel(d.det_id, text, "explained", e.level.name.lower(), min(e.confidence, CANDIDATE_CONF_CAP),
                              [h.eid for h in hits], e.library_entry, coresident=[h.label_text for h in co])

    def _gate(self, d: Detection, same: list[Entry]) -> DetectionLabel:
        """One detection against the ledger, no IQ. `same`: the entries one of whose footprints is this box."""
        led = self.ledger
        rank = lambda e: (-int(e.stage_level), -e.detections, e.eid)              # noqa: E731  (Ledger.geometry_match's order)
        hits = [e for e in same if e.state != "pending"]
        if len(hits) > 1:
            hits.sort(key=rank)
        how = "footprint"
        if not hits and self._carriers:
            hits = led.carrier_match(d.f_lo, d.f_hi, d.bin_hz)        # a fragment of a verified licensed carrier
            self.stats["carrier_explained"] += 1 if hits else 0
            how = "carrier"
        sw = self._sweepable(d)
        if hits:
            if sw:
                self._watch(d, hits[0])
            return self._explained(d, hits, how)
        if sw and not d.parent and (em := self._emit_gate(d)) is not None:
            self.stats["known_emitter"] += 1
            led.note_merged(d.f_lo, d.f_hi, [h.eid for h in em[0]], em[2], em[3].name.lower())
            return self._explained(d, em[0], "emitter: " + em[1], text=em[2:], spot=em[1] == "piece")
        pend = same + [
            e for e in self._fresh if e.f_lo < d.f_hi and e.f_hi > d.f_lo and e.same_footprint(d.f_lo, d.f_hi, d.bin_hz, led.tol)]
        if pend:
            e = min(pend, key=rank)
            self._last_det[e.eid] = d
            led.touch(e, self.now, self._count_frame(e, d))
            self._join(e, d)
            if sw:
                self._watch(d, e)
            self.stats["joined"] += 1
            self.why["joined a pending entry"] += 1
            return self._label(d, DetectionLabel(d.det_id, self._pending_text(e), "pending", e.level.name.lower(), e.confidence, [e.eid], e.library_entry))
        s = None
        if sw:
            s = self.sight(d)
            hits, how = self.known(d, s)
            if hits:
                self.stats["known_" + how] += 1
                return self._explained(d, hits, how)
            if d.parent and not s.waveforms:             # a sub-channel stays in the ledger only when a stage verifies it: one that
                self.stats["children_dropped"] += 1      # names no waveform to test is not worth a measurement
                self.why["sub-channel dropped: names no waveform to test"] += 1
                return self._label(d, DetectionLabel(d.det_id, "signal", "dropped", "detected"))
        e = Entry(led.new_id(), [Footprint(d.f_lo, d.f_hi, d.bin_hz)], Params(d.fc, d.bw), look=d.look, first_seen=self.now,
                  last_seen=self.now, detections=1, frames=1, parent=d.parent, kind="child" if d.parent else "detection")
        led.add(e)
        self._fresh.append(e)
        if d.parent:                                     # how likely the splitter found a channel: raster first, then energy
            self._child_rank[e.eid] = (0 if str(d.meta.get("split", "")).startswith("raster") else 1,
                                       -float(d.meta.get("energy_db") or 0.0) - 10.0 * float(d.meta.get("on_frac") or 0.0))
        self._last_det[e.eid] = d
        self._frame0[e.eid] = d.meta.get("look_frame", 0)
        self._last_frame[e.eid] = (d.look, d.meta.get("look_frame", d.frame))
        self._evidence[e.eid] = deque()
        self._stage_at[e.eid] = self.now
        self._join(e, d)
        self.stats["new_entries"] += 1
        if s is not None and not self._enlist(e, d, s) and e.sighting.get("low") and self._wants_split(e):
            self._split_queue.setdefault(e.eid, self.now)     # no waveform fits the whole box: its sub-channels may tell more
        self.why["new: " + self._waits_for(e)] += 1            # than a measurement of the whole
        if e.eid not in led.entries:                     # a sub-channel whose channels were searched without success
            return self._label(d, DetectionLabel(d.det_id, "signal", "dropped", "detected"))
        return self._label(d, DetectionLabel(d.det_id, "signal", "pending", "detected", 0.0, [e.eid], ""))

    def _explained(self, d: Detection, hits: list[Entry], how: str, text: tuple | None = None, spot: bool = True) -> DetectionLabel:
        """`text`: (label, level) of a box the emitters of one record explain together (Intake: their record's label)."""
        led = self.ledger
        e = hits[0]
        for h in hits:
            self._last_det[h.eid] = d
            self._due_siblings(h)
            if h.level <= Level.CANDIDATE:
                self._guess_seen(h, d)
        was_stale = led.touch(e, self.now, self._count_frame(e, d))
        self.stats["explained"] += 1
        self.why[f"explained by {how}"] += 1
        if was_stale and e.eid not in self._rechecks:
            self._rechecks[e.eid] = d
        elif spot:
            self._maybe_spot(d, e)
        else:
            self._maybe_emit_check(d, hits)
        if e.parent and e.parent in led.entries:
            led.entries[e.parent].children["seen_again"] = led.entries[e.parent].children.get("seen_again", 0) + 1
        self._maybe_resplit(e)
        self._maybe_child_check(d, e)
        lab = self._explained_label(d, hits)
        if text is not None and len(hits) > 1:
            lab.label, lab.entry_level = "~" + text[0], text[1].name.lower()
        return self._label(d, lab)

    @staticmethod
    def _pending_text(e: Entry) -> str:
        return e.label_text if e.level >= Level.CANDIDATE else "signal"

    def _join(self, e: Entry, d: Detection) -> None:
        ev = self._evidence.setdefault(e.eid, deque())
        ev.append(d)
        if e.eid in self._asks:
            self._guess_seen(e, d)
        while len(ev) > self.cfg.max_evidence:
            if self._stage_at.get(e.eid, math.inf) < self._came(ev[1]):      # work on it is late, and will read the detections it was due on: the middle goes
                del ev[len(ev) // 2]
            else:
                ev.popleft()
        if d.kind == "snippet":
            snips = [x for x in ev if x.kind == "snippet"]
            while len(snips) > self.cfg.max_snippets_per_entry:
                ev.remove(snips.pop(0))
            self._bound_snippet_bytes()
        if self.cfg.keep_labels:
            self._members.setdefault(e.eid, []).append(d.det_id)

    def _bound_snippet_bytes(self) -> None:
        total = sum(x.nbytes() for ev in self._evidence.values() for x in ev)
        if total <= self.cfg.max_snippet_bytes:
            return
        old = sorted(((x.t0, eid, x) for eid, ev in self._evidence.items() for x in ev if x.kind == "snippet" and len(ev) > 1), key=lambda z: z[0])
        for _, eid, x in old:
            if total <= self.cfg.max_snippet_bytes:
                break
            self._evidence[eid].remove(x)
            total -= x.nbytes()

    def _maybe_spot(self, d: Detection, e: Entry) -> None:
        if e.averaged:                                    # the ordinary verifier does not see it: a miss would say nothing
            return
        n = self._explained_n.get(e.eid, 0) + 1
        self._explained_n[e.eid] = n
        due = self.cfg.spot_check_every and n >= self.cfg.spot_check_every
        if self.cfg.spot_check_interval_s is not None:
            due = due or self.now - self._last_spot.get(e.eid, -math.inf) >= self.cfg.spot_check_interval_s
        if due and self._emitter_entry(e) and self.now - self._last_spot.get(e.eid, e.first_seen) < self.cfg.emit_spot_interval_s:
            return
        if due and d.source is not None:
            self._explained_n[e.eid] = 0
            self._last_spot[e.eid] = self.now
            self._spots.append((d, e.eid))

    def _maybe_resplit(self, e: Entry) -> None:
        r = self.cfg.resplit_after_s
        if r is not None and e.eid in self._split_done and self.now - self._split_done[e.eid] >= r and e.eid not in self._split_queue:
            self._split_queue[e.eid] = self.now

    # ------------------------------------------------------------------ the work queues
    def _intake_items(self) -> list[tuple]:
        items = [("recheck", eid) for eid in self._rechecks]
        items += [("measure", e.eid) for e in self._unmeasured()]
        if self._checks_allowed() and (self._check_s() <= self.cfg.check_min_share * self._budget_total or not self._any_low()):
            items += [("spot", i) for i in range(min(1, len(self._spots)))]
            items += [("child", i) for i in range(min(1, len(self._child_checks)))]
        return items

    def _checks_allowed(self) -> bool:
        """Spot and child checks have used less than check_share of the budget given so far."""
        return self._check_s() <= self.cfg.check_share * self._budget_total

    def _check_s(self) -> float:
        return self.seconds["spot"] + self.seconds["spot_verify"] + self.seconds["child_checks"]

    def _spot_labelled(self, e: Entry) -> bool:
        """A settled entry (candidate or better) already labels most of this entry's box: a second look."""
        for o in self.ledger.overlap(e.f_lo, e.f_hi, ("settled",)):
            if o.eid != e.eid and o.stage_level >= Level.CANDIDATE:
                ov = min(o.f_hi, e.f_hi) - max(o.f_lo, e.f_lo)
                if ov >= 0.5 * max(e.f_hi - e.f_lo, 1.0):
                    return True
        return False

    def persistence(self, e: Entry) -> float:
        """Frames with a detection of the entry / frames of its band since it was first seen (at least
        persistence_min_frames: an emitter seen once, just now, is not yet known to be always on)."""
        frames = max(self.cfg.persistence_min_frames, self.look_frames.get(e.look, 1) - self._frame0.get(e.eid, 0) + 1)
        return min(1.0, e.frames / frames)

    def _next_window(self, e: Entry) -> float:
        k = len(e.attempts)
        base = max(self.cfg.first_window_s, 1.5 * _min_duration(e.waveforms))
        return min(self.cfg.max_window_s, base * self.cfg.window_growth ** k)

    def score(self, e: Entry) -> tuple[float, float, float, float]:
        """(score, V, P, C) of a measured pending entry: expected channels labelled per second of work."""
        novelty = 0.5 if self._spot_labelled(e) else 1.0
        v = novelty * (0.5 + 0.5 * self.persistence(e))
        k = len(e.attempts)
        q = 1.0
        for w in e.waveforms:
            q *= 1.0 - self.cost.p_success(w, e.params.snr_db, k)
        p = 1.0 - q
        c = self.cost.attempt_s(e.waveforms, self._window_s_estimate(e))
        return v * p / max(c, 1e-3), v, p, c

    def _window_s_estimate(self, e: Entry) -> float:
        ev = self._evidence.get(e.eid)
        if ev and all(x.kind == "snippet" for x in ev):
            return sum(x.dur for x in list(ev)[-self.cfg.max_snippets_per_attempt:])
        return self._next_window(e)

    def _backlog_items(self) -> list[tuple]:
        out = []
        self._top_sweep = 0.0
        if self.cfg.sweeps and self._chan:
            out += self._sweep_items()
        if self._ebands and (em := self._emit_items()):
            out += em
            self._top_sweep = max(self._top_sweep, max(-x[1] for x in em))
        if self._ebands and self.cfg.nr_average:
            out += self._avg_items()
        for e in list(self.ledger.entries.values()):     # a copy: _drop_child below removes entries from the ledger
            if e.eid not in self.ledger.entries or e.state != "pending" or e.stage != "measured":
                continue
            if self._next_ok.get(e.eid, -math.inf) > self.now or not self._ready(e):
                continue
            if e.kind == "child" and e.parent and self._child_work.get(e.parent, 0.0) >= self.cfg.max_child_work_s:
                self._drop_child(e, "child work cap of the parent reached")
                continue
            s = self.score(e)[0]
            if e.kind == "child":                         # children: the likely ones first (raster, energy), then the score
                r = self._child_rank.get(e.eid, (1, 0.0))
                out.append((2 + 0.5 * r[0] + 1e-3 * max(min(r[1], 0.0), -400.0), -s, "attempt", e.eid))
            else:
                out.append((0, -s, "attempt", e.eid))
        sibs: dict = {}                                               # co-resident waveforms: behind ordinary work, those of one
        for (eid, w), due in self._sib_queue.items():                 # entry together (they read one cut and its front end)
            e = self.ledger.entries.get(eid)
            if e is None or due > self.now or not self._sib_ready(e, w):
                continue
            p = self.cost.p_success(w, e.params.snr_db, int(e.absent.get(w, {}).get("n", 0)))
            won, tried = self._sib_tries.get((e.waveform_id, w), (0, 0))
            # looked for before without success, or not found beside the last entries of this waveform (HT beside 802.11b)
            again = int(e.absent.get(w, {}).get("n", 0)) > 0 or (won + 1) / (tried + 2) < 0.25
            sibs.setdefault((eid, again), []).append((-0.5 * p / max(self.cost.sibling_s(w, self._sib_window(e, w)), 1e-3), (eid, w)))
        # a first probe is work like any other: it goes when it labels more per second than a search (a beacon probe of 13 ms, an HD
        # Radio probe of 3); a repeated one waits for everything that may label a channel
        out += [(1.2 if again else 0, min(x[0] for x in rows), "sibling", key) for (_, again), rows in sibs.items() for _, key in rows]
        for eid, due in self._follow_queue.items():                  # identity follow-ups: behind the co-resident probes
            e = self.ledger.entries.get(eid)
            if e is None or due > self.now or not self._follow_ready(e):
                continue
            out.append((1.5, -1.0 / max(self.cost.attempt_s([e.waveform_id], self._follow_window(e)), 1e-3), "followup", eid))
        out.sort(key=lambda x: (x[0], x[1]))
        self._back_class = out[0][0] if out else 0.0
        return [(k, key) for _, _, k, key in out]

    def idle(self) -> bool:
        """Nothing can be worked now: no intake, no attempt due, no split queued."""
        return (not self._intake_items() and not self._backlog_items() and not (self.cfg.split_wide and self._split_queue)
                and not self._low() and self._guess_due() is None and not self._beside_next())

    def backlog(self) -> dict:
        """Lengths of the queues (pending entries by stage, spot checks, re-checks, splits, waiting on back-off)."""
        pend = [e for e in self.ledger.entries.values() if e.state == "pending"]
        return {"unmeasured": sum(e.stage in ("unmeasured", "sighted") for e in pend), "sighted": sum(e.stage == "sighted" for e in pend),
                "low": sum(e.stage == "unmeasured" and bool(e.sighting.get("low")) for e in pend),
                "measured": sum(e.stage in ("measured", "swept") for e in pend),
                "waiting": sum(e.stage == "measured" and (self._next_ok.get(e.eid, -math.inf) > self.now or not self._ready(e)) for e in pend),
                "spots": len(self._spots),
                "rechecks": len(self._rechecks), "splits": len(self._split_queue)}

    def _estimate(self, item: tuple) -> float:
        kind, key = item
        if kind == "sweep":
            c = self._chan[key]
            win = self._sweep_window(c)
            return self.cost.sweep_cost(c.waveform, win[2] - win[1] if win else 0.0)
        if kind == "beside":
            return self._estimate(("sweep", key[0]))
        if kind == "emit":
            return self._emit_estimate(key)
        if kind == "average":
            return self._avg_estimate(key)
        if kind == "describe":                                            # a bulk batch, or nothing: it waits for the credit
            if self._engine() != "batch":
                return self.cost.stage1_s
            n = min(len(self._low()), self.cfg.measure_min_batch)         # as _prefetch: at most measure_max_debt_s of debt
            return max(1e-3, n * (self.cost.stage1_bulk_s or 0.02) - self.cfg.measure_max_debt_s)
        if kind == "guess":
            return self._guess_estimate(key)
        if kind == "measure" and key in self._pre:
            return self.cost.decide_s                                     # measured ahead: the look-up is left
        if kind == "measure" and self.cost.n_stage1_batch:
            ev = [x for x in self._evidence.get(key, ()) if x.source is not None]
            if ev and self._batchable(ev):
                return self.cost.stage1_entry_s            # this item measures a batch sized to the credit (_prefetch)
        if kind == "spot" and self._spots:
            e = self.ledger.entries.get(self._spots[0][1])
            if e is not None and self._swept(e.waveform_id) and self._sweepable(self._spots[0][0]):
                return self._spot_cost                                    # the first of a batch (Intake._spot_channels)
        if kind in ("measure", "spot"):
            return self.cost.stage1_s
        if kind == "child":
            c = self.ledger.entries.get(self._child_checks[0][1]) if self._child_checks else None
            return self.cost.attempt_s([c.waveform_id], self.cfg.spot_verify_min_s) if (c is not None and c.waveform_id) else 0.0
        if kind == "recheck":
            e = self.ledger.entries.get(key)
            return self.cost.attempt_s([e.waveform_id] if e and e.waveform_id else [], 0.05) if e else 0.0
        if kind == "attempt":
            e = self.ledger.entries[key]
            return self.cost.attempt_s(e.waveforms, self._window_s_estimate(e))
        if kind == "sibling":
            e = self.ledger.entries.get(key[0])
            return self.cost.sibling_s(key[1], self._sib_window(e, key[1])) if e else 0.0
        if kind == "followup":
            e = self.ledger.entries.get(key)
            return self.cost.attempt_s([e.waveform_id], self._follow_window(e)) if e else 0.0
        return self.cost.stage1_s

    # ------------------------------------------------------------------ step: work inside the budget
    def step(self, budget_s: float) -> dict:
        """Work the queues until the budget (plus carried credit) is spent. Returns what was done in this step."""
        self.stats["steps"] += 1
        self._budget_total += float(budget_s)
        self.credit = min(self.credit + float(budget_s), self.cfg.max_credit_s)
        done = {"items": 0, "intake_s": 0.0, "backlog_s": 0.0, "split_s": 0.0, "describe_s": 0.0, "beside_s": 0.0, "deferred": 0, "overrun": False}
        if len(self.ledger.entries) and self.cfg.max_pending:
            self._bound_backlog()
        intake: deque = deque()
        back: deque = deque()
        mark = time.perf_counter()
        self._beside_due = None                          # (the signal of more channels is there now)
        while self.credit > 0:
            intake = deque(x for x in intake if self._valid(x)) or deque(self._intake_items())
            back = deque(x for x in back if self._valid(x)) or deque(self._backlog_items())
            # fair share over the whole run (a per-step share would let intake take every step's first item and starve the
            # backlog whenever a step's budget fits one item)
            spent = self._share["intake_s"] + self._share["backlog_s"]
            split_due = self.cfg.split_wide and self._split_queue and self.splitter is not None
            hold = self._emit_soon()                     # the first searches of a band wait for their quarter second of signal: no debt is
                                                         # made meanwhile with work that can only describe
            if self.seconds["beside"] < self.cfg.beside_share * self._budget_total and (aside := self._beside_next()) and self._estimate(("sweep", aside[0])) <= self.credit:
                q, bucket = deque([("beside", aside)]), "beside_s"
            elif split_due and (intake or back) and self.seconds["split"] < self.cfg.split_share * self._budget_total:
                # a split is cheap (a spectrogram of one box) and it is what finds sub-channels: it does not wait until
                # nothing else is left (on LMR 800 at 1x it never ran), it takes up to split_share of the budget first
                q, bucket = deque([("split", min(self._split_queue, key=self._split_queue.get))]), "split_s"
            elif (self.cfg.guess_min_share and self.seconds["guesses"] < self.cfg.guess_min_share * self._budget_total
                  and (due := self._guess_due()) and self._guess_estimate(due) <= self.credit):
                q, bucket = deque([("guess", due)]), "describe_s"
            elif intake and back and (self._sweep_first(intake[0]) if back[0][0] in ("sweep", "emit") else
                                      intake[0][0] in ("spot", "child") and self._check_s() > self.cfg.check_min_share * self._budget_total):
                q, bucket = back, "backlog_s"
            elif intake and (not back or self._share["intake_s"] <= self.cfg.intake_share * max(spent, 1e-9)):
                q, bucket = intake, "intake_s"
            elif back and 1.1 < self._back_class < 2 and not hold and (due := self._guess_due()):
                q, bucket = deque([("guess", due)]), "describe_s"
            elif back and 1.1 < self._back_class < 2 and not hold and (low := self._low()):
                # repeated probes for coexisting waveforms and identity follow-ups label less per second than describing what no
                # stage has looked at: the measurements go first
                q, bucket = deque([("describe", low[0].eid)]), "describe_s"
            elif back:
                q, bucket = back, "backlog_s"
            elif hold:
                break
            elif self.cfg.split_wide and self._split_queue and self.splitter is not None:
                q, bucket = deque([("split", min(self._split_queue, key=self._split_queue.get))]), "split_s"
            elif due := self._guess_due():                # a last best guess costs a twentieth of a description and needs none of its results
                q, bucket = deque([("guess", due)]), "describe_s"
            elif low := self._low():
                q, bucket = deque([("describe", low[0].eid)]), "describe_s"
            elif aside := self._beside_next():
                q, bucket = deque([("beside", aside)]), "beside_s"
            else:
                break
            item = q[0]
            est = self._estimate(item)
            if est > self.credit and self.credit < self.cfg.max_credit_s:
                done["deferred"] += 1
                self.stats["deferred"] += 1
                break
            q.popleft()
            group = [item]
            if item[0] == "attempt" and self.cfg.group_attempts:
                # phase 8P: the attempts due next whose expected costs fit the credit go together (_attempt_group)
                tot = est
                while q and q[0][0] == "attempt" and len(group) < self.cfg.attempt_group_max:
                    est2 = self._estimate(q[0])
                    if tot + est2 > self.credit:
                        break
                    group.append(q.popleft())
                    tot += est2
            elif item[0] == "sibling":
                # one coexisting waveform on every channel due for it
                tot = est
                for x in [x for x in q if x[0] == "sibling" and x[1][1] == item[1][1] and self._valid_sibling(x[1])]:
                    est2 = self._estimate(x)
                    if len(group) >= self.cfg.attempt_group_max or tot + est2 > self.credit + self.cfg.sweep_max_debt_s:
                        break
                    group.append(x)
                    tot += est2
            elif item[0] == "sweep":
                # phase 9L: one waveform on every channel due for it, as many as the credit and a bounded debt pay for
                tot = est
                for x in [x for x in q if x[0] == "sweep" and x[1][0] == item[1][0]]:
                    est2 = self._estimate(x)
                    if len(group) >= self.cfg.sweep_group_max or tot + est2 > self.credit + self.cfg.sweep_max_debt_s:
                        break
                    group.append(x)
                    tot += est2
            t0 = time.perf_counter()
            if item[0] == "sweep":
                kids = all(self.ledger.entries[i].kind == "child" for _, k in group for i in self._chan[k].waiting if i in self.ledger.entries) \
                    and any(self._chan[k].waiting for _, k in group)
                n = self._sweep([k for _, k in group])
                dt = time.perf_counter() - t0
                self.seconds["children" if kids else "stage23"] += dt
                self.sweep_s += dt
                self.trace.append({"t": round(self.now, 4), "item": "sweep", "entry": item[1][0], "s": round(dt, 4), "channels": n})
            elif item[0] == "beside":
                w, n = self._beside_work(item[1], self.credit)
                dt = time.perf_counter() - t0
                self.seconds["beside"] += dt
                self.trace.append({"t": round(self.now, 4), "item": "beside", "entry": w, "s": round(dt, 4), "channels": n})
            elif item[0] == "emit":
                n = self._emit_work(item[1])
                dt = time.perf_counter() - t0
                self.seconds["stage23"] += dt
                self.sweep_s += dt
                self.trace.append({"t": round(self.now, 4), "item": "emit", "entry": item[1][1], "s": round(dt, 4), "channels": n})
            elif item[0] == "average":
                n = self._avg_work(item[1])
                dt = time.perf_counter() - t0
                self.seconds["stage23"] += dt
                self.trace.append({"t": round(self.now, 4), "item": "average", "entry": item[1], "s": round(dt, 4), "channels": n})
            elif item[0] == "sibling":
                self._sibling(*[k for _, k in group])
                self.trace.append({"t": round(self.now, 4), "item": "sibling", "entry": item[1][1], "s": round(time.perf_counter() - t0, 4), "channels": len(group)})
            elif len(group) > 1:
                self._run_group(group)
            else:
                self._run(item)
            dt = time.perf_counter() - t0
            if item[0] not in ("attempt", "beside"):                     # intake, spot checks, re-checks and splits change the queues
                intake, back = deque(), deque()
            now_ = time.perf_counter()
            self.credit -= now_ - mark                   # the item and what choosing it took
            self.seconds["scheduling"] += now_ - mark - dt
            mark = now_
            done[bucket] += dt
            if bucket in self._share:
                self._share[bucket] = 0.999 * self._share[bucket] + dt          # slowly forgetting totals
            done["items"] += len(group)
            if self.credit < 0:
                done["overrun"] = True
                self.stats["overruns"] += 1
                self.overrun_s += -self.credit
                break
        if self.ledger.expire_after_s is not None:
            self.ledger.expire(self.now)
        self._name_again()
        now_ = time.perf_counter()
        self.credit -= now_ - mark
        self.seconds["scheduling"] += now_ - mark
        return done

    def _valid(self, item: tuple) -> bool:
        """Is a queued item still worth running (its entry still in the state that queued it)?"""
        kind, key = item
        if kind == "sibling":
            return self._valid_sibling(key)
        if kind == "followup":
            e = self.ledger.entries.get(key)
            return key in self._follow_queue and self._follow_queue[key] <= self.now and e is not None and self._follow_ready(e)
        if kind == "spot":
            return bool(self._spots)
        if kind == "child":
            return bool(self._child_checks)
        if kind == "recheck":
            return key in self._rechecks
        if kind == "emit":
            return self._emit_valid(key)
        if kind == "average":
            return self._avg_due(self._ebands.get(key))
        if kind == "sweep":
            return key in self._chan and self._sweep_rested(self._chan[key]) and self._sweep_window(self._chan[key]) is not None
        e = self.ledger.entries.get(key)
        if e is None or e.state != "pending":
            return False
        if kind == "measure":
            return e.stage == "unmeasured"
        return e.stage == "measured" and self._next_ok.get(key, -math.inf) <= self.now and self._ready(e)

    def _valid_sibling(self, key: tuple) -> bool:
        e = self.ledger.entries.get(key[0])
        return key in self._sib_queue and self._sib_queue[key] <= self.now and e is not None and self._sib_ready(e, key[1])

    def _run(self, item: tuple) -> None:
        kind, key = item
        t0 = time.perf_counter()
        if kind == "measure":
            self._intake(key)
        elif kind == "describe":
            self._describe(key)
        elif kind == "spot":
            if not self._spot_channels():
                d, eid = self._spots.popleft()
                if d.end >= self._held_from():
                    with self._at(self._came(d)):
                        self._spot_check(d, eid)
        elif kind == "child":
            d, cid = self._child_checks.popleft()
            if d.end >= self._held_from():
                with self._at(self._came(d)):
                    self._child_check(d, cid)
        elif kind == "recheck":
            d = self._rechecks.pop(key)
            if d.end < self._held_from():                  # the box that saw it again is gone: its newest one, if that is held
                d = self._last_det.get(key) or d
            if d.end >= self._held_from():                 # (else the entry stays stale, and is asked again when it is seen again)
                with self._at(self._came(d)):
                    self._recheck(key, d)
        elif kind == "attempt":
            self._attempt(key)
        elif kind == "split":
            with self._at(self._first_time(self._split_queue.get(key, self.now), lambda: (d := self._last_det.get(key)) is not None and d.t0 >= self._held_from())):
                self._split(key)
        elif kind == "sibling":
            self._sibling(key)
        elif kind == "followup":
            with self._at(self._follow_due(key)):
                self._followup(key)
        elif kind == "guess":
            self._guess_work(key)
        self.trace.append({"t": round(self.now, 4), "item": kind, "entry": key if isinstance(key, str) else (key[0] if kind in ("sibling", "guess") else ""),
                           "s": round(time.perf_counter() - t0, 4)})

    def _run_group(self, group: list[tuple]) -> None:
        """Attempts of several entries in one go (phase 8P, _attempt_group); one trace row each, the group's time shared."""
        t0 = time.perf_counter()
        done = self._attempt_group([key for _, key in group])
        self.stats["grouped_steps"] += 1
        self.stats["grouped_attempts"] += len(done)
        share = (time.perf_counter() - t0) / max(len(group), 1)
        for kind, key in group:
            self.trace.append({"t": round(self.now, 4), "item": kind, "entry": key, "s": round(share, 4), "grouped": len(group)})

    def _bound_backlog(self) -> None:
        pend = [e for e in self.ledger.entries.values() if e.state == "pending"]
        if len(pend) <= self.cfg.max_pending:
            return
        ranked = sorted(pend, key=lambda e: (e.stage == "measured" and self.score(e)[0]) or e.detections * 1e-6)
        for e in ranked[: len(pend) - self.cfg.max_pending]:
            self.stats["dropped"] += 1
            self._forget(e.eid)
            self.ledger.remove(e.eid)

    # ------------------------------------------------------------------ stage 1: intake, spot checks
    def _windowed(self, dets: list[Detection], max_samples: int | None = None) -> tuple:
        """(source view, local regions, capture regions, offset) for measuring these detections of one source."""
        src = dets[-1].source
        dets = [x for x in dets if x.source is src]
        pad = self.cfg.measure_pad_s
        loc0 = min(x.t0 for x in dets) - dets[-1].src_t0
        loc1 = max(x.end for x in dets) - dets[-1].src_t0
        if dets[-1].kind == "snippet":
            w0, w1 = 0.0, src.duration
        else:
            w0, w1 = max(0.0, loc0 - pad), min(src.duration, loc1 + pad)
            if self._batchable(dets):
                from ..core.channelizer import decimation
                bw = max(max(x.f_hi for x in dets) - min(x.f_lo for x in dets), 2.0 * max(x.bin_hz for x in dets))
                q = decimation(src.rate, bw, 2.5)                             # the measured (wide) band's decimation
                if self.cfg.measure_windows == "pow2":
                    w0, w1 = pow2_window(w0, w1, src.rate, q, self.cfg.measure_min_samples, max_samples or self.cfg.measure_max_samples)
                else:
                    cap = self.cfg.measure_max_samples
                    if cap and w1 - w0 > cap * q / src.rate:                  # the newest part of the evidence only
                        w0 = w1 - cap * q / src.rate
                    if self.cfg.measure_windows == "grid":
                        w0, w1 = quantized_window(w0, w1, src.rate)
                dets = [x for x in dets[:-1] if x.end - x.src_t0 > w0] + [dets[-1]]
        view = WindowSource(src, w0, w1)
        regs, cregs = [], []
        for x in dets:
            lt = x.t0 - x.src_t0
            regs.append(Region(x.look, x.f_lo, x.f_hi, lt - w0, x.dur, x.meta.get("look_frame", x.frame), x.rate or src.rate, x.fc_cap or src.fc,
                               x.bin_hz, x.row_s or x.dur, x.frame_s or max(x.dur, 1e-6)))
            cregs.append(Region(x.look, x.f_lo, x.f_hi, lt, x.dur, x.meta.get("look_frame", x.frame),
                                x.rate or src.rate, x.fc_cap or src.fc, x.bin_hz, x.row_s or x.dur, x.frame_s or max(x.dur, 1e-6)))
        return view, regs, cregs, dets

    def _engine(self) -> str:
        """The stage-1 measurement engine: LiveConfig.measure_engine, else measure_batch.current_engine()."""
        return self.cfg.measure_engine or mb.current_engine()

    @staticmethod
    def _channelizer_of(src):
        """The Channelizer a batched measurement cuts windows of `src` from: a recording (CaptureIQ, its channelizer on
        the default backend) or a Channelizer itself; None for anything else (a snippet is measured the legacy way)."""
        if isinstance(src, CaptureIQ):
            return src.channelizer()
        if isinstance(src, Channelizer):
            return src
        return None

    def _batchable(self, dets: list[Detection]) -> bool:
        return self._engine() == "batch" and dets[-1].kind == "recording" and self._channelizer_of(dets[-1].source) is not None

    def _track_of(self, dets: list[Detection], max_samples: int | None = None) -> tuple:
        """(track, source view, detections) of these detections (one source): the track built as build_tracks would
        (band edges, duty, persistence over the frames they span, temporal class), its regions in view time, and the
        band-only IQ features of a recording."""
        view, regs, cregs, dets = self._windowed(dets, max_samples)
        frames = max(1, max(r.frame for r in regs) - min(r.frame for r in regs) + 1)
        t = Track(0, regs)
        t.core = list(regs)
        _track_stats(t, frames)
        if dets[-1].kind == "recording" and dets[-1].data_path is not None:
            ct = Track(0, cregs)
            ct.core = list(cregs)
            _track_stats(ct, frames)
            try:
                t.iq = iq_features(ct, dets[-1].data_path, dets[-1].dtype, self.grids)
            except Exception as ex:  # noqa: BLE001
                t.iq = {"error": f"{type(ex).__name__}: {str(ex)[:80]}"}
        return t, view, dets

    @staticmethod
    def _legacy_sdw(t: Track, view) -> dict:
        try:
            return measure_track(t, view)
        except (OutOfSpan, ValueError, IndexError) as ex:
            return {"measured": False, "error": f"{type(ex).__name__}: {str(ex)[:120]}"}

    def _sdw_one(self, t: Track, view, dets: list[Detection]) -> dict:
        """The SDW of one track on its view: the batched measurement (a batch of one) when the engine is batch and the
        source is a recording, else measure_track."""
        if self._batchable(dets) and isinstance(view, WindowSource):
            return mb.measure_windows([(t, view.w0, view.w1)], self._channelizer_of(view.base),
                                      fallback=lambda i: self._legacy_sdw(t, view))[0]
        return self._legacy_sdw(t, view)

    def _measure(self, dets: list[Detection], pre: tuple | None = None) -> tuple:
        """Stage 1 on these detections (one source): (track, sdw, decision, seconds, band). `pre`: (track, view,
        detections, sdw, seconds) measured ahead in a batch (_prefetch); its seconds are this entry's share."""
        t0 = time.perf_counter()
        if pre is not None:
            t, view, dets, sdw, dt_pre = pre
        else:
            t, view, dets = self._track_of(dets)
            sdw, dt_pre = self._sdw_one(t, view, dets), 0.0
        band = self._band_stats(dets[-1].look, t, sdw, dets[-1].src_t0 + view.w0)
        dn = decide_v2(t, sdw, band, self._library_of(dets[-1]), self.cfg.margin)
        if pre is not None:
            self.cost.learn_decide(time.perf_counter() - t0)
        dt = time.perf_counter() - t0 + dt_pre
        self.cost.learn_stage1(dt)
        return t, sdw, dn, dt, band

    def _intake_evidence(self, eid: str) -> list[Detection]:
        """The detections intake measures for a pending entry: the newest and those of its source within
        measure_window_s before it (empty: no IQ)."""
        ev = [x for x in self._seen_of(eid) if x.source is not None]
        if not ev:
            return []
        newest = ev[-1]
        return [x for x in ev[:-1] if x.source is newest.source and newest.end - x.t0 <= self.cfg.measure_window_s] + [newest]

    def _unmeasured(self) -> list[Entry]:
        """Unmeasured pending entries in intake order (children last, second looks after first ones, most seen first)."""
        unm = [e for e in self.ledger.entries.values() if e.state == "pending" and e.stage == "unmeasured" and not e.sighting.get("low") and not self._gone(e)]
        unm.sort(key=lambda e: (e.kind == "child", self._child_rank.get(e.eid, (0, 0.0)), self._spot_labelled(e), -e.detections, e.first_seen))
        return unm

    def _prefetched(self, eid: str, ev: list[Detection]) -> tuple | None:
        """The stage-1 result of this entry measured ahead in a batch; else, with the batch engine, measure it now in
        one batch with the other unmeasured entries (_prefetch). A result measured in an earlier step, before more
        detections of the entry arrived, is used as it is (counted in stats["stage1_earlier"]): the work is done, and
        the detections it was measured on are the entry's own; the novelty test and the attempts see the new ones."""
        p = self._pre.pop(eid, None)
        if p is not None:
            if p[0] != tuple(x.det_id for x in ev):
                self.stats["stage1_earlier"] += 1
            return p[1]
        if not self._batchable(ev):
            return None
        self._prefetch(eid)
        p = self._pre.pop(eid, None)
        return p[1] if p is not None else None

    def _describe(self, eid: str) -> None:
        """Measure, in one bulk batch, the entries a measurement can only describe (Intake._low), as many as the credit pays
        for (at least measure_min_batch: the item waited for that credit). An entry a channel verified meanwhile explains
        is folded instead."""
        low = []
        for e in self._low():
            ev = self._evidence.get(e.eid)
            hits = [h for h in (self.known(ev[-1])[0] if ev and self._sweepable(ev[-1]) else []) if h.eid != e.eid]
            if hits:
                self._fold(e, hits[0], "folded_channel")
            else:
                low.append(e.eid)
        n = max(1, min(self.cfg.measure_batch_max, max(self.cfg.measure_min_batch, int(max(self.credit, 0.0) / max(self.cost.stage1_bulk_s or 0.02, 1e-3)))))
        batch = [i for i in low[:n]] if self._engine() == "batch" else low[:1]
        if self._engine() == "batch" and batch:
            self._prefetch(batch[0], batch)
        for i in batch:
            if i in self.ledger.entries:
                self._intake(i)
                self.stats["described"] += 1

    def _prefetch(self, first: str, batch: list | None = None) -> None:
        """Measure entry `first` and the next unmeasured entries (intake order) in batched calls, one per recording
        (stage1_lut.measure_batch.measure_windows: each on its own window, windows of equal length in one batch), as
        many as the credit pays for at the learned seconds per entry (at most measure_batch_max; the first batch, before
        anything is learned, at most 16). Results wait in _pre (with the detections measured); each entry is charged
        its share of the batch's time."""
        order = batch or [first] + [e.eid for e in self._unmeasured() if e.eid != first and e.eid not in self._pre]
        cap = self.cfg.measure_batch_max if self.cost.n_stage1_batch else min(16, self.cfg.measure_batch_max)
        cap = max(1, min(cap, int(max(self.credit, 0.0) / max(self.cost.stage1_entry_s, 1e-3)) if self.credit < self.cfg.max_credit_s else cap))
        # a batch costs ~50 ms of launches per group whatever its size: batches of one or two (all a frame's credit pays for at
        # 1x) measure a fifth of what the same seconds measure in bulk, so a batch takes at least measure_min_batch entries
        # and the debt it leaves is paid back by the next steps (counted as an overrun); at most measure_max_debt_s of debt
        # at the learned seconds per entry (under load a batch of 32 took 2-5 s, and the stream waited for the debt)
        # (the bound uses what bulk batches cost per entry: small batches cost several times more per entry, and sizing
        # the minimum by them kept every batch small; before any bulk batch the minimum is taken whole, once)
        paid = cap
        bulk = self.cost.stage1_bulk_s
        k = int((max(self.credit, 0.0) + self.cfg.measure_max_debt_s) / max(bulk, 1e-3)) if bulk is not None else self.cfg.measure_min_batch
        cap = max(cap, min(self.cfg.measure_min_batch, self.cfg.measure_batch_max, k))
        if batch:
            cap = paid = len(batch)
        holders = self._measured_holders() if (cap > paid and self.cfg.measure_debt_skip_inside) else []
        jobs: dict[int, list] = {}
        n = 0
        for eid in order:
            if n >= cap:
                break
            if n >= paid and eid != first and holders and self._held(eid, holders):
                continue                                  # past the credit, a box inside a measured pending entry waits
            with self._at(self._measure_due(eid)):
                ev = self._intake_evidence(eid)
                if not ev or not self._batchable(ev):
                    continue
                t0 = time.perf_counter()
                t, view, dets = self._track_of(ev, self.cfg.low_max_samples if batch else None)
            jobs.setdefault(id(view.base), []).append((eid, tuple(x.det_id for x in ev), t, view, dets, time.perf_counter() - t0))
            n += 1
        for grp in jobs.values():
            t0 = time.perf_counter()
            base = grp[0][3].base
            sdws = mb.measure_windows([(t, view.w0, view.w1) for _, _, t, view, _, _ in grp], self._channelizer_of(base),
                                      fallback=lambda i, g=grp: self._legacy_sdw(g[i][2], g[i][3]))
            dt = time.perf_counter() - t0
            self.cost.learn_stage1_batch(dt + sum(j[5] for j in grp), len(grp))
            self.stats["stage1_batches"] += 1
            for (eid, key, t, view, dets, dt_track), sdw in zip(grp, sdws):
                self._pre[eid] = (key, (t, view, dets, sdw, dt_track + dt / len(grp)))

    def _measured_holders(self) -> list:
        """(f_lo, f_hi, slack) of the widest box of every pending entry already measured at CANDIDATE or better: an
        unmeasured box inside one is likely a fragment of it, settled for free when that entry verifies (a carrier's
        band, _absorb_fragments) or not at all."""
        out = []
        for o in self.ledger.entries.values():
            if o.state == "pending" and o.level >= Level.CANDIDATE and o.eid in self._s1 and o.footprints:
                fp = max(o.footprints, key=lambda f: f.bw)
                out.append((fp.f_lo, fp.f_hi, self.ledger.tol.channel_slack_bins * fp.bin_hz))
        return out

    def _held(self, eid: str, holders: list) -> bool:
        e = self.ledger.entries.get(eid)
        if e is None or not e.footprints:
            return False
        return any(all(fp.f_lo >= lo - s and fp.f_hi <= hi + s and fp.bw < hi - lo for fp in e.footprints) for lo, hi, s in holders)

    def _band_stats(self, look: str, t: Track, sdw: dict, offset: float) -> dict:
        """Hop / ACK / advertising-triplet statistics of a band from the coarse bursts of the recent measurements in
        it (the file pipeline's measure_band over a whole capture; here over the last few seconds measured)."""
        b = self._band.setdefault(look, {})
        if sdw.get("measured"):
            duty = sdw["coarse"].get("duty", 1.0)
            for x in sdw["coarse"].get("bursts", [])[:400]:
                ta = round(offset + x[0], 6)
                b[(round(t.fc, -3), ta)] = (ta, x[1], t.fc, t.bw, duty)
        if len(b) > 6000:
            for k in sorted(b, key=lambda k: b[k][0])[: len(b) - 5000]:
                del b[k]
        if len(b) < 6:
            return {}
        by_fc: dict = {}
        for ta, dur, fc, bw, duty in b.values():
            by_fc.setdefault((fc, bw), [duty, []])[1].append([ta, dur])
        fake = []
        for i, ((fc, bw), (duty, bursts)) in enumerate(by_fc.items()):
            tt = Track(i, [], fc=fc, bw=bw)
            fake.append((tt, {"measured": True, "coarse": {"duty": duty, "bursts": bursts}}))
        ts = [v[0] for v in b.values()]
        return measure_band(fake, max(max(ts) - min(ts), 1e-3))

    def _intake(self, eid: str) -> None:
        with self._at(self._measure_due(eid)):
            self._take_in(eid)

    def _take_in(self, eid: str) -> None:
        led = self.ledger
        e = led.entries.get(eid)
        if e is None or e.state != "pending" or e.stage != "unmeasured":
            return
        ev = self._intake_evidence(eid)
        if not ev:
            e.stage = "measured"
            self._park(e, "no IQ to measure")
            return
        newest = ev[-1]
        t, sdw, dn, dt, band = self._measure(ev, self._prefetched(eid, ev))
        self.stats["measured"] += 1
        self.seconds["children" if e.kind == "child" else "stage1"] += dt
        if e.kind == "child":
            self._child_work[e.parent] = self._child_work.get(e.parent, 0.0) + dt
        e.stage1_s += dt
        e.params = params_from_sdw(sdw, t.f_lo, t.f_hi, t.temporal)
        bin_hz = newest.bin_hz
        # the novelty test with the descriptor: an entry that explains it absorbs it
        hit = led.novelty(t.f_lo, t.f_hi, bin_hz, e.params, ("settled", "parked"), exclude=(eid,))
        if hit is not None:
            self._fold(e, hit, "merged_into_entry")
            return
        other = led.novelty(t.f_lo, t.f_hi, bin_hz, e.params, ("pending",), exclude=(eid,))
        if other is not None and other.stage == "measured" and other.kind == e.kind:
            self._fold(e, other, "merged_pending")
            return
        e.stage = "measured"
        self._stage_at[eid] = self.now
        self._s1[eid] = (t, sdw, band)
        self._set_stage1(e, t, dn, newest.rate or newest.source.rate)
        done = self._searched(e)
        if done:                                         # its channels were searched for these: the ladder does not repeat it
            had = bool(e.waveforms)
            e.waveforms = [w for w in e.waveforms if w not in done]
            if had and not e.waveforms:
                self._park(e, "channel searches found nothing: " + "|".join(sorted(done)))
                if eid in led.entries and self._wants_split(e):
                    self._split_queue.setdefault(eid, self.now)
                return
        if not e.waveforms:
            if e.kind == "child":
                self._drop_child(e, f"stage 1 only ({e.label_text}): nothing to verify")
                return
            if e.level >= Level.CANDIDATE:
                self._settle(e, f"stage 1 only: no verifier or demodulator for {e.label}")
            else:
                self._park(e, f"no stage-1 candidate ({dn[2]})")
        if self._wants_split(e) and eid not in self._split_done:
            self._split_queue.setdefault(eid, self.now)

    def _set_stage1(self, e: Entry, t: Track, dn, rate: float) -> None:
        best, matches, why = dn
        alts = dn.alternatives
        e.unguess()
        for m in matches:
            self._records.setdefault(m.entry.get("id", ""), m.entry)
        lv = self._ladder_view(dn)
        e.waveforms = ladder_waveforms(t, lv[0], lv[1], rate, self.cfg.max_protocols)
        self._reach(e, "measured")
        if best is not None:
            self._reach(e, "candidate")
            e.label, e.library_entry, e.level, e.confidence = best.label, best.entry["id"], Level.CANDIDATE, candidate_confidence(best.conf)
        elif alts:
            self._reach(e, "candidate")
            e.alternatives = [m.label for m in alts]
            e.label, e.library_entry = "|".join(e.alternatives), alts[0].entry["id"]
            e.level, e.confidence = Level.CANDIDATE, candidate_confidence(alts[0].conf)
        else:
            e.label, e.level, e.confidence = "signal", Level.DETECTED, 0.0
            e.note = str(why)[:200]
        self._relabel_members(e)

    def _splittable(self, e: Entry) -> bool:
        """Wide enough to hold more than one channel: at least twice the narrowest channel of the records whose band
        holds it (or, where no record has a raster there, 16 detector bins). A channel-sized box is not split, nor one whose
        channels were all searched for already (LiveEmitters)."""
        if self._emit_only(e):
            return False
        bw = e.params.bw_hz
        widths = [float(x["bandwidth_hz"].get("nominal", x["bandwidth_hz"]["max"])) for x in self.library["entries"]
                  if x.get("raster") and "bandwidth_hz" in x and x.get("kind") != "cross_track"
                  and any(lo < e.f_hi and hi > e.f_lo for lo, hi in x.get("freq_ranges_hz", []))]
        if widths:
            return bw >= 2.0 * min(widths)
        return bw >= 16.0 * max(fp.bin_hz for fp in e.footprints)

    def _wants_split(self, e: Entry) -> bool:
        """A box with no stage-1 candidate, or several times wider than the widest channel of the records whose band
        holds it (the background splitter's trigger; attempts that all failed are added by _park). Never a box too
        narrow to hold two channels (_splittable)."""
        if not self.cfg.split_wide or e.kind == "child" or not self._splittable(e):
            return False
        return e.stage_level < Level.CANDIDATE or self._wide(e)

    def _wide(self, e: Entry) -> bool:
        """Several times (split_ratio) wider than the widest channel of the records whose band holds the box."""
        widest = 0.0
        for x in self.library["entries"]:
            if x.get("kind") == "cross_track" or "bandwidth_hz" not in x:
                continue
            if any(lo <= e.params.fc_hz <= hi for lo, hi in x.get("freq_ranges_hz", [])):
                widest = max(widest, float(x["bandwidth_hz"]["max"]) * max(1, int(x.get("raster_multiples") or 1)))
        return widest > 0 and e.params.bw_hz >= self.cfg.split_ratio * widest

    def _spot_check(self, d: Detection, eid: str) -> None:
        """Measure one explained detection of entry `eid`. Its descriptor must still fit the entry (the novelty test);
        when the entry's waveform has a verifier and the detection is strong enough for it, the verifier must also
        find its signature on a window ending at the detection (stage 2 only: a P25 entry and a DMR, analog FM or
        POCSAG newcomer on the same 12.5 kHz channel measure alike). Two consecutive misses open a new entry."""
        led = self.ledger
        e = led.entries.get(eid)
        if e is None:
            return
        t, sdw, dn, dt, band = self._measure([d])
        self.stats["spot_checks"] += 1
        self.seconds["spot"] += dt
        p = params_from_sdw(sdw, t.f_lo, t.f_hi, t.temporal)
        hit = led.novelty(d.f_lo, d.f_hi, d.bin_hz, p, ("settled", "parked"))
        if hit is not None and hit.eid != eid and hit.stage_label != e.stage_label:
            self._spot_suspect.pop(eid, None)
            self.stats["spot_other"] += 1
            self._label(d, self._explained_label(d, [hit]))
            return
        # the verifier, when it can test this detection, decides; the descriptor only when it cannot
        state, why = self._spot_verify(e, d, p)
        if state == "verified" or (state == "untested" and hit is not None):
            self._spot_suspect.pop(eid, None)
            self.stats["spot_ok"] += 1
            e.params = merge_params(e.params, p) if (e.params.n < 32 and hit is not None) else e.params
            return
        if state == "missed":
            # another entry of the stack on this footprint whose waveform does verify here explains it
            for o in led.geometry_match(d.f_lo, d.f_hi, d.bin_hz, ("settled", "parked")):
                if o.eid != eid and o.waveform_id and o.waveform_id != e.waveform_id and self._spot_verify(o, d, p)[0] == "verified":
                    self._spot_suspect.pop(eid, None)
                    self.stats["spot_other"] += 1
                    self._label(d, self._explained_label(d, [o]))
                    return
        else:
            why = "; ".join(compare_params(p, e.params, led.tol)) or "geometry"
        by = "verifier" if state == "missed" else "descriptor"
        # something new on this footprint: once the next spot check sees it again, one new entry
        n_sus = self._spot_suspect.get(eid, 0) + 1
        if n_sus < self.cfg.spot_confirm:
            self._spot_suspect[eid] = n_sus
            self.stats["spot_suspect"] += 1
            self._explained_n[eid] = max(self.cfg.spot_check_every - 1, 0)      # check the next detection of it
            self._last_spot[eid] = -math.inf
            return
        self._spot_suspect.pop(eid, None)
        if self._emitter_entry(e) and (any(o[0] == eid for i, o in self._spot_origin.items() if i in led.entries) or self._emit_relist(e, why)):
            return                                       # its newcomer is in the ledger already, or its channel is searched for one
        self.stats["spot_new"] += 1
        if by == "verifier":
            self.stats["spot_verify_opens"] += 1
        if len(self.spot_log) < 200:
            self.spot_log.append({"t": round(self.now, 4), "entry": eid, "label": e.label, "fc_mhz": round(d.fc / 1e6, 4), "bw_khz": round(d.bw / 1e3, 1),
                                  "why": why, "by": by})
        n = Entry(led.new_id(), [Footprint(d.f_lo, d.f_hi, d.bin_hz)], p, stage="measured", look=d.look, first_seen=self.now,
                  last_seen=self.now, detections=1, frames=1, stage1_s=dt, parent=d.parent, kind="child" if d.parent else "detection",
                  note=f"spot check of {eid}: {why}"[:200])
        led.add(n)
        self._spot_origin[n.eid] = (eid, by, self.now)
        self._frame0[n.eid] = d.meta.get("look_frame", 0)
        self._evidence[n.eid] = deque([d])
        self._last_det[n.eid] = d
        self._s1[n.eid] = (t, sdw, band)
        self._set_stage1(n, t, dn, d.rate or d.source.rate)
        self._label(d, DetectionLabel(d.det_id, self._pending_text(n), "pending", n.level.name.lower(), n.confidence, [n.eid], n.library_entry))
        if not n.waveforms:
            if n.level >= Level.CANDIDATE:
                self._settle(n, "stage 1 only (spot check)")
            else:
                self._park(n, "no stage-1 candidate (spot check)")

    def _spot_verify(self, e: Entry, d: Detection, p: Params, bucket: str = "spot_verify") -> tuple[str, str]:
        """("verified" | "missed" | "untested", why). Runs the entry waveform's verifier (stage 2 only) on a window as long as
        the one that last verified the entry, ending at the detection, when the detection measured at least
        spot_verify_margin_db above the verifier's min_snr_db (window at least spot_verify_min_s). A detection too weak (or
        not measured) passes."""
        ver = registry.verifier(e.waveform_id) if (self.cfg.spot_verify and e.waveform_id and e.level >= Level.VERIFIED) else None
        if ver is None or d.source is None:
            return "untested", ""
        snr = p.snr_db
        if snr is None or snr < float(getattr(ver, "min_snr_db", 0.0) or 0.0) + self.cfg.spot_verify_margin_db:
            self.stats["spot_verify_weak"] += 1
            return "untested", ""
        won = [a for a in e.attempts if a.get("level") in ("verified", "confirmed") and a.get("window_s")]
        L = max(float(won[-1]["window_s"]) if won else 0.0, self.cfg.spot_verify_min_s, 1.5 * _min_duration([e.waveform_id]))
        if self._emitter_entry(e):                       # the window its searches start with
            L = max(self.cfg.spot_verify_min_s, spot_window(e.waveform_id))
        if d.kind == "snippet":
            view = WindowSource(d.source, 0.0, d.source.duration)
        else:
            end = max(0.0, min(d.source.duration, self.now - d.src_t0, d.end - d.src_t0))
            view = WindowSource(d.source, max(0.0, end - L), end)
            if self._emitter_entry(e) and view.duration < 0.9 * min(L, d.source.duration):
                return "untested", ""                      # a recording that just started: too little signal to miss anything
        lo, hi = (e.channel[0] - 0.5 * e.channel[1], e.channel[0] + 0.5 * e.channel[1]) if e.channel else (d.f_lo, d.f_hi)
        from ..core.types import Emission
        t0 = time.perf_counter()
        try:
            with blas_threads(1), stage_engine.stage_scope():                     # as cascade.run_stages
                v = ver.verify(Emission(source=view, f_lo=lo, f_hi=hi, snr_db=snr))
            state = "verified" if v.verified else ("missed" if v.attempted else "untested")
            why = "" if state != "missed" else f"{e.waveform_id} signature not found at {snr:.0f} dB on {view.duration * 1e3:.0f} ms"
        except Exception as ex:  # noqa: BLE001
            state, why = "untested", f"verifier error {type(ex).__name__}"
        dt = time.perf_counter() - t0
        self.seconds[bucket] += dt
        self.stats["spot_verify_runs" if bucket == "spot_verify" else "child_check_runs"] += 1
        return state, why

    # ------------------------------------------------------------------ stages 2 / 3
    def _usable(self, e: Entry) -> list[Detection]:
        """The evidence whose IQ still exists (iq_horizon_s)."""
        h = self._held_from()
        return [x for x in self._seen_of(e.eid) if x.source is not None and x.end >= h]

    def _windows(self, e: Entry) -> list[tuple]:
        """The signal the next attempt presents: [(source view, window_s, own detection or None, detection ids)]."""
        ev = self._usable(e)
        if not ev:
            return []
        k = len(e.attempts)
        if ev[-1].kind == "snippet":
            snips = [x for x in ev if x.kind == "snippet"][::-1]
            pick = snips[k * self.cfg.max_snippets_per_attempt: (k + 1) * self.cfg.max_snippets_per_attempt] or snips[: self.cfg.max_snippets_per_attempt]
            return [(WindowSource(x.source, 0.0, x.source.duration), x.source.duration, x, [x.det_id]) for x in pick]
        newest = ev[-1]
        src = newest.source
        L = self._next_window(e)
        pad = self.cfg.measure_pad_s
        loc_now = min(src.duration, self.now - newest.src_t0)            # causal: nothing after the time reached
        first = self._first_local(e, ev)                                 # nor before the entry's own first detection
        end = max(min(loc_now, max(newest.end - newest.src_t0 + 0.5 * L, first + L)), 0.0)
        start = max(0.0, first, end - L)
        start = max(start, self._held_from() - newest.src_t0)
        own = newest if (newest.t0 - newest.src_t0 - pad <= start + 1e-9 and newest.end - newest.src_t0 + pad >= end - 1e-9) else None
        ids = [x.det_id for x in ev if x.source is src and start <= x.t0 - x.src_t0 and x.end - x.src_t0 <= end]
        return [(WindowSource(src, start, end), end - start, own, ids)]

    def _ready(self, e: Entry) -> bool:
        """A recording window of the next attempt's length exists before the time reached (or the source holds no
        more): an attempt never presents less signal than its waveforms need while waiting would give it."""
        ev = self._usable(e)
        if not ev:
            return False                                 # its IQ is gone: wait until it is detected again
        x = ev[-1]
        if x.kind == "snippet":
            return True
        avail = min(x.source.duration, self.now - x.src_t0) - self._first_local(e, ev)
        if self.cfg.iq_horizon_s is not None:
            avail = min(avail, self.cfg.iq_horizon_s)
        return avail >= self._next_window(e) - 1e-9 or avail >= x.source.duration - 1e-9

    def _first_local(self, e: Entry, ev: list) -> float:
        """For an entry a spot check opened on another entry's footprint: the source time of its first detection (minus
        first_pad_s). Its attempts never present signal from before it was seen, so a newcomer on a channel is not
        judged on its predecessor's signal. 0 for every other entry (a fresh footprint has no predecessor)."""
        if e.eid not in self._spot_origin:
            return 0.0
        src = ev[-1].source
        t = min((x.t0 - x.src_t0 for x in ev if x.source is src), default=0.0)
        return max(0.0, t - self.cfg.first_pad_s)

    def _ladder_dn(self, e: Entry, t: Track, sdw: dict, band: dict):
        """The stage-1 decision an attempt's ladder starts from: fresh matches (the ladder edits them); an entry verified and
        waiting for more signal tries only its waveform again."""
        ev = self._evidence.get(e.eid)
        dn = self._ladder_view(decide_v2(t, sdw, band, self._library_of(ev[-1]) if ev else self.library, self.cfg.margin))
        if (e.level == Level.VERIFIED and e.waveform_id and not e.alternatives
                and any(e.waveform_id in m.entry.get("waveforms", []) for m in dn[1])):
            dn = self._only(dn, {e.waveform_id})
        elif self._searched(e):
            dn = self._only(dn, set(e.waveforms))
        return dn

    def _attempt_state(self, e: Entry) -> tuple:
        """What an attempt's first ladder depends on besides the recording: the entry's state and level, its windows."""
        return (e.state, e.stage, e.level, e.waveform_id, tuple(getattr(e, "alternatives", None) or ()), len(e.attempts),
                tuple((round(v.w0, 9), round(v.w1, 9), id(v.base), id(own), tuple(ids)) for v, _, own, ids in self._windows(e)))

    def _attempt_group(self, eids: list[str]) -> list[str]:
        """Phase 8P: the attempts of one step together. The first window's ladder of every entry runs in lockstep with the
        others' (pipeline.grouped.run_ladders: one run_stages_many call per waveform and round, cuts of a recording in one
        extract_many on the device engine); then each entry's attempt finishes on its own result, in queue order, as it
        would alone (identity links, the entry's other windows, back-off, park, merge). An entry whose state or windows an
        earlier entry's finish changed (a merge, an absorbed fragment) is attempted again alone, and one that is no longer
        due is skipped, so the outcome is the one the attempts give one after the other. Returns the entries attempted."""
        calls, pre = [], {}
        for eid in eids:
            e = self.ledger.entries.get(eid)
            if e is None or e.state != "pending" or eid not in self._s1:
                continue
            with self._at(self._attempt_due(e)):
                wins = self._windows(e)
                if not wins:
                    continue
                t, sdw, band = self._s1[eid]
                dn = self._ladder_dn(e, t, sdw, band)
                calls.append((t, sdw, dn[0], dn[1], wins[0][0], self.cfg.max_protocols, None, dn.alternatives))
                pre[eid] = [self._attempt_state(e), dn, None, 0.0]
        t0 = time.perf_counter()
        res = cascade.apply_ladders(calls) if calls else []
        share = (time.perf_counter() - t0) / max(len(calls), 1)
        for eid, r in zip(list(pre), res):
            pre[eid][2], pre[eid][3] = r, share
        done = []
        for eid in eids:
            if not self._valid(("attempt", eid)):
                continue                                 # merged, settled or no longer due: as one after the other
            e = self.ledger.entries[eid]
            p = pre.get(eid)
            with self._at(self._attempt_due(e)):
                same = p is not None and p[2] is not None and self._attempt_state(e) == p[0]
            if same:
                self._attempt(eid, first=(p[1], p[2], p[3]))
            else:
                self.stats["grouped_redone"] += 1 if p is not None else 0
                self._attempt(eid)
            done.append(eid)
        return done

    def _attempt(self, eid: str, first: tuple | None = None) -> None:
        e = self.ledger.entries.get(eid)
        if e is not None and e.state == "pending" and eid in self._s1:
            with self._at(self._attempt_due(e)):
                self._try(eid, first)

    def _try(self, eid: str, first: tuple | None = None) -> None:
        """One attempt of a pending entry: the ladder on each window of its next attempt (_windows), the best result
        applied. `first` (phase 8P, _attempt_group): (decision, (best, Classification), seconds) of the first window's
        ladder, run ahead with the other entries of the step."""
        led = self.ledger
        e = led.entries.get(eid)
        if e is None or e.state != "pending":
            return
        t, sdw, band = self._s1[eid]
        wins = self._windows(e)
        k = len(e.attempts)
        best_cl, best_win, secs = None, None, 0.0
        for n_win, (view, win_s, own, ids) in enumerate(wins):
            t0 = time.perf_counter()
            if n_win == 0 and first is not None:
                dn, (best, cl), ahead = first
                t0 -= ahead                               # its share of the grouped ladders' time
            else:
                dn = self._ladder_dn(e, t, sdw, band)
                best, cl = cascade.apply_ladder(t, sdw, dn[0], dn[1], view, self.cfg.max_protocols, None, dn.alternatives)
            if self.cfg.identity_links and cl.level < Level.CONFIRMED:
                cl = self._linked(e, t, sdw, dn, view, cl) or cl
            self._learn_identities(e, cl)
            dt = time.perf_counter() - t0
            secs += dt
            for w, lv in cl.attempts:
                ws = sum(r.seconds for r in cl.verify if r.waveform_id == w) + sum(r.seconds for r in cl.demod if r.waveform_id == w)
                self.cost.learn_attempt(w, ws, win_s, lv >= Level.VERIFIED)
            if best_cl is None or (int(cl.level), cl.confidence) > (int(best_cl.level), best_cl.confidence):
                best_cl, best_win = cl, (view, win_s, own, ids)
            if cl.level == Level.CONFIRMED:
                break
        self.stats["attempts"] += 1
        self.seconds["children" if e.kind == "child" else "stage23"] += secs
        if e.kind == "child":
            self._child_work[e.parent] = self._child_work.get(e.parent, 0.0) + secs
        e.stage23_s += secs
        cl = best_cl
        if cl is None:                                   # nothing to present
            e.attempts.append({"t": round(self.now, 4), "window_s": 0.0, "level": "none", "seconds": 0.0, "why": "no IQ"})
            self._park(e, "no IQ for an attempt")
            return
        view, win_s, own, ids = best_win
        for v in cl.verify if self._evidence.get(eid) else ():
            self._ask_places(v.waveform_id, v, view, self._evidence[eid][-1].src_t0, e.look)
        if cl.level >= Level.VERIFIED:
            self._in_its_box(e, cl)
        if cl.level >= Level.VERIFIED and self._evidence.get(eid):
            self._own_result(cl, view, self._evidence[eid][-1].src_t0, e.look)      # phase 17A: not the receiver's image of another emission
        if cl.level >= Level.VERIFIED:
            self._won_view[eid] = view                   # the signal it verified on: its coexisting waveforms are probed there first
        e.attempts.append({"t": round(self.now, 4), "window_s": round(win_s, 4), "level": cl.level.name.lower(), "seconds": round(secs, 3),
                           "waveforms": ";".join(f"{w}:{lv.name.lower()}" for w, lv in cl.attempts), "why": (cl.evidence or "")[:160]})
        if cl.level >= Level.VERIFIED:
            self._verified(e, cl, own if cl.level == Level.CONFIRMED else None)
            if cl.level == Level.CONFIRMED:
                self._tight_own(own, cl, view)
            return
        # nothing verified: back off while the next window shows clearly more signal, then park
        if k + 1 < self.cfg.max_attempts and self._more_signal(e, win_s):
            self._next_ok[eid] = self.now + self.cfg.backoff_s * 2 ** k
            return
        self._park(e, "attempts failed: " + (e.attempts[-1].get("waveforms") or "nothing tried"))

    def _in_its_box(self, e: Entry, cl) -> None:
        """An attempt's result without what it found outside the entry's boxes (phase 19L). A verifier without channels of its own (uplinks, narrow channels) reads
        a band wider than the box, and what it finds beside it says nothing of the box: a 57 MHz box was called an NR uplink for seven resource blocks 11 MHz below it. As in file
        mode (attribution) the bound is that of the events in the box, with the whole search paid for. A cell's block may lie beside a piece of its carrier: not asked."""
        from .attribution import freq_overlaps, restrict_demod, restrict_verify
        from .confidence import ladder
        w = cl.waveform_id
        ver = registry.verifier(w)
        if ver is None or _channelized(ver) or w in CARRIER_MAX_HZ or getattr(ver, "evidence_form", "") != "events":
            return
        inside = lambda x: any(freq_overlaps(x.f_lo, x.f_hi, fp.f_lo, fp.f_hi, IN_BOX_MIN) for fp in e.footprints)                  # noqa: E731
        i = next((i for i in reversed(range(len(cl.verify))) if cl.verify[i].waveform_id == w and cl.verify[i].events), None)
        j = next((j for j in reversed(range(len(cl.demod))) if cl.demod[j].waveform_id == w and cl.demod[j].events), None)
        v, d = cl.verify[i] if i is not None else None, cl.demod[j] if j is not None else None
        if all(inside(x) for r in (v, d) if r is not None for x in r.events):
            return
        v2 = restrict_verify(v, [x for x in v.events if inside(x)], "in the box") if v is not None else None
        d2 = restrict_demod(d, [x for x in d.events if inside(x)], "in the box") if d is not None else None
        level, conf, why = ladder(0.0, v2, d2)
        if v2 is not None:
            cl.verify[i] = v2
        if d2 is not None:
            cl.demod[j] = d2
        if level >= cl.level:
            return
        cl.level, cl.confidence, cl.evidence, cl.integrity_bits = level, conf, why, float(d2.integrity_bits) if d2 is not None and d2.ok else 0.0
        if level < Level.VERIFIED:
            self.stats["found_beside_box"] += 1
            cl.level, cl.confidence, cl.evidence = Level.DETECTED, 0.0, f"{w} found beside the box, not in it"

    def _more_signal(self, e: Entry, last_window_s: float) -> bool:
        ev = self._seen_of(e.eid)
        if ev and ev[-1].kind == "snippet":
            return len([x for x in ev if x.kind == "snippet"]) > (len(e.attempts)) * self.cfg.max_snippets_per_attempt
        if not ev:
            return False
        nxt = self._next_window(e)
        src = ev[-1].source
        return nxt >= 1.5 * last_window_s and src is not None and src.duration >= 1.2 * last_window_s

    # ------------------------------------------------------------------ identity-linked evidence (phase 6B hooks, live)
    def _learn_identities(self, e: Entry, cl) -> None:
        """Identities (a BR/EDR piconet's LAP, an LE link's access address and CRCInit) the confirmed results of an attempt
        name (Demodulator.confirmed_identities), with the entries that confirmed them. Kept in memory only: they are device
        and link identities, never written to the ledger or a report."""
        for d in cl.demod:
            dem = registry.demodulator(d.waveform_id)
            if not d.events or not getattr(dem, "identity_linked", False):
                continue
            for g, info in dem.confirmed_identities(d.events, d.search).items():
                self._known.setdefault(d.waveform_id, {}).setdefault(g, [info, set()])[1].add(e.eid)

    def _linked(self, e: Entry, t: Track, sdw: dict, dn, view, cl):
        """An attempt that verified nothing of an identity-linked waveform (BR/EDR, LE data: a lone packet on a new hop
        channel) while other entries have confirmed identities of that waveform: its events are re-scored against those
        identities (Verifier.bound_linked; with a verified figure, the demodulator on it and Demodulator.check_linked),
        as the file pipeline scores a box (pipeline.boxes._linked: the linked figure carries a factor 2 for the choice,
        the integrity bits one bit; an entry never vouches for itself). A waveform the ladder skipped on the stage-1 SNR
        is searched again without that gate first (`linked_ungated`; file mode's rule since phase 6G: in a busy band
        the floor beside a box is often another emitter, and Bluetooth packets well over the band's floor measured 0 dB);
        a result that verifies on its own events then stands as its own. Returns the upgraded Classification, or None."""
        from dataclasses import replace
        from ..core.types import Emission
        from ..stage2_verify.base import VERIFY_MAX_LOG10_PFA
        from .confidence import ladder
        best = None
        em = Emission(source=view, f_lo=t.f_lo, f_hi=t.f_hi, snr_db=None, track_id=t.tid)
        for w, _ in list(cl.attempts):
            ver, dem = registry.verifier(w), registry.demodulator(w)
            if ver is None or dem is None or not getattr(dem, "identity_linked", False):
                continue
            known = {g: x[0] for g, x in self._known.get(w, {}).items() if x[1] - {e.eid}}
            if not known:
                continue
            m = next((x for x in dn[1] if w in x.entry.get("waveforms", [])), None)
            v = next((x for x in cl.verify if x.waveform_id == w), None)
            d = None
            if v is not None and v.verified:
                continue                                 # its own result stands (the ladder read it)
            if (v is None or not v.attempted) and self.cfg.linked_ungated:
                t0 = time.perf_counter()
                try:
                    with blas_threads(1), stage_engine.stage_scope():
                        v = ver.verify(em)
                        d = dem.demod(em, v) if v.verified else None
                except Exception:  # noqa: BLE001
                    v = None
                self.stats["linked_searches"] += 1
                self.linked_s += time.perf_counter() - t0
                if v is not None and v.verified:          # verified on its own events
                    self.stats["linked_own"] += 1
                    level, conf, why = ladder(float(m.conf) if m is not None else 0.0, v, d)
                    if best is None or (int(level), conf) > (int(best[0]), best[1]):
                        best = (level, conf, why, w, v, d, m, "own")
                    continue
            if v is None or not v.events:
                continue
            ln = self._link_events(w, em, v, exclude=e.eid, conf=float(m.conf) if m is not None else 0.0)
            if ln is None:
                continue
            level, conf, why, v2, d2 = ln
            if best is None or (int(level), conf) > (int(best[0]), best[1]):
                best = (level, conf, why, w, v2, d2, m, "linked")
        if best is None or (int(best[0]), best[1]) <= (int(cl.level), cl.confidence):
            return None
        level, conf, why, w, v2, d2, m, how = best
        cl.verify.append(v2)
        if d2 is not None:
            cl.demod.append(d2)
        cl.attempts.append((w, level))
        cl.level, cl.confidence, cl.waveform_id, cl.evidence = level, conf, w, why
        if m is not None:
            cl.label, cl.entry_id, cl.variant = m.label, m.entry.get("id", ""), (d2.variant if (how == "own" and d2 is not None and d2.ok and d2.variant) else "")
        cl.alternatives, cl.resolved_by = [], (f"identity-linked:{w}" if how == "linked" else f"ungated:{w}")
        cl.verified_by = f"{w}: {(d2 if (d2 is not None and d2.ok) else v2).evidence}"
        if d2 is not None and d2.ok:
            cl.payload, cl.encryption, cl.integrity_bits = d2.payload, d2.encryption, d2.integrity_bits
        return cl

    def _link_bound(self, w: str, v, exclude: str = "") -> tuple | None:
        """(VerifyResult, known identities, their number): a result's events re-scored against the identities other entries
        than `exclude` confirmed (_linked), or None when none of its events carries one or the linked figure does not
        verify."""
        from dataclasses import replace
        from ..stage2_verify.base import VERIFY_MAX_LOG10_PFA
        ver, dem = registry.verifier(w), registry.demodulator(w)
        known = {g: x[0] for g, x in self._known.get(w, {}).items() if x[1] - {exclude}}
        if not known or ver is None or dem is None or not getattr(dem, "identity_linked", False):
            return None
        n_known = len(self._known[w])
        lv = [x for x in v.events if x.group in known]
        if not lv:
            return None
        p = ver.bound_linked(lv, v.search, known, n_known)
        p = None if p is None else min(0.0, p + math.log10(2.0))
        if p is None or p > VERIFY_MAX_LOG10_PFA:
            return None
        self.stats["linked_verified"] += 1
        return (replace(v, verified=True, log10_pfa=p, events=list(lv), handoff=dict(v.handoff),
                        evidence=f"identity-linked: {len(lv)} events of {n_known} known identities, log10 Pfa {p:.1f}"), known, n_known)

    def _link_decode(self, w: str, v2, d, known: dict, n_known: int, conf: float = 0.0) -> tuple:
        """(level, confidence, why, verify, demod) of a linked result with the demodulator's result on it (or None)."""
        from dataclasses import replace
        from .confidence import ladder
        d2 = None
        if d is not None and d.events:
            ld = [x for x in d.events if x.group in known]
            if ld:
                bits, ok, weak = registry.demodulator(w).check_linked(ld, d.search, known, n_known)
                bits = max(0.0, bits - 1.0) if ok else 0.0
                d2 = replace(d, ok=ok, weak=bool(weak), integrity_bits=float(bits), n_ok=len(ld), events=list(ld), fields={},
                             evidence=f"identity-linked: {len(ld)} checks of {n_known} known identities, {bits:.0f} integrity bits")
        level, conf, why = ladder(conf, v2, d2)
        self.stats["linked_confirmed"] += int(level == Level.CONFIRMED)
        return level, conf, why, v2, d2

    def _link_events(self, w: str, em, v, exclude: str = "", conf: float = 0.0) -> tuple | None:
        """_link_bound, the demodulator on it, _link_decode, for one emission."""
        b = self._link_bound(w, v, exclude)
        if b is None:
            return None
        t0 = time.perf_counter()
        try:
            with blas_threads(1), stage_engine.stage_scope():
                d = registry.demodulator(w).demod(em, b[0])
        except Exception:  # noqa: BLE001
            d = None
        self.linked_s += time.perf_counter() - t0
        return self._link_decode(w, b[0], d, b[1], b[2], conf)

    def _channel_of(self, cl) -> tuple | None:
        """(centre, width) of the channel a verified or confirmed result places the entry on, or None (box-rule waveforms)."""
        w = cl.waveform_id
        fc = None
        for v in cl.verify:
            if v.waveform_id == w and v.verified and "fc_hz" in v.handoff:
                fc = float(v.handoff["fc_hz"])
        for d in cl.demod:
            if d.waveform_id == w and d.ok and "fc_hz" in d.fields:
                fc = float(d.fields["fc_hz"])
        obj = registry.verifier(w) or registry.demodulator(w)
        if fc is None or obj is None:
            return None
        width = float(getattr(obj, "bandwidth_hz", 0.0) or 0.0)
        if not _channelized(obj) or width <= 0:
            return None                                  # the waveform has no channel of its own: keep the footprints
        return (fc, width)

    def _carrier_of(self, cl, e: Entry, ch) -> tuple | None:
        """(centre, occupied width) of a licensed carrier (ledger.CARRIER_MAX_HZ) the result verified, else None: an LTE
        cell whose MIB was read dl_bandwidth_rb x 180 kHz; otherwise the widest of the verifier's band, the band centred on
        the carrier that a detector box of the entry spans, and (LTE) the occupied block of the band around it
        (_occupied_width); at most the waveform's widest carrier."""
        w = cl.waveform_id
        cap = CARRIER_MAX_HZ.get(w)
        if cap is None or ch is None:
            return None
        fc, width = ch
        d = next((x for x in cl.demod if x.waveform_id == w and x.ok), None)
        rb = (d.fields or {}).get("dl_bandwidth_rb") if (d is not None and w == "lte_downlink") else None
        if rb:
            return (fc, max(width, min(cap, float(rb) * 180e3)))
        span = [2.0 * min(fc - fp.f_lo, fp.f_hi - fc) for fp in e.footprints if fp.f_lo <= fc <= fp.f_hi]
        span.append(self._occupied_width(e, w, fc, cap))
        return (fc, max([width] + [min(cap, x) for x in span]))

    def _occupied_width(self, e: Entry, w: str, fc: float, cap: float) -> float:
        """The symmetric width around `fc` of the occupied block of the band that holds it, from the PSD of the newest
        detection's source over the last 50 ms (LTE carriers whose MIB was not read; the entry may have been born from a
        fragment, whose box says nothing of the carrier's width). 0 when it cannot be measured."""
        if w != "lte_downlink":
            return 0.0
        d = self._last_det.get(e.eid)
        if d is None or d.source is None or d.kind == "snippet":
            return 0.0
        from ..stage2_verify.waveforms.lte_downlink import occupied_block
        end = max(0.0, min(d.source.duration, self.now - d.src_t0, d.end - d.src_t0))
        try:
            blk = occupied_block(WindowSource(d.source, max(0.0, end - 0.05), end), fc, cap)
        except Exception:  # noqa: BLE001
            return 0.0
        return 0.0 if blk is None else 2.0 * min(fc - blk[0], blk[1] - fc)

    def _verified(self, e: Entry, cl, own: Detection | None, place: tuple | None = None) -> None:
        """A result at VERIFIED or better applied to its entry. `place`: (channel, carrier) when the search that found it knows
        them (LiveEmitters)."""
        led = self.ledger
        ch = self._channel_of(cl) if place is None else place[0]
        other = led.same_channel(cl.waveform_id, ch[0], exclude=e.eid) if ch is not None else None
        if other is None and ch is None:
            # a waveform without a channel of its own (box rule): the same waveform on the same footprint is the same entry
            other = next((x for x in led.entries.values() if x.eid != e.eid and x.waveform_id == cl.waveform_id and x.level >= Level.VERIFIED
                          and any(x.same_footprint(fp.f_lo, fp.f_hi, fp.bin_hz, led.tol) for fp in e.footprints)), None)
        if other is not None:
            if self._spot_origin.get(e.eid, ("",))[0] == other.eid:
                self.stats["spot_false_opens"] += 1           # opened by a spot check, and it was the same emitter
            # merge on verify: the same waveform on the same channel is the same entry, seen with another box
            for fp in e.footprints:
                other.add_footprint(fp.f_lo, fp.f_hi, fp.bin_hz, tol=led.tol)
            other.detections += e.detections
            other.stage23_s += e.stage23_s
            other.stage1_s += e.stage1_s
            if other.state == "pending":
                ev = self._evidence.setdefault(other.eid, deque())
                ev.extend(x for x in self._evidence.get(e.eid, []) if x not in ev)
                while len(ev) > self.cfg.max_evidence:
                    ev.popleft()
            if cl.level > other.level:
                if e.eid in self._won_view:
                    self._won_view[other.eid] = self._won_view[e.eid]
                self._apply_cl(other, cl, ch)
                other.carrier = (self._carrier_of(cl, other, ch) if place is None else place[1]) or other.carrier
                if other.level == Level.CONFIRMED and other.state == "pending":
                    self._settle(other, "confirmed (merged on verify)")
            self.stats["merged_on_verify"] += 1
            self._fold_members(e, other)
            self._forget(e.eid)
            led.remove(e.eid)
            self._absorb_fragments(other)
            self._take_parked(other)
            return
        self._apply_cl(e, cl, ch)
        e.carrier = (self._carrier_of(cl, e, ch) if place is None else place[1]) or e.carrier
        self._absorb_fragments(e)
        self._take_parked(e)
        self.stats["verified" if cl.level == Level.VERIFIED else "confirmed"] += 1
        if own is not None and cl.level == Level.CONFIRMED:
            self._label(own, DetectionLabel(own.det_id, e.label, "own_decode", "confirmed", 1.0, [e.eid], e.library_entry))
        if cl.level == Level.CONFIRMED:
            self._settle(e, "confirmed")
        elif waveform_ceiling(cl.waveform_id) <= Level.VERIFIED:
            self._settle(e, f"verified; {cl.waveform_id} cannot do better by design")
        elif e.stage == "swept":
            self._relabel_members(e)                     # verified by a channel search: the next one may confirm it (Intake)
        elif len(e.attempts) < self.cfg.max_attempts and self._more_signal(e, e.attempts[-1]["window_s"]):
            self._next_ok[e.eid] = self.now + self.cfg.backoff_s * 2 ** (len(e.attempts) - 1)
            self._relabel_members(e)
        else:
            self._settle(e, f"verified; not confirmed in {len(e.attempts)} attempts")

    def _absorb_fragments(self, c: Entry) -> None:
        """A verified licensed carrier (ledger.carrier_channel) takes in the unknown entries inside its band: pieces of
        it the detector drew before it was verified (pending or parked, `signal`, no live sub-channels, every footprint
        inside the band). Their boxes become its footprints and their detections its own. A verified shared channel
        (ledger.WAVEFORM_CLASS: Wi-Fi) takes in the unknown wide fragments inside it whose descriptor agrees with the
        waveform's class (Entry.class_fragment, class_disagreements)."""
        if carrier_channel(c):
            lo, hi = c.carrier[0] - 0.5 * c.carrier[1], c.carrier[0] + 0.5 * c.carrier[1]
            for o in self.ledger.overlap(lo, hi, ("pending", "parked")):
                if (o.eid != c.eid and o.kind == "detection" and o.stage_level < Level.CANDIDATE and not self._live_children(o)
                        and all(c.in_carrier(fp.f_lo, fp.f_hi, fp.bin_hz, self.ledger.tol) for fp in o.footprints)):
                    self._fold(o, c, "merged_into_carrier")
            return
        if c.waveform_id in WAVEFORM_CLASS and c.channel and c.level >= Level.VERIFIED:
            lo, hi = c.channel[0] - 0.5 * c.channel[1], c.channel[0] + 0.5 * c.channel[1]
            for o in self.ledger.overlap(lo, hi, ("pending", "parked")):
                if o.eid != c.eid and self._class_fragment_of(o, c):
                    self._fold(o, c, "merged_into_channel")

    def _guess_of(self, o: Entry, c: Entry) -> bool:
        """Is `o` a parked entry whose best guess, one name and no tie, is the record of the verified entry `c`?"""
        return (o.state == "parked" and o.kind == "detection" and not o.waveform_id and o.stage_level == Level.CANDIDATE and bool(c.library_entry) and o.stage_entry == c.library_entry
                and "|" not in o.stage_label and o.eid != c.eid and o.look == c.look and not self._live_children(o))

    def _take_parked(self, c: Entry) -> None:
        """An entry that verifies takes the boxes parked in its band at a best guess of its own record (phase 19M): the gate and the measured novelty test
        would have given them to it had it come first: each shape is a footprint of it, or lies in its channel or carrier, and of all entries there it is the one Ledger.novelty names
        for what was measured of them (none whose measurements contradict; of several waveforms on one channel the best known). On an emitter's band `_emit_resolve` asks, which knows how far the emitter reaches."""
        if c.level < Level.VERIFIED or c.eid not in self.ledger.entries:
            return
        tol, spans = self.ledger.tol, [(p[0] - 0.5 * p[1], p[0] + 0.5 * p[1]) for p in (c.channel, c.carrier) if p] + [(fp.f_lo, fp.f_hi) for fp in c.footprints]
        if not spans:
            return
        for o in self.ledger.overlap(min(x[0] for x in spans), max(x[1] for x in spans), ("parked",)):
            if not self._guess_of(o, c):
                continue
            if any(c.relation(fp.f_lo, fp.f_hi, fp.bin_hz, None, tol) not in ("footprint", "channel", "carrier")
                   or self.ledger.novelty(fp.f_lo, fp.f_hi, fp.bin_hz, o.params, ("settled", "pending"), exclude=(o.eid,)) is not c for fp in o.footprints):
                continue
            self._fold(o, c, "parked_taken")

    def _class_fragment_of(self, o: Entry, c: Entry) -> bool:
        """An unknown entry (below CANDIDATE, a detection, no live sub-channels, not waiting on an attempt) every box
        of which is a wide fragment of shared channel `c` and whose descriptor agrees with c's waveform class."""
        return (o.kind == "detection" and o.stage_level < Level.CANDIDATE and not self._live_children(o)
                and all(c.class_fragment(fp.f_lo, fp.f_hi, fp.bin_hz, self.ledger.tol) for fp in o.footprints)
                and not class_disagreements(o.params, c.waveform_id, min(fp.bw for fp in o.footprints), self.ledger.tol))

    def _live_children(self, e: Entry) -> bool:
        """A split parent whose sub-channels are still in the ledger (a parent whose children were all dropped is a box
        like any other)."""
        return bool(e.children) and any(x.parent == e.eid for x in self.ledger.entries.values())

    def _carrier_holding(self, e: Entry) -> Entry | None:
        """The verified licensed carrier whose band holds every box of an unknown entry (level below CANDIDATE, not a
        split parent), or None."""
        if e.stage_level >= Level.CANDIDATE or e.kind != "detection" or self._live_children(e):
            return None
        cars = [c for c in self.ledger.entries.values() if c.eid != e.eid and carrier_channel(c) and c.state in ("settled", "pending")
                and all(c.in_carrier(fp.f_lo, fp.f_hi, fp.bin_hz, self.ledger.tol) for fp in e.footprints)]
        return max(cars, key=lambda c: (not any(c.beside_carrier(fp.f_lo, fp.f_hi) for fp in e.footprints), int(c.level), c.detections), default=None)

    def _channel_holding(self, e: Entry) -> Entry | None:
        """The verified shared channel (WAVEFORM_CLASS) of which an unknown entry is a wide fragment (_class_fragment_of),
        or None."""
        if e.stage_level >= Level.CANDIDATE or e.kind != "detection" or not self.ledger.tol.wide_fragment_hz:
            return None
        chs = [c for c in self.ledger.entries.values() if c.eid != e.eid and c.waveform_id in WAVEFORM_CLASS and c.channel
               and c.level >= Level.VERIFIED and c.state in ("settled", "pending") and self._class_fragment_of(e, c)]
        return max(chs, key=lambda c: (int(c.level), c.detections), default=None)

    def _maybe_child_check(self, d: Detection, e: Entry) -> None:
        """A split parent seen again (the detector keeps drawing the merged box, never its sub-channels): every
        child_check_every-th sighting queues a check of one of its settled children (in turn), so a newcomer on a
        sub-channel is found as a spot check finds one on an ordinary entry."""
        lab = e.children.get("labelled") if e.children else None
        if not lab or not self.cfg.child_check_every or d.source is None:
            return
        n = self._child_n.get(e.eid, 0) + 1
        self._child_n[e.eid] = n
        if n < self.cfg.child_check_every:
            return
        kids = list(dict.fromkeys(k["entry"] for k in lab if k.get("entry") in self.ledger.entries
                                  and self.ledger.entries[k["entry"]].state == "settled"))
        miss = [k for k in kids if self._child_miss.get(k)]
        if not kids:
            return
        self._child_n[e.eid] = 0
        if miss:                                         # a child that missed is checked again first
            cid = miss[0]
        else:
            i = self._child_rr.get(e.eid, 0)
            cid = kids[i % len(kids)]
            self._child_rr[e.eid] = i + 1
        self._child_checks.append((d, cid))

    def _child_check(self, d: Detection, cid: str) -> None:
        """The parent's detection cut to the child's channel is measured (stage 1: is the channel on at that moment?)
        and, when strong enough, the child's own verifier runs on a window ending there (_spot_verify, stage 2 only). A
        channel that is off or too weak tells nothing (a P25 voice channel is idle between calls). Found: nothing to do.
        Missed spot_confirm times in a row: the child is re-opened (pending, measured on that cut) for the full ladder."""
        c = self.ledger.entries.get(cid)
        if c is None or c.state != "settled":
            return
        self.stats["child_checks"] += 1
        lo, hi = (c.channel[0] - 0.5 * c.channel[1], c.channel[0] + 0.5 * c.channel[1]) if c.channel else (c.f_lo, c.f_hi)
        dc = Detection(lo, hi, d.t0, d.dur, d.source, d.src_t0, d.kind, d.frame, min(d.bin_hz, hi - lo), d.row_s, d.frame_s, d.look,
                       d.rate, d.fc_cap, d.data_path, d.dtype, parent=c.parent, det_id=d.det_id, meta=dict(d.meta))
        t, sdw, dn, dts, band = self._measure([dc])
        self.seconds["child_checks"] += dts
        p = params_from_sdw(sdw, t.f_lo, t.f_hi, t.temporal)
        state, why = self._spot_verify(c, dc, p, bucket="child_checks")
        if state != "missed":
            self._child_miss.pop(cid, None)
            self.stats["child_check_ok" if state == "verified" else "child_check_weak"] += 1
            return
        self.stats["child_check_misses"] += 1
        n = self._child_miss.get(cid, 0) + 1
        if n < self.cfg.spot_confirm:
            self._child_miss[cid] = n
            par = self.ledger.entries.get(c.parent)
            if par is not None:
                self._child_n[par.eid] = max(self.cfg.child_check_every - 1, 0)   # check it again at the parent's next sighting
            return
        self._child_miss.pop(cid, None)
        self.stats["child_reopened"] += 1
        c.state, c.stage, c.note = "pending", "measured", f"re-opened: {why}"[:200]
        c.attempts = []
        self._evidence[cid] = deque([dc])
        self._last_det[cid] = dc
        self._s1[cid] = (t, sdw, band)
        self._set_stage1(c, t, dn, dc.rate or dc.source.rate)
        if not c.waveforms:
            self._drop_child(c, "re-opened: stage 1 only")

    def _reach(self, e: Entry, what: str) -> None:
        e.reached.setdefault(what, round(self.now, 4))

    def _apply_cl(self, e: Entry, cl, ch) -> None:
        self._reach(e, cl.level.name.lower())
        e.unguess()
        e.label, e.library_entry, e.waveform_id = cl.label, cl.entry_id, cl.waveform_id
        e.level, e.confidence = cl.level, cl.confidence
        e.averaged = cl.level == Level.VERIFIED and any(v.waveform_id == cl.waveform_id and (v.measurements or {}).get("averaged") for v in cl.verify)
        e.alternatives = [c.label for c in cl.alternatives] if cl.alternatives and "|" in cl.label else []
        e.resolved_by, e.verified_by = cl.resolved_by or "", (cl.verified_by or "")[:300]
        self._image_unasked(e, cl)
        e.integrity_bits = cl.integrity_bits
        e.payload, e.encryption = cl.payload.value, (cl.encryption or "")[:200]
        d = next((x for x in cl.demod if x.waveform_id == cl.waveform_id and x.ok), None)
        if d is not None:
            e.identity = keep_identity(d.fields)
        if ch is not None:
            e.channel = ch

    # ------------------------------------------------------------------ state changes
    def _settle(self, e: Entry, why: str) -> None:
        self._reach(e, "settled")
        e.state, e.note = "settled", why
        self._absorb_fragments(e)                        # pieces of a carrier that arrived while it waited to confirm
        self.stats["settled"] += 1
        self._done_pending(e)
        self._queue_siblings(e)
        if e.level == Level.CONFIRMED and self.cfg.identity_followups > 0 and self._missing_identity(e):
            self._follow_queue.setdefault(e.eid, self.now)

    def _queue_siblings(self, e: Entry) -> None:
        """The coexisting waveforms of this entry's record are due for a first probe (those not looked for yet)."""
        if self.cfg.siblings and e.kind != "sibling" and e.stage_level >= Level.CANDIDATE:
            for w in self._siblings_of(e):
                if w not in e.absent:
                    self._sib_queue.setdefault((e.eid, w), self.now)

    def _park(self, e: Entry, why: str) -> None:
        if e.kind == "child":
            self._drop_child(e, why)
            return
        car = self._carrier_holding(e)
        if car is not None:                              # an unknown piece of a verified licensed carrier is the carrier
            self._fold(e, car, "merged_into_carrier")
            return
        ch = self._channel_holding(e)
        if ch is not None:                               # an unknown wide piece of a verified Wi-Fi channel, of its class
            self._fold(e, ch, "merged_into_channel")
            return
        self._reach(e, "parked")
        e.state, e.note = "parked", why
        self.stats["parked"] += 1
        self._done_pending(e)
        if self.cfg.split_wide and e.eid not in self._split_done and self._splittable(e) and \
                (e.stage_level < Level.CANDIDATE or self._wide(e) or self.cfg.split_parked_candidates):
            self._split_queue.setdefault(e.eid, self.now)

    def _drop_child(self, e: Entry, why: str, stop: bool = True) -> None:
        """A sub-channel that verified nothing leaves the ledger (no comb of unknowns); its parent keeps the count. After
        child_stop_after children of one parent are dropped in a row (none verified in between), the parent's remaining
        pending children are dropped too: the likely channels are worked first, so the rest are the unlikely ones."""
        p = self.ledger.entries.get(e.parent)
        if p is not None:
            dropped = p.children.setdefault("dropped", [])
            if len(dropped) < 64:
                dropped.append({"fc_mhz": round(e.params.fc_hz / 1e6, 6), "bw_khz": round(e.params.bw_hz / 1e3, 2),
                                "stage1": e.label_text, "why": why[:120]})
        self.stats["children_dropped"] += 1
        self._relabel_members(e, dropped=True)
        self._forget(e.eid)
        self._child_rank.pop(e.eid, None)
        self.ledger.remove(e.eid)
        if p is None or not stop or not self.cfg.child_stop_after:
            return
        n = self._child_drops.get(p.eid, 0) + 1
        self._child_drops[p.eid] = n
        if n >= self.cfg.child_stop_after:
            rest = [x for x in self.ledger.entries.values() if x.kind == "child" and x.parent == p.eid and x.state == "pending"]
            for x in rest:
                self.stats["children_stopped"] += 1
                self._drop_child(x, f"stopped: {n} of its parent's children dropped in a row", stop=False)

    def _done_pending(self, e: Entry) -> None:
        self._copy_guess(e)
        self._guess_ask(e)
        self._evidence.pop(e.eid, None)
        self._s1.pop(e.eid, None)
        self._next_ok.pop(e.eid, None)
        self._relabel_members(e)
        if e.kind == "child" and e.level >= Level.VERIFIED:
            self._child_drops.pop(e.parent, None)        # a child verified: the parent's run of drops starts again
        if e.kind == "child" and e.parent in self.ledger.entries and e.level >= Level.VERIFIED:
            p = self.ledger.entries[e.parent]
            lab = p.children.setdefault("labelled", [])
            lab.append({"entry": e.eid, "fc_mhz": round(e.fc / 1e6, 6), "label": e.label_text, "level": e.level.name.lower()})
        if self.cfg.keep_labels and e.state != "pending":
            self._members.pop(e.eid, None)

    def _relabel_members(self, e: Entry, dropped: bool = False) -> None:
        if not self.cfg.keep_labels:
            return
        text = "signal" if dropped or e.level < Level.CANDIDATE else ("~" + e.label)
        for i in self._members.get(e.eid, []):
            lab = self.labels.get(i)
            if lab is None or lab.status == "own_decode":
                continue
            lab.label, lab.entry_level = text, ("detected" if dropped else e.level.name.lower())
            lab.confidence = 0.0 if dropped else min(e.confidence, CANDIDATE_CONF_CAP)
            lab.explained_by, lab.library_entry = ([] if dropped else [e.eid]), e.library_entry
            lab.status = "dropped" if dropped else ("explained" if e.state != "pending" else "pending")

    def _fold_members(self, e: Entry, into: Entry, text: tuple | None = None) -> None:
        if not self.cfg.keep_labels:
            return
        for i in self._members.pop(e.eid, []):
            lab = self.labels.get(i)
            if lab is not None and lab.status != "own_decode":
                lab.label = "~" + into.label if into.level >= Level.CANDIDATE else "signal"
                lab.entry_level, lab.confidence, lab.explained_by = into.level.name.lower(), min(into.confidence, CANDIDATE_CONF_CAP), [into.eid]
                lab.library_entry, lab.status = into.library_entry, ("explained" if into.state != "pending" else "pending")
                if text is not None:
                    lab.label, lab.entry_level = "~" + text[0], text[1].name.lower()
            if into.state == "pending":
                self._members.setdefault(into.eid, []).append(i)
            elif into.eid in self._asks:
                self._asks[into.eid].ids.append(i)

    def _fold(self, e: Entry, into: Entry, stat: str, footprints: bool = True, text: tuple | None = None) -> None:
        """A pending entry the novelty test explains: its boxes become footprints of the entry that explains it (not a merged box
        over several emitters: `footprints` False; `text`: the label and level such a box's detections take)."""
        for fp in e.footprints if footprints else ():
            into.add_footprint(fp.f_lo, fp.f_hi, fp.bin_hz, tol=self.ledger.tol)
        into.detections += e.detections
        into.frames += e.frames
        into.last_seen = max(into.last_seen, e.last_seen)
        into.stage1_s += e.stage1_s
        if into.state == "pending":
            ev = self._evidence.setdefault(into.eid, deque())
            for x in self._evidence.get(e.eid, []):
                ev.append(x)
            while len(ev) > self.cfg.max_evidence:
                ev.popleft()
        self.stats[stat] += 1
        self._fold_members(e, into, text)
        self._guess_fold(e, into, text)
        self._forget(e.eid)
        self.ledger.remove(e.eid)

    def _forget(self, eid: str) -> None:
        for d in (self._evidence, self._s1, self._next_ok, self._frame0, self._last_frame, self._explained_n, self._last_spot,
                  self._split_queue, self._members, self._last_det, self._spot_origin, self._follow_queue, self._pre, self._won_view,
                  self._keys, self._sight_of, self.unasked, self._stage_at):
            d.pop(eid, None)
        for k in [k for k in self._sib_queue if k[0] == eid]:
            del self._sib_queue[k]
        self._rechecks.pop(eid, None)
        self._guess_drop(eid)
        for d in (self._child_n, self._child_rr, self._child_miss):
            d.pop(eid, None)

    # ------------------------------------------------------------------ ageing: the cheap re-check
    def _recheck(self, eid: str, d: Detection) -> None:
        """A stale settled entry seen again: its own waveform's verifier on a short window around the detection.
        Verified as before: fresh again. Otherwise the entry is re-opened (pending, measured) for the full ladder."""
        e = self.ledger.entries.get(eid)
        if e is None:
            return
        self.stats["rechecks"] += 1
        t0 = time.perf_counter()
        ok = False
        ver = registry.verifier(e.waveform_id) if e.waveform_id else None
        if e.averaged:
            ok = True                                    # (as for the spot check)
        elif ver is not None and d.source is not None:
            L = max(self.cfg.first_window_s, 1.5 * _min_duration([e.waveform_id]))
            loc1 = min(d.source.duration, d.end - d.src_t0 + 0.5 * L)
            view = WindowSource(d.source, max(0.0, loc1 - L), loc1)
            from ..core.types import Emission
            em = Emission(source=view, f_lo=d.f_lo, f_hi=d.f_hi, snr_db=e.params.snr_db)
            try:
                with blas_threads(1), stage_engine.stage_scope():
                    v = ver.verify(em)
                ok = bool(v.verified)
            except Exception:  # noqa: BLE001
                ok = False
        elif e.level <= Level.CANDIDATE:
            ok = True                                    # nothing to re-check beyond the geometry
        dt = time.perf_counter() - t0
        self.seconds["recheck"] += dt
        e.stage23_s += dt
        e.stale = False
        if ok:
            e.note = (e.note + "; re-checked")[-200:]
            return
        self.stats["reopened"] += 1
        e.state, e.stage, e.note = "pending", "measured", "re-opened: stale and its signature not found again"
        e.attempts = []
        self._evidence[eid] = deque([d])
        t, sdw, dn, dts, band = self._measure([d])
        self.seconds["recheck"] += dts
        self._s1[eid] = (t, sdw, band)
        self._set_stage1(e, t, dn, d.rate or d.source.rate)
        if not e.waveforms:
            self._settle(e, "re-opened: stage 1 only")

    # ------------------------------------------------------------------ co-resident waveforms of a settled entry
    def _siblings_of(self, e: Entry) -> list[str]:
        """The waveforms the entry's library record marks as present together with its main one (`coexist:`, with a
        verifier or demodulator) that the stack at its spot does not hold yet: an FM station's HD Radio sidebands and
        the SAME bursts in its audio. Alternatives (P25 or DMR on one land-mobile channel) stay the ladder's business."""
        rec = self._records.get(e.stage_entry)
        co = list((rec or {}).get("coexist") or [])
        if e.waveform_id == "lte_downlink" and "nbiot" not in co and self._emitter_entry(e):
            co.append("nbiot")                           # an anchor in the guard band or beside the carrier (emitters.find_emitters looks there too)
        if not co:
            return []
        held = {x.waveform_id for x in self.ledger.overlap(e.f_lo, e.f_hi, ("settled", "parked", "pending"))
                if x.waveform_id and (x.eid == e.eid or x.parent == e.eid or (x.channel and e.channel and abs(x.channel[0] - e.channel[0]) < 1.0))}
        return [w for w in cascade.protocols_for_entry(rec["id"], {"waveforms": co}) if w not in held]

    def _retry_s(self, w: str, e: Entry | None = None) -> float | None:
        rec = self._records.get(e.stage_entry, {}) if e is not None else {}
        return self.cfg.rare_retry_s if w in (rec.get("coexist_rare") or []) else self.cfg.coexist_retry_s

    def _ladder_view(self, dn):
        """The stage-1 decision as the ladder of the live loop sees it: each record's `waveforms:` without its
        `coexist:` ones (those are probed after the entry settles, each into its own stack entry)."""
        from dataclasses import replace
        best, matches, why = dn
        if not any(m.entry.get("coexist") for m in matches):
            return dn
        cp = {}
        for m in matches:
            co = set(m.entry.get("coexist") or [])
            cp[id(m)] = replace(m, entry={**m.entry, "waveforms": [w for w in m.entry.get("waveforms", []) if w not in co]}) if co else m
        from ..stage1_lut.band_score import Decision
        return Decision(cp[id(best)] if best is not None else None, [cp[id(m)] for m in matches], why,
                        [cp.get(id(m), m) for m in dn.alternatives])

    def _only(self, dn, ws: set):
        """The stage-1 decision with every record's `waveforms:` cut to `ws` (or to nothing): an entry that verified `w` and
        waits for more signal to confirm it does not try the other waveforms again (on 700 MHz an LTE carrier verified
        at attempt 0 tried NR at 7-27 s of work per second of signal on every later attempt)."""
        from dataclasses import replace
        best, matches, why = dn
        cp = {id(m): replace(m, entry={**m.entry, "waveforms": [x for x in m.entry.get("waveforms", []) if x in ws]}) for m in matches}
        from ..stage1_lut.band_score import Decision
        return Decision(cp[id(best)] if best is not None else None, [cp[id(m)] for m in matches], why,
                        [cp.get(id(m), m) for m in dn.alternatives])

    def _due_siblings(self, e: Entry) -> None:
        """An absent co-resident waveform on a slow schedule (rare events: SAME is on air only during an alert)."""
        if not self.cfg.siblings or e.state != "settled" or not e.absent:
            return
        for w, a in e.absent.items():
            r = self._retry_s(w, e)
            if r is not None and (e.eid, w) not in self._sib_queue and self.now - float(a.get("t", 0.0)) >= r:
                self._sib_queue[(e.eid, w)] = self.now

    def _iq_gone(self, view, d: Detection) -> bool:
        """A remembered window of a recording is past the IQ horizon (or of another source than the newest detection)."""
        if not isinstance(view, WindowSource) or view.base is not d.source:
            return True
        return d.src_t0 + view.w0 < self._held_from()

    def _sib_window(self, e: Entry | None, w: str) -> float:
        n = int((e.absent.get(w, {}) if e else {}).get("n", 0))
        if e is not None and not n:                                        # found before at VERIFIED: a longer window next
            sib = next((x for x in self.ledger.entries.values() if x.kind == "sibling" and x.parent == e.eid and x.waveform_id == w), None)
            n = len(sib.attempts) if sib is not None else 0
        base = max(self.cfg.first_window_s, 1.5 * _min_duration([w]))
        if e is not None and self._emitter_entry(e):         # found on a short window: its co-resident waveforms get a tenth of a second at once
            base = max(base, 0.1)
        return min(self.cfg.max_window_s, base * self.cfg.window_growth ** min(n, self.cfg.max_attempts - 1))

    def _sib_ready(self, e: Entry, w: str) -> bool:
        d = self._last_det.get(e.eid)
        if d is None or d.source is None:
            return False
        h = self.cfg.iq_horizon_s
        if d.end < self._held_from():
            return False
        if d.kind == "snippet":
            return True
        avail = min(d.source.duration, self.now - d.src_t0, h if h is not None else math.inf)
        return avail >= self._sib_window(e, w) - 1e-9 or avail >= d.source.duration - 1e-9

    def _sibling(self, *keys) -> None:
        """Try one co-resident waveform on the channels of settled entries ([(entry, waveform)], one waveform, one batched
        call): its own stack entry when it verifies or confirms, "tried, absent" (with back-off for more signal, then the slow
        schedule) when it does not."""
        from .grouped import run_stages_many
        jobs, due = [], []
        for eid, w in keys:
            t = self._sib_due(eid, w)
            with self._at(t):
                j = self._sib_job(eid, w)
            if j is not None:
                jobs.append(j)
                due.append(t)
        if not jobs:
            return
        t0 = time.perf_counter()
        w = keys[0][1]
        res = [cascade.run_stages(w, *jobs[0][4:])] if len(jobs) == 1 else run_stages_many(w, [j[4] for j in jobs], [j[5] for j in jobs])
        dt = time.perf_counter() - t0
        self.seconds["siblings"] += dt
        for (eid, e, L, view, _, _), (v, dd), t in zip(jobs, res, due):
            if eid in self.ledger.entries:
                with self._at(t):
                    self._sib_done(eid, w, e, L, view, v, dd, dt / len(jobs))

    def _sib_job(self, eid: str, w: str) -> tuple | None:
        """(entry id, entry, window, source view, emission, candidate) of one probe, or None (its signal is gone)."""
        from ..core.types import Candidate, Emission
        self._sib_queue.pop((eid, w), None)
        e = self.ledger.entries.get(eid)
        d = self._last_det.get(eid)
        if e is None or d is None or d.source is None:
            return None
        L = self._sib_window(e, w)
        won = self._won_view.get(eid)
        first = w not in e.absent and not any(x.kind == "sibling" and x.parent == eid and x.waveform_id == w for x in self.ledger.entries.values())
        if won is not None and not self._iq_gone(won, d):
            L = max(L, won.duration)
        if d.kind == "snippet":
            view = WindowSource(d.source, 0.0, d.source.duration)
        elif first and won is not None and not self._iq_gone(won, d) and won.duration >= min(self._sib_window(e, w), d.source.duration) - 1e-9:
            view = won                                   # the first probe: the window the carrier itself verified (or confirmed) on
        else:
            end = max(0.0, min(d.source.duration, self.now - d.src_t0, d.end - d.src_t0 + 0.5 * L))
            start = max(0.0, end - L)
            start = max(start, self._held_from() - d.src_t0)
            view = WindowSource(d.source, start, end)
        lo, hi = (e.channel[0] - 0.5 * e.channel[1], e.channel[0] + 0.5 * e.channel[1]) if e.channel else (e.f_lo, e.f_hi)
        if w == "nbiot" and e.carrier:                   # the carrier and its surroundings: the anchor may sit outside it
            lo, hi = min(e.carrier[0] - 0.5 * e.carrier[1], e.fc - 5e6), max(e.carrier[0] + 0.5 * e.carrier[1], e.fc + 5e6)
        em = Emission(source=view, f_lo=lo, f_hi=hi, snr_db=e.params.snr_db, track_id=None)
        return eid, e, L, view, em, Candidate(e.stage_entry, e.stage_label, min(e.confidence, 0.95), waveforms=[w])

    def _sib_done(self, eid: str, w: str, e: Entry, L: float, view, v, dd, dt: float) -> None:
        """The result of one probe, applied to the entry's stack. On an emitter's channel (LiveEmitters) the search over the
        band's channels of that waveform is paid for."""
        from .confidence import ladder
        self.stats["siblings_tried"] += 1
        if w in BAND and self._emitter_entry(e):         # (HD Radio and NB-IoT: what emitters.find_emitters pays for)
            v, dd = paid(v, dd, sum(x.waveform_id == e.waveform_id and x.level >= Level.VERIFIED and x.look == e.look for x in self.ledger.entries.values()))
        level, conf, why = ladder(0.0, v, dd)
        if (v is not None and v.attempted) or (dd is not None and dd.attempted):       # a skip (no channel of it here) teaches nothing
            self.cost.learn_attempt(w, dt, view.duration, level >= Level.VERIFIED)
            won, tried = self._sib_tries.get((e.waveform_id, w), (0, 0))
            self._sib_tries[(e.waveform_id, w)] = (won + (level >= Level.VERIFIED), tried + 1)
        a = e.absent.get(w, {})
        n = int(a.get("n", 0)) + 1
        if level >= Level.VERIFIED:
            e.absent.pop(w, None)
            sib = next((x for x in self.ledger.entries.values() if x.kind == "sibling" and x.parent == eid and x.waveform_id == w), None)
            rec = self._records.get(e.stage_entry, {})
            ch = None
            obj = registry.verifier(w) or registry.demodulator(w)
            fc = (v.handoff.get("fc_hz") if (v is not None and v.verified) else None) or ((dd.fields or {}).get("fc_hz") if dd is not None and dd.ok else None)
            if fc is not None and obj is not None and _channelized(obj) and getattr(obj, "bandwidth_hz", 0):
                ch = (float(fc), float(obj.bandwidth_hz))
            if w == "nbiot" and v is not None and v.verified and v.events:
                ch = (0.5 * (v.events[0].f_lo + v.events[0].f_hi), BAND[w])
            if sib is None:
                self.stats["siblings_found"] += 1
                sib = self.ledger.add(Entry(self.ledger.new_id(), [Footprint(fp.f_lo, fp.f_hi, fp.bin_hz, fp.n) for fp in e.footprints], Params(**vars(e.params)),
                                            state="settled", stage="measured", channel=ch or e.channel, label=f"{rec.get('label', e.stage_label.split('/')[0])}/{w}",
                                            library_entry=e.stage_entry, look=e.look, first_seen=self.now, last_seen=self.now, kind="sibling", parent=eid))
            if level > sib.level:
                sib.level, sib.confidence, sib.waveform_id = level, conf, w
                sib.verified_by = (f"{w}: {v.evidence}" if v is not None else f"{w}: {dd.evidence if dd else ''}")[:300]
                if dd is not None and dd.ok:
                    sib.identity, sib.payload, sib.encryption, sib.integrity_bits = keep_identity(dd.fields), dd.payload.value, (dd.encryption or "")[:200], dd.integrity_bits
                self._reach(sib, level.name.lower())
            sib.attempts.append({"t": round(self.now, 4), "window_s": round(view.duration, 4), "level": level.name.lower(), "seconds": round(dt, 3), "why": why[:160]})
            sib.stage23_s += dt
            sib.note = f"co-resident with {eid}: {why}"[:200]
            self._emit_widen(e, w)
            self._reach(sib, "settled")
            if level == Level.VERIFIED and waveform_ceiling(w) > Level.VERIFIED and len(sib.attempts) < self.cfg.max_attempts:
                e.absent.pop(w, None)
                self._sib_queue[(eid, w)] = self.now + self.cfg.backoff_s * 2 ** (len(sib.attempts) - 1)   # more signal may confirm it
            return
        e.absent[w] = {"t": round(self.now, 4), "n": n, "why": why[:120]}
        self.stats["siblings_absent"] += 1
        if n < self.cfg.max_attempts and L < self.cfg.max_window_s:
            self._sib_queue[(eid, w)] = self.now + self.cfg.backoff_s * 2 ** (n - 1)
        elif self._retry_s(w, e) is not None:
            self._sib_queue[(eid, w)] = self.now + float(self._retry_s(w, e))

    # ------------------------------------------------------------------ identity depth: follow-up decodes of a confirmed entry
    def _missing_identity(self, e: Entry) -> list[str]:
        """Identity fields (IDENTITY_FIELDS) the entry's demodulator can report that the entry has not got."""
        from .ledger import IDENTITY_FIELDS
        dem = registry.demodulator(e.waveform_id) if e.waveform_id else None
        return [f for f in getattr(dem, "open_fields", ()) if f in IDENTITY_FIELDS and f not in e.identity and f not in ("channel", "mode", "variant")]

    def _follow_window(self, e: Entry) -> float:
        won = [a.get("window_s") or 0.0 for a in e.attempts if a.get("level") == "confirmed"]
        n = len([a for a in e.attempts if a.get("followup")])
        return min(self.cfg.max_window_s, max(won[-1] if won else self.cfg.first_window_s, 0.05) * self.cfg.window_growth ** (n + 1))

    def _follow_ready(self, e: Entry) -> bool:
        d = self._last_det.get(e.eid)
        if d is None or d.source is None:
            return False
        h = self.cfg.iq_horizon_s
        if d.end < self._held_from():
            return False
        if d.kind == "snippet":
            return True
        avail = min(d.source.duration, self.now - d.src_t0, h if h is not None else math.inf)
        return avail >= self._follow_window(e) - 1e-9 or avail >= d.source.duration - 1e-9

    def _followup(self, eid: str) -> None:
        """One more decode of a confirmed entry on a longer window: identity fields it lacks (a P25 channel's WACN and
        system, an FM station's call sign) are added; the level and label do not change. At most identity_followups."""
        from ..core.types import Candidate, Emission
        self._follow_queue.pop(eid, None)
        e = self.ledger.entries.get(eid)
        d = self._last_det.get(eid)
        if e is None or d is None or d.source is None:
            return
        L = self._follow_window(e)
        if d.kind == "snippet":
            view = WindowSource(d.source, 0.0, d.source.duration)
        else:
            end = max(0.0, min(d.source.duration, self.now - d.src_t0))
            view = WindowSource(d.source, max(0.0, end - L), end)
        lo, hi = (e.channel[0] - 0.5 * e.channel[1], e.channel[0] + 0.5 * e.channel[1]) if e.channel else (d.f_lo, d.f_hi)
        t0 = time.perf_counter()
        v, dd = cascade.run_stages(e.waveform_id, Emission(source=view, f_lo=lo, f_hi=hi, snr_db=e.params.snr_db),
                                   Candidate(e.library_entry, e.label, min(e.confidence, 0.95), waveforms=[e.waveform_id]))
        dt = time.perf_counter() - t0
        self.seconds["followups"] += dt
        self.stats["followups"] += 1
        e.stage23_s += dt
        added = []
        if dd is not None and dd.ok:
            for k, val in keep_identity(dd.fields).items():
                if k not in e.identity:
                    e.identity[k] = val
                    added.append(k)
        self.stats["followup_fields"] += len(added)
        e.attempts.append({"t": round(self.now, 4), "window_s": round(view.duration, 4), "level": "confirmed" if (dd is not None and dd.ok) else "none",
                           "seconds": round(dt, 3), "followup": True, "added": added})
        n = len([a for a in e.attempts if a.get("followup")])
        if n < self.cfg.identity_followups and self._missing_identity(e):
            self._follow_queue[eid] = self.now + self.cfg.backoff_s * 2 ** n

    # ------------------------------------------------------------------ background splitting
    def _split(self, eid: str) -> None:
        self._split_queue.pop(eid, None)
        e = self.ledger.entries.get(eid)
        if e is None or self.splitter is None:
            return
        t0 = time.perf_counter()
        kids, summary = self.splitter(self, e)
        dt = time.perf_counter() - t0
        self.seconds["split"] += dt
        self._split_done[eid] = self.now
        self._child_work[eid] = 0.0
        self.stats["splits"] += 1
        s = e.children
        s["splits"] = s.get("splits", 0) + 1
        s["split_s"] = round(s.get("split_s", 0.0) + dt, 3)
        s["found"] = s.get("found", 0) + len(kids)
        s["method"] = summary.get("method", "")
        s["last"] = {k: v for k, v in summary.items() if k != "method"}
        if kids:
            self.stats["children"] += len(kids)
            self.submit(kids, self.now, count_frame=False)

    # ------------------------------------------------------------------ outputs
    def snapshot(self) -> dict:
        """The ledger (JSON form), the counters, the seconds spent per kind of work and the learned costs."""
        return {"now": round(self.now, 4), "ledger": self.ledger.to_json(), "stats": dict(self.stats),
                "seconds": {k: round(v, 3) for k, v in self.seconds.items()}, "overrun_s": round(self.overrun_s, 3),
                "guesses": self.guess_summary(), "credit_s": round(self.credit, 3), "backlog": self.backlog(), "intake": self.intake_summary(), "costs": self.cost.table()}

    def pop_labels(self) -> list[DetectionLabel]:
        out = [self.label_of(i) for i in self.labels]
        for x in (self.labels, self._boxes, self._named, self._contents, self._inside_of):
            x.clear()
        return out


def snippet_detection(iq, rate: float, fc: float, f_lo: float, f_hi: float, t0: float, frame: int = 0, look: str = "",
                      bin_hz: float = 0.0, row_s: float = 0.0, frame_s: float = 0.0, look_rate: float = 0.0, look_fc: float = 0.0) -> Detection:
    """One ARGUS-style detection: its own snippet (IQ at `rate` centred on `fc`, starting at stream time t0)."""
    src = SnippetSource(np.asarray(iq), rate, fc)
    return Detection(f_lo, f_hi, t0, src.duration, src, t0, "snippet", frame, bin_hz or (f_hi - f_lo) / 8, row_s, frame_s, look,
                     look_rate or rate, look_fc or fc)
