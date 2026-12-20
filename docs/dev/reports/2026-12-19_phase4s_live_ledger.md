# Phase 4S: the live operating mode (channel ledger, backlog with a budget, sub-channel splitting)

Worktree `/home/sat3737/Documents/NACW-LUT-phase4s-live`, branch `phase4s-live-ledger`, nine commits on `84a02a0` (seven of code, two of this report). Nothing was
pushed or installed. Nothing was written under `/srv/shared`. Nothing of mine is still running. All timings were taken on
NumPy (`NACW_BACKEND=numpy`) while four other agents shared the machine (load average about 20). They are noisy.

## What works on the real captures, and what does not

**Works.**

- **The 800 MHz acceptance case passes.** The merged 2.7 MHz LMR box at 852.3 MHz is parked as `signal` (nothing matches
  it, as in phase 2A). It is then split along the 12.5 kHz raster of `lmr_800_trunked`. In the live ledger this gives
  **twelve confirmed P25 channels, all NAC 137**. One of them is **the control channel at 851.3875 MHz**, confirmed with
  WACN BEE09 and system 13E. A 341.8 kHz box at 859.98 MHz splits into a **confirmed DMR repeater** (colour code 1). The
  file pipeline verifies nothing in this capture. The parent boxes keep their own label (`signal`, parked) and list
  their children; children that verify nothing are dropped. `nacw classify --split-wide` finds the same twelve P25
  channels and the DMR channel in file mode; the control channel carries the demodulator's variant "control channel".
- **Decode once, then free.** On every capture replayed three times as continuing time, the third loop is 100 %
  explained at submit and costs no stage-2 / 3 attempt (FM, LTE, LMR). The 100 MSps 2.4 GHz capture reaches 99.95 %
  with 12 attempts. The narrow 2.4 GHz capture levels off at 82 %: novel box shapes keep arriving (see the novelty test
  below).
- **The final ledger agrees with the pinned file rows** wherever the file pipeline verifies or confirms:
  - FM: 28 of 28 at the same level.
  - LTE 700: 7 of 7, PCI 208 and 319 confirmed.
  - 2.4 GHz narrow: 2 of 2.
  - 2.4 GHz full, 100 MSps: 6 of 6 BLE confirmed on channels 37, 38 and 39.
  - Differences: none lower and none missing.
  - The ledger holds one confirmed station the file rows do not: **KKMJ (PI 2BA9) at 95.5 MHz**, which is `signal` in
    the file rows (a 762 kHz merged box).
- **Retune: band A, then band B, then A again.**
  - Band B produces work: 77 new measurements and 99 attempts.
  - Returning to A opens no new entry and makes no stage-1 measurement.
  - The return still cost 26 attempts (5.6 s). These were the first visit's unfinished backlog, not new work: FM
    stations verified by their pilot, waiting for a longer window to confirm.
  - With the first band played to steady state (three loops), the same return costs nothing.
- **The owner's scenario, on synthetic signals with the real stages**, runs in 3 s in the fast suite and passes
  (`tests/test_live_scenario.py`):
  - a BLE advertiser is decoded once and never again;
  - an 802.15.4 network appearing later on the same spot gives exactly one new entry, confirmed, PAN 1A2B;
  - a retune to an FM station gives work (the station is confirmed);
  - returning to the first band gives no attempt, no entry and no measurement.

**Does not work, or not yet.**

- **The novelty test misses the 99 % self-match target.** A repeated detection of one emitter matches its own entry
  **75.8 %** of the time on the real captures (74.5 % for labelled tracks; 76.2 % when footprints are learnt as the
  live loop learns them).
  - **Cause:** the detector draws very different boxes for one emitter: fragments, merges, edge flicker. Every
    looser geometry rule I tried also absorbed other waveforms (table below).
  - **Consequence in the live loop:** a new box shape opens a new pending entry and costs one stage-1 measurement.
    Usually that entry is folded back in by the descriptor test or by merge-on-verify. In the narrow 2.4 GHz capture,
    about 180 such measurements per loop remain in the steady state.
- **The absorption target (0 on synthetic mixtures) is met on 2.4 GHz from 20 dB up, but not on narrowband LMR.**
  - 2.4 GHz: 0 at 20 and 30 dB; 1 of 1268 at 10 dB.
  - LMR: P25, DMR, NBFM and POCSAG on one 12.5 kHz channel cannot be told apart by the stage-1 descriptor of one
    20 ms detection at a 24 kHz detector resolution. They absorb each other: 30 of 213 detections at 20 dB, 8 of 210
    at 30 dB, all at 10 dB.
- **Real time on this CPU is not reached.** At 1× real time the FM band is still mostly pending after 15 s of stream
  (median time to a candidate label 8.1 s, to confirmation 15.7 s). Stage 1 (the per-track code on main) is the
  bottleneck. The tables below use 20× real time; the 100 MSps capture uses 100×.
- **Splitting on the busy 2.4 GHz band costs much and labels nothing** on main:
  - 82 parent boxes, 465 children, 314 dropped, none verified;
  - 61.7 s of work, half of the run's total work.
  - BR/EDR has no verifier on main (`bluetooth_classic` sits in the wave-2D branch), so hop channels cannot verify.
  - The one-signal guard did keep two 19 MHz and 8 MHz Wi-Fi-like boxes whole.
- **Co-resident waveforms (your design input) are built and tested with stub stages only.** They have not been run on
  FM with HD Radio or SAME: those waveform ids are not on this branch.

## The design in one page

- **Detection** (`pipeline/scheduler.py:Detection`) is one box in one frame. It carries:
  - absolute RF edges and the stream time (a looped or retuned replay keeps counting);
  - an IQSource and the stream time of its sample 0;
  - its kind: `recording` (the source holds more than the box) or `snippet` (ARGUS: only its own cut);
  - the detector geometry, the look (the tuned band), and a parent for sub-channels.
- **Entry** (`pipeline/ledger.py:Entry`). The ledger is keyed by absolute RF, so it survives retunes. An entry holds:
  - `footprints`: up to 16 box shapes it explains;
  - `channel`: (centre, width) placed by a verifier with a raster, set or fixed rule;
  - `params`: the parameter set;
  - the classification: label, library entry, waveform, level, confidence, alternatives of an open tie, resolved_by,
    verified_by, integrity bits, payload and encryption;
  - `identity`: an allowlist of network and station identities only (PCI, RDS PI and call sign, P25 NAC / WACN /
    system / site, DMR colour code, DECT RFPI, PAN ids). Device addresses, names and payload are never kept;
  - state (`pending` / `settled` / `parked`) and, while pending, stage (`unmeasured` / `measured`);
  - first and last seen, detections, frames, attempts (time, window, level, seconds, waveforms, why), stage-1 and
    stage-2/3 seconds, `reached` (the time each level was first reached), a stale flag;
  - parent and children summary for splitting, and `absent` (co-resident waveforms tried and not found).
- **Stacks.** Entries overlap freely. `stack(f)` returns every entry whose span holds f. The markdown and CSV tables
  group overlapping spans into spots.
- **Parameter set** (`Params`, from the stage-1 descriptor):
  - box centre and width;
  - power centroid and 99 % occupied bandwidth (only at SNR ≥ 6 dB);
  - SNR, coarse modulation class and its confidence;
  - deviation (FM / FSK only), the strongest symbol-rate line and its strength;
  - median burst length and duty, OFDM sub-carrier spacing, edge drop, temporal class.
- **Gate, cheapest first** (`submit`, no measurement ever):
  1. Same footprint as a settled or parked entry: the detection is explained. It is written `~label` with
     `explained_by` and `entry_level`, at confidence ≤ 0.95. Co-resident siblings are listed in `coresident`. Several
     different labels on one footprint are written `~A|B`.
  2. Same footprint as a pending entry: the detection joins it (one pending entry per channel and parameter set).
  3. Anything else opens a pending entry, `unmeasured`.
- **Intake.** The stage-1 measurement of an unmeasured entry is the live code path: `measure_track` on a `WindowSource`
  of at most 0.25 s of the entry's own detections, then `decide_v2`. The descriptor then goes through the **novelty
  test** (`Ledger.novelty`). The box must have the same footprint, or lie inside the entry's verified channel, and no
  descriptor field may contradict. If an entry explains it, that entry absorbs the box as a new footprint. Otherwise
  the box stays pending with its candidates and the waveforms the ladder would try.
- **Spot checks.** Every 50th explained detection of an entry is measured anyway. A new pending entry opens only when
  two consecutive spot checks of that entry find new parameters (`spot_confirm=2`).
- **Settled.**
  - CONFIRMED settles.
  - VERIFIED settles when the waveform's **declared ceiling** is VERIFIED. `ceiling` is a new optional attribute on
    the Verifier and Demodulator base classes; the default is CONFIRMED with a demodulator and VERIFIED with a
    verifier only. Otherwise VERIFIED settles when the attempts are spent.
  - CANDIDATE settles when nothing can be tried.
  - Parked means attempts failed, or no candidate: an unknown, or a candidate that never verified. It keeps its
    parameter set and explains later detections.
- **Merge on verify.** A pending entry that verifies the same waveform on the same channel as an existing entry folds
  into it. This is how FM station fragments become one entry per station.
- **Order formula** (expected channels labelled per second of work): `score = V × P / C`.
  - V = novelty × (0.5 + 0.5 × persistence).
    - novelty is 1 for a spot no settled entry labels, 0.5 for a second look;
    - persistence is the frames with a detection divided by the frames of the band since the entry was first seen,
      counted over at least 4 frames.
  - P = 1 − ∏(1 − p_w), with p_w = logistic((SNR − min_snr_w) / 3 dB) × (wins + 1) / (tries + 2) × 0.7^attempt.
  - C = Σ over waveforms of the learned seconds per second of signal × the next window. These are exponential
    averages of the times the scheduler measures, with a prior from the stage class's `cost`.
  - Stage-1 intake (with spot checks and stale re-checks) may claim `intake_share` = 50 % of the time spent; the share
    is kept over the whole run.
  - The backlog runs in three tiers by score: ordinary entries, then co-resident waveforms, then sub-channel children.
    Splitting runs only when nothing else is ready.
- **Budget.** `step(budget_s)` adds the budget to a credit. Unused budget carries over, up to 30 s. An item starts
  only when its expected cost fits the credit; an item larger than a full credit runs once the credit is full. The
  budget is checked between items. An overrun leaves a debt that later steps pay back. Deferred, overrun and dropped
  counts are reported (dropped: when the pending backlog exceeds 5000 entries).
- **More signal over time.**
  - Attempt k of a recording presents one contiguous window of max(20 ms, 1.5 × the verifiers' `min_duration_s`) ×
    4^k, capped at 1 s.
  - The window ends near the newest detection, never after the time reached, never across two sources, and never on
    IQ older than `iq_horizon_s` = 5 s (the receiver's ring buffer).
  - An entry waits until a window of that length exists.
  - On snippets, an attempt hands at most 2 retained snippets to the stages, each one alone. Snippets are never
    joined.
- **Back-off.** After a failed attempt, the next comes after 0.2 s × 2^k of stream time, and only while the next window
  shows clearly more signal (≥ 1.5×). After 3 attempts the entry is parked.
- **Ageing.** An entry unseen for 60 s is stale. The next sighting re-checks it with its own verifier only. If it
  verifies as before, it is fresh again; if not, it re-opens for the full ladder. Expiry is off by default.
- **Splitting rule** (`pipeline/subchannels.py`).
  - **Trigger:** no stage-1 candidate, parked after failed attempts, or wider than 4 × the widest channel of the
    records whose band holds it. Never a box narrower than twice the narrowest raster channel there (16 detector bins
    where no record has a raster).
  - **Method:** one spectrogram of the box, at a quarter of the narrowest raster channel. The time-averaged spectrum
    is smoothed to half a channel for the valley search, so an OFDM DC null is not a gap. Occupied runs are the floor
    + 6 dB, cut at valleys ≥ 6 dB.
    - Raster-guided: a channel-wide run becomes its raster channel. In a wider run only channels that stand ≥ 3 dB
      above both neighbours are kept.
    - Blind: runs no raster child explains.
    - A single run covering ≥ 70 % of the box is one signal and is not cut.
    - On and off times come from each child's own rows.
  - **Limits:** at most 24 children per split, and at most 20 s of stage 1 + 2 + 3 on one parent's children. A child
    that verifies nothing is dropped from the ledger and counted in the parent's `children` summary.
- **Co-resident waveforms (coordinator's input).**
  - When an entry settles at VERIFIED or above, each other waveform its library record lists (verifier or
    demodulator present, not already in the stack) is queued behind the ordinary backlog.
  - A waveform that verifies or confirms gets its own stack entry: kind `sibling`, parent the main entry, label
    `<record label>/<waveform id>`, its own channel and identity.
  - One that does not is tried up to 3 times with growing windows, then recorded in `absent` with its time and count.
    It is not retried on detections.
  - Rare-event waveforms are retried on a slow schedule: `sibling_retry_s`, default `{"eas_same_afsk": 600 s}`;
    `sibling_retry_default_s=None` means never.

## Memory bounds

- **Recordings.** Each pending entry keeps at most 64 detection references and no IQ.
- **Snippets.**
  - At most 8 snippets with their IQ per pending entry, and at most 256 MB over all entries; the oldest are evicted
    first, always keeping one per entry.
  - Snippets are never joined.
  - **What is not solved on snippets:** anything that needs more than one snippet coherently. That covers RDS over
    seconds, two BR/EDR packets of one LAP, and a 40 ms LTE MIB when a snippet holds one 21 ms frame. Snippets only
    give several independent chances. This waits on tasking the snipper (PLAN idea 6).
- **Per entry:** 16 footprints and one latest detection (for splits).
- **Per band:** a burst table of at most 6000 rows (the live stand-in for `measure_band`).
- **Queues:** the spot-check queue keeps at most 1000.
- **Labels:** the per-detection label dict grows with detections in replay. A live wrapper would call
  `keep_labels=False` / `pop_labels()`.

## Novelty test: parameter set, tolerances and the two rates

### Method

`tools/evaluate_live_novelty.py` measures every detection alone, through the live code path (what a spot check
measures).

- **Real data:** 11,965 detections on nine N320 stress captures (M12-S masks).
  - An emitter is a file-pipeline track.
  - The entry is seeded from the track's first band-defining region, with up to 0.25 s of same-box regions.
  - Labels come from `tests/data/real_regions_ladder.csv`.
- **Synthetic data:** groups of waveforms placed on one spot, at 10, 20 and 30 dB.
  - 2.4 GHz at 25 MSps: BLE, BR/EDR-like GFSK (h 0.32), 802.15.4 O-QPSK, Wi-Fi OFDM and 802.11b.
  - LMR at a 24.4 kHz detector bin: P25, DMR, NBFM and POCSAG.
  - Boxes come from a simple spectrogram detector at the resolution of a 1024-column detector.
- **Search:** a grid over the tolerances (`/tmp/claude-1072903897/s/319337503655/scratchpad/p4s/sweep.py`).

### Tolerances chosen (`Tolerances` defaults)

| field | rule | from the data |
|---|---|---|
| footprint | \|Δcentre\| ≤ max(2 bins, 25 % width), \|Δwidth\| ≤ max(3 bins, 35 % width) | 25 %/35 %: self 75.8 %, 2.4 GHz absorption 0. Width tolerance of 60 %: self 84.7 %, but 2 synthetic and 219 real 2.4 GHz absorptions. Width tolerance of 100 %: 88.9 %, with 103 + 142 synthetic |
| channel | a box inside the verified channel (± 1 bin) is that channel's | merges FM station fragments |
| fragment (box inside a footprint with edges that are no edges) | **off** | at a 3 dB edge threshold, self rose to 81.6 %, but 2.4 GHz synthetic absorptions went 0 → 8 and real ones 77 → 1522 |
| class | contradiction only between groups {fm, fsk, cw, am, psk} / ofdm / pulse / css / vsb, both conf ≥ 0.6, SNR ≥ 10 dB | separate single-carrier groups separated nothing and made an 802.15.4 frame measured "am" open a spurious entry |
| deviation | ratio > 1.25 (both fm/fsk, SNR ≥ 10 dB) | 1.45 let 16 of 80 BR/EDR bursts join a BLE entry at 10 dB; 1.25 lets 1 |
| symbol-rate line | both ≥ 15 dB and > 3 % apart | |
| burst length | ratio > 4, both duty ≤ 0.5 | 8: spot false alarms 5.9 → 4.8 %, but 2 synthetic absorptions |
| OBW | ratio > 2 (SNR ≥ 10 dB, not for channel members) | 3: 9 more LMR absorptions |
| OFDM spacing | > 5 % apart | |

### (a) Self-match (a repeated detection matches its own entry)

| set | rate |
|---|---|
| real, all 11,965 detections | **75.8 %** (online with footprint learning 76.2 %) |
| real, labelled tracks | 74.5 % (75.2 % online) |
| synthetic 2.4 GHz, main boxes (0.5–2× the entry width) | 30 dB 100 % (292/292), 20 dB 72.7 %, 10 dB 63.6 % |
| synthetic LMR | 100 % |

Per real capture (labelled tracks):

| capture | match |
|---|---|
| FM | 616/707 |
| LTE 700 | 45/77 |
| ISM 900 | 1798/1934 |
| 2.4 GHz narrow | 265/295 |
| 2.4 GHz full | 1073/1312 |
| cell 850 uplink | 552/763 |
| Wi-Fi 5 GHz | 17/17 |
| HDTV | 11/774 (one ATSC track whose regions are mostly absorbed fragments) |

- 99.8 % of the misses are geometry: a box much narrower, wider or shifted against the entry's footprint.
- Of the detections whose box does match, 5.9 % (real) and 18.6 % (synthetic) have a contradicting field. In order:
  burst, OBW, deviation, class.
- This is why a spot check needs two consecutive hits before it opens an entry.

### (b) Absorption (another waveform at the same spot is explained by an existing entry)

| set | absorbed |
|---|---|
| synthetic 2.4 GHz, 30 dB | **0 / 1540** |
| synthetic 2.4 GHz, 20 dB | **0 / 1376** |
| synthetic 2.4 GHz, 10 dB | 1 / 1268 (one BR/EDR burst into a BLE entry) |
| synthetic LMR, 30 dB | 8 / 210 |
| synthetic LMR, 20 dB | 30 / 213 |
| synthetic LMR, 10 dB | 915 / 915 |
| real 2.4 GHz full | 51 / 3541 (1.4 %) |
| real 2.4 GHz narrow | 5 / 79 |

- **LMR:** P25 and DMR measure the same deviation (2.45 kHz). Everything measures class "fm". No rate line is found in
  one 20 ms detection. At 10 dB the descriptor is unmeasured, which is neutral.
- **Real 2.4 GHz proxy.** Truth is the file pipeline's stage-1 labels, counting only pairs whose label sets share no
  record. Examples of absorptions:
  - a `~Bluetooth_BR_EDR` track at 2419.97 MHz absorbs a `~WiFi_2.4GHz/OFDM` track at 2419.81 MHz (both measured cw or
    unknown);
  - a `~Bluetooth_BR_EDR` track at 2414.00 MHz absorbs a `~Bluetooth_LE` track at 2413.96 MHz.
- **Elsewhere:** ISM 900 has 987/1590 between a spur-comb track and an ISM-device track at 904.04 / 904.08 MHz; both
  are unknown class and possibly the same emitter. Cell 850 uplink has 11/1588.

## Replay tables

- **Run:** `tools/evaluate_live_replay.py`, at 20× real time, 3 loops, splitting on.
- **Outputs:** `/tmp/claude-1072903897/s/319337503655/scratchpad/p4s/replay/<run>/summary.md`, plus `ledger.md`, `ledger.json` and
  `replay.json`.
- **File-mode figures:** from `/tmp/claude-1072903897/s/319337503655/scratchpad/p4s/file/all.json` (`run_capture --attempt-decode` on the
  same recordings).
- **Seconds** are wall clock under shared load.

| capture | detections / loop | explained at submit, loops 1/2/3 | attempts, loops 1/2/3 | stage 1 s live (file) | stage 2+3 s live (file) | file attempts | ledger vs file rows |
|---|---|---|---|---|---|---|---|
| FM 88-108 | 1804 | 16 / 60 / 100 % | 167 / 78 / 0 | 4.8 (66.1) | 11.5 (5.7) | 62 | 28 same + KKMJ |
| LTE 700 | 172 | 6 / 96 / 100 % | 16 / 48 / 0 | 17.8 (104.2) | 10.9 (57.9) | 34 | 7 same |
| 2.4 GHz narrow | 1926 | 48 / 82 / 82 % | 81 / 8 / 7 | 14.0 (456.0) | 5.0 (10.3) | 35 | 2 same |
| 2.4 GHz full, 100 MSps, at 100× | 1969 | 44 / 72 / 99.95 % | 292 / 162 / 12 | 17.0 (not run) | 36.7 | – | 6 same |
| LMR 800 (sweep) | 1042 | 85 / 100 / 100 % | 124 / 80 / 19 | 5.9 (87.4) | 1.2 + children 25.5 (1.5) | 1 | file: nothing; ledger: 12 P25 + 1 DMR |
| retune FM → LTE → FM (1 loop each) | 1804 / 172 / 1804 | 16 / 42 / 100 % | 167 / 99 / 26 | 5.2 / 2.1 / 0 | 6.3 / 7.7 / 5.6 | | 28 + 7 same |
| FM at 1× real time, 15 loops | 1804 | 1 → 10 % | 2–6 per loop | 10.1 total | 9.7 total | | 3 confirmed, 8 verified after 15 s |

### Time to first label per channel (stream seconds from first sighting)

| capture | candidate (median) | verified (median) | confirmed (median / max) |
|---|---|---|---|
| FM | 0.085 s | 0.17 s | 0.60 s |
| LTE | 0.25 s | 0.44 s | 0.84 / 0.97 s |
| LMR | 0.0 s | | 0.21 / 0.64 s (the children) |
| FM at 1× real time | 8.1 s | 8.2 s | 15.7 s |

### Backlog over time

- **FM:** the backlog peaks at 75 measured entries waiting for longer windows at the end of loop 1, and is 0 from
  loop 2.
- **LMR:** it peaks at 38, and is 0 from loop 2, frame 1.4 s.
- The per-frame tables are in each `summary.md`.

### Budget behaviour at 20×

| capture | deferred | overruns | debt |
|---|---|---|---|
| FM | 3 | 0 | |
| LTE | 10 | 5 | 4.9 s (LTE attempts are the largest items) |
| LMR | 60 | 7 | 5.1 s |

### Spot checks (every 50th explained detection)

| capture | checks | agreed | suspect | cost |
|---|---|---|---|---|
| FM | 41 | 40 | | 0.7 s |
| LMR | 48 | 47 | 1 | 3.0 s |
| 2.4 GHz narrow | 25 | 17 | 4 | 0.6 s |
| 2.4 GHz full | 46 | 35 | 7 | 3.2 s, 2 new entries |

On the real captures no spot check caught a confirmed new waveform. On synthetic data they catch the stub scenario's
new emitter (`test_spot_check_catches_a_new_emitter_on_the_same_footprint`).

### Where the replay re-uses a measurement live would make again

- Nothing is cached across loops. The recording's chunk-FFT cache is cleared at every play and loop.
- A looped capture presents the same IQ again, so loop 2 and 3 attempts see the same samples as loop 1.
- Stage-1 `iq_features` reads the recording file directly (recording path only).
- Stage-1 live costs far less than file mode for a different reason: it measures each new box over its own short
  window (≤ 0.25 s), where file mode measures each track over the whole recording. Its figures stay comparable after
  the GPU stage 1 merges, because they are kept separate from the stage-2/3 figures.

### Differences from the pinned rows

- None lower, none missing.
- **FM:** three tracks at 95.89–95.95 MHz first appeared to be held by a confirmed entry. That was a matching artefact
  of my comparison: the entry choice now prefers the channel that holds the track. After the fix, all 28 are "same".
- **KKMJ (PI 2BA9):** confirmed live from a 0.6 s window; the file rows leave its 762 kHz merged box as `signal`.

## Splitting results

| capture | parents split | children | dropped (verified nothing) | children labelled | cost |
|---|---|---|---|---|---|
| LMR 800 | 51 | 134 | 63 | **13 confirmed** (12 P25 NAC 137, incl. the control channel; 1 DMR CC 1) | 1.3 s split + 25.5 s children |
| 2.4 GHz full | 82 | 465 | 314 | 0 | 5.3 s + 56.4 s |
| 2.4 GHz narrow | 10 | 26 | 7 | 0 | 0.4 s + 0.9 s |
| FM | 9 | 13 | 1 | 0 | 0.1 s + 0.4 s |
| LTE 700 | 16 | 13 | 11 | 0 | 0.9 s + 5.3 s |

- **Wide signals are not combed** (synthetic tests).
  - A 20 MHz Wi-Fi OFDM burst gives no child.
  - A 9 MHz LTE-like OFDM carrier gives no child.
  - Three 4FSK carriers in a 1.5 MHz box give exactly three raster children.
  - Two PSK bursts off any raster give two blind children with the right on-times.
- **On real boxes:**
  - two 2.4 GHz boxes, 19 MHz and 8 MHz, were judged one signal and left whole;
  - the 4.3 MHz LTE box at 870.3 MHz gave 12 children, all dropped;
  - every parent keeps its own label.
- **File mode,** `nacw classify --split-wide` on the LMR capture:
  - 56 child rows added to `lut_regions.csv`: 13 confirmed, 23 candidate, 20 `signal`;
  - 100.8 s, against 90 s without splitting.

## Existing files I changed

| file | change | why |
|---|---|---|
| `nacw/cli.py` (+61 / −3) | `nacw classify --split-wide`, adding child rows to the CSV only, never to annotations, plus summary counts; new `nacw live` subcommand; one docstring line | the spec asks for both entry points |
| `nacw/stage2_verify/base.py` (+2 / −1) | `ceiling: Level \| None = None` on `Verifier`; `Level` import | the waveform declares its ceiling |
| `nacw/stage3_demod/base.py` (+2 / −1) | the same on `Demodulator` | as above |

Not touched:

- `cascade.py`, `capture.py`, the real-capture test files and every baseline. `apply_ladder` is called as is, with a
  `WindowSource` as its IQ source, so it needed no time-window parameter.
- The waveform YAMLs and stage files.

## New files

- `nacw/pipeline/ledger.py`
- `nacw/pipeline/scheduler.py`
- `nacw/pipeline/subchannels.py`
- `nacw/pipeline/replay.py`
- `tools/evaluate_live_replay.py`
- `tools/evaluate_live_novelty.py`
- the tests listed below
- `tests/data/live_replay_fm.json`
- this report

## Tests

New tests: 34.

| file | tests | covers |
|---|---|---|
| `test_live_ledger.py` | 10 | matching, stacks, novelty, fields, footprints, ageing / expiry, save / reload, labels, ceilings |
| `test_live_scheduler.py` | 18, stub stages | one entry per channel and parameter set; decode once; order (always-on and strong first, cheap verifier first); score terms; credit, deferral and overrun; back-off with growing windows, then park; more signal confirms; the ceiling rule; spot-check catch; merge on verify; retune; restart; unknown parked; snippets bounded and never joined; co-resident waveforms; co-resident waveforms behind ordinary work |
| `test_live_subchannels.py` | 4 | |
| `test_live_scenario.py` | 1 | real stages, synthetic signals, 3 s |
| `test_live_replay_real.py` | 1 | `data` + `slow`: FM replay pinned to its ledger. The pin was reproduced identically in two runs |

| run | commit | result |
|---|---|---|
| fast suite (`pytest -q`, `NACW_BACKEND=numpy NACW_TEST_GPU=0`) | `efe357e` | **915 passed**, 67 skipped (the GPU tests), 161 deselected. Main gives 882 + 33 of mine; the 34th is the data test |
| `pytest -m "slow or not slow" tests/test_negative_sets.py` | `7d87a97` | **168 passed**. The later commit touches only a tool |
| `pytest -m data tests/test_live_replay_real.py` | `efe357e` | 1 passed (19 s) |
| `test_real_captures` | | not run. I changed nothing on its path except the `ceiling` class attribute |

## Choices you might want otherwise

- **Detection labels.**
  - A detection explained by a CONFIRMED entry is written `~label` with confidence capped at 0.95, and
    `entry_level=confirmed`.
  - "Own decode", bare at 1.0, only when the confirming window was exactly that detection's own window.
  - Detections inside a longer confirming window stay `~label`. In practice only single-frame LTE confirmations can be
    own decodes.
- **The novelty tolerances favour no absorption over self-match.** One emitter's odd box shapes cost extra stage-1
  measurements rather than risk hiding a second waveform. Fragments of a footprint are only accepted inside a
  verified channel.
- **Spot checks:** every 50th explained detection, with two consecutive contradicting checks needed before a new
  entry opens.
- **Children:**
  - a sub-channel that only reaches CANDIDATE is dropped, not kept as an entry (no comb of unknowns);
  - a parked candidate box is also split. On 2.4 GHz this costs much and labels nothing (above). Restricting splits to
    no-candidate or very wide boxes is a one-line change.
- **Co-resident waveforms.**
  - They come from the record's whole `waveforms:` list. On LMR this means P25 channels probe DMR and the reverse:
    39 probes, 0.7 s.
  - A per-record marker of "co-resident" against "alternative" waveforms would avoid this. That is a library change I
    did not make.
  - The SAME re-try interval is 600 s.
- **Scheduler defaults:** 3 attempts, windows growing ×4 from max(20 ms, 1.5 × `min_duration_s`) up to 1 s, a 5 s IQ
  horizon, a 50 % intake share, 30 s maximum credit, 60 s to stale, expiry off.
- **The live stand-in for `measure_band`** (hop, ACK and BLE-triplet statistics) uses the coarse bursts of the
  measurements of the last few seconds in that band, not the whole capture.
- **Look-up records.** `_records` holds library records by id, plus records seen in decisions (for the stub
  libraries of the tests).

## Not finished

- The 99 % self-match target: missed, as described above.
- Zero absorption on narrowband LMR: missed, as described above.
- Real time on CPU: needs the GPU stage 1.
- **Snippet sources.** Bounded retention and per-snippet attempts are built and unit-tested. They are not exercised on
  ARGUS output.
- **Co-resident waveforms** are not exercised on FM with HD Radio or SAME (ids not on this branch).
- **The verifier hook (spec item F): design note only, not implemented.** The ledger entry already keeps the
  identities a demodulator reports (LTE PCI, P25 NAC / WACN, RDS PI). The idea:
  - a verifier could accept an optional `known: dict` through `Candidate.hints["ledger"]`, filled by the scheduler
    with the identities of the entries of the same waveform in the band;
  - LTE could then test only the known PSS root and SSS NID1;
  - BR/EDR could correlate only the known LAPs' sync words. That gives 2^24 fewer hypotheses, so the false-alarm bound
    drops by the same factor, and the work by more;
  - P25 could check NID with the known NAC;
  - the fallback is the full search when the known test fails.
  - Not built: it needs a verifier change, which is out of scope.
- **Identity depth.** An entry settles at its first confirmation, often on a short window. P25 voice channels then hold
  NAC only, and the control channel WACN and system (in the final run). Deeper identity from later, longer windows is
  not gathered.
- **Missing file-mode baselines.** The 100 MSps 2.4 GHz capture has no file-mode stage-1 / 2 / 3 timing (its pinned rows
  were used for the comparison). The ISM 900, ADS-B, HDTV, Wi-Fi 5 GHz and cell 850 captures were measured for the
  novelty study but not replayed.

## Where things are

- Scratch, all runs: `/tmp/claude-1072903897/s/319337503655/scratchpad/p4s/`
  - `replay/<run>/summary.md`
  - `nov3/` (novelty data and `eval_final2.json`)
  - `file/all.json` (file-mode baselines)
  - `classify_split/` (`nacw classify --split-wide` on LMR)
  - `DESIGN.md`
- Commits: d21b6a6, 26c1e1a, 2bcf0a6, c750bf8, 0c5e5fd, 7d87a97, efe357e, plus this report (a79f49e and its fix-up).
