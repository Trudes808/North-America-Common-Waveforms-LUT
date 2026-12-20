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

---

# Round 2 (after the merge into main): coexisting waveforms, the split rule, spot checks with the verifier, real FM stacks

- **Base and commits.** Main (`8936d84`, which holds the broadcast package) was merged into `phase4s-live-ledger`; the
  merge was a fast-forward. Then, in order:
  - `4d995c5` and `17ab473`: round-2 code;
  - `e3c1e58`: the FM pin counts the stations' own entries;
  - `8ff149c`: merge of main `2d164c9` (Wi-Fi, cellular);
  - `231914b`: cellular and Wi-Fi `coexist`;
  - `7642158`: re-pin of the 700 MHz rows;
  - `4319cc9`: entries take their channel from a verifier's own `centres()`;
  - `01831f1` and later: this report.
- **Hash correction.** My round-1 hand-back message named the last commit `ea3f7d1`. That hash does not exist; the
  last round-1 commit was `9c68e71`.
- **Conditions.** Nothing pushed, installed or written under `/srv/shared`; nothing of mine still running. NumPy
  throughout, with OpenBLAS limited to 4 threads for the ATSC runs. Machine shared, so timings are noisy.

## What changed in behaviour on the real captures

- **FM, sweep look 85.7–110.3 MHz** (the HD Radio recording of the broadcast report).
  - The ledger ends with **analog station and HD Radio sidebands as two entries on one channel**:
    - KUT 90.5: RDS PI 9995 confirmed, and HD Radio confirmed with call sign KUT;
    - KVLR 92.5: both confirmed, HD call sign KVLR;
    - KKMJ 95.5: both confirmed, HD universal short name KKMJ;
    - KLBJ 93.7 and 103.5: HD Radio verified only.
  - The ten analog-only stations hold `hd_radio_fm` as tried and absent, among them 98.1, which the broadcast test also
    finds analog-only.
  - SAME is absent everywhere (no alert in the recording) and is re-probed every 600 s.
  - The analog entries' levels and PI codes are unchanged.
  - This replay is pinned as a `data` test; two runs gave identical ledgers.
- **FM, OTA stress capture.** HD Radio is confirmed at 90.5 (KUT) and 95.5, and verified at 92.5, 93.7 and 103.5.
  The 28 pinned file rows are still all at the same level.
- **ATSC (K32OJ-D, sweep look 565–585 MHz).**
  - Confirmed on the first attempt: 37 ms window, 67,040 integrity bits.
  - Identity: TSID 1, virtual channels 32.1 / 32.2 / 32.3, all K32OJ-D.
  - Then free: loops 2 and 3 are 100 % explained with no attempt.
  - The detections come from the batch-b preprocessed folder (`lut_sweep_2026-11-10_b_preprocessed_m12s`). The batch-a
    folder holds no detections for this look.
- **LMR 800.**
  - P25 channels no longer probe DMR and the reverse (39 probes in round 1, 0 now).
  - Identity follow-ups gave the control channel at 851.3875 MHz its full system identity: NAC 137, WACN BEE09,
    system 13E, RFSS 1, site 7.
  - Still 13 confirmed sub-channels: 12 P25 and the DMR repeater.
- **2.4 GHz full (100 MSps).** The splitting work dropped from 66 s to 41 s and the backlog now finishes (item 2). The
  6 pinned BLE rows are still at the same level.
- **LTE 700 and 2.4 GHz narrow.** Unchanged: 7 of 7 and 2 of 2 file rows at the same level.
- **Spot checks with the verifier** opened no false entry on any real capture (item 3).
- **After main `2d164c9` (Wi-Fi, cellular):**
  - every LTE cell of the 700 MHz capture holds an LTE entry and an LTE-M entry, and the file pipeline labels LTE
    again (34 pinned rows of that capture re-pinned);
  - Wi-Fi channel 6 of the 2.4 GHz sweep look holds non-HT OFDM with HT, Wi-Fi Direct and AWDL entries of its own.
  - See the addendum.

## 1. Marking which waveforms coexist

- **New record fields** (`nacw/stage1_lut/waveforms/*.yaml`):
  - `coexist:` names the waveforms present **together with** the record's main waveform. They may also be in
    `waveforms:`, in which case the file pipeline tries them too;
  - `coexist_rare:` names those of them that are on air only now and then.

| record | `coexist` | `coexist_rare` |
|---|---|---|
| `fm_broadcast` | `[hd_radio_fm, eas_same_afsk]` | `[eas_same_afsk]` |
| `noaa_weather_radio` | `[eas_same_afsk]` | `[eas_same_afsk]` |
| `am_broadcast` | `[eas_same_afsk]` | `[eas_same_afsk]` |

  `bluetooth_le` is left alone. The Bluetooth package will want beacons and LE connections marked as coexisting there.
- **Loader** (`nacw/core/library.py`):
  - both keys join `LIBRARY_ONLY_KEYS`, so they are dropped from the band-plan view, like `waveforms`;
  - `check_coexist` runs for every record in `_load_folder`. It requires lists of distinct ids and `coexist_rare`
    within `coexist`, and raises `ValueError` otherwise. The rule that `coexist` must lie within `waveforms` was dropped
    after the Wi-Fi merge (see the addendum);
  - `coexisting(e)` returns both lists.
- **Frozen-library tests** (`tests/test_library.py`). `_phase2a_waveforms` now cuts `coexist` and `coexist_rare` back to
  the phase-2A ids, exactly as it cuts `waveforms`. Both fields name only wave-2 ids today, so they are dropped before
  the comparison with the frozen files. All 9 library tests pass.
- **Scheduler.**
  - After an entry settles (any level ≥ CANDIDATE), only its record's `coexist` waveforms are probed.
  - Alternatives stay with the ladder. The live ladder no longer tries `coexist` waveforms: it sees each record with
    them removed from `waveforms`. The AM record therefore settles at CANDIDATE (nothing left for the ladder) and SAME
    is probed afterwards.
  - An absent rare waveform is re-probed after `rare_retry_s` = 600 s, keyed by the record's `coexist_rare` instead of
    by name. Any other absent one is never re-probed (`coexist_retry_s = None`).
  - A sibling found at VERIFIED is re-probed with a growing window, up to 3 attempts. In round 1 it stayed at 0.18 s,
    which is why HD Radio was only verified.
  - File mode is unchanged: `cascade.py` was not touched.

## 2. Splitting only wide or unmatched boxes by default

- **Rule.** A parked candidate box is split only if it also meets the width ratio (4 × the widest channel of the
  records whose band holds it). Boxes with no candidate are still split.
- **Switch.** Round 1's broader rule is behind `LiveConfig.split_parked_candidates` and the replay flag
  `--split-parked-candidates`.
- **2.4 GHz full, 100 MSps.** Both runs used 3 loops at 100× real time and ran side by side under the same load.

| rule | parents split | children | dropped | labelled | split + children work | total work | explained at submit, loop 3 | unmeasured at the end |
|---|---|---|---|---|---|---|---|---|
| round 1 (`--split-parked-candidates`) | 84 | 469 | 319 | 0 | 6.4 + 60.0 = **66.4 s** | 268 s | 57 % | 173 |
| round 2 (default) | 53 | 261 | 154 | 0 | 5.1 + 36.1 = **41.2 s** | 212 s | 74 % | 0 |

- The remaining 53 splits are boxes of 2 MHz or more with no candidate. Their children still verify nothing, because
  BR/EDR has no verifier on main.
- Stage 1 ran at about 45 s per loop in both runs, against 17 s in round 1. Three 100 MSps replays shared the CPU, so
  the absolute seconds are noisy; the two rows are comparable with each other.

## 3. A spot check that can see a different waveform with the same descriptor

- **Mechanism.** When a spot check lands on a settled entry whose waveform has a verifier, and the detection measured at
  least `spot_verify_margin_db` = 6 dB above that verifier's `min_snr_db`, the verifier (stage 2 only) runs on a window
  ending at the detection.
  - The window is as long as the one that last verified the entry, and at least `spot_verify_min_s` = 0.2 s, because a
    P25 frame sync comes every 180 ms.
- **What decides.**
  - When the verifier can test the detection, it decides; the descriptor test decides only when it cannot.
  - A detection that does not verify, but that another entry of the same footprint's stack does verify, belongs to
    that entry.
  - Two consecutive misses open one pending entry.
- **Supporting changes.**
  - An entry opened by a spot check is judged only on its own signal: its attempt windows never reach more than
    `first_pad_s` = 50 ms before its first detection.
  - The same waveform on the same footprint is merged on verify, also for waveforms with the box rule. A false open is
    counted when the new entry merges back into the entry it was opened from.
- **Synthetic LMR** (`tools/evaluate_live_spotcheck.py`; 5 seeds per row).
  - A P25 entry settles on a 12.5 kHz channel; at 2 s a newcomer takes the channel for 6 s.
  - The boxes have 1–2 bins at 24.4 kHz, so every newcomer detection is explained by the P25 entry until a spot check
    looks.
  - Spot checks run every 50 explained detections, about one per second.

| newcomer | SNR | with the verifier (default): own entry, delay, what it became | descriptor only (round 1) |
|---|---|---|---|
| DMR | 20 dB | **5/5**, 1.28–1.46 s, DMR confirmed | 4/5, 0.3–3.3 s; 4 false opens |
| DMR | 30 dB | **5/5**, 1.28–1.46 s, DMR confirmed | 4/5, 0.28–3.78 s |
| analog FM | 20 dB | **5/5**, 1.28 s, parked (`signal` or `~LMR`) | 5/5, 0.28–0.3 s; 1 false open |
| analog FM | 30 dB | **5/5**, 1.28 s, parked (`~LMR/analog_FM` and others) | 5/5, 0.28–0.3 s; 1 false open |
| POCSAG | 20 dB | **5/5**, 0.30–0.36 s, parked `~LMR` | 5/5, 0.3–0.38 s; 2 false opens |
| POCSAG | 30 dB | **5/5**, 0.30–0.36 s, parked `~LMR` | 5/5, 0.3–0.38 s |
| P25 again (the same emitter) | 20 dB | **0 opens** | opens in 5 of 5 runs, 24 false opens |
| P25 again (the same emitter) | 30 dB | **0 opens** | opens in 4 of 5 runs, 12 false opens |

- **Delay.** It is the time to the next scheduled spot check, plus one frame for the confirming check. Here that is
  about 1.3 s, set by the spot cadence.
  - In descriptor-only mode the delays are shorter only because a false suspect from the P25 phase was often still
    pending when the newcomer arrived.
  - The verifier costs about 10 ms per run here.
- **Real captures** (the round-2 replays):

| capture | verifier runs | too weak to test | spot-verify opens | false opens | verifier seconds |
|---|---|---|---|---|---|
| 2.4 GHz full | 24 | 4 | 0 | 0 | 9.0 s |
| 2.4 GHz narrow | 5 | 8 | 0 | 0 | 1.1 s |
| ATSC | 2 | 0 | 0 | 0 | 1.3 s |
| sweep FM | 8 | 3 | 0 | 0 | 0.7 s |
| OTA FM | 1 | 15 | 0 | 0 | 0.1 s |
| LMR 800 | 0 | – | – | – | – |
| LTE 700 | 0 | – | – | – | – |

  - BLE on 0.2 s windows of 100 MSps costs about 0.4 s per run. The ATSC verifier on 0.2 s costs about 0.7 s, five
    times the 37 ms window that confirmed the station.
  - **Not solved on real LMR.** The P25 channels are children of a split. The detector keeps drawing the merged
    2.7 MHz box, which the parent entry explains, so the children are never seen again and never spot-checked. A
    newcomer on one of those channels is only found by splitting again (`resplit_after_s`, off by default).

## 4. The stacks on real FM, and ATSC

| run | detections per loop | explained at submit, loops 1/2/3 | attempts | stage 1 | stages 2 / 3 | co-resident probes | spot checks | follow-ups |
|---|---|---|---|---|---|---|---|---|
| sweep FM, 3 loops, 20× | 761 | 17 / 44 / 100 % | 43 / 15 / 0 | 2.6 s | 6.5 s | 65 tried, 5 found, 54 absent; 2.6 s | 2.0 s, of which 0.7 s verifier | 2 runs, 0 fields, 0.35 s |
| ATSC, 3 loops, 20× | 74 | 92 / 100 / 100 % | 1 / 0 / 0 | 0.7 s | 0.4 s | | 1.5 s, of which 1.3 s verifier | |

- **Ledger, sweep FM.** Analog stations:
  - confirmed: 90.5 (9995), 92.5 (48A3 KVLR), 93.7 (2D2F KLBJ), 94.7 (114F KAMX), 95.5 (2BA9 KKMJ);
  - verified: 89.5, 92.9, 96.3, 96.7, 98.1, 98.9, 100.7, 101.5, 103.5, 105.9.
  - HD Radio entries are as listed in the first section of this round.
- **Pinned.** `tests/data/live_replay_fm_sweep.json` and `test_fm_sweep_stacks_pinned_to_their_ledger` (`data` + `slow`,
  1000× budget). Two runs gave identical results.
- **ATSC ledger.**
  - E000002, `ATSC_TV/8vsb`, confirmed, settled: TSID 1 and the three virtual channels. Virtual channels are now kept
    as small dicts of their scalar fields, not strings.
  - E000001: a 78 kHz box at 575.0 MHz, parked as `signal` (a centre-of-capture artefact).
  - This replay ran once and is not pinned.
- **Identity fields added to the ledger's allowlist.**
  - HD Radio: `call_sign`, `short_name`, `universal_short_name`, `facility_id`, `country`;
  - ATSC: `tsid`, `tvct_tsid`, `virtual_channels`;
  - RDS: `ps`;
  - SAME: `sender`, `originator` (the station, not the message).
- **An observation for the broadcast package.** On the OTA FM capture the HD Radio demodulator reports `facility_id 21`
  (KUT's) at 95.5 MHz as well as at 90.5 MHz, on two different windows. That is the demodulator's output, not the
  ledger's; it may deserve a look.

## 5. Identity depth (optional, done)

- **What it does.** A confirmed entry whose demodulator lists identity fields (allowlist ∩ `open_fields`) that the entry
  does not have yet gets up to `identity_followups` = 2 follow-up decodes.
  - They run at the lowest priority, behind co-resident probes and before sub-channel children.
  - The window grows ×4 from the confirming one, up to 1 s.
  - A follow-up adds fields only; level and label stay.
- **Results.**

| capture | follow-ups | fields added | cost |
|---|---|---|---|
| LMR | 21 | 4 (WACN, system, RFSS, site of the control channel) | 1.2 s |
| OTA FM | 2 | 0 | 0.4 s |
| sweep FM | 2 | 0 | 0.4 s |

- **The bound matters.** The P25 voice channels keep asking: WACN and system are only ever sent on the control channel.

## Existing files changed this round

| file | change |
|---|---|
| `nacw/core/library.py` | `coexist` / `coexist_rare` in `LIBRARY_ONLY_KEYS`; `check_coexist` (called from `_load_folder`); `coexisting` |
| `nacw/stage1_lut/waveforms/fm_broadcast.yaml`, `noaa_weather_radio.yaml`, `am_broadcast.yaml` | two lines each: `coexist:` and `coexist_rare:` |
| `tests/test_library.py` | `_phase2a_waveforms` treats the two fields like `waveforms:` |
| `nacw/stage1_lut/waveforms/cell_600_dl.yaml`, `cell_700_dl.yaml`, `cell_850_dl.yaml`, `cell_1900_dl.yaml`, `cell_aws_dl.yaml` | `waveforms:` reordered to LTE first; `coexist: [lte_m]` |
| `nacw/stage1_lut/waveforms/wifi_2g4.yaml`, `wifi_5g.yaml`, `wifi_6e.yaml` | `coexist:` lines (the `waveforms:` lists unchanged) |
| `tests/data/real_regions_ladder.csv` | re-pin of the 34 rows of the 700 MHz downlink capture only, commit `7642158` (addendum) |

- My own files from round 1 also changed:
  - `nacw/pipeline/scheduler.py` and `ledger.py`;
  - `tools/evaluate_live_replay.py` (the flags `--split-parked-candidates` and `--no-spot-verify`);
  - `tests/test_live_scheduler.py` and `test_live_replay_real.py`.
- New files:
  - `tools/evaluate_live_spotcheck.py`;
  - `tests/data/live_replay_fm_sweep.json`.
- Not touched: `cascade.py`, `capture.py`, the stage files, the real-capture tests and the `*_ladder` baselines.

## Addendum: main at `2d164c9` (Wi-Fi and cellular merged): more coexisting waveforms

Main `2d164c9` was merged (`8ff149c`) before the final runs.

### Cellular

- **Records.** On the five FDD downlink records (`cell_600_dl`, `cell_700_dl`, `cell_850_dl`, `cell_1900_dl`,
  `cell_aws_dl`), `waveforms:` is now `[lte_downlink, lte_m, nr_fr1_dl]` (LTE first), with `coexist: [lte_m]`.
- **Live ledger, 700 MHz capture.** Each cell is now two entries on its channel:

| cell | LTE entry | LTE-M entry |
|---|---|---|
| PCI 208 (739.0 MHz) | confirmed | confirmed |
| PCI 319 (751.0 MHz) | confirmed | confirmed |
| PCI 95 (731.5 MHz) | verified | verified (the LTE-M entry carries PCI 95, 25 RB) |

  - The LTE-M probes cost 2.3 s for 9 probes, about 0.26 s each, against 59 s of stage-2 / 3 work in the run.
    lte_m reuses the MIB decode, as the cellular report says.
  - This run reached 82 % explained at submit in loop 3, not 100 %. The children of 16 split no-candidate boxes were
    still being worked (25 s), on a loaded machine.
- **File pipeline.** The label is LTE again. The rows of the 700 MHz capture in `tests/data/real_regions_ladder.csv` were
  re-pinned in commit `7642158`, on their own: 34 rows of that capture only.

| tracks | before | after |
|---|---|---|
| 40, 41 | `cellular_downlink_700/LTE-M`, variant LTE-M, decoded `lte_m`, `decode_attempts` `lte_m:confirmed`, `verified_by` / `decode_summary` / `encryption` from lte_m | `cellular_downlink_700/LTE`, variant LTE, decoded `lte_downlink`, `lte_downlink:confirmed`, `verified_by` / `decode_summary` / `encryption` from lte_downlink (PCI 208 / 319, MIB CRC-16 10/10 frames) |
| 18–22 | label already `~cellular_downlink_700/LTE` (verified); `decode_attempts` `lte_m:verified;lte_downlink:verified;…` | the same label; `lte_downlink:verified;lte_m:verified;…` |
| 4–11, 14–17, 23–30, 32, 34–39 (27 tracks) | `lte_m:candidate;lte_downlink:candidate;…` | `lte_downlink:candidate;lte_m:candidate;…` |

  - Tracks 18–22 were not labelled LTE-M in the pinned file, as the cellular report says they would be. Their label
    did not change; only the order of their tries did.
  - The stage-1 columns are unchanged.
  - `pytest -m data tests/test_real_captures.py -k cell700` passes (4 min 46 s).

### Wi-Fi

- **Records.**

| record | `coexist` |
|---|---|
| `wifi_2g4` | `[wifi_ht_80211n, wifi_direct_nan, wifi_awdl_apple]` |
| `wifi_5g` | `[wifi_he_80211ax, wifi_vht_80211ac, wifi_ht_80211n, wifi_awdl_apple]` |
| `wifi_6e` | `[wifi_eht_80211be]` |

  - **5 GHz.** I judged that both HE and VHT belong in `coexist`. A 5 GHz BSS sends non-HT beacons and, besides them,
    whichever PPDU generations its clients use, so neither identifies the channel instead of non-HT. The live ladder
    of a 5 GHz entry therefore tries non-HT only, and probes HE, VHT, HT and AWDL after the entry settles.
  - **6 GHz.** EHT rides on an HE channel.
  - The `waveforms:` lists and the file pipeline's four-try budget are unchanged.
- **Loader rule changed.** `coexist:` may now name waveforms that are not in `waveforms:`: those are probed only by the
  live ledger. It may not name the record's main (first) waveform unless that is its only one, as on the AM record. The
  `coexist ⊆ waveforms` rule from earlier this round is gone; the stub test was changed to match.
- **Entries now get channels from their verifiers.** Wi-Fi, and also LTE, name their channels through their own
  `centres()`, not through a raster rule. `_channelized` now treats an overridden `centres()` as channel placement.
  - Wi-Fi entries get a 20 MHz channel and LTE entries a 1.08 MHz carrier.
  - Two boxes that verify the same Wi-Fi channel merge on verify. Before this, channel 6 was two OFDM entries with two
    copies of its siblings.
  - To keep Bluetooth or 802.15.4 boxes from counting as fragments of a 20 MHz channel, a box now counts as part of a
    channel only if it is at least 15 % of the channel's width (`channel_min_frac`). FM fragments are 20 %, BLE in
    Wi-Fi 5 %.
- **Replay, 2.4 GHz sweep look at 100 MSps.** 2 loops at 100×; 1084 detections per loop; explained at submit 49 %, then
  93 %.
  - **The stack on channel 6 (2437 MHz):**
    - `WiFi_2.4GHz/OFDM` confirmed: 8 footprints, 155 detections;
    - with confirmed entries of its own for `wifi_ht_80211n`, `wifi_direct_nan` and `wifi_awdl_apple`.
  - Elsewhere: OFDM confirmed on 2462; 802.11b DSSS confirmed with channels 3, 8 and 10 from their boxes; BLE confirmed
    on 37, 38 and 39.
  - **Caveat on 802.11b channels.** The Wi-Fi report notes that DSSS decodes several 5 MHz steps from its true channel,
    so these channel numbers are only as good as the boxes. No 802.11b entry landed on channel 6 in this run, although
    the file run of the Wi-Fi report confirms 802.11b in the look.
  - **Cost:**
    - stage 1: 15 s;
    - stages 2 / 3: 30 s;
    - co-resident probes: 20.5 s for 44 probes (3 found, 39 absent: HT, Direct and AWDL tried on every other Wi-Fi
      entry);
    - spot-check verifier: 4.8 s;
    - splits: 4.3 s, plus 30.5 s on children;
    - total: 106 s of work.
  - One spot-check open on this look was a false open, merged back on verify. It came from the descriptor test, not the
    verifier: a 2.1 MHz box on BLE channel 39 measured an OBW of 4.3 MHz, against 1.1 MHz for the entry.
- **Who owns splitting a wide Wi-Fi box.**
  - `nacw/core/wifi/ofdm_verify.channel_centres` cuts a Wi-Fi candidate box into up to four 20 MHz channels inside the
    verifier, during the ladder. The verifier stops at the first channel that verifies.
  - The background splitter cuts boxes with no candidate, boxes at least 4 × the widest channel of their records (for
    Wi-Fi at 2.4 GHz, 42 MHz, so at least 168 MHz), and, only with `split_parked_candidates`, parked candidate boxes.
  - So with the round-2 defaults they no longer both cut the same box. A Wi-Fi candidate box that the verifier could not
    place is parked and not split, unless it is 168 MHz wide or more.
  - **Recommendation.** The verifier should own the Wi-Fi channel structure of a Wi-Fi candidate box: it knows the
    bonding rules, and any 20 MHz sub-channel serves. The splitter should own boxes no record claims, and boxes wide
    enough to hold several services.
  - **The one gap.** The verifier returns only the first channel that verifies. A box over two BSSs on different
    channels gives one entry, and the second BSS gets its own entry only from a detection of its own.

## Tests this round

- **New tests:** 5.
  - In `test_live_scheduler.py`: alternatives not probed and coexisting waveforms not laddered; library `coexist`
    validation; spot check runs the verifier and opens on two misses; identity follow-ups within the bound.
  - In `test_live_replay_real.py` (`data`): the sweep-FM stacks pin.
- **Tests changed.**
  - Two stub tests were updated for the `coexist` marker.
  - The round-1 FM pin test now counts the stations' own entries only. Since the HD Radio entries arrived, they shared
    the stations' channels and overwrote their PI codes in the pin's dict. Its pinned file is unchanged.

| run | tree | result |
|---|---|---|
| fast suite (`pytest -q`, `NACW_BACKEND=numpy NACW_TEST_GPU=0`) | final, main `2d164c9` merged | **1271 passed**, 86 skipped, 812 deselected (7.5 min, under load) |
| fast suite | before the second merge (main `8936d84`) | 1067 passed, 73 skipped, 278 deselected |
| `pytest -m "slow or not slow" tests/test_negative_sets.py` | main `8936d84` + round-2 code (`17ab473`) | **288 passed** (5 min) |
| the same | final, main `2d164c9` merged | **836 passed** (29 min, under load) |
| `pytest -m data tests/test_live_replay_real.py` | final | **2 passed**: the FM OTA pin of round 1 and the sweep-FM stacks pin, both stable |
| `pytest -m data tests/test_real_captures.py -k cell700` | after the re-pin | **1 passed** |

- With `OPENBLAS_NUM_THREADS=4` set, `tests/dsp/test_channelizer.py::test_extract_matches_legacy_numpy[cf32_le]` fails
  (relative error 1.15e-5 against 1e-5). It passes without that variable on the same tree. It tests the DSP
  channelizer, which this package does not touch. The counts above are without the variable.

## Not finished

- **Spot checks on split children.** They are never re-detected, so the verifier never checks them on real LMR (item 3
  above). Periodic re-splitting is the way in; it is off by default and was not measured.
- **ATSC pin.** The ATSC replay ran once and is not pinned. The sweep-FM replay is the pinned one.
- **SAME** was never present in these recordings. The 600 s re-probe was exercised only in the stub test.
- **NOAA ceiling.** The NOAA weather radio record still keeps its demodulator's derived ceiling (CONFIRMED). Without a
  SAME header a NOAA entry settles at VERIFIED only after 3 attempts. Declaring `ceiling = VERIFIED` would end that
  early, but the class can confirm when a header is present, so I left it.
- **Real-time figures:** not in this round, as agreed.
- **802.11b channels in the ledger** come from the boxes. The DSSS carrier offset is known only modulo 1 MHz, and DSSS
  decodes several 5 MHz steps from its channel, so these channel numbers are as good as the boxes.
- **A box over two Wi-Fi BSSs** gives one entry (the verifier stops at the first channel); the second BSS needs a
  detection of its own.
