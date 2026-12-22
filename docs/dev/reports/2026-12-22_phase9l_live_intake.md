## Phase 9L report: live mode's intake

**Where the work is:** branch `phase9l-live-intake` in `/home/sat3737/Documents/NACW-LUT-phase9l-live-intake`, `main` `1a261dd` merged
in (`2d900b6`). Not pushed. Scratch paths are relative to `/tmp/claude-1072903897/s/319337503655/scratchpad/p9l/`.

**The result**
- **2.4 GHz at 100 MSps is still not real time at 1x, but it reaches 90-93 of the 100 reference channels, against 34-46 on `main`**,
  with 36-41 boxes unmeasured at the end instead of about 345. That is with the gate charged. `main` spends 1.44-1.52 s per
  second of stream at a "1x" budget once the gate is counted.
- **LMR 800 is real time at 1x in two runs of three.** The third reached 13 of 13 with nothing left to do, but its last loop explained
  0.96 of the boxes where the verdict asks 0.99. All 13 channels come by 2.3-2.8 s; `main` took 8 s or missed one.
- **FM and 700 MHz stay real time at every budget.**
- **On a stream that never repeats** (1.17 s over two 100 MSps recordings, 1x) the loop labels 93 of 126 channels. `main` labels none.
- **What got worse:** with unlimited time the new loop misses 11 LE-data channels that `main` found (section 4).

### 1. Real time, before and after

**How:** `tools/evaluate_live_realtime.py --loops 10`, references of phase 7S round 2 (`p7s/rt_r2b/realtime.json`), CuPy, device stages.
- "Before" is `main` `828ab92` with this branch's version of the tool. "After" is this branch at `1650acf`.
- Each pair ran back to back in the agreed quiet slot on 2026-12-22, 11:05-11:15. No other GPU process was seen in any one-second sample of
  any pair. The CPUs were 61-73 % idle (load average about 755, mostly processes in uninterruptible sleep).
- "Loop / stream" is everything the loop did, timed from outside. "Items alone" is the accounting of the earlier reports, without
  the gate and the choice of work.

| band | budget | verdict, before → after | channels reached, before → after | all reached by, s | unmeasured or due at the end | loop / stream | items alone / stream | gate / stream |
|---|---|---|---|---|---|---|---|---|
| 2.4 GHz, 100 MSps | 0.5x | not real time → **not real time** | 21 → 79 of 100 | never → never | 359 → 79 | 0.96 → 0.53 | 0.32 → 0.45 | 0.375 → 0.076 |
| 2.4 GHz, 100 MSps | 1x | not real time → **not real time** | 34, 36, 46 → 90, 93, 92 of 100 | never, never, never → never, never, never | 349, 347, 340 → 41, 36, 41 | 1.45, 1.52, 1.44 → 1.02, 0.99, 0.98 | 0.71, 0.63, 0.72 → 0.92, 0.92, 0.89 | 0.357, 0.339, 0.334 → 0.088, 0.062, 0.087 |
| 2.4 GHz, 100 MSps | 2x | not real time → **not real time** | 75 → 97 of 100 | never → never | 263 → 0 | 2.53 → 2.00 | 1.80 → 1.91 | 0.284 → 0.064 |
| LMR 800, 25 MSps | 0.5x | not real time → **not real time** | 0 → 13 of 13 | never → 4.7 | 28 → 1 | 0.48 → 0.46 | 0.43 → 0.44 | 0.016 → 0.009 |
| LMR 800, 25 MSps | 1x | not real time → **real time 2 of 3** | 12, 12, 13 → 13, 13, 13 of 13 | never, never, 8.0 → 2.3, 2.8, 2.3 | 12, 10, 14 → 0, 0, 0 | 0.93, 0.93, 0.87 → 0.67, 0.53, 0.61 | 0.89, 0.89, 0.84 → 0.65, 0.51, 0.59 | 0.017, 0.017, 0.017 → 0.010, 0.009, 0.009 |
| LMR 800, 25 MSps | 2x | real time → **real time** | 13 → 13 of 13 | 4.8 → 1.3 | 0 → 0 | 1.05 → 0.79 | 1.01 → 0.77 | 0.018 → 0.010 |
| FM, 24.6 MSps | 0.5x | real time → **real time** | 20 → 20 of 20 | 7.5 → 5.6 | 0 → 0 | 0.39 → 0.27 | 0.36 → 0.25 | 0.012 → 0.007 |
| FM, 24.6 MSps | 1x | real time → **real time** | 20, 20, 20 → 20, 20, 20 of 20 | 4.7, 4.7, 4.2 → 4.7, 4.0, 4.0 | 0, 0, 0 → 0, 0, 0 | 0.53, 0.51, 0.46 → 0.39, 0.40, 0.36 | 0.51, 0.50, 0.44 → 0.38, 0.38, 0.35 | 0.009, 0.009, 0.009 → 0.007, 0.007, 0.007 |
| FM, 24.6 MSps | 2x | real time → **real time** | 20 → 20 of 20 | 3.0 → 3.0 | 0 → 0 | 0.63 → 0.51 | 0.61 → 0.49 | 0.009 → 0.008 |
| 700 MHz, 31.25 MSps | 0.5x | real time → **real time** | 6 → 6 of 6 | 9.3 → 5.7 | 0 → 0 | 0.46 → 0.32 | 0.44 → 0.30 | 0.003 → 0.003 |
| 700 MHz, 31.25 MSps | 1x | real time → **real time** | 6, 6, 6 → 6, 6, 6 of 6 | 4.7, 4.6, 4.0 → 3.8, 2.9, 3.7 | 0, 0, 0 → 0, 0, 0 | 0.48, 0.49, 0.49 → 0.49, 0.51, 0.42 | 0.37, 0.38, 0.41 → 0.48, 0.50, 0.41 | 0.003, 0.003, 0.003 → 0.003, 0.003, 0.003 |
| 700 MHz, 31.25 MSps | 2x | real time → **real time** | 6 → 6 of 6 | 2.4 → 1.7 | 0 → 0 | 0.60 → 0.44 | 0.50 → 0.43 | 0.003 → 0.003 |

**Reading it**
- **The tool's count of reached channels changed; the verdict's rule did not.** The old count missed a channel that went straight to
  confirmed where the reference stopped at verified, and one found from its own box where the reference had cut it from a wider one.
  By the old count, 2.4 GHz at 1x is 33, 36, 45 before and 79, 82, 82 after (0.5x: 19 and 71; 2x: 69 and 86). The other bands are the
  same by both counts, and no verdict differs.
- **2.4 GHz at 2x** leaves nothing unmeasured or due and misses three LE-data channels. A development run reached 100 of 100 at 2x.
- **Spread.** The same design gave 94-97 of 100 with 2-8 boxes unmeasured in some development runs at 1x, and 88-95 in others,
  depending on the hour. Channel searches cost about 25 % more per channel during the table's runs than in the best of those.

**Where the 5 seconds go at 1x on 2.4 GHz** (three runs): LE-data searches 2.24 s, BR/EDR 0.87-1.15, 802.11b 0.55-0.71, Wi-Fi OFDM
0.28, 802.15.4 0.14-0.18, LE advertising 0.05, spot checks 0.13, gate 0.31-0.44, scheduling 0.04-0.06.

**What is still missing, roughly 1 to 1.5 s of the 5** (estimated from the per-item costs of these and the 2x runs):
- measuring the last 36-41 boxes, about 0.6 s;
- first probes for coexisting waveforms: four or five of the 7-10 missing channels are these (three beacon, one or two Wi-Fi), a few tenths of a second;
- longer LE-data searches on 2-7 channels, 0.1-0.3 s.

**What would remove it**
- Cheaper LE-data searches are the largest lever. A longer search repeats the earlier window; adding only the new signal to the evidence already
  found (`bound_events` over the union) would save about a quarter of those seconds. Not built.
- The multi-row 802.15.4 path of phase 8F5/6, merged after the table was taken, should cut its 0.15 s.
- Running the three beacon probes first: they cost about 13 ms each and wait only because every coexisting probe is queued behind the
  searches.

**Wide looks, as the owner asked** (same slot; 10 loops at 1x; reference from this branch's code at 1000x, 3 loops; three runs after, one
before, against the same reference; CPU idle recorded before each set)

| look | channels reached, before → after | unmeasured or due, before → after | loop / stream | what limits it now |
|---|---|---|---|---|
| FM, 50 MSps (69-119 MHz) | 12 → 12, 12, 12 of 17 | 48 → 49, 49, 17 | 1.08 → 1.02, 0.96, 0.93 | stage 1 is 0.7 of the stream: FM boxes are still measured one by one. HD Radio and two stereo confirmations are not reached |
| 850 MHz, 50 MSps, off centre | 2 → 11, 11, 11 of 15 | 142 → 189 | 1.10 → 1.01, 0.97, 0.98 | 742 P25 and DMR channel searches take 4 s of the 5; three NR carriers and one P25 channel wait behind them |
| 2.4 GHz, 200 MSps | 6 → 110, 104, 110 of 131 | 360 → 181, 187, 178 | 1.51 → 1.27, 1.07, 1.15 | 48 boxes that admit NR / LTE above 2.5 GHz are measured in one 1.5 s batch; LE-data searches and coexisting probes are unfinished |

None is real time at 1x. The 850 MHz look shows a weakness of the order of work: many narrow searches can hold back a few wide carriers.
I did not change it, as the coordinator asked for measurement only.


### 2. What the first loops' new entries are, and what measuring each class bought

**How:** an instrumented run of `main`'s live loop (before any change of this package) at 1000x with unbounded credit, 3 loops,
splitting on, stage 1 batched on CuPy, device stage engine (`p9l/entries_run.py`, `p9l/tab.py`, data in `p9l/tab/*_ref.json`).
Every new entry was followed to what became of it. The GPU was free for the 100 MSps run. The LMR and narrow 2.4 GHz runs
overlapped another agent's benchmark, so their seconds are only indicative (the counts do not depend on it).

**2.4 GHz at 100 MSps: 362 entries from detector boxes** (plus 208 split sub-channels, below)

| box width, MHz | entries | seen once | look-up on the measurement named a waveform | brought a new channel | raised a channel's level | verified a channel already held | folded into a held channel after the measurement | parked: candidate / unknown | stage-1 s | stage-2/3 s |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| < 0.3 | 34 | 28 | 3 | 0 | 1 | 1 | 1 | 0 / 31 | 0.70 | 0.07 |
| 0.3-0.6 | 94 | 60 | 41 | 11 | 2 | 24 | 46 | 0 / 11 | 1.78 | 1.07 |
| 0.6-0.9 | 46 | 26 | 23 | 12 | 2 | 8 | 23 | 1 / 0 | 0.81 | 0.50 |
| 0.9-1.6 | 86 | 40 | 64 | 38 | 2 | 22 | 21 | 1 / 1 | 1.75 | 2.12 |
| 1.6-2.6 | 44 | 15 | 39 | 17 | 2 | 14 | 3 | 1 / 7 | 1.05 | 1.34 |
| 2.6-5 | 36 | 8 | 32 | 8 | 0 | 6 | 0 | 3 / 19 | 0.79 | 0.93 |
| 5-16 | 15 | 13 | 4 | 3 | 0 | 0 | 7 | 0 / 5 | 0.30 | 0.19 |
| > 16 | 7 | 5 | 7 | 4 | 1 | 2 | 0 | 0 / 0 | 0.20 | 0.34 |
| **all** | **362** | | | **93** | **10** | **77** | **101** | **6 / 74** | **7.4** | **6.6** |

(One entry was still pending.) By duration: 302 of the 362 are shorter than 0.8 ms.

- **103 of 362 measurements (28 %) were followed by a change in what the ledger says.** The other 259 ended as a channel already
  held (178) or as an unknown or an unverified candidate (80).
- **The measurement's own label decided little.** 170 entries came out of the look-up as `signal`, and 93 of those verified
  anyway, because the ladder tries the runners-up.
- **The box alone names the same waveforms.** The look-up asked with geometry only gives the same waveform list as with the
  measurement for 270 of 358 entries. It named the waveform that later verified for 158 of 179 verifying entries. The rest
  are mostly wide or off-raster boxes whose channel another box names.
- **Split sub-channels: 208, of which 8 verified something (3 new channels), for 8.4 s of stage 1.** 84 were dropped with
  nothing to verify, 107 by the stop rule.

**The other two captures**

| capture | entries | geometry names no testable waveform | brought or raised a channel | verified again / folded | parked | stage-1 s |
|---|---:|---:|---:|---:|---:|---:|
| narrow 2.4 GHz (12.5 MSps, 2 s) | 491 | 449 | 15 | 46 | 430 | 8.7 |
| LMR 800 (25 MSps, 1 s), detector boxes | 54 | 49 | 0 | 0 | 54 | 2.0 |
| LMR 800, split sub-channels | 64 | 1 | 13 | 0 | 51 dropped | 2.2 |

- On LMR 800 no detector box ever verified. All 13 channels come from sub-channels, and geometry named P25 / DMR for every one.
  A P25 or DMR search costs 5-10 ms a channel; the measurement in front of it cost 34 ms.
- On the narrow capture nine entries in ten are 30-300 kHz pieces that no record admits. A measurement can only describe them.

**What it decided:** ask the box first; let one channel search answer for every box on the channel; measure last, and only what
stage 2 cannot settle.

### 3. The design

`nacw/pipeline/intake.py` (new, mixed into `LiveClassifier`), with changes in `scheduler.py` and `ledger.py`. PLAN section 3.6 describes it.

1. **The gate compares a whole frame at once.** `ledger.FootprintIndex` holds every footprint in arrays, so one comparison answers
   for all boxes of a frame. `submit` is timed, charged to the credit and counted (`seconds["gate"]`). So is choosing the next item
   (`seconds["scheduling"]`).
2. **Geometry look-up without IQ** (`Intake.sight`): `decide_v2` on the box alone (60 us for a new geometry, remembered
   afterwards). It returns the waveforms the box admits, their scores and the channels it can mean.
3. **What counts as "the same"** (`Intake.known`). A box is a re-sighting, explained at no further cost, when all of these hold:
   - every packet waveform it admits has been searched for on its channels at least once;
   - a record that fits it as well as any (within the look-up's own 0.10 margin) is held there at verified or better;
   - every other record that fits as well has been searched for to the end;
   - it is no longer than its record's longest burst.

   So a 1 MHz box on a held BR/EDR channel is a re-sighting, and a 2 MHz box there waits for LE and 802.15.4. A box that admits
   nothing testable is a fragment only inside the nominal width of held narrow packet channels, never merely by lying inside Wi-Fi.
4. **`sighted`: a stage below candidate.** The entry is placed by geometry, level detected, label `signal`. The ledger table shows
   `pending (sighted)` and, in a new `admits` column, the records it could be.
5. **Channel searches** (`Intake._sweep`). One waveform runs on many channels in one batched call (`grouped.run_stages_many`:
   the unchanged verifier, demodulator and thresholds). Windows are 0.1 then 0.4 s; 0.025 / 0.1 / 0.4 s for Wi-Fi; 0.25 / 1 s
   for P25 and DMR.
   - Boxes that hold packets the search found (time and frequency) are folded into the channel's entry.
   - Identity-linked evidence works as before, batched.
   - A Wi-Fi channel whose packets coincide with a held neighbour's is that network heard off centre, not a second one.
   - A waveform that has shown itself on hardly any channel after ten searches gets one search per channel, then one every 10 s.
6. **Order.** Searches are scored V x P / C like attempts and go first when they label more per second than a measurement. Then
   come the first probes for coexisting waveforms, longer searches no box waits for, sub-channels, splits, measurements that can only
   describe (in bulk, windows of at most 2^16 samples), and repeated probes. Spot checks beyond 2 % of the budget wait while
   anything that may label a channel is due.
7. **LMR 800.** Children waited behind their own 34 ms measurements. They now go straight to P25 / DMR searches. A child that names no
   waveform is dropped unmeasured, and a box that names none is split without waiting to be measured.
8. **Two costs found by profiling.**
   - `Channelizer.chunk_fft` called `cupy.fft.fft`, which offers every transform to nvmath. On this machine nvmath refuses (driver /
     library mismatch), at 1.4-2.2 ms a call: 1.0 s of the 5 s run. It now goes through `cupyx.scipy.fft`, as the inverse
     already did. Values are identical; checked bit for bit on one 2^20-sample transform.
   - The first LTE attempt spent 0.5 s compiling and taught the cost model 30 s per second of signal. Warm-up now covers stages 2 and
     3 of the tuned band's waveforms, and the second timing replaces a dearer first one.

**Alternatives, and why not**

| option | measured | decision |
|---|---|---|
| ragged batch of the measurement | not built: with searches first, about 40 entries are left to measure (0.6 s) | not needed for channels; would save part of that 0.6 s |
| short windows for boxes that name nothing | 2^16 against 2^20 samples: look-up labels moved 2 of 87, 0 of 49, 1 of 450 (100 MSps, LMR, narrow); 11 against 22-25 ms each on the 100 MSps capture. At 2^14: 4 / 0 / 2 | 2^16 for those boxes only |
| Wi-Fi boxes measured first | 0.6-1.5 s for about 10 boxes | searched by channel instead |
| search windows 0.1 / 0.3 / 1.0 s and 0.2 / 0.5 / 1.0 s | 92-95 and 90-94 of 100 at 1x, against 96-97 for 0.1 / 0.4 / 1.0 in the same hour | 0.1 / 0.4 / 1.0 |
| stopping second searches below a fixed success rate | lost P25 channels on LMR 800 (8 of 13 in one run) | expected finds per second instead, narrow channels exempt |

### 4. The ledger against both references, and whether its labels are right

**Unlimited budget, `main` against this branch** (1000x, 3 loops; `ref_before/`, `ref_after/`, `refcmp.py`)
- **LMR 800, FM, 700 MHz:** the same channels, levels and labels (13, 20 and 6).
- **2.4 GHz at 100 MSps:** 100 channels before, 102 after; 84 agree in level.
  - **Only before (11, all LE data):** 2412, 2418, 2430, 2434, 2440, 2446, 2464, 2468, 2474, 2476, 2478 MHz. Cause: LE data verifies only when two
    packets of one link fall into one search window. `main` searched a channel again for every box shape on it. The new loop searches it
    at most twice, then only every 10 s, which this 1.5 s stream never reaches.
  - **Only after (13):** BR/EDR on 2402, 2419, 2421, 2436, 2441, 2446, 2454; LE data on 2410, 2456; 802.11b on 2412, 2422, 2437, 2462. Cause: every waveform
    a channel's boxes admit is searched for, where `main` stopped at the first that verified.
  - **Higher level after (5):** LE data 2422, 2470 and BR/EDR 2429, 2439, 2464, verified before and confirmed now.
  - 33 channels carry another variant suffix (BR, EDR or none), depending on which packets were decoded.
- The first pass of that capture with all its work done takes 28.5 s on `main` and 7.9 s here (section 5).

**Box by box against file mode** (`p9l/agree.py`: the last loop's 1969 boxes against file mode's labels for the same boxes. 1015 have
evidence of their own there; the file-mode labels are those of phase 8A.)

| run | live label is the same family | among several named | another family | no label |
|---|---:|---:|---:|---:|
| before, 1x | 469 | 0 | 50 | 496 |
| **after, 1x** | **784** | **121** | **101** | **9** |
| before, unlimited | 792 | 43 | 145 | 35 |
| after, unlimited | 784 | 102 | 112 | 17 |

- The new loop at 1x labels boxes about as well as `main` with unlimited time.
- **More boxes carry a wrong label than before at 1x (101 against 50) because twice as many carry one:** 10.0 % of labelled boxes against 9.6 %.
  Most are Wi-Fi fragments under 1 MHz read as BR/EDR, and BR/EDR and LE packets of similar width on one centre. All are written as
  estimates (`~`).
- A sighted entry is never shown as a candidate. No threshold, verifier or demodulator changed.

### 5. Traffic that never repeats

A looped recording shows the ledger the same signal again, so section 1 measures how fast a fixed backlog is worked off.

**First pass of each capture, all its work done** (large budget, then drained)

| capture | new box shapes per s, before / after | work per second of stream, before → after | new shapes per second of work, before → after |
|---|---|---|---|
| 2.4 GHz, 100 MSps | 1138 / 850 | 56.9 → 15.8 | 20 → 54 |
| narrow 2.4 GHz, 12.5 MSps | 249 / 271 | 2.9 → 2.0 | 85 → 137 |
| LMR 800 | 115 / 111 | 6.9 → 5.0 | 17 → 22 |
| FM | 36 / 33 | 1.7 → 1.5 | 22 → 22 |
| 700 MHz | 29 / 29 | 1.1 → 1.0 | 26 → 29 |

(Sub-channels are counted, which is why the numbers differ between trees.)

- **No capture's first second fits into one second of work**, on either tree. A new band is learned over several seconds; what changed is how
  long that takes.
- **Two 100 MSps recordings in sequence, unlooped** (0.5 s and 0.67 s, recorded a week apart, same tuning): on the second the ledger explains 98 % of
  boxes at once (90 % before) and opens 27 entries (60 before). At 1x over the 1.17 s: 93 of 126 channels after, 0 of 107 before, each
  against its own tree's drained reference. At 2x: 104 and 15.
- **A true steady state was not measured.** The second recording still cost 3.9 s of wall time for 0.67 s of stream (8.4 before), mostly channels still being
  searched. The gate alone costs 0.06-0.09 of the stream, and 27 entries in 0.67 s at 54 shapes per second of work would be about 0.7 of
  real time. That is an extrapolation. A recording of ten seconds or more is needed; none of the 2.4 GHz captures with detector masks is longer
  than 2 s.

### 6. Live pins

**None moved.** `tests/test_live_replay_real.py` (FM, FM sweep) passes unchanged on NumPy and CuPy. Two tests of the measured path now switch the channel
searches off (`sweeps=False`), because their signals would no longer reach the code they test:
`test_batched_stage1_gives_the_ledger_of_the_legacy_measurement` and `test_spot_check_runs_the_verifier_and_opens_an_entry_when_it_misses_twice`.
Wave 3B's track-share rule applies only with a file-mode support, so it changes nothing here.

### 7. Suites

The timed table was taken at `1650acf`. `main` then moved again (phase 8F5/6, narrowband on the GPU); it is merged in `2d900b6`, and the GPU
suites ran on that tree. The timings were not repeated on it.

| suite | tree | result |
|---|---|---|
| fast suite, GPU on | `2d900b6` | 2192 passed, 2 skipped (also 2129 passed on `1650acf`) |
| live tests, both pinned replays, `test_measure_batch.py`, CuPy | `2d900b6` | 83 passed |
| nine real captures with the 100 MSps one, batch-cupy + batch-cupy-device | `2d900b6` | 18 passed |
| synthetic (189 captures), batch-cupy + batch-cupy-device | `2d900b6` | 2 passed |
| nine real captures, legacy + batch-numpy | `1650acf` | 18 passed |
| synthetic, legacy + batch-numpy | `1650acf` | 2 passed |
| live intake, scheduler and scenario tests and both pinned replays, NumPy | `2d900b6` | 51 passed |

- **No pinned file-mode row moved, and none was re-pinned.**
- **Not run on `2d900b6`:** the two host-engine suites (they passed before that merge) and the fast suite on NumPy only (1869 passed on an earlier tree).
- **Not run at all:** the full negative sets. No verifier, demodulator or look-up changed here.

New tests: `tests/test_live_intake.py`, 19 tests: what is folded, searched, queued and measured, in what order; the state shown; the counters; the gate's
index against `geometry_match`; and three that fail if the gate or the choice of work is left out of the accounts.

### 8. Figures

- `docs/figures/stages_live_ism100_1x.jpg` (new, opened): the 100 MSps ledger after 5 s at 1x, before above, after below.
  - Before: 23 confirmed and 6 verified entries, 347 pending; most narrow boxes across the band are dotted (pending).
  - After: 111 confirmed, 3 verified, 43 pending; the stack is filled across 2402-2480 MHz.
  - It comes from a clean pair on the base before the Wi-Fi and NB-IoT merges, not from the table's runs. It holds no names or addresses.
- `docs/figures/stages_live.jpg`, the four-band montage at large budgets, was not regenerated.

### 9. Files

- **New:** `nacw/pipeline/intake.py`, `tests/test_live_intake.py`, the figure, this report.
- **Changed:** `nacw/pipeline/scheduler.py`, `ledger.py`; `nacw/cli.py` (`nacw live` prints the intake counts); `tools/evaluate_live_realtime.py`
  (both accountings, `--repeat-1x`, `--once`, `--chain`, five more bands, ledgers written without decoded text); `docs/PLAN.md` 3.6; live tests.
- **Outside the live files:** `nacw/core/channelizer.py`, one forward FFT call (section 3, item 8).

### 10. Not finished, and what to know

- 2.4 GHz at 100 MSps and the three wide looks are not real time at 1x.
- **LE-data channels need more looks.** Lowering `resweep_after_s` from 10 s to about 2 s would use spare time for that. Not tried.
- Many narrow searches can delay wide carriers (850 MHz look).
- **Earlier dev timings are uneven.** Some development runs overlapped other agents' GPU jobs; only the tables marked as clean pairs should be quoted. While waiting for the
  GPU I ignored processes running only the host engines. Two early instrumented runs overlapped another agent's benchmark and may
  have disturbed its timings.
- Snippet input (ARGUS style) keeps the measured path; channel searches need a recording.

### Appendix: every run of section 1

| band, budget | run | tree | verdict | reached (7S count) | all by s | unmeasured or due at end | loop / stream (gate and scheduling in) | items alone / stream | gate / stream | stage 1 | stages 2/3 | siblings | checks | last loop explained | CPU idle % |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ism100 0.5x | 1 | before | not real time | 21/100 (19) | never | 359 | 0.96 | 0.32 | 0.375 | 0.15 | 0.15 | 0.02 | 0.00 | 0.29 | 72 |
| ism100 0.5x | 1 | after | not real time | 79/100 (71) | never | 79 | 0.53 | 0.45 | 0.076 | 0.00 | 0.43 | 0.00 | 0.02 | 0.83 | 72 |
| ism100 1x | 1 | before | not real time | 34/100 (33) | never | 349 | 1.45 | 0.71 | 0.357 | 0.37 | 0.28 | 0.05 | 0.00 | 0.37 | 61 |
| ism100 1x | 1 | after | not real time | 90/100 (79) | never | 41 | 1.02 | 0.92 | 0.088 | 0.00 | 0.90 | 0.00 | 0.02 | 0.94 | 62 |
| ism100 1x | 2 | before | not real time | 36/100 (36) | never | 347 | 1.52 | 0.63 | 0.339 | 0.32 | 0.26 | 0.05 | 0.00 | 0.38 | 70 |
| ism100 1x | 2 | after | not real time | 93/100 (82) | never | 36 | 0.99 | 0.92 | 0.062 | 0.00 | 0.86 | 0.03 | 0.03 | 0.95 | 72 |
| ism100 1x | 3 | before | not real time | 46/100 (45) | never | 340 | 1.44 | 0.72 | 0.334 | 0.34 | 0.34 | 0.04 | 0.00 | 0.36 | 71 |
| ism100 1x | 3 | after | not real time | 92/100 (82) | never | 41 | 0.98 | 0.89 | 0.087 | 0.00 | 0.86 | 0.00 | 0.03 | 0.95 | 73 |
| ism100 2x | 1 | before | not real time | 75/100 (69) | never | 263 | 2.53 | 1.80 | 0.284 | 1.11 | 0.60 | 0.09 | 0.00 | 0.67 | 72 |
| ism100 2x | 1 | after | not real time | 97/100 (86) | never | 0 | 2.00 | 1.91 | 0.064 | 0.14 | 0.78 | 0.77 | 0.20 | 1.00 | 73 |
| lmr800 0.5x | 1 | before | not real time | 0/13 (0) | never | 28 | 0.48 | 0.43 | 0.016 | 0.25 | 0.09 | 0.00 | 0.05 | 0.96 | 72 |
| lmr800 0.5x | 1 | after | not real time | 13/13 (13) | 4.671 | 1 | 0.46 | 0.44 | 0.009 | 0.14 | 0.15 | 0.00 | 0.04 | 0.96 | 71 |
| lmr800 1x | 1 | before | not real time | 12/13 (12) | never | 12 | 0.93 | 0.89 | 0.017 | 0.32 | 0.12 | 0.06 | 0.10 | 0.96 | 61 |
| lmr800 1x | 1 | after | not real time | 13/13 (13) | 2.252 | 0 | 0.67 | 0.65 | 0.010 | 0.14 | 0.16 | 0.03 | 0.10 | 0.96 | 61 |
| lmr800 1x | 2 | before | not real time | 12/13 (12) | never | 10 | 0.93 | 0.89 | 0.017 | 0.34 | 0.11 | 0.06 | 0.10 | 0.96 | 69 |
| lmr800 1x | 2 | after | **real time** | 13/13 (13) | 2.755 | 0 | 0.53 | 0.51 | 0.009 | 0.11 | 0.14 | 0.03 | 0.10 | 1.00 | 70 |
| lmr800 1x | 3 | before | not real time | 13/13 (13) | 8.042 | 14 | 0.87 | 0.84 | 0.017 | 0.25 | 0.09 | 0.06 | 0.09 | 0.96 | 72 |
| lmr800 1x | 3 | after | **real time** | 13/13 (13) | 2.252 | 0 | 0.61 | 0.59 | 0.009 | 0.13 | 0.15 | 0.03 | 0.11 | 1.00 | 73 |
| lmr800 2x | 1 | before | **real time** | 13/13 (13) | 4.797 | 0 | 1.05 | 1.01 | 0.018 | 0.25 | 0.11 | 0.05 | 0.20 | 1.00 | 70 |
| lmr800 2x | 1 | after | **real time** | 13/13 (13) | 1.252 | 0 | 0.79 | 0.77 | 0.010 | 0.15 | 0.16 | 0.03 | 0.21 | 1.00 | 72 |
| fm_sweep 0.5x | 1 | before | **real time** | 20/20 (20) | 7.471 | 0 | 0.39 | 0.36 | 0.012 | 0.16 | 0.07 | 0.05 | 0.05 | 1.00 | 71 |
| fm_sweep 0.5x | 1 | after | **real time** | 20/20 (20) | 5.641 | 0 | 0.27 | 0.25 | 0.007 | 0.09 | 0.06 | 0.04 | 0.05 | 1.00 | 72 |
| fm_sweep 1x | 1 | before | **real time** | 20/20 (20) | 4.726 | 0 | 0.53 | 0.51 | 0.009 | 0.20 | 0.07 | 0.08 | 0.10 | 1.00 | 67 |
| fm_sweep 1x | 1 | after | **real time** | 20/20 (20) | 4.726 | 0 | 0.39 | 0.38 | 0.007 | 0.14 | 0.06 | 0.04 | 0.10 | 1.00 | 67 |
| fm_sweep 1x | 2 | before | **real time** | 20/20 (20) | 4.726 | 0 | 0.51 | 0.50 | 0.009 | 0.22 | 0.07 | 0.05 | 0.10 | 1.00 | 69 |
| fm_sweep 1x | 2 | after | **real time** | 20/20 (20) | 4.001 | 0 | 0.40 | 0.38 | 0.007 | 0.15 | 0.06 | 0.04 | 0.11 | 1.00 | 73 |
| fm_sweep 1x | 3 | before | **real time** | 20/20 (20) | 4.193 | 0 | 0.46 | 0.44 | 0.009 | 0.17 | 0.06 | 0.06 | 0.10 | 1.00 | 72 |
| fm_sweep 1x | 3 | after | **real time** | 20/20 (20) | 4.043 | 0 | 0.36 | 0.35 | 0.007 | 0.13 | 0.05 | 0.04 | 0.10 | 1.00 | 71 |
| fm_sweep 2x | 1 | before | **real time** | 20/20 (20) | 3.001 | 0 | 0.63 | 0.61 | 0.009 | 0.22 | 0.08 | 0.05 | 0.21 | 1.00 | 69 |
| fm_sweep 2x | 1 | after | **real time** | 20/20 (20) | 3.001 | 0 | 0.51 | 0.49 | 0.008 | 0.16 | 0.06 | 0.04 | 0.20 | 1.00 | 69 |
| lte700 0.5x | 1 | before | **real time** | 6/6 (6) | 9.254 | 0 | 0.46 | 0.44 | 0.003 | 0.13 | 0.23 | 0.03 | 0.05 | 1.00 | 73 |
| lte700 0.5x | 1 | after | **real time** | 6/6 (6) | 5.713 | 0 | 0.32 | 0.30 | 0.003 | 0.05 | 0.14 | 0.07 | 0.05 | 1.00 | 73 |
| lte700 1x | 1 | before | **real time** | 6/6 (6) | 4.715 | 0 | 0.48 | 0.37 | 0.003 | 0.04 | 0.17 | 0.06 | 0.11 | 1.00 | 71 |
| lte700 1x | 1 | after | **real time** | 6/6 (6) | 3.8 | 0 | 0.49 | 0.48 | 0.003 | 0.09 | 0.16 | 0.05 | 0.10 | 1.00 | 72 |
| lte700 1x | 2 | before | **real time** | 6/6 (6) | 4.614 | 0 | 0.49 | 0.38 | 0.003 | 0.04 | 0.16 | 0.07 | 0.11 | 1.00 | 72 |
| lte700 1x | 2 | after | **real time** | 6/6 (6) | 2.886 | 0 | 0.51 | 0.50 | 0.003 | 0.04 | 0.13 | 0.06 | 0.11 | 1.00 | 71 |
| lte700 1x | 3 | before | **real time** | 6/6 (6) | 3.985 | 0 | 0.49 | 0.41 | 0.003 | 0.08 | 0.17 | 0.06 | 0.11 | 1.00 | 72 |
| lte700 1x | 3 | after | **real time** | 6/6 (6) | 3.717 | 0 | 0.42 | 0.41 | 0.003 | 0.05 | 0.13 | 0.05 | 0.10 | 1.00 | 72 |
| lte700 2x | 1 | before | **real time** | 6/6 (6) | 2.366 | 0 | 0.60 | 0.50 | 0.003 | 0.05 | 0.19 | 0.06 | 0.20 | 1.00 | 68 |
| lte700 2x | 1 | after | **real time** | 6/6 (6) | 1.72 | 0 | 0.44 | 0.43 | 0.003 | 0.05 | 0.15 | 0.06 | 0.18 | 1.00 | 71 |
