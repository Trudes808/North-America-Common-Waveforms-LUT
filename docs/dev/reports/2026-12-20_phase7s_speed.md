## Phase 7S report: stages 2/3 speed, batched stage 1 in the live loop, live mode at real time, ledger clutter

**Where the work is**
- Branch `phase7s-speed` in `/home/sat3737/Documents/NACW-LUT-phase7s-speed`, HEAD `fc9fa43`. Not pushed. `main` was not touched.
- Main `9dc6037` (per-box labels) is merged in `8a6e024`. It merged cleanly, and every final suite ran after the merge.
- Scratch is under `/tmp/claude-1072903897/s/319337503655/scratchpad/p7s/`. Every path below is relative to it.

### 1. Live mode at 1x real time

**How it was run**
- Command: `tools/evaluate_live_realtime.py --band fm_sweep lte700 ism100 lmr800 --budgets 0.5 1 2 --loops 10`.
- Code: commit `7df49e1`. That is the final live code; the later commits change only docs, the uplink memo size and the bench tool, and the merge is file-mode only.
- Each band was played 10 times as continuing stream time: 10 s, and 5 s for the 100 MSps capture.
- Stage 1 used the batch engine on CuPy.
- The reference ledger is the same band at 1000x with unbounded credit, 3 loops.
- "Reference reached" counts the reference's verified and confirmed channels that the run held at the same level.

**Machine conditions**
- Load average 7.4–9.9. My own real-capture, synthetic and negative suites were running at the same time.
- The GPU was shared with those suites and one other agent's pytest.

**Results.** Fractions are shares of the stream time. "Checks" are spot checks plus their verifier.

| band | 1x verdict | work / stream | stage 1 | stages 2/3 | checks | split + children | siblings + follow-ups | reference reached at 1x | all reached by | median / worst s from first sighting: candidate · verified · confirmed | 0.5x | 2x |
|---|---|---:|---:|---:|---:|---:|---:|---|---|---|---|---|
| FM sweep | **real time** (just) | 0.91 | 0.29 | 0.47 | 0.10 | 0 | 0.05 | 20/20 | 9.98 s | 0.75/2.89 · 1.13/3.00 · 2.98/4.60 | 14/20 | 20/20 by 4.7 s |
| 700 MHz downlink | **real time** | 0.55 | 0.05 | 0.26 | 0.10 | 0 | 0.14 | 5/5 | 2.89 s | 1.52/1.60 · 1.52/1.52 · 2.24/2.87 | 3/5 | 5/5 by 1.9 s |
| 2.4 GHz at 100 MSps | **not real time** | 0.88 | 0.40 | 0.34 | 0 | 0 | 0.13 | 15/98 | never | 2.79/4.92 · 3.42/4.00 · 1.71/4.66 | 9/98 | 39/98 |
| LMR 800, splitting on | **not real time** at 1x | 0.89 | 0.32 | 0.03 | 0.09 | 0.40 | 0.05 | 12/13 | never | 0/1.0 · none · 2.0/2.0 | 9/13 | 13/13 by 5.0 s |

**Backlog over time and what is pending when the stream ends (1x)**
- **FM:**
  - Unmeasured entries go 14 → 17 → 0 by 6.6 s. Entries waiting for a longer window clear by 9.1 s.
  - Nothing is pending at the end.
  - Still queued: 15 coexisting-waveform probes (HD Radio, SAME) and 39 spot checks.
- **700 MHz:**
  - A peak of 48 unmeasured entries at 0.9 s is measured in one batch; the queue is 0 from 1.7 s.
  - Nothing is pending at the end.
- **2.4 GHz at 100 MSps:**
  - 362 unmeasured entries at 0.45 s, still 352 at 5 s.
  - At the end: 352 unmeasured (intake is behind), 8 measured and due but not worked for lack of budget, 2 waiting in back-off.
- **LMR 800:**
  - Unmeasured entries peak at 37 and are 0 by 4.2 s.
  - From 5.8 s, 14–29 split sub-channels wait for work.
  - At the end: 13 sub-channels due but not worked, 1 unmeasured.
  - The missing channel is the DMR repeater at 859.89 MHz.
  - At 2x all 13 are reached, but about 30 sub-channels of no-candidate boxes are still queued, so my tool's strict verdict is "not real time".

**Effect of the batched stage 1.** Same code at 1x, but with legacy stage 1 and legacy band cutting, load 7–8 (`rt3_legacy/`):

| band | reference reached, legacy | stage 1, legacy | stage 1 per entry: legacy → batched |
|---|---|---|---|
| FM | 10/20 | 0.52 of the stream | 0.29 → 0.09 s |
| 700 MHz | 3/5 | 0.59 | 2.96 → 0.12 s (9 MHz boxes) |
| LMR | 0/13 | 0.61 | 0.11 → 0.03 s |

**The verdicts depend on machine load.**
- A run at load 33–55 (`rt2/`, before the last two live changes) was real time only for FM at 2x.
- The cause: BLAS-heavy stages slow down sharply when 20 OpenBLAS threads contend.
- Measured on this machine at load 49, a batch of eight 291×291 solves took:
  - 3.7 ms with 1 thread;
  - 16.7 s with 20 threads.
- In the UHF TV capture the ATSC demodulator took 3.7 s on a quiet machine and 56–99 s at load 20–30.
- `OPENBLAS_NUM_THREADS=1` brought it to 10 s at load 45, with the pinned rows unchanged.
- The solution bits do differ between thread counts (about 7e-18), so this is a deployment setting I recommend. I did not change any code default for it.

**Largest remaining cost per band, and what would remove it**
- **2.4 GHz at 100 MSps: stage-1 intake.**
  - About 370 distinct new box shapes arrive in the first 0.5 s, at 0.07–0.14 s each.
  - Batches are grouped by decimation and length: 64 entries fell into 59 groups.
  - Each GPU group costs about 45–70 ms, mostly kernel launches.
  - Fixes, any of:
    - a ragged batch: one launch sequence over windows of different lengths and decimations, with per-row valid lengths;
    - a fixed measurement window per decimation class;
    - clustering new boxes per hop channel before measuring them.
  - After that, the BR/EDR and LE-data searches cost 0.5–1.5 s of work per second of signal.
- **LMR 800: split sub-channels.**
  - They take 0.40 of the stream at 1x; each child is measured and laddered.
  - Fix: rank children by raster likelihood, and stop a parent's children after several are dropped in a row.
- **FM: stage 2/3, at 0.47 of the stream.**
  - `fm_broadcast` verify spends its time in SciPy `upfirdn` on the host.
  - On the GPU it would be cheap, but the floats would change; see section 4.

### 2. Benchmark of stages 2 and 3 (part 1), before and after

`tools/bench_ladder.py` runs exactly what `tests/test_real_captures.py` runs. Per capture it records:
- seconds of measurement, ladder (stages 2/3) and box labelling (a separate line, as the coordinator asked);
- per waveform and stage (verify or demodulate): calls, how many actually ran, own seconds, and seconds of signal cut;
- whether the pinned rows are reproduced, including the box summary after the merge.

**Before** (main `5b4afcd`, quiet machine at load 0.4–4, GPU free; `bench/before.md`):

| engine | measurement | ladder | total |
|---|---|---|---|
| batch-cupy | 70.9 s | 245.7 s | 321.2 s |
| batch-numpy | 757.1 s | 268.7 s | 1030.2 s |

- The pinned rows were reproduced in all 18 runs.
- Top costs (batch-cupy):

  | capture | waveform / stage | seconds |
  |---|---|---|
  | 100 MSps 2.4 GHz | BLE data verify | 32.5 |
  | narrow 2.4 GHz | BR/EDR verify | 31.6 |
  | 700 MHz | LTE verify | 28.8 |
  | 700 MHz | NR verify | 26.1 |
  | 100 MSps 2.4 GHz | BR/EDR verify | 24.5 |
  | 850 MHz uplink | NR uplink verify | 17.9 |
  | narrow 2.4 GHz | BLE data verify | 17.0 |
  | 850 MHz uplink | LTE uplink verify | 8.0 |
  | 100 MSps 2.4 GHz | Wi-Fi OFDM verify | 7.2 |

**After.** Base and branch were run back to back on each capture so both saw the same load, batch-cupy. Pinned rows were reproduced in every run.

| round | load | ladder before → after | speed-up |
|---|---|---|---|
| (a) pre-merge branch vs `5b4afcd` | 6–26 | 376.2 → 284.8 s | 1.32x (1.48x without UHF TV) |
| (b) merged branch vs `9dc6037` | 10–73 | 592.7 → 422.2 s | 1.40x |

- In round (a), UHF TV's ATSC demodulator spent 86 s in both trees on BLAS contention at load 26; without that capture the ladder goes 285.3 → 193.0 s.
- In round (b), box labelling took 2.21 → 2.92 s. It is pure Python and noise-level; its own line is in the table.

Per capture, round (b), seconds of ladder:

| capture | before | after |
|---|---|---|
| FM | 7.2 | 5.5 |
| 700 MHz | 69.3 | 51.7 |
| ISM 900 | 3.8 | 4.1 |
| UHF TV | 72.5 | 60.8 |
| 5 GHz ch36 | 1.7 | 1.9 |
| 850 MHz uplink | 32.9 | 19.4 |
| narrow 2.4 GHz | 118.5 | 78.6 |
| 100 MSps 2.4 GHz | 286.7 | 200.1 |

On the 100 MSps pair the branch ran at load 73 and the base at 30.

Per waveform, round (a), same load per pair. Call counts are unchanged in every row.

| capture | waveform / stage | before s | after s |
|---|---|---:|---:|
| 700 MHz | lte_downlink verify | 32.6 | 9.8 |
| 700 MHz | lte_downlink demod | 2.5 | 1.2 |
| 700 MHz | nr_fr1_dl verify | 35.5 | 36.7 |
| 850 MHz uplink | nr_ul + lte_ul verify | 36.2 | 20.0 |
| narrow 2.4 GHz | bluetooth_classic verify | 40.6 | 22.8 |
| narrow 2.4 GHz | bluetooth_classic demod | 5.5 | 2.7 |
| narrow 2.4 GHz | bluetooth_le_data verify | 23.0 | 14.8 |
| 100 MSps 2.4 GHz | bluetooth_le_data verify | 33.2 | 22.1 |
| 100 MSps 2.4 GHz | bluetooth_classic verify | 24.7 | 16.2 |
| 100 MSps 2.4 GHz | bluetooth_classic demod | 3.0 | 1.7 |
| UHF TV | atsc_tv demod | 86.1 | 85.8 |
| others | | within noise | |

Files: `cmp/table_cupy.md` (round a), `cmp2/table_cupy.md` (round b), logs with the load at each run in `cmp*/cmp.log`.

### 3. What changed for each gain

Every change is exact: the pinned rows are identical, and `tests/test_speed_exact.py` compares each fast path with the one it replaces.

- **`0632056`, LTE downlink**
  - `lte_candidates` spent most of its time in `scipy.signal.welch`, which SciPy 1.18 runs one segment per Python iteration.
  - The new `spectral.scipy_welch_twosided` processes the same segments in batches and gives bit-for-bit the same output. It checks itself against SciPy on first use and falls back to SciPy otherwise.
  - New `core/memo.py`: the carrier centres of a box, the LTE verifier result and the LTE demodulator result are kept per recording and emission. LTE-M previously re-ran the whole LTE search and MIB decode.
- **`077efaa`, BR/EDR**
  - The sliding-window syndrome search runs on the GPU when there is one, through `window_code.integer_xp`. It is integer arithmetic, so the result is identical.
  - Functions touched: `bluetooth_classic.search`, `window_code.integer_xp` (new).
- **`ba2fcda`, LE data**
  - `le_phy.crc_init_from` processes eight bits per step from a table. It was 12 s on the 100 MSps capture; the bitwise loop stays as `crc_init_from_bitwise` and the test compares both.
  - The 16-bit preamble search in `le_phy.le_packets` runs on the GPU.
- **`6eca693` and `7a8cd7f`, uplink**
  - `uplink_rx.cut` and the new `uplink_rx._segments` let LTE uplink and both NR uplink numerologies share one cut and one segment search per track.
  - Before, `find_segments` ran 1200 times and took 21.4 of the uplink front ends' 22.7 s.
- **`ecfe86c`, `sync.slice_all_phases`**
  - The mid-bit means come from a strided view instead of an index gather: 2.2x on that function, bit-identical.
  - This is likely the main source of the BR/EDR demodulator gain.
- **Live loop: `c08a0c0`, `05b208f`, `119ce5d`**
  - `measure_batch.measure_windows` measures each track on its own window with a per-row window start.
  - The scheduler batches the new entries of a step together.
  - Windows are lengthened to a 4–7 × 2^k grid, at most 25 % longer.
  - Groups of at most 2 windows and 2^17 samples run on the host from bands cut on the GPU.
  - A warm-up pass runs before the stream.
  - An entry measured ahead in a batch is used as measured.
  - Batch size follows the available credit.
  - cuFFT plan cache raised from 16 to 256.
  - The replay cuts stage-2/3 bands from the channelizer. The legacy cutting recomputed 1M-point FFTs on the CPU every loop: 1.7 of 2.9 s of stage 2/3 on sweep FM.
- **`65888c9`, live checks capped**
  - Spot checks and child checks take at most 10 % of the budget.
  - On LMR at 2x they had taken 1.03× the stream, and splitting never ran: 0/13 channels. After the change, 13/13.
- **`7df49e1`, live retries**
  - A verified entry that is waiting to confirm retries only its verified waveform.
  - Before, NR (7–27 s per second of signal) ran on every later LTE attempt.

### 4. Tried, and did not help or was not done
- **NR PSS statistic accumulated in place (`46ccd3b`):** exact, but no measurable gain. NR verify is still the 700 MHz capture's largest cost at about 36 s.
- **GPU stage 1 for single small live windows:** slower than NumPy (51 vs 24 ms for a 22 ms window) and than legacy (38 ms). Hence the rule that sends groups of at most two small windows to the host.
- **Window grid:** merged few groups (14 → 12 for 24 FM windows), because the decimation differs from box to box.
- **Warm-up:** the first batch still pays about 0.4 s of module loading.
- **cuFFT plan cache:** about 6 % on 100 MSps batches.
- **Running stages 2/3 on the GPU:** not done. The file pipeline hands them host arrays, and device arrays change floats in the last bits. log10 Pfa and counts are pinned exactly, so it cannot be done without re-pinning.
- **Lower BLAS thread count:** not exact (see section 1). Left as a deployment recommendation.

### 5. Ledger clutter (part 5, commit `31c3565`, figure `71e294e`)

**Why the fragments were not explained**
- An LTE entry's channel is the verifier's 1.08 MHz sync band.
- Fragments elsewhere in the carrier fail that channel rule, and the 15 % width rule.
- Their own descriptors (cw or fsk measured on a 100 kHz piece of OFDM) contradict the carrier's.

**The fix**
- A verified LTE, NR or ATSC entry keeps the carrier's occupied band in `Entry.carrier`. For LTE that band comes from:
  - the MIB's RB count, else
  - the occupied block of the spectrum, measured with the new `lte_downlink.occupied_block` at 3 dB over the floor, else
  - the detector box.
- The 1.08 MHz channel is left alone, so spot checks and coexisting-waveform probes behave as before.
- Any box inside the carrier band is the carrier:
  - it is explained at the gate (`Ledger.carrier_match`);
  - the novelty test gets a new relation, "carrier";
  - unknown entries already inside the band are folded in when the carrier verifies or settles, or when they are about to be parked.
- Wi-Fi is excluded, because Bluetooth and 802.15.4 share its channels.

**Results**
- 700 MHz, 3 loops: 58 parked fragments → 0. All 172 boxes are explained by a settled entry. Loop 3 needs no attempt. The 3 file rows are the same.
- One change to note: the LTE-M probe on the weak 5 MHz cell is now absent after 3 probes. Earlier runs had it verified on a 22-bit check. The carrier now settles earlier, so the probes see other windows.
- **Absorption:** the novelty evaluator was not re-run. Its entries carry no carrier band, and the synthetic mixtures have no licensed carriers, so its numbers cannot change.

**Split children**
- Every 50th sighting of a split parent measures one settled child's channel, and runs that child's verifier when the channel is on.
- Two misses in a row re-open the child.
- LMR, 4 loops: 3 checks, 3 found the child, 13 confirmed as before. Before I gated the check on the channel being on, idle P25 voice channels had caused false re-opens.

**2.4 GHz: not fixed**
- About 100 parked unknowns. 76 lie inside verified Wi-Fi channels, but 63 of those are narrower than 3 MHz, i.e. Bluetooth-like and not to be absorbed.
- Of the 13 at 3 MHz or wider, a few are OFDM fragments rejected by a class contradiction against the Wi-Fi entry's first-box class ("fm", "am" or "psk").
- A fix would compare a fragment with the waveform's class rather than the entry's first measurement.

**Figure**
- `docs/figures/stages_live.jpg` and `stages_live_lmr800_split.png` were regenerated with the same settings as `03b4b69`. I opened both.
- FM, 2.4 GHz and LMR look as before within a few entries.
- `tools/plot_spectrograms.py` now draws a carrier over its band.
- No identities appear in the figures or in this report.
- Scripts and panels are in `figD/`.

### 6. Suites (after the merge unless noted)

| suite | result |
|---|---|
| fast suite (GPU on) | 1625 passed, 1077 deselected (pre-merge: 1597 passed) |
| real captures, `NACW_SLOW_REAL=1`, legacy, batch-numpy and batch-cupy, with box summaries | **28 passed** (66 min, load 4–70); 0 fallbacks asserted |
| synthetic, 189 captures | legacy passed (in the full run, stopped after it to run the others in parallel), batch-numpy passed, batch-cupy passed |
| negative sets + box negative sets, `-m "slow or not slow"` | **1085 passed, 1 skipped**, with `OPENBLAS_NUM_THREADS=4` (pre-merge: 1018 passed, 1 skipped) |
| live tests | 78 passed; both pinned replays pass on batch-cupy, and pre-merge also on batch-numpy and legacy |

- I stopped a 20-thread negative run (`suites/negative_20threads_stopped.log`, 7 % after 27 min) and re-ran it with 4 threads. Those tests check outcomes, not values.

Logs: `suites/*.log`.

### 7. Files changed
- **New:**
  - `nacw/core/memo.py`
  - `tools/bench_ladder.py`
  - `tools/evaluate_live_realtime.py`
  - `tests/test_speed_exact.py`
- **Changed:**
  - `nacw/core/dsp/spectral.py`, `sync.py`, `fec/window_code.py`, `ble/le_phy.py`, `lte/uplink_rx.py`, `nr/ssb.py`
  - `nacw/stage1_lut/measure_batch.py`
  - `nacw/stage2_verify/waveforms/lte_downlink.py`, `bluetooth_classic.py`
  - `nacw/stage3_demod/waveforms/lte_downlink.py`
  - `nacw/pipeline/scheduler.py`, `ledger.py`, `replay.py`
  - `tools/plot_spectrograms.py`
  - `docs/PLAN.md` section 3.6
  - tests in `test_measure_batch.py`, `test_live_scenario.py`, `test_live_scheduler.py`, `test_live_ledger.py`
  - the two live figures
- No baseline was re-pinned.

### 8. Not finished
- 2.4 GHz at 100 MSps is far from real time; the fix is ragged batches for stage 1.
- LMR 800 is not real time at 1x, because of the split children.
- The 2.4 GHz parked unknowns are not fixed.
- NR verify got no gain.
- ATSC's BLAS threading is left as a recommendation only.
- Stages 2/3 still run on the host.
- A batch-numpy before/after pair was not run back to back (only batch-cupy). The ladder code is the same on both engines, apart from band cutting.
- The real-time numbers carry the load noted above.

---

## Round 2: intake on busy bands, ranked split children, BLAS threads, identity-linked Bluetooth, Wi-Fi fragments, LTE-M probe window

**Where the work is**
- Same branch, on top of main `60f76e4` (merged at the start of the round, fast-forward). Commits `66137c9` … `4165188` plus this report; not pushed.
- Scratch paths below are relative to `/tmp/claude-1072903897/s/319337503655/scratchpad/p7s/`.
- In file mode no stage is skipped on the stage-1 SNR any more (6G), so every "before" of this round was re-taken on main `60f76e4` (`base3/`).

### R1. Live mode at 1x real time, this tree

**How it was run:** `tools/evaluate_live_realtime.py --band fm_sweep lte700 ism100 lmr800 --budgets 0.5 1 2 --loops 10`, batch engine on CuPy.
- Code: `4165188`, the final live code (`rt_r2c/`). The references (1000x, 3 loops) were recomputed on this tree (`rt_r2b/`) and reused with `--reference-from`.
- Load 4.7–6.9; my real-capture suite was still running on the GPU.
- The 1x column was then run three more times at load 2.9–3.7 (`rt_r2c_rep1..3/`).

| band | 1x verdict (table run) | work / stream | stage 1 | stages 2/3 | checks | split + children | siblings + follow-ups | reference reached at 1x: table run; repeats | 0.5x | 2x |
|---|---|---:|---:|---:|---:|---:|---:|---|---|---|
| FM sweep | **real time**, 20/20 by 7.9 s | 0.83 | 0.16 | 0.39 | 0.11 | 0.05 | 0.12 | 20/20; 20/20, 20/20, 20/20 (all real time, by 7.7–7.8 s) | 15/20 | **real time**, 20/20 by 3.2 s |
| 700 MHz downlink | not real time | 0.93 | 0.16 | 0.66 | 0.11 | 0 | 0 | 3/6; **6/6 by 9.9 s**, **6/6 by 7.9 s** (both real time), 3/6 | 2/6 | 4/6 |
| 2.4 GHz at 100 MSps | not real time | 0.67 | 0.20 | 0.34 | 0 | 0 | 0.12 | 24/100; 12, 13, 31 | 9/100 | 48/100 |
| LMR 800, splitting on | not real time (children still queued) | 0.91 | 0.25 | 0.12 | 0.09 | 0.40 | 0.05 | 12/13; **13/13, 13/13, 13/13** (by 8.0–9.0 s) | 7/13 | **real time**, 13/13 by 5.0 s |


- **The references grew.** 700 MHz has 6 channels (the weak 731.5 MHz carrier's LTE-M entry now verifies, item 6). 2.4 GHz has 100 (98 in round 1; item 3).
- **Round 1 at 1x** (load 7–10): FM 20/20 real time, 700 MHz 5/5 real time, 2.4 GHz 15/98, LMR 12/13.
- **This round at 1x:**
  - FM: real time in 4 of 4 runs.
  - 700 MHz: all 6 channels and real time in 2 of 4 runs. The other two stop at 3/6: the three LTE-M siblings are not probed in time.
  - LMR: all 13 in 3 of 4 runs, against 12/13 in round 1; my tool still says "not real time" because sub-channels of no-candidate boxes stay queued.
  - 2.4 GHz: 12–31 of 100.
- **Run-to-run spread is large.** The live loop is budgeted in wall-clock seconds, so which entry is measured or attempted first depends on the machine.
  - The 700 MHz runs that stop at 3/6 measured 54–55 entries, against 4–15 in the good runs. These are carrier fragments measured before their carrier settled; they are laddered with LTE and NR and then parked.
  - Two earlier tables on intermediate code are kept for comparison:
    - `rt_r2/` (`499f845`, unbounded minimum batch): FM 19/20, 700 MHz 3/6, 2.4 GHz 18/100 (2x 40), LMR 12/13 at 1x;
    - `rt_r2b/` (`238225d`, debt bound at the average cost per entry): 2.4 GHz 2x fell to 28/100.
  - The changes between them are in R2.
- 700 MHz 2x missed the 751 MHz carrier in the table run: two failed attempts parked it as a candidate, with credit to spare. In `rt_r2b` (and in round 1) 2x reached everything. A parked entry is not retried; spot checks only re-open what they see change.

### R2. Item 1: stage-1 intake on busy bands

**What the intake costs (100 MSps, first loop):** 370 new entries, 107 measurement groups over 15 decimation pairs, 245 M wide samples (the 30 largest entries hold half; the largest 25 M). Per entry on the host: `_track_of` 1.5 ms (of which `iq_features` 1.45 ms), `decide_v2` 0.14 ms. The GPU groups cost 45–70 ms each, mostly launches.

**Options measured** (`scripts/intake_variants.py`, all 370 entries in one call, load 14–27):

| window policy | groups | seconds | ms / entry | look-up labels moved (of 370) |
|---|---:|---:|---:|---:|
| round 1 (4–7 × 2^k grid, no cap) | 107 | 11–18 | 31–49 | – |
| **2^k samples of the measured band, floor 4096, cap 2^20 (adopted)** | 75 | 7.5 | 20 | 38 |
| fixed 2^16 | 41 | 3.0 | 8 | 55 |
| fixed 2^17 | 49 | 3.8 | 10 | 62 |

- **Adopted (`66137c9`):** each window is 2^k samples of the band it measures (at the measurement's decimation), ending where it ended; floor 4096, cap 2^20 (`LiveConfig.measure_windows="pow2"`, `measure_min_samples`, `measure_max_samples`; `scheduler.pow2_window`). Windows of one decimation now share lengths, so they share groups. `"grid"` keeps round 1's windows.
- **Batches of at least 32:** a step measures at least `measure_min_batch` = 32 unmeasured entries when any wait, even past its credit; the overrun is paid from later credit. Waiting for a minimum batch instead stalled whole steps (work fell to 0.23–0.41 of the stream) and was reverted.
- **The debt bounded, fragments left to fold (`238225d`, after the first table run):** the first table run showed two costs of that debt.
  - Under load a batch of 32 took 2–5 s, and the stream waited for it. FM at 1x had a 4.75 s overrun with nothing measured for 4 s; a 2.4 GHz repeat had credit at −4.9 s after 0.9 s.
  - It measured carrier fragments before their carrier settled (700 MHz: 47 fragments at 2.5–3.3 s, each laddered with LTE and NR, then parked, and the LTE-M probes starved).
  - The minimum batch is now bounded to `measure_max_debt_s` = 1.0 s of debt at what **bulk** batches (16 or more entries) cost per entry (`CostModel.stage1_bulk_s`, `4165188`); before any bulk batch the minimum is taken whole, once.
    - A first version bounded it at the average cost per entry of all batches (`238225d`, 0.5 s). Small batches cost several times more per entry (0.118 s against 0.02–0.04 s in bulk), so every batch stayed small, and 2.4 GHz at 2x fell from 40 to 28 of 100.
  - Past the credit, a box inside a measured pending entry of CANDIDATE or better is not taken (`measure_debt_skip_inside`): it waits, and is folded for free when the carrier settles. This did not stop the 700 MHz runs that measure 54 entries: most of those are measured within the credit, before the carrier itself has been measured.
- **The gate:** `submit` (the novelty gate, which runs before any measurement and is **not charged to the budget**) cost 3.05 s per 5 s of stream on 2.4 GHz at 100 MSps (2x, 19 690 detections, 155 µs each). Every detection scanned every entry's span, recomputed from its footprints, and every entry for a carrier band. `Entry.span()` now caches the span until a footprint or the channel changes, and `carrier_match` skips entries without a carrier band: 1.65 s (84 µs each), same results. It is still a third of the stream on that band, outside the budget; an interval index over the entries would remove most of the rest.
- **Ragged batch: not built.** By estimate it would take 107 → 15 groups (one per decimation pair), about 40 % of the intake, and needs per-row valid lengths through about 20 primitives of `measure_batch`. The capped power-of-two windows give a similar share (−30 % of the groups, −40–60 % of the seconds) without touching the measurement.
- **Clustering per hop channel: measured, not adopted.** Clustering new boxes by 1 MHz raster and width class (×1.5) leaves 328 of 370 (−11 %). Raster alone gives 85 clusters, but puts BLE, BR/EDR and Wi-Fi fragments of one MHz into one measurement, which would give them one descriptor.

**Same descriptor per box?**
- The batched measurement of a window still equals `measure_track` on that window within `test_measure_batch.py`'s tolerances: that test passes on both engines (suites below), and the new test `test_pow2_windows_end_where_they_ended_and_share_lengths` covers the windows.
- What moves is the window: power-of-two windows are 1.13–1.62× longer (median), so the descriptors differ from round 1's for the same box. Against round 1's windows, per band (`r2_moved/`):

  | band | entries | look-up label moved | novelty parameters contradict |
  |---|---:|---:|---:|
  | FM sweep | 31 | 0 | 1 |
  | 700 MHz | 64 | 1 (`signal` → `cellular_downlink_700`) | 4 |
  | LMR 800 | 54 | 0 | 3 |
  | 2.4 GHz 100 MSps | 370 | 38 (15 `signal` → Bluetooth, 23 Bluetooth → `signal`) | 32 |

**End to end, 2.4 GHz at 1x** (reference from round 1, loads 12–30): round 1 10/98; power-of-two 14; plus batches of 32, 15 (load 30); fixed 2^16 plus batches of 32, 22 (load 30). Final code: 24/100 in the table run and 12, 13, 31 in three repeats; at 2x 48/100 (round 1 39/98).

**Not met:** intake does not keep up at 1x on the 100 MSps capture. About 350 entries are still unmeasured after 5 s. At about 20 ms per entry the first 0.5 s of this band holds about 7 s of stage-1 work. Keeping up needs either a ~10× cheaper intake, or not measuring every new box shape: for example one box per hop channel and width class per frame, the rest waiting for the novelty test against what that one gave.

### R3. Item 2: split sub-channels on LMR 800 (`536ad35`)

- A split parent's children are worked in order: on the waveform's raster first, then by energy (the split's `energy_db` plus 10 × on-time share). The backlog gives children a priority between entries and parked work.
- After `child_stop_after` = 3 children of one parent are dropped in a row (none verified in between), its remaining pending children are dropped (`children_stopped`). A verified child resets the count.
- `split_share` (splits run ahead of other work) is in the code, off by default: at 0.05 LMR at 1x reached 0/13, because the children starved stage 1.
- **Result (final code):**
  - 1x: 12/13 in the table run (the DMR repeater child missing: its parent is split late), **13/13 in all three repeats** (by 8.0–9.0 s). 8–17 children are still due when the stream ends, so the tool's strict verdict stays "not real time". 26–43 children were dropped per run.
  - 2x: **13/13 by 5.0 s and real time, nothing pending at the end** (round 1: 13/13 at 2x with about 30 sub-channels still queued). 57 children were dropped.

### R4. Item 5: BLAS threads (`11a2269`)

**Where the small solves are:** the ATSC equaliser (`vsb_eq.equalize`, batches of 291×291 solves), the 802.11b equaliser (`dsss_cck`, one solve per burst), and a small product per trellis step in `viterbi_batch._forward_numpy` (B×n @ n×2S, Wi-Fi OFDM and others). Measured at load 46:

| call | 20 threads | 1 thread | result |
|---|---:|---:|---|
| (512×2) @ (2×128), per Viterbi step | 2.87 ms | 19 µs | bit-identical |
| (2048×3) @ (3×128) | 2.60 ms | 98 µs | bit-identical |
| (40×62) @ (62×336) | 313 µs | 131 µs | bit-identical |
| 8 × 291×291 solve (round 1, load 49) | 16.7 s | 3.7 ms | differs by about 7e-18 |

**The bound, in code:** `nacw/core/blas.py` `blas_threads(n)` sets the thread count of both OpenBLAS copies in the process (NumPy's `scipy_openblas64_` and SciPy's `scipy_openblas`, found in `/proc/self/maps`) through their own exported `*_set_num_threads` setters with ctypes, and restores it afterwards (8 µs per enter/exit). Nothing is installed (`threadpoolctl` is not in the venv). It wraps:
- `cascade.run_stages` (every verifier and demodulator the ladder runs, file and live);
- the live loop's direct verifier calls (spot checks, split checks) and the identity-linked searches;
- `vsb_eq.equalize` and the DSSS solve on NumPy (also for the CLI and tools);
- `viterbi_batch._forward_numpy`.

**Rows:** the products are bit-identical across thread counts. The solves differ in the last bits, but no pinned cell moves. With the bound in place: UHF TV pinned rows OK; the real-capture suite (28 passed, three engines), the synthetic suite (three engines) and the negative sets all pass; the benchmark reproduced the pinned rows in all 18 runs. **No cell moved.**

**Timing:** UHF TV, batch-cupy, back to back: ATSC demodulator 597.5 s on main `60f76e4` (load 37) → 27.1 s on this tree (load 55); ladder 614.5 → 45.7 s. The whole before/after benchmark is in R8.

### R5. Item 3: identity-linked Bluetooth evidence in the live loop (`37316b0`)

**What it does** (`LiveClassifier._learn_identities`, `LiveClassifier._linked`; `LiveConfig.identity_links`, `linked_ungated`, both on):
- After every attempt, the identities its results confirm are kept in memory with the entries that confirmed them (a BR/EDR piconet's LAP, an LE link's access address with its CRCInit). They are never written to the ledger, a report or a figure.
- An attempt that verified nothing of an identity-linked waveform, while other entries have confirmed identities of it, is re-scored as file mode does (`pipeline.boxes._linked`): the events of known identities get `Verifier.bound_linked` + log10 2; with a verified figure the demodulator runs, and `Demodulator.check_linked` gives the integrity bits − 1. An entry never vouches for itself.
- **Found while measuring:** in the live loop the re-scoring almost never had anything to score. Of 56 BR/EDR attempts on the narrow capture (1000x), 19 verified on their own, 21 were skipped on the stage-1 SNR (0–1 dB against the 3 dB gate) and 16 found no access code; none had events of a known LAP to re-score. Live mode keeps the SNR gate that 6G removed from file mode, and in a busy band the floor beside a box is often another emitter. So a waveform skipped on the stage-1 SNR is now searched again without the gate first, **only when identities of it are known**. A result that verifies on its own events stands as its own (`resolved_by` `ungated:<waveform>`).

**Hooks relied on (not edited):** `Demodulator.identity_linked`, `Demodulator.confirmed_identities(events, search)`, `Demodulator.check_linked(events, search, known, n_known)`, `Verifier.bound_linked(events, search, known, n_known)`, as implemented in `stage3_demod/waveforms/bluetooth_classic.py`, `bluetooth_le_data.py` and `stage2_verify/base.py`; also `Verifier.verify` and `Demodulator.demod`.

**What it saves** (`r2_linked/`, off → on, same code otherwise):

| run | attempts | stages 2/3 s | of which linked searches | verified + confirmed entries | parked | Bluetooth entries | linked: searches / own / identity-linked |
|---|---:|---:|---:|---:|---:|---:|---|
| 2.4 GHz 100 MSps, 1000x, 3 loops | 535 → **453** | 40.7 → 49.2 | 15.8 | 96 → **102** (confirmed 87 → 92) | 138 → **76** | 83 → 89 | 210 / 68 / 2 (both confirmed) |
| narrow 2.4 GHz, 1000x, 3 loops | 103 → 99 | 11.7 → 16.0 | 2.1 | 12 → 13 | 438 → 430 | 11 → 12 | 12 / 8 / 0 |
| 2.4 GHz 100 MSps, 2x, 10 loops | 51 → 64 | 3.0 → 3.9 | 0.1 | 32 → 36 | 4 → 3 | 25 → 26 | 11 / 4 / 0 |
| 2.4 GHz 100 MSps, 1x; narrow, 1x | within noise | | | | | | 0–29 searches |

- With the backlog worked off (1000x), 15 % fewer attempts and 45 % fewer parked entries, and 6 more Bluetooth channels verified or confirmed, for 21 % more stage-2/3 seconds. Nearly all of it comes from the ungated search; identity-linked scoring proper upgraded 2 entries on the 100 MSps capture and none on the narrow one.
- At 1x and 2x the loop reaches few Bluetooth entries (intake is the limit), so the effect there is within run-to-run noise.

### R6. Item 4: the 2.4 GHz parked unknowns (`9e0df65`, `499f845`)

**Rule:** a box at least 3 MHz wide inside a verified Wi-Fi channel and narrower than 0.7 of it (`Tolerances.wide_fragment_hz`, `fragment_max_frac`; `Entry.class_fragment`) is compared with the **waveform's class** (`ledger.WAVEFORM_CLASS`, `class_disagreements`), not with the entry's first measurement. Narrower boxes and whole-packet boxes are compared as before. The live loop also folds such unknowns into the channel when it verifies or settles, or when one is about to be parked (`_absorb_fragments`, `_channel_holding`, stat `merged_into_channel`).

**First version, "no contradiction" with the class: rejected by the real 2.4 GHz absorption check.** `tools/evaluate_live_novelty.py` now gives verified Wi-Fi tracks their 20 MHz channel and waveform (`--channels shared`, default; `basic` is phase 4S) and applies the same rule. Re-measured on this tree (`nov_r2/real_2g4.json`: 269 + 381 tracks, 1700 + 1545 detections). With "no contradiction", 13 Bluetooth boxes 3.1–4.6 MHz wide joined Wi-Fi entries: 9 measured `fsk` / `psk`, which is 802.11b's class group, and 4 measured `noise`. So the fragment must **show** the class: an OFDM spacing of the waveform, or a class of its group measured at confidence ≥ 0.6 and ≥ 10 dB. An 802.11b fragment must also be 5 MHz or wider, since its class group is Bluetooth's and 802.15.4's too.

**Absorptions, before and after** (cross-waveform pairs at one spot, file-mode labels as truth):

| capture | phase 4S evaluator | Wi-Fi channels, first-box comparison (live before) | class rule (live after) | first version (rejected) |
|---|---:|---:|---:|---:|
| 2.4 GHz 100 MSps (6644 pair detections) | 118 | 124 | **118** | 137 |
| narrow 2.4 GHz (248) | 5 | 5 | **5** | 5 |

- Self-match on the 100 MSps capture: 1178 → 1179 of 1487 labelled detections.
- The 6 released absorptions are Bluetooth boxes 3.0–4.9 MHz wide that the first-box comparison had let into Wi-Fi entries.

**In the live replay** (the figure run on the final code: 100x, 3 loops; `figE/runs/ism2g4_100`; `figE/runs_499` is the same on `499f845`):
- Parked entries 126 → 81; parked inside verified Wi-Fi channels 104 → 64 (mostly item 3: more Bluetooth verifies).
- Wide (≥ 3 MHz) parked fragments inside Wi-Fi channels: 13 → 18. The new rule folded 1 (`merged_into_channel`). What the 18 measure:
  - 8 are 3.2–4.9 MHz single-carrier boxes in 802.11b channels: under the 5 MHz floor, Bluetooth-wide;
  - 6 are 3.0–7.0 MHz `fsk` / `psk` boxes in OFDM channels: another class;
  - 1 measured `noise` and 1 was below 10 dB: no class shown;
  - 2 measured an OFDM spacing that is not Wi-Fi's (714 kHz, 893 kHz), one of them inside an 802.11b channel.
- So the rule is in, but it absorbs few of these boxes, because most of them do not show a Wi-Fi class. A wide box of another class inside a Wi-Fi channel stays its own entry, to be stacked if it ever verifies.

### R7. Item 6: the coexisting-waveform probe window (`d255486`)

- The first probe of each coexisting waveform of a carrier runs on the window in which the carrier itself verified (`_won_view`, kept while its IQ is within the horizon; moved on merge-on-verify; dropped on forget). Later probes are at least that long.
- **The 700 MHz ledger afterwards** (20x, 3 loops; `replay/lte_r2`, and the same in the figure run), 6 entries:
  - LTE 739.0 MHz confirmed + its LTE-M confirmed;
  - LTE 751.0 MHz confirmed + its LTE-M confirmed;
  - LTE 731.5 MHz (25 RB) verified + its LTE-M **verified** (absent after 3 probes before this change).
- Every one of the 172 boxes is explained by a settled entry. The pinned replays pass.

### R8. Benchmark before / after, round 2

**How:** `cmp/run_cmp3.sh`. Main `60f76e4` (`base3/`, with this branch's `tools/bench_ladder.py`) and this branch were run back to back on each capture, so both saw the same load; batch-cupy, the nine stress captures, `--slow`. Load 6.5–28: my suites and two other agents were running, so the timings are noisy (`cmp3/cmp.log` has the load at each run). **The pinned rows were reproduced in all 18 runs**, box summaries included.

| capture | ladder s, before → after | speed-up | pinned (before / after) |
|---|---|---:|---|
| FM | 9.0 → 7.3 | 1.24x | ok / ok |
| 700 MHz | 73.4 → 60.0 | 1.22x | ok / ok |
| ISM 900 | 3.7 → 3.8 | 0.97x | ok / ok |
| ADS-B | 0.7 → 0.8 | 0.86x | ok / ok |
| UHF TV | 323.8 → 25.3 | **12.8x** | ok / ok |
| 5 GHz ch36 | 3.0 → 2.2 | 1.41x | ok / ok |
| 850 MHz uplink | 21.6 → 16.1 | 1.34x | ok / ok |
| narrow 2.4 GHz | 53.5 → 53.3 | 1.00x | ok / ok |
| 2.4 GHz 100 MSps | 87.8 → 93.6 | 0.94x | ok / ok |
| **sum** | **576.6 → 262.4** | **2.20x** | |

- Measurement 103.7 → 98.7 s; box labelling 1.61 → 1.36 s; whole runs 691.3 → 370.9 s.
- Per waveform, same call counts in every row. The movers:
  - `atsc_tv` demod 313.4 → 13.7 s (BLAS bound, item 5);
  - `nr_fr1_dl` verify 55.8 → 45.7;
  - `lte_downlink` verify 15.8 → 12.7;
  - `lte_ul` verify 13.7 → 9.6;
  - `nr_ul` verify 7.9 → 6.4;
  - `fm_broadcast` verify 5.5 → 4.4.
- The Bluetooth, 802.15.4 and Wi-Fi verifiers on the 2.4 GHz captures are within ±10 %: they do little BLAS work, and those pairs ran at the lowest load (6.5–11).
- Round 2 changed nothing else in file mode, so outside UHF TV this is the BLAS bound under load.
- Table: `cmp3/table_cupy.md`.

### R9. Moving stages 2/3 onto device arrays: how I would structure it (not done)

- **Batched entry points today.**
  - Device-capable cores already take `xp_of(x)` arrays:
    - Wi-Fi OFDM: `ppdu.front_end` takes (E, N) rows, so it is already a batch over channels or cuts; also `psdu`, `sig`, `lsig`, `viterbi_batch` (own CUDA kernel), `gf2.crc_batch`, `mac.fcs_ok_batch`;
    - 802.11b: `dsss_burst`, `dsss_cck`;
    - BLE: `le_phy`, `adv_phy`;
    - ATSC: `vsb`, `vsb_eq` (batched solves), `fec/atsc`, `rs_batch`;
    - NR: `ssb`, `pbch.polar_decode_batch`;
    - LTE uplink: `find_segments_batch`;
    - NRSC-5: `decode_pids_batch`;
    - BR/EDR: the window syndrome search (`window_code.integer_xp`).
  - No `Verifier.verify` / `Demodulator.demod` entry point is batched. Each takes one `Emission` and loops over its channel centres (`all_channels` for ATSC and the five Wi-Fi OFDM verifiers).
- **Forced host round trips.**
  - The cut: `Emission.extract_cached` returns host IQ. The channelizer computes on the GPU and hands back NumPy (`test_captureiq_cupy_backend_returns_host_arrays`), so every verifier starts on the host.
  - The results: `Event` lists of Python floats, `search` dicts, `log10_pfa` from `poisson_bound` over Python lists, the per-packet parsing (LAP grouping, CRCInit, P25 / DMR frames) and the evidence strings.
  - Control flow on data: candidate counts (`if C == 0`), and per-burst rate and length read back with `to_host` in `psdu` / `dsss_cck`, which decides how many symbols each burst decodes (ragged).
  - The per-recording memo and the per-(waveform, channel) cache, keyed on host floats.
- **A per-waveform batch over channels.**
  - Cut every centre of a box (and, in the live loop, of every due entry of that waveform in a step, as stage 1 groups by decimation) from one device copy with `Channelizer.extract_many`, stacked (C, N).
  - Run the front end once over C × B candidates, and reduce on the device to per-channel results: hit counts, the per-event `log10_p` terms, the best metric, and the handoff indices.
  - Only those small arrays come back; the bound, the `Event` lists and the evidence are built on the host in float64 as today. Each entry gets its slice.
  - Demodulators then run per verified channel. The packets are ragged (per-burst lengths), but the FEC underneath is already batched (Viterbi, RS, polar, CRC). The first candidates by cost would be BLE data, BR/EDR, LTE and NR verify (the top rows of section 2).
- **Tolerance on log10 Pfa.**
  - Device FFTs and reductions move the statistics by float ulps (the stage-1 channelizer path moves samples by up to 4e-7 relative). A statistic on a threshold can then change an event count by one, and one event moves log10 Pfa by a whole term (−2 to −10).
  - I would expect to need:
    - counts, levels, labels and integrity bits exact, except listed threshold flips (as the KNOWN table of `test_measure_batch.py` does for stage 1);
    - log10 Pfa within ±0.1 of the pinned value (the printed decimal moving by one in rounding cases) when the counts agree.
  - That is a text rule like stage 1's `measured_text_diff`, and it means the stage-2/3 columns would no longer be compared exactly. It is a re-pinning decision for the coordinator, not something a speed change should do silently.

### R10. Figures

- `docs/figures/stages_live.jpg` and `docs/figures/stages_live_lmr800_split.png` were regenerated with round 1's settings (`figE/run_E.sh`, `figE/render_E.sh`): first on `499f845` (`5be779e`), then again on the final code. I opened both.
- 700 MHz: 6 entries, the 731.5 MHz LTE-M entry ◆ now verified, all 172 boxes explained by settled entries.
- 2.4 GHz: 91 confirmed / 12 verified / 7 candidate or tie / 73 unlabelled; 102 settled, 81 parked (round 1: 88 confirmed, 9 verified, 126 parked).
- LMR: the DMR repeater and 12 P25 sub-channels confirmed (one of them now as the P25 control channel).
- FM: 8 confirmed, 12 verified, 13 unlabelled. FM, 700 MHz and LMR are the same on both codes.
- No identities read off the air appear in the figures or in this report. The cell identities in the ledger table above are infrastructure identities the LTE demodulator reports.

### R11. Suites

File-mode suites ran on `499f845`. The later commits (`238225d`, `4165188`) change only the live intake and the ledger's span cache, which file mode does not use; the fast suite and the live tests were re-run on the final code.

| suite | result |
|---|---|
| fast suite (GPU on), final code `4165188` | **1646 passed**, 1078 deselected (also 1646 on `499f845`; round 1: 1625) |
| real captures, `NACW_SLOW_REAL=1`, legacy + batch-numpy + batch-cupy, box summaries | **28 passed** (55.5 min, load 3–30), pinned rows and box summaries identical on all three engines |
| synthetic, 189 captures, per engine | legacy **passed** (32.5 min), batch-numpy **passed** (27.8 min), batch-cupy **passed** (8.4 min) |
| negative sets + box negative sets, `-m "slow or not slow"`, **no `OPENBLAS_NUM_THREADS`** | **1085 passed, 1 skipped** in 27 min (round 1 needed `OPENBLAS_NUM_THREADS=4`: with 20 threads it was 7 % done after 27 min) |
| live tests (scheduler, scenario, ledger, sub-channels, measure-batch, speed-exact, plot) | 80 passed on batch-cupy; the four live files also pass on batch-numpy and legacy (44 each), final code |
| pinned live replays (`tests/test_live_replay_real.py`) | **2 passed** on batch-cupy, batch-numpy and legacy, final code |
| before/after benchmark (R8) | pinned rows reproduced in all 18 runs |

Logs: `suites/r2_*.log`.

### R12. Files changed in round 2
- **New:** `nacw/core/blas.py`.
- **Changed:**
  - `nacw/pipeline/scheduler.py` (items 1, 2, 3, 4, 5, 6), `ledger.py` (item 4; the gate's span cache), `cascade.py` (item 5), `subchannels.py` (item 2);
  - `nacw/core/dsp/vsb_eq.py`, `nacw/core/wifi/dsss_cck.py`, `nacw/core/fec/viterbi_batch.py` (item 5);
  - `tools/evaluate_live_realtime.py` (`--config`, `--reference-from`), `tools/evaluate_live_novelty.py` (Wi-Fi channels, the class rule);
  - `tests/test_live_scheduler.py`, `tests/test_live_ledger.py`;
  - the two live figures.
- No baseline was re-pinned. No stage base (`stage2_verify/base.py`, `stage3_demod/base.py`) was edited.

### R13. Not finished
- **Item 1:**
  - The 100 MSps capture's intake does not keep up at 1x: about 350 entries are still unmeasured after 5 s, and 12–31 of 100 channels are reached.
  - The ragged batch and per-hop-channel clustering were estimated, not built.
  - The gate (`submit`) is outside the budget and still costs a third of the stream on that band.
- **1x spread:** 700 MHz reaches 6/6 in two of four 1x runs, 3/6 in the other two (carrier fragments measured before the carrier settles). A parked carrier is not retried (700 MHz 2x table run).
- **Item 3:** the gain comes from the ungated search, not from identity linking proper (1–2 upgrades per run). It costs about 20 % more stage-2/3 seconds when the backlog is worked off. No unit test of `_linked` was written; it is covered only by the replays.
- **Item 4:** the rule is in, but it folded 1 of 18 wide fragments; most of them do not show a Wi-Fi class.
- Stages 2/3 still run on the host (R9 is the plan).
- The before/after benchmark was run on batch-cupy only.
