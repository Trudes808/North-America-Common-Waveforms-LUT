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
