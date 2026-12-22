## Phase 8P report: stages 2 and 3 on GPU arrays in the pipeline (the engine, the tests, the batched contract, the grouped ladders)

**Where the work is:**
- Branch `phase8p-device-pipeline` in `/home/sat3737/Documents/NACW-LUT-phase8p-device-pipeline`, from `main` `25d4ca7`.
- `main` `47d67a9` (wave 3A: `lora_us915`, `nbiot`) was merged before the final suites.
- Not pushed; `main` and the other worktrees were not touched.
- Scratch paths below are under `/tmp/claude-1072903897/s/319337503655/scratchpad/p8p/` (written `p8p/`).
- I did all the work myself (no sub-agents).

### The nine stress captures: host arrays against device arrays

**How it was run:**
- `tools/bench_ladder.py --engines batch-cupy-pertrack batch-cupy-device --slow`, on the final tree (`5bc8d57`), each capture in both engines back to back.
- Stage 1 is batched on CuPy in both columns.
- **Host:** stages 2/3 on NumPy arrays, with the per-track ladder (the pipeline before this package).
- **Device:** the device engine with the grouped ladder (the new default with CuPy).
- Ladder seconds are stages 2/3 of every track, attribution, coexisting waveforms and own-evidence work.
- "Pinned" is the full test assertion: rows, box summary and zero stage-1 fallbacks; on the device engine also the device rule and zero stage fallbacks.

**Load and the GPU:**
- Load average was 292 throughout (as in earlier phases, mostly processes stuck in uninterruptible sleep).
- Running at the same time, all on the CPU:
  - my two CPU suites (real captures and synthetic, legacy and batch-numpy);
  - phase 8S's real-capture, synthetic and negative-set pytest runs (legacy / batch-numpy).
- I saw no other GPU job in the process list (`nvidia-smi` does not work here).
- Host timings are inflated by CPU contention; the ratios are good to perhaps ±30 %.
- Files: `p8p/bench_final/bench.md`, `bench.json`, `machine_before.txt`.

| capture | ladder s, host | ladder s, device | host / device | whole run s, host → device | pinned rows host / device | stage fallbacks host / device |
|---|---:|---:|---:|---|---|---|
| FM 88–108 MHz | 6.1 | 1.3 | 4.8x | 10.1 → 4.4 | ok / ok | 0 / 0 |
| 700 MHz downlink | 49.8 | 10.1 | 4.9x | 55.8 → 15.8 | ok / ok | 0 / 0 |
| ISM 900 | 33.7 | 6.1 | 5.5x | 35.9 → 8.2 | ok / ok | 0 / 0 |
| ADS-B / DME | 1.4 | 0.04 | 34x | 7.2 → 6.0 | ok / ok | 0 / 0 |
| UHF TV | 28.8 | 7.3 | 3.9x | 34.2 → 13.3 | ok / ok (one named measurement, below) | 0 / 0 |
| 5 GHz ch36 | 2.4 | 0.3 | 7.9x | 9.9 → 7.7 | ok / ok | 0 / 0 |
| 850 MHz uplink | 18.9 | 15.6 | 1.2x | 32.7 → 29.0 | ok / ok | 0 / 0 |
| narrow 2.4 GHz | 54.7 | 7.3 | 7.5x | 70.9 → 23.8 | ok / ok | 0 / 0 |
| 2.4 GHz 100 MSps | 88.1 | 21.2 | 4.2x | 114.9 → 47.0 | ok / ok | 0 / 0 |
| **sum** | **283.9** | **69.2** | **4.1x** | 371.6 → 155.2 | 9 / 9 | 0 / 0 |

**Against the phase 8A audit:**
- The audit measured 239.3 → 61.4 s (3.9x) on 31 waveforms.
- The tree now has 33. The new ones cost, host → device:
  - `lora_us915` verify 30.7 → 5.7 s (on ISM 900);
  - `nbiot` verify 11.5 → 1.1 s (on 700 MHz).
- Stage-1 measurement is the same in both columns (80.9 / 79.4 s); the box labels take 1.7 s in both.
- Per waveform and stage, host → device seconds over the nine captures:

| waveform / stage | host s | device s |
|---|---:|---:|
| `bluetooth_classic` verify | 54.5 | 7.0 |
| `bluetooth_le_data` verify | 41.8 | 13.6 |
| `lora_us915` verify | 30.7 | 5.7 |
| `nr_fr1_dl` verify | 28.9 | 2.4 |
| `atsc_tv` demod | 15.5 | 3.0 |
| `atsc_tv` verify | 13.3 | 4.4 |
| `ieee802154_oqpsk` verify | 12.3 | 0.9 |
| `wifi_ofdm_80211ag` verify | 12.2 | 1.2 |
| `nbiot` verify | 11.5 | 1.1 |
| `lte_ul` verify | 11.3 | 4.9 |
| `lte_downlink` verify | 8.2 | 5.4 |
| `nr_ul` verify | 7.5 | 10.6 (slower, as in the audit: host loops over device data) |
| `lte_downlink` demod | 1.2 | 1.2 |

**Grouping is not where the device time comes from:**
- On these captures the grouped ladder batches almost nothing across tracks.
- Counted on the device engine:
  - UHF TV: ATSC's `verify_many` took 5 emissions. Its native `verify_rows` ran with 1 row per call, because the byte cap allows one row per call: a cut of the 2.1 s analysed part at 7.8 MSps is 16.8 M samples, × 8 B × `row_bytes_factor` 10, against 256 MB.
  - Narrow 2.4 GHz: `bluetooth_le` got 19 emissions in 5 calls but cut 1 row (the rest are off the advertising channels or served by the per-capture cache).
- The heavy waveforms (BR/EDR, LE data, Wi-Fi, NR, LTE, the uplinks, NB-IoT) have their own `verify()` and are called per emission.
- So the 4.1x is the device arrays themselves.
- The grouping is the structure the family packages' native `verify_rows` will plug into.

### Live mode at 1x real time on the device engine

**How it was run:**
- `tools/evaluate_live_realtime.py --band fm_sweep lte700 ism100 lmr800 --loops 10`, with the references of phase 7S round 2 (`--reference-from p7s/rt_r2b/realtime.json`), so coverage counts the same channels.
- Final tree, stage 1 batched on CuPy, `NACW_STAGES=device` (the default) with grouped attempts.
- One table run at 0.5 / 1 / 2x (`p8p/rt_device/`), then the 1x column twice more on the device engine and twice on the host engine, interleaved device, host, device, host (`p8p/rt_device_rep1`, `rt_host_rep1`, `rt_device_rep2`, `rt_host_rep2`).
- Load average 291–293 throughout. My CPU suites and phase 8S's CPU suites were running. Same caveats as above: the live loop is budgeted in wall-clock seconds.

| band | 1x verdict, device (3 runs) | reference reached at 1x, device | ... host, same hour (2 runs) | phase 7S round 2 at 1x (table run; repeats) | work / stream device; host | stages 2/3 / stream device; host |
|---|---|---|---|---|---|---|
| FM sweep | **real time, 3 of 3** | 20/20 by 4.2, 4.7, 4.2 s | 20/20 by 8.2, 8.4 s (real time) | 20/20 by 7.9 s; 3 repeats 20/20 | 0.44–0.50; 0.87–0.89 | 0.05–0.08; 0.42–0.44 |
| 700 MHz downlink | **real time, 3 of 3** | 6/6 by 2.6, 3.1, 4.7 s | 3/6, 3/6 (not real time) | 3/6; repeats 6/6, 6/6, 3/6 | 0.38–0.52; 0.95–0.96 | 0.11–0.21; 0.72–0.74 |
| 2.4 GHz 100 MSps | not real time | 32, 38, 39 of 100 | 20, 19 of 100 | 24/100; repeats 12, 13, 31 | 0.59–0.69; 0.57–0.58 | 0.25–0.34; 0.32 |
| LMR 800, splitting | not real time (children queued) | 12, 13 (by 7.2 s), 12 of 13 | 13/13, 13/13 | 12/13; repeats 13/13 ×3 | 0.92–0.99; 0.90–0.91 | 0.04–0.06; 0.12 |

**What the table says:**
- **FM and the 700 MHz downlink are now real time at 1x in every run.** The 700 MHz look used to stop at 3/6 when LTE-M siblings were not probed in time; on the host engine in the same hour it still does (2 of 2).
- **2.4 GHz at 100 MSps reaches about twice the host engine's channels (32–39 against 19–20) but is far from real time.** Intake (stage 1) keeps 340–353 entries unmeasured at the end, as in 7S.
- **LMR 800 is unchanged in kind.** Stages 2/3 were already small there; the work is stage 1, spot checks and the split children. My tool's verdict says "not real time" while children remain queued, as in 7S. The one missing channel in two device runs is the DMR child at 859.8875 MHz.

At 0.5x and 2x (device, table run):

| band | 0.5x | 2x |
|---|---|---|
| FM | 20/20 by 8.0 s (real time); 7S: 15/20 | 20/20 by 3.0 s; 7S: by 3.2 s |
| 700 MHz | 4/6; 7S: 2/6 | 6/6 by 2.0 s (real time); 7S: 4/6 |
| 2.4 GHz | 23/100; 7S: 9/100 | 65/100; 7S: 48/100 |
| LMR | 4/13; 7S: 7/13 | 13/13 by 4.1 s (real time); 7S: by 5.0 s |

### Deliverables, what was built and measured

### 1. Item 1: a device engine for stages 2 and 3

**Built** (`nacw/core/stage_engine.py`, new):
- Two engines: `host` and `device`.
  - `host`: every cut a stage makes is a NumPy array. It is the exact reference.
  - `device`: inside a stage-2/3 call, a recording on the CuPy backend serves the channelizer's own CuPy arrays.
- Switches: `current_engine()`, `engine(name)` (a context manager, as stage 1's), `$NACW_STAGES`, `--stages host|device` on `nacw classify` and `nacw live`.
- Default: `device` when the library's default backend is CuPy, else `host`. With NumPy, or with the legacy stage-1 extraction, both engines hand NumPy arrays.
- The switch acts only inside `stage_scope()`. The pipeline enters it around every stage call:
  - `cascade.run_stages`;
  - the live loop's direct verifier and demodulator calls (`_spot_verify`, `_linked`, `_recheck`).
  - Stage 1, the splitter's spectrograms and every other caller of `CaptureIQ.extract` still get NumPy arrays.
- `CaptureIQ.extract` (and so `whole()` and the live `WindowSource`) returns the channelizer's array without the copy when `stage_engine.device_arrays()` holds. `SnippetSource.extract` uploads its cut.
- This catches the stage code that calls `em.source.extract` directly (NR, LTE, the uplinks), which `Emission.extract_cached` alone would have missed.

**Caches keyed by engine, so a host result never answers the device engine or the reverse:**
- `Emission.extract_cached`: the key now carries the engine (`Emission.cut_key`).
- `core.memo.source_memo`: one memo per engine (the LTE / LTE-M memos).
- The cascade's per-capture stage cache (`cache_key`).
- The Wi-Fi band cut (`ofdm_verify.band_cut`, which now writes `em.cut_key`).
- The Bluetooth BR/EDR and LE-data `RecentResults` keys (`Verifier.engine_key()`).

**Tests:** `tests/test_stage_engine.py`. It checks:
- selection;
- the scope;
- arrays outside, inside host and inside device scopes on all three CaptureIQ backends;
- the snippet upload;
- that cut and memo keys are per engine;
- `run_stages` handing CuPy cuts on FM with the host engine's result (verified, confirmed by RDS).

### 2. Item 2: the device engine in the end-to-end tests, and the comparison rule

**Built:**
- `tests/test_real_captures.py` and `tests/test_lut_synthetic.py` now run four engines: `legacy`, `batch-numpy`, `batch-cupy` (all three with `--stages host`, compared exactly as before) and a new `batch-cupy-device` (`--stages device`).
- The device case uses `tests/_helpers.device_normalized`: `batch_normalized` with `log10_tol=0.1` and the named list `KNOWN_DEVICE_FLIPS`.
- What it allows, and nothing else:
  - every number printed right after "log10 Pfa" (verified_by, decode_summary, each alternative's stage-2 text) may move by 0.1;
  - measurements with a unit follow the existing measured-number rule (1e-3 relative, 0.05 dB);
  - the confidence moves within CONF_TOL (0.005; 0.1 in log10 Pfa is 0.0003 of confidence).
- Exact: labels, levels, entry, variant, event and decode counts, integrity bits, payload, encryption, alternatives, resolved_by, every box column of the track rows, and the box summary.
- `KNOWN_DEVICE_FLIPS` maps (capture, track, column) to (reason, per-unit tolerance for that cell, or None for a flip that takes the pinned value). Every use is listed in the normaliser's `inside` report.
  - It holds one entry, a measurement and not a flip: UHF TV track 50, `verified_by`, the ATSC pilot SNR printed as -7.6 dB on the host and -7.8 dB on the device.
  - Cause (phase 8A audit, section 3): `vsb.pilot_search` takes its FFT length from `scipy.fft.next_fast_len` on the host and `cupyx.scipy.fft.next_fast_len` on the device, so the pilot's frequency grid differs.
  - That cell gets 0.25 dB; nothing else in it may move.
  - It goes away when the shared-primitives package gives both backends one FFT-length rule.
- Unit tests of the rule (`tests/test_batch_text_rule.py`): cases that must pass and cases that must fail.
  - Must fail: a bound off by 0.2, a count off by one, dB beyond 0.05, a changed number of channels searched, integrity bits, changed text, a non-bound number next to a bound.
  - Also: the host rule stays exact on a 0.1 move; a known flip and a known measurement difference with its own tolerance; the list itself is pinned.

### 3. Item 3: no silent fallback

**Built** (`nacw/core/stage_engine.py`, the failure half):
- `FALLBACKS`, `reset_fallbacks()`, `fallback_count()`, `fallback_events()`, `record(site, waveform, rows, error, rerun)`.
- Strict mode: `NACW_STAGE_STRICT=1` or `strict()`. It raises `StageFailure`, a `BaseException`, so the waveforms' own `except Exception` handlers cannot hide it.

**Where failures are counted:**
- **Every waveform's `verify_iq` / `demod_iq`** is wrapped by the base classes (`Verifier.__init_subclass__`, `Demodulator.__init_subclass__` → `stage_engine.guarded`). No waveform file was edited for this.
  - An exception that leaves one is recorded.
  - On a CuPy input it is re-run once on host arrays and the host result is used (rerun "host ok"; "host failed: ..." when that raises too, and the exception then goes to the caller's handler, the "error ..." result, as before).
  - Only the outermost guarded call records, so a subclass's `verify_iq` that calls its parent's counts once.
- **A batched `verify_rows` / `demod_rows` that raises** is re-run row by row on host arrays, each row recorded (site `verify_rows` / `demod_rows`).
- **An "error ..." result made outside `verify_iq`** (LTE-M's search, the uplinks' `_verify_band`): `cascade.run_stages` counts it when nothing was recorded during that call, and on the device engine runs the waveform again on the host engine for that emission.

**What asserts zero:**
- The end-to-end tests assert `stage_engine.fallback_count() == 0` for the device engine.
- `tools/bench_ladder.py` reports the count for every engine and fails a device run with any.

**Tests:** `tests/test_stage_fallbacks.py`.
- Every registered verifier and demodulator is guarded.
- A host failure is counted and handled as before; a nested call counts once.
- Strict mode passes through the base class's handler.
- A device failure is re-run on the host, ok and failed.
- `run_stages` counts an error result made outside `verify_iq`, counts a demodulator failure once, and re-runs a device error result on the host.

**Not covered:** the live loop's three direct verifier calls (`_spot_verify`, `_linked`, `_recheck`) get the guard (their `verify_iq` exceptions are counted and re-run) but not the emission-level re-run of an error result made outside `verify_iq`. No such failure was seen anywhere.

### 4. Item 4: the batched contract on the base classes

**Built** (`nacw/core/types.py`, `nacw/stage2_verify/base.py`, `nacw/stage3_demod/base.py`):

- **`StageRow(em, fc, t_start, n_valid, cand, ver)`.**
- **`Verifier.verify_rows(X, fs, rows)` / `Demodulator.demod_rows(X, fs, rows)`.**
  - X is an (R, N) array or a sequence of R one-dimensional rows.
  - They return one result per row, equal to `verify_iq` / `demod_iq` on the row alone, with that row's own `search`.
  - Their default is exactly that loop (`row_result`: an exception gives the row verify()'s "error ..." result).
  - Class attributes: `rows_native`, `max_rows` (64), `row_bytes_factor`.
- **`run_rows`** is what the pipeline calls:
  - On the host engine, or for a waveform that is not native, it is verify_iq row by row, the very call verify() makes.
  - On the device engine, a native waveform gets its own `verify_rows`. Rows are sorted by length, with at most `max_rows` per call, and at most 256 MB ÷ (longest row × 8 bytes × `row_bytes_factor`).
  - Native batches run on the device engine only. NumPy's FFT over several rows is **not** bit for bit the FFT of each row alone (measured here on `Channelizer.extract_many`: 4 of 5 rows differ by up to 3.8e-7; CuPy's cuFFT gave identical rows). A batched host path would move the reference.
- **`Verifier.verify_many(ems, cands)` / `Demodulator.demod_many(ems, vers)`:** the base carrier loop over many emissions, used by items 5 and 6.
  - In each pass, the next carrier of every emission still open is cut: on the device engine one `Channelizer.extract_many` per recording (`core/capture.prefetch_cuts`), elsewhere one cut at a time.
  - The rows of one rate go through one `run_rows` call.
  - Each emission's results are then taken in its carrier order exactly as verify() / demod() take them: first verified (first full decode), else the best; `all_channels` merged.
  - A waveform with its own verify() / demod() is called per emission.

**Wired natively: ATSC's verifier** (`nacw/stage2_verify/waveforms/atsc_tv.py`), as the brief asked.
- `verify_rows` makes one `front_end` and one `search` over the rows of a call, grouped by length; `verify_iq` is now `_result(front_end(iq), search(fe)[0], row 0)`, the same code.
- The handoff carries `_fe_row`. The demodulator decodes that row of the batched front end (a one-line change in `stage3_demod/waveforms/atsc_tv.py`).

**Tests** (`tests/test_stage_rows.py`):
- The default `verify_rows` / `demod_rows` equals the per-row calls (FM, BLE, POCSAG).
- The native declarations are pinned (only `atsc_tv`).
- Native rows equal each row alone: rows of two lengths in one call; NumPy to 1e-6; CuPy under the device rule.
- `run_rows` uses native batches only on the device engine, split by `max_rows` (calls of 2, 2, 1) and by the byte cap (calls of 1).
- A failed batch is re-run row by row and recorded (and stops the run in strict mode).
- **A row carries its own search, and attribution is unchanged.**
  - ATSC rows of different lengths get different `log10_hyp`, each equal to the row alone.
  - A track that owns half of a row's field syncs (`pipeline.attribution.attribute`) gets the same bound and level from the batched row as from the row alone.

**The two batched entry points wave 3A added** (merged from main):
- `lora_us915`'s `verify_batch` is row-independent: a test feeds rows of different lengths, zero-padded with `n_valid`.
- `nbiot`'s is not. It analyses as many frames as the batch's shortest row holds: a row that alone has 42 frames gets 15, and its bound moves from -213.8 to -226.0.
- That test is kept as a strict xfail that names the fix: count the frames per row in `nacw/stage2_verify/waveforms/nbiot.py` / `nacw/core/lte/nbiot.py`. I did not change that file.
- Neither waveform is wired to `verify_rows`; both override `verify()`, so the pipeline calls them per emission.

### 5. Item 5: the grouped file ladder

**Built** (`nacw/pipeline/grouped.py`, new; `nacw/pipeline/cascade.py`):

- **The ladder of one track is now a generator, `cascade.ladder_steps`.** It yields a `StageRequest` (the arguments of one `_stages_cached` call) and is sent `(v, d, ran)`.
  - Its decisions are the old `apply_ladder` body unchanged: the order, the four-try budget, ties, own evidence, coexisting waveforms.
  - `apply_ladder` drives it one request at a time (`drive`), so every other caller (the splitter, the live loop, the tests) is unchanged.
- **`run_capture` with `--attempt-decode` starts every track's ladder** (the `max_decode_tracks` count kept exactly: a ladder that asks for a stage tries a waveform). Then `grouped.run_ladders` runs them in lockstep:
  - each round takes the pending request of every open track;
  - it serves the ones the per-capture cache holds;
  - it groups the rest by waveform into one `run_stages_many` call per waveform. That call runs `verify_many` on all, then `demod_many` on the verified, in chunks of at most 512 MB of cuts, as `run_stages` would per emission.
- **Identical to the per-track ladder by construction**, and checked:
  - **The per-capture cache.** A fixed-channel waveform's cached result depends on the box of the track that computes it: the key is its first channel, while its search covers every channel of that box. The per-track ladder computes it on the first track in track order that asks. Here a request waits while an earlier track that is still open may still ask for the same key. Its possible keys are the fixed-channel waveforms of every record it could try, and their coexisting ones.
  - **The result pool** (`boxes.ResultPool`, whose first entry for a result keeps its record) is filled afterwards in the per-track order.
  - **On the host engine every row is cut and verified alone.**
  - Tests (`tests/test_grouped_ladder.py`):
    - the driver's rules on stub ladders: one call per waveform and round; a cached waveform computed by the first track that asks even when a later track asks first; no wait for a track that cannot ask; a wait for one that could;
    - `run_stages_many` equal to `run_stages` per emission for FM, POCSAG, BLE and ATSC;
    - both ladders on three real captures (ADS-B, 5 GHz ch36, FM; host engine, batch measurement on NumPy): every column of every track row and every box row identical (also run in the final suites).
  - The nine stress captures and the synthetic set reproduce their pinned rows under the three host engines with the grouped ladder (the default).
- **`--ladder grouped|per-track`** (and `$NACW_LADDER`) on `nacw classify`; grouped is the default.
- **`tools/bench_ladder.py`** times `cascade.run_ladders` and the many-emission calls (`verify_many`, `demod_many`).
- **What it buys today.**
  - On the host engine: nothing in speed. Rows are still computed one by one, so the same work is done in another order.
  - On the device engine:
    - the cuts of a round come from one `extract_many` per recording;
    - ATSC's rows go through its native `verify_rows`;
    - every other waveform keeps the per-row default until its family package gives it a native `verify_rows`, which the driver will then use with no change here.

### 6. Item 6: the live loop, per step

**Built** (`nacw/pipeline/scheduler.py`, `nacw/pipeline/cascade.py`):

- **`LiveConfig.group_attempts`** (default on) and **`attempt_group_max`** (32).
- **How a step groups attempts.** When a step's next item is an attempt, the attempts queued right behind it go with it, in queue order, while their expected costs together fit the credit.
- **`_attempt_group`** builds each entry's first-window ladder:
  - It uses the same decision (`_ladder_dn`, factored out of `_attempt`) and the same window.
  - `cascade.apply_ladders` runs them all in lockstep through `run_ladders`: one `run_stages_many` per waveform and round.
  - On the device engine the window views' cuts are prefetched from their recording, mapped as `WindowSource.extract` maps them.
- **Then each entry's attempt finishes as it would alone**, in queue order: identity links, the entry's other windows (snippets), back-off, park, merge.
  - An entry that an earlier entry's finish made no longer due is skipped, as it would have been.
  - An entry whose state or windows that finish changed (merged into, absorbed, more evidence) is attempted again alone (`stats["grouped_redone"]`).
  - So the outcome is the one the attempts give one after the other.
- **What differs.**
  - The costs learned from one entry's attempt do not re-rank the rest of its group, and the group is committed against the credit at once.
  - With a tight budget this can change which entries are worked in a step, not what an attempt finds.
- **Tests.**
  - The live tests' stub world stubs `apply_ladders` as it stubs `apply_ladder` (one line in `tests/test_live_scheduler.py`).
  - A new test runs a four-entry world with and without grouping, at a large and at a tight budget: the same ledger and the same ladder calls.
  - The live suites pass (part of the fast suite), and so do both pinned replays (`tests/test_live_replay_real.py`: FM OTA and the sweep FM look, 1000x, the device engine and grouping on). Nothing moved.

### 7. Item 7: the benchmark and the real-time table

- **`tools/bench_ladder.py`:**
  - Engines `batch-cupy` (host stages) and `batch-cupy-device`, plus `batch-cupy-pertrack` (host stages, the per-track ladder: the pipeline before this package).
  - `--stages` and `--ladder` are passed to each run.
  - A side-by-side table: ladder seconds, ×, whole run, pinned rows, stage fallbacks.
  - The stage-fallback count for every engine; a device run with any is not "pinned ok".
  - It times the grouped ladder (`run_ladders`) and the many-emission calls (`verify_many`, `demod_many`).
- The two tables above are its output (`p8p/bench_final/`) and `tools/evaluate_live_realtime.py`'s.
- `evaluate_live_realtime.py` needed no change: the live loop follows `NACW_STAGES`.

### 8. Item 8: coexisting waveforms are parts of one emission

**The rule** is stated once, in `nacw/pipeline/boxes.py` ("one emission, several waveforms"), and widened as the coordinator asked after wave 3A's NB-IoT case.

- **Covering a box.** The main waveform's own events and its record's coexisting waveforms' own events in the box cover it together (`emission_cover`). The box then takes the main waveform's label at the main waveform's level.
  - I take the union of their bands, not the arithmetic sum.
  - The two agree where the parts lie side by side (FM's carrier 0.18 and HD Radio's sidebands 0.36 make 0.54).
  - Where parts overlap (LTE-M inside an LTE carrier) the union counts the band once.
- **Never a competing label.** Where a box's best result is a coexisting waveform and the record's main waveform reaches verified in that box, the main waveform takes the box at its own level. The part stays listed in `also`.
- **Always-on tracks.** A box of an always-on track whose contents (events narrower than the box) are a coexisting waveform of the track's own record keeps the track's label. The contents are still reported in `contains`, and the track row's `coexist` column lists the coexisting waveform as before.
- **I first had coexisting waveforms moved from `also` into `contains` wherever the main waveform labelled a box.** That rewrote `box_contains` on the 2.4 GHz, 5 GHz and FM captures (BLE beacons, AWDL, HD Radio leaving `also`) without changing any label. I replaced it with the ranking rule above, which changes only the boxes where a part would have won.

**Tests** (`tests/test_box_labels.py`):
- FM + HD in one 1.1 MHz box: FM confirmed, HD in `also`; under a record without `coexist:` HD labels it and FM is contents.
- A part never outranks its main waveform, while another record's waveform still competes by level.
- The main waveform alone stays contents.
- An always-on LTE box holding only an NB-IoT-like anchor keeps LTE confirmed (contents listed), and is `contains` under a record without the anchor.

**Rows changed (re-pinned in a commit of its own, `7e9deb8`; list in `tests/data/coexist_parts_changes.md`)**, from legacy-engine runs of the merged tree:

| capture | track | columns | before → after |
|---|---|---|---|
| OTA FM 88–108 | 4 | box_contains | `fm_broadcast:verified:1` → empty (an FM event narrower than its box, now with the HD sidebands; the box's label is unchanged) |
| OTA 700 MHz | 21 | box_contains | `lte_downlink:verified:1;lte_m:verified:1` → `lte_m:verified:1` (one box now labelled by LTE from its own events with LTE-M's, verified as before) |
| OTA 700 MHz | 41 | boxes_confirmed / boxes_detected / box_labels | 11 / 1 / `…;detected:signal:1` → 12 / 0 (the NB-IoT box is LTE confirmed) |
| box summary, OTA 700 MHz | | | `confirmed LTE always-on` 53 → 54; `detected signal contains` 1 → 0; `verified LTE always-on` 19 → 18; `verified LTE own events` 0 → 1 |

- No synthetic row changes (the batch-cupy synthetic test passes unchanged), and no other stress capture changes.
- The 700 MHz track 21 box is the "LTE-M on an LTE cell" case. Its label and level are as before (`~cellular_downlink_700/LTE` verified); only how it was reached changed (own events instead of the always-on slice). I re-pinned it and name it here, because the coordinator said this case must stay as it is.

**Not pinned (sweep looks), as the figures show:**
- The sweep FM look's track 7 goes from `~FM_broadcast/MP3` verified (18.8 bits) to `FM_broadcast/stereo` confirmed (58.6). 7 of its boxes change: 2 from HD verified to FM confirmed, and 5 from `contains` to FM (1 confirmed, 4 verified).
- The 700 MHz b12/b13 look: 6 of the 59 boxes of the 746–756 MHz LTE track go from `contains` nbiot to LTE confirmed. That is the coordinator's count.

### Every difference the device engine shows against the host

- **On the nine stress captures (`NACW_SLOW_REAL=1`):** every track row, its box columns and every box summary reproduce the pinned host rows under the device rule.
  - The only cell outside the batch allowances: UHF TV track 50's `verified_by`, the ATSC pilot SNR, -7.6 dB on the host and -7.8 dB on the device (0.19 dB).
  - Cause: SciPy's and CuPy's FFT-length rules in `vsb.pilot_search` (phase 8A audit, section 3).
  - It is named in `KNOWN_DEVICE_FLIPS` with 0.25 dB for that cell alone. It is not a flip: labels, levels, counts and the bound are equal.
- **On the 189 synthetic captures:** none.
- **Threshold flips** (a label, level, event or decode count, integrity bits): none anywhere I ran (stress, synthetic, live replays).
- **Stage fallbacks on the device engine:** 0 in every run (end-to-end tests, bench, live tables).
- **The largest difference in log10 Pfa:** I did not extract it separately for this run. Every printed bound is within the 0.1 rule; the audit measured at most 0.0021.

### Suites (final tree `5bc8d57`, after the merge of main `47d67a9`)

| suite | engine(s) | result |
|---|---|---|
| fast suite, `python -m pytest -q` | GPU on | 1877 passed, 1 xfailed (the NB-IoT row-dependence test, strict) in 10 min |
| fast suite, `NACW_TEST_GPU=0 NACW_BACKEND=numpy` | NumPy | 1762 passed, 115 skipped, 1 xfailed in 9 min |
| real captures, `NACW_SLOW_REAL=1`, legacy + batch-numpy (+ the data-root test) | host | 19 passed in 53 min |
| real captures, `NACW_SLOW_REAL=1`, batch-cupy + batch-cupy-device | host, device | 18 passed in 9 min |
| synthetic (189 captures), legacy + batch-numpy | host | 2 passed in 51 min |
| synthetic, batch-cupy + batch-cupy-device | host, device | 2 passed in 10 min |
| negative sets + box-level negatives, `-m "slow or not slow" tests/test_negative_sets.py tests/test_box_negative.py` | NumPy | 1605 passed, 1 skipped in 33 min |
| live replays (FM OTA, sweep FM) + both ladders on ADS-B / 5 GHz / FM | device (replays), host (ladders) | 5 passed |

- Every long suite ran once at the end. There was no interruption.
- Logs: `p8p/final/*.log`.
- During development the pinned-row checks of the intermediate trees were run with `bench_ladder` (batch-cupy) in `p8p/item8/`.

### Existing files changed

- **Core:**
  - `nacw/core/types.py`: `StageRow`, `Emission.cut_key`, the engine in the cut key.
  - `nacw/core/capture.py`: device arrays inside a stage scope, the snippet upload, `prefetch_cuts`.
  - `nacw/core/memo.py`: one memo per engine.
- **Stage base classes**, `nacw/stage2_verify/base.py` and `nacw/stage3_demod/base.py`:
  - the guard, `error_result`;
  - `verify_rows` / `demod_rows`, `row_result`, `run_rows`;
  - `verify_many` / `demod_many`, `engine_key`.
- **Pipeline:**
  - `nacw/pipeline/cascade.py`:
    - `run_stages`: scope and failure check;
    - `ladder_steps`, `drive`, `StageRequest`, `apply_ladders`;
    - `cache_key`, `cacheable`, `stage_emission`;
    - `run_capture` on the grouped ladder.
  - `nacw/pipeline/scheduler.py`:
    - scopes at the direct stage calls;
    - `_ladder_dn`, `_attempt_state`, `_attempt_group`, `_run_group`;
    - grouping in `step`;
    - two `LiveConfig` fields, three stats.
  - `nacw/pipeline/boxes.py`: item 8.
- **CLI:** `nacw/cli.py`: `--stages` for `classify` and `live`, `--ladder`.
- **One-line changes a waveform needed to accept what it is handed:**
  - `nacw/core/wifi/ofdm_verify.py`: `band_cut` keys by `em.cut_key`.
  - `nacw/stage2_verify/waveforms/bluetooth_classic.py` and `bluetooth_le_data.py`: the engine in the `RecentResults` key.
  - `nacw/stage3_demod/waveforms/atsc_tv.py`: decode the row of a batched front end.
- **More than one line, because the brief asked to wire one native entry point:** `nacw/stage2_verify/waveforms/atsc_tv.py`: `verify_rows`; `verify_iq` moved onto the shared `_result`.
- **Tools:** `tools/bench_ladder.py`; `tools/bench_cellular.py` (its cut key).
- **Tests:**
  - `tests/_helpers.py`, `tests/test_real_captures.py`, `tests/test_lut_synthetic.py`, `tests/test_batch_text_rule.py`, `tests/test_box_labels.py`;
  - `tests/test_live_scheduler.py`: the stub of `apply_ladders`, one test;
  - `tests/test_stage_rows.py`: also the LoRa / NB-IoT tests.
- **Pinned files:** `tests/data/real_regions_ladder.csv` (3 rows) and `tests/data/real_boxes_summary.csv` (the 700 MHz capture), commit `7e9deb8`.
- **Figures:** `docs/figures/stages_file_stress.jpg` and `stages_file_sweep.jpg` (commit `5bc8d57`; I opened the panels).
  - The stress figure's 700 MHz panel shows 54 confirmed boxes and no dashed contents box on the 746–756 MHz track.
  - The sweep FM panel shows 4 confirmed tracks: the 95.5 MHz station is FM stereo confirmed.
  - The sweep 700 MHz panel shows all 59 boxes of the 746–756 MHz track confirmed, with nbiot listed under "also present".
  - The other panels are as wave 3A and phase 6B round 3 rendered them (script `p8p/figs/render.sh`).
- **New files:**
  - `nacw/core/stage_engine.py`, `nacw/pipeline/grouped.py`;
  - `tests/test_stage_engine.py`, `tests/test_stage_fallbacks.py`, `tests/test_stage_rows.py`, `tests/test_grouped_ladder.py`;
  - `tests/data/coexist_parts_changes.md`;
  - this report.

### Choices you might want otherwise

- **The device engine is the default whenever the backend is CuPy**, in `classify`, `live` and every test that does not name an engine.
  - The three host-stage test cases now pass `--stages host` explicitly.
  - A caller that relied on CuPy captures handing NumPy cuts to stages gets CuPy arrays inside stage calls. Outside them nothing changed.
- **The engine acts through a scope around stage calls, not only through `Emission.extract_cached`.** This catches the stage code that calls `em.source.extract` directly (NR, LTE, the uplinks), which is where much of the audit's 3.9x came from. A stage calling `CaptureIQ.extract` outside a pipeline stage call still gets NumPy.
- **Native batches run on the device engine only.** On the host engine every row is computed alone: NumPy's multi-row FFT is not bit-for-bit the single-row one, and the host engine is the exact reference.
- **The always-on fallback of item 8 uses the track's record** (its `entry`), found through the pooled results. A track whose record never produced a pooled result has no record parts.
- **"Covers add" is the union of the parts' bands, not the arithmetic sum.** The two are equal side by side and differ only where parts overlap. No row on the stress or synthetic sets depends on the difference.
- **A coexisting waveform is kept out of labelling by ranking, not by moving it into `contains`.** This keeps `also` as the place for other waveforms that explain the box, and changes only the boxes where a part would have won (see item 8 for the version I discarded).
- **Grouped live attempts commit a group against the credit at once.** Learned costs do not re-rank within a step.

### Not finished, and what to know

- **NB-IoT's batched entry point is not row-independent** (frames of the shortest row). A strict xfail names the fix in the waveform's own files. I did not change them.
- **Batching across tracks barely happens on today's captures** (UHF TV: ATSC 1 row per call; narrow 2.4 GHz: 1 row).
  - The heavy waveforms keep their own `verify()` and so are called per emission.
  - ATSC's cuts (16.8 M samples on UHF TV) exceed the 256 MB cap at more than one row.
  - What would make rounds pay: the family packages moving their custom loops onto the base carrier loop with a native `verify_rows` (BR/EDR and LE data first, then Wi-Fi, NR).
- **The live loop's direct verifier calls** (spot checks, identity links, re-checks) are guarded and counted. An "error ..." result that a waveform makes outside `verify_iq` there is not re-run on the host.
- **The largest |Δ log10 Pfa| of the final device runs was not extracted;** every printed bound is within 0.1.
- **Timings were taken at load 292 with other agents' CPU suites running.** The live loop's verdicts move from run to run: the table gives 3 device and 2 host runs at 1x.
- **The phase 8A audit tool** (`tools/audit_gpu_stages.py`) still patches `CaptureIQ.extract` inside `apply_ladder` and `add_box_labels` to emulate device arrays. With the engine in place, its `bench` mode should be replaced by `bench_ladder.py --engines batch-cupy-pertrack batch-cupy-device`. Its other modes are unaffected.
