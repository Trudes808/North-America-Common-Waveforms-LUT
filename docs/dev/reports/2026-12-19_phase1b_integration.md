Phase 1B integration: done on `phase1b-stage1-batch` (HEAD `4403ffc`). The branch contains main up to `d5568b2`; not pushed; main untouched; nothing of mine is running; worktree clean.

## What I resolved
- **Your uncommitted merge of `ba6e17b`**: committed as `46d22a1`.
  - `cascade.py`: your resolution, unchanged.
  - The two conflicted test files: main's versions taken verbatim.
- **Then `d5568b2`**: merged as `37a68d3`.
  - `cascade.py` and `cli.py` merged cleanly. Against main, `cascade.py` still differs only by my three changes: the two imports, `CaptureIQ(..., backend=extract_backend())`, and the `measure_all` call.
  - The only conflict was the imports of `test_lut_synthetic.py`; both kept.
- **Engine parametrization**, re-applied on top of main's tests in `21ce8f1`. Each end-to-end test runs three engines: `legacy`, `batch-numpy`, `batch-cupy` (`@gpu`).
  - `legacy`: main's assertions exactly — the stage-1 check against `*_corrected`, `LADDER_COLUMNS` + SDW against the re-pinned `*_ladder`, and the score rows.
  - `batch`: the same main-code comparisons, run on row copies where only two things take the baseline value (`tests/_helpers.batch_normalized`):
    - the confidence, when within `CONF_TOL` (0.005);
    - the SDW-summary columns, when within `SDW_TOL`.
  - Everything else must be identical: label, level, entry, variant, verified/contradicting fields, decoded, `integrity_bits`, payload, encryption, `verified_by`, `decode_attempts`, `alternatives` (including each alternative's stage-2 text), `resolved_by`. I also compare `decode_summary` exactly, which the legacy test does not.
  - Each batch test also asserts zero fallbacks (below).

## Fallbacks (your second requirement)
- `measure_batch.FALLBACKS` is incremented at both fallback sites, recording batches, tracks, and the exception. Read it with `reset_fallbacks()` / `fallback_count()`.
- `NACW_MEASURE_STRICT=1` or `with strict():` makes both sites re-raise. The production default is unchanged: fall back and warn.
- Both per-engine end-to-end tests assert `fallback_count() == 0` for batch engines.
- `tools/bench_stage1.py` prints the count for every batch run and exits with status 1 if any is non-zero.
- `test_fallbacks_are_counted_and_strict_mode_raises` covers both sites.
- **Final suites: 0 fallbacks in every batch run** — 9 real captures × 2 backends + the synthetic set × 2 backends. These passed, or (one case) xfailed after the fallback assertion.
- **Earlier evidence**:
  - The only fallbacks ever seen are the 11 in `e2e_np1` hdtv: a ValueError from a two-minute broken state of my working tree, picked up because each capture there was a fresh process. That run was not used for any final claim.
  - `e2e_np2`, `e2e_np3`, `e2e_cp2` and all benchmark logs (which recorded stderr) show 0.
  - My earlier pytest logs cannot show fallbacks, since pytest swallows the stderr of passing tests. Hence the new assertion.

## Rows that differ under batch (vs the `d5568b2` ladder baselines)
- **batch-numpy**: none. All 9 real captures (including 100 MSps) and all 189 synthetic captures pass.
- **batch-cupy**: 2 rows. The 100 MSps 2.4 GHz capture, tracks 258 and 261 (the same BLE emitter), `verified_by`:
  - Baseline: "... 271 packets ... in 636232 windows, deviation **226172** Hz, log10 Pfa -1362.3"
  - batch-cupy: "deviation **226098** Hz" (0.03 %).
  - Packets, windows, log10 Pfa, level, label, integrity bits, alternatives and resolved_by are identical; there is no other difference anywhere.
  - Cause: in batch mode, stage 2 takes its IQ from the Channelizer, and on CuPy that IQ (cuFFT) differs from the legacy extract by up to 1.2e-6. The BLE verifier's deviation is a median over packets of per-packet means at each packet's chosen sampling phase, which moved.
  - The NumPy single-request Channelizer extract is bit-exact with the legacy extract, which is why batch-numpy shows no difference.
  - Handling: not re-pinned. `test_real_captures.py` (`c4b956c`) still runs every assertion and fails on any other difference. It reports this case as **xfail** only when the differences are exactly those two fields, with the cause.
  - **Your call between:**
    - (a) a tolerance for `verified_by` alone: the text equal except measured non-count numbers within 1e-3 relative; counts, Pfa and integrity exact.
    - (b) serving stage-2/3 extraction from the NumPy Channelizer even in batch-cupy mode. This is bit-exact, keeps the GPU for stage 1, and costs one CPU pass of chunk FFTs per capture.

## Item 3: my DSP changes vs the merged code
- The merged stage-2 code reaches my changes through two functions:
  - `psd_welch`, via `sync.carrier_offset_psd_centroid`;
  - `select_greedy`, via `correlate`.
- I made the float64 periodogram overflow-only (`edb088a`):
  - `psd_welch` again forms |X|² in float32 exactly as phase 1A did; it is bit-identical to phase 1A on NumPy and CuPy for every finite case (checked against the phase 1A file);
  - only a chunk whose float32 power overflows is recomputed in float64.
- So on the CPU the merged code computes bit-identically to main. My other changes are GPU-only branches with identical selections by construction and by test, plus an early return for empty input in `log_hist_peaks` that previously crashed.
- Checked on `ba6e17b` vs the branch, same test files (tests/engines, all `test_wf_*`, test_stages_roundtrip, test_negative_sets, all markers):
  - CPU part (`NACW_TEST_GPU=0`): 740 passed / 29 skipped on both.
  - GPU part (adding test_stages_gpu): 41 passed on both.
- On the `d5568b2` tree these files ran inside the suites below; all passed.
- Cosmetic commit `4403ffc` silences the overflow RuntimeWarning of that first float32 attempt; no value changes.

## Suite counts on the tree containing `d5568b2`
CPU-only parts and GPU parts were run separately, the CuPy runs strictly one at a time.

| Suite | Commit | Result |
|---|---|---|
| fast | `4403ffc` | **988 passed**, 185 deselected (also 988 on `c4b956c`) |
| `-m "slow or not slow" tests/test_negative_sets.py` | `c4b956c` | **168 passed** |
| `-m "slow and not data"`, `NACW_SYNTH_DIR=.../phase2b/synth_new` (read only) | `c4b956c` | **157 passed**: 154 CPU part + 3 GPU part (batch-cupy synthetic and the two CuPy measurement cases); 0 failed |
| `-m data`, `NACW_SLOW_REAL=1` | `c4b956c` | **27 passed, 1 xfailed** (the batch-cupy 100 MSps case above): 19 CPU part (9 legacy, 9 batch-numpy, the data-root test) + 8 passed / 1 xfailed GPU part; 0 failed |

The only commit after `c4b956c` is the warning-only `4403ffc`.

## Commits added (oldest first)
- `46d22a1` merge of `ba6e17b`
- `edb088a` overflow-only `psd_welch`
- `0b5fbd7` fallback counter, strict mode, benchmark exits non-zero on any fallback. Its message lost the phrase "`with strict():`" to shell quoting; I did not rewrite history for it.
- `21ce8f1` ladder tests per engine, batch runs must not fall back
- `37a68d3` merge of `d5568b2`
- `c4b956c` the known batch-cupy difference reported as xfail with its cause
- `4403ffc` no RuntimeWarning from the overflow retry

## Left failing / open
- Nothing fails.
- The one xfail (batch-cupy, 100 MSps, BLE deviation in `verified_by`) needs your choice of (a) or (b) above.
- I did not re-run the benchmark, as you asked.
- For your Bluetooth reconciliation: the 2.4 GHz rows of `real_regions_ladder.csv` that package changes include tracks 258/261 of the 100 MSps capture. If their `verified_by` text changes, update the two entries in `KNOWN_BATCH_DIFFS` in `tests/test_real_captures.py` (or drop them under (b)).

Logs are in `/tmp/claude-1072903897/s/319337503655/scratchpad/phase1b/acc5/` (`fast_head.log`, `negative_sets.log`, `slow_cpu.log`, `slow_gpu.log`, `data_cpu.log`, `data_gpu.log`). The item-3 comparison is in `acc4/item3_{main,branch}_{cpu,gpu}.log`. The full 100 MSps diff lists are in `acc4/diff2_100msps_{cupy,numpy}`.
