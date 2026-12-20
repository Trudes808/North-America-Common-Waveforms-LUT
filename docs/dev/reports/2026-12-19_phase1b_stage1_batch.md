# Phase 1B report: stage-1 measurement on the batched DSP core

**Outcome.** Every classifier decision is unchanged with the batched measurement, on NumPy and on CuPy, both before and after the merge of main. The speed target was not met: measurement is 18.4x faster than legacy on the GPU (same-day run), against the 30x asked; 14.9x against the pinned run's legacy measurement total. Work is in the worktree `/home/sat3737/Documents/NACW-LUT-phase1b`, branch `phase1b-stage1-batch`, not pushed, clean. Nothing of mine is running; the GPU is free. Nothing was written under /srv/shared; nothing installed.

## Baselines verified, before and after the merge
| | Baselines | NumPy | CuPy |
|---|---|---|---|
| Before the merge (code `b452ed1`, before the Welch fix below) | `*_f60ea81` | 0 differing decision rows of 1932 real + 189 synthetic; confidence identical on every row; SDW summary within tolerance | same |
| After the merge (final code `5191174`) | `*_corrected` | passed (pytest) | passed (pytest) |

- **Before the merge** the evidence is CLI classify runs that are the same invocations the tests make (`e2e_np2`, `e2e_np3`, `e2e_cp2` in scratch). I did not run the pytest slow and data suites pre-merge. I started the slow suite and then stopped it (my own process) before merging, because every classify call re-reads the YAML library and the merge would have mixed libraries mid-run.
- **After the merge**, pytest: fast suite; slow suite with `NACW_SYNTH_DIR=/tmp/claude-1072903897/s/319337503655/scratchpad/phase2b/synth_new` (read only); data suite with `NACW_SLOW_REAL=1`, so the 100 MSps capture is included. Each end-to-end test runs three engines: `--measure legacy` must reproduce every column of `*_corrected` (`map_old=False`); batch-numpy and batch-cupy (`@gpu`, skips cleanly without a GPU) must give identical estimate/entry/variant/verified/contradictions/decoded, confidence within 0.005, and SDW summary within the per-column `SDW_TOL` in `tests/_helpers.py`.
- I did not re-run the final code against `*_f60ea81`: after the merge the library is the corrected one, so those region baselines no longer describe this tree.

## The merge
- `git merge main` (main at `0eaf5f4`, containing `6efca35`) is commit `661ea4e`.
- Conflicts only in `tests/test_lut_synthetic.py` and `tests/test_real_captures.py`. I took main's versions (the `*_corrected` baselines, the generation-stem check, status counts 163/23/2/1 none) and re-applied only the engine parametrization.
- `_helpers.py` and `conftest.py` merged automatically; one comment of mine in `_helpers.py` reworded from "f60ea81" to "pinned".

## Bug found and fixed after the merge
The phase 1A `psd_welch` squared complex64 spectra in float32. For strong int16-scaled emitters the y⁴ rate spectrum overflowed to inf (3–9 bins at amplitude 1e4–2e4). The legacy `_welch` goes through `scipy.signal.welch`, whose float64 window promotes the data to complex128, so it never overflows. Nothing in the matcher reads `lines.quad`, so all acceptance tests had passed. Fixed in `392283a` (|X|² formed in float64; one fused kernel on CuPy). The zigbee 30 dB y⁴ exceedance turned out to be this overflow, so its allowance was removed (`5191174`). All post-merge results below are on the fixed code.

## Commits (after `ebd0f8a`)
- `99c2492` new batched pieces in `nacw/core/dsp/`: `ragged.py`, `burst_scales.py`, `intervals.py`, `envelope.py`, `finst.py`; `bursts.timing_stats(tie="legacy")` and an empty-row fix in `log_hist_peaks`
- `4b1339e` `CaptureIQ(..., backend=None|"legacy"|"numpy"|"cupy")`; `channelizer()`, `extract_device()`, `free()`; `extract()` still returns NumPy
- `2277092` `nacw/stage1_lut/measure_batch.py` (`measure_tracks`, `measure_all`, `engine()`, `current_engine()`, `extract_backend()`); `cascade.py` changes only the measurement loop, the `CaptureIQ(... backend=extract_backend())` line and imports; `cli.py` adds `--measure legacy|batch` to `classify` and `measure`
- `6e27acb` `tools/bench_stage1.py`
- `0806cc5` GPU speed: new `peaks_gpu.py`; GPU-only branches in `peaks.py`, `spectral.py`, `ofdm.py`; `top_percentiles`, `segment_median_fast`, finst kernels, flat host burst tables
- `0193454` tests: `tests/dsp/test_stage1_pieces.py`, `tests/test_measure_batch.py`, `tests/_sdw_compare.py`, `_helpers.py` additions, `make_case` split in `test_measure_synthetic.py`
- `c82beb1` end-to-end tests per engine; `tests/dsp/make_refs.py` imports from the package (`--out`, `--check`); `test_make_refs.py` (slow)
- `b452ed1` known-exceedance causes on NumPy
- `661ea4e` merge of main
- `392283a` Welch float64 fix
- `5191174` zigbee allowance dropped

## Test counts (final code, after the merge)
- Fast (`python -m pytest -q`): 287 passed, 38 deselected (283 before the merge).
- `-m "slow and not data"`: 10 passed (make_refs; corrected synthetic end-to-end × legacy / batch-numpy / batch-cupy; batch measurement 30 and 12 dB × NumPy / CuPy; measure_synthetic 30 and 12 dB).
- `-m data` with `NACW_SLOW_REAL=1`: 28 passed (9 captures × 3 engines + the data-root test).
- `tests/test_measure_batch.py` all markers: 11 passed. `tests/dsp`: 243 (212 phase 1A + 31 new).
- `make_refs.py --check`: 583 frozen arrays regenerated identically.
- Only remaining warning: CuPy's own `cupyx.jit` FutureWarning.

## Tolerance table
| Field class | Fields | Tolerance |
|---|---|---|
| counts and labels | n, count, n_levels, n_bursts_stats, measured, class, noise_from, cut, is_pulse_structure, own_regions_only | exact |
| times | start / dur / interval / period values, dur_p*, on_s, t1_s | 2e-7 s + 1e-6 relative |
| rates and frequencies | *_hz, line frequencies | 0.15 Hz + 1e-6 relative; widened: `chirp_rate_hz_s` 1e-3, `obw99_hz` 2e-2, centroid 1e-3 + 1 Hz, `dev_*` and `level_spacing` 1e-4 + 1 Hz |
| levels | *_db, height, excess, ratio, share, duty, CVs, kurtosis, width_ratio, class_conf, chirp_consistency | 0.05 (so a 0.1 dB flip counts as an exceedance) |

## Exceedances, with causes (final code)
**17 synthetic measurement cases × 3 SNRs.** Pass/fail of every case's checks equals legacy in all six runs.

| SNR | Cases identical NumPy / CuPy | Fields outside tolerance NumPy / CuPy | Unexplained |
|---|---|---|---|
| 20 dB | 17 / 17 | 0 / 0 | 0 |
| 30 dB | 14 / 14 | 3 / 3 | 0 |
| 12 dB | 15 / 13 | 8 / 21 | 0 |

- 30 dB, both backends: wifi `packet.on_s`, adsb `coarse.on_s` (1e-6: one burst edge moved by a sample); lte_dl one fine burst level (0.1 dB).
- 12 dB NumPy: wifi `fine.n` 53044 → 53043 plus the six fields that follow from it (pri / pri_multi / gap counts, `on_s`); one zigbee burst level.
- 12 dB CuPy: the same for wifi and for lte_dl (185170 → 185169), plus five burst levels.

**Three real stress captures (fm 88–108, cell700 dl, ism2g4 narrow, 505 tracks, M12S).** A fresh legacy run is identical to the pinned f60ea81 SDWs on 505/505 tracks.
- Tracks with any exceedance: NumPy 15/505 (fm 6, cell700 2, ism2g4 7); CuPy 40/505 (5, 8, 27).
- Fields: fine-scale counts / on-times / gap counts; 0.1 dB fine burst levels; `packet.on_s`.
- `chirp_rate_hz_s` on 3 NumPy / 25 CuPy tracks, by up to ~4 % (e.g. 50 139 344 → 50 353 912).
- One-bin shifts of `lines.abs2` (NumPy 1; CuPy 1) and on CuPy only of `lines.sq` and `lines.quad` (one each), plus one CuPy `dev_p99` (39387.3 → 39394.9).

**Causes:**
1. `Channelizer.extract_many` differs from the legacy `extract` by up to 4e-7 (NumPy multi-row inverse FFT). This flips power samples sitting exactly on the threshold of the unsmoothed fine scale.
2. On CuPy, the smoothing kernel differs from `ndimage.uniform_filter1d` by one float32 last-bit step in about 1e-6 of samples.
3. NumPy's vectorised complex multiply and arctan2 round differently on the legacy per-run slices than on whole rows; this reaches the discriminator, `dev_*` and chirp.
4. The chirp slope is the median over runs of the mode of a smoothed 48-bin histogram of integer counts. Exact ties are common, so a last-bit change in one sample can move a run's mode to another bin.
5. float64 burst means where legacy used float32 (the 0.1 dB level flips).
6. GPU Welch rounding (about 1e-6) moves a line peak to the adjacent bin.

## Rows whose decision changed
None, in any run.
- Pre-merge vs `*_f60ea81`: NumPy (final NumPy path) 0 of 1932 real and 0 of 189 synthetic; CuPy 0 of 1932 and 0 of 189. Confidence identical, not just within 0.005.
- SDW summary columns that moved, all within `SDW_TOL`: NumPy 200 real rows (dev_hz 187, obw99 10, others single) and 7 synthetic; CuPy 835 real rows (dev_hz 660, obw99 328) and 92 synthetic.
- Post-merge vs `*_corrected`: the pytest suites above (all decision assertions pass).

## Timing
**Measurement only**, `tools/bench_stage1.py`, nine real captures. The machine was shared with another agent's jobs (load average 6–15). Legacy and NumPy columns were measured on the code before the Welch fix; the CuPy column on the final code.

| Capture | Tracks | Legacy s | NumPy s | CuPy s | Legacy / CuPy |
|---|---:|---:|---:|---:|---:|
| fm 88–108 | 82 | 51.5 | 22.1 | 2.0 | 25x |
| cell700 dl | 42 | 66.3 | 47.4 | 4.9 | 13x |
| ism900 | 84 | 37.3 | 18.0 | 1.5 | 24x |
| adsb/dme | 267 | 150.8 | 75.4 | 5.8 | 26x |
| hdtv uhf | 95 | 57.1 | 41.5 | 5.1 | 11x |
| wifi ch36 | 228 | 123.8 | 88.5 | 7.0 | 18x |
| cell850 ul | 484 | 212.0 | 163.8 | 12.3 | 17x |
| ism2g4 narrow | 381 | 243.5 | 146.0 | 13.6 | 18x |
| ism2g4 100 MSps | 269 | 421.4 | 228.3 | 21.9 | 19x |
| **all** | 1932 | **1363.7** | **831.0** | **74.3** | **18.4x** |

Against the pinned run's own legacy measurement total (1104 s, lighter load) the ratio is 14.9x.

Seconds per part, summed over the nine captures:

| Part | Legacy | NumPy | CuPy (final) |
|---|---:|---:|---:|
| extraction | 103.9 | 38.2 | 2.2 |
| psd | 106.5 | 39.0 | 3.0 |
| bursts | 285.3 | 203.0 | 20.0 |
| ofdm | 293.0 | 118.1 | 7.4 |
| rate_lines | 302.7 | 139.7 | 10.8 |
| modulation | 145.6 | 262.1 | 26.3 |
| tones | 106.8 | 30.3 | 4.0 |
| other | 19.8 | 0.8 | 0.5 |

**Whole classifier** (wall time, decoders and band-only IQ features included):
- Post-merge data suite: eight captures legacy 976 s, NumPy 696 s, CuPy 134 s; the 100 MSps capture 305 / 229 / 31 s.
- Corrected synthetic set (189 captures): legacy 1110 s, NumPy 994 s, CuPy 155 s.
- Pre-merge CLI runs vs the pinned run's logs: pinned legacy 1215 s, NumPy 1405 s, CuPy 304 s (heavier load). cell700 took 130 s on CuPy, almost all of it decoding.

**GPU memory:** peak CuPy pool (cached free blocks included) under a hard 8 GiB pool limit set for the check: 4.5–7.9 GiB per capture. The 100 MSps capture reaches 7.89 GiB after the float64 fix (7.83 before), a thin margin. Lowering `MAX_BATCH_SAMPLES` in `measure_batch.py` widens it.

**Burst-scale sharing:** coarse, packet and frame share smoothing, thresholds, hysteresis and run edges up to the merge. That is one stage on 1458 of 1932 tracks (tight rate ≤ 375 kHz) and two on 474. On a 31-track batch the shared call is twice as fast as three separate ones, with identical bursts: 303 vs 660 ms NumPy, 38 vs 74 ms CuPy.

## What is still slow, and why
- **Batch count and launch overhead.** Tracks are grouped by both decimations: 13–15 groups and 15–30 batches per capture. Each batch is a pipeline of several hundred CuPy launches. Their host cost (about 10–20 µs each) grows with CPU contention, so small groups pay mostly overhead.
- **Modulation, 26 s.** Per-run median and smoothing, sorted step series for the chirp, compaction of on-samples and one PSD per segment length for gated rows, float64 moment passes, per-run envelope statistics.
- **Bursts, 20 s.** The wide-band fine scale runs on full-length rows and finds many short runs on noise-like bands (per-run medians and edge gathers). Host work per batch: the legacy `timing_stats` per track, flat table copies, list building.
- **Rate lines, 11 s.** Three full-length PSDs (|y|², y², y⁴) per wide band.
- **OFDM, 7 s.** FFT autocorrelation of up to 2^22 samples per row. The cyclic-prefix period stage also runs for every narrowband track whose autocorrelation peak is ≥ 4x its baseline, as the legacy rule requires.
- **Long rows.** At 100 MSps a q=1 track is 64 M samples, so a batch holds one track.
- **Next steps:**
  - Group by wide decimation only, with tight sub-groups inside the batch (about half the batches).
  - A fused window + FFT + accumulate Welch kernel.
  - Burst run stage and timing statistics in fewer kernels or flat.
  - Crop to the 2^21-sample caps before the finst and modulation work.
- **The NumPy batch path** is for parity and machines without a GPU. It is faster than legacy on measurement alone (831 vs 1364 s) but not reliably on whole runs.

## Deviations from the spec
1. **No power-of-two padding.** Inside one capture the extraction window is the whole recording, so equal decimation means equal length. Padding would break the legacy length-dependent rules (Welch segment length, percentiles, means).
2. **Burst smoothing is per distinct width, not from one shared cumulative sum.** I built the shared cumulative sum first (`smooth_from_cumsum`, kept). On long, strong rows its partial sums reach 1e15 and flipped float32 smoothed samples, moving burst counts at 12 dB. Smoothing is now `ndimage.uniform_filter1d` on NumPy (bit-exact) and a direct-sum kernel on CuPy. The run stages are shared as described above.
3. **Timing statistics use the legacy `timing_stats` per track on the host**, from flat burst tables. The batched `dsp.bursts.timing_stats` was 30–250x slower on these ragged tables (every row padded to the longest list) and still about 2x slower when bucketed by length. It did gain `tie="legacy"`, which reproduces 49/49 frozen dicts (37/49 without).
4. **Decoders use the Channelizer in batch mode.** The cascade constructs `CaptureIQ(..., backend=numpy|cupy)`, so decoders' `cap.extract` is served by the Channelizer (host copies). `decoded` stayed identical in every run.
5. **Existing dsp files changed, not only added to:** `bursts.py` (tie option, empty-row fix), `peaks.py` and `spectral.py` (GPU-only kernel branches; float64 periodogram), `ofdm.py` (GPU path: wrap-free FFT length n + n/2 and a real inverse; NumPy keeps the legacy arithmetic).
6. **On NumPy the batch path is not bit-exact.** It is exact on whole-row quantities (ndimage smoothing, per-run running mean, percentiles, histograms) but not per field, because of `extract_many` and the per-slice SIMD rounding above.

## Legacy measurement behaviour that looks wrong (not fixed)
1. `measure.py:701` gates the fine-scale on-mask and never uses it. For own-region tracks `fine.duty`, `packet.duty` and `frame.duty` stay ungated while their burst lists are gated; only `coarse.duty` is recomputed (line 704).
2. Burst times are rounded to 0.1 µs and then turned back into sample indices by truncation in `_gap_depth` (line 430) but by rounding in `_on_cv` (line 453). At 50 MSps the windows move by up to ±2.5 samples, and the two functions disagree.
3. Arrays are zero-gated and then mean-removed: `ofdm_cp` (`yf = y - y.mean()`, line 271) and `rate_lines` (`z1 -= z1.mean()`, line 326). The zeros become a constant offset, which puts the gating pattern itself into the autocorrelation and into the |y|² line spectrum.
4. The frequency-transition spectrum (`finst_lines`) is a Welch PSD over the full band length, with zeros outside the on-runs and beyond the 2^21 cap, so its level depends on duty cycle.
5. `modulation_features` takes the PSD of the on-samples concatenated across bursts; the joins are phase jumps (edge drop, flatness and OBW of bursty signals describe a spliced signal).
6. Line and histogram peak rankings among equal values (`_lines`, `_log_hist_peaks`: `np.argsort(...)[::-1]`) follow NumPy's unstable sort order. The batch reproduces it, but the choice is arbitrary.
7. The chirp slope is the mode of a smoothed integer histogram with ties: a noise statistic for most emitters that moves by percent with last-bit input changes, yet reported for every track.
8. The cyclic-prefix stage of `ofdm_cp` runs for every narrowband track with a strong autocorrelation peak, not only OFDM. It is costly, and its result is meant for OFDM.

## Other things that happened
- Another agent's process cleanup (its phase2b worktree ran `nacw.cli classify` jobs) sent SIGTERM to one of my NumPy synthetic runs; I re-ran it (`e2e_np3`, 18.4 min, 0 decision differences).
- Its jobs also loaded the CPU during all my timings.

## Files
Scratch folder: `/tmp/claude-1072903897/s/319337503655/scratchpad/phase1b/`
- `acc3/`: final post-merge logs — `pytest_fast.log`, `pytest_slow.log`, `pytest_data.log`, `pytest_measure_batch_all.log`, `synth_fields.md` / `.json`, `real_fields.log` / `.json`, `bench_cupy_final.md`, `gpumem.log`
- `acc2/`: pre-fix and pre-merge logs
- `bench/final.md`, `bench/final.json`: the legacy vs NumPy vs CuPy measurement table
- `e2e_np1`, `e2e_np2`, `e2e_np3`, `e2e_cp2`: pre-merge classify runs (`lut_regions.csv`, `sdw_*.json`, `run.log` with `/usr/bin/time`)
- `scripts/`: the comparison scripts
