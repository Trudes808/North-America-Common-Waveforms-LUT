# Phase 1A: batched NumPy / CuPy DSP core

_Final report of the implementing agent (Claude Opus 5.5), kept verbatim. Paths under `/tmp/.../scratchpad` were session scratch and no longer exist._

## Phase 1A report: batched DSP core

Phase 1A is built and committed on branch `phase1a-dsp-core` in `/home/sat3737/Documents/NACW-LUT-phase1a`. It is not pushed.
- **Files:** only new files were added (32 files), and `git diff --name-status f60ea81..HEAD` shows no existing file changed. `nacw/core/backend.py` needed nothing, so there is no `_backend_extra.py`.
- **Forks:** two forks of me wrote `nacw/core/fec/gf2.py` and `nacw/core/channelizer.py` (each with its tests) in parallel. I re-ran their tests and committed their files.
- **Status:** the GPU is idle and nothing is left running.

### 1. Commits (oldest first)
- `3c60927` Freeze legacy DSP reference outputs.
  - `tests/dsp/make_refs.py` and `tests/dsp/_signals.py` generate them; `tests/data/dsp_ref_*.npz` total 1.9 MB.
  - The bursts file was later extended with bridging cases in `9cc6e07`; the existing keys were verified unchanged.
- `8d8f9e4` `fec/gf2.py`: CRC and BCH checks as GF(2) matrix products.
- `497e067` `channelizer.py`.
- `db5a7a1` `segments.py`, `peaks.py`, `filters.py`, `resample.py`, `fm.py`, `_util.py`.
- `331680a` `spectral.py`.
- `9cc6e07` `bursts.py`: `detect_bursts`, `timing_stats`, `find_segments`.
- `65de653` `correlate.py`, `sync.py`, `ofdm.py`, `cyclo.py`, plus `fm_demod_lines` / `am_env_lines`.
- `f6a5f96` GPU speed-ups (a CUDA kernel for per-segment reductions, exact row percentiles from one sort) and `tools/bench_dsp.py`.
- `e1f9d39` `fir_filter` switched to overlap-add; fused GPU kernels for `mix` and `inst_freq` (`_kernels.py`); signatures aligned with the spec.
- `94d610e` and `0212946` Benchmark tool: decimal speed-ups, and `--extras` (GF(2) checks and the channelizer).

### 2. Tests (`python -m pytest tests/dsp -q`, venv Python, worktree as working directory)
- **GPU enabled (default):** 212 passed, of which 186 are NumPy tests and 26 are `@pytest.mark.gpu` tests.
- **`NACW_TEST_GPU=0`:** 186 passed, 26 skipped.

| Test file | Tests |
|---|---|
| `test_primitives_basic.py` | 38 |
| `test_spectral.py` | 50 |
| `test_bursts.py` | 34 |
| `test_sync_corr_ofdm_cyclo.py` | 34 |
| `test_gf2.py` | 43 |
| `test_channelizer.py` | 13 |

- **The one warning** is CuPy's own `cupyx.jit` FutureWarning at import.
- **Isolation:** no test imports a legacy module. Inputs are regenerated from seeds and fingerprint-checked against the frozen ones.
- **Coverage:**
  - Every primitive is compared against a frozen legacy output or an independent SciPy computation.
  - Every primitive has a CuPy-equals-NumPy test.
  - Every primitive is checked as a batch against single-row calls.
  - Ragged outputs are tested with rows that have zero, one and many results.

### 3. Benchmark (`tools/bench_dsp.py`, NVIDIA GB10, CuPy 14.3, NumPy 2.5.5)
How to read the table:
- **Cells** are milliseconds for the whole batch, written GPU / NumPy / legacy.
- **GPU** is the median of 5 runs after a warm-up, with the device synchronised before the clock is read.
- **NumPy** is the batched primitive on the CPU, timed once (three times below 2^22 samples).
- **Legacy** is the old single-track function run on 4 rows and scaled linearly to B.
- **Chunking:** batches are processed in pieces of at most about 2 GB of work space.
- **The NumPy column is missing for 1024 × 262144**, because the CPU run is capped at 2^26 samples per batch (CPU time, not memory).
- **No nvmath or cuFFT warning appeared** in any cell.
- **Which run each row comes from:** `fir_filter_97`, `mix`, `inst_freq` and `smooth_box_80` were re-measured after `e1f9d39`. The other rows come from the run at `f6a5f96`. The later commits do not touch their code paths, except that `find_lines` lost one scalar host copy, so it can only be slightly faster than shown.
- **Raw output:** `/tmp/claude-1072903897/s/319337503655/scratchpad/bench_full.md`, `/tmp/claude-1072903897/s/319337503655/scratchpad/bench_rerun.md` and `/tmp/claude-1072903897/s/319337503655/scratchpad/bench_compact.md`.

| primitive | B | N = 16384 | N = 65536 | N = 262144 |
|---|---:|---|---|---|
| fft | 64 | 0.04 / 2.21 / - (55x vs NumPy) | 0.77 / 11.79 / - (15x vs NumPy) | 3.00 / 96.77 / - (32x vs NumPy) |
| fft | 256 | 0.33 / 8.23 / - (25x vs NumPy) | 2.91 / 44.04 / - (15x vs NumPy) | 12.26 / 326 / - (27x vs NumPy) |
| fft | 1024 | 1.30 / 31.08 / - (24x vs NumPy) | 11.64 / 161 / - (14x vs NumPy) | 65.97 / - / - |
| psd_welch | 64 | 0.53 / 10.40 / 38.25 (20x vs NumPy, 72x vs legacy) | 2.75 / 44.88 / 146 (16x vs NumPy, 53x vs legacy) | 15.55 / 206 / 670 (13x vs NumPy, 43x vs legacy) |
| psd_welch | 256 | 2.80 / 38.90 / 157 (14x vs NumPy, 56x vs legacy) | 11.80 / 161 / 620 (14x vs NumPy, 53x vs legacy) | 63.15 / 659 / 2218 (10x vs NumPy, 35x vs legacy) |
| psd_welch | 1024 | 11.86 / 128 / 578 (11x vs NumPy, 49x vs legacy) | 50.08 / 563 / 2164 (11x vs NumPy, 43x vs legacy) | 256 / - / 8718 (34x vs legacy) |
| find_lines | 64 | 2.85 / 11.08 / 11.20 (3.9x vs NumPy, 3.9x vs legacy) | 6.64 / 49.88 / 25.18 (7.5x vs NumPy, 3.8x vs legacy) | 29.47 / 265 / 79.92 (9.0x vs NumPy, 2.7x vs legacy) |
| find_lines | 256 | 7.07 / 62.02 / 46.91 (8.8x vs NumPy, 6.6x vs legacy) | 29.68 / 214 / 89.48 (7.2x vs NumPy, 3.0x vs legacy) | 112 / 830 / 275 (7.4x vs NumPy, 2.5x vs legacy) |
| find_lines | 1024 | 30.21 / 263 / 157 (8.7x vs NumPy, 5.2x vs legacy) | 112 / 866 / 366 (7.7x vs NumPy, 3.3x vs legacy) | 444 / - / 1106 (2.5x vs legacy) |
| fir_filter_97 | 64 | 0.60 / 9.34 / 27.54 (16x vs NumPy, 46x vs legacy) | 3.23 / 31.40 / 89.83 (9.7x vs NumPy, 28x vs legacy) | 13.38 / 114 / 344 (8.5x vs NumPy, 26x vs legacy) |
| fir_filter_97 | 256 | 3.31 / 32.63 / 107 (9.9x vs NumPy, 32x vs legacy) | 13.08 / 115 / 360 (8.8x vs NumPy, 28x vs legacy) | 52.13 / 457 / 1379 (8.8x vs NumPy, 26x vs legacy) |
| fir_filter_97 | 1024 | 13.94 / 122 / 439 (8.8x vs NumPy, 31x vs legacy) | 52.33 / 458 / 1439 (8.8x vs NumPy, 27x vs legacy) | 206 / - / 5665 (28x vs legacy) |
| smooth_box_80 | 64 | 0.42 / 5.50 / 2.17 (13x vs NumPy, 5.2x vs legacy) | 2.32 / 19.98 / 4.84 (8.6x vs NumPy, 2.1x vs legacy) | 9.11 / 83.77 / 17.24 (9.2x vs NumPy, 1.9x vs legacy) |
| smooth_box_80 | 256 | 2.18 / 20.14 / 7.76 (9.2x vs NumPy, 3.6x vs legacy) | 9.41 / 86.67 / 17.29 (9.2x vs NumPy, 1.8x vs legacy) | 38.41 / 342 / 69.36 (8.9x vs NumPy, 1.8x vs legacy) |
| smooth_box_80 | 1024 | 9.95 / 89.45 / 29.88 (9.0x vs NumPy, 3.0x vs legacy) | 38.11 / 353 / 72.99 (9.3x vs NumPy, 1.9x vs legacy) | 152 / - / 311 (2.0x vs legacy) |
| mix | 64 | 0.09 / 7.88 / - (88x vs NumPy) | 0.35 / 28.89 / - (83x vs NumPy) | 1.22 / 118 / - (97x vs NumPy) |
| mix | 256 | 0.35 / 29.18 / - (83x vs NumPy) | 1.24 / 118 / - (95x vs NumPy) | 4.88 / 481 / - (99x vs NumPy) |
| mix | 1024 | 1.28 / 120 / - (94x vs NumPy) | 5.16 / 468 / - (91x vs NumPy) | 20.27 / - / - |
| resample_poly_x0.25 | 64 | 0.51 / 37.53 / 41.71 (74x vs NumPy, 82x vs legacy) | 0.88 / 150 / 157 (170x vs NumPy, 178x vs legacy) | 2.73 / 600 / 608 (220x vs NumPy, 223x vs legacy) |
| resample_poly_x0.25 | 256 | 1.05 / 150 / 179 (143x vs NumPy, 170x vs legacy) | 2.42 / 599 / 622 (248x vs NumPy, 257x vs legacy) | 9.36 / 2392 / 2414 (256x vs NumPy, 258x vs legacy) |
| resample_poly_x0.25 | 1024 | 2.51 / 599 / 701 (239x vs NumPy, 279x vs legacy) | 9.85 / 2398 / 2490 (243x vs NumPy, 253x vs legacy) | 36.47 / - / 9685 (266x vs legacy) |
| fft_resample_x0.25 | 64 | 0.15 / 3.63 / - (24x vs NumPy) | 1.32 / 18.33 / - (14x vs NumPy) | 6.35 / 130 / - (20x vs NumPy) |
| fft_resample_x0.25 | 256 | 0.90 / 15.99 / - (18x vs NumPy) | 6.01 / 67.29 / - (11x vs NumPy) | 24.99 / 436 / - (17x vs NumPy) |
| fft_resample_x0.25 | 1024 | 4.14 / 54.10 / - (13x vs NumPy) | 24.22 / 270 / - (11x vs NumPy) | 104 / - / - |
| inst_freq | 64 | 0.03 / 12.63 / 12.75 (421x vs NumPy, 425x vs legacy) | 0.24 / 53.97 / 49.51 (225x vs NumPy, 206x vs legacy) | 0.91 / 216 / 196 (237x vs NumPy, 215x vs legacy) |
| inst_freq | 256 | 0.23 / 51.85 / 51.53 (225x vs NumPy, 224x vs legacy) | 0.92 / 219 / 202 (238x vs NumPy, 220x vs legacy) | 3.75 / 861 / 793 (230x vs NumPy, 211x vs legacy) |
| inst_freq | 1024 | 0.95 / 221 / 209 (233x vs NumPy, 220x vs legacy) | 3.71 / 867 / 803 (234x vs NumPy, 216x vs legacy) | 15.05 / - / 3198 (212x vs legacy) |
| detect_bursts | 64 | 5.34 / 38.24 / 46.89 (7.2x vs NumPy, 8.8x vs legacy) | 15.14 / 161 / 93.33 (11x vs NumPy, 6.2x vs legacy) | 55.81 / 682 / 308 (12x vs NumPy, 5.5x vs legacy) |
| detect_bursts | 256 | 15.37 / 160 / 190 (10x vs NumPy, 12x vs legacy) | 54.16 / 615 / 377 (11x vs NumPy, 7.0x vs legacy) | 212 / 2436 / 1090 (11x vs NumPy, 5.1x vs legacy) |
| detect_bursts | 1024 | 55.26 / 640 / 732 (12x vs NumPy, 13x vs legacy) | 212 / 2443 / 1425 (12x vs NumPy, 6.7x vs legacy) | 834 / - / 4361 (5.2x vs legacy) |
| timing_stats | 64 | 9.51 / 3.45 / 15.50 (0.36x vs NumPy, 1.6x vs legacy) | 10.96 / 4.52 / 16.25 (0.41x vs NumPy, 1.5x vs legacy) | 11.18 / 5.33 / 17.57 (0.48x vs NumPy, 1.6x vs legacy) |
| timing_stats | 256 | 11.79 / 16.42 / 62.77 (1.4x vs NumPy, 5.3x vs legacy) | 9.95 / 15.76 / 61.65 (1.6x vs NumPy, 6.2x vs legacy) | 21.30 / 24.24 / 62.80 (1.1x vs NumPy, 2.9x vs legacy) |
| timing_stats | 1024 | 15.30 / 53.09 / 248 (3.5x vs NumPy, 16x vs legacy) | 21.83 / 66.60 / 250 (3.1x vs NumPy, 11x vs legacy) | 84.57 / - / 250 (3.0x vs legacy) |
| find_segments | 64 | 2.77 / 23.80 / 50.93 (8.6x vs NumPy, 18x vs legacy) | 10.25 / 97.16 / 190 (9.5x vs NumPy, 19x vs legacy) | 39.43 / 381 / 756 (9.7x vs NumPy, 19x vs legacy) |
| find_segments | 256 | 10.57 / 96.44 / 208 (9.1x vs NumPy, 20x vs legacy) | 38.73 / 367 / 776 (9.5x vs NumPy, 20x vs legacy) | 149 / 1468 / 3031 (9.9x vs NumPy, 20x vs legacy) |
| find_segments | 1024 | 38.50 / 372 / 835 (9.7x vs NumPy, 22x vs legacy) | 148 / 1471 / 3046 (9.9x vs NumPy, 21x vs legacy) | 596 / - / 11922 (20x vs legacy) |
| xcorr_bank_16x256 | 64 | 7.04 / 90.70 / - (13x vs NumPy) | 37.26 / 437 / - (12x vs NumPy) | 148 / 2277 / - (15x vs NumPy) |
| xcorr_bank_16x256 | 256 | 28.30 / 357 / - (13x vs NumPy) | 145 / 1435 / - (9.9x vs NumPy) | 592 / 8637 / - (15x vs NumPy) |
| xcorr_bank_16x256 | 1024 | 112 / 1223 / - (11x vs NumPy) | 585 / 5716 / - (9.8x vs NumPy) | 2354 / - / - |
| soft_pattern_24 | 64 | 0.85 / 8.79 / 21.45 (10x vs NumPy, 25x vs legacy) | 4.92 / 52.08 / 84.23 (11x vs NumPy, 17x vs legacy) | 21.14 / 193 / 338 (9.1x vs NumPy, 16x vs legacy) |
| soft_pattern_24 | 256 | 4.43 / 43.38 / 85.29 (9.8x vs NumPy, 19x vs legacy) | 22.08 / 175 / 325 (7.9x vs NumPy, 15x vs legacy) | 85.05 / 715 / 1296 (8.4x vs NumPy, 15x vs legacy) |
| soft_pattern_24 | 1024 | 18.47 / 158 / 335 (8.6x vs NumPy, 18x vs legacy) | 82.83 / 691 / 1294 (8.3x vs NumPy, 16x vs legacy) | 333 / - / 5148 (15x vs legacy) |
| hard_pattern_32 | 64 | 0.34 / 4.02 / 11.95 (12x vs NumPy, 35x vs legacy) | 2.12 / 25.15 / 44.07 (12x vs NumPy, 21x vs legacy) | 11.88 / 107 / 173 (9.0x vs NumPy, 15x vs legacy) |
| hard_pattern_32 | 256 | 1.60 / 20.61 / 46.79 (13x vs NumPy, 29x vs legacy) | 11.59 / 85.27 / 175 (7.4x vs NumPy, 15x vs legacy) | 44.85 / 385 / 690 (8.6x vs NumPy, 15x vs legacy) |
| hard_pattern_32 | 1024 | 8.32 / 75.40 / 187 (9.1x vs NumPy, 22x vs legacy) | 45.86 / 357 / 701 (7.8x vs NumPy, 15x vs legacy) | 180 / - / 2772 (15x vs legacy) |
| carrier_offset | 64 | 1.16 / 14.40 / 45.30 (12x vs NumPy, 39x vs legacy) | 4.51 / 55.49 / 150 (12x vs NumPy, 33x vs legacy) | 17.00 / 216 / 577 (13x vs NumPy, 34x vs legacy) |
| carrier_offset | 256 | 4.53 / 58.42 / 196 (13x vs NumPy, 43x vs legacy) | 16.13 / 174 / 514 (11x vs NumPy, 32x vs legacy) | 63.52 / 716 / 2035 (11x vs NumPy, 32x vs legacy) |
| carrier_offset | 1024 | 17.20 / 186 / 719 (11x vs NumPy, 42x vs legacy) | 65.03 / 718 / 2158 (11x vs NumPy, 33x vs legacy) | 246 / - / 8048 (33x vs legacy) |
| slice_bits_sps8 | 64 | 0.27 / 3.32 / 1.53 (12x vs NumPy, 5.7x vs legacy) | 1.00 / 15.05 / 4.59 (15x vs NumPy, 4.6x vs legacy) | 4.54 / 59.98 / 16.60 (13x vs NumPy, 3.7x vs legacy) |
| slice_bits_sps8 | 256 | 0.99 / 14.65 / 6.46 (15x vs NumPy, 6.5x vs legacy) | 4.74 / 54.69 / 17.76 (12x vs NumPy, 3.7x vs legacy) | 18.82 / 221 / 67.89 (12x vs NumPy, 3.6x vs legacy) |
| slice_bits_sps8 | 1024 | 4.76 / 58.18 / 30.35 (12x vs NumPy, 6.4x vs legacy) | 19.61 / 226 / 74.70 (12x vs NumPy, 3.8x vs legacy) | 76.25 / - / 275 (3.6x vs legacy) |
| cp_autocorr | 64 | 5.87 / 35.86 / 37.51 (6.1x vs NumPy, 6.4x vs legacy) | 11.10 / 158 / 201 (14x vs NumPy, 18x vs legacy) | 31.99 / 579 / 1047 (18x vs NumPy, 33x vs legacy) |
| cp_autocorr | 256 | 17.00 / 166 / 163 (9.8x vs NumPy, 9.6x vs legacy) | 36.12 / 463 / 513 (13x vs NumPy, 14x vs legacy) | 125 / 1792 / 2419 (14x vs NumPy, 19x vs legacy) |
| cp_autocorr | 1024 | 69.62 / 608 / 607 (8.7x vs NumPy, 8.7x vs legacy) | 146 / 1891 / 2023 (13x vs NumPy, 14x vs legacy) | 480 / - / 10278 (21x vs legacy) |
| rate_spectra | 64 | 10.81 / 71.88 / 127 (6.6x vs NumPy, 12x vs legacy) | 27.78 / 252 / 469 (9.1x vs NumPy, 17x vs legacy) | 125 / 1171 / 2264 (9.4x vs NumPy, 18x vs legacy) |
| rate_spectra | 256 | 27.44 / 275 / 575 (10x vs NumPy, 21x vs legacy) | 116 / 945 / 1642 (8.1x vs NumPy, 14x vs legacy) | 506 / 3929 / 6642 (7.8x vs NumPy, 13x vs legacy) |
| rate_spectra | 1024 | 116 / 1034 / 1956 (8.9x vs NumPy, 17x vs legacy) | 474 / 3800 / 6371 (8.0x vs NumPy, 13x vs legacy) | 1916 / - / 26565 (14x vs legacy) |
| finst_rate | 64 | 5.59 / 85.79 / 97.21 (15x vs NumPy, 17x vs legacy) | 17.89 / 298 / 322 (17x vs NumPy, 18x vs legacy) | 71.61 / 1212 / 1113 (17x vs NumPy, 16x vs legacy) |
| finst_rate | 256 | 17.89 / 303 / 435 (17x vs NumPy, 24x vs legacy) | 72.04 / 1075 / 1011 (15x vs NumPy, 14x vs legacy) | 292 / 4411 / 3857 (15x vs NumPy, 13x vs legacy) |
| finst_rate | 1024 | 70.64 / 1086 / 1450 (15x vs NumPy, 21x vs legacy) | 294 / 4373 / 4108 (15x vs NumPy, 14x vs legacy) | 1114 / - / 15287 (14x vs legacy) |

Extras (`--extras-only`):

| Case | GPU ms | NumPy ms | Legacy ms | GPU vs NumPy | GPU vs legacy |
|---|---:|---:|---:|---:|---:|
| `crc_batch` CRC-24 Mode S, 10^6 × 112 bits | 9.50 | 52.4 | 9632 (bit-serial, from 2000 frames) | 5.5x | 1014x |
| `poly_remainder_batch` BCH(63,16), 10^6 × 63 bits | 8.65 | 74.4 | 5797 | 8.6x | 670x |
| `Channelizer.extract_many`, 128 bands of 25 kHz to 5 MHz from 0.25 s at 50 MSps, in memory | 48.4 | 1046 | 1664 (128 × `CaptureIQ.extract` from a file) | 22x | 34x |

The channelizer fork also measured 1 s at 50 MSps from a file, with 128 bands: legacy 7184 ms, NumPy `extract_many` 3667 ms, CuPy 339 ms (295 ms with the capture already on the device).

What the benchmark shows:
- **GPU versus batched NumPy:** most primitives are 8–15x faster on the GPU. Resampling and the fused elementwise kernels are 90–250x faster.
- **Where the GPU loses:**
  - `timing_stats` is slower on the GPU at B=64 (0.36–0.48x). It is small data, so kernel launches and host syncs dominate.
  - `smooth_box` is only about 2x faster than the legacy C `ndimage` filter, because float64 is slow on the GB10.
- **Batched NumPy is not always faster than the legacy row loop.**
  - At large sizes, NumPy `detect_bursts` and `find_lines` are 1.7–3.4x slower than legacy (for example `detect_bursts` at 1024 × 65536: 2443 against 1425 ms; `find_lines`: 866 against 366 ms).
  - The cause is that the exact sort-based medians and percentiles cost more than legacy's per-row `np.median`.
  - The GPU column is the one that matters; the NumPy path is for correctness and for machines without a GPU.

### 4. Every place the legacy behaviour is not reproduced exactly
1. **`timing_stats`**
   - **Result:** 37 of the 49 frozen dicts are identical. 5 differ only in the order of histogram peaks with equal counts. 7 pick a different bin among bins with equal counts; 1 or 2 entries per dict differ (`pri_multi` 6×, `pri` 1×, `gap` / `pri_by_dur` 1×).
   - **Cause:** the legacy code orders peaks by `np.argsort(h)[::-1]`, and NumPy's sort order among equal integer counts is unspecified. My implementation takes the higher bin first.
   - **Everything else is exact:** the histograms, counts, shares, duration percentiles and duration classes.
   - **How the tests check it:** they confirm that both the legacy and the new output are valid outcomes of the legacy greedy rule over the identical histogram.
2. **`peaks.find_peaks` with `distance`:** identical to SciPy on tie-free data (0 mismatches in 3600 random rows). When peak heights are exactly equal, the order is NumPy-argsort-dependent; mine is stable, with the later sample winning. No reference spectrum contains such a tie.
3. **`occupied_bw`:** one frequency bin (61.0 Hz) off on the tones reference, 449890.1 Hz against 449951.2 Hz. The cumulative power crosses 0.995 within 1.2e-6 of the threshold. Merely storing the legacy float64-dB spectrum as float32 moves the edge by the same bin. The bpsk reference matches, and the centroid matches to within 0.5 Hz.
4. **Carrier offset (legacy `carrier_offset`):**
   - Matches to 6e-5 Hz from float32 rounding in the spectrum (1696.61890 against 1696.61895 Hz; the PSK case matches to 2e-3 Hz).
   - A batch differs from single-row calls by 6e-5 Hz.
   - `center` output differs by 3.6e-6 relative over the first 4096 samples, which follows from the offset difference.
5. **Floating-point agreement of the other primitives:**

| Primitive | Agreement |
|---|---|
| `psd_welch` against `_welch` | 2e-6 of the spectrum maximum; under 2e-4 dB in bins within 50 dB of the maximum |
| `fir_filter` against `np.convolve` / legacy `lowpass` | 2e-6 of the output maximum |
| `smooth_box` against `ndimage.uniform_filter1d` | within the 2e-5 test tolerance |
| `resample_to(method="poly")` against legacy `resample` | 2e-6 |
| `soft_pattern_search` against `_sync_corr` | 6.7e-15 |

6. **Default resampler:** `resample_to(method="fft")`, the default, is Fourier resampling and deliberately not the legacy polyphase filter. Use `method="poly"` for parity with the legacy decoders.
7. **`inst_freq`**
   - Single rows are bit-exact in both legacy forms: the decoder's `(angle*fs)/(2π)` and the measurement code's `angle*(fs/2π)`.
   - 2-D NumPy batches differ in the last float32 bit on a few samples (about 1e-8 relative), from NumPy's SIMD loops.
   - The fused GPU kernel is within 1–2 ulp of NumPy (at most 0.0625 Hz at fs = 1 MHz) and 86 % bit-identical.
   - `mix` on the GPU matches NumPy to 5e-7 relative.
8. **`detect_bursts`: exact on all 49 frozen cases on both NumPy and CuPy.** That covers counts, rounded starts and durations, 0.1 dB levels, duty, threshold and mask. Three small arithmetic differences remain:
   - **Mean level:** the burst mean is accumulated in float64; legacy used a float32 pairwise mean. They are identical after the 0.1 dB rounding here, but could differ by one digit at an exact .x5 boundary.
   - **CuPy thresholds:** differ by up to 1.9e-6 dB from float32 `log10` / `pow` ulps on CUDA.
   - **CuPy segment sums:** accumulated in a different order.
9. **Other legacy functions reproduced exactly:** `find_segments` (legacy `find_bursts`, including its mid-gap stop at the record end), `ofdm_cp`, `rate_lines`, the finst lines, `fm_demod_lines`, `am_env_lines`, `slice_bits`, `find_pattern` and the 4FSK soft symbols.
   - `ofdm_cp` takes its "ratio ≥ 4" decision on `rint(10·r)/10`, where legacy used Python's correctly rounded `round`; they differ only at exact decimal ties.
10. **Deliberate differences:**
    - Legacy `_baseline` crashes when the spectrum is shorter than one block; the new one returns a single median.
    - `normalize_outer` returns NaN rows where the legacy code skipped that phase.
11. **Channelizer (fork):**

| Path | Difference from legacy |
|---|---|
| NumPy `extract` | bit-exact |
| NumPy `extract_many` | 4.2e-7 |
| CuPy | up to 1.2e-6 relative |

   - Sample counts, rates and start times are exact.
   - The legacy quirk where q > GUARD gives overlapping pieces is reproduced on purpose.
12. **GF(2) checks:** exact.

### 5. CuPy and platform issues (CUDA 13, aarch64 GB10)
- **nvmath-python failure:**
  - Scaled `cupy.fft` transforms (`ifft`, `irfft`, `norm="ortho"`) are first offered to nvmath-python, fail with CUFFT_INTERNAL_ERROR on every call (not cached), then fall back. Each call costs about 5 ms plus a warning; for example `ifft` on (64, 65536) takes 5.7 ms against 0.99 ms.
  - All library FFTs go through `cupyx.scipy.fft`, which returns bitwise-identical results.
  - Forward `fft` with default scaling is unaffected.
  - The full benchmark recorded no nvmath warning.
- **Missing in CuPy 14.3:**
  - `maximum.accumulate`, `minimum.reduceat` and `nanpercentile`.
  - `packbits(axis=)`.
  - `cupy.arange` with a negative step and an unsigned dtype raises OverflowError (found by the GF(2) fork).
- **Slow 2-D sorts:** `cupy.sort`, `percentile` and `partition` along the last axis of a 2-D array are slow: 8.3 ms for 64 × 65536 float32, against 2.9 ms for one 1-D sort of packed (row, value) uint64 keys. I used packed keys.
- **Host sync in percentile:** `cupy.percentile` validates q with a host sync.
- **Scatter reductions:** `ufunc.at` scatter reductions were too slow for per-run max and sum (about 6 ms). A warp-per-segment `RawModule` kernel does it in 0.2 ms.
- **float64 cost:** float64 is slow on the GB10, and the float64 running sum in `smooth_box` (kept for precision) is its bottleneck.
- **TF32 guard:** `gf2` uses a float64 path when `CUPY_TF32` is set, though 0/1 operands would stay exact anyway.
- **Possible overlap:** while the GF(2) fork was timing, another user's Python process (242 MiB) appeared briefly and may have overlapped its last CuPy timings.

### 6. API notes for porting the measurement and decoders
- **Imports:**
  - `nacw/core/dsp/__init__.py` is still empty, because I could not edit it; import submodules directly, for example `from nacw.core.dsp import spectral, bursts`.
  - Private helpers live in `_util.py` and `_kernels.py`.
  - The public building blocks also include `segments.py` (run-length encoding, segment sum/max/min/median, `compact`, `pad_ragged`, `row_percentiles`) and `peaks.py` (`find_peaks` with height, distance and prominence on every row; `select_greedy`).
- **Conventions:**
  - Inputs are `(..., N)`.
  - Per-row parameters are scalars or batch-shaped arrays.
  - Ragged outputs are padded with -1 or NaN and come with a count.
  - `.row(i)` helpers (`Bursts`, `TimingStats`, `OfdmCP`, `cyclo.Lines`, `spectral.lines_row`, `cyclo.rate_row`) return the legacy list or dict forms as host copies, for tests and reports.
- **Remaining host syncs.** Data stays on the device; the syncs below are scalar or shape decisions:
  - Padding widths. Pass `max_bursts` or `k` to avoid them.
  - In `detect_bursts`, chunking and the edge-gather window sizes.
  - In `find_lines`, the band-index `nonzero` and the distance-suppression convergence test.
  - In `carrier_offset_psd_centroid` and the `cp_autocorr` CP stage, the row lengths, copied once to choose FFT sizes.
  - In `timing_stats`, the duration-class rounds.
- **Measurement port (`measure_track`), legacy function → new primitive:**
  - `CaptureIQ.extract` → `Channelizer.extract_many`, which returns views of a shared buffer, so copy a band to keep it alone.
  - `_welch` → `psd_welch(db=True)`.
  - `_lines` → `find_lines`.
  - `_baseline` → `baseline`.
  - `detect_bursts` (all 4 scales) → `bursts.detect_bursts` on the same power rows.
  - `timing_stats` → `bursts.timing_stats`.
  - `_log_hist_peaks` → `bursts.log_hist_peaks`.
  - `ofdm_cp` → `ofdm.cp_autocorr`.
  - `rate_lines` → `cyclo.rate_spectra`.
  - The finst line → `cyclo.finst_rate_spectrum`.
  - `fm_demod_lines` and `am_env_lines` → the functions of the same name in `fm`.
  - `obw99_hz` → `occupied_bw`; `centroid_hz` → `centroid`.
- **Measurement parts with no dedicated primitive yet.** They are composable from `fft`, `find_peaks(prominence)`, `segment_*` and `runs_to_mask`:
  - `envelope_periods`.
  - The deviation, level and chirp parts of `finst_features`.
  - `envelope_stats`.
  - The other `modulation_features`.
  - `_gap_depth`, `_on_cv`, `hd_sidebands`, `measure_band`.
  - The region-interval masks.
- **Decoder port, legacy → new:**

| Legacy | New |
|---|---|
| `resample` | `resample_to(method="poly")` |
| `lowpass` | `fir_filter(x, lowpass_taps(n, cut, fs))`; the caller keeps the "cutoff ≥ 0.48 fs → unchanged" check |
| `inst_freq` | `fm.inst_freq(same_length=True)` |
| `find_bursts` | `bursts.find_segments` (squares its input like legacy; `power=True` takes power) |
| `carrier_offset` / `center` | `sync.carrier_offset_psd_centroid` / `sync.center` with `on=sync.segments_mask(...)` |
| `slice_bits` | `sync.slice_bits`, returning `(bits, count)` with per-row phase and start |
| `_lmr_symbols_all_phases` | `normalize_outer(slice_all_phases(f, sps))` |
| `_paging_bits_all_phases` | `slice_all_phases(f, sps, step=sps//8) > 0` |
| `find_pattern` | `hard_pattern_search`, returning dense `(hit, n_err)`; `mask_positions` gives indices |
| `_sync_corr` | `soft_pattern_search` (pattern banks supported) |
| `crc_msb`, `poly_remainder`, `ble_crc24`, `modes_remainder` | `fec.gf2.crc_batch`, `crc_value`, `crc_ok`, `poly_remainder_batch`, `bch_syndrome_matrix` + `syndromes` |

  - GF(2) bit-order conventions are in the `gf2.py` docstring: bits are consumed in the given order unless `refin`, and registers come back MSB-first.
- **Memory knobs:** `max_bytes` (`psd_welch`, `fir_filter`, `xcorr_bank`, `gf2`), `max_samples` (`detect_bursts`), and `cache_bytes` / `max_batch_bytes` (`Channelizer`).
- **After the legacy files move:**
  - `tests/dsp/make_refs.py` imports the legacy modules from the repository root, so it will stop working; point it at their new location or retire it.
  - The tests themselves do not depend on it.
  - `tools/bench_dsp.py` drops the legacy column when the import fails.

### 7. Not done
- No push and no edits to existing files.
- The NumPy column of the 1024 × 262144 cell was not run.
- Legacy timings are extrapolated linearly from 4 rows, not run on whole batches.
- `smooth_box` is still slow on the GPU (float64 running sum).
- `timing_stats` and `find_lines` are bound by kernel launches at small batches.
