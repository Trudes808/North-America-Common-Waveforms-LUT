## Phase 8S report: the shared stage-2/3 primitives on the device, deterministic and row-independent

**Where the work is.** Branch `phase8s-shared-device` in `/home/sat3737/Documents/NACW-LUT-phase8s-shared-device`, from
`main` `1b6669b`, with `main` `25d4ca7` (phase 6B rounds 2 and 3) and then `47d67a9` (wave 3A: LoRa, NB-IoT) merged
in; the end suites ran on the merge `0def818`. Not pushed. 16 code commits of this package (`5167a96` .. `4cf72df`)
and this report; files changed: `nacw/core/dsp/` (`_util`, `afsk`, `bursts`,
`correlate`, `dsss`, `filters`, `fsk`, `hysteresis`, `nrsc5`, `paging_fe`, `ragged`, `resample`, `same`, `segments`,
`sync`, `vsb`, `vsb_eq`), `nacw/core/fec/` (`gf2`, `viterbi_batch`), and one line each in `nacw/core/nr/ssb.py`,
`nacw/core/wifi/ppdu.py` and `nacw/core/wifi/dsss_burst.py`. No stage base class, pipeline file, `types.py`, waveform
stage file, `css.py` or `lora.py` was touched. New tests: `tests/dsp/test_device_determinism.py`,
`tests/dsp/test_device_frontends.py`, `tests/dsp/test_device_coders.py`, `tests/test_row_independence.py`.
Measurement files are under `/tmp/claude-1072903897/s/319337503655/scratchpad/p8s/` (written `p8s/` below).

**How it was measured.** The audit tool `tools/audit_gpu_stages.py`, unchanged. "Before" is `main` `25d4ca7` exported
to `p8s/main_export` (the same code as this branch minus this package, before the wave 3A merge); "after" is this branch. Counts (device-to-host
copies, launches, uploads) come from CUPTI and do not depend on load. Seconds do: the before run of the test cases had
the CPU 90-94 % idle with 1-2 other project processes; the after run 21-64 % idle with 7 (two other agents' suites and
this package's own end suites). The bench pairs ran within minutes of each other at 56-85 % idle with 3-8 other
processes, and another agent's batch-cupy synthetic suite used the GPU during part of both. Read the seconds as
±30 % at best; `nvidia-smi` does not work here, so GPU sharing was judged from the process list.

### 1. Before / after per waveform (test transmitter, 20 dB case and noise, per device call)

D2H = device-to-host copies, v / d = verifier / demodulator, mean of the two cases; seconds are device verify +
demod on the 20 dB case (median of 3 timed calls), host seconds beside them show the load (host code did not change).
Flips = cases whose label, level, event count, decode counts or integrity bits differ between host and device
(`p8s/before_main_synth.jsonl`, `p8s/after_synth.jsonl`; table by `p8s/scripts/compare.py`).

| waveform | D2H v / d before | D2H v / d after | launches v / d before | launches v / d after | uploads kB before -> after | device s/call before -> after | host s/call before / after | flips before / after | max dlog10 Pfa after |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| atsc_tv | 15 / 813 | 15 / 813 | 1578 / 11100 | 1512 / 11100 | 22252 -> 9533 | 0.199 -> 0.253 | 0.178 / 0.249 | 0 / 0 | 0 |
| ble_beacons_trackers | 60 / 1 | **18** / 1 | 670 / 22 | 542 / 22 | 14 -> 13 | 0.016 -> 0.019 | 0.222 / 0.297 | 0 / 0 | 0 |
| bluetooth_classic | 40 / 1 | **12** / 1 | 450 / 30 | 400 / 30 | 717 -> 717 | 0.013 -> 0.016 | 0.059 / 0.073 | 0 / 0 | 0 |
| bluetooth_le | 60 / 1 | **17** / 1 | 654 / 22 | 520 / 22 | 14 -> 13 | 0.017 -> 0.024 | 0.203 / 0.255 | 0 / 0 | 0 |
| bluetooth_le_data | 83 / 0 | **30** / 0 | 827 / 0 | 682 / 0 | 454 -> 453 | 0.023 -> 0.071 | 0.200 / 0.217 | 0 / 0 | 0 |
| dect | 55 / 2 | **14** / 2 | 570 / 16 | 503 / 16 | 13 -> 12 | 0.008 -> 0.037 | 0.015 / 0.014 | 0 / 0 | 0 |
| dmr | 54 / 0 | **26** / 0 | 501 / 0 | 432 / 0 | 15 -> 14 | 0.007 -> 0.006 | 0.005 / 0.005 | 0 / 0 | 0 |
| eas_same_afsk | 18 / 0 | **8** / 0 | 413 / 0 | 352 / 0 | 2 -> 0 | 0.006 -> 0.006 | 0.019 / 0.020 | 0 / 0 | 0 |
| flex | 37 / 2 | **14** / 2 | 408 / 38 | 466 / 38 | 16 -> 15 | 0.007 -> 0.006 | 0.009 / 0.008 | 0 / 0 | 0 |
| fm_broadcast | 21 / 0 | 17 / 0 | 326 / 0 | 294 / 0 | 854 -> 851 | 0.007 -> 0.005 | 0.094 / 0.094 | 0 / 0 | 0 |
| hd_radio_fm | 13 / 42 | 13 / 42 | 186 / 420 | 190 / 420 | 4787 -> 4787 | 0.022 -> 0.074 | 0.033 / 0.093 | 0 / 0 | 0 |
| ieee802154_oqpsk | 41 / 0 | **11** / 0 | 378 / 8 | 308 / 8 | 13 -> 13 | 0.007 -> 0.021 | 0.019 / 0.050 | 0 / 0 | 0 |
| itron_ert | 53 / 4 | **24** / 4 | 570 / 14 | 502 / 14 | 14 -> 13 | 0.007 -> 0.009 | 0.009 / 0.024 | 0 / 0 | 0 |
| lte_downlink | 23 / 0 | 23 / 0 | 250 / 0 | 253 / 0 | 24 -> 24 | 0.057 -> 0.062 | 0.096 / 0.122 | 0 / 0 | 1.8e-05 |
| lte_m | 23 / 0 | 23 / 0 | 249 / 0 | 252 / 0 | 24 -> 24 | 0.059 -> 0.067 | 0.096 / 0.110 | 0 / 0 | 0 |
| lte_ul | 10 / 5 | 10 / 5 | 178 / 13 | 178 / 13 | 792 -> 792 | 0.013 -> 0.017 | 0.048 / 0.084 | 0 / 0 | 4.2e-05 |
| mode_s_adsb_1090 | 11 / 1 | 9 / 1 | 147 / 16 | 131 / 16 | 524 -> 524 | 0.005 -> 0.006 | 0.025 / 0.034 | 0 / 0 | 0 |
| noaa_weather_radio | 28 / 0 | 23 / 0 | 850 / 0 | 818 / 0 | 118 -> 117 | 0.008 -> 0.009 | 0.004 / 0.004 | 0 / 0 | 0 |
| nr_fr1_dl | 80 / 0 | 80 / 0 | 2042 / 68 | 2042 / 68 | 691 -> 691 | 0.038 -> 0.058 | 0.332 / 0.633 | 0 / 0 | 0.0021 |
| nr_ul | 101 / 0 | 101 / 0 | 1163 / 0 | 1163 / 0 | 4148 -> 4148 | 0.080 -> 0.112 | 0.208 / 0.272 | 0 / 0 | 1.1e-05 |
| p25_phase1 | 49 / 1 | **17** / 1 | 516 / 4 | 438 / 4 | 14 -> 13 | 0.015 -> 0.017 | 0.012 / 0.014 | 0 / 0 | 0 |
| pocsag | 39 / 0 | **16** / 0 | 536 / 20 | 590 / 20 | 13 -> 13 | 0.008 -> 0.010 | 0.026 / 0.039 | 0 / 0 | 0 |
| uat_978 | 41 / 0 | **10** / 0 | 642 / 10 | 592 / 10 | 2 -> 1 | 0.015 -> 0.015 | 0.034 / 0.038 | 0 / 0 | 0 |
| wifi_80211b_dsss | 52 / 3 | 52 / 3 | 3188 / 202 | 2942 / 202 | 29 -> 29 | 0.064 -> 0.081 | 0.019 / 0.022 | 0 / 0 | 0 |
| wifi_awdl_apple | 11 / 10 | 9 / 10 | 744 / 134 | 740 / 134 | 10 -> 10 | 0.016 -> 0.021 | 0.020 / 0.024 | 0 / 0 | 0 |
| wifi_direct_nan | 11 / 10 | 9 / 10 | 744 / 134 | 740 / 134 | 9 -> 9 | 0.016 -> 0.023 | 0.020 / 0.024 | 0 / 0 | 0 |
| wifi_eht_80211be | 23 / 20 | 21 / 20 | 621 / 10 | 618 / 10 | 1 -> 1 | 0.010 -> 0.015 | 0.007 / 0.008 | 0 / 0 | 0 |
| wifi_he_80211ax | 30 / 26 | 28 / 26 | 628 / 16 | 626 / 16 | 1 -> 1 | 0.011 -> 0.016 | 0.008 / 0.010 | 0 / 0 | 0 |
| wifi_ht_80211n | 20 / 30 | 18 / 30 | 618 / 1060 | 616 / 1060 | 63 -> 63 | 0.053 -> 0.058 | 0.098 / 0.103 | 0 / 0 | 0 |
| wifi_ofdm_80211ag | 14 / 18 | 12 / 18 | 760 / 567 | 757 / 567 | 22 -> 22 | 0.031 -> 0.038 | 0.042 / 0.044 | 0 / 0 | 0 |
| wifi_vht_80211ac | 26 / 22 | 24 / 22 | 624 / 12 | 621 / 12 | 1 -> 1 | 0.012 -> 0.017 | 0.006 / 0.008 | 0 / 0 | 0 |
| **sum of the per-call means** | **2155** | **1716** | **35965** | **34754** | | | | **0 / 0** | |

What the counts say: the burst / FSK waveforms (both Bluetooth front ends, DECT, P25, DMR, POCSAG, FLEX, 802.15.4,
ERT, UAT, SAME) read back 2.2x to 4.1x less per call, because their shared front end no longer reads at the
boolean-mask scatters, the resampler's filter design, the segment finder, the sync searches and the burst DCs. The
waveforms whose reads are in their own stage files or family modules (ATSC's `segment_time`, Wi-Fi's `Ppdus.host`,
NR's `refine`, the LTE helpers) are unchanged here, as expected: those are the family packages' work. POCSAG and FLEX
verify launch a few more kernels on these one-burst cases (the segmented percentile replaces one device percentile
per burst: fewer reads and launches with several bursts, more with one). The device seconds rose for most waveforms
between the two runs, and so did the host seconds of unchanged host code (NR 0.33 -> 0.63 s, ERT 0.009 -> 0.024 s):
the after run was the contended one. Two A/B pairs taken back to back (main against this branch, alternating, 5
timed calls) are the better time comparison: POCSAG verify 5.99 -> 5.26 ms, HD Radio verify 4.05 -> 4.70 ms (see
section 5, the cost of the padding-invariant sum), HD Radio demod 20.9 -> 22.3 ms (no code change on its path; noise),
DECT, 802.15.4 and LE data within the spread of the pairs.

**The nine stress captures** (`bench --slow`: stage 1 batched on CuPy in every run; host ladder = stages on host
arrays, device ladder = on device arrays, the waveform files still calling one row at a time;
`p8s/final/bench_before.jsonl`, `bench_after.jsonl`, rendered in `p8s/final/table_bench_*.md`):

| capture | ladder s host before / after | ladder s device before / after | pinned rows device before / after |
|---|---:|---:|---|
| FM 88-108 MHz | 5.5 / 5.6 | 1.8 / 1.6 | ok / ok |
| 700 MHz downlink | 38.6 / 43.1 | 6.3 / 7.3 | ok / ok |
| ISM 900 | 2.7 / 3.4 | 0.5 / 0.5 | ok / ok |
| ADS-B / DME | 0.6 / 0.8 | 0.04 / 0.05 | ok / ok |
| UHF TV | 20.3 / 20.4 | **6.0 / 3.2** | **1 diff / ok** (the printed pilot SNR) |
| 5 GHz ch36 | 1.6 / 1.6 | 0.3 / 0.3 | ok / ok |
| 850 MHz uplink | 15.6 / 15.6 | 10.2 / 10.4 | ok / ok |
| narrow 2.4 GHz | 52.3 / 48.0 | 5.8 / 6.2 | ok / ok |
| 2.4 GHz 100 MSps | 92.8 / 92.0 | 16.9 / 16.6 | ok / ok |
| **sum** | **229.9 / 230.5** | **47.7 / 46.3** | 8 / **9** exact |

Pinned rows of the host ladder: ok on all nine, before and after. Stage errors and exceptions: 0 in all 36 runs.
Per waveform and stage the only large mover is **ATSC verify on device arrays: 3.28 -> 0.45 s** on the UHF capture
(the fold and matched-filter tables, section 4); everything else is within the noise of the pairs, as the brief
expected while the waveform files call one row at a time. The after bench ran with this branch at `8cc5910`..`111e214`,
before the last commit (`4cf72df`, convolution FFT lengths back to each backend's own, section 3): two stages were
slower on the device in that run (LTE downlink verify 2.85 -> 3.80 s, 802.11b verify 0.25 -> 0.40 s), and the last
commit removes the cause I measured (cuFFT on 11-smooth lengths). A device-ladder bench of the final code
(`p8s/final/bench_final.jsonl`) ran with 6 other project processes and gave 57.5 s for the device ladders (LTE downlink
verify 6.8 s, worse than both earlier runs, as were stages this package did not touch): too loaded to compare, so I do
not quote it as a result. All nine pinned checks were ok in it, 0 stage errors.

**Real emissions** (78 recorded calls of the after bench replayed host against device, `p8s/final/real_after.jsonl`):
0 exceptions, 0 result differences, max |dlog10 Pfa| 1.2e-5. Printed measurements that moved: one BR/EDR carrier
offset by 1 Hz (as in the audit); **the ATSC pilot SNR no longer moves** (it moved on both ATSC calls in the audit).
On those real ATSC windows the verifier's uploads fell from 2.59 GB to 106 kB (3 s window) and from 863 MB to 35 kB
(1 s window), and its device time from 2.42 to 0.26 s and from 0.81 to 0.105 s (7.7x to 9.3x; host 6.5 s and 2.3-3.0 s).
The replay process started before the last commit and kept the modules it had loaded.

**The batched entry points** (`batch --count`, B = 8 and 32, `p8s/before_main_batch.jsonl`, `after_batch.jsonl`):

| entry point | B | device batch ms / row before -> after | launches per batch call | D2H per batch call | D2H per one-row call |
|---|---:|---:|---:|---:|---:|
| atsc_tv | 8 / 32 | 3.6 -> 2.8 / 2.2 -> 2.2 | 1572 -> 1505 / 1576 -> 1509 | 33 / 99 (same) | 15 (same) |
| eas_same_afsk | 8 / 32 | 1.5 -> 1.6 / 1.5 -> 1.5 | 569 -> 510 / 581 -> 522 | **25 -> 14** / **25 -> 14** | 25 -> 14 |
| noaa_weather_radio | 8 / 32 | 1.0 -> 1.2 / 0.4 -> 0.5 | 966 -> 928 / 1286 -> 1262 | 33 -> 26 / 43 -> 36 | 33 -> 26 |
| wifi_ofdm_80211ag | 8 / 32 | 1.8 -> 2.3 / 0.6 -> 0.7 | 1637 -> 1629 / 1801 -> 1792 | 17 -> 14 / 18 -> 15 | 15 -> 12 |
| hd_radio_fm | 8 / 32 | 2.0 -> 2.3 / 2.0 -> 2.1 | 289 -> 293 / 629 -> 633 | 34 / 106 (same) | 13 (same) |
| nr_fr1_dl | 8 / 32 | 27.9 -> 29.5 / 27.2 -> 29.5 | 1536 / 1552 (same) | 91 / 187 (same) | 63 (same) |
| lte_ul (helper) | 8 / 32 | 9.6 -> 11.2 / 8.0 -> 9.3 | 1260 / 2612 (same) | 116 / 222 (same) | 39 (same) |

### 2. Row independence

Criterion (`tests/test_row_independence.py`): verified, counts and every structural result equal exactly; floats to
1e-6 in log10 Pfa. Bit equality is not available even for row-local algorithms, and I measured why: SciPy's pocketfft
computes several real transforms at once in SIMD lanes and rounds them differently from one transform alone (`rfft`
of a (32, 61 191) batch differs from the rows alone in the last bit; complex `fft` of that batch does not, of
(3, 26, 2048) against (3, 27, 2048) does), and cuFFT's batched r2c plan differs from the single one at 61 191 (not
at 2048, 12 288, 39 200, 1 330 560). A structural dependence on the batch moves a count, which the criterion catches.

| entry point (audit adapter) | before: rows differing, B = 8 / 32 | after, at the entry point | the shared-layer fix | entry point fixed by |
|---|---|---|---|---|
| ATSC `front_end` + `search` + `field_events` | 0 / 0, both backends | 0 / 0 (test passes) | – | – |
| NOAA `front_end` + `search` + `decide` | 0 / 0 | 0 / 0 (test passes) | – | – |
| Wi-Fi `ppdu.front_end` | 0 / 0 (rows); `n_phy` a batch total | rows 0 / 0; per-row counts: failing test | – (core/wifi) | **F4** |
| SAME `front_end` + `search` + `result_of` | 0 / 1 (1.1e-3: a bit count moved by one) | unchanged until wired | `same.search(rows_per_group=)` -> `afsk_demod(groups=)`; tested per emission at B = 32, both backends | **F3** (one argument); with it simulated, B = 32: **0 rows differ, both backends, and the one-row results equal today's** (`p8s/scripts/same_wired.py`) |
| HD Radio `front_end` + `search` | 2 / 18 (log10 Pfa up to 2.1 / 6) | unchanged until wired | `nrsc5.ofdm_symbols(per_row=True)`, `sync_scores(n_sym=)`: each row's symbols, agreements and check counts exactly as alone (tested, both backends) | **F3** (stage file: per-row `n_sym`, `st.n[b]`) |
| NR `front_end` + `search` | 3 / 3 (one bound -2 819 -> -2 617) | unchanged | – (core/nr) | **F2** (`ssb.nr_grid`: symbol count per row) |
| LTE uplink helper `pusch_transmissions` | 8 / 8 (all rows; up to 10 / 17 in log10) | unchanged | – (core/lte) | **F2** (pooled floor, row-count-keyed magnitudes, `max_segments * E`) |

Same numbers on NumPy and CuPy in every row of this table (`p8s/rowind_before.jsonl`, `rowind_after.jsonl`). The
entry-point tests of the five rows marked F2 / F3 / F4 are `xfail(strict=True)` with the change each needs: they turn
into failures the day the fix lands, so the family package removes the mark.

### 3. Item 1: the backends agree by construction

- **FFT lengths** (`_util.fft_len`, `5167a96`; scoped in `4cf72df`). `fft_len(n, real)` is SciPy's `next_fast_len` on
  both backends, so a padded length and the frequency grid built on it are the host's. It is used where a length sets
  a grid: `vsb.pilot_search` (the ATSC pilot periodogram). Effect: the device pilot SNR no longer moves (it moved 0.19 dB
  in the audit; 0 of 2 real ATSC calls now; the UHF device ladder's one differing pinned cell is gone). Linear
  convolutions (`correlate.xcorr_bank`, `_real_xcorr`, `dsss._corr_valid`, `filters.fir_filter`, `vsb_eq`) go through
  `_util.conv_len`, each backend's own fastest length: a zero-padded linear convolution depends on the length only in
  rounding, and cuFFT runs SciPy's 11-smooth lengths 1.0x to 1.6x slower than cupyx's 7-smooth ones (measured: 3 990 000
  points 3.5 against 2.2 ms per FFT pair, 1 328 125 0.72 against 0.50 ms). I first applied the rule everywhere (the
  brief's wording) and measured the cost on the stress captures (section 1) before narrowing it to the audit's
  "wherever a length sets a grid". On the host every length is exactly what it was. `cupyx.scipy.signal.oaconvolve`
  (inside `fir_filter`'s default path) keeps its own block lengths: linear, rounding only.
- **Tied sorts** (`cad13f5`). `kind="stable"` on `core/wifi/ppdu.py:409` (duplicate PPDU removal) and
  `core/nr/ssb.py:367` (PSS candidates). NumPy's default argsort reorders ties above 16 entries (measured 50 of 50
  random cases at 17 and more), CuPy's is stable (installed `cupy/_sorting/sort.py`). Before changing a host sort I ran a
  probe (a scratch copy of the tree, both sorts computed on every call) on seven stress captures with the legacy engine
  and the Wi-Fi / NR / Mode S unit tests: the PPDU selection and the PSS candidate sets were identical in all 12 + 36
  PPDU calls and 192 + 162 PSS calls (the order differed in 2 PPDU calls, among dropped entries only). The UHF and FM
  captures were not in the probe; the end suites cover them. The third tied sort, `mode_s_adsb_1090.py:162`, is in a stage
  file (F6, section 7); its branch (more than 20 000 candidates) was never reached in the probe.
- **Float atomics** (`520b4bc`, `dbbba8f`). `ragged.bincount_sum(idx, w, n)`: `np.bincount` on the host; on the device a
  stable sort by bin and a float64 sum per bin in index order, NumPy's order of addition, so equal inputs give
  bit-equal sums (tested). Used by `core/wifi/dsss_burst.fold_blocks` (the 802.11b burst finder). `dsss.fold_phase`
  (ATSC segment sync and comb, 802.11b despreading) no longer builds the (W,) bin table on the host: a kernel computes
  the host's bins exactly (candidates near a bin edge use the host's formula) and sums each bin in float64 in a fixed
  order; counts equal the host's, sums equal NumPy's to 1e-14, repeated calls bit-equal (tested), 2.1 ms per 21.5 M
  sample row against 350 ms for table, upload and atomics. `dsss._prefix_max`: `np.maximum.accumulate` on the host
  (same values), one kernel on the device instead of 2 log2(n) launches.

### 4. Items 3 and 4: front ends and coders

**Shared burst and FSK front ends (item 3).**
- `segments.py` (`7b7280b`): `runs` one read (was 4), `run_labels` and `runs_to_mask` none (4, 2), `pad_ragged` and
  `compact` none with a width given (3, 5) and one without (4, 6): scatters through `xp.where` into a spare column, run
  edges by one `nonzero`, counts by `searchsorted`.
- `resample.py` (`1fb0be6`): `resample_to(method="poly")` passes the Kaiser prototype designed once (`poly_taps`) to
  both backends; host bit-equal to SciPy's own call (5 rates x 3 dtypes), device 0 reads and 0 uploads (cupyx
  redesigned it with 4 reads every call), 0.39 -> 0.11 ms on (4, 200 000).
- `bursts.find_segments`, `hysteresis.find_segments_hysteresis` (`4d33d86`): flags instead of compactions, 13 -> 1 read
  (15 -> 2 without `max_segments`), 16 -> 2 (18 -> 3); equal to the host on 52 random batches.
- `filters.lowpass_taps` (`d16c3c0`): designed once per parameter set, kept on the device.
- `sync.segments_mask`, `fsk.find_sync`, `paging_fe.find_sync_bank`, `fsk.fsk_front_end`, `paging_fe.paging_front_end`
  (`fca0b04`): no boolean indexing; every sync search returns its hits in one packed transfer (`fsk.hit_table`); the
  front end's segment table and its burst DCs in one transfer each; the paging DC of every burst by one
  `ragged.segment_percentile` (NumPy's percentile arithmetic) instead of a device percentile and a read per burst.
  Host results of 11 FSK verifiers x 3 cases (verified, bound, events, evidence, measurements) bit-identical to the
  previous commit.
- Not done in item 3: `fsk_front_end` and `FskFront` over (rows, samples) (they are still one row; the read
  reductions above are what a rows version will be built from), `sync.carrier_offset_psd_centroid` (still copies the
  row lengths to choose the Welch sizes), `spectral.psd_welch`'s per-chunk `isfinite` read (it is stage 1's too; I
  left it rather than risk stage 1's pinned rows), `sync.slice_all_phases`' loop over phases.

**Shared coders and OFDM / DSSS pieces (item 4).**
- ATSC tables (`dbbba8f`, `8cc5910`): the fold (above); the pilot Hann window, the matched filter's bin tables and the
  comb half mask made once on the device (`_util.device_const`) or computed there. The ~830 MB per 1 s window is gone:
  on the real windows 863 MB -> 35 kB per verify call (section 1).
- `gf2.crc_ragged` / `crc_ok_ragged` (`13ba78b`): the CRCs of packets of different lengths in one matrix product with
  no read back (message moved to the row's end, init-0 map, the init's zero-input response after each packet's own
  length from a table, then refout / xorout). Equal to `crc_batch` packet by packet for CRC-16 CCITT-FALSE, KERMIT
  (reflected), Mode S, BLE CRC-24 and CRC-32 (reflected), both backends. Existing gf2 functions unchanged.
- `viterbi_batch.viterbi_tailbiting` (`b1ead0f`): ConvCode's wrap-around tail-biting decode (three copies, equal start
  metrics, best final state, middle copy) for a batch in one `viterbi_batch` call. Against ConvCode on 2000 LTE BCH
  words per SNR: identical bits and metrics (to 2e-7) at 6, 2, 0 and -2 dB on both backends; at -4 dB 2 of 2000 words
  differ (float32 against float64 path metrics at a near-tie; ConvCode itself decodes 1773 of those 2000 wrongly).
- `RsBatch` against `rs.ReedSolomon` on UAT's three codes (`111e214`, the audit's parity test): 900 words with 0 .. t + 3
  symbol errors (234 decoder failures): 0 disagreements in corrected word, error count or failure, both backends.
- Not done in item 4: `ofdm_rx.py` and `correlate.py` beyond the FFT length (no read site of theirs is in the audit's top
  list); `rs_batch`'s Berlekamp-Massey loop (2 761 launches per ATSC demod call on the test case); `vsb_eq._equalize`'s
  per-chunk index uploads (9-15 MB per ATSC demod call on the 35 ms case); packing bits on the device in `gf2.pack_bits`
  exists already and was not changed. ATSC's trellis step loop (`core/fec/atsc.py`) is F3's per the audit.

### 5. What moved on the host path, and costs

Nothing was re-pinned. Every function changed keeps its NumPy computation (most device branches are `if xp is not np`
beside the unchanged host code); where the host code itself changed, I checked it bit for bit against the previous
code: `afsk_demod` against HEAD on random batches (all outputs), the FSK verifiers (above), `resample_to` against SciPy,
`_prefix_max`, `pilot_search`'s cached window. The two sorts changed host code; the probe above found no selection
that differs. The end suites (section 8) are the check on the pinned rows.

Costs, measured: `ragged.row_sums` (the padding-invariant device sum used by the AFSK demodulator and by
`nrsc5.sync_scores`) is a few more launches than CuPy's sum: HD Radio verify 4.05 -> 4.70 ms in a back-to-back pair.
`bincount_sum` on the device is a sort plus a kernel: 2.3 ms against 1.3 ms for the atomic bincount on 2 M weights.
`compact` scatters every sample instead of compacting by `nonzero` (no read, more memory traffic on long sparse rows).
The device's rounding changed where its reductions changed (AFSK, HD Radio's D^2, the fold, the resampler's taps);
section 1 shows no flips and |dlog10 Pfa| as before.

### 6. Item 2 in detail

- SAME (`d630958`): `afsk_demod` sized the drift estimator's block count from the call's longest burst and summed over
  the padded width; a burst's bit rate (hence its bit count) depended on the other emissions' bursts (one emission of 32:
  520.842 -> 520.807 baud, 471 -> 470 bits). `afsk_demod(groups=)` demodulates each group as a call of its own (its own
  width and block count; sums by `ragged.row_sums`: grouped slices on NumPy, bit-equal to the group alone; a fixed-order
  kernel on CuPy whose sum does not depend on padding; CuPy's own `sum` does, measured), and `same.search(rows_per_group=)`
  groups one emission's bursts. Default unchanged (host bit-identical to HEAD).
- HD Radio (`612440d`): as in section 2. Shared-layer test: two of 8 rows have 120 symbols (the default gives all 119);
  with per-row counts each row's agreements and check counts equal the row alone exactly.
- NR, LTE uplink, Wi-Fi counts: not in the shared layer; failing tests and descriptions (section 7).

### 7. Handed to the family packages (call sites and failing tests)

- **F2**: `core/nr/ssb.py:228` `nr_grid`: `n_sym` from `int(to_host(st).max())` over the rows: count per row and mask
  (as `nrsc5.ofdm_symbols(per_row=True)`); test `test_entry_point_rows_equal_rows_alone[nr_fr1_dl-*]` (xfail).
  `core/lte/uplink_rx.py:406-409` (noise floor pooled over all rows), `:135` / `:562` (`_rayleigh` keyed by chunk start
  and row count), `core/lte/uplink.py:507` (`max_segments * E`); test `[lte_ul-*]` (xfail). LTE BCH:
  `core/fec/lte_bch.py:168` `bch_decode` can use `viterbi_tailbiting(-soft)` (equal to ConvCode down to -2 dB, above).
- **F3**: `stage2_verify/waveforms/eas_same_afsk.py:87` and `noaa_weather_radio.py:241`: pass
  `rows_per_group=<host rows per emission>` to `same.search`; test `[eas_same_afsk-*]` (xfail). `hd_radio_fm.py:126-150`:
  `ofdm_symbols(..., per_row=True)`, `sync_scores(Y, SHIFTS, n_sym=n_rows)`, each row's own `n_sym`,
  `Y[b, :n_rows[b]]`, `st.n[b]` in `_set_best` / `_search_row`; test `[hd_radio_fm-*]` (xfail). HD Radio PIDS
  (`core/fec/nrsc5_pids.py:88-119`): `viterbi_tailbiting(llr, K=7, gens=<PIDS generators>)`. ATSC: `atsc_tv.py:62-63`
  `segment_time` (1 612 of the 1 641 reads per ATSC call), `core/fec/atsc.py:141-161` trellis.
- **F4**: `core/wifi/ppdu.py` `front_end`: `n_phy`, `n_tested`, `n_candidates` per row; test
  `test_wifi_front_end_counts_per_row` (xfail). FCS: `core/wifi/mac.py:126-140` can use
  `gf2.crc_ok_ragged(bits, n, 0x04C11DB7, 32, 0xFFFFFFFF, 0xFFFFFFFF, True, True)` (byte-aligned PSDUs).
- **F1**: BLE CRC-24 (`core/ble`), BR/EDR CRC-16 (`stage3_demod/waveforms/bluetooth_classic.py:189-196`) through
  `gf2.crc_ragged` / `crc_ok_ragged` (tested with the BLE polynomial and init).
- **F5**: `stage2_verify/waveforms/dmr.py:119-139` `_midrange` per burst: one `ragged.segment_percentile` as
  `paging_fe.paging_front_end` now does.
- **F6**: `stage2_verify/waveforms/mode_s_adsb_1090.py:162` `xp.argsort(-level)` -> `kind="stable"` (above 20 000
  candidates the kept set differs between backends on ties); 802.15.4 `crc16_kermit` per packet ->
  `gf2.crc_ok_ragged(..., 0x1021, 16, 0, 0, True, True)`; UAT RS per word -> `RsBatch(0x187, 120, nroots)` (tested equal);
  `itron_ert.py:264-266` `hit_events`.

### 8. Suites

All on the merged final tree `0def818` (this branch with `main` `47d67a9`), with every pinned file as `main` has it;
logs in `p8s/final2/`.

| suite | result |
|---|---|
| fast suite, GPU tests on (`python -m pytest -q`) | **1921 passed**, 0 failed (9 min 46 s) |
| real captures, legacy + batch-numpy, `NACW_SLOW_REAL=1` (9 captures incl. 100 MSps) | **18 passed** (54 min) |
| real captures, batch-cupy, `NACW_SLOW_REAL=1` | **9 passed** (6 min 37 s) |
| synthetic end-to-end (`NACW_SYNTH_DIR`, 189 captures), batch-cupy | **1 passed** |
| synthetic end-to-end, legacy + batch-numpy | **2 passed** (47 min) |
| negative sets, full (`-m "slow or not slow"`, NumPy) | **1150 passed, 1 skipped** (the skip is the test's own: one waveform's frames are another's packets), 28 min |
| row independence (`tests/test_row_independence.py`, slow included) | 14 passed, 10 xfailed (the five entry points handed to F2 / F3 / F4, both backends) |
| `tests/test_wf_nbiot.py`, `tests/test_wf_lora_us915.py` (wave 3A, which use `viterbi_batch` and `gf2`) + `tests/dsp/` | 379 passed |

Earlier, on the tree before the second merge (`4cf72df` + `main` `25d4ca7`): fast suite 1858 passed; real captures
batch-cupy 9 passed; synthetic batch-cupy 1 passed; one host real-capture run interrupted by my own commit (section 9).

### 9. Not finished, and what was not run

- **Item 3 is not complete.** `fsk.fsk_front_end` / `FskFront` still take one row (no (rows, samples) version with
  per-row valid lengths); `sync.carrier_offset_psd_centroid` still reads the row lengths back to choose its Welch
  sizes; `spectral.psd_welch` still reads an `isfinite` flag per chunk (shared with stage 1; left alone);
  `sync.slice_all_phases` still loops over phases. What is done is the read and launch reduction underneath (section 4).
- **Item 4 is partly done**: the ATSC tables (the largest hot spot), the ragged CRC, the tail-biting Viterbi and the RS
  parity test. Not done: `rs_batch`'s Berlekamp-Massey loop as a kernel, `vsb_eq._equalize`'s per-chunk uploads,
  anything in `ofdm_rx.py`.
- **Row independence at the entry points** needs the family packages: SAME and HD Radio (F3, the shared layer is ready and
  tested), NR and the LTE uplink helper (F2), Wi-Fi per-row counts (F4). Their tests are written and xfail(strict).
- **Seconds were never measured on a quiet machine.** Two other agents' suites (and, in the after runs, this package's
  own end suites) ran throughout; the host times of unchanged host code moved by up to 1.9x between runs. Counts are
  the result; device seconds are indicative only, except ATSC's (3.28 -> 0.45 s on the stress capture, 7.7x to 9.3x on
  the real windows), which is far outside the noise.
- **Code versions behind some measurements**: the test-case and entry-point measurements, the after bench and the real
  replay ran on `8cc5910`..`111e214` (before `4cf72df`); `4cf72df` changes only device FFT lengths of linear
  convolutions (no read or launch counts change). The end suites ran on the merged final tree `0def818`.
- **One interrupted suite run**: my first host real-capture run failed on the UHF capture with an `ImportError` because
  I committed `4cf72df` while it ran (a lazily imported module saw the new `_util` and the old one already loaded). I
  stopped it and re-ran everything on the final tree; the UHF capture passes on both `111e214` and `4cf72df` when run
  alone. Lesson kept: no edits while a suite runs.
- **The tied-sort probe** did not include the UHF and FM captures; the end suites cover their pinned rows.
- **Commit hygiene**: `d16c3c0` (lowpass taps) committed a test file that already calls `fsk.hit_table`, which arrives in
  the next commit (`fca0b04`): that one commit's tests fail if checked out alone.
- **Not run**: the live replays (`audit_gpu_stages.py live`), quiet-machine timings, `real --fill` and the sweep looks.
- **No stage figure** was regenerated: nothing here changes a label on any capture (the pinned rows did not move).

### 10. Files

- Code: `nacw/core/dsp/{_util,afsk,bursts,correlate,dsss,filters,fsk,hysteresis,nrsc5,paging_fe,ragged,resample,same,segments,sync,vsb,vsb_eq}.py`,
  `nacw/core/fec/{gf2,viterbi_batch}.py`, one line each in `nacw/core/nr/ssb.py`, `nacw/core/wifi/ppdu.py`,
  `nacw/core/wifi/dsss_burst.py`.
- Tests: `tests/dsp/test_device_determinism.py`, `tests/dsp/test_device_frontends.py`, `tests/dsp/test_device_coders.py`,
  `tests/test_row_independence.py`.
- Measurements (`p8s/`): `before_main_synth.jsonl` / `after_synth.jsonl` (test cases), `before_main_batch.jsonl` /
  `after_batch.jsonl` (entry points), `rowind_before.jsonl` / `rowind_after.jsonl` (row independence),
  `final/bench_before.jsonl` / `bench_after.jsonl` (stress captures), `final/real_after.jsonl` (real replay),
  `final/*.log` (suites), `probe/sortprobe.jsonl` (the tied-sort probe), `scripts/` (the checks quoted here).
- No stage figure was regenerated: nothing here changes what is labelled on a capture (the pinned rows are unchanged).
