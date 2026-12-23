# Phase 13S: stage 1 on the device at wide rates, and the wide looks run again

Branch `phase13s-stage1-wide` from local `main` `5e0247e`. Not pushed. 2026-12-23.
Code: `f03ef62` (`b8bef0c` before it holds item 1's documents and figures; later commits hold one figure and this report).
Scratch: `/tmp/claude-1072903897/s/319337503655/scratchpad/p13s/` (`ref/` the wide looks on `5e0247e`, `new/` on `f03ef62`).

## In short

- **Stage 1 of one second at 491.52 MSps: 25.1 s -> 8.9 s** (5300 MHz look) and 31.8 -> 8.9 s (1500 MHz). The whole command: 31.3 -> 13.0 s and 41.6 -> 18.1 s.
- **Nothing moved.** All 61 wide looks on the final code against the starting commit: 60,960 of 60,960 boxes equal in every column, evidence text included. No pin changed, no file under `tests/data` touched.
- Peak device memory fell: 6.1 -> 5.4 GB and 7.5 -> 6.3 GB.
- **The wide looks whole on `5e0247e`**: confirmed boxes 8,231 -> 8,175 against phase 11A. The 58 boxes that fell are all in three 2.4 GHz looks and all come from the charge on identities, checked by taking it out.
- What cost the time was reading and writing the band again and again (derived signals, float64 copies, index arrays, sorts), not transfers and not FFT plans. FFTs are now about a third of a window.

## 1. The wide looks, whole, on `5e0247e`

61 looks, device stages, no receiver profile, one process each, 0 fallbacks, 2,800 s in all. Phase 11A ran 50 of them (not the eleven `x410_rt`).

| | looks | boxes | open | service, best guess | clock interference | receiver's own | verified | confirmed |
|---|---|---|---|---|---|---|---|---|
| all looks | 61 | 60,960 | 13,265 | 13,300 | 22,905 | 115 | 2,074 | 9,301 |
| each recording once | 44 | 47,614 | 7,500 | 10,819 | 19,210 | 66 | 1,844 | 8,175 |
| ... phase 11A | 44 | 47,614 | 7,474 | 10,799 | 2,157 | 17,121 | 1,832 | 8,231 |
| `x410_rt`, first time since 10W | 11 | 13,346 | 5,765 | 2,481 | 3,695 | 49 | 230 | 1,126 |

Per radio and rate, each recording once (this run / phase 11A; clock and receiver together, since 11A called both the receiver's):

| radio, MSps | looks | boxes | open | service, best guess | clock + receiver | verified | confirmed |
|---|---|---|---|---|---|---|---|
| N320 50 | 9 | 6,752 | 1,792 / 1,792 | 1,082 / 1,082 | 1,947 + 0 / 1,947 | 928 / 928 | 1,003 / 1,003 |
| N320 61.44 | 6 | 7,978 | 1,633 / 1,652 | 1,485 / 1,489 | 3,103 + 5 / 3,085 | 98 / 98 | 1,654 / 1,654 |
| N320 62.5 | 2 | 552 | 304 / 304 | 71 / 71 | 118 + 3 / 121 | 0 / 0 | 56 / 56 |
| N320 100 | 8 | 4,665 | 883 / 860 | 1,487 / 1,497 | 174 + 3 / 185 | 196 / 195 | 1,922 / 1,928 |
| N320 200 | 8 | 7,629 | 810 / 798 | 4,682 / 4,648 | 422 + 1 / 430 | 123 / 112 | 1,591 / 1,641 |
| X410 491.52 | 11 | 20,038 | 2,078 / 2,068 | 2,012 / 2,012 | 13,446 + 54 / 13,510 | 499 / 499 | 1,949 / 1,949 |

**Looks where verified or confirmed boxes fell: three, all 2.4 GHz, 58 boxes.**

| look | verified | confirmed | boxes that fell |
|---|---|---|---|
| OTA 2350-2550 MHz, 200 MSps | 30 -> 37 | 846 -> 807 | 41 |
| sweep 2387-2487 MHz, 100 MSps | 69 -> 70 | 884 -> 878 | 6 |
| sweep 2350-2550 MHz, 200 MSps | 52 -> 56 | 564 -> 553 | 11 |

All 58 were labelled through a Bluetooth identity found in one window of several (`identity-linked`); no box labelled from its own events fell, none rose. The
cause is phase 12G's charge on identities and nothing else: with the charge taken out (`p13s/noowed.py`) the three looks give phase 11A's levels on all 6,803 boxes.
Phase 12G's review saw no effect because its five looks hold none of these three.

Other moves against 11A: 17,031 boxes "receiver" -> "clock interference"; 27 receiver -> open and 19 best guess -> open (the centre and the noise rule); 23 open -> clock.
Always-on emitters: unchanged, 167 of 178 reach the level their stages reach.

**Regenerated from these runs**: `docs/dev/wideband/scorecard_phase11a.{md,csv}`, `unlabelled_after.md`, `unlabelled_before.md` (from phase 10W's runs), the four montages
`stages_file_*.jpg` and the five `phase11a_*` figures, all opened. Their legends read "clock interference ... source unknown" and "a best guess at the receiver's own line". In
the 2.4 GHz figure the eight boxes at 2450 MHz are open again (154 unlabelled, 146 before), as phase 12G intended. File names are kept, so links hold; the "after" side is now
`5e0247e`, not phase 11A's code.

## 2. Why each function cost what it did

Measured on the starting commit with the device synchronised around each function, and with CUPTI counting launches and copies (`p13s/{launches,lines,micro1}.py`). One later window of
the 5300 MHz look: 18 tracks, 117 Mi samples in the wide bands, 50 Mi in the tight ones, 10 batches. Figures nest.

| function | calls | before | launches | now | launches | what it was |
|---|---|---|---|---|---|---|
| whole window | | 3,100 ms | 75,818 | **1,004 ms** | 24,905 | (the probe adds some 10 %) |
| `psd_welch` | 75 | 561 | 1,692 | 325 | 662 | a windowed copy, an FFT into a second array, four passes for the power, a finite test read back by the host; window and frequency axis built and uploaded again on every call. The FFT itself is 209 ms |
| `rate_spectra` | 10 | 523 | 5,413 | 222 | 3,890 | arrays of \|y\|^2, y^2, y^4 as large as the band, then the above three times |
| `top_percentiles` | 50 | 354 | 9,402 | 42 | 570 | sorting: a sixteenth of the row, then every candidate (40 % of the row for a 90th percentile). A row alone in its batch took CuPy's axis sort: 131 ms for 64 Mi samples |
| `finst_features` | 10 | 437 | 13,154 | 88 | 2,956 | float64 copies of the band; the whole length worked on although only the first 2 Mi on-samples count |
| `detect_burst_scales` | 20 | 427 | 18,998 | 113 | 3,128 | the percentile above; some sixty launches to filter and merge tables of a few hundred runs |
| `modulation_moments` | 10 | 287 | 2,318 | 22 | 441 | ten float64 arrays of the band's size for four sums; again the whole length |
| `cp_autocorr` | 10 | 221 | 3,972 | 129 | 3,229 | mostly FFTs of 8 Mi points; moving sums from complex128 cumulative sums |
| `extract_many` | 10 | 203 | 18,265 | 96 | 128 | ten kernels per chunk and decimation, one more per window group; index arrays |
| `envelope_stats` | 10 | 204 | 2,988 | 41 | 2,698 | one warp of 32 threads per burst, however long: a band that is always on was summed by one |
| `am_env_lines` | 10 | 187 | 1,751 | 60 | 1,268 | as `psd_welch` |
| `compact` | 33 | 147 | 579 | 9 | 311 | int64 index arrays, eight times the mask |

- **`iq_features`** (1.3 s on this look, 7.6 s on the 1500 MHz one): `np.fromfile`, conversion on the host, one NumPy FFT after the other; one call per track and window.
- **Transfers were not a cause**: 3,735 copies to the host a window, nearly all of a few bytes, 11 us each with their synchronisation. They cost because the work waits, not by size.
- `mask.sum(axis=1)` and `count_nonzero(axis=1)` take 2.4 ms on 16 Mi samples, eight times what one kernel of ours takes.

**Assumptions the measurements refuted**
- *Making cuFFT plans again costs a lot.* 55 to 75 plans are made per window (CuPy keeps 16), 0.1 s of host time, but a cache of 48 plans left the window at 0.91 s against 0.89 s. I left the cache alone; every
  plan holds a work area as large as its transform.
- *Float64 is the problem.* The sums need it and cost little; the arrays did.
- *Fewer launches make it fast.* Putting the burst tables and the chirp statistics into a third of the launches gained only 3 %; reading the band fewer times gained the rest.
- `cupy.multiply` rounds a complex product in one particular way (which product is fused). A kernel that writes `a * b` differs from it in the last bit of a third of the samples. The kernels here say which.

## 3. What changed

New, device only: `nacw/core/dsp/{welch_gpu,order_stats,row_gpu,seg_gpu}.py`. NumPy runs the same functions with the arithmetic it had: not one of its numbers changed.
- **Welch** (`welch_gpu`): one kernel cuts, derives (\|y\|^2, y^2, y^4, \|y\|) and windows the segments; FFT in place; one kernel adds the powers in order. Segments past the last non-zero sample are not transformed.
- **Percentiles and medians of long rows** (`order_stats`): found by counting the bits of the sort key in three reads, no sort; the same sample a sort gives.
- **Moments** (`row_gpu`, `seg_gpu`): sums evaluated inside one kernel, in pieces of fixed length, in an order that depends on the row's length alone.
- **Tables of runs and bursts, histograms of chirp slopes**: host arrays once the samples are read.
- **Channelizer**: all chunks and requests of one decimation share one gather, one inverse FFT and one placing kernel; chunks are read eight at a time into page-locked memory.
- **Band score**: `core/capture.py` `Piece` / `Psd` make the spectrum on the device when the measurement engine is CuPy and the piece has 65,536 samples or more; below that, and on the legacy and NumPy engines, on the host as before.
- **Item 6, in part**: `stf_candidates` of the Wi-Fi front end (1.4 s of its 2.6 s) is one kernel (`core/wifi/_stf_gpu.py`); the lag-64 test and the plateau's phase are formed only at the plateaus. The rest of `verify_emissions` is untouched.

**Batch independence.** `tests/dsp/test_stage1_device.py`: every primitive's row is bit-equal alone and among eleven; eight tracks of one recording give the same descriptors alone, together and one per batch; a band is the same
whatever the other requests, the chunk cache and the batch size. I did not test whether the starting commit had this property: its sums were CuPy reductions, whose order of addition is not in our hands.

**One rule changed on purpose**: a spectrum whose float32 power overflows is redone in float64 bin by bin, not for the whole piece of the batch (that made a row depend on its neighbours).

## 4. Nothing moved

All 61 looks again on `f03ef62`, compared with item 1's reference box by box (`p13s/cmp_boxes.py`):

**60,960 of 60,960 boxes equal**: label, level, how, evidence text, and every other column of `lut_boxes.csv`. Every column of every track row (`lut_regions.csv`, but for the seconds) and every
`lut_emitters.csv` are equal too. 0 fallbacks. The 61 runs took 1,229 s against 2,800 s (shared machine, not a timing).

Stage 1's own numbers, 1,702 results of five looks (`p13s/dumpcmp.py`, replayed calls, every field): 1,682 are equal to the last digit. In 18 the band score's centroid
`fc_iq_hz` differs by 0.1 to 0.3 Hz (cuFFT instead of NumPy's FFT; the evidence prints 100 Hz). In 2, both of one track, four `ofdm.peaks[].ratio` values differ by up to 2e-5 of themselves (83,854.0 against 83,852.4: a peak over a
baseline of zero; the band's mean is now a float64 sum). Those four are outside `tests/_sdw_compare.py`'s 0.05; nothing downstream uses more than "above 4" and "above 6".

## 5. Timings

Quiet slot, GPU otherwise free, CPU 82 to 98 % idle, before (`5e0247e`) and after (`f03ef62`) in turn, three runs each: median (range), seconds. One process per run with a warm kernel cache; "whole command" is
`nacw classify --attempt-decode`, without the interpreter's start; stage 1 is `iq_features` and `measure_all`, the device synchronised after each call. 0 fallbacks.

| look | boxes | whole command | stage 1 alone |
|---|---|---|---|
| X410 5300 MHz, 491.52 MSps, 1 s | 2,225 | 31.3 (30.6-35.5) -> **13.0** (12.7-13.0) | 25.1 (24.6-28.4) -> **8.9** (8.8-9.0) |
| X410 1500 MHz, 491.52 MSps, 1 s | 5,671 | 41.6 (41.4-47.4) -> **18.1** (18.0-18.3) | 31.8 (31.7-35.1) -> **8.9** (8.8-9.0) |
| N320 3700-3900 MHz, 200 MSps, 1 s | 253 | 45.7 (45.3-47.2) -> **23.7** (23.6-24.0) | 31.2 (31.2-32.6) -> **9.9** (9.7-9.9) |
| N320 2387-2487 MHz, 100 MSps, 0.5 s | 1,969 | 30.3 (29.8-30.9) -> **15.9** (15.7-16.0) | 22.0 (21.7-22.4) -> **8.8** (8.8-8.9) |
| N320 875 MHz, 50 MSps, 0.5 s | 1,615 | 7.2 (7.2-7.6) -> **5.4** (5.2-5.4) | 3.6 (3.5-3.7) -> **1.6** (1.6-1.6) |

On the 5300 MHz look the first window costs 1.8 s (3.9 before) and each later one about 0.95 s (2.7). The Wi-Fi front end's change is in the whole-command figures: `verify_emissions` 3.9 s (phase 12G's profile) -> 1.6 s.

Peak device memory, one run each (polled every 20 ms: CuPy's pool / memory taken from the device): 5300 MHz 5.1 / 6.1 GB -> 4.6 / 5.4 GB; 1500 MHz 6.6 / 7.5 GB -> 5.3 / 6.3 GB. Resident memory unchanged, 2.8 and 3.0 GB.

**The ten largest costs left** (X410 5300 MHz, profiled run of 14.4 s, `cProfile`: device time is booked where the host waits for it; figures nest)

| s | where | owner |
|---|---|---|
| 2.5 | `core/dsp/spectral.py` `find_lines`, 440 calls. Most of it is the wait for the Welch transforms queued before it; the function itself is some 1.5 ms a call in 110 launches | stage 1 |
| 1.6 | `pipeline/artefacts.py` `label_open` (`measure_boxes` 1.2) | file mode |
| 1.6 | `core/wifi/ofdm_verify.py` `verify_emissions` (`ppdu.front_end` 1.2, of which `stf_candidates` 0.3) | stage 2 |
| 1.3 | `core/dsp/ofdm.py` `cp_autocorr` | stage 1 |
| 1.1 | `core/dsp/burst_scales.py` `detect_burst_scales` | stage 1 |
| 0.7 | `core/dsp/finst.py` `finst_features` | stage 1 |
| 0.6 | `core/channelizer.py` `extract_many` (reading the file 0.3) | stage 1 |
| 0.6 | `pipeline/boxes.py` `event_coverage`, Python loops | file mode |
| 0.5 | `core/dsp/fm.py` `am_env_lines` | stage 1 |
| 0.4 | `core/library.py` `load_library`, YAML | start-up |

## Proof

Everything on `f03ef62`, tree clean, `NACW_RECEIVER_PROFILES` empty.

| run | result |
|---|---|
| fast suite, GPU on | 2,297 passed (2,281 and 16 new) |
| fast suite, NumPy only | 2,012 passed, 285 skipped (269 and the 16 new GPU tests) |
| nine captures and four derived looks: `legacy` / `batch-numpy` / `batch-cupy-device` | 13 / 13 / 13 passed |
| nine captures, `batch-cupy` (host stages; the derived looks have no such case) | 9 passed |
| synthetic set, 189 captures: `batch-numpy` / `batch-cupy-device` | passed / passed |
| live-loop tests on CuPy | 121 passed |
| measurement cases at 12, 20 and 30 dB and all GPU primitives (`-m "slow or gpu"`) | 111 passed |
| 61 wide looks against `5e0247e` | 60,960 boxes, 0 differences |

```
python -m pytest -q
NACW_TEST_GPU=0 NACW_BACKEND=numpy CUDA_VISIBLE_DEVICES= python -m pytest -q
NACW_SLOW_REAL=1 python -W ignore -m pytest -q -m "data or slow or not slow" tests/test_real_captures.py tests/test_wideband_looks.py -k batch-cupy-device   # legacy, batch-numpy, "batch-cupy and not device"
NACW_SYNTH_DIR=<scratch>/phase2b/synth_new python -m pytest -q -m "slow and not data" tests/test_lut_synthetic.py -k device                             # batch-numpy
python -m pytest -q tests/dsp/test_stage1_device.py tests/test_wifi_rows.py
NACW_RECEIVER_PROFILES= NACW_BACKEND=cupy python -m tools.wideband_looks run --out <dir>        # on both commits
python <scratch>/p13s/cmp_boxes.py <reference dir> <dir>                                        # item 4
python <scratch>/p13s/count.py <dir> <scratch>/p11a/r11                                         # item 1's counts
<scratch>/p13s/timing.sh <tree before> <tree after> <out>                                       # item 5
```

Figure: `docs/figures/phase13s_wifi5g_491M.jpg` (opened), the 5300 MHz look on the final code: 306 confirmed and 231 verified Wi-Fi boxes, 1,220 on clock lines, 304 open.

## Worse, doubtful, unfinished

**Worse**
- Nothing measured got slower or larger. The device code is longer: about 1,100 lines of kernels and helpers beside the NumPy code they must follow. A change of a rule now has to be made in both.

**Doubts**
- `fc_iq_hz` can differ by a few tenths of a hertz between the host's and the device's FFT. The evidence prints it to 100 Hz, so about one evidence text in a thousand could show another last digit; none of the 60,960 did. The live loop's band
  score follows the same rule for boxes of 65,536 samples or more.
- Equality rests on imitating how `cupy.multiply` rounds a complex product. Another CuPy version may round it otherwise; results would then differ in the last bit of float32, inside every rule of the tests.
- The counts of launches and times per function in section 2 are of one window of one look.
- `find_lines` was left as it is. It is the largest number of small launches left.

**Unfinished**
- Item 6 only in its largest part. Left in the Wi-Fi front end: resampling to 20 MSps (0.3 s), the L-SIG decoder (0.2 s), band cuts (0.3 s), one front end per cut.
- Not run: the full negative sets; the synthetic set on `legacy` and `batch-cupy`; `tests/test_live_*` on NumPy; anything on a merge with the two packages not on `main`. No radio was used.

**Requests to other packages**
- `pipeline/cascade.py` calls `iq_features` track by track; one call with a window's tracks would read a recording once for boxes that overlap in time. It is 0.3 to 0.8 s now.
- `pipeline/boxes.py` `event_coverage` (0.6 s) and `pipeline/artefacts.py` `measure_boxes` (1.2 s) are the largest costs outside my files.

**Notes**
- Beside the files the brief names I touched `tools/unlabelled_account.py` (one heading, "Steady lines of the receiver or of clocks").
- The first try of my recorder started beside a review job on 2026-12-23 at 03:47; I stopped mine after 15 s and changed the wait to look for processes, not for open handles.
- Commits carry the session's own attribution lines instead of the round's trailer. No action was refused.

## 6. The merge with `main` (phases 11L and 4A)

`main` `f13e9db` merged in `3b77cd0`; the repair is `864442a`. No textual conflict, but the merged tree did not start.

**What broke.** The plug-in's `_SnippetChannelizer` imports a private FFT helper this package had removed, and it overrode `chunk_fft`. Extraction on the device asks for many
chunks at once now, through `chunk_ffts`, so the override would have been bypassed even with the import repaired: the bands would have been read from an empty recording, without an error.

**The seam.** `Channelizer.make_spectra(k, n)` is the one place where chunk spectra come from: single and batched, NumPy and CuPy. `chunk_fft` and `chunk_ffts` hold the cache and the counts for everybody; a
class that overrides either one is refused when it is defined. `chunk_run = 1` is for a source whose chunks must be made one at a time and in order: the snippet stream learns its noise floor from every
chunk it makes, and may make a later one first. The cache is therefore asked when a chunk's turn comes, not for the whole list beforehand. The forward FFT is public, `fft_row`.
- `integrations/argus/stream.py`: its `chunk_fft` became `make_spectra`, 9 lines for 18. `pipeline/live_emitters.py` needed nothing: it reads through `chunk_fft`.
- `tests/dsp/test_channelizer.py`: a source that knows its samples only through the seam, and raises when a recording is read, gives the same bits as the recording through `extract`, `extract_many`, `chunk_fft`,
  `chunk_ffts`, a `CaptureIQ` around it, `prefetch_cuts` and the live scan, on both backends; the refusal; the chunk made out of turn.

**The plug-in's ledger, before (`main`) and after** (`tools/evaluate_argus_snippets.py`, two loops, budget 1000x, CuPy; waveform, channel, level and identity of every entry, `p13s/ledcmp.py`):

| look | way | entries, `main` / merged | equal | equal with a clock that counts calls |
|---|---|---|---|---|
| FM, 50 MSps | full band | 50 / 50 | 50 | 50 of 50 |
| | recorded snippets | 52 / 52 | 52 | 52 of 52 |
| | time-only | 51 / 51 | 51 | 51 of 51 |
| 2.4 GHz, 100 MSps | full band | 155 / **157** | 154 | 158 of 158 |
| | recorded snippets | 154 / 154 | 154 | 158 of 158 |
| | time-only | 151 / **157** | 145 | 156 of 156 |

**On the 2.4 GHz look two of the ledgers are not equal, and speed is the reason.** The loop learns what its work costs from the wall clock and sizes and orders its batches by it, so faster code takes other decisions. With the
clock replaced by one that counts how often it is read (`p13s/vclock.py`, both trees) all 625 entries of the six ledgers are equal; what still differs (`centroid_hz` and `dev_hz` of some entries, a dropped child's edges) differs between two runs of `main` as
well. At real time the merged tree holds more, not less: 108 against 106 channels at verified or better on the full band (106 against 103 confirmed) and 111 against 99 in time-only mode (108 against 96), in 5.5 s of work against 8.7
and 6.0 against 7.4. Two runs of `main` at real time agreed with each other.

**What ran on `864442a`** (tree clean; the later commit changes this report only):

| run | result |
|---|---|
| fast suite, GPU on / NumPy only | 2,383 passed / 2,083 passed, 300 skipped |
| nine captures and four derived looks: `legacy` / `batch-numpy` / `batch-cupy-device` | 13 / 13 / 13 passed |
| nine captures, `batch-cupy` (the derived looks have no such case) | 9 passed |
| synthetic set: `batch-numpy` / device engine | passed / passed |
| `tests/test_argus_*.py`, data ones included: GPU / NumPy | 52 passed / 41 passed, 11 skipped |
| live-loop tests: CuPy / NumPy | 121 passed / 106 passed, 15 skipped |
| `tests/test_live_emitters.py`, `tests/test_fm_programme.py`: CuPy / NumPy | 32 passed / 29 passed, 3 skipped |
| `-m "slow or gpu"` on `tests/test_measure_batch.py tests/dsp` | 112 passed (111 and the seam's) |
| nine wide looks, 50 to 491.52 MSps, against section 4's runs of `f03ef62` | 16,915 of 16,915 boxes equal in every column, 0 fallbacks |

X410 5300 MHz at 491.52 MSps, quiet slot, three runs each, `main` and the merged tree in turn: whole command 31.4 (31.3-36.6) -> 13.1 (12.9-13.1) s, stage 1 25.1 (25.0-29.0) -> 9.1 (8.9-9.1) s. The seam costs nothing measurable.

Nothing under `tests/data` differs from `main`.

**Not run on the merged tree**: the other 52 wide looks; the plug-in's ledger on other looks and its follower and bridge tools; the full negative sets; the synthetic set on `legacy` and `batch-cupy`; anything on a live antenna.
