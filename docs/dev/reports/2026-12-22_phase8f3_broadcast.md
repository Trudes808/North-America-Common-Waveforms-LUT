## Phase 8F3 report: the broadcast family on GPU pathways (atsc_tv, fm_broadcast, hd_radio_fm, noaa_weather_radio, eas_same_afsk)

**Where the work is.** Branch `phase8f3-broadcast` in `/home/sat3737/Documents/NACW-LUT-phase8f3-broadcast`, from `main`
`9bdc131`; `main` `954b65c` (a report-only commit) merged before the end suites. Not pushed; `main` and the other
worktrees were not touched; I did all the work myself (no sub-agents). Scratch:
`/tmp/claude-1072903897/s/319337503655/scratchpad/p8f3/` (written `p8f3/` below). "Before" is `main` `9bdc131` exported
to `p8f3/before_tree`; "after" is this branch (code at `0e3b14e`; `3b597fa` restores a test, below). No pinned file
changed and nothing was re-pinned.

### Before / after

**Conditions.** GB10, CuPy 14.3; `nvidia-smi` unavailable, other GPU users read from the process list (and from which
python processes hold `/dev/nvidia-uvm`). Every before / after pair ran back to back (`p8f3/scripts/measure.sh`); the
machine file of each run lists what else ran. **No other agent's GPU job ran during any timed pair**; the CPU was
saturated throughout (load average 455-508: phase 8F4's and wave 3B's NumPy suites, later my own CPU suites), which
inflates launch-bound device times. Counts (copies, launches, rows per call) come from CUPTI or from counting wrappers
and do not depend on load.

**1. Copies back and launches per device call, one emission per call** (`tools/audit_gpu_stages.py synth`, 9 test
cases per waveform: verify_min_snr_db -6 / -3 / 0 dB and 20 dB, 2 seeds, plus noise; means per call, verify / demod;
`p8f3/runs/m1/synth_{before,after}.jsonl`, `p8f3/scripts/summarize.py`):

| waveform | copies back v / d | launches v / d | device s per call (v + d) | host s per call |
|---|---|---|---:|---:|
| atsc_tv | 16 / 370 -> 13 / **12** | 1 510 / 19 756 -> 1 511 / **861** | 0.169 -> **0.028** | 0.209 / 0.203 |
| atsc_tv, the 8 cases that decode | 16 / 417 -> 13 / 14 (uploads 16.5 MB -> 0.9 MB) | 22 226 -> 969 (demod) | demod 0.174 -> 0.016 | |
| fm_broadcast | 19 / 0 -> **6** / 0 | 310 -> 382 | 0.0064 -> 0.0065 | 0.090 / 0.088 |
| hd_radio_fm | 16 / 58 -> 13 / **8** | 231 / 584 -> 238 / 196 | 0.019 -> 0.012 | 0.032 / 0.033 |
| hd_radio_fm, the 6 cases that decode | demod 87 -> 12 (kB back 684 -> 27) | demod 877 -> 295 | demod 0.019 -> 0.008 | |
| noaa_weather_radio | 24 / 0 -> **10** / 0 | 819 -> 840 | 0.0077 -> 0.0084 | 0.004 / 0.004 |
| eas_same_afsk | 13 / 1 -> 13 / 1 | 474 -> 474 | 0.0052 -> 0.0058 | 0.023 / 0.025 |

EAS is unchanged here because a single emission goes through its own verify() as before; its gains are in batches
(item 2). Launches rose slightly for FM and NOAA (row-batched code paths), as expected.

**Recorded real calls** (every broadcast call of the phase 8A recording `p8a/bench/calls.jsonl` that the audit's
`real` selects: 2 ATSC on UHF TV, 17 FM, 14 HD Radio, 10 SAME on the FM capture; replayed host against device on both
trees, device per call; `p8f3/runs/m1/real_{before,after}.jsonl`):

| waveform (calls) | copies back | launches | device s per call | host s per call |
|---|---|---|---:|---:|
| atsc_tv (2) | 215.5 -> **50** | 90 662 -> **8 296** | 2.08 -> **0.58** | 14.0 / 13.1 |
| hd_radio_fm (14) | 45.5 -> 15.2 | 525 -> 296 | 0.012 -> 0.010 | 0.023 / 0.030 |
| fm_broadcast (17) | 19 -> 6 | 315 -> 392 | 0.008 -> 0.009 | 0.153 / 0.157 |
| eas_same_afsk (10) | 1.3 -> 1.3 | 152 -> 152 | 0.004 -> 0.002 | 0.025 / 0.019 |

**2. Rows per call, batched entry points** (the audit's `batch` with the five waveforms' `verify_rows` / `demod_rows`
registered at run time, `p8f3/scripts/audit_batch_f3.py`; test cases at verify_min_snr_db + 3 dB; before, the four
non-native waveforms ran the base class's per-row loop; `p8f3/runs/m1/batch_{before,after}.jsonl`):

| waveform | B | device ms per row: one row / batch, before -> after | copies back per batch call | launches per batch call | demod ms per row from the batch |
|---|---:|---|---:|---:|---:|
| atsc_tv | 8 / 32 | 15.7 / 2.9 -> 13.4 / 2.8; 13.3 / 2.2 -> 15.7 / 2.3 (verify was native) | 33 -> 13; 99 -> 13 | 1 513 -> 1 514; 1 541 -> 1 542 | 248 -> 69; 174 -> 17 |
| fm_broadcast | 8 / 32 | 6.6 / 6.4 -> 7.7 / **1.5**; 6.0 / 6.0 -> 6.6 / **1.2** | 152 -> 6; 608 -> 6 | 2 504 -> 413; 10 016 -> 450 | host parsing |
| hd_radio_fm | 8 / 32 | 6.3 / 5.5 -> 5.4 / **2.5**; 4.9 / 5.2 -> 5.3 / **2.3** | 104 -> 11; 416 -> 11 | 1 496 -> 322; 5 984 -> 703 | 22.3 -> 7.4; 20.3 -> 7.5 |
| noaa_weather_radio | 8 / 32 | 8.7 / 8.6 -> 7.6 / **1.1**; 8.7 / 8.5 -> 8.7 / **0.5** | 196 -> 12; 814 -> 22 | 6 556 -> 957; 27 169 -> 1 313 | host parsing |
| eas_same_afsk | 8 / 32 | 6.1 / 6.3 -> 6.2 / **1.7**; 6.4 / 5.9 -> 6.0 / **1.5** | 112 -> 14; 448 -> 14 | 4 064 -> 547; 16 256 -> 552 | host parsing |

Every row equals its one-row call and the host (`same True/True`, max |d log10 Pfa| 0) in both trees.

**3. Rows per stage call in the grouped ladder** (device engine, `tools/bench_ladder.py` with the phase 8F2 counting
wrapper `p8f3/scripts/bench_rows.py`; final code, `p8f3/runs/m2/bench_{before,after}.json`):

| capture | waveform / stage | before | after |
|---|---|---|---|
| FM 88-108 MHz | fm_broadcast verify | 40 one-row calls | **40 rows in 4 native calls (10 per call)** |
| | hd_radio_fm verify | 40 one-row calls | **40 rows in 3 native calls (13.3)** |
| | hd_radio_fm demod | 4 one-row calls | **4 rows in 1 native call** |
| | eas_same_afsk verify | 62 calls of its own verify() (one emission each) | **2 verify_many calls, 62 rows in 7 native calls (8.9)** |
| | fm_broadcast demod | 17 one-row calls | 17 one-row calls (host parsing of the handoff: not native) |
| UHF TV | atsc_tv verify | 2 native calls of 1 row (byte cap) | unchanged |
| | atsc_tv demod | 3 one-row calls (one emission, three channels) | unchanged: **not native, by measurement** (below) |

**4. Ladder seconds on the family's captures** (`bench_ladder --engines batch-cupy batch-cupy-device`, stage 1 batched
on CuPy in both; host = stages on NumPy arrays, device = the device engine; final code, `p8f3/runs/m2/`; an earlier pair
with the byte factors before they were measured, `p8f3/runs/m1/`, gave FM 0.84 -> 0.51 s and UHF TV 3.52 -> 1.43 s):

| capture | ladder s host before -> after | ladder s device before -> after | whole run s device before -> after | pinned rows | stage fallbacks |
|---|---:|---:|---:|---|---|
| FM 88-108 MHz | 6.15 -> 5.74 | **0.89 -> 0.46** | 3.47 -> 3.31 | ok in all 4 | 0 |
| UHF TV 499-531 MHz | 19.39 -> 20.91 | **3.28 -> 1.41** | 8.53 -> 6.63 | ok in all 4 | 0 |

Per waveform and stage, device engine, before -> after (s): atsc_tv demod 2.84 -> 0.96, atsc_tv verify 0.43 -> 0.44,
fm_broadcast verify 0.356 -> 0.221, eas_same_afsk verify 0.228 -> 0.054, hd_radio_fm verify 0.195 -> 0.139,
hd_radio_fm demod 0.099 -> 0.036, fm_broadcast demod 0.000 -> 0.000. The host columns run the unchanged reference code
(their spread is load).

**5. Live, `fm_sweep`** (`tools/evaluate_live_realtime.py --band fm_sweep --budgets 0.5 1 2 --loops 10
--reference-from p7s/rt_r2b/realtime.json`, `NACW_STAGES=device`; two before / after pairs, each back to back,
`p8f3/runs/m1/live_*`, `p8f3/runs/m2/live_*`; load 470 and 508):

| budget | pair 1 before -> after: verdict, reached, all by, stages 2/3 per stream | pair 2 before -> after |
|---|---|---|
| 0.5x | not real time 15/20 (0.137) -> not real time 15/20 (0.230) | real time 20/20 by 7.7 s (0.078) -> real time 20/20 by 7.7 s (0.070) |
| 1x | real time 20/20 by 5.8 s (0.094) -> real time 20/20 by 4.7 s (0.041) | real time 20/20 by 4.2 s (0.040) -> real time 20/20 by 4.2 s (0.050) |
| 2x | real time 20/20 by 3.0 s (0.066) -> real time 20/20 by 3.0 s (0.042) | real time 20/20 by 3.0 s (0.050) -> real time 20/20 by 3.0 s (0.045) |

FM's live band was already real time at 1x and 2x (phase 8P), and stages 2/3 take 4-9 % of the stream; the
run-to-run spread (pair 1 against pair 2 of the same tree) is larger than any difference between the trees. I read
this as no measurable live change; the 0.5x verdict depends on stage-1 intake (pair 1: 2 entries still unmeasured).

### What each waveform's batched stages take as rows, and what left the host

**atsc_tv.** Row: one TV channel's cut of one emission (every channel a box covers, `all_channels`). The verifier was
native already (phase 8P); the demodulator decodes each row from the verifier's batched front end (`_fe_row`).
- *Trellis decoder* (`nacw/core/fec/atsc.py`). The structure I chose: **one kernel that runs the whole recursion per
  chunk**. On CuPy, `viterbi_streams` is one RawKernel (`atsc_vit_chunks`): one thread per 512-symbol chunk (48 symbols
  of run-in and run-out) of each of the 12 interleaved encoder streams, running viterbi_rows' 4-state recursion and
  traceback in registers, each step's decisions kept as one byte (4 survivor bits, 4 Z2 bits) in a (steps, chunks)
  scratch array written coalesced. Every float operation is NumPy's, in the same order, in IEEE single precision
  without contraction (`--fmad=false`; `__fsub_rn` / `__fmul_rn` / `__fadd_rn`, the strict `c1 < c0`, the
  renormalisation by the minimum every 64 steps, the first minimum at the end), so its decisions equal the host's
  step loop bit for bit (`tests/engines/test_atsc_chain.py::test_trellis_kernel_equals_the_numpy_step_loop`: noisy
  symbols with invalid stretches and integer symbols full of exact ties). Measured or counted alternatives: the array
  form that advances all chunks of all streams and rows together per step (what `main` runs on the device: ~14
  launches per step x 1 216 steps x 3 batches of 8 192 chunks, 0.36 s on a synthetic 1 s window); a fused per-step
  kernel would still be 1 216 launches per batch (not built); one thread per whole stream gives 12 threads per row and
  a serial 897k-step recursion (not built). The kernel decodes a 1 s window's 12 streams in **2.9 ms**; the NumPy step
  loop stays the host path.
- *Reed-Solomon* (`nacw/core/fec/rs_batch.py`, a new kernel beside the vectorised decoder, asked for by
  `decode(fused=True)`): one thread per word runs Berlekamp-Massey, Chien, Forney and the syndrome re-check with the
  same GF(256) table arithmetic; equal word for word to the vectorised decoder and to the host on 480 words (clean,
  1-13 errors, random; `test_rs_fused_kernel_equals_the_vectorised_decoder`). The vectorised form cost about 2 800
  launches per call and a read to select the words with a syndrome. The default `decode()` is unchanged.
- *Equaliser* (`nacw/core/dsp/vsb_eq.py`, device branches only; the host statements are untouched): the known-symbol
  tables built on the device from two cached field-sync rows (were 54 MB of host tables uploaded per row per call on a
  1 s window), every per-chunk index table made by `arange` on the device (10-25 MB uploads per chunk), the stable
  argsort of the known positions replaced by a cumsum scatter (the same order), the normal equations solved by batched
  Cholesky (cuSOLVER potrfBatched and two triangular solves: 2.3 ms per 12 blocks of 291 x 291 against 14.5 ms for
  `cupy.linalg.solve`'s per-matrix LU loop, measured on this machine; the systems are normal equations plus a ridge,
  symmetric positive definite), one scatter per chunk for the outputs (was five assignments per block). Device
  equaliser on a 0.3 s window 0.132 -> 0.073 s; outputs differ from the host's by at most 1.1e-3 on the +-7 scale
  (0.9e-3 on `main`'s device path: float32 FFT convolutions), 0 decision differences. 48 blocks per chunk instead of 12
  gave nothing (0.23-0.27 s per 1 s window either way): what remains is GPU work (the float64 training Gram matrix,
  11 ms per 12 blocks; the FFT convolutions; gathers), not launches.
- *Events*: the segment clock (first segment start, clock ppm) now comes with the search's one transfer and in the
  handoff, so field-sync events and RS-packet events are placed on the host without device reads (they cost two reads
  per field sync and two per decoded packet: about 25 000 reads and 0.52 s on a decoding 1 s window).
- *Demodulator not native, by measurement* (`p8f3/scripts/atsc_rows.py`): four 0.1 s rows equalised in one call cost
  46 ms per row against 40 ms one by one, three 0.3 s rows 118 against 137 ms (per-sample GPU work, under the CPU load
  of the time), and on the TV capture a 1 s row at 7.8 MSps times the measured demod pool factor (29) exceeds the
  256 MB cap, so a call would hold one row anyway. The default per-row loop decodes each row from the verifier's
  batched front end.

**fm_broadcast.** Row: one emission's 200 kHz-raster channel cut. `front_end_rows` / `search_rows` do the channel filter,
discriminator, carrier offset, peak deviation, MPX resampling, the pilot periodogram line, the 38 kHz line (rows with a
pilot), the 57 kHz RDS chain (pilot-locked and free-running rows by mask), the biphase clock search at 32 offsets and
the syndromes of every 26-bit window for all rows at once, with 6 reads per call whatever the rows (were 19 per row;
`main` failed on a batch of two). Each row's arithmetic is the row alone's (row-wise filters, FFTs and reductions).
On NumPy a one-row call is bit-identical to the old 1-D code: the A/B dump below, and I checked that every NumPy
reduction used (`mean(dtype=float64)`, `fft` / `rfft`, `cumsum`, `unwrap`, `median`) gives the same bits on (N,) and
(1, N). The chain search, the bound and the RDS group parsing stay on the host (a few hundred offset-word names per
row). The demodulator is host parsing of the handoff's bits: not native, nothing on the device to batch.

**hd_radio_fm.** Row: one emission's FM-raster cut. Verifier: `search_looks_rows` runs the first looks of all rows (one
front end and one search per length; every row of 0.35 s or more shares the first-look length), then the second looks
of the rows that need one; `search` takes each row's own OFDM symbols (`ofdm_symbols(per_row=True)`,
`sync_scores(n_sym=)`) and moves the system-control transitions, reference powers and guard floor of every row in one
transfer (were three reads per row). Demodulator: `nrsc5.pm_soft_bits_blocks` computes the channel estimate and soft
bits of every complete L1 block of every row in one batch (was a Python loop with 6 scalar reads and one 92 kB copy
per block); the 200 PIDS bits of every block are gathered, depunctured and decoded by one `viterbi_tailbiting` batch on
the device (K = 7, 133 / 171 / 165; one transfer of 80 bits and a metric per block); descrambling, CRC-12 and SIS
parsing stay on the host. `demod_rows` groups rows that have a handoff by length (`decode_hd_rows`). The host keeps the
block loop and the float64 NumPy Viterbi as the reference.

**noaa_weather_radio.** Row: one emission's NWR channel cut. `verify_rows` groups rows by length, one front end and one
search each (envelope pairs, deviation percentiles, voice band, symbol-rate lines, WAT track, SAME bursts with
`rows_per_group=1`); the symbol-rate lines' 12 reads and the percentiles' 4 reads are one transfer each. The handoff
names its row of the batched search and the demodulator reads that row. The demodulator is host work on the search
(WAT fields, SAME copies): not native. The shared front end of the NWR / SAME pair is kept: the SAME search runs inside
NOAA's search on NOAA's audio, and `Emission.extract_cached(min_s)` still serves the long-signature cut
(`tests/test_long_signatures.py`, the X410 data test included, passes on both backends).

**eas_same_afsk.** Row: one emission's host cut (narrow 25 kHz with FM and AM audio rows, or wide 240 kHz FM). Its own
verify() picks the cut by box width, so it got its own `verify_many` (the `nacw/core/lte/rows.py` pattern: host engine =
verify() per emission, the reference; device engine = every cut in one extract_many per recording, then `run_rows`
with native batches, a failing many-call re-run per emission on the host and recorded by `guarded_many`), a native
`verify_rows` grouping rows by (host, length) with each emission's bursts demodulated as alone (`rows_per_group` = its
host rows), a `row_result` that passes the row's host, and a `demod_many` (demod() per emission: host work on the
verifier's search) so the grouped ladder batches it (`grouped._custom`).

### Row independence

| entry point | before | after |
|---|---|---|
| hd_radio_fm `front_end` + `search` (audit adapter, B = 8) | strict xfail: 2 of 8 rows lost a symbol (log10 Pfa up to 2.1) | **passes**, NumPy and CuPy (each row on its own symbols and check counts) |
| eas_same_afsk `front_end` + `search` + `result_of` (B = 32) | strict xfail: one row's bit count moved by one (1.1e-3) | **passes**, both backends (`rows_per_group`) |
| noaa_weather_radio (B = 8) | passed | passes (its SAME search now per row too) |
| fm_broadcast front end on two rows | raised | `test_broadcast_rows_equal_rows_alone[fm_broadcast-*]` passes |
| every new native entry point (`tests/test_row_independence.py::test_broadcast_rows_equal_rows_alone`, four waveforms x two backends) | - | verify_rows over rows of two lengths with one cut twice, then demod_rows on the batch's own handoffs, equal each row's verify_iq / demod_iq: verified, events, search, measurements, evidence; demod ok / weak / counts / evidence / fields / events; log10 Pfa and bits to 1e-6 |
| `test_native_rows_equal_each_row_alone` (tests/test_stage_rows.py) | ATSC + 8F1 + 8F2 | + eas_same_afsk, fm_broadcast, hd_radio_fm, noaa_weather_radio |
| run_stages_many on the device engine (tests/test_grouped_ladder.py, new) | - | equals run_stages per emission for all five waveforms |

### Host path, and the differences the device engine shows

**Host results bit-identical to `main`.** `p8f3/scripts/host_dump.py` dumps every field verify and demod return (evidence,
measurements, handoff without in-process keys, search, events with their stats and identities, demod fields) for each
waveform on its test transmitter (3 seeds x 4, 8, 11, 15, 25 dB + noise, 90 cases) on the exported `main` and on this
branch, host engine, NumPy backend: **0 differences** after every commit that touched host-executed code. The host
paths that changed shape (FM's batched code on one row, HD's one-transfer row reads, NOAA's packed transfers, ATSC's
segment clock) give the same bits.

**Device against host**:
- Real calls: 43 of 43 structurally equal on both trees; max |d log10 Pfa| 8e-6 (FM). One FM call prints its carrier
  offset as -374 / -375 Hz and its pilot SNR as 14.9 / 15.0 dB (host / device), identically on `main` and here (a
  rounding boundary in float32 sums, not introduced by this package); no pinned cell carries it (the bench and the
  device suites pass).
- Test cases: 45 of 45 equal in the synth comparison on both trees. The ATSC dump at 15 dB shows a pre-existing
  difference: two of nine decoding cases correct one or two more bytes on one side (bytes corrected 2 026 / 2 028 and
  2 323 / 2 322 host / device), so their integrity bits differ by 26 and 12 of about 13 000 and 21 000 bits; the
  packets passed, the level and every count are equal. `main`'s device path gives exactly the same numbers as this
  branch's (my kernels reproduce the old device decisions bit for bit), so the cause is the equaliser's float32 FFT
  rounding moving a few symbols across a decision boundary, as before. No ATSC packet decodes on the pinned UHF capture.
- HD Radio's device demodulator (float32 tail-biting Viterbi) gave the host's PDU counts and evidence on all 18 test
  cases and on the 14 real calls.
- Stage fallbacks on the device engine: 0 in every run (suites, benches, live).

### Suites

All on `0e3b14e` (this branch with `main` merged), logs in `p8f3/final/`. CPU suites ran four at a time beside other
agents' CPU suites (load 455-508); GPU suites one after another with no other GPU job.

| suite | engine(s) | result |
|---|---|---|
| fast suite, `python -m pytest -q` | GPU on | 2 041 passed, **8 failed** (12 min): the Bluetooth row test, broken by my own edit of the broadcast test (an identical text block replaced in both); fixed in `3b597fa`, then those 8 passed (row below) |
| fast suite, `NACW_TEST_GPU=0 NACW_BACKEND=numpy` | NumPy | 1 846 passed, 199 skipped, **4 failed** (the same Bluetooth test, NumPy half; passed after the fix) |
| real captures, `NACW_SLOW_REAL=1`, legacy + batch-numpy | host | **18 passed** (48 min); the data-root test 1 passed |
| real captures, `NACW_SLOW_REAL=1`, batch-cupy + batch-cupy-device | host, device | **18 passed** (9 min): host exact, device rule, 0 stage fallbacks |
| synthetic (189 captures), legacy + batch-numpy | host | **2 passed** (53 min) |
| synthetic, batch-cupy + batch-cupy-device | host, device | **2 passed** (10 min), 0 stage fallbacks |
| negative sets + box-level negatives, `-m "slow or not slow"` | NumPy | **1 605 passed, 1 skipped** (38 min; as phases 8P / 8F1 / 8F2) |
| row independence (slow included), stage rows, live replays (FM OTA, sweep FM), grouped ladders (unit and three real captures), long signatures (X410 data test), the ATSC / HD / NOAA waveform tests with data | both | **142 passed, 2 xfailed** (the Wi-Fi per-row counts, F4's) (10 min) |

### Files touched outside the family's own files, and why

- `nacw/core/fec/rs_batch.py` (a shared phase 8S primitive): a new kernel and `RsBatch._correct_fused` beside the
  vectorised decoder, reached only through `decode(fused=True)`; ATSC is the only caller and the only current user of
  `RsBatch`; the default path is unchanged.
- `tests/test_stage_rows.py`: the four broadcast verifiers and HD Radio's demodulator in the native lists; the
  per-row-default example `fm_broadcast` (now native) replaced by `p25_phase1`.
- `tests/test_row_independence.py`: the HD Radio and SAME strict xfails removed, the broadcast test added.
- `tests/test_grouped_ladder.py`: the device-engine many-emission test for the five waveforms.
- Imported, not edited: `nacw/core/ble/rows.py` (`by_length`, `stack_rows`), `nacw/core/lte/rows.py` (`device_engine`,
  `guarded_many`).
- Family files: the ten stage files of the five waveforms, `nacw/core/dsp/nrsc5.py`, `vsb_eq.py`, `nacw/core/fec/atsc.py`,
  `tests/engines/test_atsc_chain.py`. Not changed: `vsb.py`, `same.py`, `same_audio.py`, `afsk.py`, `nrsc5_pids.py`,
  `dsss.py`, the synth files, the pipeline, the base classes, the tools (measurements used scratch wrappers in
  `p8f3/scripts/`).

### Not finished, and what to know

- **ATSC's equaliser is now its demodulator's cost** (0.23-0.27 s of GPU work per 1 s window: the float64 training Gram
  matrix, FFT convolutions, gathers). A float32 Gram matrix or a structured (Toeplitz-plus-mask) form would cut it; I did
  not try, because either changes the rounding against the host more than today's path does.
- **`nrsc5.front_end` uploads its band-index tables on every call** (4.3 MB per HD demod call, about 2 MB per verify
  call on the test cases): a `device_const` cache would remove it. Found in the final counts, after the suites; not
  changed.
- **Demodulators left on the per-row default**: ATSC (by measurement, above); FM, NOAA and SAME do host parsing of the
  verifier's handoff (no device work to batch).
- **Live mode** shows no measurable change on `fm_sweep` (two pairs; the band was already real time).
- **Launches rose** a little for FM and NOAA single calls (row-batched paths); a batch of 32 costs about what one row
  did before.
- **Not run**: quiet-CPU timings (the CPU was saturated by other agents throughout), the full sweep looks, live bands
  other than `fm_sweep`.
- **Stage figures**: not regenerated; no label, level or box changed on any capture (every pinned row and box summary
  reproduces on all four engines).
