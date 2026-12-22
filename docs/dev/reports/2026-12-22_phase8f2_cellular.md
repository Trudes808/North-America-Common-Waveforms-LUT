## Phase 8F2 report: the cellular family on GPU pathways (LTE downlink, LTE-M, NR downlink, NB-IoT, LTE and NR uplink)

**Where the work is.** Branch `phase8f2-cellular` in `/home/sat3737/Documents/NACW-LUT-phase8f2-cellular`, from `main`
`70de0ef` (main did not move; nothing to merge). Not pushed; `main` and the other worktrees were not touched. I did all
the work myself (no sub-agents). Scratch: `/tmp/claude-1072903897/s/319337503655/scratchpad/p8f2/` (written `p8f2/`).
No pinned file was changed and nothing was re-pinned.

### Before / after

**1. Per call, one emission per call** (`tools/audit_gpu_stages.py synth`, the six test transmitters, 5 cases each:
-6 / -3 / 0 dB relative to the verifier's minimum, 20 dB, noise; CUPTI counts, means per call; "before" is `main` exported
to `p8f2/before_tree`, "after" this branch; `p8f2/runs/audit_before.jsonl`, `audit_after.jsonl`, `audit_after_lte.jsonl`).
Device seconds are verify + demod on these short cases (2-100 ms of signal); counts do not depend on load.

| waveform | copies back v / d, before -> after | launches v / d, before -> after | device s / call before -> after | level flips; max dlog10 Pfa host vs device (before = after unless shown) |
|---|---|---|---|---|
| nr_fr1_dl | 76 / 1 -> **2** / 1 | 1952 / 109 -> 1704 / 108 | 0.034 -> 0.031 | 0; 0.0021 |
| lte_downlink | 26 / 1 -> **2** / 0.8 | 237 / 0 -> 443 / 162 | 0.055 -> **0.030** | 0; 3.4e-5 -> 1.9e-5 |
| lte_m | 28 / 0 -> **3.6** / 0 | 235 / 0 -> 641 / 0 | 0.070 -> **0.039** | 0; 0 |
| nbiot | 1 / 1 -> 1 / 1 | 854 / 122 -> 854 / 122 | 0.014 -> 0.013 | 0; **7.7 on one case, on `main` too** (below) |
| lte_ul | 43 / 8 -> **19** / 8 | 492 / 21 -> 650 / 21 | 0.019 -> 0.020 | 0; 4.2e-5 |
| nr_ul | 154 / 0 -> **57** / 0 | 1765 / 0 -> 2607 / 0 | 0.072 -> 0.074 | 0; 1.1e-5 |

More launches where work moved from the host onto the device (the LTE PBCH decode, the uplink p-values, the LTE-M
repetition test).

**2. Per call on the real emissions** (every recorded call of the two stress captures, replayed on the capture,
device engine, CUPTI over the whole call including the cuts; `p8f2/runs/counts_real.log`, `counts_real_before.log`):

| waveform (emissions) | copies back per emission: before -> after one-per-call / batched | launches per emission: before -> after one / batched |
|---|---|---|
| nr_fr1_dl (32, 700 MHz) | 96 -> 3 / 3 | 2552 -> 2239 / 2239 |
| lte_downlink (34, verify + demod) | 37.7 -> 2.2 / **0.53** (18 per call of 34) | 2810 -> 1360 / 961 |
| lte_m (34) | 37.9 -> 2.4 / 0.74 | 2810 -> 1370 / 971 |
| nbiot (34) | 1.03 -> 1.03 / 1.03 | 1996 -> 1996 / 1996 |
| lte_ul (60, 850 MHz uplink) | 15.8 -> 11.1 / 9.4 | 547 -> 578 / 525 |
| nr_ul (60) | not measured before (the counting run ran out of device memory while another package's GPU suite held it) -> 20.7 / 15.8 | -> 942 / 736 |

**3. Rows per stage call in the grouped ladder** (`tools/bench_ladder.py` with a scratch wrapper that counts the calls of
every `verify_many` / `demod_many`, of every native `verify_rows` / `demod_rows` through `run_rows`, and of every
one-row `verify_iq` / `demod_iq`: `p8f2/scripts/bench_rows.py`; device engine):

| capture / waveform | before | after |
|---|---|---|
| 700 MHz, lte_downlink verify | 306 one-carrier calls over 68 `verify()` calls (34 emissions, then LTE-M re-running the same 34: the memo held 8, measured 68 misses, 0 hits) | 2 `verify_many` calls (34 emissions, then LTE-M's 34 from the memo); 12 native calls of **14.8 carriers** each (178 carriers) |
| 700 MHz, lte_downlink demod | 7 one-emission calls (host PBCH) | 2 `demod_many` calls (7 + 7 from the memo); every cell's PBCH in one batch per call |
| 700 MHz, lte_m verify | 34 per emission (LTE re-run per emission: the memo held 8) | 1 `verify_many` call (34), the parent's results from the memo |
| 700 MHz, nr_fr1_dl verify | 32 one-row calls | 1 `verify_many` (32); 32 native calls of **1 row** (by measurement, below) |
| 700 MHz, nbiot verify | 34 one-row calls | 3 `verify_many` calls (34, one per cut rate); 33 native calls of 1 row (by measurement) |
| 850 MHz uplink, lte_ul / nr_ul verify | 400 one-emission calls each | 17 `verify_many` calls each, **23.5 emissions per call**: one DM-RS test pass per width per call |

**4. Ladder seconds on the stress captures** (`bench_ladder`, stage 1 batched on CuPy in every column; host = `batch-cupy`
(stages on host arrays), device = `batch-cupy-device`; each run a fresh process, first-use compilation included;
pinned rows checked as the test checks them; `p8f2/runs/before_bench.json`, `after_bench.json`). Machine: load average
377-380 (stuck processes, as in earlier phases); the Bluetooth package's CPU suites and the ISM 900 package's NumPy
`classify` runs were on the CPU throughout; no other process was on the GPU during these runs (the Bluetooth package's
GPU suite started at 02:00:56, after the last device run).

| capture | ladder s host before / after | ladder s device before / after | whole run device before / after | pinned rows | stage fallbacks |
|---|---:|---:|---:|---|---|
| 700 MHz downlink | 64.4 / 66.8 | **10.7 / 4.4** | 20.3 / 10.0 | ok in all 4 | 0 |
| 850 MHz uplink | 21.7 / 24.0 | **12.4 / 9.2** | 23.6 / 21.6 | ok in all 4 | 0 |

Per waveform and stage, device engine, before -> after (s): LTE verify 6.19 -> 1.26, LTE demod 1.25 -> 0.20, NR verify
2.17 -> 1.82, NB-IoT verify 1.09 -> 1.05, LTE-M 0.01 -> 0.06 (its own time; before, LTE-M's re-run of the LTE search was
charged to lte_downlink), lte_ul verify 3.86 -> 3.03, nr_ul verify 8.45 -> 6.13. The host columns run the unchanged
reference code; their difference is load.

**5. Live mode, 700 MHz downlink** (`tools/evaluate_live_realtime.py --band lte700 --loops 10`, references of phase 7S
round 2, device engine; `p8f2/runs/live_*`). **All six live runs overlapped the Bluetooth package's GPU suite**
(`test_real_captures -k batch-cupy`, 100 MSps capture included, started 02:00:56): the GPU was shared, so these numbers
are noisy; before and after ran back to back under the same sharing.

| budget | after: verdict, reference reached, stages 2/3 share of the stream | before, same hour |
|---|---|---|
| 0.5x | not real time, 3/6 (stages 2/3 0.21) | not real time, 4/6 (0.18) |
| 1x (3 runs) | real time 6/6 by 3.4 s (0.049); **not real time 5/6** (stage 1 0.44, stages 2/3 0.26 of the stream: the outlier); real time 6/6 by 6.3 s (0.16) | real time 6/6 by 2.5 s (0.11); by 4.1 s (0.17); by 4.3 s (0.19) |
| 2x | real time 6/6 by 1.7 s (0.054) | real time 6/6 by 2.0 s (0.12) |

Stage 2/3 work per second of stream fell by about half in the quiet-looking runs (1x 0.112 -> 0.049, 2x 0.120 -> 0.054),
but the time to reach all six channels did not improve and one 1x run missed a channel. With the GPU shared and three runs
per tree I cannot separate my change from the sharing; the phase 8P report measured 6/6 by 2.6, 3.1 and 4.7 s at 1x on
`main`'s code. The live loop's direct verifier calls (spot checks, rechecks) use `verify()` per emission; on the device
engine LTE's `verify()` now takes the batched path with one emission (identical results).

### What each waveform's batched stages take as rows, and what left the host

The pattern (`nacw/core/lte/rows.py`): these waveforms find their carriers, segments or anchors themselves, so each keeps
its own `verify()` / `demod()` for one emission and gets its own `verify_many()` / `demod_many()` for many. On the host
engine those are `verify()` / `demod()` of each emission (the exact reference, unchanged). On the device engine they cut
every emission, group the rows that can share a call (one rate, one length, one shape: a Fourier resampling or a CP fold
depends on the row's length, never on padding), and run them through the base classes' `run_rows` (native `verify_rows`
/ `demod_rows`, `max_rows`, `MAX_BATCH_BYTES`, a failing batch re-run row by row on the host and recorded). A whole
device `*_many` that raises is re-run emission by emission on the host engine, every emission recorded
(`rows.guarded_many`). `grouped._custom` now treats a waveform with its own `verify_many` / `demod_many` as batched.

**nr_fr1_dl.** Row: one emission's cut (the box, >= 8 MHz, first 0.1 s); rows of one rate, length, band and SSB-case
class share one front end and search. Row-independence fixed (below). Off the host: the second timing hypothesis (a
per-row host loop over the CP metric) now on the device; refine's 11 reads per grid, the starts, carrier offsets and CP
metrics of every grid in **one** read per call (76 -> 2 copies per call); the pre-detection's per-(block, root)
accumulate is one CuPy kernel rounded operation by operation as the separate operations (bit-equal, tested): 64 -> 54 ms
per row on the 700 MHz cuts. **One row per call, by measurement**: on the 700 MHz cuts (warm pool) 52-54 ms per row
alone, 58-70 ms per row at 4 or 16 rows per call; the search is memory-bound (six 11.5 MB symbol grids and twelve IFFT
planes per grid and row), batching amortises nothing and costs locality. Demodulator: `decode_pairs` decodes the SSBs of
every verified row of any number of front ends in one LLR / polar batch. **The polar decoder stays on the host below 256
codewords**, by measurement: the GPU SCL decoder costs 17.4-17.8 ms whatever the batch (8 to 512 codewords: launch-bound),
the host 2.6 ms at 8 and 22 ms at 256 (one LLR transfer). No NR emission verifies on the stress captures, so the
demodulator never ran there.

**lte_downlink.** Row: one carrier candidate of one emission (rows of every emission of a call together). Off the host:
the box PSDs of `lte_candidates` (a host Welch of 2^21 samples: 153 of the 191 ms an emission cost on the device engine, measured on 7 of the 700 MHz emissions) now
`core/lte/welch.py` (scipy_welch_twosided's segments, window, complex128 FFTs and float32 rounding; agrees to one float32
ulp, often bit for bit); every carrier's front end (one Fourier resampling, per-row power, one correlation bank) and
search (fold, CFAR, the 6 candidate cells per row with their PSS positions, carrier offset and SSS decode in complex128)
on the device with one read per call; the decisions (`_decide`, `_cell_from`) are `search()`'s on the host from those
numbers. Each carrier is cut over the first 0.105 s of the window only (the front end reads 0.1 s): the channelizer's
shorter cut is the longer cut's prefix sample for sample (measured on 9 cuts of the 700 MHz capture), so all carriers of a
call fit on the device. Demodulator: every frame of every cell of a call in one pass (symbol FFTs, each port's channel as
one precomputed linear map per PCI, the three antenna hypotheses, descrambling, de-rate-matching), the single-frame AND
the soft-combined 40 ms decodes in ONE `viterbi_tailbiting` batch, CRC-16 with the port masks on the device, one read;
the claims are `pbch_mib`'s (`mib_claims`, the host path's decode order through callbacks). The verify / demod memo holds
256 results on the device engine (8 on the host, as before): with 8, LTE-M's round re-ran the whole LTE search for every
emission (measured: 68 misses, 0 hits on the 700 MHz capture). On the device engine one emission's `verify()` /
`demod()` is the one-emission case of the batch.

**lte_m.** `verify_many` = the parent's `verify_many` + `demod_many` (batched, remembered), each emission judged as
`verify()` judges it; the PBCH-repetition test runs on the device (one read per tested cell); `demod_many` reads the
verifier's search. The sharing through the memo is kept (and now holds a whole round).

**nbiot.** Row: one emission's cut (box + 2 MHz). Row-independence fixed (below). **One row per call, by measurement**
(1 s at 3.9 MSps, warm pool: 18.9 ms per row alone, 19.4 / 22.7 / 24.8 / 26.2 ms per row at 2 / 4 / 8 / 16 rows per call;
7.9 x the row's bytes held per row). It already read back one packed array per call; `demod_many` decodes every verified
row from its batch state (one `npbch_decode_batch` per state).

**lte_ul / nr_ul.** Row: one emission's band (box plus margins). Each emission's segments, front end(s) and allocation
hypotheses stay its own (per emission, host logic); the DM-RS tests of all emissions of a call run in one
`rs_scores_many` / `comb_scores_many` pass per width and template comb, each hypothesis with the Rayleigh magnitudes it
gets alone, the p-values on the device (rs_lambda's float64 formula; they were computed on the host from three reads per
chunk), one read per width as raw bytes; on the device one search is the one-job case. The Python loops over every
hypothesis (`best_per_symbol`, `nr.uplink._symbol_tables`) became `keyed_max` (the same result bit for bit; checked
against the loop on 300 random cases). The uplink demodulators (no check, D1 de-spreading of a few slots of the
verified emissions) run per emission inside `demod_many`. Not converted: `find_segments`, the front ends'
per-segment reads, `allocation_hypotheses` and `occupied` (host loops over symbols): the 9-16 reads per emission left.

### Row independence

| entry point | before | after |
|---|---|---|
| nbiot `verify_batch` (rows of different lengths) | a row that alone covers 42 frames got 15 (bound -213.8 -> -226.0); strict xfail | each row over its own frames (`nb.row_frames`: its own F and resampled length; rows of one (F, length) share a batch); test passes, two cases, NumPy |
| nr_fr1_dl `front_end` + `search` (audit adapter, B = 8) | 3 rows of 8 differ (one bound -2819 -> -2617, a PBCH block lost) | symbol counts, CP-CFO periods, PSS candidates, positions searched and grids counted per row; **0 differ** on NumPy and CuPy (strict xfail removed) |
| lte_ul `pusch_transmissions` (the LTE-M helper, B = 8) | every row differed (a detection lost) | every row an emission of its own (its floor, segments, magnitudes, padding), the tests batched; **0 differ** on NumPy and CuPy (strict xfail removed) |
| every new `verify_many` / `demod_many` (`tests/test_cellular_rows.py`, six waveforms) | - | device batch = device one emission at a time: structure exact, log10 Pfa within 1e-6 (measured 0 on every real emission); host engine `*_many` = `verify()` / `demod()` exactly |
| every `rows_native` verifier (`tests/test_stage_rows.py`, rows of two lengths) | ATSC only | + lte_downlink, lte_ul, nbiot, nr_fr1_dl, nr_ul: equal to `verify_iq` per row (NumPy 1e-6, CuPy the device rule) |

On the real emissions (every recorded call of the two captures: 32 NR, 34 LTE, 34 LTE-M, 34 NB-IoT, 400 + 400 uplink)
the batched device results equal the one-at-a-time device results in every level, every verify and demod text, and
every log10 Pfa (max |difference| 0).

### Differences the device engine shows against the host

- **On the stress captures**: none outside the device rule; the pinned rows and box summaries reproduce on the device
  engine with 0 stage fallbacks (bench above; suites below).
- **On the real emissions**: 0 level, count or integrity-bit differences against the recorded host results (34 + 34 + 34 + 32
  on 700 MHz, 400 + 400 on 850 MHz).
- **Two NB-IoT test cases beyond the 0.1 rule, both present on `main` already** (identical before and after this package;
  levels equal, both verified, the same PCI):
  - `tests/test_cellular_rows.py` case 4 (-6 dB): `npss_pick`'s argmax over (symbol slot, subcarrier) is a float32 near-tie
    between two alignments one frame apart (median / null 153.732 / 43.590 at both); the host takes slot 137, the device
    slot 4, the 42 frames analysed shift by one, the coherent fraction moves 0.271 -> 0.265: log10 Pfa -7.61 host, -7.24
    device. Named in the test with its own tolerance.
  - the audit's +7 dB case (seed 0): `rotation_search`'s argmax over the per-symbol phase rate lands on another grid point
    (-121.0 kHz host, -135.0 kHz device), coherent fraction 0.872 -> 0.851: log10 Pfa -98.2 host, -90.5 device.
  Both are near-ties of argmax over float32 statistics in `core/lte/nbiot.py` (the audit's category "argmax over
  near-equal values"); the phase 8A and wave 3A audits did not hit them (max 3.5e-4 there). They did not occur on the real
  emissions (34 of 34 equal to the host within 0.1, every pinned row under the device rule). Making them deterministic
  would change the host's choice (a re-pin), so I left them and name them here.
- **Rounding the device now adds**: the LTE PBCH decode uses the float32 tail-biting Viterbi (8S: equal to ConvCode
  down to -2 dB, 2 of 2000 words differ at -4 dB where ConvCode itself fails); the uplink p-values use the device's log /
  exp; the LTE PSD's float64 sums differ in order (one float32 ulp). None changed a result I ran.

### Suites

All on the working tree of `f1a99ef` (the suites started with `253f9a6` checked out plus the uncommitted removal of two
unused helpers in `core/lte/rows.py`, committed as `f1a99ef` while they ran: the same files). Logs `p8f2/final/*.log`.
Run at load 377-419 with the Bluetooth package's CPU suites and, part of the time, its GPU suites (real captures,
synthetic) on the same machine.

| suite | engine(s) | result |
|---|---|---|
| fast suite, `python -m pytest -q` | GPU on | **2002 passed** (12 min) |
| fast suite, `NACW_TEST_GPU=0 NACW_BACKEND=numpy` | NumPy | **1825 passed, 177 skipped** |
| real captures, `NACW_SLOW_REAL=1` (9 captures incl. 100 MSps), legacy + batch-numpy + the data-root test | host | **19 passed** (54 min) |
| real captures, `NACW_SLOW_REAL=1`, batch-cupy + batch-cupy-device | host, device | **18 passed** (10 min); the device engine asserts 0 stage fallbacks |
| synthetic end-to-end (189 captures), legacy + batch-numpy | host | **2 passed** (54 min) |
| synthetic end-to-end, batch-cupy + batch-cupy-device | host, device | **2 passed** (9 min); 0 stage fallbacks |
| negative sets + box-level negatives, `-m "slow or not slow"` | NumPy | **1605 passed, 1 skipped** (the test's own skip) (38 min) |
| live replays (FM OTA, sweep FM) + both ladders on three captures | device, host | **5 passed** |
| row independence + cellular rows + stage rows, slow included | NumPy, CuPy | **44 passed, 6 xfailed** (the xfails are the other families' entries: SAME and HD Radio on two backends, Wi-Fi per-row counts on two) |

Stage fallbacks on the device engine: 0 in every run (end-to-end tests, bench, replays). No pinned row moved.

### Files touched outside the family, and why

- `nacw/pipeline/grouped.py`: `_custom` treats a waveform with its own `verify_many` / `demod_many` as batched (otherwise
  every waveform of this family, all with their own `verify()`, stays per emission); `_est_bytes` asks a verifier's
  `est_cut_bytes(em)` when it has one (NR cuts 0.1 s, LTE 0.105 s per carrier, the uplinks their margins: the window
  estimate made NR chunks of one emission).
- `nacw/stage2_verify/base.py`: `Verifier.carrier_loop_many`, the body of `verify_many` unchanged, so a waveform whose own
  `verify()` wraps the base loop can call it. LTE ended up with its own carrier batch (short cuts, all carriers at once),
  so nothing in the family calls it; it is a 6-line move with no change in behaviour, kept as a documented hook (remove it
  if you prefer the base class untouched).
- Tests: `tests/test_stage_rows.py` (the NB-IoT strict xfail replaced by the test; the native declarations),
  `tests/test_row_independence.py` (two strict xfails removed), `tests/test_cellular_rows.py` (new).
- Family files: the six waveforms' stage-2 / stage-3 files, `nacw/core/lte/` (`nbiot.py`, `lte_m.py`, `uplink.py`,
  `uplink_rx.py`, new `rows.py`, new `welch.py`), `nacw/core/nr/` (`ssb.py`, `uplink.py`). `polar.py`, `pbch.py`,
  `lte_bch.py`, `viterbi.py`, `memo.py` unchanged.
- No tool changed: the rows-per-call counting is a scratch wrapper of `tools/bench_ladder.py` (`p8f2/scripts/bench_rows.py`).

### Host path

Bit-identical where I changed host-executed code, checked against `main` (exported): every value of verify and demod
(evidence texts, measurements, bounds, events, search sizes) on 10 test-transmitter cases per waveform (2 seeds x
-8 / -4 / 0 / 10 dB + noise; `p8f2/scripts/host_dump.py`), and every recorded host result of the two stress captures
replayed on the host engine (texts included). The changes on the host path: NR's per-row counts (identical for one row),
refine's packed read (exact float64), NB-IoT's `row_frames` (identical for one row), `keyed_max` (exact), `pbch_mib` split
into `mib_starts` / `mib_claims` (same decodes in the same order), `lte_candidates` split (same code).

### Not finished, and what to know

- **NR and NB-IoT run one row per call** on the device: measured slower per row in batches (above). Their "native" path
  is the contract's, at one row; the gains there are the removed reads and the fused kernel.
- **NR polar decoding stays on the host below 256 codewords** (measured; the GPU decoder is launch-bound at ~17.5 ms).
  A fused or graph-captured SCL decoder would change that; not attempted.
- **Uplinks**: segments, front ends, allocation hypotheses and the pattern logic are still per emission with host
  loops and reads (9-16 copies back per emission); the batched part is the DM-RS tests. The demodulators run per
  emission. Batching the front ends across emissions (rows of one padded length) is the next step.
- **Live 700 MHz table**: measured only while another package's GPU suite shared the GPU (above); not repeated on a quiet
  GPU.
- `occupied_block` (the live loop's sizing of a verified LTE carrier) still computes its Welch PSD on the host; it is
  called outside a stage scope.
- `Verifier.carrier_loop_many` is unused by the family in the end (see files).
- **Stage figures**: not regenerated: no label, level or box changes on any capture (the pinned rows and box summaries
  reproduce on every engine).

## Addendum (reviewer, 2026-12-22): the live 700 MHz table with no other GPU job

The package's live table overlapped another package's GPU suite. Re-measured on `main` `9bdc131` (both family packages
merged) with no other GPU process of this project running at the start or end of any run (process list checked; a CPU
suite of another package was running; load average 454, which on this machine is mostly processes in uninterruptible
sleep). `tools/evaluate_live_realtime.py --band lte700 --loops 10 --reference-from p7s/rt_r2b/realtime.json`, CuPy
backend, device stage engine.

| budget | verdict | work / stream | stage 1 | stages 2/3 | reference reached | all by (s) | pending at end |
|---|---|---:|---:|---:|---|---:|---:|
| 0.5x | real time | 0.39 | 0.121 | 0.163 | 6/6 | 7.61 | 1 |
| 1x | real time | 0.37 | 0.089 | 0.102 | 6/6 | 2.62 | 0 |
| 1x | real time | 0.38 | 0.077 | 0.157 | 6/6 | 3.72 | 0 |
| 1x | real time | 0.35 | 0.037 | 0.143 | 6/6 | 4.61 | 0 |
| 2x | real time | 0.28 | 0.023 | 0.040 | 6/6 | 1.18 | 0 |

- The missed channel in one of the package's 1x runs does not reproduce without GPU sharing: three of three 1x runs
  reach all six reference channels.
- At 1x, time to all six channels (2.6 to 4.6 s) is the same as the pipeline package measured (2.6 to 4.7 s); stages
  2 / 3 take 0.10 to 0.16 of the stream.
- At half budget the band is now real time in the one run taken (6/6 by 7.6 s); the pipeline package's table and this
  package's shared-GPU runs had it at 3 or 4 of 6.

