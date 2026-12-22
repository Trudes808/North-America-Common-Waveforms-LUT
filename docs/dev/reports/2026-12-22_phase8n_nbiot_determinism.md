# Phase 8N: NB-IoT gives the same answer on host and device arrays (2026-12-22)

Branch `phase8n-nbiot-determinism` from `main` `69ea665` (`main` had not moved at the end). Scratch and logs:
`/tmp/claude-1072903897/s/319337503655/scratchpad/p8n/` (called `p8n/` below).

**Both cases have one cause, and it is neither of the reported ones.** The engines part at the first decision of the
chain, the symbol timing. It is fixed at that point. On a 400-case sweep, host / device differences beyond 0.1 went from
6 (largest 16.0) to 0 (largest 2.6e-4), with the same detection counts. No pinned row moved in the suites run.

## First divergence

`p8n/walk.py`: the same host cut given to both engines, old code (`69ea665`), 3.84 MSps, one subframe SF = 3840 samples.

| quantity, in chain order | case 1 (-6 dB) host | device | case 2 (+7 dB) host | device |
|---|---|---|---|---|
| resampled input z | equal | equal | equal | equal |
| CP score, largest relative difference | 6.7e-16 | | 2.7e-15 | |
| **CP offset o (`symbol_timing`)** | **3214** | **1294** | **2365** | **445** |
| NPSS slot j / subcarrier k | 137 / 106 | 4 / 106 | 133 / 113 | 0 / 113 |
| NPSS subframe start (sample) | 40792 | 2392 | 38845 | 445 |
| the same modulo one frame (38400) | 2392 | 2392 | 445 | 445 |
| phase rate f_r (Hz) | -225700 | -225700 | -121000 | -135000 |
| coherent fraction | 0.2707 | 0.2654 | 0.8718 | 0.8513 |
| PCI | 170 | 170 | 144 | 144 |
| coherent bound, log10 | -7.613 | -7.239 | -98.226 | -90.501 |

Giving the device the host's `o` makes everything after it agree (Q within 3.6e-7 relative, bound within 3e-5).

- **Cause, both cases**: the cyclic-prefix pattern repeats every slot (7 symbols, exactly SF / 2), so `o` and `o + SF / 2`
  have the same 14 CP starts and the same score. The argmax over a whole subframe was decided by the last bit of a
  float64 sum. NPSS slots 7 apart then name the same alignment, but when the slot index wraps the two starts are one
  frame apart and the analysed frames shift by one.
- **Case 1** is therefore one physical alignment under two labels. The tie is upstream of `npss_pick`.
- **Case 2** is not a property of the `rotation_search` grid. The transmitter's signal begins at sample 19645, so the frame
  whose NPSS subframe starts at 445 holds noise only: one empty frame of 42 is the 2.4 % drop from 0.872 to 0.851. The
  14 kHz jump in f_r is a neighbouring lobe (one turn per 274-sample symbol, 14.01 kHz) chosen on different frames.

How often, old code: the engines chose different `o` in 78 of 200 synthetic cases and different grids in 15 of the 34
real emissions. On a verified signal it only changed the result where the index wraps. On one real emission without an
anchor (track 19) the two grids also gave slightly different NPSS sums, and the engines picked different positions; it was
unverified with bound 0 on both.

## The rule

`nacw/core/lte/nbiot.py`, the brief's option 1 (one representative per equivalence class):

1. `symbol_timing` searches `o` over half a subframe. The other half held the same hypotheses.
2. `subframe_start` returns the start modulo one frame, so the frames analysed begin at the first start in the record,
   whichever grid (o, j) found it.

No margin was added. With the duplicate gone, the runner-up CP offset is at least 9e-6 below the best (200 cases, median
2.7e-3) against a host / device spread of 7.5e-16. A tolerance tie-break would also only move the sensitive point to the
edge of its margin.

Gap between best and runner-up, and engine spread, for every argmax of the chain after the fix (`p8n/gaps.py`, 200 cases,
-8 to +10 dB, 20 seeds each):

| pick | smallest gap | median gap | largest host / device spread (top 20) | cases with > 1 candidate within 1e-6 | different pick, before -> after |
|---|---|---|---|---|---|
| CP timing | 9e-6 | 2.7e-3 | 7.5e-16 | 200 -> 0 | 78 -> 0 |
| NPSS slot x subcarrier | 0 (see below) | 4.5e-3 | 4.4e-7 | 25 -> 24 | 78 -> 0 |
| NPSS slip refinement | 6.3e-3 | 7.7e-2 | 3.2e-7 | 0 -> 0 | 8 -> 0 |
| phase rate | 1.4e-7 | 6.8e-5 | 4.7e-7 | 1 -> 1 | 3 -> 1 |
| NSSS (`nsss_search`) | 1.6e-3 | 0.94 | see note | 0 -> 0 | 5 -> 0 |

- The 24 NPSS ties (`p8n/trace.py`) are all exactly equal values at one subcarrier, in slots at most 4 apart (neighbouring
  medians land on the same element, on both engines alike). The slip refinement that follows searches 5 slots either way,
  and its own gap is never below 6.3e-3, so the tie does not reach the result.
- NSSS note: the spread is below 1e-5 in 199 cases and 1.4e-2 in one, the case whose phase rate flips (+6 dB, seed 18, see
  the end). There the best NSSS value moves by 1.3e-4 relative and the PCI is the same.

## Sweep before and after

`tools/sweep_host_device.py` (new): verify and demod per case, NumPy path against CuPy path; 10 SNRs x 40 seeds; PCI over
0-503, 1 or 2 ports, offset within +-400 kHz, timing 0-10 ms, as the transmitter draws them. Same cases for both versions
(`p8n/before.jsonl`, `p8n/after.jsonl`; before = an export of `69ea665`).

| SNR (dB) | cases | verified, before -> after | MIB correct, before -> after | > 0.1, before -> after | largest, before -> after |
|---|---|---|---|---|---|
| -8 | 40 | 1 -> 1 | 1 -> 1 | 0 -> 0 | 1.9e-6 -> 1.9e-6 |
| -6 | 40 | 29 -> 29 | 29 -> 29 | 0 -> 0 | 9.5e-6 -> 9.4e-6 |
| -4 | 40 | 40 -> 40 | 40 -> 40 | 0 -> 0 | 8e-6 -> 8e-6 |
| -2 | 40 | 40 -> 40 | 40 -> 40 | 0 -> 0 | 1.2e-5 -> 1.2e-5 |
| 0 | 40 | 40 -> 40 | 40 -> 40 | 1 -> 0 | 1.5 -> 2.5e-5 |
| +2 | 40 | 40 -> 40 | 40 -> 40 | 2 -> 0 | 3.4 -> 4e-5 |
| +4 | 40 | 40 -> 40 | 40 -> 40 | 1 -> 0 | 4.0 -> 4.7e-5 |
| +6 | 40 | 40 -> 40 | 40 -> 40 | 1 -> 0 | 6.0 -> 6.5e-5 |
| +8 | 40 | 40 -> 40 | 40 -> 40 | 0 -> 0 | 8.8e-5 -> 8.8e-5 |
| +10 | 40 | 40 -> 40 | 40 -> 40 | 1 -> 0 | 16.0 -> 2.6e-4 |
| all | 400 | 350 -> 350 | 350 -> 350 | 6 -> 0 | 16.0 -> 2.6e-4 |

- Host and device counts are equal in every cell. "MIB correct" is a CRC pass with PCI, ports and mode equal to the truth.
- Before, 8 cases differed in structure (window; in one also blocks passed, blocks tried and integrity bits; in one
  unverified case the PCI). After: 0.
- The two reported cases after the fix: same start, frames, f_r and PCI; log10 Pfa equal in case 1, 3e-5 apart in case 2.

**What got weaker.** When a record begins with silence, the first start in the record can be an empty frame. The old code
sometimes skipped it by luck of the tie; now it is always counted. On the host 9 verified cases of 400 changed their
bound, all to a weaker one: by 0.4 to 1.4 at -6 to -2 dB and by 2.7 to 9.4 at +2 to +8 dB (on the device up to 16.0, at
+10 dB). Host block passes total 1557 before and after (one case lost a block, one gained one). No detection was lost. The
two reported cases now sit at the weaker of their two old values (-7.24, -90.50).

## Real emissions, 700 MHz capture

Every recorded NB-IoT call of the OTA 726-758 MHz capture (34, from `p8f2/runs/calls_cell700_host.jsonl`), replayed by
`p8n/real.py`:

| | before | after |
|---|---|---|
| host against device beyond 0.1 | 0 of 34 | 0 of 34 |
| largest log10 Pfa difference | 5.3e-6 | 5.3e-6 |
| verified / passes / bits differ | 0 | 0 |
| analysed window differs | 1 | 0 |
| internal grid (j, k, o, f_r or PCI) differs | 15 | 0 |
| verified | 1 | 1 |

The confirmed anchor at 755.6 MHz is unchanged on both engines: PCI 319, 97 frames, the same window, 11 of 11 blocks, 119.7
bits, the same evidence text, log10 Pfa difference 0. On the host its slot label was 22 and is now 29. Two unverified
emissions changed evidence text on the device only, to what the host already said; host text is the same for all 34.

## Other waveforms (measure only)

`tools/sweep_host_device.py --relative --snrs -3 0 6 --seeds 4`: 33 other waveforms, 12 cases each, SNR relative to each
transmitter's verify minimum (`p8n/others.jsonl`). **0 of 396 beyond 0.1, 0 structural differences.** Largest: nr_fr1_dl
3.1e-3, lora_us915 5.9e-4, lte_ul 9.1e-5, lte_downlink 4.8e-5, lte_m 2.3e-5, nr_ul 9.8e-6; exactly 0 for the rest. I checked
with a CuPy memory hook, on one case per waveform, that each device run got CuPy input and allocated on the device.

This covers the audit's "argmax over near-equal values" sites only through their waveforms' end results. Twelve cases
cannot exclude a rare flip: the NB-IoT defect itself showed in 1.5 % of cases. I did not instrument those sites one by one.
Nothing outside NB-IoT was changed.

## Bench

`p8n/bench.py`: `verify_iq` on the confirmed anchor's cut (15.6 M samples at 15.625 MSps), 3 interleaved rounds; device
median of 15 calls, host of 5, after 2 warm-up calls.

| | before (3 rounds) | after (3 rounds) |
|---|---|---|
| device, ms | 100.1, 101.5, 105.6 | 103.3, 99.7, 101.8 |
| host, ms | 1288, 1352, 1418 | 1281, 1207, 1251 |

No measurable slowdown. Running alongside: other packages' CPU suites (`legacy or batch-numpy`) and at least one plain
`pytest -q`, which may use the GPU; no `batch-cupy`, `bench_ladder`, `evaluate_live_realtime` or `audit_gpu_stages`
process; load average about 630.

## Suites

Run once at the end on this branch with other packages' suites on the same machine; logs `p8n/final/*.log`.

| suite | result |
|---|---|
| fast suite, GPU on | 2089 passed (21 min) |
| `test_cellular_rows.py`, `test_row_independence.py`, `test_stage_rows.py`, slow included | 64 passed, 2 xfailed (the existing Wi-Fi per-row count entries) |
| `test_wf_nbiot.py`, `data` and `gpu` included | 28 passed |
| nine real captures, `batch-cupy-device`, `NACW_SLOW_REAL=1` | 9 passed (asserts 0 stage fallbacks) |
| 700 MHz capture, `legacy` and `batch-cupy` | 2 passed |
| live replays (FM OTA, sweep FM) | 2 passed |
| synthetic ladder, 189 captures, `batch-cupy` and `batch-cupy-device` | 2 passed (its pins include 3 rows naming nbiot) |
| `test_wf_nbiot.py` and the nbiot cases of `test_cellular_rows.py`, `NACW_STAGE_STRICT=1` | 24 passed (no stage call raised) |

## Files

- `nacw/core/lte/nbiot.py`: the two changes.
- `tests/test_wf_nbiot.py`: the CP repetition at three FFT sizes, the timing range and true start of both cases, two grids
  giving one start, both cases host against device.
- `tests/test_cellular_rows.py`: `KNOWN_HOST_DEVICE` is empty. `KNOWN_DEVICE_FLIPS` stays empty (not touched).
- `tools/sweep_host_device.py`: new. This report. Nothing outside the brief's list.

## Not finished, or left as it is

- **The phase-rate label can still flip between lobes.** In 1 of 400 cases (+6 dB, seed 18; the same before the fix) the
  host reports f_r -150000 Hz and the device -164000 Hz, neighbouring lobes whose scores differ by about the engines'
  rounding. The log10 Pfa difference in that case is 0 and nothing structural differs; only the measurement
  `symbol_phase_rate_hz` does. A margin would not cure it, and a finer grid would change the bound's trial count and so
  every NB-IoT value, so I left it.
- A start within a sample of the frame boundary could still land one frame apart if the engines' `o` differed by a sample.
  Not seen in 400 cases.
- Not run: the NumPy-only fast suite, the full negative sets, the synthetic ladder on `legacy` / `batch-numpy`, and the
  other eight real captures on the host engines. The brief did not ask for them.
