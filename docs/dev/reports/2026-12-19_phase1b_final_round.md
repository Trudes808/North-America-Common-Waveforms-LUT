## Phase 1B, final round: report

**Outcome.**
- Legacy reproduces every pinned `*_ladder` column on this tree, so I re-pinned nothing.
- Across all three engines, 5 data tests fail. None of the 5 is caused by the batch engines:
  - 4 batch tests fail on an unpinned `decode_summary` column that the Wi-Fi package left empty in the baseline.
  - 1 live-mode test fails identically on main 2d164c9.
- Fallbacks are 0 in every batch run.

Tree: `phase1b-stage1-batch` at HEAD **46e44c7**, on top of your merge 08249a9, which contains main 2d164c9. Main has since moved to e4c4d8d; I did not merge it. Nothing was pushed, main was not touched, nothing of mine is left running, the worktree is clean, and the temporary worktree `main_ref2` has been removed.

### 1. The rule (commit 46e44c7)
- `tests/_helpers.py` adds `measured_text_diff`, `alternatives_diff` and `TEXT_RULE_COLUMNS = (verified_by, decode_summary)`.
- How it compares two texts:
  - Numbers are tokenised, and the text around them must be identical.
  - A number followed by Hz, kHz, MHz, ppm, s, ms, us or % may differ by 1e-3 relative; dB numbers may differ by 0.05 absolute.
  - Every other number must be identical, and a change of unit fails.
  - For `alternatives`, every JSON field except `stage2` must be identical; `stage2` uses the same text rule.
- `batch_normalized` applies the rule to `verified_by`, `decode_summary` and the alternatives. I removed `KNOWN_BATCH_DIFFS` and the xfail.
- `tests/test_batch_text_rule.py` has 24 tests, all passing:
  - **Accepted:** the BLE deviation 226172 → 226098 Hz, plus cases for %, dB within 0.04, and the ms/us/kHz/s/ppm units.
  - **Rejected:** a packet count off by one; a window count +1; a log10 Pfa bound −1362.3 → −1362.4; access address 8E89BED6 → …D7; PCI 255 → 254; a unitless SSS z of 8.5 → 8.6; dB off by 0.1; integrity bits; BLE channel 37 → 38; Hz → kHz; a deviation off by 5e-3; added text; an added number.
- The only thing the rule absorbed in the real runs is batch-cupy on ism2g4_full, tracks 258 and 261: BLE deviation 226172 → 226098 Hz (3.3e-4 relative). batch-numpy needed the rule nowhere.
- No measured quantity printed without a unit tripped the rule.

### 2. Legacy on the joint tree (item 2)
- **Pinned columns: no row differs.** `LADDER_COLUMNS` plus the SDW columns match on all nine captures, the stage-1 check against `*_corrected` is clean, and the synthetic set (188 rows) passes. There is no re-pin commit.
- **Unpinned `decode_summary`: 5 rows differ.** The baseline holds `''`, and legacy (like both batch engines) now produces a summary:
  - wifi5g track 100: `OFDM confirmed: 95/96 FCS (3033 bits)… SSIDs …`
  - ism2g4_full track 37: `5 of 6 MPDUs with a valid FCS…`
  - ism2g4_full track 90: `OFDM confirmed: 75/96 FCS…`, with the names of four Wi-Fi Direct printer networks
  - ism2g4_full track 157: `OFDM confirmed: 2/2 FCS (64 bits)…`
  - ism2g4_full track 179: `OFDM confirmed: 27/29 FCS…`, with SSIDs
- **Cause:** the wave 2A re-pin (96822ba, then bce983e) wrote these rows as confirmed with an empty `decode_summary`. I didn't confirm whether that was deliberate. If it was meant to keep network names read off the air out of the repo, it matches 2d164c9's message ("network names read off the air left out").

### 3. Batch engines after the rule
- Against this tree's legacy run, on every column the batch test checks: **0 rows differ** for batch-numpy and batch-cupy on all nine captures (cupy only through the rule rows above).
- Against the baseline, they show the same 5 `decode_summary` rows as legacy. Because the batch test also compares `decode_summary` against the baseline, 4 tests fail:
  - `wifi5g-batch-numpy`
  - `wifi5g-batch-cupy`
  - `ism2g4_full_100MSps-batch-numpy`
  - `ism2g4_full_100MSps-batch-cupy`
- All four fail at `test_real_captures.py:99`, after the fallback assertion and the stage-1 check have passed.
- I left them failing. Options:
  - **(a) Recommended:** compare batch `decode_summary` only where the pinned value is non-empty. This is a one-line change at `tests/test_real_captures.py:98` and `tests/test_lut_synthetic.py:245`. `verified_by` stays checked on those rows.
  - **(b)** Pin the summaries. This puts SSIDs and printer names into the repo.
  - **(c)** Pin redacted summaries.

### 4. Suite counts
| Suite | Result |
|---|---|
| Fast suite (GPU enabled) | 1416 passed, 0 failed |
| `-m "slow and not data"`, synth_new, full negative sets not repeated: CPU | 10 passed, 3 skipped (GPU tests) |
| Same, GPU | 3 passed |
| `-m data`, `NACW_SLOW_REAL=1`: CPU | 31 passed, 3 failed, 9 skipped (GPU tests) |
| Same, GPU | 7 passed, 2 failed |

Data failures:
- The 4 batch tests in section 3.
- `test_live_replay_real.py::test_fm_replay_pinned_to_its_ledger`:
  - It fails identically on main 2d164c9, in a separate worktree, with both the default and the `NACW_BACKEND=numpy` environment.
  - The ledger's verified list has 5 more channels than the pin in `tests/data/live_replay_fm.json`. The extra VERIFIED entries are `hd_radio_fm`, added by the broadcast package's NRSC-5 verifier.
  - The confirmed channels and `last_loop` are equal.
  - This is a package interaction in live mode, which isn't mine to change.

**Fallbacks: 0 in every batch run.** That covers 9 batch-numpy and 9 batch-cupy real-capture runs, the batch-numpy and batch-cupy synthetic runs, and the fast-suite batch tests. Each asserts `fallback_count() == 0` before any comparison.

### 5. Timing split
Taken from the data-suite runs themselves (`nacw classify --attempt-decode`); no separate benchmark. Seconds shown as measurement / ladder / total.

**The machine was shared:** load average 3–59 on 20 cores, with 5 other agents and a shared GPU. The CPU and GPU runs happened at different times.

| capture | legacy | batch-numpy | batch-cupy |
|---|---|---|---|
| fm_broadcast | 98.1 / 12.8 / 113.0 | 46.6 / 12.4 / 60.2 | 5.5 / 12.5 / 19.1 |
| cell700_downlink | 245.0 / 234.8 / 480.2 | 116.8 / 159.5 / 277.1 | 6.7 / 102.6 / 109.8 |
| ism900 | 51.2 / 7.8 / 59.8 | 30.1 / 5.9 / 36.8 | 2.2 / 3.9 / 6.6 |
| adsb_dme | 133.5 / 0.0 / 134.4 | 77.4 / 0.0 / 77.8 | 5.7 / 0.0 / 6.1 |
| hdtv_uhf | 96.6 / 93.2 / 190.6 | 66.8 / 186.8 / 254.3 | 4.8 / 170.0 / 175.2 |
| wifi5g ch36 | 163.7 / 3.6 / 167.7 | 152.3 / 3.1 / 156.2 | 6.2 / 1.6 / 8.1 |
| cell850_uplink | 301.5 / 373.1 / 676.2 | 148.2 / 323.6 / 472.6 | 12.2 / 375.3 / 388.4 |
| ism2g4 narrow | 258.8 / 10.0 / 269.3 | 165.3 / 8.4 / 174.3 | 15.8 / 10.9 / 27.3 |
| ism2g4 full | 282.1 / 14.5 / 297.3 | 226.1 / 14.7 / 241.5 | 23.2 / 15.9 / 39.9 |
| **sum** | **1630.5 / 749.7 / 2388.5** | **1029.5 / 714.4 / 1750.8** | **82.3 / 692.6 / 780.4** |

- Measurement is about 19.8x faster on batch-cupy and 1.6x on batch-numpy. End to end, batch-cupy is 3.1x faster.
- **The ladder is now the bottleneck: 89% of batch-cupy wall time.**
- Ladder work is identical across engines (same `decode_attempts`). Its spread runs in both directions: HDTV 93 s legacy vs 170–187 s batch, but cell700 235 s legacy vs 103 s cupy. That looks like machine load rather than the engines.
  - I checked that the batch extraction is not the cause on HDTV. A whole-capture 6 MHz cut returns the same dtype and length and costs about the same: 0.9 s legacy vs 1.3 s first time, 0.08 s cached.
  - Beyond that, the HDTV gap is not investigated.

### 6. Commits this round
- 46e44c7 (the rule and its tests, timing hooks in `test_real_captures`). There is no re-pin commit.

### 7. Left failing
- The 4 batch `decode_summary` tests: your call between (a), (b) or (c) in section 3.
- The live FM replay pin: an interaction between packages, also failing on main.

Logs and the full row analysis are in `/tmp/claude-1072903897/s/319337503655/scratchpad/phase1b/acc6/` (`fast.log`, `slow_cpu.log`, `slow_gpu.log`, `data_cpu.log`, `data_gpu.log`, `timings_cpu.jsonl`, `timings_gpu.jsonl`, `analysis.txt`). The scripts are `/tmp/claude-1072903897/s/319337503655/scratchpad/phase1b/scripts/analyse_round3.py` and `/tmp/claude-1072903897/s/319337503655/scratchpad/phase1b/scripts/timing_table.py`.
