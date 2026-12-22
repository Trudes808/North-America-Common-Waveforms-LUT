## Phase 8F1 report: the Bluetooth family on the GPU (bluetooth_le, ble_beacons_trackers, bluetooth_le_data, bluetooth_classic)

**Where the work is.** Branch `phase8f1-bluetooth` in `/home/sat3737/Documents/NACW-LUT-phase8f1-bluetooth`, from `main`
`70de0ef` (`main` has not moved since; nothing to merge). Not pushed; `main` and the other worktrees were not touched. Four
code commits, one per waveform (`dbf8f51` bluetooth_le with the shared row machinery, `e1f7876` ble_beacons_trackers,
`87e85c3` bluetooth_le_data, `10cb7a1` bluetooth_classic), each with its row-independence test, then this report.
Scratch: `/tmp/claude-1072903897/s/319337503655/scratchpad/p8f1/` (written `p8f1/` below). I did the work myself (no
sub-agents).

### Before / after

**Conditions.** GB10, CuPy 14.3, `nvidia-smi` unavailable (other GPU users judged from the process list). "Before" is
`70de0ef`; "after" is `10cb7a1` (the measured code; the report commit changes no code). Counts (copies, launches) come
from CUPTI and do not depend on load; seconds do. Load average: 328 for every "before" run (no other project process), 356-373 for
the "after" runs, with wave 3B's legacy-engine `classify` (CPU) running during the after bench and the live runs,
and phase 8F2's cellular pytest during the after test-case run. Read seconds as +-30 %.

**1. Copies back and launches per device call** (`tools/audit_gpu_stages.py`; device-to-host copies verify / demod,
bytes back per call, kernel launches verify / demod; device seconds per second of signal):

| waveform | set | D2H before | D2H after | kB back before -> after | launches before | launches after | device s / signal s before -> after |
|---|---|---:|---:|---:|---:|---:|---:|
| bluetooth_le | 9 test cases | 18 / 2 | 14 / 1 | 69.9 -> 3.9 | 545 / 45 | 521 / 127 | 0.078 -> 0.078 |
| bluetooth_le | 4 real calls | 18 / 2 | 14 / 1 | 2275 -> 138 | 545 / 45 | 521 / 127 | 0.122 -> 0.094 |
| ble_beacons_trackers | 9 test cases | 20 / 2 | 15 / 1 | 84.5 -> 6.3 | 590 / 45 | 610 / 127 | 0.091 -> 0.079 |
| ble_beacons_trackers | 4 real calls | 20 / 2 | 15 / 1 | 3019 -> 232 | 590 / 45 | 610 / 127 | 0.156 -> 0.095 |
| bluetooth_le_data | 9 test cases | 32 / 0 | 26 / 0 | 519.8 -> 13.5 | 741 / 0 | 1054 / 0 | 0.145 -> 0.084 |
| bluetooth_le_data | 13 real calls | **648** / 0 | **26** / 0 | **23 944 -> 878** | 755 / 0 | 1225 / 0 | 0.149 -> 0.076 |
| bluetooth_classic | 9 test cases | 15 / 2 | 8 / 2 | 0.7 -> 1.0 | 413 / 59 | 481 / 212 | 0.048 -> 0.039 |
| bluetooth_classic | 12 real calls | 15 / 9 | 8 / 2 | 230 -> 23 | 421 / 250 | 487 / 212 | 0.054 -> 0.033 |

Test cases: `synth`, 4 SNRs x 2 seeds + noise per waveform (`p8f1/before/synth.jsonl`, `p8f1/after2/synth.jsonl`).
Real calls: `real` on the 33 Bluetooth calls it selects from the phase 8A recording (`p8a/bench/calls.jsonl`), the
before run from an export of `70de0ef` (`p8f1/before/real.jsonl`, `p8f1/after2/real.jsonl`). The device way here is
one emission per call (`verify()` / `demod()` on CuPy arrays), which is now one row through `verify_rows`. Launches
went up: work that was host Python or host NumPy now runs on the device (the one-hit-per-packet rules, CRCs, FEC 2/3,
the header majority), and a call over B rows costs about the launches of one row.

**2. Rows per stage call in the grouped ladder** (device engine, the stage calls of `tools/bench_ladder.py`
counted by a wrapper of `stage2_verify.base._run_rows`, `p8f1/bench_rows.py`):

| capture | waveform / stage | before: how the pipeline called it | after: rows -> native calls (rows per call) |
|---|---|---|---|
| 2.4 GHz 100 MSps | bluetooth_classic verify | per emission (own `verify()`), 174 calls | 179 rows in 10 `run_rows` -> 179 native calls of 1 row |
| | bluetooth_classic demod | per emission through the default loop | 162 rows -> 38 calls (29 x 5, 2 x 4, 1 x 3, 6 x 1) |
| | bluetooth_le_data verify | per emission (own `verify()`), 70 calls | 54 rows in 4 `run_rows` -> 54 calls of 1 |
| | bluetooth_le_data demod | default loop | 45 rows -> 10 calls (8 x 5, 1 x 4, 1 x 1) |
| | bluetooth_le verify / demod | default loop, 3 rows | 2 native calls of 1 (third row from the cut cache) / 1 call of 2 |
| | ble_beacons_trackers verify / demod | default loop, 3 rows | 3 calls of 1, every signature from the cut shared with bluetooth_le / 1 call of 3 |
| narrow 2.4 GHz | bluetooth_classic verify / demod | per emission, 38 calls | 35 rows -> 35 calls of 1 / 35 calls of 1 |
| | bluetooth_le_data verify / demod | per emission, 18 calls | 8 rows -> 5 calls of 1 / 5 calls of 1 |

Every Bluetooth row now reaches a native batched call. **On these two captures a verify call holds one row**: the
base's byte cap (256 MB / (row length x 8 x `row_bytes_factor`)) allows one 0.5 s or 2 s cut per call at the measured
factors (BR/EDR 6, LE data 10, LE 10). I measured what more rows would buy on real 0.5 s cuts of the 100 MSps capture
(`p8f1/mem/speed.py`): 16 BR/EDR rows in one call 24.8 ms per row against 25.4 ms one by one, 8 LE data rows 110.2
against 110.8, the three LE advertising rows 40.0 against 40.1: **at this length the work is per sample, not per launch,
so batching gains nothing** and I left the cap as it is. On 0.2 s test cases (item 5) a batch of 32 gains 1.1x-1.7x
over one row per call. Demodulator calls do batch on the 100 MSps capture (up to 5 rows). Duplicated cuts (several
tracks on one hop or LE channel) are computed once: rows of one cut in a call share one computation, and results are
kept per cut across calls (`recent.cut_key`).

**3. Ladder seconds on the captures the family appears in** (`tools/bench_ladder.py --engines batch-cupy
batch-cupy-device --slow`: stage 1 batched on CuPy in both; host = stages 2/3 on NumPy arrays, device = the device
engine; grouped ladder in both; `p8f1/before/bench.json`, `p8f1/after2/bench.json`):

| capture | ladder s host before -> after | ladder s device before -> after | whole run s device before -> after | pinned rows host / device | stage fallbacks |
|---|---:|---:|---:|---|---|
| narrow 2.4 GHz (12.5 MSps, 2 s) | 57.4 -> 36.9 | **6.36 -> 3.01** | 20.3 -> 17.2 | ok / ok, before and after | 0 / 0 |
| 2.4 GHz 100 MSps (0.5 s analysed) | 116.3 -> 95.4 | **17.95 -> 8.39** | 40.3 -> 31.8 | ok / ok, before and after | 0 / 0 |

Per waveform and stage, seconds summed over both captures (host / device):

| waveform / stage | host before -> after | device before -> after |
|---|---:|---:|
| bluetooth_le_data verify | 55.3 -> 46.0 | **11.55 -> 3.19** |
| bluetooth_classic verify | 58.7 -> 37.3 | **6.04 -> 2.51** |
| bluetooth_classic demod | 6.85 -> 4.83 | 0.97 -> 0.75 |
| ble_beacons_trackers verify | 3.84 -> 0.32 | 0.42 -> 0.04 |
| bluetooth_le verify | 3.63 -> 3.49 | 0.35 -> 0.30 |
| bluetooth_le_data demod | 0.13 -> 0.04 | 0.18 -> 0.04 |
| bluetooth_le demod | 0.46 -> 0.43 | 0.12 -> 0.04 |
| ble_beacons_trackers demod | 0.42 -> 0.41 | 0.12 -> 0.03 |
| **the family** | **129.4 -> 92.9** | **19.75 -> 6.90 (2.9x)** |

The host column moved too: on the host engine with a GPU present the BR/EDR and LE data integer searches already ran
on the GPU (`window_code.integer_xp`) and now use the cheaper kernels below; host Python per packet was replaced by
vectorised code; the beacon verifier reads bluetooth_le's signature. Host results are unchanged (section 6).

**4. Live, 2.4 GHz at 100 MSps** (`tools/evaluate_live_realtime.py --band ism100 --loops 10 --reference-from
p7s/rt_r2b/realtime.json`, device engine, grouped attempts; `p8f1/live/`; phase 8P's device runs for comparison):

| budget | reference reached (of 100), phase 8P | after | stages 2/3 / stream, 8P | after | work / stream, after | verdict |
|---|---|---|---|---|---|---|
| 0.5 x | 23 | 19 | 0.15 | 0.18 | 0.34 | not real time |
| 1 x | 32, 38, 39 | **44, 44, 38** | 0.25-0.34 | 0.23, 0.26, 0.36 | 0.56-0.74 | not real time |
| 2 x | 65 | 63 | 0.61 | 0.54 | 1.49 | not real time |

At 1x the loop reaches about six more reference channels than in phase 8P (three runs each; the run-to-run spread is
as large as that). It is still far from real time, for the reason 8P gave: stage-1 intake leaves 340-360 entries
unmeasured at the end of every run, and stages 2/3 take a quarter to a third of the stream. The 8P runs were at load
292, mine at 371.

**5. Batched entry points on test cases** (the audit's `batch` with the four `verify_rows` / `demod_rows` registered
at run time, `p8f1/audit_batch_bt.py`; 0.2 s rows at verify_min_snr_db + 3 dB; `p8f1/after2/batch.jsonl`):

| waveform | B | host ms / row | device 1 row | device batch / row | batch vs host | vs device 1 row | rows equal (1 row / batch) |
|---|---:|---:|---:|---:|---:|---:|---|
| bluetooth_le | 8 / 32 | 181 / 193 | 16.6 / 13.8 | 13.7 / 13.0 | 13x / 15x | 1.2x / 1.1x | yes / yes |
| ble_beacons_trackers | 8 / 32 | 227 / 225 | 15.4 / 16.5 | 14.5 / 13.5 | 16x / 17x | 1.1x / 1.2x | yes / yes |
| bluetooth_le_data | 8 / 32 | 232 / 223 | 18.3 / 16.8 | 13.0 / 12.3 | 18x / 18x | 1.4x / 1.4x | yes / yes |
| bluetooth_classic | 8 / 32 | 57 / 60 | 9.9 / 7.8 | 6.0 / 5.4 | 9.5x / 11x | 1.7x / 1.4x | yes / yes |

### 6. The host path did not move, and what the device engine shows against it

**Host results identical to `70de0ef`.** Every code path of the four waveforms was compared field by field between an
export of `70de0ef` and the final tree on the host engine (`p8f1/abtest.py`, `p8f1/ab/`): 526 cases, **0 differences**
in any field a result carries (verified, bound, score, evidence text, measurements, handoff hits, events with their
times, bands, terms and stats, search sizes, demodulator ok / weak / bits / counts / fields / payload / depth / events,
the identity-linked hooks' identities and figures). The cases: every waveform on its own test transmitter at 9 SNRs
(-3 to 20 dB and -40) x 3 seeds and on the other three's frames, and the 406 recorded Bluetooth calls of the two
2.4 GHz captures in `p8a/bench/calls.jsonl` (each through `verify()` / `demod()` on its recording). One
representation change: `bluetooth_le_data`'s `search["sizes"]` no longer lists the zero-sized groups of AAs whose
header was never read; every reader sums C(n, k) over n >= k >= 2 (`_log10_sum_comb`), so no number changes (the
comparison drops zeros from that list). The end-to-end suites below are the check on the pinned rows.

**Device engine against host** (same cases, `p8f1/abdev.py`; plus the audit's real replays and a tolerance grid):

| set | cases | structural differences | max abs dlog10 Pfa | printed measurements that moved |
|---|---:|---:|---:|---|
| A/B cases above (one row per call through `verify_rows`) | 526 | 0 | 0 | rounded Hz: `deviation_hz` / `carrier_offset_hz` by 1 Hz in 44 cases; event bands by <= 11 Hz |
| real calls (audit `real`) | 33 | 0 | 0 | BR/EDR `carrier_offset_hz` -220 -> -221 Hz on one call (the one phase 8A reported) |
| threshold grid (audit `synth --results-only`, 10 SNRs from verify_min_snr_db - 5 to + 1, 4 seeds; seeds split levels at 3 or 4 SNRs per waveform) | 160 | 0 | 0 | - |
| batched rows against one row and the host (item 5) | 80 rows | 0 | 0 | - |

The 1 Hz moves are float32 reductions (burst medians, deviation means) summed in another order on the device; they
are measurements, not counted in any bound, and within the device rule's measured-number tolerance where they reach
text. No level, label, event count, decode count or integrity bit differed anywhere.

### 7. Each waveform

**bluetooth_le** (`nacw/core/ble/adv_phy.py`, `stage2_verify/.../bluetooth_le.py`, `stage3_demod/.../bluetooth_le.py`).
- *Rows*: one band cut per (emission, advertising channel); a call's rows are grouped by valid length and each group is
  one batch. `front_end_rows` (resampling, filters, hysteresis bursts, centroid, burst medians over (B, N): three
  transfers per batch), `search_rows` (both preambles as one bank at every phase in one integer-exact correlation;
  one hit-table transfer; one-hit-per-packet rules vectorised by `rows.chain_heads`; one deviation transfer),
  `signatures` (per StageRow, kept per cut in `adv_phy.SIGNATURES`), `pdu_rows` (every row's alignments gathered on
  the device, one ragged CRC-24 through `gf2.crc_ok_ragged`, one transfer of pass flags and PDU bytes).
- *Removed from the host*: the (3 x hits, 2080) gather to host (2.2 MB per real demod call -> 94 kB), the CRC per PDU,
  the Python grouping of `find_sync` and the O(n^2) cross-pattern dedupe.
- *Row independence*: `tests/test_row_independence.py::test_bluetooth_rows_equal_rows_alone[*-bluetooth_le]` (NumPy
  and CuPy: rows of two lengths and one cut twice, verify and demod, against each row alone); the vectorised hit rule
  against the original loop on dense two-preamble trains (`tests/test_wf_bluetooth_le.py`).

**ble_beacons_trackers** (its stage files). It no longer repeats bluetooth_le's front end and search: both read the
cut's signature from `adv_phy.signatures`, whichever runs first computing it (device verify 0.42 -> 0.04 s, host
3.84 -> 0.32 s on the two captures). The format markers of every verified row come from one `pdu_rows` call without
the CRC (the AD structures parsed on the host, protocol parsing as the audit's 4.9 keeps it); the demodulator reads
through the same `pdu_rows`. Row independence: the same test, `[*-ble_beacons_trackers]`.

**bluetooth_le_data** (`nacw/core/ble/le_phy.py`, its stage files).
- *Rows*: one cut per (emission, 2 MHz LE channel), both rates per batch. `le_front_end_rows`; `le_packets_rows` on the
  device from the preamble search to the CRCInit: the preamble test by a sliding sum (min(S, n - S) <= errors, equal to
  the 16-bit words' popcount, tested), matches inside a burst of their own row (`BurstTable`), the preamble + AA pass
  in one gather, the merge of one packet's matches (`chain_heads`), the AAs seen twice per row selected on the device,
  the packet bodies in one kernel pass, the CRCInit by the register walk of `crc_init_from_bitwise` in one kernel (one
  thread per packet; tested against `crc_init_from`), one transfer of per-packet numbers and PDU bytes.
- *Removed from the host*: the per-packet device read in a host loop (`le_phy.py:230`: 36 570 copies over the 13 real
  calls; now 26 copies per call), the pass-1 transfer of every preamble-like match (24 MB per real call), the Python
  CRCInit per packet. The verifier's own `verify()` (a band cache) is gone: results are kept per cut, so the base
  carrier loop and the grouped ladder's rows reach `verify_rows`. Host-side packet and event objects are built from
  lists (no NumPy scalar indexing, burst lookups at once), and only for packets whose header was read
  (`Packets.n_candidates` keeps the count the measurements and `n_tried` report).
- *Cost per real 0.5 s cut* (100 MSps capture, 2440 MHz, both rates, one row, device): 173 ms before the kernels, 96
  ms after (`p8f1/mem/prof.py`, timing wrappers included). What remains: the shared front ends (`find_segments`,
  filters, resampling: about 28 ms) and the host objects of thousands of packets on Wi-Fi-heavy channels (17 130
  selected packets at 2M on that channel).
- *Row independence*: `[*-bluetooth_le_data]`; equality tests of the preamble sum, the CRCInit kernel and the body kernel.

**bluetooth_classic** (`nacw/stage2_verify/.../bluetooth_classic.py`, `stage3_demod/.../bluetooth_classic.py`,
`nacw/core/fec/window_code.py`).
- *Verifier rows*: `front_end_rows`; `search_rows`: the 40-bit syndromes from sliding bytes and one table kernel
  (`window_code.syndromes_from_bits`, no 64-bit word arrays; equal to `window_syndromes(sliding_words)`, tested),
  the hits inside a burst of their own row, the bits around every hit in one gather with corrected word, LAP,
  preamble / trailer errors, header region and triple disagreements, burst end, deviation and margin computed there,
  one transfer; one hit per packet and LAP by `dedupe_hits` (groups by `chain_heads`; the single-row walk only for a
  (row, LAP) whose kept hit moves its group on; equal to the loop on dense random tables, tested). Results kept per
  cut (its own `verify()` is gone). Per real 0.5 s cut: 22.5 -> 12.4 ms on the device.
- *Demodulator rows*: `decode_classic_rows`: the EDR envelope statistics of every header packet of every row in one
  gather per row and one transfer (was a gather and a read per LAP: 70 of the 12 real calls' reads), the payloads of
  every agreeing packet under both CLK6 hypotheses in one device batch (`payload_checks`: FEC 2/3 by syndrome over
  every 15-bit block, payload header and length, CRC-16 with each hypothesis' UAP through `gf2.crc_ragged` plus the
  UAP's zero-input response; equal to `_payload` item by item on both backends, tested with payloads made to pass),
  the header majority of every packet at once. Python FEC 2/3 and CRC-16 per packet are gone from the hot path
  (`_payload` stays as the single-packet reference).
- *Row independence*: `[*-bluetooth_classic]`; `test_neighbouring_tracks_share_the_band_search` now counts rows
  searched (`search_rows` too) and still finds one search for two tracks on one channel.
- *Determinism note (phase 8A)*: the dedupe still breaks ties by the float32 margin of the weakest sync bit; host and
  device compute those margins from soft values that differ in rounding. No difference was observed.

**Shared by the family** (`nacw/core/ble/rows.py`, new; `nacw/core/dsp/recent.py`): `BurstTable`, `chain_heads`,
`by_length` / `stack_rows`, `RowsThroughBatch` (the per-row call of the host engine and of the base carrier loop goes
through `verify_rows` with one row, guarded as `verify_iq`, so every path shares the cut caches), `cut_key` /
`copy_result`. The identity-linked hooks (`confirmed_identities`, `check_linked`, `bound_linked`) keep their
signatures and their results (compared in the A/B).

### 8. Suites

All on the final tree `10cb7a1` (`main` `70de0ef` contains nothing newer: no merge was needed), every pinned file as
`main` has it; logs in `p8f1/final/`. The long CPU suites ran three at a time while the GPU suites ran one after another.

| suite | engine(s) | result |
|---|---|---|
| fast suite, `python -m pytest -q` | GPU on | **2018 passed**, 1 xfailed (NB-IoT's strict row-dependence test, not this family's), 0 failed (10 min 40 s) |
| fast suite, `NACW_TEST_GPU=0 NACW_BACKEND=numpy` | NumPy | **1838 passed**, 180 skipped, 1 xfailed (10 min 18 s) |
| real captures, `NACW_SLOW_REAL=1`, legacy + batch-numpy + the data-root test | host | **19 passed** (52 min): every pinned row, box summary and decode text exact |
| real captures, `NACW_SLOW_REAL=1`, batch-cupy + batch-cupy-device | host, device | **18 passed** (10 min): host exact; device under the device rule with **0 stage fallbacks** |
| synthetic (189 captures), legacy + batch-numpy | host | **2 passed** (55 min) |
| synthetic, batch-cupy + batch-cupy-device | host, device | **2 passed** (11 min), 0 stage fallbacks |
| negative sets + box-level negatives, `-m "slow or not slow"`, NumPy | host | **1605 passed, 1 skipped** (35 min; as phase 8P) |
| row independence (slow included, both backends), live replays (FM OTA, sweep FM), both ladders on three captures, bluetooth_le's 1 dB curve | both | **44 passed, 10 xfailed** (the five entry points handed to F2 / F3 / F4, two backends each) (13 min) |

Stage fallbacks on the device engine: 0 in every run (end-to-end tests, both benches, the live runs). No baseline was
re-pinned.

### 9. Files touched outside the family's files

- `nacw/stage2_verify/base.py`: `Verifier.verify` calls `self.row_result(iq, fs, StageRow(em, fc, ts, len(iq), cand))`
  instead of `self.verify_iq(iq, fs, fc)` inside its own try (the same call and the same exception handling, the
  default `row_result` being verify_iq on the row): a waveform that keeps results per cut sees the base loop's rows
  with their emission. One call; no other waveform overrides `row_result`.
- `tests/test_stage_rows.py`: the native declarations (the four Bluetooth waveforms added; other families' natives
  allowed, so the cellular package's additions do not collide); the per-row default checked on `dect` instead of
  `bluetooth_le` (now native).
- `tests/test_row_independence.py`: the Bluetooth block appended.
- Family files: `nacw/core/ble/rows.py` (new), `adv_phy.py`, `le_phy.py`, `nacw/core/dsp/recent.py`,
  `nacw/core/fec/window_code.py`, the eight stage files, `tests/test_wf_bluetooth_le.py`, `test_wf_bluetooth_le_data.py`,
  `test_wf_bluetooth_classic.py`. Not changed: the synth files, `adv_data.py`, `families.py`, the pipeline.
- Tools: none. The measurements used scratch wrappers (`p8f1/bench_rows.py` counts rows per stage call around
  `bench_ladder`; `p8f1/audit_batch_bt.py` registers the four Bluetooth entry points with the audit's `batch` at run
  time), so `tools/` is unchanged.

### 10. Not finished, and what to know

- **Verify calls hold one row on these captures**, because of the base's byte cap, and I measured that more rows would
  not help at 0.5 s (above). Rows batch on short cuts (live windows, test cases: 1.1x-1.7x) and in the demodulators.
- **Launches per call rose** (521-1225 per verify call); the device work that replaced host Python costs launches. Each
  costs host time at load; a call over many rows pays them once.
- **What is left of the device time is mostly not the family's code**: the shared front ends (`bursts.find_segments`,
  `hysteresis.find_segments_hysteresis` (only the LE receiver uses it), `filters.lowpass`, `sync.center`,
  `resample_to`) take about 70-77 % of a bluetooth_le or BR/EDR row; LE data also spends 20-40 ms per call on the host
  building thousands of packet and event objects on Wi-Fi-heavy channels.
- **Live 2.4 GHz is not real time**: stage-1 intake is the limit (340-360 entries unmeasured at the end).
- **Memory held by the cut caches**: `adv_phy.SIGNATURES` (4 cuts with their front ends), BR/EDR `_RECENT` (4; was 2),
  LE data `_RECENT` (4, without the complex baseband). On the narrow capture a BR/EDR entry is about 100 MB.
- **`search["sizes"]` of bluetooth_le_data** omits the zero-sized groups (above); in-process only.
- **Not run**: quiet-machine timings; the sweep looks; the full live table of the other bands (only 2.4 GHz, the band
  the brief names).
- **No stage figure** was regenerated: no label, level or box on any capture changed (pinned rows reproduced).
