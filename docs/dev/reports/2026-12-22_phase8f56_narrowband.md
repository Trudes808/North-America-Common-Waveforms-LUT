## Phase 8F5/6 report: the narrowband waveforms on GPU pathways (p25_phase1, dmr, pocsag, flex, dect, itron_ert, uat_978, mode_s_adsb_1090, ieee802154_oqpsk, lora_us915)

**Where the work is.** Branch `phase8f56-narrowband` in `/home/sat3737/Documents/NACW-LUT-phase8f56-narrowband`, from `main`
`a1c7d07`; `main` had not moved when the end suites started, so there was nothing to merge. Not pushed; `main` and the other
worktrees were not touched. I did the work myself (no sub-agents). Scratch:
`/tmp/claude-1072903897/s/319337503655/scratchpad/p8f56/` (written `p8f56/`). "Before" is `a1c7d07` exported to
`p8f56/before_tree`. No pinned file changed and nothing was re-pinned.

### Before / after

All ten waveforms are native in both stages. A call over 32 rows costs 4 to 20 reads in all, where it cost 320 to 2 948.

**1. Rows per call** (the audit's `batch` with the ten `verify_rows` / `demod_rows` registered at run time; test transmitters at
verify_min_snr_db + 3 dB, 32 rows of one length; `p8f56/runs/m2/batch_{before,after}.jsonl`). Device ms per row; "alone" is one
row per call on the device; reads and launches are of the whole 32-row verify call, from CUPTI.

| waveform | host ms / row | alone, before -> after | 32 rows, before -> after | gain at 32 | reads per call | launches per call | demod ms / row, before -> after |
|---|---:|---|---|---:|---|---|---|
| p25_phase1 | 3.1 | 4.42 -> 1.61 | 4.36 -> **0.26** | 17x | 640 -> 8 | 14 208 -> 80 | 5.21 -> 0.67 |
| dmr | 3.5 | 4.13 -> 1.49 | 4.05 -> **0.25** | 16x | 752 -> 8 | 12 872 -> 85 | 0.92 -> 0.52 |
| pocsag | 4.7 | 5.34 -> 1.38 | 5.22 -> **0.33** | 16x | 487 -> 10 | 19 672 -> 478 | 3.24 -> 0.18 |
| flex | 5.0 | 4.30 -> 1.31 | 4.20 -> **0.32** | 13x | 480 -> 9 | 15 433 -> 726 | 1.03 -> 0.22 |
| dect | 12.5 | 4.82 -> 1.42 | 4.43 -> **0.30** | 15x | 512 -> 8 | 16 608 -> 415 | 0.45 -> 0.09 |
| itron_ert | 8.0 | 6.34 -> 2.53 | 6.05 -> **0.76** | 7.9x | 891 -> 20 | 17 147 -> 577 | 0.71 -> 0.24 |
| uat_978 | 28.7 | 7.92 -> 2.10 | 7.90 -> **0.57** | 14x | 398 -> 9 | 19 076 -> 405 | 1.49 -> 0.71 |
| mode_s_adsb_1090 | 21.4 | 3.68 -> 2.05 | 2.97 -> **1.12** | 2.7x | 320 -> 4 | 4 352 -> 406 | 0.90 -> 0.26 |
| ieee802154_oqpsk | 16.4 | 3.98 -> 1.55 | 3.88 -> **0.93** | 4.2x | 384 -> 7 | 11 008 -> 387 | 0.78 -> 0.13 |
| lora_us915 | 88 | 55.9 -> 11.4 | 65.9 -> **3.83** | 17x | 2 948 -> 6 | 113 116 -> 2 931 | 36.2 -> 3.54 |

- Mode S and 802.15.4 gain least from more rows: their work is per sample (a Mode S row here is 960 000 samples).
- The demodulator column includes rows that did not verify; for those stage 3 searches again itself, which the pipeline never
  asks for. It is timed once per batch, not as a median.
- In the 8-row UAT case the demodulator took 20 ms per row, once: the first use of the Reed-Solomon kernel in that process.

**2. One emission per call** (audit `synth`, 9 cases per waveform: verify_min_snr_db -6 / -3 / 0 and 20 dB x 2 seeds, plus noise;
means, verify / demod; `p8f56/runs/m2/synth_{before,after}.jsonl`):

| waveform | copies back v / d | launches v / d | kB back v + d | device ms per call |
|---|---|---|---|---|
| p25_phase1 | 19 / 2 -> 8 / 1 | 443 / 6 -> 67 / 1 | 27.5 -> 26.0 | 9.9 -> 3.3 |
| dmr | 22 / 1 -> 7 / 1 | 402 / 0 -> 65 / 1 | 78.5 -> 10.7 | 5.7 -> 2.9 |
| pocsag | 17 / 1 -> 9 / 1 | 598 / 38 -> 66 / 1 | 112.7 -> 25.5 | 6.9 -> 2.6 |
| flex | 15 / 3 -> 8 / 2 | 474 / 68 -> 58 / 4 | 98.1 -> 19.5 | 6.1 -> 2.9 |
| dect | 15 / 2 -> 8 / 1 | 520 / 25 -> 68 / 1 | 0.8 -> **8.3** | 6.0 -> 2.3 |
| itron_ert | 26 / 3 -> 8 / 0 | 495 / 10 -> 86 / 0 | 8.4 -> 8.3 | 5.6 -> 3.2 |
| uat_978 | 12 / 1 -> 8 / 1 | 593 / 13 -> 44 / 48 | 304.1 -> 17.6 | 9.8 -> 3.6 |
| mode_s_adsb_1090 | 9 / 1 -> 4 / 0 | 131 / 22 -> 34 / 0 | 146.3 -> 1.1 | 3.5 -> 2.7 |
| ieee802154_oqpsk | 12 / 1 -> 7 / 1 | 335 / 13 -> 41 / 4 | 117.1 -> 36.5 | 5.4 -> 2.8 |
| lora_us915 | 101 / 1 -> 6 / 1 | 3 750 / 731 -> 920 / 564 | 4.2 -> 4.8 | 98 -> 20 |

DECT reads back more bytes than before: the PSD of the carrier centring (4 kB per row) now goes to the host, by choice (below).

**3. A band of many narrow channels** (`p8f56/scripts/many_channels.py`: one synthetic 2.4 MSps, 1 s recording with 48 channels
25 kHz apart, every emission its own length, stages 2 / 3 of all 48 through `grouped.run_stages_many`, cuts included; median of the
three calls after the first; `p8f56/runs/m3/many_*.json`). The captures hold no such band for file mode, so this is the closest
stand-in for the use the brief names.

| band | host engine | device before | device after | rows per call after (before: 1) | verified / confirmed |
|---|---:|---:|---:|---|---|
| 32 P25 + 16 DMR | 418 / 376 ms | 397 ms | **59 ms** (6.7x) | P25 32 / 32, DMR 16 / 12 (verify / demod), one call each | 44 / 44 in every run |
| 24 POCSAG + 24 FLEX | 515 / 475 ms | 305 ms | **43 ms** (7.1x) | POCSAG 24 / 13, FLEX 24 / 22, one call each | 35 / 33 in every run |

**4. Grouped ladder on the captures the waveforms appear in** (`tools/bench_ladder.py` with the counting wrapper
`p8f56/scripts/bench_rows.py`, stage 1 on CuPy in both columns; `p8f56/runs/m2/bench_*.json`):

| capture | ladder s host, before / after | ladder s device, before -> after | pinned rows | stage fallbacks | this package's stages, device s | rows -> native calls (before: one row per call) |
|---|---|---|---|---|---|---|
| ISM 900 | 43.5 / 29.8 | **6.50 -> 1.17** | ok in all 4 | 0 | LoRa 6.15 -> 1.02; ERT 0.337 -> 0.145 | ERT 33 -> 3 (11 per call); LoRa 20 -> 20 (byte cap) |
| ADS-B / DME | 0.67 / 0.59 | 0.05 -> 0.01 | ok in all 4 | 0 | Mode S 0.048 -> 0.009 | 1 row (four tracks share one fixed-channel result) |
| narrow 2.4 GHz | 39.9 / 37.7 | 3.22 -> 2.69 | ok in all 4 | 0 | 802.15.4 0.375 -> 0.085 | 3 rows, one at a time (2 s cuts) |
| 2.4 GHz 100 MSps | 102 / 98 | 8.65 -> 7.96 | ok in all 4 | 0 | 802.15.4 0.444 -> 0.098 | 15 -> 9 (1.7 per call) |

LoRa stays at one row per call on 1 s cuts, and more rows would not help: 40.5 ms per row at 1, 2, 4 and 8 rows
(`p8f56/dev/lora_long.py`), because at that length the work is per sample. Its host column also fell (40.2 -> 25.9 s), but the
host arithmetic did not change; I read that as CPU load.

Sweep looks (no pinned rows; host and device rows agree under the device rule in both trees, `p8f56/runs/m3/sweep_*.json`): UHF 450
0.059 -> 0.033 s, paging 929 0.044 -> 0.012 s of device ladder. LMR 800 in file mode asks for none of the ten: its channels sit in
one merged box that stage 1 gives to LTE and NR.

**5. Live, `lmr800`** (`tools/evaluate_live_realtime.py --band lmr800 --budgets 0.5 1 2 --loops 10`, device engine, two before / after
pairs, `p8f56/runs/m3/live*`). Stage calls of P25 and DMR together, counted at `run_rows`:

| budget | before: rows, seconds, ms per row | after: rows, seconds, ms per row | rows per call, mean (largest), after |
|---|---|---|---|
| 0.5x (pairs 1, 2) | 47, 0.185, 3.9; 33, 0.141, 4.3 | 7, 0.005, 0.8; 25, 0.028, 1.1 | 3.5 (4); 3.6 (6) |
| 1x (pairs 1, 2) | 94, 0.367, 3.9; 32, 0.170, 5.3 | 54, 0.047, **0.9**; 33, 0.023, **0.7** | 3.4 (7); 3.3 (7) |
| 2x (pairs 1, 2) | 86, 0.339, 3.9; 103, 0.545, 5.3 | 109, 0.080, **0.7**; 90, 0.064, **0.7** | 3.5 (12); 2.9 (10) |

Groups in live mode are what one step's budget lets through, 3 to 4 rows on average and at most 12. Stages 2 / 3 were already 3 to 9 %
of the stream on this band, so the verdict does not turn on this package; I leave it to phase 9L. For the record: 1x real time with
13/13 channels in both runs after (by 6.9 and 6.7 s) and in one of two before; 2x real time in all four; 0.5x not real time in any
(4/13 and 0/13 before, 0/13 and 0/13 after).

**Conditions.** GB10, CuPy 14, load average 560 to 618 throughout (other agents' and my own CPU suites). Counts do not depend on
load; read seconds as +-30 %. Before each run my script waited until no other agent's GPU job showed in the process list. Three
exceptions:
- Another agent's GPU pytest started during the last part of the "after" `batch` run and of the "after" replay of real calls.
- Their synthetic suite (`-k "device or legacy"`) was running during the "after" bench and all of items 3 and 5. By its start time it was in its
  legacy (CPU) half, but I did not verify that.
- **I overlapped the Wi-Fi package's timed runs.** My first attempt at the timed runs (06:08 to about 06:10) ran beside its
  `live_after_v3` and possibly the start of `live_before_v3`; I stopped it when I saw that and discarded my numbers. Earlier, my
  short development runs on the GPU (tests, single-waveform timings) ran beside its `real_*_v3`, `synth_*_v3` and `bench_*_v3`
  (05:51 to 06:07). If those Wi-Fi numbers are quoted anywhere, they should be repeated.

### What the batched stages take as rows, and what left the host

**The shared front end came first** (`nacw/core/dsp/fsk_rows.py`, new; device only). It does what `fsk.fsk_front_end`,
`fsk.phases_soft`, `fsk.find_sync` and `paging_fe` do for one record, for rows of *different lengths* in one pass. The
single-row functions stay as they were: they are the host path. A front end is about 30 kernel launches and 4 or 5 reads
whatever the number of rows (single-row, on the device: about 410 launches and 10 reads). How:
- *Filters and the resampler are direct sums in one kernel* (`fir_rows`), not overlap-add FFTs. A row's samples then depend
  only on the row, bit for bit, however far it is padded (tested), and one launch replaces 15 to 20.
- *Small arithmetic moved to the host on purpose.* The threshold, percentile interpolation, gap bridging and the PSD centroid
  are a few numbers per row; each costs one small read, where the device version is ten to thirty launches.
- *Sync search on packed bits* (`match_many`): 32 decisions per word, XOR and popcount against the whole pattern bank, one hit
  table per call. The error counts equal `correlate.hard_pattern_search`'s, window for window (tested).
- *Percentiles* (`segment_quantiles`): short segments share one sort of 64-bit keys; segments of 50 000 samples or more are
  sorted one at a time on 32-bit keys. Measured here on 32 segments of 960 000: 3.7 ms against 21.5; of 24 000: 1.0
  against 0.33. This is why launches per batch call rise with the rows for the wide waveforms in the table.
- *FFT batches are rounded up* to a few sizes, so cuFFT plans are reused.
- Rows shorter than a quarter of the longest go in a pass of their own (`buckets`), so padding cannot dominate.

**The contract.** Two small mixins in the same file: `DeviceRows` (verifiers) and `DeviceDemodRows` (demodulators). On NumPy
`verify_rows` is the loop over `verify_iq`, the reference. On the device `verify_iq` of one array is the one-row call of
the same batched code, so a single emission also gets the short path. Stage 3 reads what it needs of every row from the
verifier's batch in one transfer. None of the ten had its own `verify()`, so all are on the base carrier loop.

| waveform | a row | what left the host or the per-hit loop | stage 3 |
|---|---|---|---|
| p25_phase1 | one channel cut | slicer statistics, hit table and deviation gather: one read each for all rows | NIDs and trellis blocks of all rows decoded together in NumPy (equal to the scalar decoders, tested): 5.2 -> 0.7 ms per row |
| dmr | one channel cut | a percentile and read per burst; the whole (10, n) soft array copied to the host | 144 symbols per burst; `bptc_decode` returns at once when every check holds (same result) |
| pocsag | one channel cut, the three rates in one table | `soft_at`'s 70 kB per hit and rate, now 2.4 kB | codewords checked by table (`bch3121_check_batch`, equal) |
| flex | one channel cut | `phases_soft` again per hit; symbol means at 49 offsets to the host | timing energy and symbol means of all frames in two reads |
| dect | one carrier cut | per-pattern searches, per-hit gathers | the 64 A-field bits per hit |
| itron_ert | one cut; its 60 ms pieces join those of the other rows | the slice, sum and read per hit; bits and masks as separate copies | nothing to read: bits and carriers came with the search |
| uat_978 | the 978 MHz cut | `_rate_fit` (161 rates per hit, now one kernel); the (3 x hits, 4416) float gather, now packed bytes | every Reed-Solomon hypothesis of a call through `RsBatch(fused=True)` (equal to `uat_fec`, tested) |
| mode_s_adsb_1090 | the 1090 MHz cut | candidate arrays and about 960 samples per message | parity of all messages as one GF(2) product |
| ieee802154_oqpsk | one channel cut | the FFT search of 319 chips, now 10 words per window; (hits, 8192) chips | symbol decisions and FCS in two kernels |
| lora_us915 | one cut | about 100 reads per call: every hypothesis' runs are now found in one pass, the frame syncs fetched together (6 reads) | framed packets in one read; the 26 x 2^SF hypotheses of unframed ones in one bit-parallel kernel |

LoRa needed one row-independence repair. Its batch padded rows to the longest before a Fourier resampling, which is periodic in
the length it is given: a padded row's log10 Pfa moved in the sixth digit (-4460.197 to -4460.181). Each row is now
resampled over its own length (`css.to_chip_rate_rows`) and equals the row alone.

### Row independence

`tests/test_narrowband_rows.py` (new, 55 tests), for each of the ten waveforms, NumPy and CuPy:
- `verify_rows` then `demod_rows` over nine rows of four lengths (signal, near-threshold signal, noise, and one cut twice) equal
  `verify_iq` / `demod_iq` on each row alone: verified, events with their stats, search sizes, measurements, evidence text, demodulator
  counts, fields and events exactly or to 1e-6 relative; log10 Pfa and bits to 1e-6 relative.
- The device's rows against the host's on 13 rows: levels, counts, event stats and bits equal, log10 Pfa within 0.1.
- Silence, a constant tone, a 300-sample cut and noise in one call: judged as on the host, no fallback.
- The parts: front ends, sync search, NID and trellis batches, BCH and BPTC shortcuts, UAT's Reed-Solomon hypotheses and LoRa's
  hypothesis search, each against the scalar or host code.

`tests/test_grouped_ladder.py` now also runs `run_stages_many` against `run_stages` per emission on the device engine for the ten.
`tests/test_stage_rows.py` lists them as native, and its test of the per-row default now uses a small test-only verifier, as the
brief asked. No strict expected failure was open for this family.

### Host path, and the device against it

**The host path did not move.** Every field verify and demod return was dumped on the exported `main` and on this branch (host
engine, NumPy; ten waveforms x 3 seeds x 6 SNRs from -2 to 25 dB and noise, 210 cases): **0 differences** (`p8f56/runs/dump_{before,final}.json`).
It was taken again on the final code, with the same result.

One host result changes on purpose. A LoRa cut too short for every bandwidth and spreading factor raised `KeyError: 'f_off'`, which
the guard counted and turned into an "error" result; it now returns "no dechirped symbol run". Neither verifies. No pinned row
is affected.

**Device against host, no case beyond the rule:**

| set | cases | level, count or event differences | max abs dlog10 Pfa |
|---|---:|---:|---:|
| around each threshold (verify_min_snr_db -8 .. +3 dB, 10 SNRs x 6 seeds) | 600 | 0 | 6.6e-4 (LoRa), 0 for the other nine |
| audit `synth` cases | 90 | 0 | 5.6e-4 (LoRa), 0 for the others |
| recorded real calls | 34 | 0 | 0 |

LoRa's joint bits include a run term of thousands of bits and differ from the host's in the seventh significant digit, as
before this package. Two near-ties the audit names remain possible (ERT's best clock offset, FLEX's block timing); none was seen.
Above 20 000 Mode S preamble candidates the device keeps the strongest with a stable sort and the host with NumPy's default sort, so
ties at the cut could differ; no capture reaches that number, and changing the host sort would touch the reference.

### What real signal the evidence rests on

| waveform | real signal behind it |
|---|---|
| p25_phase1 | confirmed on the UHF 450 sweep look; the 12 P25 reference channels of live LMR 800, all reached at 1x and 2x |
| dmr | confirmed on the UHF 450 sweep look; the one DMR reference channel of live LMR 800, reached at 1x and 2x |
| flex | two channels confirmed on the paging 929 sweep look |
| lora_us915 | one packet confirmed on the ISM 900 stress capture |
| pocsag | none: two real paging cuts searched, not verified. Positives are the test transmitter's |
| itron_ert | none: 33 real ISM 900 cuts searched, none verifies |
| ieee802154_oqpsk | none: 18 real 2.4 GHz cuts searched, none verifies |
| mode_s_adsb_1090 | none: one real 1090 MHz cut searched, none verifies |
| dect, uat_978 | no real cut at all: test transmitters only |

### Suites

Logs in `p8f56/final/`; every pinned file as `main` has it.

@@SUITES@@

### Files touched outside the ten waveforms' stage files

- `nacw/core/dsp/fsk_rows.py` (new). It imports `BurstTable` from `nacw/core/ble/rows.py`, which I did not edit.
- `nacw/core/dsp/fsk.py`, `paging_fe.py`: the hit-merging tails of `find_sync` and `find_sync_bank` became functions of their own
  (`merge_hits`, `merge_bank_hits`), same code, so both paths use one rule.
- `nacw/core/dsp/css.py` (LoRa is its only user): fused device kernels, `to_chip_rate_rows`. It raises CuPy's FFT plan cache to 256 when it is
  smaller, as stage 1 already does: a LoRa search uses about 60 plans, and with the default 16 each call spent most of its time
  making them again.
- `nacw/core/fec/p25_fec.py`, `bch.py`: batch decoders beside the scalar ones. `bptc.py`: `bptc_decode` returns early on a clean word.
- Tests: `test_narrowband_rows.py` (new), `test_stage_rows.py`, `test_grouped_ladder.py`.
- Not changed: the DSSS file, the pipeline, the stage base classes, the tools, `golay.py`, `uat_fec.py`, `crc.py`, `rs_batch.py`, the
  synth files.

### Not finished, and what to know

- **Stage 3's protocol decoding stays on the host**: P25 Reed-Solomon and Hamming words, DMR Golay and Hamming, field parsing. It is
  now most of a P25 or DMR row's cost (0.5 to 0.7 ms against 0.26 for verify).
- **LoRa on 1 s cuts is GPU-bound at 40 ms per row**: 26 hypotheses x 8 grid offsets of the whole cut. A coarser first pass would cut
  it, but that changes the search, so I did not try it.
- **Launches per batch call rise with the rows** for rows of 50 000 samples or more (one sort each); the time still falls.
- **Memory**: a call holds 3 to 10 bytes per byte of its rows (`row_bytes_factor` set from measured pool peaks). A verify result keeps its whole
  batch alive until the ladder drops the handoff.
- **First use of each kernel** in a process costs its load or compilation. `LiveClassifier.warm_up` covers stage 1 only.
- **Not run**: quiet-machine timings, live bands other than `lmr800`, the VHF and weather-radio sweep looks.
- **Stage figures** were not regenerated: no label, level or box changed on any capture.

