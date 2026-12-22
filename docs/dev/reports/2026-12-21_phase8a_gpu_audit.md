## Phase 8A report: GPU readiness of stages 2 and 3, measured per waveform

**Where the work is.** Branch `phase8a-gpu-audit` in `/home/sat3737/Documents/NACW-LUT-phase8a-gpu-audit`, from `main`
`ed2c20c`. Not pushed; `main` and the other worktrees were not touched. No waveform, base-class or pipeline file was
changed: the branch adds `tools/audit_gpu_stages.py`, `tests/test_audit_gpu_stages.py` and this report. Every
measurement file named below is under `/tmp/claude-1072903897/s/319337503655/scratchpad/p8a/` (written `p8a/` here).
The registry on `main` holds **31** waveform ids (the brief says 32); all 31 were measured.

### The three numbers

1. **Share of today's stage-2/3 time in waveforms that already stay on the device: 0 %.** Handed device arrays, all 31
   waveforms run (no exception, on test cases, real emissions and the whole pipeline), but every one of them reads
   back from the device during a call: 10 to 199 device-to-host copies per verify call and 0 to 1 626 per demodulator
   call on a 20 dB test case (CUPTI counts, validated against Nsight Systems). Only **4.6 %** of today's stage-2/3
   seconds on the nine stress captures (11.0 of 238.7 s: FM, EAS, Itron ERT, HT) is in waveforms whose device path reads
   back nothing but control scalars and small arrays (64 kB or less per call). Even so, **handing today's code
   device arrays as it stands already cuts the stress captures' stage-2/3 time from 239.3 s to 61.4 s (3.9x)**, with
   every pinned label, level, bound and count reproduced (one printed measurement differs, section 3).
2. **Speed-up where a batched device path exists: 2.9x to 21x per emission against today's host path, at 32 rows**
   (ATSC front end and search 21x, Wi-Fi OFDM front end 11.8x, NR SSB search 8.5x, NOAA 8.3x, SAME 6.1x, HD Radio 4.5x,
   the LTE uplink helper 2.9x), and 1.1x to 68x against the same entry point called with one device row at a time. A
   call over 32 rows costs about as many kernel launches as a call over one (ATSC 1 576 against 1 575, SAME 581 against
   565, Wi-Fi 1 801 against 1 359), which is the whole mechanism. **But four of the seven batched entry points are not
   row-invariant**: a row's result changes with the rows it is batched with (HD Radio, NR, the LTE uplink helper, and
   SAME by 1e-3), up to a lost detection. That is a defect to fix before batching, not a tolerance.
3. **Tolerance the data supports, for the one-row device path:** labels, levels, event counts, decode counts and
   integrity bits equal everywhere I looked: 2 367 test cases (1 778 of them on a grid around each verifier's
   threshold, 22 of the 31 waveforms with seeds that land on both sides of it), 98 replayed real emissions, and every
   row of nine stress captures and five sweep looks through the whole pipeline. **|delta log10 Pfa| is at most 0.0021**
   (NR SSB search on a test case; 1.2e-5 on real emissions), so the agreed 0.1 holds with a margin of about 50. I saw
   **no threshold flip at all**. What did move: printed measurements (ATSC pilot SNR by up to 0.19 dB, because SciPy and
   CuPy choose different FFT lengths; a Bluetooth and a UAT carrier offset by about 1 Hz; 802.11b chip-rate ppm), so the
   text columns need stage 1's measured-number rule. The batched paths are another matter (number 2).

### Summary table

Columns: *device arrays today* is what happens when the code is handed CuPy arrays without changes (all 31 run; "bulk"
= more than 64 kB copied back per call). *D2H / launches* are per call on the waveform's 20 dB test case (verify |
demod; `p8a/synth_split.jsonl`). *Stress s* is today's seconds on the nine stress captures, host arrays → device
arrays without other changes (`p8a/bench/bench.jsonl`); *live s* is today's seconds in four live replays with the
backlog worked off (`p8a/live.jsonl`). *Batched entry* is a function that takes one emission per row today. Sizes:
S = already xp code, needs a row wrapper; M = a few host-only calls or per-burst loops to replace; L = structural
(ragged per-packet decode, host-only library, a step loop that needs a kernel). Package letters are section 5's.

| waveform | pkg | device arrays today | D2H verify / demod | launches verify / demod | batched entry | stress s host → device | live s | largest hot spots (file:line) | flips; max abs dlog10 Pfa | size v / d |
|---|---|---|---:|---:|---|---:|---:|---|---|---|
| bluetooth_classic | F1 | runs, bulk demod | 45 / 2 | 472 / 59 | no | 56.4 → 7.1 | 17.5 | per-LAP `_edr_stats` gather + read-back (`stage3_demod/.../bluetooth_classic.py:273-287`); front-end reads at boolean-mask scatters (`segments.py:241,258`, `:82-83`); Python FEC 2/3 and CRC per packet | 0; 0 | M / L |
| bluetooth_le_data | F1 | runs, bulk | 100 / 0 | 887 / 0 | no | 39.1 → 10.0 | 16.8 | `valid[j, …]` read per packet in a host loop (`core/ble/le_phy.py:230`: 36 570 copies over 13 real calls); pass-1 gather of every preamble-like match (9.9 MB on a noise case, `le_phy.py:191`) | 0; 0 | M / S |
| nr_fr1_dl | F2 | runs | 96 / 1 | 2 453 / 136 | `front_end`/`search` (B, N), `decode_rows` | 37.4 → 3.9 | 13.8 | `refine` 11 reads per grid (`core/nr/ssb.py:485`); polar decode on the host below 256 codewords (`core/nr/pbch.py:128`) | 0; 0.0021 | S / S |
| atsc_tv | F3 | runs, bulk demod | 15 / 1 626 | 1 578 / 22 199 | `front_end`/`search` (B, N), `decode_window(row=)` | 29.2 → 8.0 | – | fold-bin tables built on the host and uploaded, ~830 MB per 1 s window (`core/dsp/dsss.py:520-525`, `vsb.py:280-283,349`); trellis step loop (`core/fec/atsc.py:141-161`); 2 reads per field sync and per packet (`stage2_verify/.../atsc_tv.py:62-63`) | 0; 0 | M / L |
| wifi_ofdm_80211ag | F4 | runs, bulk demod | 25 / 37 | 1 385 / 1 134 | `ppdu.front_end` (E, N) only | 13.1 → 1.5 | 3.0 | per-field host copies (`core/wifi/ppdu.py:267`, `ofdm_verify.py:197`); DATA decode group loop, bits copied one byte per bit, Python FCS (`psdu.py:154,171`, `mac.py:126`) | 0; 0 | M / M |
| lte_downlink | F2 | runs, bulk | 27 / 1 | 217 / 0 | no | 11.2 → 6.8 | 6.3 | whole record to host and `_cell` in NumPy (`stage2_verify/.../lte_downlink.py:412,330`); host Welch on 2^21 samples (`:184`, `spectral.py:170`); PBCH/TBCC entirely on the host (`stage3_demod/.../lte_downlink.py:393`, `core/fec/viterbi.py`) | 0; 6e-5 | M / L |
| ieee802154_oqpsk | F6 | runs, bulk | 49 / 1 | 416 / 15 | no | 11.1 → 0.9 | 7.6 | single-row `find_sync_bank` (`paging_fe.py:73`); (hits, 8192) chips to host; Python CRC | 0; 0 | M / M |
| lte_ul | F2 | runs, bulk | 18 / 10 | 314 / 26 | `pusch_transmissions` (helper, not row-invariant) | 9.7 → 8.4 | – | `rs_scores` per width and chunk: host-built index and Rayleigh tables up, scores down (`core/lte/uplink_rx.py:553-580`); host allocation loops | 0; 6e-5 | L / S |
| nr_ul | F2 | runs, bulk | 199 / 0 | 2 284 / 0 | no | 6.7 → 9.3 | – | as lte_ul, twice (two numerologies), plus host `_symbol_tables` | 0; 5e-5 | L / S |
| ble_beacons_trackers | F1 | runs, bulk demod | 68 / 2 | 711 / 45 | no | 4.7 → 0.6 | 0.2 | the whole `bluetooth_le` front end and search again on the same cut; host AD parse | 0; 0 | S / S |
| bluetooth_le | F1 | runs, bulk demod | 66 / 2 | 678 / 45 | no | 4.3 → 0.5 | 5.1 | single-row front end; `find_sync` once per pattern; (3·hits, 2080) gather to host (`core/ble/adv_phy.py:213`) | 0; 0 | M / S |
| fm_broadcast | F3 | runs (scalars) | 23 / 0 | 346 / 0 | no (fails on B = 2) | 3.9 → 1.0 | 4.8 | `_line` 4 reads x 3 calls (`stage2_verify/.../fm_broadcast.py:127-141`); cupyx `resample_poly` redesigns its filter each call (4 reads, `core/dsp/resample.py:100`) | 0; 8e-6 | M / S |
| itron_ert | F6 | runs (scalars) | 62 / 7 | 612 / 28 | `chip_rates`/`chip_soft` over rows of one emission | 3.7 → 0.8 | – | `hit_events` slice + sum + read per hit (`stage2_verify/.../itron_ert.py:264-266`) | 0; 0 | M / S |
| wifi_direct_nan | F4 | runs, bulk | 20 / 19 | 1 352 / 267 | via `ppdu.front_end` | 2.4 → 0.3 | 6.9 | as wifi_ofdm_80211ag, plus `decode_heads` | 0; 0 | M / M |
| wifi_ht_80211n | F4 | runs (scalars) | 39 / 61 | 1 102 / 2 119 | via `ppdu.front_end` | 2.3 → 0.2 | 6.5 | 17 HT-SIG keys copied one by one; DATA group loop | 0; 0 | M / M |
| eas_same_afsk | F3 | runs (scalars) | 25 / 1 | 566 / 1 | `front_end`/`search`/`result_of(b)`, `decode_search(b)` | 1.2 → 0.5 | 0.3 | `resample_poly` filter redesign; per-burst reads in `same.search` (`core/dsp/same.py:317,404`) | 0; 0 | S / S |
| hd_radio_fm | F3 | runs, bulk demod | 13 / 83 | 184 / 839 | `front_end`/`search` (B, N) (not row-invariant) | 0.8 → 0.7 | 0.6 | per-block `pm_soft_bits` (6 scalar reads + 92 kB per block, `core/dsp/nrsc5.py:553-576`); host NumPy Viterbi (`core/fec/nrsc5_pids.py:88-119`) | 0; 0 | M / M-L |
| mode_s_adsb_1090 | F6 | runs, bulk | 10 / 2 | 137 / 33 | no | 0.8 → 0.05 | – | candidate arrays and ~960 samples per message to host (`stage2_verify/.../mode_s_adsb_1090.py:171,220`); Python CRC per message (`gf2.poly_remainder_batch` exists, unused) | 0; 0 | S-M / S |
| wifi_80211b_dsss | F4 | runs, bulk | 101 / 6 | 6 316 / 404 | no | 0.6 → 0.4 | 0.2 | pass loop, 17 per-row arrays read back per rx call (`core/wifi/dsss_burst.py:369`); `_prefix_max` loop (`core/dsp/dsss.py:354`); Python PPDU table | 0; 0 | L / M |
| wifi_awdl_apple | F4 | runs, bulk | 20 / 19 | 1 352 / 267 | via `ppdu.front_end` | 0.2 → 0.1 | 5.7 | as wifi_direct_nan | 0; 0 | M / M |
| lte_m | F2 | runs, bulk | 27 / 0 | 215 / 0 | no | 0.01 → 0.01 | 0.01 | inherits lte_downlink (memoised); `pbch_repetition` host FFTs | 0; 5e-5 | S / S |
| p25_phase1 | F5 | runs (scalars) | 52 / 2 | 523 / 7 | no | – | 1.8 | single-row FSK front end (`core/dsp/fsk.py:69-89`); host BCH(63) / trellis per frame | 0; 0 | M / S |
| dmr | F5 | runs, bulk demod | 71 / 1 | 572 / 0 | no | – | 1.2 | per-burst device percentile and read (`stage2_verify/.../dmr.py:119-139`); whole soft array to host in demod (`stage3_demod/.../dmr.py:244`) | 0; 0 | M / S |
| pocsag | F5 | runs, bulk | 42 / 1 | 557 / 40 | no | – | – | per-burst percentile loop (`core/dsp/paging_fe.py:43-45`); `soft_at` 70 kB per hit per rate (`stage2_verify/.../pocsag.py:113`) | 0; 0 | M / S |
| flex | F5 | runs, bulk demod | 40 / 3 | 417 / 76 | no | – | – | as POCSAG; demod recomputes `phases_soft` per hit | 0; 0 | M / S |
| dect | F6 | runs (scalars) | 60 / 3 | 594 / 33 | no | – | – | the shared FSK front end's reads | 0; 0 | S / S |
| uat_978 | F6 | runs, bulk | 48 / 1 | 667 / 20 | no | – | – | `_rate_fit` on the host per hit (`stage2_verify/.../uat_978.py:171-186`); Python Reed-Solomon (`RsBatch` unused); (3·hits, 4416) gather | 0; 0 | M / M |
| noaa_weather_radio | F3 | runs (scalars) | 28 / 0 | 850 / 0 | `front_end`/`search` (B, N), `decide(r, b)` | – | – | 2 reads per symbol-rate line x 6 (`stage2_verify/.../noaa_weather_radio.py:186,200`) | 0; 0 | S / S |
| wifi_eht_80211be | F4 | runs (scalars) | 44 / 40 | 1 107 / 19 | via `ppdu.front_end` | – | – | every U-SIG key copied one by one (`ofdm_verify.py:197`) | 0; 0 | M / S |
| wifi_he_80211ax | F4 | runs (scalars) | 59 / 53 | 1 122 / 32 | via `ppdu.front_end` | 0.0 → 0.0 | – | ~35 HE-SIG keys copied one by one | 0; 0 | M / S |
| wifi_vht_80211ac | F4 | runs (scalars) | 51 / 43 | 1 113 / 23 | via `ppdu.front_end` | 0.0 → 0.0 | – | 29 VHT keys copied one by one | 0; 0 | M / S |
| **all** | | **31 run, 0 fail** | | | 7 entry points | **238.7 → 61.0** (stage calls); ladder 239.3 → 61.4 | 98.1 | | **0 flips** | |

Sizes and hot spots are my estimates from four read-throughs of the code (one per family, `p8a/static/*.md`) checked
against the measured read sites; the measured columns are from the runs in section 1. "Runs (scalars)" waveforms still
make 20 to 100 host reads per call: each is a synchronisation, and at tens of microseconds each they decide the
small-emission speed (section 2.1).

### 1. How it was measured

**The tool.** `tools/audit_gpu_stages.py` (sub-commands `synth`, `real`, `bench`, `batch`, `live`, `table`; its
docstring has the details) runs each waveform's verifier and demodulator the way `cascade.run_stages` does (verify,
then demod when it verified; one BLAS thread) on the same samples three ways: host arrays (today), device arrays one
emission per call, and device rows of a batched entry point where one exists. The band is cut once and then served
from memory (`CachedSource`), on the device straight from the channelizer (`CaptureIQ.extract_device`), so the cut is
not what is timed and both ways see identical samples. Before every timed call the result caches a repeated call would
hit are emptied (the LTE memo on the source, the Bluetooth `RecentResults`, the Wi-Fi front-end and band-cut caches);
constant tables (templates, FFT plans, codes) stay warm, as in a long run. Timings are the median of 3 calls after a
warm-up call (1 when a call takes more than 1 s), with the device synchronised around each.

**Transfers and launches** come from the CUDA driver itself: a CUPTI callback subscriber (ctypes on
`/usr/local/cuda-13.0/targets/sbsa-linux/lib/libcupti.so`) counts `cuLaunchKernel*`, device-to-host and
host-to-device copies with their byte counts (generic `cuMemcpy*` resolved by the pointers' memory types) and stream /
context synchronisations, each attributed to the innermost `nacw` source line on the Python stack. Independently,
hooks on `cupy.ndarray` count the explicit conversions (`get`, hence `cupy.asnumpy` and `backend.to_host`, `float()`,
`int()`, `bool()`, `.item()`, `.tolist()`); a CUPTI copy without an explicit conversion is CuPy's own (boolean masks,
`nonzero`). The counting call is separate from the timed calls. A CuPy memory hook records the peak bytes held from
the pool during the call (`pool_peak_mb`).

**Validation.** On one `bluetooth_le` device call (20 dB case, after two warm-ups) the tool's CUPTI counts and Nsight
Systems 2025.3 (`nsys profile --trace=cuda --capture-range=cudaProfilerApi`, `p8a/nsys/ble.nsys-rep`) agree exactly:
68 device-to-host copies of 109 160 bytes, 15 host-to-device of 14 528 bytes, 5 device-to-device, 723 launches
(634 `cuLaunchKernel` + 57 `cudaLaunchKernelExC` + 32 `cudaLaunchKernel`), 71 synchronisations. On the tool's own counting call
of the same case the explicit hooks saw 70 conversions against those 68 copies (two conversions without a copy; not
traced). `tests/test_audit_gpu_stages.py` checks the counters on operations with known counts (one launch for `x + 1`, two copies of 4 004 bytes, one upload of
80 bytes) and that every patch is removed afterwards. Real replays reproduce the pipeline: all 78 replayed host calls
gave the result the classify run had recorded for them. The device ladder was checked to hand the stages CuPy
arrays (every cached cut on two captures was a CuPy array, `p8a/bench_check/`).

**Machine conditions.** GB10, CuPy 14.3.0, NumPy 2.5.5, SciPy 1.18.1. `nvidia-smi` does not work (driver/library
mismatch); CuPy and CUPTI do. Two other agents ran throughout: phase 6B's test suites and classify runs and wave 3A's
pytest (6 to 12 project processes at any time; CPU idle 0.55–0.79 measured from `/proc/stat` at each run; load
average 150–190 from stuck processes). The GPU was mine for these runs, but the host timings are inflated by the CPU
contention and the device timings by the shared host (a launch needs the CPU); every record carries the CPU idle share
and the other processes' list. Ratios between host and device taken minutes apart under that load are good to perhaps
±30 %; counts, results and agreement are not affected by load.

**What was run** (all files under `p8a/`):

| run | what | file |
|---|---|---|
| test cases | 31 waveforms x 19 cases: SNR at the transmitter's `verify_min_snr_db` −6, −4, −2, 0, +3 dB and 20 dB, 3 seeds each, plus noise; host vs device, timed and counted | `synth_main.jsonl` (a duplicate first run was superseded, see section 7) |
| per-stage counts | 31 waveforms, the 20 dB case and noise, counts split verify / demod, pool peak | `synth_split.jsonl` |
| tolerance | 31 waveforms x 11 SNRs (−5 … +1 dB around `verify_min_snr_db`) x 4 seeds, results only | `tolerance.jsonl` |
| stress captures | the nine stress captures (`--slow`) as `tools/bench_ladder.py` runs them, stage 1 batched on CuPy in both, stages 2/3 on host arrays and on device arrays; pinned rows checked; every stage call recorded | `bench/bench.jsonl`, `bench/calls.jsonl` |
| real emissions | 78 recorded calls replayed (per capture and waveform up to 6 that verified or confirmed and up to 3 with a bound in [−8, 0]) | `real.jsonl` |
| sweep looks | LMR 800, LMR UHF 450, LMR VHF, paging 929, NWR (`lut_sweep_2026-11-10`), host and device ladders as above; their rows compared with each other (no pinned rows); every confirmed call replayed | `sweep/bench.jsonl`, `real_sweep.jsonl` |
| real, unverified | 16 calls of the waveforms that ran on the stress captures but never verified | `real_fill.jsonl` |
| batched entry points | 7 entry points at B = 8 and 32: host one row per call, device one row per call, device whole batch; CUPTI counts per call | `batch.jsonl` |
| live replays | `fm_sweep`, `lte700`, `ism100`, `lmr800` at 1000x real time, 3 loops (the backlog worked off), stage 1 batched on CuPy, stages 2/3 today | `live.jsonl` |

### 2. Results

**2.1 Test-transmitter cases** (`p8a/table_synth.md`). 589 cases, **0 exceptions, 0 differences** in verified, event
count, demodulator ok / weak / passes / tries / events, integrity bits, payload or level. |delta log10 Pfa| is 0 for
26 waveforms, at most 6e-5 for `lte_downlink`, `lte_m`, `lte_ul` and `nr_ul`, and 0.0021 for `nr_fr1_dl`. Device time per call on these
cases (2 ms to 5 s of signal) is lower than the host's for 22 waveforms and higher for 9 (802.11b, VHT, HE, EHT, NOAA,
P25, DMR, LTE and NR uplink): one short emission on the device pays a few hundred to a few thousand launches whatever
its length (NOAA: 850 launches for 0.8 s of 50 kHz audio, 8.7 ms per call on the device against 3.8 ms on the host;
802.11b: 6 316 launches, 65.7 against 20.4 ms). The largest gains are where the host path is slow Python-driven NumPy
on long arrays: FM 94.5 → 5.8 ms, Bluetooth LE 248 → 20 ms, NR SSB search 330 → 40 ms per call.

**2.2 Real emissions** (`p8a/table_real.md`). 78 calls from seven stress captures, 17 waveforms: **0 exceptions, 0 result
differences**, |delta log10 Pfa| at most 1.2e-5. Two more sets, the same way: 16 calls of the five waveforms that ran
on the stress captures but never verified there (`nr_fr1_dl`, `ieee802154_oqpsk`, `itron_ert`, `mode_s_adsb_1090`,
`eas_same_afsk`; `p8a/real_fill.jsonl`), and the 4 calls that confirmed on the sweep looks (DMR and P25 on UHF 450, FLEX
twice on paging 929; `p8a/real_sweep.jsonl`): 0 exceptions, 0 differences.
Printed measurements that moved: `atsc_tv` `pilot_snr_db` on both calls (−7.627 → −7.819 dB and −2.826 → −2.679 dB),
`bluetooth_classic` `carrier_offset_hz` on one (−220 → −221 Hz). Device against host per call (medians): FM 22x,
Wi-Fi 9–12x, Bluetooth 6–10x, ATSC 3.5x, 802.11b 2.6x, uplinks 1.7–2.1x, LTE downlink 1.1x, HD Radio 1.4x.

**2.3 The pipeline on the stress captures** (deliverable 6; `p8a/table_bench.md`). Stage 1 batched on CuPy in both
runs; the only change between them is the array type the stages are handed.

| capture | ladder s, host arrays | device arrays | host / device | pinned rows host / device |
|---|---:|---:|---:|---|
| FM 88–108 MHz | 5.9 | 2.2 | 2.7 | ok / ok |
| 700 MHz downlink | 48.6 | 10.8 | 4.5 | ok / ok |
| ISM 900 | 3.7 | 0.8 | 4.8 | ok / ok |
| ADS-B / DME | 0.8 | 0.05 | 15 | ok / ok |
| UHF TV | 29.2 | 8.0 | 3.7 | ok / **1 cell**: printed pilot SNR −7.6 → −7.8 dB in `verified_by` |
| 5 GHz ch36 | 2.5 | 0.4 | 6.4 | ok / ok |
| 850 MHz uplink | 16.4 | 17.8 | 0.92 | ok / ok |
| narrow 2.4 GHz | 48.0 | 5.7 | 8.5 | ok / ok |
| 2.4 GHz 100 MSps | 84.2 | 15.8 | 5.3 | ok / ok |
| **sum** | **239.3** | **61.4** | **3.9** | 9 / 8 exact; the ninth differs in one printed number |

0 stage errors and 0 exceptions in the device runs. On the five sweep looks (63 tracks; DMR, P25 and FLEX confirm there)
the host and device rows are identical in every ladder column (label, level, confidence, integrity bits, `verified_by`,
`decode_summary`, attempts, in-band, coexist, box labels). Per waveform and stage the movers are in the summary table; only
`nr_ul` gets slower (6.7 → 9.3 s) and the LTE downlink demodulator stays at 1.3 s: both are host loops over device data. The same tool re-runs this comparison for the conversion packages:
`python tools/audit_gpu_stages.py bench --slow --scratch <dir> --out bench.jsonl` and `table --inputs bench.jsonl`
print the bench_ladder numbers with host and device columns side by side, the pinned-row check and the stage-error
count.

**2.4 Batched entry points** (`p8a/batch.jsonl`; 20 dB-ish cases: `verify_min_snr_db` + 3 dB).

| waveform | entry point | B | host ms / row | device 1 row | device batch / row | batch vs host | vs device 1 row | rows equal host (1 row / batch) |
|---|---|---:|---:|---:|---:|---:|---:|---|
| atsc_tv | `front_end` + `search` + `field_events` | 32 | 51.8 | 21.7 | 2.5 | 21x | 8.8x | yes / yes |
| wifi_ofdm_80211ag | `ppdu.front_end` only | 32 | 8.6 | 49.4 | 0.72 | 11.8x | 68x | yes / yes |
| nr_fr1_dl | `front_end` + `search` | 32 | 252.9 | 33.7 | 29.7 | 8.5x | 1.1x | no / no (see 3) |
| noaa_weather_radio | `front_end` + `search` + `decide` | 32 | 3.7 | 8.8 | 0.45 | 8.3x | 19.6x | yes / yes |
| eas_same_afsk | `front_end` + `search` + `result_of` | 32 | 21.3 | 15.1 | 3.5 | 6.1x | 4.3x | yes / no (1e-3) |
| hd_radio_fm | `front_end` + `search` | 32 | 9.7 | 4.2 | 2.2 | 4.5x | 2.0x | yes / **no** |
| lte_ul | `uplink.pusch_transmissions` (helper) | 32 | 27.4 | 41.0 | 9.6 | 2.9x | 4.3x | yes / **no** |

At B = 8 the same entry points give 1.3x (Wi-Fi) to 12x (SAME) against the host. Stage 3 from the batched front end:
ATSC `decode_window` per row 168 ms on the host against 176 ms on the device (its step-loop trellis is launch-bound),
NR `decode_rows` 1.3 → 0.6 ms per row.

**2.5 Live replays, today** (`p8a/live.jsonl`; host arrays, backlog worked off at 1000x, 3 loops):
`ism100` 69.4 s of stage-2/3 calls in 82.8 s of wall time (LE data 16.8, BR/EDR 16.6, 802.15.4 7.6, Wi-Fi Direct 6.8,
HT 6.5, AWDL 5.6), `lmr800` 16.8 s (`nr_fr1_dl` 11.6 s tried on the 800 MHz boxes, LTE 2.3, P25 1.7, DMR 1.2),
`lte700` 6.2 s, `fm_sweep` 5.7 s (FM 4.8). Device timings of the live loop were not taken (section 7).

### 3. The tolerance, from data

**What was compared.** Host path against one-row device path, on everything the stage results carry into the
pipeline: verified, the event count, demodulator ok / weak / passes / tries / events, integrity bits, payload, level
(at candidate confidence 0.5), and log10 Pfa; printed measurements separately (`meas_moved`).

| set | cases | flips (any of the above) | max abs dlog10 Pfa | printed measurements that moved |
|---|---:|---:|---:|---|
| test cases, 6 SNRs x 3 seeds + noise | 589 | 0 | 0.0021 (`nr_fr1_dl`); 6e-5 for 4 LTE / uplink ids; 0 for 26 ids | — |
| around each threshold: `verify_min_snr_db` −5 … +1 dB (11 SNRs x 4 seeds) | 1 364 | 0 | 5.5e-4 | ATSC `pilot_snr_db` (13), `clock_ppm` (1); 802.11b `chip_rate_ppm` (2), `chip_minus_carrier_ppm` (1) |
| lower, for the 23 ids that still verified at −6: −20 … −8 dB (6 x 3) | 414 | 0 | 6.1e-5 | ATSC `pilot_snr_db` (5), `clock_ppm` (1); UAT `carrier_offset_hz` (2) |
| real emissions, verified or near the bound | 78 | 0 | 1.2e-5 | ATSC `pilot_snr_db` (2); BR/EDR `carrier_offset_hz` (1 Hz) |
| real emissions that did not verify; sweep-look confirmations | 16 + 4 | 0 | 0 | — |
| whole pipeline: 9 stress captures (1 932 pinned rows) and 5 sweep looks (63 rows) | 1 995 rows | 0 | (printed bounds equal) | one `verified_by` text: pilot SNR −7.6 → −7.8 dB |

Coverage of the thresholds: 50 test cases had a host bound within 1.5 of −4, and 33 had integrity bits within 6 of
24; 22 of the 31 waveforms have at least one SNR at which some seeds verified and others did not. The verifiers'
bounds move in steps (one more sync match is several decades), so "near the threshold" is mostly a matter of one event
more or less, which is exactly what the event counts check. For `atsc_tv`, `bluetooth_le`, `fm_broadcast`, `nr_fr1_dl`,
`nr_ul`, `wifi_awdl_apple`, `wifi_direct_nan` and `wifi_ofdm_80211ag` no sampled SNR split the seeds, so their
transitions are covered only from both sides.

**Is 0.1 in log10 Pfa enough?** For the one-row device path, yes, with a factor of about 50 to spare on everything run.
Keep it: it also covers the printed bound rounding one decimal the other way (a value at −5.05 can print as −5.0 or
−5.1).

**What could still flip a level, from reading, and why nothing did here.** Each mechanism below is a comparison or a
choice made on a float that the two backends compute in a different order or precision. None changed a result in
these runs because the statistics did not sit within rounding of their thresholds; on enough real data some will.
- *Thresholds on per-event float32 statistics*: the RDS bit `v[k] > 0` (`fm_broadcast.py:272`), soft-bit signs in P25,
  DMR, POCSAG, FLEX, HD Radio (`nrsc5.py:372,435`), Wi-Fi gates `ms >= 0.45`, `m64max >= 0.49`, `nc64 >= 0.7`,
  `comp >= 0.7` (`ppdu.py:199,211,384`; the last changes `n_phy`, the N of the bound), `detect.py:106-109`, SAME
  `rs > TONE_ON` (`same.py:307`), NR gates at −1 / −2 / −4 / −6 (`stage2_verify/waveforms/nr_fr1_dl.py:153,235-238`),
  the uplink gates (`uplink.py:250-276,369`). A flip changes an event count by one.
- *argmax over near-equal values*: ATSC pilot bin (`vsb.py:147`), segment phase (`vsb.py:511`, `vsb_eq.py:72`,
  `dsss.py:531`), RDS eye (`fm_broadcast.py:268`), ERT eye over 32 clock offsets (`itron_ert.py:176`), LTE PSS offset and
  template (`lte_downlink.py:403,408`), uplink cyclic shift (`uplink_rx.py:571`). Both backends return the first maximum;
  the values differ in the last bit.
- *Sorts with ties*: NumPy's default `argsort` is not stable and CuPy's is (CuPy source, `cupy/_sorting/sort.py`):
  `ppdu.py:409` (equal L-LTF keys are expected), `ssb.py:367` (exact zeros), `mode_s_adsb_1090.py:162` (above 20 000
  candidates).
- *FFT length*: `scipy.fft.next_fast_len` and `cupyx.scipy.fft.next_fast_len` differ (3 990 000 → 3 991 680 on SciPy,
  4 000 000 on CuPy; 1 328 125 → 1 330 560 and 1 333 584). Where the length sets a frequency grid (`vsb.pilot_search`,
  `vsb.py:133`) the measurement moves; this is the ATSC pilot SNR difference. The other uses (`correlate.py:44,112`,
  `dsss.py:205`, `vsb_eq.py:153,184`, `filters.py:61`) are linear convolutions and only round.
- *Float atomics*: CuPy's weighted `bincount` is `atomicAdd(&bin[x], w)` (installed `cupy/_statistics/histogram.py:521-524`),
  so its sums depend on thread order; the fractional-period folds use it (`dsss_burst.py:155`, `dsss.py:526`). Not
  observed to differ in 2 100 repeated calls.
- *Solvers and decoders*: the ATSC equaliser's `xp.linalg.solve` (cuSOLVER against LAPACK, `vsb_eq.py:307,332`), the
  polar decoder's path metrics at 256 codewords or more (`polar.py:651-654`), and, after conversion, any Viterbi moved
  from float64 to the float32 `viterbi_batch` (LTE BCH, HD Radio PIDS).

**Worth making deterministic instead of tolerating** (each is small and removes a whole class of differences):
1. One FFT-length rule for both backends (`core/dsp/_util.py`), used wherever a length sets a grid.
2. `kind="stable"` on the three host sorts with ties.
3. A deterministic segmented sum in place of `bincount(weights=)` (sort by bin and reduce, or integer-scaled sums).
4. Row invariance of every batched entry point (4.2): batch composition is not a rounding effect and no tolerance
   covers it (HD Radio 2.1–6 in log10 Pfa, NR −2 819 → −2 617, an LTE uplink detection lost).

**The rule to adopt for the device engine** (`tests/_helpers.py`, the device rows against the same pinned files):
labels, levels, event counts, decode counts, payload and integrity bits (to the printed 0.1) exact; log10 Pfa within
0.1; numbers inside evidence text (`verified_by`, `decode_summary`, measurements) under stage 1's measured-number rule;
plus a named list of known flips, as `tests/test_measure_batch.py` keeps for stage 1, which on today's data is empty. The
host engine keeps the exact comparison.

### 4. The contract to convert to

Everything below keeps today's result types (`VerifyResult`, `DemodResult`, `Event`) and the waveforms' own bound and
integrity code (`bound_events`, `check_events`, `bound_linked`, `check_linked`). What changes is how many rows one call
sees and where the arrays live.

**4.1 A row and the batched entry points.**

```python
# nacw/core/types.py
@dataclass
class StageRow:
    """One (emission, carrier) a stage is asked about: one row of a batch."""
    em: Emission                 # box, window, meta (spans, track); em.cache receives the row's cut, as today
    fc: float                    # carrier centre of this row (one of Verifier.centres(em) / Demodulator.centres(em, ver))
    t_start: float               # the cut's start time in the source (the third value of extract_cached)
    n_valid: int                 # samples of the row that are signal; the rest of the row is zero padding
    cand: Candidate | None = None
    ver: VerifyResult | None = None   # stage 3 only: the row's own verify result (usable_handoff reads it)

# nacw/stage2_verify/base.py
class Verifier:
    rows_native: bool = False    # True once verify_rows is implemented for real (the tests check the declared ones)
    max_rows: int = 64           # rows per call; the caller also bounds rows by bytes (4.8)

    def verify_rows(self, X, fs: float, rows: list[StageRow]) -> list[VerifyResult]:
        """Stage 2 on R rows at once. X: (R, N) complex64 on the device (CuPy), every row at the same rate fs (one
        decimation class of Channelizer.extract_many), zero-padded to N. Returns one VerifyResult per row, in row
        order, equal to what verify_iq(X[r, :n_valid], fs, rows[r].fc) returns (events relative to the row's cut; the
        caller applies place()). Default: that loop, one row at a time (correct for every waveform on day one)."""
        return [self.verify_iq(X[r, :row.n_valid], fs, row.fc) for r, row in enumerate(rows)]

# nacw/stage3_demod/base.py
class Demodulator:
    rows_native: bool = False
    def demod_rows(self, X, fs: float, rows: list[StageRow]) -> list[DemodResult]:
        """Stage 3 on the verified rows, same layout; rows[r].ver is the row's verify result (its handoff)."""
```

`verify_iq(iq, fs, fc)` stays and becomes the one-row case of `verify_rows` for converted waveforms (`verify_rows(iq[None], fs, [row])[0]`), so the tests that call it keep working.

**4.2 What a row may and may not depend on.** A row's result must be a function of that row's samples and parameters only,
never of which other rows share the call (otherwise the file pipeline's results would depend on batch composition and
on the order tracks arrive in). Measured (section 2.4) and read, these break it today and must change before those waveforms are batched:
- `hd_radio_fm`: `nrsc5.ofdm_symbols` takes the symbol count of the shortest row for every row (`core/dsp/nrsc5.py:320-321`):
  in a batch of 8, two rows lost one OFDM symbol (120 → 119) and their bound moved by up to 2.1 in log10 (6 at B = 32);
- `nr_fr1_dl`: each SCS grid's length is set from the largest timing start over all rows (`int(to_host(st).max())`,
  `core/nr/ssb.py:228`): in a batch of 8, one row decoded 13 PBCH blocks instead of 14 and its bound moved from −2 819
  to −2 617; unverified rows' best-candidate bound moves by up to 0.2;
- `lte_ul` / `nr_ul`: `core/lte/uplink_rx._rayleigh` keys its random magnitudes by the chunk start and the row count,
  `front_end` pools the noise floor over all rows (`uplink_rx.py:134-140`, `:406-409`), and `pusch_transmissions` passes
  `max_segments * E` per row (`core/lte/uplink.py:485-524`): in a batch of 32 one row lost its detection entirely
  (verified at −44 → nothing) and another lost two of four;
- `eas_same_afsk`: one row of 32 moved by 1.1e-3 in log10 Pfa (cause not traced; small, but it shows the search is not
  strictly row-local);
- Wi-Fi: `ppdu.front_end` returns batch totals (`n`, `n_candidates`, `n_tested`, `n_phy`) as host ints, and `n_phy` is
  the N of the OFDM bound's term A, so the verifiers cannot use it per row until it is counted per row (the front end's
  own per-row outputs were equal in the measurement).
Each converted waveform's test should assert it: the rows of a batch equal the same rows run one at a time.

**4.3 How results and events come back.** On the device, each verifier reduces to per-row and per-event arrays
(struct of arrays: row index, event start / end sample, frequency span, the event's `log10_p` term, the integer group
key, the waveform's per-event stats), and moves them to the host in one transfer per batch (a single
`cupy.asnumpy` of a packed buffer, or one per array, but never one per event: today ATSC's `field_events` makes two
transfers per field sync and its `packet_events` two per passing packet, 1 626 reads on a 35 ms clean test case). The host builds the
`Event` objects, `search` dicts and evidence strings, and calls the waveform's unchanged `bound_events` in float64.
Stage 3 does the same with the packed bits of the frames it decodes: bits cross as `uint8` packed 8 per byte
(`gf2.pack_bits`), not one byte per bit (Wi-Fi `psdu._group_decode` copies one byte per bit today), and only for frames
whose check passed or whose payload the host parses.

**4.4 Failures are counted, never silent.** Today `Verifier.verify` and `Demodulator.demod` turn any exception into an
`"error ..."` result (`stage2_verify/base.py:255-256`, `stage3_demod/base.py:211-212`), and nothing counts them: a
device path that raised would look like a verifier that found nothing. Proposed, as stage 1's `measure_batch`
FALLBACKS:
- `nacw/pipeline/stage_fallbacks.py`: `reset()`, `count()`, `events()`, `record(site, waveform_id, n_rows, ex)`,
  `strict()` (env `NACW_STAGE_STRICT=1`: re-raise instead);
- a batch that raises is re-run row by row through `verify_iq` on host arrays and every row is recorded
  (`site="verify_rows"`); a row whose result is an error is recorded (`site="verify_iq"`), in both base classes;
- `tests/test_real_captures.py` and `tests/test_lut_synthetic.py` assert `stage_fallbacks.count() == 0` for the device
  engine, as they assert `mb.fallback_count() == 0` today; `tools/bench_ladder.py` and this audit's `bench` report it.

**4.5 How the file ladder groups its work.** `apply_ladder` stays per track (its decisions, the four-try budget, the
tie rules and coexisting waveforms are unchanged); the stage calls move ahead of it:
1. *Plan* (host): for every track, the ladder's waveform order (`protos`, as today) and each waveform's carrier centres
   (`centres`, `channel_centres`) and cut parameters (`bandwidth_hz`, `oversample`, `min_duration_s`).
2. *Round k* (k = 1..4): the k-th waveform of every track that is still open. Rows are deduplicated by the keys the
   cascade already uses (`(waveform, channel)` for fixed-channel waveforms, `dec_cache`; `(waveform, box, window, spans)`
   otherwise). All rows of one waveform in the capture are cut by one `Channelizer.extract_many` (per decimation class)
   and verified by one `verify_rows` call per (decimation class, length bucket), split at `max_rows` and at the byte
   cap below; the verified rows go through one `demod_rows` call.
3. *Ladder* (host): `apply_ladder` reads the results from the cache exactly as `_stages_cached` reads `dec_cache`
   today; a track whose round-k waveform confirmed (and explains its boxes) closes; the others go on to round k+1.
Because each row's result depends only on the row (4.2), the results equal today's per-track calls, and with the host
engine the pinned rows stay exact. Coexisting waveforms (`coexist:`) are one more round over the settled tracks.

**4.6 How the live scheduler does the same per step.** The scheduler already batches stage 1 per step
(`measure_windows`). `_attempt` becomes two halves: per step, the due entries (backlog order and budget as today) are
grouped by the waveform they try next, their windows cut together from the window source's channelizer, one
`verify_rows` / `demod_rows` per group, then each entry's `_attempt` tail runs on its own results (identity learning,
back-off, park, merge). The cost model learns seconds per row of a batch as it learns stage 1's bulk cost per entry
(phase 7S `stage1_bulk_s`): small groups still pay the launch floor (4.8).

**4.7 Where bounds are computed.** On the device: per-event terms (`log10_p` of a sync match, PN511 sign counts, CRC
passes as booleans, per-row hypothesis counts) and per-row reductions. On the host in float64: every bound
(`poisson_bound`, `log10_pattern_pfa`, `bound_events`, `integrity_from`, the binomial / Erlang tails), the
`verified` decision against −4, and confirmation against 24 bits. The comparisons that decide a level therefore never
happen in float32 on the device; what can move is an event count when a per-event statistic sits on its own threshold
(section 3).

**4.8 Memory and size per batch.** Rows per call = min(`max_rows`, `max_batch_bytes` / (N x bytes per sample x the
waveform's working-set factor)), with `max_batch_bytes` = 256 MB as the channelizer's. The working-set factor is
measured by `tools/audit_gpu_stages.py` (`pool_peak_mb`, the peak bytes held from CuPy's pool during one call, divided by
the row's bytes) and recorded on the class. Rows are bucketed by length in powers of two (as stage 1), so FFT plans
and templates are reused (CuPy's plan cache was raised to 256 in phase 7S).

**4.9 What stays on the host on purpose, and why.**
- Protocol parsing of decoded bits: MAC headers and IEs, RDS groups, SAME text, MIB / SIB fields, P25 and DMR frames,
  POCSAG / FLEX words, ADS-B and UAT payloads, PSIP. Small (bits per frame), branchy, string-producing.
- The bound and integrity arithmetic (float64, `lgamma`, `comb`), evidence strings, `Event` objects.
- The per-recording memo (`core/memo.py`), `dec_cache`, the ledger and every cache keyed on host floats.
- Small per-packet decodes with no batched equivalent yet (P25 BCH(63) / trellis / Golay, DMR BPTC, POCSAG BCH): the
  data that crosses is a few hundred soft values per frame, and the frames are few (5–30 per second per channel).
Everything that touches samples (front ends, correlations, sync searches, soft decisions, equalisers, FEC over many
codewords) moves to the device.

**4.10 Per-box attribution and the own-evidence rule are unaffected.** `pipeline/attribution.py` restricts a result to
a track's own events with `Verifier.bound_events` / `Demodulator.check_events` over the whole search
(`attribution.py:203-221`), and `pipeline/boxes.py` labels each box from the pooled results with the same methods and
`bound_linked` / `check_linked` (`boxes.py:241-289`). Both read only `events` and `search` of host result objects.
The contract keeps those per row, in source time (`place()`), with the whole search's size in `search`, so both run
unchanged on results from `verify_rows`. The one condition: a row's `search` must hold the size of that row's search,
not the batch's (4.2), or a track's own bound would carry another track's penalty.

### 5. The order to convert in, and the packages

**Ranking.** Today's stage-2/3 seconds (host arrays: nine stress captures + four live replays) against the size of the
conversion. *As-is* is what handing device arrays without any change already gives on the stress captures.

| rank | waveform | today s (stress + live) | as-is device, stress | size v / d | why here |
|---:|---|---:|---:|---|---|
| 1 | nr_fr1_dl | 37.4 + 13.8 = 51.2 | 37.4 → 3.9 | S / S | batched entry point exists; one-row device already 9.5x; needs row invariance (grid length) and grouping |
| 2 | bluetooth_classic | 56.4 + 17.5 = 73.9 | 56.4 → 7.1 | M / L | largest cost; verify is front-end work shared with LE; the demodulator's per-packet FEC is the large part |
| 3 | bluetooth_le_data | 39.1 + 16.8 = 55.9 | 39.1 → 10.0 | M / S | a one-line hoist (`le_phy.py:230`) removes thousands of reads per call; then the batched front end |
| 4 | atsc_tv | 29.2 + 0 = 29.2 | 29.2 → 8.0 | M / L | verify: cache the fold-bin / matched-filter tables on the device (no algorithm change); demod: a trellis kernel |
| 5 | wifi_ofdm_80211ag (+ the 6 other OFDM ids) | 16.1 (+ 24.0 for the others) | 13.1 → 1.5 | M / M | the front end is batched already; the verify layer must count per row |
| 6 | ieee802154_oqpsk | 11.1 + 7.6 = 18.7 | 11.1 → 0.9 | M / M | rides on the shared FSK work |
| 7 | lte_downlink (+ lte_m) | 11.2 + 6.3 = 17.5 | 11.2 → 6.8 | M / L | as-is gains little: the work after `to_host(fe.x)` is NumPy; the PBCH chain is host-only |
| 8 | bluetooth_le, ble_beacons_trackers | 9.4, 4.9 | 9.0 → 1.1 | M / S, S / S | one `adv_phy` front end and search for both |
| 9 | fm_broadcast | 3.9 + 4.8 = 8.7 | 3.9 → 1.0 | M / S | `_line` and `_rds_bits` per row |
| 10 | lte_ul, nr_ul | 9.7 + 6.7 = 16.4 | 16.4 → 17.7 | L / S | as-is no gain (host loops over device data, per-width chunk loops); large; not in a live replay band |
| 11 | itron_ert, mode_s_adsb_1090, eas_same_afsk, hd_radio_fm, wifi_80211b_dsss | 3.7, 0.8, 1.5, 1.3, 0.8 | | M, S-M, S, M / M-L, L / M | small today on these captures |
| 12 | p25_phase1, dmr, pocsag, flex, noaa_weather_radio, dect, uat_978 | 0 on the stress captures; P25 1.8 and DMR 1.2 in `lmr800` | | M / S (S for NOAA, DECT) | no stress capture exercises them; their cost appears in live LMR and paging bands |

**Packages that can be worked in parallel without touching the same files.** Three shared packages first (P0, S1, S2:
between them they own every file more than one family needs), then one package per family. A family package owns its waveforms' stage files and
the family's own core modules, and only reads the shared ones.

- **P0, contract and pipeline** (one package; it must wait for phase 6B, which is rewriting the stage base classes):
  `nacw/core/types.py` (`StageRow`), `nacw/stage2_verify/base.py` and `nacw/stage3_demod/base.py` (`verify_rows` /
  `demod_rows` with the one-row default, failure recording), new `nacw/pipeline/stage_fallbacks.py`,
  `nacw/pipeline/cascade.py` (plan and rounds, 4.5), `nacw/pipeline/scheduler.py` (per-step groups, 4.6), an engine
  switch (`--stages host|device`, as `--measure`), `tests/_helpers.py` (the tolerance rule of section 3),
  `tests/test_real_captures.py` / `test_lut_synthetic.py` (a device engine, zero stage fallbacks), `tools/bench_ladder.py`
  (the device column). Its first commit should be the signatures alone, so the family packages can start.
- **S1, shared burst and FSK front ends**: `core/dsp/segments.py` (`pad_ragged`, `compact` and `run_labels` index with
  boolean masks (`out[row[ok], pos[ok]] = values[ok]`, `segments.py:241,258,82-83`), and CuPy must read each mask's count
  back to size the result; `k` is sized by `int(count.max())` (`:234,252`). Scatter through `xp.where` into a spare slot
  and pass caps instead: these are the most frequent read sites in 15 waveforms), `core/dsp/resample.py` (cache the
  polyphase filter per (up, down) and pass it as `window`, so cupyx does not redesign it with 4 host reads per call:
  read in the installed `cupyx/scipy/signal/_resample.py:411-540`), `core/dsp/filters.py` (device cache of
  `lowpass_taps`; SciPy `firwin` runs on the host on every call), `core/dsp/sync.py` (`carrier_offset_psd_centroid`,
  `slice_all_phases`), `core/dsp/fsk.py` (`fsk_front_end`, `find_sync` and `FskFront` over rows; today `fsk_front_end`
  raises on (B, N)), `core/dsp/bursts.py`, `core/dsp/hysteresis.py`, `core/dsp/paging_fe.py`, `core/dsp/spectral.py`
  (the per-chunk `isfinite` read in `psd_welch`; a device two-sided Welch if LTE wants one).
- **S2, shared FEC, OFDM and spread-spectrum primitives**: `core/fec/gf2.py` (pack bits on the device; CRCs grouped by
  length, reflected variants), `core/fec/viterbi_batch.py` (a tail-biting wrapper for the LTE BCH and HD Radio PIDS),
  `core/fec/rs_batch.py` (parity test against `rs.ReedSolomon` for UAT's codes), `core/dsp/ofdm_rx.py`,
  `core/dsp/correlate.py`, `core/dsp/_util.py` (one FFT-length rule for both backends, section 3),
  `core/dsp/dsss.py` (ATSC's fold-bin tables on the device and cached; the `bincount(weights=)` nondeterminism; the
  `_prefix_max` loop), shared by ATSC and 802.11b, so neither family package edits it.
- **F1 Bluetooth**: `bluetooth_classic`, `bluetooth_le_data`, `bluetooth_le`, `ble_beacons_trackers` (stage files),
  `core/ble/*`, `core/fec/window_code.py`, `core/dsp/recent.py`. Needs S1 (front ends) and S2 (CRC by length).
- **F2 Cellular**: `nr_fr1_dl`, `lte_downlink`, `lte_m`, `lte_ul`, `nr_ul`, `core/nr/*`, `core/lte/*`,
  `core/fec/polar.py`, `core/fec/lte_bch.py`, `core/fec/viterbi.py` (ConvCode), `core/seq/*`, and the use of
  `core/memo.py` (LTE-M must run after the LTE batch, or read its results directly; the memo holds 8 per source). Needs
  S2 (tail-biting Viterbi, OFDM helpers).
- **F3 Broadcast**: `atsc_tv`, `fm_broadcast`, `hd_radio_fm`, `noaa_weather_radio`, `eas_same_afsk`, `core/dsp/vsb.py`,
  `vsb_eq.py`, `nrsc5.py`, `same.py`, `same_audio.py`, `afsk.py`, `core/fec/atsc.py`, `core/fec/nrsc5_pids.py`. Needs S2
  (`dsss.py` tables, `viterbi_batch` for PIDS).
- **F4 Wi-Fi**: the eight Wi-Fi ids, `core/wifi/*`, `core/fec/convcode.py`. Needs S2.
- **F5 Land mobile and paging**: `p25_phase1`, `dmr`, `pocsag`, `flex`, `core/fec/p25_fec.py`, `bptc.py`, `golay.py`,
  `hamming.py`, `bch.py`. Needs S1 (`fsk_front_end`, `paging_fe`). Its decodes stay on the host.
- **F6 Aviation and IoT**: `mode_s_adsb_1090`, `uat_978`, `dect`, `ieee802154_oqpsk`, `itron_ert`, `core/fec/uat_fec.py`,
  `core/fec/crc.py` (DMR's stage 3 reads it; F5 does not edit it). Needs S1 and S2 (`rs_batch`).

**Order.** P0's signatures, S1 and S2 first and in parallel (S1 and S2 do not touch each other's files; P0 waits for 6B).
Then F2 (starting with `nr_fr1_dl`), F1, F3 (ATSC verify first: the table cache is mechanical), F4, F6, F5, in that
order of value if they cannot all run at once. Within F2 the uplinks come last: large, and no gain until rewritten.
The trivial hoists can go in with the first commit of each family: `le_phy.py:230` (F1), ATSC's `segment_time` per
field and per packet (F3), Itron's per-hit `hit_events` (F6), POCSAG / FLEX / DMR per-burst percentile reads (F5 via S1).

### 6. Per-waveform details

Measured numbers are in the summary table and `p8a/table_synth.md`, `p8a/table_real.md`; read sites are from the four
family readings (`p8a/static/A_bluetooth_iot_aviation.md`, `B_wifi.md`, `C_broadcast_lmr_paging.md`, `D_cellular.md`),
spot-checked against the measured read sites.

**Shared front ends (S1), what every burst waveform pays.** The FSK / burst front end (`core/dsp/fsk.py:58-89` and its
hand-copied variants in `core/ble/adv_phy.py:65-91`, `le_phy.py:122-145`, `bluetooth_classic.py:188-216`,
`uat_978.py:96-133`, `mode_s_adsb_1090.py:100-111`) hard-codes one row (`st[None, :]`, `.reshape(1)`, `[0]`) and makes
10–12 host reads per call: `runs` / `nonzero` (`segments.py:50-51`), the boolean-mask scatters of `pad_ragged`,
`compact` and `run_labels` (`segments.py:241,258,82-83`: the measured top read sites of 15 waveforms; each mask's count
must reach the host) and their `int(count.max())` sizing (`:234,252`), `segment_median` (`:215`), the PSD centroid's
`to_host(n)` (`sync.py:51`), `psd_welch`'s `isfinite` check per chunk (`spectral.py:132`). `lowpass_taps`
runs SciPy `firwin` on the host on every call (`filters.py:358-362`). `slice_all_phases` loops over 4–10 phases
(`sync.py:149`) and its result is recomputed by stage 3 (BLE, beacons, BR/EDR, DECT, UAT, POCSAG, FLEX).

**Bluetooth (F1).** `bluetooth_le` / `ble_beacons_trackers`: the beacons verifier repeats the LE front end and search on
the same cut, then a second (hits, 2080) gather (`stage2_verify/waveforms/ble_beacons_trackers.py:36-59`); the dedupe in
`adv_phy.search` is O(n²) host Python (`adv_phy.py:101`). `bluetooth_le_data`: the per-packet device read at
`le_phy.py:230` (hoist `valid` to the host once); the pass-1 gather of every preamble-like match (`le_phy.py:191`; 9.9 MB on
0.2 s of noise, 24 MB per real call); two rates in a Python loop (`stage2_verify/waveforms/bluetooth_le_data.py:187-197`).
`bluetooth_classic`: verify is front end + window-code search (already integer and on the device through
`window_code.integer_xp`); the demodulator loops per LAP with device gathers and a read per LAP (`_edr_stats`,
`stage3_demod/waveforms/bluetooth_classic.py:273-287`) and per packet in Python (`unfec23` per 15-bit block `:160-186`,
CRC-16 per payload `:189-196`): one gather of all payloads, FEC(15,10) by syndrome table over (P, blocks, 15) and CRCs
grouped by length. Determinism: the hit dedupe tie-break `(n_err, -margin)` compares float32 margins
(`stage2_verify/waveforms/bluetooth_classic.py:292`).

**Cellular (F2).** `nr_fr1_dl`: `front_end` / `search` take (B, N) (rows must share fs, fc, band, length) and
`decode_rows` decodes all rows' PBCH in one polar batch; fix the grid length (`ssb.py:228`) per row; `refine` holds
(C, 336, 127) complex64, ~22 MB per row per grid (memory sets the rows per call); the polar decoder runs on the host
below 256 codewords (`pbch.py:128-130`). `lte_downlink`: `lte_candidates` copies the whole extract to the host
(`stage2_verify/waveforms/lte_downlink.py:184`) and `spectral.scipy_welch_twosided` cannot take device arrays
(`np.asarray` at `spectral.py:170`); `search` copies the 1.92 MSps record to the host (`:412`) and `_cell` is NumPy;
the demodulator's PBCH chain is host NumPy end to end (TBCC by `ConvCode`, 12 decodes per frame, `lte_bch.py:168`):
large. `lte_m` consumes the LTE results. `lte_ul` / `nr_ul`: `rs_scores` per width and chunk builds index and Rayleigh
tables on the host and uploads them (`uplink_rx.py:553-562`), `comb_scores` uses `scipy.special.betainc` on the host,
`allocation_hypotheses` and `best_per_symbol` are host loops; lte_ul and nr_ul build the same 15 kHz front end twice
(`search_pusch(fronts=)` exists, unused); not row-invariant (4.2). Determinism: NumPy's default `argsort` is not stable
and CuPy's is; `ssb.py:367` sorts exact zeros (harmless to the bound, changes indices).

**Broadcast (F3).** `atsc_tv` verify: `dsss.fold_phase` builds W ≈ 21.5 M fold bins on the host three times per front end
(`dsss.py:520-525`, from `vsb.py:328,358`), plus the half mask (`vsb.py:349-351`), the matched-filter tables
(`vsb.py:280-283`, ~147 MB per call) and the Hann window (`vsb.py:134-136`): ~830 MB uploaded per 1 s window, none
cached; `field_events` reads twice per field sync (`stage2_verify/waveforms/atsc_tv.py:62-63`). Demod: the trellis
`viterbi_rows` step loop (`core/fec/atsc.py:141-161`, 608 forward and 608 backward steps of ~7 launches; 22 199 launches
on a 35 ms case, 175 104 on the real 0.13 s window) needs a kernel like `viterbi_batch`'s; the RS Berlekamp-Massey loop
(`rs_batch.py:123`) is fixed-cost; `packet_events` reads twice per passing packet; `equalize` uploads host index tables
per chunk. Batched rows work (B = 32: 21x). `fm_broadcast`: the DSP goes through `signal_of` already (the earlier
"SciPy `upfirdn` on the host" was the host path, not host-only code); `front_end` fails on two rows; needs per-row
`_line` and `_rds_bits` and both pilot branches by mask; the RDS chain decode stays on the host. `hd_radio_fm`: rows
work for verify but are not invariant (4.2); the demodulator's per-block loop (`nrsc5.py:526-576`) and the host Viterbi
(`nrsc5_pids.py:88-119`) should become one block batch and `viterbi_batch` (K = 7, n = 3, soft values negated).
`noaa_weather_radio` and `eas_same_afsk`: batched entry points exist and agree (EAS by 1e-3 at B = 32); small.

**Wi-Fi (F4).** All eight verifiers loop over up to 16 channel centres in Python (`ofdm_verify.py:150`); the shared front end
`ppdu.front_end` is xp and (E, N)-batched, but after it the verify layer copies every field one by one to the host
(`Ppdus.host` `ppdu.py:265-267`, `ofdm_verify._h` `:196-197`; 13 to 50 reads per cut, every SIG key for HT/VHT/HE/EHT)
and pools all rows (one fc, batch-total `n_phy`). `_service_check` runs once per distinct L-SIG rate with a read each
(`ppdu.py:319-341`). DATA decode (`psdu.decode`, ag, HT, AWDL, NAN) loops over (kind, rate, GI) groups, copies the
descrambled bits one byte per bit (`psdu.py:154`) and checks each FCS with a Python table CRC (`mac.py:126-140`;
`mac.fcs_ok_batch` exists for equal lengths). The front-end cache `ofdm_verify._CACHE` keys on the cut array (FIFO 4):
with more than four centres the next verifier recomputes the front end, and a stacked batch would miss it.
`wifi_80211b_dsss` is large: `dsss_burst.receive` (`:408-498`) runs a pass loop whose next rows depend on headers read
back, every rx call reads back 17 per-row arrays and the payload bits (`:369-371`), and the PPDU table is Python.
Determinism: `ppdu.py:409` sorts keys that are expected to tie with NumPy's unstable default sort; float32 thresholds on
backend-order sums (`ppdu.py:199,211,384`, `detect.py:106-109`); `xp.bincount(weights=)` on fractional periods uses float
atomics on CuPy (`dsss_burst.py:155`, `dsss.py:526`), whose sums depend on thread order.

**Land mobile and paging (F5).** P25, DMR, POCSAG and FLEX sit on the single-row FSK front end (S1). DMR takes a device
percentile per burst plus a read (`stage2_verify/waveforms/dmr.py:119-139`) and its demodulator copies the whole (10,
n_sym) soft array to the host (`stage3_demod/waveforms/dmr.py:244`); POCSAG's `soft_at` copies 8 800 float64 per hit and
rate (`stage2_verify/waveforms/pocsag.py:113`); POCSAG and FLEX demodulators recompute `phases_soft`. The frame decodes
(BCH(63), trellis, Golay, Hamming, BPTC, RS(12,9), BCH(31,21)) are pure Python on a few hundred soft values per frame and
5–35 frames per second per channel: they stay on the host; gather only each hit's window on the device.

**Aviation and IoT (F6).** `mode_s_adsb_1090`: candidates and ~960 samples per message go to the host
(`stage2_verify/waveforms/mode_s_adsb_1090.py:171,220`); parity is a Python bit loop per message (`crc.poly_remainder`)
while `gf2.poly_remainder_batch(bits, 0x1FFF409, 24)` exists; the `argsort(-level)[:20000]` (`:162`) is unstable on NumPy
above 20 000 candidates. `uat_978`: `_rate_fit` builds an `np.outer` of 161 rates per hit on the host (`:171-186`); the
demodulator gathers (3·hits, 4416) float32 (21 MB at 400 hits) and decodes RS in Python (`RsBatch` would do it, after a
parity test for UAT's codes). `ieee802154_oqpsk`: `find_sync_bank` is single-row (3-D `nonzero`), (hits, 8192) chips to
the host, `crc16_kermit` in Python. `itron_ert`: `hit_events` slices, sums and reads per hit (`:264-266`); `kbest =
argmax(eye)` over 32 clock offsets of float32 sums (`:176`) is a near-tie on the eye plateau. `dect`: small once S1 lands.

### 7. What I could not measure, and what was not run

- **The live loop on device arrays.** The live replays were timed with today's host arrays only. Switching them needs the
  scheduler's window source to serve `extract_device`, a hook I did not write; the stress-capture comparison (2.3) is
  the device measurement.
- **Quiet-machine timings.** Every timing was taken while phase 6B's and wave 3A's suites ran (CPU idle 0.55–0.79). The
  GPU was not otherwise used by my runs while timing, but I cannot see other processes' GPU use (`nvidia-smi` fails).
  Ratios are good to perhaps ±30 %; counts and results do not depend on load.
- **Real emissions for every waveform.** Replayed real calls exist for 17 waveforms from the stress captures and for
  DMR, P25 and FLEX from the sweep looks; NR downlink, 802.15.4, Itron ERT, Mode S and SAME only as calls that did not
  verify, and POCSAG not at all (it did not verify on paging 929). DECT, UAT and EHT have no real emission here; NOAA
  verifies only on the X410 VHF look (491.52 MSps, 2 GB per look), which I did not run.
- **Batched demodulators** other than ATSC `decode_window` (per row of a batched front end), NR `decode_rows` and SAME
  `decode_search`: none exist to measure.
- **GPU kernel time against launch time.** The seconds are wall time with the device synchronised; I did not separate
  time spent in kernels from host time spent launching them (Nsight could, per call; not done per waveform).
- **The `bincount(weights=)` nondeterminism** (Wi-Fi 802.11b and ATSC fold, float atomics on fractional periods) is from
  reading; no repeated call in my runs gave a different result (1 944 timed repeats on test cases, 156 on real emissions,
  every one equal to its first call).
- **A duplicate first test-case run.** My first `synth` run was restarted after I found that repeated calls hit result
  caches (BR/EDR and LE-data `RecentResults`, the Wi-Fi front-end cache); stopping it killed only its shell, so the old
  process ran to the end alongside the new one. For every (waveform, case) the later record is kept (`table` does this);
  I checked that the kept records of the affected waveforms are the new code's (full launch counts, non-zero repeat
  times). The timings of waveforms after FM in that file were taken with two of my processes on the GPU.

### 8. What the other two packages' work will invalidate

- **Phase 6B** (rewriting parts of the stage base classes and the packet demodulators): the contract (section 4) is
  written against `main`'s `Verifier.verify` / `Demodulator.demod` (the carrier loop, the `"error ..."` handling at
  `stage2_verify/base.py:255-256` and `stage3_demod/base.py:211-212`) and has to be placed on 6B's version; P0 should
  start after 6B merges. The per-call counts, timings and hot spots of the demodulators 6B rewrites (which ones I do not
  know; the Bluetooth and Wi-Fi packet decoders are the candidates) are invalid for them afterwards; re-run
  `audit_gpu_stages.py synth --waveforms <ids>` and `bench`. The tool itself only wraps `verify`, `demod`, `verify_iq`
  and `demod_iq` by name, `cascade.run_stages`, `apply_ladder`, `add_box_labels` and `CaptureIQ.extract`; if 6B
  renames any of them the hooks need the new names.
- **Wave 3A** (adding waveforms): its waveforms are not measured here. `synth` covers any registered waveform with a test
  transmitter automatically; `bench` needs pinned rows for the captures they appear in. Shared front-end changes it makes
  (`core/dsp/fsk.py`, `segments.py`, …) would shift the S1 numbers.
- Nothing in either package changes the measurements of waveforms they do not touch.

### 9. Files

- `tools/audit_gpu_stages.py`: the tool (sub-commands above; `table` renders every JSON-lines file it writes).
- `tests/test_audit_gpu_stages.py`: 5 host tests and 3 `gpu` tests of the tool (8 passed with the GPU; 5 passed and 3
  skipped with `NACW_TEST_GPU=0 NACW_BACKEND=numpy`).
- This report. Measurements, logs, the rendered tables (`table_*.md`) and the notes of the four family read-throughs:
  `p8a/` (`static/*.md`, `NOTES.md`).
- No stage figure was regenerated: nothing in this package changes what is labelled on any capture.
- Suites: only the tool's own test was run (above); no repository code changed, so the other suites are unaffected.
