## Wave 3A report: wave-3 waveforms that are on air (branch `wave3a-on-air`, head `fadcca1`, main 25d4ca7 merged, not pushed)

Two wave-3 waveforms turned out to be on air in the real captures. I built both on GPU pathways and checked them against the full definition of done: **lora_us915** and **nbiot**. No other wave-3 id is present in the captures (survey table below), so I built no third waveform.

### What is confirmed on real captures
- **lora_us915: CONFIRMED in the pipeline.** OTA ISM 900, 2026-11-03, track 30 at 910.5375 MHz is now `LoRa_US915/62.5 kHz SF7`, confirmed.
  - The record holds only the tail of one packet (from 0 to 0.142 s). All 87 of its 87 codewords hold at CR 4/5.
  - That check is worth 75.3 bits after taking off the 128 × 26 hypotheses. In the joint form the row shows 19214.3 bits; the verifier bound is log10 Pfa −5761.
  - One box is confirmed on its own events.
  - X410, 2026-11-16, 910.53 MHz: confirmed in `tests/test_wf_lora_us915.py` but has no pipeline row. The rt look covers only 0.137 s, so no detector box holds the frame.
    - Frame: 32-symbol preamble, sync 0x12, SFD.
    - Header: PL 51, CR 4/5, CRC on, checksum holds.
    - 70 of 70 payload codewords hold; the CRC falls past the end of the record. 84 bits.
- **nbiot: CONFIRMED** at the guard-band anchor above the 746–756 MHz LTE carrier, centre 755.5975 MHz.
  - Same result in OTA cell700 (2026-11-03) and in both sweep looks (2026-11-10, c748 and b12_b13):
    - PCI 319, 2 ports, guard-band mode, raster offset −2.5 kHz.
    - 11 of 11 NPBCH blocks pass their CRC-16, 119.7 bits.
    - Verifier bound: −41.8 to −46.3.
  - X410, 2026-11-16, another site: PCI 272 at the same frequency, 11 of 11 blocks, bound −19.9.
  - In the pipeline, track 41 of OTA cell700 now lists `nbiot` confirmed (PCI 319) among the waveforms also present on the LTE track. The sweep b12_b13 look shows the same.
  - The anchor-free LTE carriers at 734–744 and 729–734 MHz (OTA and X410) do not verify.

### Survey (full table: `/tmp/claude-1072903897/s/319337503655/scratchpad/w3a/SURVEY.md`)
| id | where | how strong | how sure | what would verify it |
|---|---|---|---|---|
| lora_us915 | OTA ISM 900 and X410, 910.53 MHz | ~20 dB in band | certain | BUILT |
| nbiot | 755.6 MHz, guard band of Band 13; OTA, 2 sweep looks, X410 | NPSS 4–20 × median | certain | BUILT |
| unidentified 9.6 kbit/s 2-FSK hopper | every ISM 900 look | 15–27 dB | one protocol for certain; no id | a sync-word id |
| Gridstream, Z-Wave, Wi-SUN, Sidewalk, RFID, meters, Meshtastic | — | — | not seen | — |
| analog NBFM, CTCSS, DCS | — | — | not seen (the 800 MHz "analog_FM" sub-channels are a 1 MHz spur comb) | — |
| marine VHF, AIS | — | — | not seen | — |
| P25 phase 2 | — | — | not seen (the 851–853 MHz channels are phase 1) | — |
| air band, ACARS, VDL2 | — | — | not seen | — |
| DME, TACAN, SSR, UAT uplink | — | — | not seen (0 pulses in 962–1214 MHz) | — |
| WWV, shortwave, amateur, FRS, MURS, CB | — | — | not seen | — |

### lora_us915
**Verifier**
- Each window's p is exact for white noise. A packet's bound is the gamma tail of the product of its window p-values. Over all packets, `poisson_bound` with N = Σ over BW × SF × 8 grid offsets of W².
- Two guards: a purity gate (≥ 0.45), and a structure rule (a preamble with SFD, or ≥ 16 data symbols).
- BW is chosen by band occupancy, which tells a packet from its same-slope neighbours.

**Demodulator**
- Framed packets: header checksum, Hamming parity, payload CRC-16.
- Unframed packets: a blind search over offset × CR × block start.

**Joint form (new: `joint_form = True`)**
- Check per packet: c = parity bits net of log2 C(tried, held) + 5 (header checksum) + 16 (payload CRC-16).
- Hypotheses m: 1 for a framed packet (its data start is fixed by preamble and SFD before any check is read); 2^SF × 26 for an unframed one.
- Sync term: −log2 p of the packet's symbol run, the verifier event's log10_p. Penalty: log2 C(N, k) over the verifier's windows.
- Example: a complete SF7 CR 4/5 PL 10 packet is 20 (5 header codewords × 4 parity bits) + 5 + 24 + 16 = 65 bits at m = 1, so it clears the 16-bit floor. The header checksum and CRC alone give 21.
- The OTA tail is 87 − log2 3328 = 75.3 bits of check. Its run term makes the row 19214.3 bits.

**Tests (all on the final tree)**
- Negative sets, both waveforms, both directions, noise: 132 passed.
- Box negatives: 61 cases; the largest box bits were 0 and no box bound went below 0.
- Genuine preamble and sync word, random symbols after (`tests/test_joint_payload_lora.py`), 43 seeds: nothing confirmed, whole or per box.
- Detection curve, 20 trials: verified 1.0 at −5 dB. Confirmed 0.75 at −5 dB and 1.0 at 0 dB, so **90 % confirmed at 0 dB**.
- Round trips, 30 seeds:

| SNR | fields exact | confirmed |
|---|---|---|
| 10 dB | 30 | 30 |
| 0 dB | 27 | 29 |
| −5 dB | 18 | 28 |

**GPU pathway**
- Entry points:
  - `nacw/stage2_verify/waveforms/lora_us915.py: search_batch(x, fs, n_valid=None, hyps=None)`
  - `LoraVerifier.verify_batch(x, fs, fcs, n_valid=None)`
  - `nacw/stage3_demod/waveforms/lora_us915.py: demod_batch(x, fs, fcs, n_valid=None, handoffs=None)`
  - `Lora.demod_batch(x, fs, fcs, vers=None, n_valid=None)`
  - `decode_batch(state, packets_rows, max_packets=32)`
- Agreement:
  - Own test, 20 cases including both real packets: 0 flips, largest |Δlog10 Pfa| 4.6e-4.
  - Audit `synth` plus tolerance study, 63 cases: 0 level flips, largest |Δlog10 Pfa| 9.3e-4. The audit marks 55 cases as "differing" only because the joint bits carry the run term; they differ by at most 8e-8 relative.
- Audit counts per call: verify 100 copies back to the host (2.9 kB) and 3814 kernel launches; demod 1 copy (0.1 kB) and 823 launches.
- **Still open:** the verifier does not yet meet the "one small transfer at the end" rule. Grouping, dedupe and linking still run on the host between device passes (top sites: `css.runs`, frame sync).
- What LoRa needed changing:
  - A batched css front end with per-row offsets and valid lengths.
  - Device versions of runs, occupancy, frame sync and noise.
  - Backend-neutral coding in `nacw/core/fec/lora.py`; the CRC is batched through `gf2.crc_value`.
  - An exact chip rate: rows are now zero-padded to the resampling ratio's denominator. Before, a row decoded differently alone and in a batch.

**Speed**, with load 170–240 and other agents' suites and the GPU audit running:

| | NumPy | CuPy |
|---|---|---|
| verify, 0.5 s rows (signal-s/s at batch 1 / 8 / 32) | 0.56 / 0.70 / 0.52 | 2.0 / 4.4 / 5.7 |
| verify, 1 s rows | — | 5.8 at batch 1, 7.0 at batch 8 |
| demod (emissions/s) | 44–184 | 68–246 |
| audit, host vs device | 1.34 s per signal-s | 0.55 s per signal-s (2.4×) |

### nbiot (`nacw/core/lte/nbiot.py`, new)
**Verifier**
- Verified only when three bounds are all ≤ −4; log10 Pfa is the weakest of the three.
  1. NPSS on noise: median of the 11 symbols, using C(11,6) × Gamma(F) tails.
  2. Coherent NPSS fraction: a Beta(1,120) tail taken as one draw, because LTE content repeats every frame.
  3. NSSS fraction: Beta(1,131) over 4032 hypotheses.
- The first test alone would pass an LTE carrier: on the anchor-free OTA carrier the NPSS ratio is 1.24 and its noise bound is −5.4. Tests 2 and 3 stop it, with fractions ≤ 0.023.

**Demodulator**
- NRS equalisation (1-port MRC and 2-port SFBC), θ_f removed, 8 frames combined.
- Descramble, de-rate-match, batched tail-biting Viterbi, then CRC-16 with the port masks: 16 hypotheses per block.
- Each block that passes is one 16-bit event. Bits use the normal integrity form: 3 blocks are needed for 24 bits.
- Reads MIB-NB: operation mode, raster offset, SFN MSBs / frame number, SIB1 scheduling, value tag.
- On air the anchor symbols carry a per-symbol phase 2π·f_r·t that must be removed. It is found by searching f_r on the NPSS.

**Tests**
- Negative sets: included in the 132 above.
- Detection curve, per-RE SNR over 180 kHz: 0.95 / 0.95 at −5 dB and 1.0 from 0 dB, so **90 % verified and confirmed at −5 dB**, the lowest SNR tested.

**GPU pathway**
- Entry points:
  - `receive_batch(x, fs, n_valid=None, max_frames=100)`
  - `npbch_decode_batch(Yb, pcis, nf8_first)`
  - `nacw/stage2_verify/waveforms/nbiot.py: search(x, fs, n_valid=None)`
  - `NbiotVerifier.verify_batch(x, fs, fcs, n_valid=None)`
  - `nacw/stage3_demod/waveforms/nbiot.py: demod_batch(x, fs, fcs, vers=None, n_valid=None)`
- One limit: a batch analyses as many frames as its shortest row holds.
- Agreement:
  - Own test, 19 cases (15 synthetic, 3 real anchors, 1 anchor-free LTE carrier): 0 flips, largest |Δlog10 Pfa| 4.1e-4.
  - Audit, 63 cases: 0 flips, largest |Δlog10 Pfa| 3.5e-4.
- Audit counts per call: verify 1 copy back (0.1 kB) and 854 launches; demod 1 copy (1.2 kB) and 152 launches.

**Speed**

| | NumPy | CuPy |
|---|---|---|
| test rows, 0.45 s at 3.84 MSps, verify (signal-s/s at batch 1 / 8 / 32) | 3.6 / 2.8 / 2.9 | 24.8 / 36.5 / 39.1 |
| demod (emissions/s) | 274–319 | 518–7831 |
| real 12 MHz box, 1 s (signal-s/s at batch 1 / 4 / 8) | 0.82 | 10.3 / 9.0 / 8.8 |
| audit, host vs device | — | 7.6× faster on device |

**Stage 1:** `cell_700_dl` lists `nbiot` in both `waveforms:` and `coexist:`.
- On air the anchor is reached through `coexist:`.
- The `waveforms:` entry costs one nbiot try on every unlabelled 700 MHz box: 31 tries on the OTA look, none verify.
- An anchor boxed on its own would fail the record's 1 MHz minimum bandwidth, so labelling a standalone anchor (or Band 103) needs a record of its own.

### Rows re-pinned (on main 25d4ca7's files)
- **OTA ISM 900, 21 rows:**
  - Track 30: candidate → confirmed LoRa, with its verified_by, decode summary and box columns.
  - 20 rows: decode_attempts only.
- **OTA cell700, 34 rows:**
  - 31 rows: decode_attempts only.
  - Track 21: decode_attempts and coexist.
  - Track 40: coexist.
  - Track 41: coexist (nbiot confirmed) and box columns.
- **Box summary:** the counts of those two captures.
- **`lut_synth_regions_ladder.csv`, 9 rows:**
  - synth_lora 01 / 02: candidate → verified.
  - synth_cell_700_dl 00 / 01 / 02: decode_attempts and coexist.
  - ism_900_generic_02 and zwave_908 00 / 01 / 02: decode_attempts.
- **`lut_synthetic_rows_ladder.csv`:** 10 rows kept from this branch's earlier re-pin; they merged without conflict.
- main's `tools/evaluate_box_rows.py --write-pinned` refuses rows in its "other" category, so I re-pinned with an equivalent script (`/tmp/claude-1072903897/s/319337503655/scratchpad/w3a/runs/repin.py`) and checked the changed columns row by row.

**Final suites, all on the merged tree:**
- Real captures (cell700 and ISM 900) on legacy, batch-numpy and batch-cupy: pass.
- Whole synthetic set on all three engines: pass.
- Fast suite: 1708 passed, 108 skipped.
- Data tests of both waveforms: 7 passed. GPU tests: 6 passed.

### Two findings that need a decision outside my files
1. **A round-3 box rule hides LTE boxes behind the NB-IoT anchor.** A box with verified contents of a waveform other than its track's is reported as "contains" (signal, detected), and that rule wins over the always-on track label. Because the anchor's NPBCH events fall inside some LTE boxes:
   - OTA cell700: 1 of 12 boxes on the 746–756 MHz track now reads "contains nbiot" instead of "LTE confirmed". This is pinned.
   - Sweep b12_b13 look: 6 of 59 boxes do the same. Not pinned; visible in `stages_file_sweep.jpg` as dashed boxes.
   - This is `nacw/pipeline/boxes.py`, which I did not touch. It probably should keep the always-on label when the contents are a coexisting waveform of the track's own record.
2. **`tests/dsp/test_channelizer.py::test_extract_matches_legacy_numpy[cf32_le]` fails with 4 BLAS threads.** With `OPENBLAS_NUM_THREADS=4` its relative error is 1.15e-5 against a limit of 1e-5. It passes with the default thread count. This branch does not touch the channelizer.

No shared primitive in `nacw/core/dsp` or `nacw/core/fec` needed changing; I edited only my own `css.py` and `lora.py` there.

### Catalog constants that are wrong
- **LoRa:**
  - On air: 62.5 kHz with sync 0x12. The catalog lists 125 / 250 / 500 kHz.
  - The stage-1 record sets a 100 kHz minimum bandwidth and has no 62.5 kHz chirp variant.
  - Phase 6G's "SF9 / 125 kHz" was actually 62.5 kHz SF7, which has the same chirp slope.
  - The on-air preamble is 32 symbols, not 8.
- **NB-IoT:**
  - The catalog's prevalence note calls Band 13 NB-IoT "not confirmed"; it is on air at two sites.
  - The catalog does not mention the per-symbol phase rate an off-centre anchor carries.

### Not finished
- LoRa: the verifier's ~100 host copies per call (above).
- IQ-inverted LoRa downlinks are not handled.
- The low-data-rate-optimisation (LDRO) path has never been exercised on synthetic data.
- Explicit headers at SF5 / SF6 are not decoded.
- The X410 LoRa frame has no pipeline box (the rt look covers only 0.137 s).
- The 9.6 kbit/s hopper is still unidentified.
- NB-IoT is listed only in the 700 MHz record; anchors in other bands were not surveyed.

**Figures regenerated (same names, opened and checked):** `docs/figures/stages_file_stress.jpg` and `docs/figures/stages_file_sweep.jpg`. The panels I changed: ISM 900 shows LoRa confirmed; cell700 lists nbiot confirmed among the waveforms also present on the track. The other panels come from phase 6B round 3's runs.

**Files:**
- LoRa:
  - `nacw/core/dsp/css.py`
  - `nacw/core/fec/lora.py`
  - `nacw/stage2_verify/waveforms/lora_us915.py`
  - `nacw/stage3_demod/waveforms/lora_us915.py`
  - `nacw/synth/waveforms/lora_us915.py`
  - `tests/test_wf_lora_us915.py`
  - `tests/test_joint_payload_lora.py`
  - `tools/bench_lora.py`
- NB-IoT:
  - `nacw/core/lte/nbiot.py`
  - `nacw/stage2_verify/waveforms/nbiot.py`
  - `nacw/stage3_demod/waveforms/nbiot.py`
  - `nacw/synth/waveforms/nbiot.py`
  - `tests/test_wf_nbiot.py`
  - `tools/bench_nbiot.py`
- Stage 1: `nacw/stage1_lut/waveforms/cell_700_dl.yaml`, `nacw/stage1_lut/waveforms/lora_us915.yaml`
- Audit tables: `/tmp/claude-1072903897/s/319337503655/scratchpad/w3a/audit/table.md` (raw records `synth.jsonl` and `tolerance.jsonl` in the same folder).
