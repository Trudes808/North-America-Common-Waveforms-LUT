## W2-B cellular report: nr_fr1_dl, lte_m, lte_ul, nr_ul

The engine's polar reliability table is the real 3GPP one (checked against srsRAN in phase 3E), not a stand-in, so nr_fr1_dl can confirm.

### What is confirmed on real captures
**NR SS/PBCH blocks.** 0.1 s windows of the sweep looks. Every cell below passed the PBCH CRC-24C in at least 2 SSBs that agree on MIB, SFN and frame timing. The SSB period was 20 ms in every case.

| Cell | Numerology | SSB index set | SSB centre | Look, SFN, k_SSB, pdcch-ConfigSIB1 | Integrity |
|---|---|---|---|---|---|
| n77, PCI 319 | 30 kHz, case C, L_max 8 | {2} | 3809.278 MHz (GSCN 8061, +1.6 kHz) | C-band look: SFN 514, k_SSB 0, 182, not barred | 5 SSBs, 100.7 bits |
| n77, PCI 319, second carrier | 30 kHz, case C | {2} | 3709.919 MHz (GSCN 7992) | k_SSB 22; SFN 514 in the C-band look, 300 in the CBRS look | 80.9–100.7 bits |
| n41, PCI 72 | 30 kHz, case C | {2, 3} | 2506.949 MHz (GSCN 6267) | SFN 470, k_SSB 0, 197 | 195.4 bits |
| n41, PCI 72 | 30 kHz, case C | {2, 3} | 2606.549 MHz (GSCN 6516) | SFN 224, k_SSB 14 | 179.7 bits |
| n71, PCI 810 | 15 kHz, case A, L_max 4 | {0} | 631.350 MHz (GSCN 1578) | SFN 98, k_SSB 10, 100 | 100.7 bits |
| n5, PCI 809 | 15 kHz, case A | {0, 2} | 874.850 MHz (GSCN 2186) | SFN 940 (25 MSps look) / 68 (50 MSps look), k_SSB 4, 114 | 100.7 / 58.7 bits |
| n25, PCI 272 | 15 kHz, case A | {2, 3} | 1938.149 MHz (GSCN 4845) | SFN 334, k_SSB 0, 160 | 4 SSBs agree, 75.4 bits |
| n25, PCI 358 | 15 kHz, case A | {1} | 1938.149 MHz (same SSB frequency) | SFN 334 | 3 CRC passes agree |

- All SSB centres sat within 2 kHz of the GSCN raster, so the receiver LO error is under about 0.5 ppm.
- The pipeline (`nacw classify --attempt-decode`) confirmed PCI 319 on 2 tracks of the CBRS look and 1 track of the C-band 3700–3900 look.
- **3.45 GHz look (3400–3600 MHz):** no SSB found, and an independent time-domain PSS scan of every GSCN agreed.
- **AWS and 700 MHz downlink:** no NR SSB.
- **Probable weak cell, not verified:** PCI 383 at 1959.85 MHz. It has one strong SSB of two (log10 Pfa −10.2) and its CRC fails.

**LTE-M.** The MIB comes from lte_downlink's own decode, reused through the registry; the PBCH-repetition test is new.
- **PCI 319, 751 MHz, 50 RB, 4 ports:** schedulingInfoSIB1-BR 7, PBCH repeated (160 symbol pairs, median correlation 0.989, log10 p −11064). Confirmed, 155.4 bits.
- **PCI 208, 739 MHz, 50 RB:** schedulingInfoSIB1-BR 13, no repetition. Confirmed, 156.4 bits.
- **PCI 95, 731.5 MHz, 25 RB:** schedulingInfoSIB1-BR 4. Its MIB passes in only 2 frames (21.7 bits), so it is verified, not confirmed (log10 Pfa −6.5).
- **Not LTE-M (MIB says 0, no repetition):** PCI 340 at 889.0 MHz, 476 at 1977.5 MHz, 245 at 2115.1 MHz.
- PCIs 255 and 403 were not located in this session.

**Uplinks (VERIFIED is the ceiling).**
- **700 MHz uplink:** lte_ul verifies 16 of 27 tracks in the cascade. The group-hopping pattern gives back PCI 208 (40 of 40 slots).
- **850 MHz uplink:** nr_ul verifies the NR uplink, consistent with band n5 DSS.
  - Stress capture: 126 tracks, all 2- or 3-RB CP-OFDM DM-RS combs at 824.76–833.1 MHz.
  - Sweep looks: 33, 3 and 4 tracks, measured before the 2-RB fix described below.
- **Real downlink boxes:** 81 boxes, 0 false verifications by either uplink verifier.

### Not finished
- **LTE-M uplink is not verified.** On its own it is an LTE PUSCH. I found 0 runs of repeated ≤6-RB subframes in the 26 verified 700 MHz uplink boxes (0.3 s each).
- **LTE-M on the downlink:** TDD PBCH repetition (Table 6.6.4-2) and SIB1-BR decoding are not done. TS 36.213 Table 7.1.6-1 is not used: the catalog marks it unverified and I had no second source.
- **NR:**
  - SIB1 (CORESET#0, PDCCH, LDPC) is not attempted.
  - L_max 64 is not supported.
  - Case B (30 kHz in n5 / n66) is searched but has no synthetic test.
  - Missed-SSB limit: an SSB whose transmitter is weaker than the box's dominant OFDM signal and not time-aligned with it can be missed. The n25 cells were found in a 10 MHz box but not in a 20 MHz one; a second timing hypothesis recovers only some of these cases.
- **Uplinks:**
  - PRACH is not implemented, and PUCCH is only counted.
  - 1-RB LTE PUSCH is not verifiable.
  - NR CP-OFDM is not claimed in TDD bands.
- **Pipeline cost:** lte_m runs before lte_downlink in the five FDD downlink entries, so a cell without LTE-M pays for the LTE work twice (no result sharing between the two waveforms).

### Commits (branch wave2b-cellular, `git log ba6e17b..HEAD --first-parent`, not pushed)
| Commit | Content |
|---|---|
| 0f090be | Generalised registry tests; the `overlaps` declaration |
| 08cc7dc | lte_ul + nr_ul + `nacw/core/lte/uplink*.py`, `nacw/core/nr/uplink.py` (opus sub-agent; I re-ran its tests) |
| 5dee420 | nr_fr1_dl |
| ed85b22 | Merge of main d5568b2 |
| 548c743 | nr_fr1_dl stage-1 entries and tests |
| 5064cf9 | lte_m |
| 0f6cb3f | NR second timing hypothesis; bench |
| d6de5ac | Batched PBCH decode |
| cf683b0 | Scrambling cache |
| 4e0f223 | lte_m bound |
| c7d9e40 | Real-capture re-pin |
| e0119f5 | nr_ul 2-RB fix |
| c04df4d | Synthetic re-pin |
| c15bb18 | test_alternatives |
| d362be8 | 850 UL re-pin |
| 7859429 | Merge of main eeb3176 |

In the last merge I took main's test_registry.py, test_library.py and test_alternatives.py. The baselines are main's files with only my rows put back; no row was changed by both.

### Tests
- **Merged tree 7859429, NumPy:** 1109 passed, 78 skipped (GPU), 424 deselected.
- **GPU parity:** 22 passed (test_stages_gpu for the 4 ids, plus the uplink engine).
- **Slow negative sets, merged tree, every pair involving my 4 ids in both directions, including the 4 broadcast ids, plus 25 noise seeds each:** 142 passed.
- **Data tests:** test_wf_nr_fr1_dl 2, test_wf_lte_m 3, test_wf_lte_ul 1, all passed before the merge.
- **New test files:**
  - tests/test_wf_nr_fr1_dl.py (14 fast + 2 data)
  - tests/test_wf_lte_m.py (6 + 3)
  - tests/test_wf_lte_ul.py (8 + 1)
  - tests/test_wf_nr_ul.py (5)
  - tests/engines/test_uplink.py (14)

### Per waveform
**nr_fr1_dl**
- **Verifier:** the carrier's symbol grid at 15 / 30 kHz (CP timing and fractional CFO, two timing hypotheses, a 15 kHz-shifted grid at 30 kHz). PSS sub-block pre-detection picks 64 candidates per grid. Then SSS (336) and PBCH DM-RS (8) are tested coherently against the PSS channel phase.
- **Bound:** the PSS is not counted, because its m-sequences are cyclic shifts of each other. Each candidate's p is t(1+ln 1/t), with t = 336(1−c_sss)^126 × 8 P(Beta(2,60) > F_dmrs) (exact Beta tails). The cell bound is min_k[k log10(N_cand p_(k)) − log10 k!] + log10 K. Verification needs ≤ −4 and at least 2 SSBs with N·p ≤ 1e-2.
- **Measured on noise:** 150 records (30 kHz configuration): 0 verified, lowest bound −2.65, 6.7 % at or below −1. 150 records (15 kHz configuration): 0 verified, lowest −2.47, 9.3 % at or below −1. Real non-NR boxes: 73, 0 verified.
- **Demodulator:** CRC-24C (polar SCL-8) in at least 2 agreeing SSBs, worth 24 n_ok − log2 C(8 n_tried, n_ok) bits. For example 5 of 5 SSBs gives 100.7 bits.
- **Depth and encryption:** D4. Encryption: none at the PHY (the MIB is broadcast).
- **Minimum SNR for 90 %:** −5 dB verified, −5 dB confirmed.
- **Speed (50 ms, 10 MHz carriers):** CuPy B=32: verify 30.6 em/s (TDD 30 kHz) / 20.2 em/s (FDD 15 kHz), demod 1005 / 1230 em/s. NumPy B=8: verify 2.7 / 1.6 em/s, demod 708 / 968 em/s (other jobs were using the CPU).

**lte_m**
- **Verifier:** lte_downlink's verifier plus its MIB with schedulingInfoSIB1-BR ≠ 0, or the PBCH repetition of TS 36.211 6.6.4.
- **Bound:** max(the LTE PSS-fold bound, the LTE-M property bound). The property bound is 2^−(net MIB bits), or the repetition test's exact Beta(M, 47M) tail.
- **Demodulator:** lte_downlink's MIB claim (16 n_ok − log2(12 C(F, n_ok) × cells × carriers)) with SIB1-BR ≠ 0.
- **Depth and encryption:** D4. Encryption: none at the PHY.
- **Minimum SNR for 90 %:** −5 dB verified, 0 dB confirmed.
- **Speed:** verify 3.8 em/s CuPy, 5.2 em/s NumPy (dominated by the LTE stages). The demodulator only reads the verifier's result.

**lte_ul**
- **Verifier:** PUSCH DM-RS pairs 7 symbols apart on every allocated subcarrier, against all 60 base sequences.
- **Bound:** Erlang tails over every segment, allocation, label and form; detail in `false_alarm` of nacw/stage2_verify/waveforms/lte_ul.py.
- **Measured:** 300 + 200 noise records, the foreign waveforms and 81 real downlink boxes: 0 verified.
- **Demodulator:** no check exists, `ok` always False, 0 bits. Depth D1. Encryption "not read" (the grant and RNTI are needed; ciphering happens at PDCP).
- **Minimum SNR for 90 % verified:** 5 dB.
- **Speed (sub-agent's bench):** verify 46.3 em/s NumPy / 29.4 em/s CuPy; demod 232 / 133 em/s.

**nr_ul**
- **Verifier:** comb DM-RS slot patterns of Table 6.4.1.1.3-3 at 15 and 30 kHz. The DFT-s-OFDM form adds the low-PAPR sequence. The CP-OFDM comb form runs only in FDD uplink bands and now needs at least 2 RB.
- **Bound:** Erlang tails, every class counted; same measured rates as lte_ul.
- **False verification I found and fixed:** in the 189-capture synthetic run, nr_ul claimed random 15 kHz OFDM data as a 1-RB 30 kHz comb (log10 Pfa −4.8). With the 2-RB rule, 120 such records give 0 verifications.
- **Demodulator:** as lte_ul (D1, `ok` False, encryption "not read").
- **Minimum SNR for 90 % verified:** 5 dB before the fix. After it, the 10-trial curve reads 1.0 at 5–10 dB, 0.8 at 15 dB and 0.9 at 20–30 dB, which gives 20 dB under the "every higher step ≥ 0.9" rule.
- **Speed:** verify 10.2 em/s NumPy / 7.3 em/s CuPy.

### Broadcast pairs (your request), 5 seeds at 20 dB per pair
Every pair between my 4 ids and atsc_tv, hd_radio_fm, noaa_weather_radio and eas_same_afsk, in both directions (plus each broadcast id against lte_downlink): 0 verified and 0 demodulator passes.
- **nr_fr1_dl on ATSC:** best cell log10 Pfa between −0.7 and 0.0.
- **lte_m on ATSC:** the parent LTE PSS fold gives log10 Pfa 0.0, and the best SSS z is 2.7–3.5 (6 is required).
- **atsc_tv on LTE and NR frames (nr_fr1_dl, lte_m, lte_ul, nr_ul, lte_downlink):** not verified in any trial.

### Baselines re-pinned (against main eeb3176)
- **Stage-1 columns:** 0 differences on every re-run.
- **Ties:** none of main's tie rows (21 Bluetooth in the real captures, 5 LMR in the synthetic set) is touched; all are unchanged.
- **Real, n320_cell700_downlink:**
  - Tracks 40 and 41 (PCI 208, 319): confirmed LTE → confirmed LTE-M.
  - Tracks 18–22 (PCI 95): verified LTE → verified LTE-M.
  - The rest only gain decode attempts.
- **Real, n320_cell850_uplink narrow:** 126 tracks newly verified NR uplink (102 were signal, 24 candidate).
- **Synthetic (189 captures re-classified):** 39 rows change only in decode_attempts / decodable. Scores are unchanged: 163 exact, 2 parent, 5 tie, 18 signal, 0 wrong, 1 none.
- These pins come from my own `nacw classify` runs with the same arguments as the tests; I did not re-run test_real_captures / test_lut_synthetic under pytest after the merge.

### Catalog constants that were wrong or missing
- **nr_fr1_dl, the most valuable finding:** the record does not mention TS 38.211 5.4. The gNB restarts the carrier phase every symbol, and the on-air cells failed the CRC until each symbol got its own phase; synthetic data had passed. The test transmitter now models this.
- **nr_fr1_dl payload:** the Rel-19 text makes the last payload bit the Type0-PDCCH repetition bit; the catalog and srsRAN call it reserved.
- **nr_fr1_dl, settled items:** the "20 ms SSB period" assumption is confirmed on all 6 cells. Case C L_max 8 (n77, n41) and case A L_max 4 (n71, n5, n25) are confirmed on air.
- **nr_fr1_dl, minimum SNR:** catalog −3 dB, measured −5 dB (synthetic).
- **lte_m:** the record cites 6.6.4.1 (MBMS-dedicated cells); BL/CE repetition is 6.6.4, Table 6.6.4-1. "Downlink indistinguishable except PBCH repetitions" is wrong: PCI 208 runs LTE-M without repetition, and the MIB field is the indicator.
- **lte_m, minimum SNR:** catalog −10 dB, measured −5 dB verified / 0 dB confirmed.
- **nr_ul (sub-agent):** "same construction as LTE" holds only for M_ZC ≥ 36. NR has its own 6/12/18/24-length tables, and the DFT-s-OFDM DM-RS is M/2 long on a comb.
- **One source only:** the NR M_ZC = 30 formula and the CP-OFDM DM-RS c_init.
- **Confirmed on air:** LTE group hopping with c_init = floor(PCI/30).
- **lte_ul / nr_ul minimum SNR:** catalog 0 dB, measured 5 dB.

### Files
- `nacw/core/nr/ssb.py`, `nacw/core/nr/pbch.py`, `nacw/core/lte/lte_m.py`, and the uplink files in `nacw/core/lte/` and `nacw/core/nr/`.
- The four ids in stage2_verify / stage3_demod / synth.
- `tools/bench_cellular.py`, `tools/bench_uplink.py`.
- The `waveforms:` lists of the cell_* entries and cbrs_3550.

Scans and logs are in /tmp/claude-1072903897/s/319337503655/scratchpad/w2b/ (real/, cascade/, synth_report/). Nothing of mine is still running.
