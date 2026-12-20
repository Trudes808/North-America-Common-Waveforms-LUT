## W2-C Broadcast report: atsc_tv, hd_radio_fm, noaa_weather_radio, eas_same_afsk

Branch `wave2c-broadcast` in /home/sat3737/Documents/NACW-LUT-wave2c-broadcast, HEAD fd97f2a, with main d5568b2 (tie labels) merged in. Nothing is pushed and nothing of mine is still running. Two opus sub-agents built the HD Radio and the SAME/NOAA files; I re-ran all of their tests and spot-checked their real-capture results (they reproduce).

### What is confirmed on real captures
- **ATSC, K32OJ-D (RF 32, 581 MHz), 2026-11-10 sweep look 565-585 MHz.**
  - 12824 of 12824 RS(207,187) packets decode in 1 s; 4 packets needed a 1-byte correction.
  - TSID is 1 in both PAT and TVCT. Virtual channels 32.1, 32.2 and 32.3 are all named "K32OJ-D" (ATSC digital TV, programs 1-3, none access-controlled).
  - Scrambling control is 00 on all 8675 programme packets, so the payload is clear.
  - 50 PAT/PSIP sections passed CRC-32, 0 failed. In 1 s: PAT 27, MGT 13, TVCT 6, STT 3, RRT 1.
  - The STT reads 1980-03-03T03:23:40Z, so the station's clock is not set.
  - Equalised MER is 19.6 dB against the known sync symbols. Echoes: 0.67 µs at −12.7 dB and 2.96 µs at −17.0 dB.
  - The station is absent from the 2026-11-03 OTA look of the same band (no pilot, PN511 51 %).
- **HD Radio, confirmed by the Station Information Service CRC** (I re-ran these on the 24.576 MSps sweep look):
  - KUT 90.5: 10/10 PDUs, 120 bits net, MP3, long name "KUT HD1".
  - KKMJ 95.5: 9/9 PDUs, 108 bits.
  - KVLR 92.5: 5/9 PDUs, 53 bits; facility ID 19223, which matches the FCC ID.
  - KBPA 103.5: 3/9 PDUs, 29.6 bits, short name "BOB" (10 MSps look).
  - Across looks (sub-agent): KUT 4/4, KKMJ 4/4, KVLR 2/4, KBPA 1/6.
  - KLBJ 93.7 is verified only (2/10 PDUs, 18.5 bits).
  - Stations without HD (KAMX 94.7, 100.7, all other channels) do not verify: 0 of 478 channel-looks.
- **NOAA Weather Radio:** nothing can be confirmed without SAME. 162.400 MHz verifies in the X410 VHF look (2026-11-16). The N320 NWR look holds no station.
- **SAME:** no burst exists in any real look, which is expected. A 1 s look can hold at most one EOM burst (0.31 s) or one short header copy (0.89 s); a 3-copy header spans at least 4.7 s, and tests run on Wednesdays while these looks are from a Monday and a Tuesday.

### What is verified but not decoded (ATSC), and why
Every other ATSC 1.0 signal verifies, but none reaches RS. After the equaliser their MER on the known sync symbols is 2.6-6.4 dB on the N320 looks and 1-11 dB on the X410 looks, against about 15 dB that 8-VSB needs.

| look | MHz | PN511 agreement | log10 Pfa | pilot dB | MER after EQ | echo |
|---|---|---|---|---|---|---|
| sweep 499-531 | 521 | 70.7 % of 20951 | −793 | 8.0 | 2.6 | 0.33 µs −2.2 dB |
| sweep 499-531 | 527 | 76.8 % | −1407 | 15.9 | 4.0 | 0.66 µs −10 dB |
| sweep 170-220 | 177 | 94.0 % | −4226 | 12.2 | 6.4 | 0.33 µs −13.6 dB |
| sweep 170-220 | 183 | 53.1 % | −7.8 | −6.3 | 0.6 | – |
| OTA 499-531 | 515 / 521 / 527 | 77.7 / 65.4 / 71.2 % | −1472 / −429 / −832 | 11.6 / −7.6 / 11.9 | 3.7 / 3.3 / 2.8 | 515: −5 dB at 0.64 µs |
| OTA scan 100 MSps | 509 / 515 / 521 / 527 | 55.3 / 76.5 / 58.0 / 71.8 % | −17 / −683 / −49 / −451 | | 0.8-3.6 | |
| X410 UHF (0.13 s window) | 503, 509, 515, 521, 587, 593 | 63-95 % | −30 to −639 | | 1.0-11.1 | |
| X410 VHF (0.13 s window) | 177 | 82 % | −245 | 8.4 | 7.1 | |

- **SNR is the limit, not the equaliser.** On 177 MHz the in-band spectrum is only about 8-9 dB above the floor, and the equaliser reaches 6.4 dB. The LS fit trained on known symbols alone reaches about 6 dB on its own training points.
- **The weak verifications are separate signals, not adjacent-channel leakage.** I checked field-sync times: on the 2026-11-10 VHF look, 177 MHz is at 8.87 ms and 183 MHz at 18.33 ms; on the OTA UHF scan look, 503 / 509 / 515 / 521 / 527 MHz are at 19.37 / 15.94 / 2.34 / 17.02 / 5.56 ms. 183 MHz looks like a weak co-channel ATSC 1.0 under a flat, pilotless signal: 61 % agreement over 0.3 s, but only 53 % over 1 s.
- **Before the equaliser is built on all fields:** with 0.1 s and the front end's default 8-segment tracking block, 521 and 515 MHz did not even acquire segment timing. The verifier now tracks in 32-segment blocks and uses every field sync of the window.
- The `lut_sweep_2026-11-10_b` files I checked are byte-identical to the sweep's, so they add no evidence.

### Commits (first parent, ba6e17b..fd97f2a)
- 22e82d1 hd_radio_fm (sub-agent).
- e611231 noaa_weather_radio, eas_same_afsk, `core/dsp/same*.py` (sub-agent).
- 0da6d44 registry tests: the twelve ids become a subset.
- b039e98 ATSC engines: `core/fec/rs_batch.py`, `core/fec/atsc.py`, `core/dsp/vsb_eq.py`.
- d9a815c atsc_tv: the three files plus tests.
- 03c20e2 stage-1 `waveforms:` lists.
- 178cfd1 MER against known symbols, CuPy fix, `tools/bench_atsc.py`.
- aaf8aab merge of main d5568b2.
- 8a6bc81 library tests cut back to the phase-2A ids.
- 47f9599 baselines re-pinned on the merged tree.
- fd97f2a `test_alternatives`: rows a later wave settles are exempt.

### Tests (merged tree, NumPy)
- Fast set: 1031 passed, 73 skipped (GPU, `NACW_TEST_GPU=0`), 275 deselected.
- Slow negative sets for the four ids (25 noise seeds each, every pair in both directions): 112 passed.
- `test_lut_synthetic` with `NACW_SYNTH_DIR`: 1 passed (27 min).
- `test_real_captures` with `NACW_SLOW_REAL=1`: 10 passed (all nine captures plus the sweep `--data-root` test).
- GPU parity: 6 passed (the registry stage test for all four ids, the ATSC chain, the SAME engine).
- ATSC real-capture test (`data`): passed. NOAA real-capture tests: 2 passed. The HD real-capture test runs in the fast set and passes.
- Environment notes:
  - `tests/dsp/test_channelizer.py::test_extract_matches_legacy_numpy[cf32_le]` fails every time with `OPENBLAS_NUM_THREADS=4` (1.15e-5 against a 1e-5 tolerance) and passes with the default; none of my files are involved.
  - With 20 OpenBLAS threads on this loaded host a 291×291 solve took 0.6 s, against 0.45 ms with 4 threads. `tools/bench_atsc.py` sets 4.

### Per waveform
Detection SNRs are from 10 trials per point, −5 to 30 dB. I ran the ATSC and HD curves; the NOAA and SAME curves are the sub-agent's.

- **atsc_tv**
  - Verifier: the sign of all 511 PN511 symbols of every field sync in the window, at the segment-sync timing.
  - Bound: P(Bin(511·fields, ½) ≥ k) × 313 field phases × 1664 segment phases × clock hypotheses (10^8.2 for a 35 ms case, 10^9.65 for 1 s). It needs one whole field (24.3 ms); pilot, comb, parity and echoes are measured, not counted.
  - Demodulator: RS(207,187) per packet, 160 bits clean and about 26 at 10 corrections, net of log2 C(tried, passed); constant words and packets reaching outside the window are excluded; two packets are needed. K32OJ-D gives 2.05 million bits net.
  - Depth D4. Encryption read: `transport_scrambling_control` plus the TVCT access_controlled flag.
  - 90 % verified at −5 dB (the lowest tested). 90 % confirmed at 15 dB (0.9 at 15, 1.0 from 20).
  - NumPy: verify 10.7 emissions/s at B=1 and 17.0 at B=4 (35 ms each, 0.37-0.60× real time); decode 0.24-0.29× real time. A 1 s real window: verify 0.27×, decode 0.24× real time.
  - CuPy: verify 35.9 / 132.7 / 203 emissions/s at B=1/4/16, that is 1.26 / 4.64 / 7.11× real time; decode 148 ms per 35 ms emission (0.24×). A 1 s real window: verify 0.80×, decode 1.10× real time.
- **hd_radio_fm**
  - Verifier: cyclic-prefix timing on the sidebands only, then DBPSK reference subcarriers against the known system-control transitions (15 checks per block and subcarrier). Bound: binomial tail × 1.74·10^7 hypotheses. Each sideband is verified separately; PSMI and block count are read.
  - Demodulator: SIS CRC-12 at 12 bits per PDU, net of log2 C(blocks, passed); three PDUs make 24 bits.
  - Depth D3. Encryption read: the SIS Access bit (all public on air). Payload: proprietary.
  - 90 % verified at 10 dB, 90 % confirmed at 15 dB.
  - NumPy: verify 78 / 44 per s (B=1/8), demod 29 / 16 per s. CuPy: verify 209 / 403 / 436 per s (B=1/8/32), demod 49-51 per s.
- **noaa_weather_radio**
  - Verifier: constant envelope over the whole window, deviation 0.5-6.5 kHz, voice-band audio, vetoes against digital FSK, on the 7 channels.
  - Bound: exact on noise, P(Bin(K, 0.2) ≥ k), floored at 10^-5 because other analog NBFM voice on the channel passes every test; this is stated in `false_alarm`.
  - Demodulator: no check without SAME (D1, not ok). With a SAME header it confirms at D3.
  - Encryption: not read (no indicator exists).
  - 90 % verified at 10 dB; never confirmed, as the synth carries no SAME.
  - NumPy: verify 64 / 221 per s (B=1/8). CuPy: 99.5 / 878 / 2008 per s (B=1/8/32). The demodulator parses on the host at 20,000-87,000 per s.
- **eas_same_afsk**
  - Verifier: the preamble tail plus ZCZC or NNNN, 60 checked bits with at most 4 errors. Bound: (2Np)^k/k!, p = 10^-12.3.
  - Demodulator: header grammar 158.5 bits (any-length bound) plus repetition bits (Chernoff bound), net of the copy groupings tried; 766-990 bits typical. An EOM only verifies.
  - Depth D3. Encryption: "none (SAME is never encrypted)", the protocol's definition rather than an indicator read.
  - 90 % verified at 5 dB, 90 % confirmed at 10 dB.
  - NumPy: verify 13.1 / 19.5 per s on 5 s cases. CuPy: 118 / 552 / 607 per s (B=1/8/32). Demod 2,500-14,000 per s.

### Negative sets
- Zero false verifications, zero demodulator passes and zero confirmations in all 112 slow cases.
- On real data: 478 non-HD FM channel-looks, 85 FM station-looks for NOAA and SAME (0 verified, no AFSK burst), and 300 noise records each for NOAA and SAME (0 verified).
- The legacy 8-VSB scenes, which have no field syncs, do not verify ATSC, and a unit test checks the same for VSB data with segment syncs but no field sync.

### Stage 1 and the pinned baselines (re-pinned on the merged code)
- `waveforms:` lists added:
  - atsc_tv on the three TV entries;
  - `[fm_broadcast, hd_radio_fm, eas_same_afsk]` on fm_broadcast;
  - `[noaa_weather_radio, eas_same_afsk]` on noaa_weather_radio;
  - `[eas_same_afsk]` on am_broadcast.
- `real_regions_ladder.csv`: one row changed level. `n320_hdtv_uhf_499-531` track 50 (a merged 17.6 MHz box) went from candidate to verified by atsc_tv at 521 MHz. 64 rows only gained decode attempts; in 3 FM rows hd_radio_fm verified behind an fm_broadcast verification of equal or higher confidence.
- Synthetic set: the three NWR scenes went from candidate to verified; their status is still exact. 13 rows only gained attempts. Scores are unchanged otherwise: 163 exact, 2 parent, 5 tie, 18 signal, 1 none, 0 wrong.
- No label or entry changed, and no tie row was touched. None of the 24 stress-capture tie rows or the 6 synthetic tie rows involves a broadcast waveform (BR/EDR, LE, Zigbee, Wi-Fi; MURS, FRS). The sweep's 16 ties are not in a pinned file and I did not rerun them; none of today's tie sets lists a broadcast waveform.
- Shared test files I changed, in the Bluetooth package's spirit:
  - `tests/test_registry.py`: the twelve become a subset.
  - `tests/test_library.py`: the frozen comparison cuts the `waveforms` lists back to the twelve.
  - `tests/test_alternatives.py`: rows settled by a later wave are skipped.
- One decision of mine: the NOAA demodulator now gives plain voice no variant. Otherwise labels would have read "~NOAA_weather_radio/voice".

### Catalog constants
- **ATSC:**
  - PSIP PID 0x1FFB (listed unverified) is confirmed by tsduck `tsTS.h` and on air.
  - TVCT repetition (unverified): 6 sections per second on K32OJ-D.
  - Pilot prominence of 11-12 dB (unverified): measured 11.6-15.9 dB, and absent (−6 to −16 dB) on some weak signals that still carry PN511.
  - The 92 reserved field-sync symbols are the PN63 continuation on K32OJ-D and inverted on the 177 MHz station (raw correlation −0.8); nothing relies on them.
  - The gr-dtv-only interleaver, trellis and randomiser constants (gr-dtv says it has no test vectors) are now confirmed by RS-clean packets on air.
- **HD Radio:**
  - The SIS CRC polynomial is wrong in the catalog and in 1020s. On air it is a 16-bit CRC, x^16+x^11+x^3+x+1, truncated to 12 bits and XORed with 0x955 (gr-nrsc5 and nrsc5).
  - The bits within each byte are reversed relative to 1020s.
  - The RF spectrum is inverted, so the input must be conjugated.
  - min_snr_db and min_capture_ms are pessimistic.
- **SAME:**
  - burst_ms [600, 5200] is wrong; bursts run 307-4116 ms.
  - The eighth bit may be 0 or 1 under 47 CFR 11.31.
  - Valid time runs up to 99 h 30.

### Not finished, and why
- **ATSC, no packets from the weaker stations:** they are SNR-limited in these looks (VERT900 antenna, gain 40-55).
  - The equaliser is linear least squares; there is no decision-feedback or trellis-aided equaliser.
  - Verification over a 1 s window loses weak stations that a 0.3 s window keeps, because the clock is modelled as linear.
  - EIT/ETT tables and ATSC 3.0 are not attempted.
- **GPU speed:**
  - Verifying a 1 s window is slower than real time (0.80×) because `dsss.fold_phase` builds 21.5-million-element fold bins on the host three times per window. Segment sync alone takes 1.5-1.9 s on the GPU. I did not change `dsss.py`, because it would collide with Wi-Fi's 802.11b work.
  - The decode of short emissions is launch-bound; a CUDA Viterbi kernel would fix it.
- **HD Radio:** P1 audio is proprietary and interleaved over 1.486 s, so it is not attempted. ALFN and P3/PX are not decoded.
- **NOAA:** the FSK vetoes are calibrated on synthetic signals only.
- **SAME:**
  - There is no real burst to test on.
  - One grammatical header copy confirms on grammar bits alone (158.5 bits). That is honest under the null hypothesis, but you may prefer to require two copies.
  - No real AM host was available.
