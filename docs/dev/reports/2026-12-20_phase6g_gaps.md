## Phase 6G report: why the stage figures stop short, on the real recordings

I looked at all eight items on the real recordings. Five of them were real defects and are fixed: items 3, 4, 7 and 8, plus one in item 5. In items 1 and 2 the signals are not in the recordings, and item 6 is what the stations actually transmit.

**Branch:** `phase6g-gaps` in `/home/sat3737/Documents/NACW-LUT-phase6g-gaps`. HEAD is `73ce540`; main `9dc6037` (box labels) is merged at `4a4fb4d`. Nothing is pushed, the tree is clean, and nothing of mine is still running.

**GPU:** not run. Another package's test held the GPU for the whole final hour, so the batch-cupy engine and the GPU parity tests are missing.

**Commits** (first parent; each fix has its test in the same commit):

| commit | item | what |
|---|---|---|
| 6af3bde | 3 | Stages whose signature needs more time than the analysed part of a recording get their band from the whole recording |
| 1d9452c | 7 | nr_ul test transmitter draws at least 2 RB |
| 11e20a8 | 4 | Base mechanism: a box over several channels reports every channel that verifies; ATSC uses it |
| 26e5916 | 8 | Wi-Fi OFDM uses that mechanism (needs 11e20a8) |
| 30490ab | 5 | File mode no longer skips a stage on the stage-1 SNR |
| 4565f3f, 4a82541, 33fad99 | — | Re-pins made before the merge; the merge replaced them |
| 4a4fb4d | — | Merge of main |
| 6c9e2e8 | — | Re-pin on the merged tree, with the box columns and box summary |
| 73ce540 | — | Figures |

To merge one fix without the others, its rows have to be re-pinned again. I can split 6c9e2e8 per fix if you want that.

### 1. ADS-B / DME: nothing is in the recording. Not a defect.
- **Mode S at 1090 MHz** (4 MHz cut, whole second): 26 preamble candidates and 0 messages that pass the pulse-position test. The best candidate has 21 of 56 bits valid, where chance gives about 15. The verifier's documented noise rate is about 28 candidates per second, so this is noise. The demodulator alone finds 0 CRC passes.
- **Pulse levels:** the highest half-chip energy is 10.3 dB above the floor. Three samples exceed 10 dB, each 0.08 µs long.
- **Whole band, 1078.5–1101.5 MHz:** no 1 ms × 96 kHz cell rises 3 dB above its own median; the highest is 2.9 dB, on a CW spur at 1099.99 MHz.
- **DME:** none. In 1 MHz channels with 2 µs smoothing there are 0 pulse pairs at 12, 30 or 36 µs, and no peak above 6.8 dB.
- **Why no candidate and no stages:** 265 of the 267 boxes are "unknown" class with median SNR −6.1 dB, so they are detector boxes on noise. The other two are CW spurs at 1080.02 and 1099.99 MHz.
  - Seven boxes over 1090 MHz did reach Mode S through the fixed-channel rule. They were skipped because their SNR was under the verifier's 6 dB.
  - Since item 5's fix the verifier runs on them and finds nothing; that capture's rows are unchanged.
- **Figure:** unchanged; 267 unlabelled is correct.

### 2. ISM 900: there are no ERT frames in the band. No defect; inputs for the next wave below.
- **Which labels have a stage 2:** only ISM_900MHz_device, whose record lists `itron_ert`. The pipeline ran it on 34 tracks: 29 candidates and 5 `signal` rows. None of them were skipped.
- **The 5 ERT_meter tracks (920.01–923.15 MHz, SNR −4.5 to −0.2 dB):** run directly on those channels, nothing clears floor + 8 dB in the 90 kHz cut. The burst finder therefore treats the whole second as one burst, and there is no Manchester-valid sync word.
- **Whole band:** the ERT verifier swept over 902–928 MHz in 60 kHz steps (433 cuts) finds 0 Manchester-valid packets. The best raw sync hit has a Manchester share of 0.094 against the 0.75 needed. Real bursts above floor + 8 dB are at 910.55 MHz (LoRa, 23–25 dB), 913.9 MHz (15 dB), 921.1 MHz (12 dB) and 923.2–923.75 MHz (14–16 dB).
- An IDM meter (sync 0x16A31C) would also be caught, because it is within 2 errors of the SCM+ sync.

**What in this band has no stage 2, and what would verify it:**
- **LoRa_US915** (1 track, 910.54 MHz, 20.6 dB, measured chirp rate 3.2e7 Hz/s ≈ SF9 at 125 kHz, 142 ms burst): dechirp over the BW and SF hypotheses. Look for ≥6–8 identical up-chirps on one bin, the two sync-word symbols and the 2.25 down-chirps; bound on symbols agreeing among 2^SF bins. Stage 3: header checksum and payload CRC-16. 910.5 MHz is uplink channel 41. This one is the easiest win.
- **RFID_reader** (4 tracks, near the noise): EPC Gen2 reader commands on a CW carrier. Verify the Query preamble timing (delimiter, data-0, RTcal = data-0 + data-1, TRcal) on the 500 kHz hop raster 902.75–927.25 MHz. Stage 3: CRC-5 on Query, CRC-16 on other commands.
- **ISM_900MHz_device** (19 tracks, median −2.2 dB): needs per-family verifiers:
  - Wi-SUN SUN-FSK: preamble plus SFD, FCS;
  - Z-Wave at 908.42 / 916 MHz: preamble, start-of-frame 0xF0, checksum or CRC-16;
  - 802.11ah HaLow: training fields, SIG CRC-4;
  - proprietary hopping meters: hop pattern and symbol rate only.
- **spur_comb_1MHz** (41 tracks): these are pure CW lines, 7–22 Hz wide at 7.3 Hz resolution and 8–43 dB above the local floor. They are spaced about 1 MHz apart but irregularly (29 kHz rms off a regular grid), so they are not an exact reference comb. A CW test (line width, constant amplitude) would say "unmodulated carrier", not which device.
- **Figure:** unchanged.

### 3. NOAA Weather Radio: defect, fixed (6af3bde)
- **Cause:** the pipeline analyses at most 64 Mi samples of a recording, which is 0.137 s of the X410's 491.52 MSps second. The NWR verifier needs 0.2 s, so it skipped every cut, and its message wrongly said "box centre not on a channel".
- **More time does verify it.** On the 162.400 MHz station:

| window (s) | 0.137 | 0.2 | 0.3 | 0.5 | 1.0 |
|---|---|---|---|---|---|
| constant-envelope pairs agreeing | 18/33 | 23/49 | 34/74 | 48/125 | 90/251 |
| noise bound (log10) | | | | −5.8 | −8.4 |
| verified | no | no | no | yes | yes |

  The first 0.3 s hold no loud voice frame.
- **Without `--split-wide`:** the 2.4 and 5.3 MHz boxes over 162.4 MHz get no NWR candidate from stage 1. That is by design; splitting is how a narrow channel inside a wide box is reached.
- **Fix:**
  - `CaptureIQ.whole()` reads the recording to its end with a bounded cache.
  - `Emission.extract_cached(min_s)` cuts the band from the whole recording when the analysed part is shorter than the stage's minimum. A window given explicitly (live detections, snippets) is never extended.
  - The verifier and demodulator base classes pass their minimum, and a cut that is still too short now says so.
  - The NWR and SAME demodulators take their verifier's minimum.
  - `split_capture` shares the per-channel cache between sub-channels.
- **Result on the X410 VHF look:** sub-channels 22.0, 23.0 and 24.0 go from candidate to NWR verified (log10 Pfa −5.0, the channel-plan floor). 162.475 and 162.5 MHz stay unverified, and none of the other 373 rows changes.
- **Cost:** SAME on X410 looks now also reads the whole 2 GB file, about 10 s per cut on NumPy.
- **Tests:** `tests/test_long_signatures.py` (8 pass, including a data test on the real look; all of them fail on the old code).
- **Figure:** `stages_file_wave2.jpg`, X410 panel now reads "20 sub-channels: 0 / 3 / 15 / 2" (was 0 / 0 / 18 / 2), with the 162.4 MHz label in the verified colour. In `--box-levels` mode the lanes do not draw sub-channels.

### 4. ATSC 499–531 MHz: defect, fixed (11e20a8)
- **Cause:** the ATSC verifier already listed every TV channel the box covers by at least 3 MHz, but `Verifier.verify` stopped at the first one that verified.
- **Fix (base mechanism, opt-in per waveform with `all_channels`):**
  - Every channel is tried. The events of the verified channels are merged, and an emission seen in two cuts is counted once.
  - The merged bound uses the search size of every channel tried, so any subset still carries the penalty of the whole search.
  - The result lists each channel with its own bound in `measurements["channels"]`.
  - Stage 3 decodes each verified channel and merges the checks.
  - The cascade's cache key for such waveforms is all of the box's channels.
- **Track 50 now reads:** "3 channels verified (521 MHz log10 Pfa −429.0, 515 −1472.5, 527 −832.3), log10 Pfa −2562.5 over the 3 searched". Label, level and confidence are unchanged.

**Each station on its own channel** (equalised MER is measured on the known sync symbols; 0 of 12,802 RS packets decode on any station):

| MHz | PN511 agreement (1 s) | pilot dB | clock ppm | equalised MER dB | verified at 0.1 / 0.3 / 1 s |
|---|---|---|---|---|---|
| 503 | 51.6 % | −2.8 | — | — | no / no / no |
| 509 | 52.1 % | 0.1 | not tracked | 0.7–0.9 | −5.8 / −24.6 / **no** |
| 515 | 77.7 % | 11.6 | −0.42 | 3.7–3.8 | yes / yes / −1472.5 |
| 521 | 65.4 % | −7.6 | −0.40 | 3.2–3.3 | yes / yes / −429.0 |
| 527 | 71.2 % | 11.9 | −0.44 | 2.5–2.8 | yes / yes / −832.3 |

- **Is anything cheap being left on the table?**
  - Verification: yes, a little. 509 MHz verifies on 0.1 s and 0.3 s windows but not on 1 s, where the clock is lost. Retrying shorter windows when the full one fails would catch it, but no detector box covers 509 MHz. I did not build it.
  - Decoding: no. MER does not change with the window (0.1–1 s) and the clock estimates agree, so the linear clock model is not what limits the three strong stations. They are about 11 dB short of the roughly 15 dB 8-VSB needs.
- **Figure:** the HDTV panel looks the same (one verified box). The three stations appear in the row's `verified_by` text.

### 5. Open BR/EDR | LE ties on 2.4 GHz: one defect, fixed (30490ab)
- **Cause:** stage 1 measures a box's SNR against the spectrum beside it. Inside a Wi-Fi channel that reference is the Wi-Fi network, so strong Bluetooth packets measured 0 dB or less and the verifiers' SNR gate (BR/EDR 3 dB, LE 6 dB) skipped them.
- **Fix:** in file mode no stage is skipped on the stage-1 SNR; each stage's own search and bound decide. Live mode and `--band-evidence` keep the gate.

**The seven Bluetooth tie rows of the 100 MSps capture** (the figure counted six open plus one at verified). Region levels are each own region's mean against the band's median over time.

| track | stage-1 SNR | own regions | before | now |
|---|---|---|---|---|
| 112 | −5.9 | 0–19 dB | all Bluetooth stages skipped | BR/EDR confirmed: 2 own packets of 5 (log10 Pfa −20.9), 73.8 bits |
| 211 | −1.4 | 2–20 dB | all Bluetooth stages skipped | BR/EDR confirmed: 8 own packets of 26, 252.7 bits |
| 106 | −8.7 | 11–21 dB | skipped | open: BR/EDR verified in band only (0 of 3 own packets); LE data 2 own packets, log10 Pfa −3.3 |
| 118 | −7.2 | 5–9 dB | skipped | open: BR/EDR 0 of 2 own; LE data 1 own packet, no bound |
| 122 | −281 | −0.4 and 15 dB | skipped | open: BR/EDR 0 of 7 own; LE data 0 own |
| 81 | 11.0 | 3–21 dB | stages ran | open: BR/EDR no sync word in 27 bursts; LE advertising not on a channel; LE data owns 4 of the channel-11 link's 8 packets but with fewer than 2 distinct PDUs, no bound (link verified in band, −13.5) |
| 153 | 18.5 | 3–27 dB | stages ran | open at verified: LE data own 6 of 209 (−5.0, 17.5 bits, needs 24); BR/EDR own 1 packet (−7.9, 0 bits) |

- **What would settle the rest:**
  - 81: two distinct own PDUs on the link's CRC init. The box (238 kHz deviation, 66 µs bursts) looks like LE 1M empty PDUs.
  - 106, 118, 122: their own bursts carry no BR/EDR access code and one or two LE packets, so they would need more own packets.
  - 153: one more own LE data PDU, or applying the majority-of-boxes rule inside a tie, which phase 2C does not do.
- **Rows changed:**
  - 100 MSps capture, 88 rows:
    - 7 rows to BR/EDR confirmed: 9, 15, 112, 128, 129, 203, 211;
    - 5 rows to BR/EDR verified: 26 (was a candidate) and 50, 121, 194, 214 (were `signal`);
    - 76 rows change their `in_band` column only.
  - Narrow capture: 10 rows change their `in_band` column only.
  - The other seven captures and the full synthetic set: no change.
  - Open ties on the 100 MSps capture: 7 → 5.
- **Test:** a scene's BR/EDR boxes given a stage-1 SNR of −6 dB confirm in file mode and stay skipped in live mode.
- **Figures:**
  - 100 MSps panel: tracks 56 confirmed / 34 verified / 36 candidate or tie (4 ties) / 143 unlabelled; main had 48 / 29 / 44 (6 ties) / 148. Boxes 598 / 417 / 686 / 268; main had 519 / 425 / 722 / 303.
  - Sweep Wi-Fi ch1 look: BR/EDR on 4 more tracks.

### 6. HD Radio identity: the stations transmit it. No defect, no change.
- The station-ID message, 10/10 and 9/9 CRC passes, gives facility ID **21** for both 90.5 and 95.5 MHz, on both the stress capture and the sweep a week later.
- Public FCC records give 66573 for 90.5 and 66489 for 95.5; the 92.5 MHz station sends its correct FCC ID (19223).
- The field layout (10 + 3 + 19 bits, bit order reversed within bytes) matches the open-source nrsc5 decoder.
- It is not leakage: the stations are 5 MHz apart, and 95.5 MHz carries different messages (no call-sign PDU) and a different MER.
- So both exciters broadcast a placeholder facility ID. Neither station is identified by it; only 90.5 is identified by its call sign.

### 7. NR uplink detection curve: the test transmitter, fixed (1d9452c)
- On the curve's own seeds, 40 per SNR step from 5 to 30 dB: all 16 one-RB draws failed, and all 224 draws of ≥2 RB verified.
- The 2-RB rule deliberately refuses 1-RB allocations, so the curve was just the share of ≥2-RB draws at each step, not a function of SNR. The verifier was not getting worse.
- **Fix:** the transmitter draws at least 2 RB; a 1 becomes a 2 and the random stream is otherwise unchanged.
- **Curve now:** −5 dB 0.0, 0 dB 0.2, 5–30 dB 1.0.
- **Tests:** 1-RB allocations are never claimed (the documented limit), and the curve's seeds verify from 5 dB (fails on the old transmitter).
- nr_ul negative sets: 63 passed.

### 8. A Wi-Fi box over two channels: defect, fixed (26e5916)
- **Track 157:** one 44 MHz box over channels 6 and 11 (2437 and 2462 MHz) transmitting at once.
  - The verifier tried only the four channels nearest the box centre (2452 / 2447 / 2457 / 2442 MHz).
  - It stopped at 2447 MHz, where the 2 PPDUs belong to a device at other times.
  - None of the box's own PPDUs were on that channel, so under own-evidence attribution it fell to `signal`.
- **Fix:** the five OFDM generations (ag, n, ac, ax, be) use `all_channels` and try every channel in the box.
- **Track 157 now:** 4 channels verified; 4 own PPDUs (3 on 2462, 1 on 2437 MHz) and 3 own frames with a good checksum, 77.6 bits net. Result: WiFi_2.4GHz/OFDM confirmed.
- On that capture no PPDU passes in two of the overlapping 5 MHz-raster cuts (13 cuts checked).
- **What I edited, for reconciling with the box-labels package's second round:**
  - in `nacw/core/wifi/ofdm_verify.py`, only the channel loop of `verify_emission` and a new constant `MAX_CENTRES_ALL = 16`; `channel_centres` is unchanged;
  - in the five verifier classes: `all_channels`, `search_constants` and `centres()` using `MAX_CENTRES_ALL`;
  - in the five demodulator classes: `all_channels` and `centres()` using `verified_channels()`.
- 802.11b DSSS, NAN/P2P and AWDL keep the first-channel search.
- **Caveat:** the merged demodulator result takes payload and encryption from its first channel. For track 157 that is 2447 MHz, not its own frames.
- **Live replay (NumPy, before and after, under different machine load):** the Wi-Fi entries are the same (2 OFDM, 4 DSSS, NAN, AWDL, all confirmed), and one entry carries a merged result. The other totals differ with load, so I did not regenerate the live figure.

### Re-pinned rows (6c9e2e8, on the merged tree, legacy engine)
116 rows of `tests/data/real_regions_ladder.csv` change, plus the box summary of three captures:
- **HDTV, track 50:** `verified_by` only (item 4). In the box summary, 17 of its 775 boxes are now labelled from their own events.
- **100 MSps, 105 rows:**
  - track 157 (item 8);
  - the 88 item-5 rows;
  - 16 rows whose box columns alone change: 34 53 90 99 114 125 131 144 155 168 176 179 192 201 210 219;
  - box columns also change on 14 of the item-5 rows.
- **Narrow 2.4 GHz, 10 rows:** `in_band` only.
- Every other pinned column was checked unchanged by `tools.evaluate_box_labels`.
- Decode summaries are re-pinned with their rows; they hold counts only, no LAP values. Wi-Fi rows keep theirs empty.
- No network names or addresses are in any pinned file, figure or this report.

### Suite counts
| suite | tree | result |
|---|---|---|
| Fast suite (NumPy, GPU tests off) | merged | 1520 passed, 98 skipped, 0 failed |
| Real captures, legacy (all 9 + data-root) | merged | 10 passed |
| Real captures, batch-numpy (all 9) | merged | 9 passed |
| Real captures, batch-cupy | — | **not run (GPU occupied)** |
| Negative sets, atsc / Wi-Fi OFDM ×5 / NWR / SAME pairs and noise | before merge | 446 passed |
| Negative sets, nr_ul | before merge | 63 passed |
| Box-level negative sets | merged | 67 passed |
| Synthetic set, 189 captures, legacy, `nacw classify` compared with the pinned rows | merged | 0 of 188 rows differ, including box columns |

- The synthetic pytest wrapper and its batch engines were not run.
- The cupy cases of `test_long_signatures` were skipped.
- Timings were taken at load averages of 15–74 and are not meaningful.

### Files changed (against main 9dc6037)
- `nacw/core/capture.py`, `nacw/core/types.py`
- `nacw/stage2_verify/base.py`, `nacw/stage3_demod/base.py`
- `nacw/pipeline/cascade.py`, `nacw/pipeline/subchannels.py`
- `nacw/core/wifi/ofdm_verify.py`
- ATSC and five Wi-Fi verifier and demodulator files; NWR and SAME demodulators
- `nacw/synth/waveforms/nr_ul.py`
- Tests: `test_long_signatures.py`, `test_all_channels.py` (new), `test_own_evidence_scene.py`, `test_wf_nr_ul.py`
- `tests/data/real_regions_ladder.csv`, `tests/data/real_boxes_summary.csv`
- `docs/figures/stages_file_{stress,sweep,wave2}.jpg`

### Not finished
- All GPU runs.
- Item 4: shorter-window retry for weak stations (509 MHz) not built; stations are reported in the row text, not as separate rows or boxes.
- Item 5: five ties remain open.
- Item 2: no new verifiers, per the brief.
- Live figure not regenerated.
- The X410 `--box-levels` panel does not draw sub-channels in the lanes.

Scratch (runs, scripts, logs): `/tmp/claude-1072903897/s/319337503655/scratchpad/p6g/`. Figure renderer: `/tmp/claude-1072903897/s/319337503655/scratchpad/p6g/runs/render_merged.sh`.
