## W2-D Bluetooth, second round: merges, re-pins, ties, and the two bluetooth_le fixes

Branch `wave2d-bluetooth` now contains main **2d164c9** (with eeb3176 and 8936d84 merged on the way). HEAD is **e49479a**, the working tree is clean, nothing is pushed, nothing of mine is running, and nothing was written under /srv/shared.

**Nothing is left failing**, with one exception that is not mine: `tests/dsp/test_channelizer.py::test_extract_matches_legacy_numpy[cf32_le]` fails only when `OMP_NUM_THREADS=4` is set, and passes with the default thread count. It is an FFT tolerance and I did not touch the channelizer.

### Commits since the last report (first parent)
| commit | content |
|---|---|
| 3848b6a | Merge main d5568b2 (phase 2C ties) |
| 683ef6b | Part 1 re-pin on 2C: 244 ism2g4 rows, 6 synthetic rows |
| ed4c897 | Item 7: the LE 1M advertising receiver moves into `nacw/core/ble/adv_phy.py` |
| 299de43 | Item 6: hysteresis burst finder for bluetooth_le, plus the 1 dB curve test |
| 74ba644 | Merge main 8936d84 (broadcast eeb3176, then phase 4S live) |
| ac1783a | ble_beacons_trackers needs a format marker; `decode_ladder.json` re-pinned |
| 0760750 | Merge main 2d164c9 (Wi-Fi, cellular, live) |
| e49479a | Final ism2g4 re-pin on 2d164c9 |

Notes on the merges:
- **Shared tests:** I took main's `test_registry.py` and `test_library.py` and dropped my WAVE2 set; main's assertions cover my ids. `test_negative_sets.py` auto-merged and keeps all three exemption rules: `overlap`, `_also` and `rides_on`.
- **Pinned files:** each is main's file plus my 2.4 GHz rows. The broadcast merge changed no 2.4 GHz pinned row, and my stages change no row outside 2.4 GHz.

### Changes beyond what you asked
- **ble_beacons_trackers now verifies only when a beacon/tracker format marker is present (ac1783a).**
  - Why: with phase 4S, the live scheduler probes the other waveforms a settled record lists. Beacons verified on BLE's signature alone and opened a second stack entry on every BLE channel, which failed `test_live_scenario`.
  - What changed: the verifier now also needs, in the de-whitened PDUs at the hits (CRC not checked), an AD structure that names a tracker family. The false-alarm bound is still BLE's.
  - Effect: plain advertising is reported as "absent". Real pinned rows are unchanged; 3 synthetic BLE rows change in `decode_attempts` only.
- **`decode_ladder.json` re-pinned for the bluetooth_le cases**, because the burst-finder fix changed them. At 10 dB the decode now gets 5 CRC passes instead of 4, and carrier offsets move by a few hundred Hz.

### Test counts (final tree)
- **Fast suite:** 1323 passed, 90 skipped (GPU-marked, `NACW_TEST_GPU=0`), 0 failed.
- **Slow negative sets** for bluetooth_classic, ble_beacons_trackers, bluetooth_le_data and bluetooth_le, against every other id in both directions: **231 passed, 1 skipped**.
  - This includes the 8 Wi-Fi, 4 cellular and 4 broadcast ids and 25 noise seeds each.
  - The skip is bluetooth_le on beacon frames (`rides_on`).
  - The Wi-Fi 802.11b DSSS pairs against BR/EDR, LE and LE data at 1 Msym/s pass with no verification or confirmation.
  - On the 8936d84 tree the same set gave 135 passed, 1 skipped.
- **Real captures**, all nine with the 100 MSps one plus the data-root test (`NACW_SLOW_REAL=1`): **10 passed** (34 min).
- **GPU parity**, short run: 5 passed.
- **Synthetic end to end:** `test_lut_synthetic` passed on 683ef6b (28 min). On the final tree I re-ran the 15 synthetic captures near 2.4 GHz; their rows equal the pinned file. I did not re-run the full 189-capture synthetic test on the final tree.

### Step 3: every row that was a tie on main
Main's tie set is unchanged by the Wi-Fi merge.

**Stress captures: 21 ties.**
- 15 settled:
  - BR/EDR confirmed, `stage3:bluetooth_classic`: 7 (100 MSps tracks 6, 34, 71, 172, 178, 232; narrow track 267).
  - LE confirmed, `stage3:bluetooth_le_data`: 4 (tracks 63 and 81 as 1M; 153 and 239 as 2M).
  - LE verified, `stage2:bluetooth_le_data`: 4 (tracks 13 and 190 as 2M; 27 and 253 as 1M).
- 6 still open, every waveform tried and none verified: tracks 106, 112, 118, 122, 139, 211.

**Sweep, six 2.4 GHz looks: 16 ties.** I compared against main's phase-2C reference run in `scratchpad/p2c/after2`, whose stress rows equal main's pinned rows.
- 9 settled, all by bluetooth_le_data: 3 confirmed (100 MSps look t114, ch1 t42, oddrate t83) and 6 verified (100 MSps t69, t84, t102; ch11 t34; oddrate t0; wide t71).
- 7 still open: 100 MSps t32 and t82; between_ch3_ch5 t2; ch11 t14; oddrate t3, t8, t13.
- One settle comes from outside the tie: ch1 t42 was a BR_EDR|Zigbee tie, and LE data (a runner-up entry) confirmed before either alternative was tried. It follows your rule that another entry's waveform settles the entry; the alternatives correctly read "not tried".

**Synthetic: 5 ties (FRS/GMRS and MURS), all unchanged.** None involves Bluetooth. The three bt_classic scenes stay `signal`, because `r_bt_classic` in `nacw/synth/scenes.py` sends random GFSK bits with no access code, so the sync-word test has nothing to find.

**`resolved_by` and `alternatives` read correctly** on every row I checked. `stage3:` appears for confirmed results and `stage2:` for verified ones. Each alternative's stage2 field lists every one of its waveforms as verified, confirmed, not verified or not tried.

**Rows where I believe the tie settled on the wrong label for the box.** In each, the band holds the waveform found, but the track's own stage-1 deviation disagrees:
| capture / track | settled as | box deviation |
|---|---|---|
| 100 MSps t6 | BR/EDR | 643 kHz (looks like LE 2M; LE data also verified there) |
| 100 MSps t13 | LE 2M, verified | 119 kHz |
| 100 MSps t239 | LE 2M, confirmed | 224 kHz |
| sweep 100 MSps t84 | LE 2M, verified | 152 kHz |
| sweep 100 MSps t114 | LE 1M, confirmed | 519 kHz |
| sweep oddrate t0 | LE 2M, verified | 181 kHz |
| sweep oddrate t83 | LE 2M, confirmed | 242 kHz |

This is the per-track time-support issue you have scoped out of this package.

### Step 4: rows labelled on main whose label or level changed
- **Stress captures:**
  - 7 rows keep `Bluetooth_LE/1M` confirmed but are now decoded by ble_beacons_trackers.
  - 1 row changes label: 100 MSps track 5 (2403.06 MHz, 1.07 MHz box) goes from `Bluetooth_LE/1M` confirmed to `Bluetooth_BR_EDR/BR` confirmed. The box sits on a hop channel next to advertising channel 37.
  - Main's five Wi-Fi confirmed rows keep their labels.
  - All the other changes are `signal` or candidate rows that gained a Bluetooth label (89 in all).
- **Sweep, against the phase-2C reference:**
  - 15 rows go from bluetooth_le to beacons with the same label.
  - **One BLE confirmation is lost:** between_ch3_ch5 track 7 (2426.4 MHz, 9.7 MHz box) is now `signal`. Details are under budget below.
  - The remaining changes are gains, plus Wi-Fi's and cellular's own rows.

### Wi-Fi and the four-try budget (ism2g4 captures re-run on 2d164c9 with the full list logged)
- **100 MSps capture:** on 0 tracks did the budget keep a Bluetooth waveform from being tried, and on 0 boxes do a Wi-Fi and a Bluetooth label compete.
- **Narrow capture:** the budget kept a Bluetooth waveform from being tried on 8 tracks.
  - Tracks 0, 1, 3, 374, 379 and 380 did not try bluetooth_classic (several of those boxes are 24–363 kHz).
  - Track 272 did not try ble_beacons_trackers, bluetooth_le or bluetooth_le_data.
  - Track 16 did not try bluetooth_le, bluetooth_le_data or bluetooth_classic.
- **The only competing box is narrow track 16** (2419.81 MHz, 2.1 MHz box, best entry `~WiFi_2.4GHz/OFDM`). Its four tries are wifi_ofdm_80211ag (skips), wifi_80211b_dsss (skips), ieee802154_oqpsk and ble_beacons_trackers. bluetooth_le_data, which confirmed LE 2M on this box in part 1, is no longer reached, and the row stays a Wi-Fi candidate.
- **The sweep row that lost BLE** (between_ch3_ch5 track 7): its tries are bluetooth_classic, which skips because the box is wider than 1.6 MHz but still uses a try, then the two Wi-Fi waveforms, which skip because a 12.5 MSps cut cannot hold 20 MHz, then 802.15.4. bluetooth_le is never tried.
- **My waveforms also use up tries when they skip:** bluetooth_classic on boxes wider than 1.6 MHz, bluetooth_le_data on boxes wider than 4 MHz.

### Part 2, item 6: bluetooth_le burst finder (299de43)
- **Cause:** one floor + 8 dB line cut packets just below it into fragments shorter than the sync word.
- **Fix:** `nacw/core/dsp/hysteresis.py` (a new file). A burst lasts while it is above floor + 4 dB, provided some point of it clears floor + 8 dB. The shared front end in `adv_phy` uses it.
- **Verified out of 20, 3 to 12 dB:**

| SNR (dB) | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 |
|---|---|---|---|---|---|---|---|---|---|---|
| before | 3 | 13 | 19 | 20 | 15 | 3 | 16 | 20 | 20 | 20 |
| after | 3 | 13 | 19 | 20 | 20 | 20 | 20 | 20 | 20 | 20 |

- Confirmed at 10 dB: 7 before, 16 after. Noise seeds verified: 0.
- **New test** `tests/test_wf_bluetooth_le.py`: 1 dB steps, slow. On the old front end it fails, with drops at 7 and 8 dB.
- **I tried a 3 dB low line first.** It gave more sync-word packets, but 5 channels lost 1–2 CRC PDUs, so I used 4 dB.
- **On-air advertising, 20 channels across the 12 looks:**
  - Sync-word packets: 8622 → 9755. Every channel rose, none fell.
  - CRC-24 PDUs: 6828 → 6894. Two channels lost one each: OTA wide ch38 145 → 144 and sweep oddrate ch38 321 → 320. The rest are equal or higher.
  - The per-channel table is in `/tmp/claude-1072903897/s/319337503655/scratchpad/w2d/ble_counts/` (`before.json`, `after4.json`).
- **Re-pins from this fix:** 7 real and 3 synthetic rows, counts only, no label changes.

### Part 2, item 7: shared BLE pieces in core (ed4c897)
- `nacw/core/ble/adv_phy.py` now holds the front end, search, the signature test, whitening, CRC-24, the bit gather and the PDU reader.
- bluetooth_le stages 2 and 3 and ble_beacons_trackers stages 2 and 3 import it; nothing goes through the registry any more. bluetooth_le keeps its old names as aliases, and `le_phy` uses the same whitening.
- **Behaviour unchanged:** the 650 ism2g4 rows and the 6 Bluetooth synthetic rows equal the pinned rows. A test checks that both waveforms' files import `adv_phy` and not the registry.

### For your reports
- **`rides_on` and `also_valid_as` are the same relation seen from two sides.** Beacons riding on bluetooth_le is the same statement as beacon frames being `also_valid_as` bluetooth_le. Now that beacons needs its marker, the extra allowance that `rides_on` gave (the child may verify on the parent's frames) is no longer used. All three rules still work.
- **Live-mode coexistence marker on the `bluetooth_le` record:** mark `ble_beacons_trackers` (formats inside the same advertising PDUs) and `bluetooth_le_data` (connections and LE 2M share the record's channels). bluetooth_classic is on its own record; its hop channels overlap the LE channels.

### Still open
- The per-track time support (out of scope).
- The four-try budget (you plan a separate fix).
- LE Coded.
- The 6-error sync search.
