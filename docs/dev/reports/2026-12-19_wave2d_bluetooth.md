## W2-D Bluetooth report

Worktree `/home/sat3737/Documents/NACW-LUT-wave2d-bluetooth`, branch `wave2d-bluetooth`. 7 commits on top of `ba6e17b`. Nothing is pushed or installed. Nothing of mine is running, and nothing was written under /srv/shared.

I applied your correction: step 3 is header / **UAP** recovery.

### Confirmed on real captures

**1. Bluetooth Classic (BR/EDR) is confirmed on every 2.4 GHz look.** That is 12 looks: the 6 OTA ism2g4 captures and the 6 sweep `n320_wifi_2g4_*` captures.
- **LAPs:** 19–32 distinct LAPs per look, 295 look-LAP pairs in total. 269 of them were seen on at least two distinct packets, which confirms them.
- **The test itself is checked on air.** The sync-word construction reproduces libbtbb's tables bit for bit. On air, hundreds of sync words match with 0 errors and normal polarity, and many repeat across channels. Their deviation medians are 127–182 kHz per channel.
- **UAP:** recovered from the HEC across packets and settled for 95 look-LAP pairs, all by packet structure. Another 31 stay two-valued ("A|B"), because CLK6 cannot be read from the header.
- **EDR:** detected on air. Header-read rates: 2 Mbit/s 203, 3 Mbit/s 26; 397 more DPSK tails whose rate could not be read.
- **No inquiry access codes and no FHS packets were seen on air.**

**2. Payload CRCs never pass on air: 0 of 2,602 trials, under both CLK6 readings.** This is the finding where real captures fail and synthetic frames pass.
- On the narrow capture I checked 23 DM1 packets: the payload-header LENGTH field matches the burst length in at most 2 of them.
- That is consistent with encryption covering the payload header and CRC. Encryption is not signalled in the baseband header, so I report it as `not read` and the payload as `unknown`.
- As a result, the depth reached on air is D3: LAP, UAP, LT_ADDR, TYPE and EDR rate. FHS decoding (BD_ADDR, class of device) works only on synthetic frames.

**3. The 2 Msym/s tracks with 470–519 kHz deviation are LE 2M connection events.**
- I added a blind LE 1M / LE 2M verifier for this: a new waveform id, `bluetooth_le_data`, in new files only. The `bluetooth_le` files are untouched.
- What they look like on air: empty PDUs 44 µs long, in central/peripheral pairs 194 µs apart (150 µs T_IFS + 44 µs), with event spacing in multiples of 1.25 ms.
- They are confirmed because distinct PDUs of one access address agree on one recovered CRCInit.
- Links found per look: 62 distinct access addresses across the 12 looks.
- Of the 53 tracks in 2400–2484 MHz with stage-1 deviation between 440 and 560 kHz: 15 now carry LE 2M (7 confirmed, 8 verified), 6 LE 1M, 9 BR/EDR, 1 beacons, and 22 have no stage-2 result.

**4. Beacon and tracker formats are confirmed on every advertising channel in view.** Summed over the looks and channels:

| Family | PDUs | Identifier, from the format definition |
|---|---|---|
| Microsoft CDP | 498 | rotating |
| Apple Find My | 268 | rotating |
| iBeacon | 208 | static |
| Apple Continuity (presence, named but not counted as a tracker) | 79–866 per channel | not read |

- Tracker advertisers per channel: 9–42, out of 58–141 advertisers. They are counted, never listed.
- Their address types are only random static and non-resolvable private.
- No Eddystone, Google Find My Device, Tile, SmartTag or Exposure Notification frames were seen. Those formats are tested on synthetic frames only.

### Not finished, most important first

1. **A track's label describes its band, not its own bursts.**
   - The cascade hands stage 2 the whole capture in the track's band. BR/EDR hops over all 79 channels and LE connections over 37, so a box can take a label from packets that are not its own.
   - Without a guard, LE advertising boxes and LE 2M boxes took the BR/EDR label on air. I now label a box BR/EDR only if it is at most 1.6 MHz wide and BR/EDR access codes are at least 10 % of the bursts in its band. This is a labelling rule, not part of the false-alarm bound.
   - `bluetooth_le_data` has no such guard, because LE links are only 2–15 % of the bursts in their band.
   - The real fix is in the pipeline, which is not mine to change: give each track's Emission its time support (t0/t1 or a burst list).
2. **LE Coded is not implemented.**
3. **BR/EDR sensitivity is limited by hard decisions:** at most 3 errors in 64 bits gives 8 of 20 verified at 8 dB. Allowing up to 6 errors is still unambiguous (the code's distance is 14) and would gain about a dB or two. Not done.
4. **`ble_beacons_trackers` reaches the `bluetooth_le` stages through the registry at run time.** There is no import and no copy, so the import-rule test passes, but lifting it out needs bluetooth_le's files too. The clean fix moves BLE's whitening, CRC and bit gather into `nacw/core/ble/`, which means editing bluetooth_le files.
5. **I edited shared test files, so these will conflict with the other wave-2 branches at merge:**
   - `tests/test_registry.py`: the exact set of twelve became "the twelve plus wave-2 ids".
   - `tests/test_library.py`: the frozen comparison cuts `waveforms:` back to the twelve phase-2A ids.
   - `tests/test_negative_sets.py` and `tests/_stages.py`: a declared `rides_on` relation. A child format is allowed to verify on its parent's frames, but its demodulator must still refuse them.
   - `tests/data/real_regions_ladder.csv`: the rows of the two ism2g4 OTA captures.
6. **Pipeline cost.** My verifiers use the box rule, so the cascade does not cache them per channel. A 2-entry band cache (`nacw/core/dsp/recent.py`) brought the narrow capture to 337 s, with results identical to the pinned rows. Earlier timings were taken under shared load (narrow 976 s, 100 MSps look 1,158 s), so they are not clean comparisons.
7. **`bluetooth_le`'s own verifier is not monotonic in SNR:** 19 of 20 verified at 5 dB, 3 of 20 at 8 dB, 20 of 20 at 10 dB. This comes from its burst finder (8 dB margin) and is inherited by `ble_beacons_trackers`. Phase 2A's 5 dB steps never sampled 8 dB.
8. **Two things on air I could not explain:**
   - Access address 0x44DF6B55, a non-advertising address with valid BLE CRC-24 structure, on advertising channel 38: 3 distinct PDUs agree, out of 72 packets.
   - 9 CRC-valid data PDUs with LLID 0. That value means unframed isochronous data in CIS, so it may be LE Audio. Not verified.

### Commits (oldest first)
| commit | content |
|---|---|
| b6beafe | Classic stages and synth; `nacw/core/fec/window_code.py` (sliding 64-bit syndrome search) |
| d5d6e76 | `ble_beacons_trackers` stages and synth; `nacw/core/ble/{adv_data,families}.py` |
| 03b6346 | Stage-1 `waveforms:` lists; registry and library tests updated |
| 5e65dce | Per-burst carrier offsets (a common centroid hid two channels on air); CLK6 settled by packet structure; EDR rate from TYPE; Classic and beacon tests |
| 08dd950 | `bluetooth_le_data` (`nacw/core/ble/le_phy.py` plus three new waveform files); BR/EDR labelling guard; `rides_on`; `tools/bench_bluetooth.py` |
| be06f8a | Pinned ladder rows of the two ism2g4 OTA captures |
| 23a2b0c | Band cache for the two blind verifiers |

### Stage 1
- `bluetooth_classic.yaml`: `waveforms: [bluetooth_classic]`.
- `bluetooth_le.yaml`: `waveforms: [ble_beacons_trackers, bluetooth_le, bluetooth_le_data]`.
- No matched field was changed. Stage-1 columns show 0 differences against `real_regions_corrected` on both OTA captures.
- Relabelled rows:
  - Narrow capture: 24 of 381. 18 to BR/EDR confirmed; 4 to LE 2M confirmed, one of them a former "~WiFi OFDM" candidate (a 2.1 MHz box); 2 LE advertising tracks now confirmed by `ble_beacons_trackers`.
  - 100 MSps capture: 81 of 269. 43 to BR/EDR, including one 1.07 MHz box at 2403.06 MHz that was labelled LE advertising; 33 to `bluetooth_le_data` (21 confirmed, 12 verified), including one former "~Zigbee" candidate box; 5 advertising tracks to beacons.
  - `decode_attempts` changed on 244 rows. The full list is in the diff of be06f8a.

### Tests run
- Quick set (`not slow and not data`, 979 collected): exit code 0 with `-x` on 08dd950. The GPU-marked tests skip there, and I did not capture the pass/skip line. After the last commit, the Bluetooth subset gave 63 passed, 1 skipped.
- Slow negative sets for my ids: 103 passed, 1 skipped (bluetooth_le on beacon frames, which are the same packets by design).
- GPU parity, short run: 5 passed.
- `test_real_captures`, all 9 captures including 100 MSps, plus the data-root test: 10 passed.
- Golden values from libbtbb: the sync word for every LAP tested, plus whitening, HEC, CRC-16 and FEC 2/3. These are checked separately for the synth (spec LFSRs) and the receiver (tables).

### Per waveform
| | bluetooth_classic | ble_beacons_trackers | bluetooth_le_data (new id) |
|---|---|---|---|
| Verifier tests | Sync word within 3 errors of a valid sync word (2^24 of 2^64: **40 check bits**), 4 phases × 2 polarities; preamble and trailer | `bluetooth_le`'s signature, by design | 8/16-bit preamble (≤ 1 error) + access address; distinct PDUs agreeing on one recovered CRCInit |
| False-alarm bound | min(N·p for one sync word; N·p·64/2^24 for an inquiry code; C(N,k)·Πp_i/2^(24(k−1)) for one LAP on k distinct packets) × 3, with p = 16·V(64,e)/2^40 and a further 2^-4 per exact preamble or trailer. One exact packet in a 2-s channel: log10 Pfa ≈ −5.6 | bluetooth_le's | Σ over AA groups of C(n_g,k)·2^(−24(k−1)), × 2 for the two rates |
| Demodulator proves (bits net) | Σ(−log2 p_i) + 24(k−1) − log2 C(N,k): two exact packets ≈ 65 bits, ≈ +45 per further packet; plus HEC agreement 8(m−1) − 5 − log2 C(k,m); plus 16 per passing CRC. On air: 123–1,027 bits per channel | CRC-24 per tracker PDU, net of tries | 24(k−1) − log2 Σ C(n_g,k) |
| Depth | D3 (payload not readable on air) | D4 | D3 |
| Encryption | not read | none at the link layer; rotating identifiers named per format | not read |
| 90 % verified / confirmed (20 trials) | 10 / 10 dB | 10 / 12 dB | 15 / 15 dB |
| NumPy, 1-s emission (verified / demodulated per s) | 1.1 / 1.0 | 0.3 / 0.3 | 0.5 / 0.5 |
| CuPy, 1-s emission (verified / demodulated per s) | 14.4 / 11.7 | 3.2 / 2.8 | 5.8 / 5.8 |
| NumPy / CuPy, 0.2-s emission (verified per s) | 3.9 / 31 | 2.1 / 49 | 1.8 / 36 |

### Negative sets
- Zero false verifications and zero false confirmations, for each of my ids, on noise (25 seeds) and on all other waveforms' frames at 20 dB, in both directions.
- Measured false-alarm rate of the BR/EDR codeword test:
  - Noise, 2.4e8 windows: 11 hits with 3 errors (the bound expects 9.1) and none with 2 or fewer (0.45 expected). No record verified; the smallest bound was −0.02.
  - BLE frames: 0 hits in 1.5e6 windows.
  - Real Wi-Fi OFDM (5180 MHz, 17 cuts of 1 MHz): 0 hits in 1.07e6 windows.
- BLE and BR/EDR never verify as each other on synthetic frames. On air, the LE advertising channels do carry hopping BR/EDR packets (0–30 per channel); the signature is reported there but the box is not labelled BR/EDR.

### Catalog constants that were wrong or needed a second source
- **"34 check bits" is 40.** g(D) divides D^63+1, so the (64,30) code contains a weight-2 word. Minimum distance 14 holds only for the Barker-constrained 24-dimensional subcode.
- **"Brute-force UAP / CLK6-1 by HEC" leaves a two-fold ambiguity.** Clock values c and c+32 imply UAP and UAP XOR a fixed pattern; a CRC or packet structure is needed to settle it.
- **"For E0 the whitened CRC structure remains" is not borne out on air** (0 of 2,602 CRC trials pass).
- **BR deviation:** most channels fit the 120–200 kHz in the record, but some piconets measure 205–235 kHz.
- **Minimum SNR:** the catalog says 12 dB for Classic; measured 10 dB.
- **Eddystone frame types:** confirmed by Google's protocol specification.
- **FMDN frame types 0x40 / 0x41:** confirmed by Google's Fast Pair extension, which now calls the network "Find Hub Network".
- **iBeacon layout:** confirmed by Sniffle.
- **Still unchecked:** the AirTag 2-s separated-mode interval.

Scratch (surveys, per-look JSON, scripts): `/tmp/claude-1072903897/s/319337503655/scratchpad/w2d/`. The per-look table is printed by `/tmp/claude-1072903897/s/319337503655/scratchpad/w2d/table.py`.
