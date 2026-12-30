# The truth run on the integrated tree: the open data sets of this machine as test sets

Branch `integ-truth-2026-12-28`. 99 waveform ids. NumPy engine only. Not pushed; no file under `nacw/` changed. Expectations were committed before the first run: [`truth_expectations.md`](../truth_expectations.md), second edition.
State of this text: 2026-12-29. What the device still owes is named in section 8.

## 1. Are the open data sets used as test sets, and do classifier and demodulators work on them?

Yes: nine sets with known content, one command (`tools/truth_run_all.sh`), a pinned table of what must not get worse, and a test that runs a small part. One set is not used (`RadSeg`, radar: out of scope).

*Found* means the right waveform at **verified** (its signature is there) or **confirmed** (a demodulator read a frame whose check passes). Best guesses are not counted as found.

| data set | what is in it | signals given | found | of these confirmed by a demodulator | wrong names at verified or confirmed | why the rest is missed |
|---|---|---|---|---|---|---|
| **DroneDetect_V2**, all four conditions | 7 drones, 2.4 GHz | 78 files | **78** | 31 | 2, probably real devices nearby | - (channel search, no detector) |
| **T-PRIME**, one transmitter, 802.11b and g | lab Wi-Fi | 190 | **190** | 0 | 0 | the transmitted frames carry no check that passes |
| T-PRIME, one transmitter, 802.11n and ax | the same | 200 | **0** | 0 | 0 | **file mode does not ask these ids at 2.4 GHz** |
| T-PRIME, two transmitters at once | the same | 480 | 43 | 0 | 11, all 802.11b: beacons of a real network, which the truth does not list | overlap; n and ax not asked |
| **LoRaIQ**, moved to 914.9 MHz, a LoRaWAN channel | LoRa frames, -17 to +46 dB | 384 | **252** | 238 | 0 | 111 are too weak: they do not verify when asked directly either; 21 are lost in the pipeline |
| LoRaIQ, moved to 915.0 MHz, between two channels (as 22T had it) | the same frames | 384 | 156 | 146 | 0 | 111 more verify when asked directly, but **off the channel raster file mode does not ask** (section 7, 2) |
| **x410_recordings**, LoRa | 900 MHz field set | 8 | **8** | 0 | 0 | - |
| x410, signals without an id (OFDM, surrogate meters, 802.15.4, NB-IoT, 5G at 915 MHz) | the same | 51 | nothing to find | - | **0** | 12 of them are guessed to be the receiver's own leakage |
| **POWDER**, LTE | 4 base stations | 40 | **39** | 0 | 0 | only after correcting the stated sample rate by 0.13 % |
| **ORACLE** and POWDER, 802.11a at 5 MSps, put on a channel | radio fingerprinting | 52 | **42** | 0 | 0, but the label reads "Drone_control_video_OFDM" | 10 of POWDER's 40 do not verify; cause not looked for |
| **Composed LTE scene**, bursts of 20 ms at +11 dB and more | our own 200 MHz recordings | 432 | **0** | 0 | 0 | **stage 2 finds 142 of the 144 when asked directly, the pipeline drops the answer** (defect 2) |
| **GENESYS_CBRS** | LTE in CBRS, 6.7 ms | 100 | 0 | 0 | 0 | too short; the band's record asks for 5G only |
| **RFChallenge** | four classes of unnamed signals | 480 | nothing to find | - | **0**: the 7 names given are right (section 4) | - |
| **WiSig** | the first 10 us of 802.11a/g frames | 960 | not possible | - | 0 | cut before anything that could be tested |

**What this says.**
- **A name at verified or confirmed can be trusted.** With the true boxes none was shown to be false. **With a detector's boxes one id gives names that are probably false**: the RFID reader on bursts of ambient meters (defect 5). Of the names given with true boxes, 20 are not in the truth files: 18 are 802.11b (14 of them with a frame whose 32-bit check passes, 4 by the signature alone, at 10^-8), and 2 are frames with a DJI address and a passing check in files of other DJI aircraft.
- **The verifiers and demodulators work where they are asked.** The largest losses are the pipeline's: it does not ask (802.11n and ax at 2.4 GHz, LoRa behind other devices of its band), or drops the answer (short LTE bursts).
- **Against phase 22T little has changed.** 100,590 of 102,118 boxes on 1,859 common presentations have the same label and level. What changed: 802.11ax on the composed scene is verified and no longer confirmed (as intended: a repeated frame counts once), and **282 unknown signals at 5.25-5.35 GHz have a new wrong best guess,
  `~LTE-LAA_5GHz`** (section 7, 1). No new id gives a false name at verified or confirmed, and none repairs a loss 22T found.

The four numbers of phase 22T, on the presentations that both runs have:

| | 22T | now |
|---|---|---|
| confirmed labels right, by the letter of the truth | 159 of 167, 95.2 % (91.1 to 98.7) | 146 of 154, 94.8 % (90.4 to 98.0) |
| verified labels right | 371 of 388, 95.6 % (90.3 to 99.2) | 384 of 401, 95.8 % (90.5 to 99.3) |
| known waveforms found | 395 of 801, 49.3 % (36.0 to 66.5) | the same |
| unknown signals left without a name | 6,920 of 9,808, 70.5 % (58.8 to 100) | **6,668 of 9,808, 68.0 %** (51.9 to 100) |
| best guesses right | 1,835 of 20,925, 8.8 % | 1,835 of 21,207, 8.6 % |

Wrong by the letter in both columns: 11 beacons (8 confirmed, 3 verified) and 14 RFID names (defect 5). 22T's headline has other shares because it also holds the scene with a detector's boxes, which needs the device.
Intervals are 95 %, over recordings.

![Level against SNR](../../figures/truth2_levels_snr.jpg)

*The composed scene. Top: stages 2 and 3 given each true emission on a channel of its own waveform. Middle and bottom: the whole pipeline with true boxes; missing columns were not run. The dark bar of Bluetooth at +4 dB is defect 7: it confirms where the signal is worst.*

**Signals that must not be named**, asked directly: BPSK, QPSK, 16QAM, OFDM, 5G, 802.11ax and wide FM of the scene at +54, +34 and +14 dB against 32 verifiers of other waveforms: 86,796 questions, 59,121 of them ran, **none verified**.

## 2. Every class

True emissions by the best label they got; "false" counts boxes with a wrong name at verified or confirmed. `boxes` is `truth` (the pipeline, given the true boxes), `detector` (the pipeline with a detector's boxes) or `direct` (stages 2 and 3 asked by
themselves).

<!-- card -->
| set | boxes | MHz | class | n | confirmed | verified | right guess | no name | no box | band label | ambient | kin | wrong guess | false |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| drone | direct | - | drone_AIR | 12 | 1 | 11 | - | - | - | - | - | - | - | 1 |
| drone | direct | - | drone_DIS | 8 | 8 | - | - | - | - | - | - | - | - | 0 |
| drone | direct | - | drone_INS | 12 | - | 12 | - | - | - | - | - | - | - | 0 |
| drone | direct | - | drone_MIN | 12 | 12 | - | - | - | - | - | - | - | - | 0 |
| drone | direct | - | drone_MP1 | 12 | 6 | 6 | - | - | - | - | - | - | - | 0 |
| drone | direct | - | drone_MP2 | 12 | 4 | 8 | - | - | - | - | - | - | - | 1 |
| drone | direct | - | drone_PHA | 10 | - | 10 | - | - | - | - | - | - | - | 0 |
| genesys | truth | 3600.0 | LTE_CBRS | 100 | - | - | - | 100 | - | - | - | - | - | 0 |
| loraiq | direct | - | LoRa | 384 | 260 | 13 | - | 111 | - | - | - | - | - | 0 |
| loraiq | truth | 862.5 | LoRa | 384 | - | - | - | 384 | - | - | - | - | - | 0 |
| loraiq | truth | 914.9 | LoRa | 384 | 238 | 14 | 106 | 9 | - | 17 | - | - | - | 0 |
| loraiq | truth | 915.0 | LoRa | 384 | 146 | 10 | - | 16 | - | 212 | - | - | - | 0 |
| oracle | direct | - | wifi_a | 12 | - | 12 | - | - | - | - | - | - | - | 0 |
| oracle | truth | 2450.0 | wifi_a | 12 | - | - | - | 12 | - | - | - | - | - | 0 |
| oracle | truth | 2452.0 | wifi_a | 12 | - | 12 | - | - | - | - | - | - | - | 0 |
| powder | direct | - | LTE_POWDER | 80 | - | 34 | - | 46 | - | - | - | - | - | 0 |
| powder | direct | - | NR_POWDER | 80 | - | - | - | 80 | - | - | - | - | - | 0 |
| powder | direct | - | wifi_a | 40 | - | 30 | - | 10 | - | - | - | - | - | 0 |
| powder | truth | 2452.0 | wifi_a | 40 | - | 30 | - | 10 | - | - | - | - | - | 0 |
| powder | truth | 2685.0 | LTE_POWDER | 80 | - | 39 | - | 41 | - | - | - | - | - | 0 |
| powder | truth | 2685.0 | NR_POWDER | 80 | - | - | - | 80 | - | - | - | - | - | 0 |
| powder | truth | 2685.0 | wifi_a | 40 | - | - | - | 40 | - | - | - | - | - | 0 |
| rfchallenge | truth | 2440.0 | CommSignal2 | 30 | - | - | - | 22 | - | - | - | - | 1 | 7 |
| rfchallenge | truth | 2440.0 | CommSignal3 | 30 | - | - | - | 30 | - | - | - | - | - | 0 |
| rfchallenge | truth | 2440.0 | CommSignal5G1 | 30 | - | - | - | 30 | - | - | - | - | - | 0 |
| rfchallenge | truth | 2440.0 | EMISignal1 | 30 | - | - | - | 30 | - | - | - | - | - | 0 |
| rfchallenge | truth | 2600.0 | CommSignal2 | 30 | - | - | - | 30 | - | - | - | - | - | 0 |
| rfchallenge | truth | 2600.0 | CommSignal3 | 30 | - | - | - | 30 | - | - | - | - | - | 0 |
| rfchallenge | truth | 2600.0 | CommSignal5G1 | 30 | - | - | - | 26 | - | - | - | - | 4 | 0 |
| rfchallenge | truth | 2600.0 | EMISignal1 | 30 | - | - | - | 30 | - | - | - | - | - | 0 |
| rfchallenge | truth | 5800.0 | CommSignal2 | 30 | - | - | - | 30 | - | - | - | - | - | 0 |
| rfchallenge | truth | 5800.0 | CommSignal3 | 30 | - | - | - | 30 | - | - | - | - | - | 0 |
| rfchallenge | truth | 5800.0 | CommSignal5G1 | 30 | - | - | - | 30 | - | - | - | - | - | 0 |
| rfchallenge | truth | 5800.0 | EMISignal1 | 30 | - | - | - | 30 | - | - | - | - | - | 0 |
| rfchallenge | truth | 915.0 | CommSignal2 | 30 | - | - | - | 30 | - | - | - | - | - | 0 |
| rfchallenge | truth | 915.0 | CommSignal3 | 30 | - | - | - | 30 | - | - | - | - | - | 0 |
| rfchallenge | truth | 915.0 | CommSignal5G1 | 30 | - | - | - | 26 | - | 4 | - | - | - | 0 |
| rfchallenge | truth | 915.0 | EMISignal1 | 30 | - | - | - | 19 | - | 11 | - | - | - | 0 |
| scene | direct | - | 16QAM | 720 | - | - | - | 720 | - | - | - | - | - | 0 |
| scene | direct | - | 5G_Downlink | 4593 | - | - | - | 4593 | - | - | - | - | - | 0 |
| scene | direct | - | 802_11ax | 1672 | - | 592 | - | 1080 | - | - | - | - | - | 0 |
| scene | direct | - | BPSK | 720 | - | - | - | 720 | - | - | - | - | - | 0 |
| scene | direct | - | Bluetooth | 1456 | 15 | 309 | - | 1132 | - | - | - | - | - | 0 |
| scene | direct | - | Broadband_FM | 60 | - | - | - | 60 | - | - | - | - | - | 0 |
| scene | direct | - | OFDM | 288 | - | - | - | 288 | - | - | - | - | - | 0 |
| scene | direct | - | QPSK | 720 | - | - | - | 720 | - | - | - | - | - | 0 |
| scene | truth | 2000.0 | 16QAM | 360 | - | - | - | 360 | - | - | - | - | - | 0 |
| scene | truth | 2000.0 | 5G_Downlink | 264 | - | - | - | 264 | - | - | - | - | - | 0 |
| scene | truth | 2000.0 | 802_11ax | 96 | - | - | - | 96 | - | - | - | - | - | 0 |
| scene | truth | 2000.0 | BPSK | 360 | - | - | - | 359 | - | - | - | - | 1 | 0 |
| scene | truth | 2000.0 | Bluetooth | 84 | - | - | - | 84 | - | - | - | - | - | 0 |
| scene | truth | 2000.0 | Broadband_FM | 30 | - | - | - | 30 | - | - | - | - | - | 0 |
| scene | truth | 2000.0 | METADATA | 936 | - | - | - | 936 | - | - | - | - | - | 0 |
| scene | truth | 2000.0 | Narrowband_FM | 24 | - | - | - | 18 | - | - | - | - | 6 | 0 |
| scene | truth | 2000.0 | OFDM | 144 | - | - | - | 144 | - | - | - | - | - | 0 |
| scene | truth | 2000.0 | QPSK | 360 | - | - | - | 359 | - | - | - | - | 1 | 0 |
| scene | truth | 2000.0 | ZC | 936 | - | - | - | 936 | - | - | - | - | - | 0 |
| scene | truth | 2440.0 | 16QAM | 720 | - | - | - | 520 | - | - | - | - | 200 | 0 |
| scene | truth | 2440.0 | 5G_Downlink | 528 | - | - | 86 | 424 | - | - | - | - | 18 | 0 |
| scene | truth | 2440.0 | 802_11ax | 192 | - | - | 18 | 150 | - | - | - | - | 24 | 0 |
| scene | truth | 2440.0 | BPSK | 720 | - | - | - | 518 | - | - | - | - | 202 | 0 |
| scene | truth | 2440.0 | Bluetooth | 168 | - | 20 | 4 | 92 | - | - | - | - | 52 | 0 |
| scene | truth | 2440.0 | Broadband_FM | 60 | - | - | - | 52 | - | - | - | - | 8 | 0 |
| scene | truth | 2440.0 | METADATA | 1872 | - | - | - | 1482 | - | - | - | - | 390 | 0 |
| scene | truth | 2440.0 | Narrowband_FM | 48 | - | - | - | 36 | - | - | - | - | 12 | 0 |
| scene | truth | 2440.0 | OFDM | 288 | - | - | - | 212 | - | - | - | - | 76 | 0 |
| scene | truth | 2440.0 | QPSK | 720 | - | - | - | 518 | - | - | - | - | 202 | 0 |
| scene | truth | 2440.0 | ZC | 1872 | - | - | - | 1482 | - | - | - | - | 390 | 0 |
| scene | truth | 2593.0 | 16QAM | 1080 | - | - | - | 519 | - | - | - | - | 561 | 0 |
| scene | truth | 2593.0 | 5G_Downlink | 792 | - | - | 506 | 286 | - | - | - | - | - | 0 |
| scene | truth | 2593.0 | 802_11ax | 288 | - | - | - | 138 | - | - | - | - | 150 | 0 |
| scene | truth | 2593.0 | BPSK | 1080 | - | - | - | 516 | - | - | - | - | 564 | 0 |
| scene | truth | 2593.0 | Bluetooth | 252 | - | - | - | 84 | - | - | - | - | 168 | 0 |
| scene | truth | 2593.0 | Broadband_FM | 90 | - | - | - | 53 | - | - | - | - | 37 | 0 |
| scene | truth | 2593.0 | METADATA | 2808 | - | - | - | - | - | - | - | - | 2808 | 0 |
| scene | truth | 2593.0 | Narrowband_FM | 72 | - | - | - | 54 | - | - | - | - | 18 | 0 |
| scene | truth | 2593.0 | OFDM | 432 | - | - | - | 168 | - | - | - | - | 264 | 0 |
| scene | truth | 2593.0 | QPSK | 1080 | - | - | - | 519 | - | - | - | - | 561 | 0 |
| scene | truth | 2593.0 | ZC | 2808 | - | - | - | 1872 | - | - | - | - | 936 | 0 |
| scene | truth | 5250.0 | 16QAM | 720 | - | - | - | 576 | - | - | - | - | 144 | 0 |
| scene | truth | 5250.0 | 5G_Downlink | 528 | - | - | 24 | 392 | - | - | - | - | 112 | 0 |
| scene | truth | 5250.0 | 802_11ax | 192 | - | 42 | 30 | 102 | - | - | - | - | 18 | 0 |
| scene | truth | 5250.0 | BPSK | 720 | - | - | - | 574 | - | - | - | - | 146 | 0 |
| scene | truth | 5250.0 | Bluetooth | 168 | - | - | - | 168 | - | - | - | - | - | 0 |
| scene | truth | 5250.0 | Broadband_FM | 60 | - | - | - | 48 | - | - | - | - | 12 | 0 |
| scene | truth | 5250.0 | METADATA | 1872 | - | - | - | 1286 | - | - | - | - | 586 | 0 |
| scene | truth | 5250.0 | Narrowband_FM | 48 | - | - | - | 36 | - | - | - | - | 12 | 0 |
| scene | truth | 5250.0 | OFDM | 288 | - | - | - | 216 | - | - | - | - | 72 | 0 |
| scene | truth | 5250.0 | QPSK | 720 | - | - | - | 574 | - | - | - | - | 146 | 0 |
| scene | truth | 5250.0 | ZC | 1872 | - | - | - | 1482 | - | - | - | - | 390 | 0 |
| scene_lte | direct | - | LTE | 1404 | - | 170 | - | 1234 | - | - | - | - | - | 0 |
| scene_lte | truth | 2000.0 | LTE | 1404 | - | - | 198 | 1206 | - | - | - | - | - | 0 |
| scene_lte | truth | 2000.0 | METADATA | 546 | - | - | - | 510 | - | - | - | - | 36 | 0 |
| scene_lte | truth | 2000.0 | ZC | 546 | - | - | - | 510 | - | - | - | - | 36 | 0 |
| scene_lte | truth | 2155.0 | LTE | 1404 | - | - | 162 | 1242 | - | - | - | - | - | 0 |
| scene_lte | truth | 2155.0 | METADATA | 546 | - | - | - | 510 | - | - | - | - | 36 | 0 |
| scene_lte | truth | 2155.0 | ZC | 546 | - | - | - | 510 | - | - | - | - | 36 | 0 |
| scene_lte | truth | 2593.0 | LTE | 1404 | - | - | 751 | 653 | - | - | - | - | - | 0 |
| scene_lte | truth | 2593.0 | METADATA | 546 | - | - | - | - | - | - | - | - | 546 | 0 |
| scene_lte | truth | 2593.0 | ZC | 546 | - | - | - | 492 | - | - | - | - | 54 | 0 |
| tprime_clock | direct | - | wifi_ax | 220 | - | 157 | - | 63 | - | - | - | - | - | 0 |
| tprime_clock | direct | - | wifi_b | 210 | 2 | 92 | - | 116 | - | - | - | - | - | 0 |
| tprime_clock | direct | - | wifi_g | 220 | - | 146 | - | 74 | - | - | - | - | - | 0 |
| tprime_clock | direct | - | wifi_n | 220 | - | - | - | 220 | - | - | - | - | - | 0 |
| tprime_clock | truth | 2442.0 | wifi_ax | 160 | - | - | - | 155 | - | - | - | 5 | - | 0 |
| tprime_clock | truth | 2442.0 | wifi_b | 150 | - | 90 | - | 56 | - | - | - | - | 1 | 0 |
| tprime_clock | truth | 2442.0 | wifi_g | 160 | - | 115 | - | 45 | - | - | - | - | - | 0 |
| tprime_clock | truth | 2442.0 | wifi_n | 160 | - | - | - | 153 | - | - | - | 7 | - | 0 |
| tprime_clock | truth | 2450.0 | wifi_ax | 60 | - | - | 22 | 31 | - | - | - | 7 | - | 2 |
| tprime_clock | truth | 2450.0 | wifi_b | 60 | - | - | - | 51 | - | - | - | - | 1 | 4 |
| tprime_clock | truth | 2450.0 | wifi_g | 60 | - | 28 | 4 | 25 | - | - | - | 3 | - | 3 |
| tprime_clock | truth | 2450.0 | wifi_n | 60 | - | - | 19 | 35 | - | - | - | 6 | - | 2 |
| wisig | direct | - | wifi_cut | 960 | - | - | - | 960 | - | - | - | - | - | 0 |
| wisig | truth | 2462.0 | wifi_cut | 960 | - | - | - | 960 | - | - | - | - | - | 0 |
| x410 | detector | 915.0 | LoRa | 8 | - | 1 | - | 3 | - | - | - | - | 4 | 0 |
| x410 | detector | 915.0 | SSM | 9 | - | - | - | - | - | - | - | - | 9 | 0 |
| x410 | detector | 915.0 | SSM_hopped | 2 | - | - | - | - | - | 2 | - | - | - | 0 |
| x410 | detector | 915.0 | Zigbee_915 | 9 | - | - | - | 5 | - | - | - | - | 4 | 0 |
| x410 | detector | 915.0 | no truth | 0 | - | - | - | - | - | - | - | - | - | 32 |
| x410 | detector | 915.0 | smart_meter | 5 | - | - | - | 5 | - | - | - | - | - | 0 |
| x410 | direct | - | 5GNR_915 | 8 | - | - | - | 8 | - | - | - | - | - | 0 |
| x410 | direct | - | NBIoT_915 | 7 | - | - | - | 7 | - | - | - | - | - | 0 |
| x410 | truth | 915.0 | 5GNR_915 | 8 | - | - | - | 8 | - | - | - | - | - | 0 |
| x410 | truth | 915.0 | LoRa | 8 | - | 8 | - | - | - | - | - | - | - | 0 |
| x410 | truth | 915.0 | NBIoT_915 | 7 | - | - | - | 5 | - | - | - | - | 2 | 0 |
| x410 | truth | 915.0 | OFDM | 16 | - | - | - | 16 | - | - | - | - | - | 0 |
| x410 | truth | 915.0 | SSM | 9 | - | - | - | - | - | - | - | - | 9 | 0 |
| x410 | truth | 915.0 | SSM_hopped | 2 | - | - | - | 2 | - | - | - | - | - | 0 |
| x410 | truth | 915.0 | Zigbee_915 | 9 | - | - | - | 6 | - | 2 | - | - | 1 | 0 |
| x410 | truth | 915.0 | smart_meter | 9 | - | - | 9 | - | - | - | - | - | - | 0 |
<!-- /card -->

## 3. DroneDetect_V2

The brief asked for files at places 5 and above; **no folder has more than five files** (places 0 to 4). Place 4 was used in all four conditions: never tuned on, but read once by wave 3J, so this is a repetition and not a blind test. Method as in 3J: the channel search of file mode over the whole file, no detector.

<!-- drone -->
| aircraft | files | its link found | confirmed | another aircraft's link named |
|---|---|---|---|---|
| Air 2S (OcuSync 3) | 12 | 12 | 1 | 1 |
| Parrot Disco (Wi-Fi) | 8 | 8 | 8 | 0 |
| Inspire 2 (Lightbridge) | 12 | 12 | 0 | 0 |
| Mavic Mini (Wi-Fi, 5 MHz) | 12 | 12 | 12 | 0 |
| Mavic Pro (OcuSync 1) | 12 | 12 | 6 | 0 |
| Mavic 2 Pro (OcuSync 2) | 12 | 12 | 4 | 1 |
| Phantom 4 (Lightbridge) | 10 | 10 | 0 | 0 |
| **all** | 78 | 78 | 31 | 2 |
<!-- /drone -->

- The off-diagonal names are the two 3J found: frames with a DJI address and a passing checksum in `CLEAN/MP2_ON` and `WIFI/AIR_ON`. No OcuSync, Lightbridge or 5 MHz Wi-Fi name stands on another aircraft.
- **One thing got worse.** `CLEAN/DIS_FY` 4 was named Parrot's link in 3J and is now only Wi-Fi 802.11n / g, confirmed. The cause by reading is the audit's repair A8 (frames of one address count once in the maker's bound), which costs a file with one Parrot station. The table counts the plain Wi-Fi name as right.
- Against 3J's stored results the finds of 76 of the 78 files are equal, channel by channel; the other two (`CLEAN/DIS_FY`, `WIFI/AIR_ON`) lose one channel each to the same repair.
- With the detector's boxes: owed to the device.

## 4. RFChallenge: signals nobody should be able to name

Ten frames of each class at 10, 25 and 61.44 MSps, in four bands: 480 presentations, true boxes.

- **`CommSignal2` is 802.11b, sampled at 25 MSps.** At that rate and in 2.4 GHz, 7 of its 10 frames verify (10^-8) and 6 of them pass the 32-bit frame check. At 10 and 61.44 MSps and in the other bands nothing is named at these levels. The challenge does not say what the class is; the names are right. By the brief it was not followed further.
- `CommSignal3`, `CommSignal5G1`, `EMISignal1`: **0 of 360 verified or confirmed**. `CommSignal5G1`, whose name suggests 5G, shows no SS/PBCH block to the verifier at any of the three rates.
- Best guesses: 20 of 480 presentations: `~cellular_TDD_2500/LTE_15kHz` 4, `~WiFi_2.4GHz/DSSS_11b` 1 (on `CommSignal2`, so right), and `~ISM_900MHz_device` 15, which is true of any device of that band.

## 5. WiSig

- **All 316 files are on the machine now**; the data folder's README still says 70.
- Read with a restricted unpickler (`tools/truth_wisig.py`: NumPy arrays and built-in containers only, everything else raises; run isolated). 24 files, three of each day, raw and equalised, 40 packets of each: 960 packets.
- **What a packet is**: 256 samples from the start of the frame. The short training field repeats every 20 samples, so the rate is 25 MSps as documented and a packet lasts 10.2 us. It holds the short training field (8 us) and the first 2 us of the long one.
- **Verdict: not verifiable.** The first bits with a check (L-SIG) end at 20 us. Asked directly, `wifi_ofdm_80211ag` ran on all 960 and verified none; through the pipeline all 960 stay without a name. That is right, and it is all this set can show here.

## 6. The nine defects of phase 22T

| | defect | now | measured by |
|---|---|---|---|
| 1 | best guesses taken from the track or the band | **still there, one more source** | unknown signals with a name: 5250 MHz 2 of 1,224 at +14 dB and 506 at +24 dB (254 in 22T; the other 252 are the new LAA guess); 2440 MHz 296 and 384; 2593 MHz 411 at +4 dB, 659 at +14 dB and 880 at +24 dB; 2000 MHz 2. None verified |
| 2 | LTE that is not always on is dropped | **still there** | 0 of 432 bursts of 20 ms at +11 dB and more (144 at each of three frequencies); stage 2 asked directly verifies 142 of the 144, as in 22T |
| 3 | ids the band's record does not ask for | Wi-Fi **still there**; LoRa **changed: mostly the presentation's fault** | 802.11ax and n: 0 of 200 single files, `wifi_he_80211ax` asked in 0 of 810 tracks, although 157 of 220 ax emissions verify when asked directly. LoRa: 252 of the 273 frames that verify directly are found on a channel, 156 between two channels |
| 4 | a signal at the tuned frequency becomes the receiver's leakage | **still there** | 9 of 9 surrogate meters, 2 of 7 NB-IoT, 1 of 9 802.15.4 say `~DC_spur_LO_leakage`, with true boxes |
| 5 | RFID reader verified on ambient meters | **still there** | the same 14 boxes in the same 3 chunks verify, at 10^-5 to 10^-6, and 18 more in a chunk 22T had no time for: 32 boxes in 4 of 5 chunks. Whether a reader was there stays undecided, probably not |
| 6 | 802.11ax confirms less on a busy channel | **changed** | 42 of 192 emissions found at 5250 MHz as before, 13 confirmed then, 0 now: equal signalling fields count once. On T-PRIME, asked directly, 129 went from confirmed to verified: its frames repeat one signalling field. On the scene, asked directly, 544 did, at +14 dB and above |
| 7 | Bluetooth BR/EDR confirms on bit errors | **still there** | stages alone, +4 dB: 15 of the 23 emissions that verify are confirmed; at +9 dB and above 0 of 300, though the packet is the same and only cleaner. The same emissions as in 22T |
| 8 | POWDER's stated rate hides LTE | **still there** (the set's fault) | 0 of 40 at 7.69 MSps, 39 of 40 at 7.68 |
| 9 | Bluetooth LE named `~Bluetooth_BR_EDR` | **still there** | all 36 LE emissions in band at 2440 MHz (LE 1M and coded, +14 and +24 dB). `bluetooth_le_ext_adv` asked directly on every LE emission of the 18 captures verifies none: these packets do not carry the advertising address, as expected. LE 2M lies outside the band here |

## 7. New findings, by what they cost

1. **A new record makes wrong best guesses at 5 GHz: `~LTE-LAA_5GHz`, 282 emissions** of the +24 dB scene (72 each of BPSK, QPSK, 16QAM, 36 OFDM, 24 5G, 6 FM) that had no name in 22T. No LTE is in this scene. The record `lte_laa_b46` came with the 44 ids; its verifier refuses all of them, the guess stays. The +14 dB scene has none. To
   repeat: `python -m tools.truth_run run scene --fc 5250e6 --select p24 --work <scratch> --cpu`.
2. **LoRa off the LoRaWAN channel raster is not asked for, and 22T explained this loss wrongly.** It moved the frames to 915.0 MHz, 100 kHz from the raster of 902.3 + 0.2 k MHz that the record requires; that takes the record's score below 0.2, and records below 0.2 are not asked. The four tries are not the reason: three were used. At
   914.9 MHz the same frames give 252 found instead of 156. LoRa devices that do not follow LoRaWAN's channels are missed as at 915.0.
3. **A laboratory's 802.11a at 5 MSps is labelled `~Drone_control_video_OFDM`, verified** (42 of 52 recordings of ORACLE and POWDER on a channel of `wifi_ofdm_5mhz`). The waveform id is right; the words a user reads are not. The record says "drone" of a format any 5 MHz Wi-Fi uses.
   To repeat: `python -m tools.truth_run run oracle --fc 2452e6 --work <scratch> --cpu`.
4. **Parrot's link lost on one file** (section 3).
5. The label of 802.11ax at 5 GHz lost its variant: `~WiFi_5GHz` where 22T had `~WiFi_5GHz/HE_ax` (42 verified boxes). The waveform column still says `wifi_he_80211ax`.
6. **A sentence of 22T's report is wrong.** "49,512 questions, none verified" on foreign signals: its stored table holds one, `nr_fr1_dl` verified at 10^-19.1 on a plain OFDM burst at +54 dB. On this tree none does (section 1).

![The scene](../../figures/truth2_scene.jpg)

*0.6 s of the +24 dB capture presented at 5250 MHz, true boxes; below, the labels by stage. The six `~LTE-LAA5` on OFDM at 1.38 to 1.46 s are finding 1.*

**Where these went.** Two repair packages started from this report on 2026-12-29 (`integ-truthfix-v-2026-12-29`, `integ-truthfix-g-2026-12-29`): findings 1 to 3 and defects 2, 4, 5 and 7. Nothing of them is measured here.

### Where in the code each loss happens (by reading; nothing was changed)

| | place | what it does |
|---|---|---|
| defect 1 | `pipeline/boxes.py`, `label_boxes`: the branch that sets `HOW_TRACK`, and the one that sets `HOW_ALWAYS_ON` | a box without evidence of its own takes its track's label, with the track's confidence, although the track's guess comes from other boxes. In licensed bands also `pipeline/leftovers.py`, `label_licensed` / `named` (any burst that fits the band's record) |
| defect 2 | `pipeline/attribution.py`, `Support.owns`, the branch `if e.window`, with `WINDOW_FRACTION` = 0.5; the event is made in `stage2_verify/waveforms/lte_downlink.py` (`window_event` from 0 to `window_s`) | the verifier states one event over its whole window of about 100 ms; a box or track that fills less than half of it does not own it. `pipeline/emitters.py` does not help: `MIN_ON` = 0.2 asks for a channel covered a fifth of the time |
| defect 3, Wi-Fi | `stage1_lut/waveforms/wifi_2g4.yaml`, `waveforms:` | lists 802.11a/g, b and WFB-ng; n is under `coexist:`, which only the live ledger probes; ax and ac are nowhere. The record's comment gives the reason: four tries |
| defect 3, LoRa; new finding 2 | `stage1_lut/band_score.py`, `score_entry`, part 5 (channel raster): `conf *= _gauss(d - tol, 2 * tol, 0.15)`; then `pipeline/cascade.py`, `ladder_steps`, where `order` is built (`m.conf >= 0.2`, or a verifier with fixed channels, which LoRa's is not) | off the raster the record is not asked at all |
| defect 7 | `stage3_demod/waveforms/bluetooth_classic.py`: step 1 of its head keeps "the distinct packets (header regions that differ)" | a bit error in the header region makes a copy distinct. `tests/test_degenerate_words.py` lists the id under `ALONE`, so its copies were not looked at |
| defect 4 | `pipeline/artefacts.py`, `explains`, the branch on `is_centre`, reached from `label_open` | a narrow box on the tuned frequency with a line in the average is the oscillator's leakage; a signal with a carrier of its own looks the same. The rule does not ask whether the line is there outside the box's time |
| new finding 1 (LAA) | `stage1_lut/waveforms/lte_laa_b46.yaml`: tier B, `requires: [channels, bandwidth, burst]`, one descriptor (`ofdm`) enough | two tracks 20.7 MHz wide at 5297 and 5323 MHz get 0.87 and 0.86. Their measured subcarrier spacing is 400 Hz, not 15 kHz, and `ofdm` still counts as agreeing (`lut_regions.csv`, `sdw_ofdm_scs_hz` and `verified`): the descriptor's comparison is the first place to look. A verifier that ran and refused does not lower the guess (`pipeline/cascade.py`, `ladder_steps`: `best` stays) |
| new finding 3 | `stage1_lut/waveforms/drone_link_ofdm.yaml` (`label`, and `wifi_ofdm_5mhz` in its `waveforms:`); the text is put together in `pipeline/boxes.py`, `_label_for` | without a frame that passes, no variant is named, so the record's label stands alone |

## 8. Method, limits, and what is missing

- **Trees.** What finished before 22:47 on 2026-12-28 ran on `28b6695`; the rest on `964a670`, which adds the live loop and documents and changes nothing file mode runs. Tools are this branch's.
- **A fault of mine in the runs of 2026-12-29, 13:20 to 16:48**: two copies of the job queue ran at once, so each of these jobs was done twice, into the same files. Every table was checked for missing, doubled and broken rows (none), and all that 22T or 3J has too was compared with it. What has no such counterpart
  (LoRaIQ at 914.9 MHz, meter chunk 04, the +24 dB scene at 5250 MHz) was run again by itself: 5,556 boxes, none differs. Up to 12 processes ran in that time where 6 were allowed.
- **Engine.** NumPy only. 22T ran the LTE scenes on the device; the labels are the same.
- Denominators: by the second edition of the expectations. Scoring 22T's stored runs with either edition gives the same four numbers except the best guesses (8.3 and 8.5 %).
- `T-PRIME` is used at its corrected clock, `POWDER` LTE at 7.68 MSps, as 22T found them to be.
- **All NumPy runs are finished** (2026-12-29, 20:01).
- **Owed on the device**, running since that evening and in no number here: the detector's boxes on DroneDetect_V2, T-PRIME, LTE, the rest of x410 (52 chunks) and the scene; the scene's other SNRs.
- **Noise**: three seconds of x410's cleared noise with the detector's boxes: 194 boxes, 3 `~ISM_900MHz_device`, none verified.
- **Not measured**: the detector's own share of the misses on every set with true boxes; the live loop. Thorough mode is handed back (2026-12-29) and not merged; it has not been measured on these sets. A rate of names on noise from more than three seconds.

## 9. The test that stays

- Pinned: 130 classes of the whole run, 19 of the small part, 40 of the slow part. **The slow part has not been run as a test**; its floors come from the same recordings in the whole run.
- `known_false` is a number per class, not a list of boxes: a new false name that takes the place of a known one in the same class is not noticed.
- `tools/truth_run_all.sh <work>`: everything, skipping what is done, then the comparison; exit 1 when something got worse.
- `tools/truth_score.py`: the scorecard, `compare` against `tests/data/truth_floor.csv`, `pin`. Floor: what was measured less 5 % of the emissions (less one below ten; nothing below three). Wrong names allowed: 0; those with a written reason in `KNOWN` are counted and printed.
- `tests/test_truth_sets.py`: the arithmetic and the pickle reader in the fast suite; `-m data` runs the small part on NumPy; `NACW_SLOW_REAL=1` with `-m "data and slow"` a longer one. `tests/data/truth_recordings.csv` names the recordings by set, case and place; no sample is committed.

## Reviewer's note (2026-12-29)

Read whole, with the five figures and the pinned tables; the tools and tests change nothing under `nacw/`. Merged as the standing test it describes. The numbers above are the package's own, on NumPy; the runs with the detector's boxes on the drone sets, T-PRIME, the LTE scene and the composed scene are going on the device now and are not in them.

The three questions at hand-back, answered:

1. A verified `wifi_ofdm_5mhz` with no frame that shows a maker should not read as a drone's link: the label is being changed (repair package of 2026-12-29, guesses and labels).
2. LoRa off the LoRaWAN raster is to be asked by default, not only in thorough mode: private links and mesh networks with their own channel tables are what a laboratory or a test range holds (same package).
3. The 32 RFID names on meter bursts stay listed as known in `tests/data/truth_floor.csv` until the verifier's repair is merged (repair package of 2026-12-29, evidence); from then on that row allows none.

What the report shows beyond its own list and is owed after the repairs: with the detector's boxes on the 900 MHz field set LoRa is found in 1 of 8 recordings where the true boxes give 8 of 8. How much of every miss is the detector's box and how much the library's is the next thing to measure, because labelling detected regions is what this library is for.

## Correction (2026-12-30, reviewer): defect 5 is withdrawn

Defect 5 above (the RFID reader verified on bursts of ambient meters, called probably false in the summary, in the table of
defects and in point 3 of the reviewer's note) was no defect. Two checks made independently of each other after this report
found Gen2 readers on the air in those recordings: the first read 248 Query commands and the CRC-5 held in 247; the second
(`2026-12-29_truth_repairs_evidence.md`, section 2) read 1,595 commands, every one a command of the standard, with the CRC-5
right in 83 of 83 Queries and all 32 boxes on the reader raster of 902.75 + 0.5 k MHz. The 32 names are right names that the
truth files of that set do not list. The verifier was not changed. In `tests/data/truth_floor.csv` they stay as the 32 listed
names of the row `x410, detector, 915.0, no truth` (the column is called `known_false` for its use elsewhere: names the truth
files do not hold); the sentence that the row would allow none after a repair does not apply.

So the first finding of this report reads without its exception: **with the true boxes and with a detector's boxes, no name
at verified or confirmed was shown to be false.**
