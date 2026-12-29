# The truth run on the integrated tree: the open data sets of this machine as test sets

Branch `integ-truth-2026-12-28`. 99 waveform ids. NumPy engine only. Not pushed; no file under `nacw/` changed. Expectations were committed before the first run: [`truth_expectations.md`](../truth_expectations.md), second edition.
State of this text: 2026-12-29. **What was still running when it was last changed is named in section 8.**

## 1. Are the open data sets used as test sets, and do classifier and demodulators work on them?

Yes: nine sets with known content, one command (`tools/truth_run_all.sh`), a pinned table of what must not get worse, and a test that runs a small part. One set is not used (`RadSeg`, radar: out of scope).

*Found* means the right waveform at **verified** (its signature is there) or **confirmed** (a demodulator read a frame whose check passes). Best guesses are not counted as found.

| data set | what is in it | signals given | found | of these confirmed by a demodulator | wrong names at verified or confirmed | why the rest is missed |
|---|---|---|---|---|---|---|
| **DroneDetect_V2** (2 of 4 conditions so far) | 7 drones, 2.4 GHz | 39 files | **39** | 15 | 2, probably real devices nearby | - (channel search, no detector) |
| **T-PRIME**, one transmitter, 802.11b and g | lab Wi-Fi | 190 | **190** | 0 | 0 | the transmitted frames carry no check that passes |
| T-PRIME, one transmitter, 802.11n and ax | the same | 200 | **0** | 0 | 0 | **file mode does not ask these ids at 2.4 GHz** |
| T-PRIME, two transmitters at once | the same | 480 | 43 | 0 | 11, all 802.11b: beacons of a real network, which the truth does not list | overlap; n and ax not asked |
| **LoRaIQ**, moved to 915 MHz | LoRa frames, -17 to +46 dB | 384 | **156** | 146 | 0 | **111 verify when asked directly, but file mode never asks**; 6 are asked and lost; 111 do not verify directly either (22T's answers) |
| **x410_recordings**, LoRa | 900 MHz field set | 8 | **8** | 0 | 0 | - |
| x410, signals without an id (OFDM, surrogate meters, 802.15.4, NB-IoT, 5G at 915 MHz) | the same | 51 | nothing to find | - | **0** | 12 of them are guessed to be the receiver's own leakage |
| **POWDER**, LTE | 4 base stations | 40 | **39** | 0 | 0 | only after correcting the stated sample rate by 0.13 % |
| **ORACLE** and POWDER, 802.11a at 5 MSps, put on a channel | radio fingerprinting | 52 | **42** | 0 | 0, but the label reads "Drone_control_video_OFDM" | 10 of POWDER's 40 do not verify; cause not looked for |
| **Composed LTE scene**, bursts of 20 ms at +11 dB and more | our own 200 MHz recordings | 432 | **0** | 0 | 0 | **stage 2 finds 142 of the 144 when asked directly, the pipeline drops the answer** (defect 2) |
| **GENESYS_CBRS** | LTE in CBRS, 6.7 ms | 100 | 0 | 0 | 0 | too short; the band's record asks for 5G only |
| **RFChallenge** | four classes of unnamed signals | 480 | nothing to find | - | **0**: the 7 names given are right (section 4) | - |
| **WiSig** | the first 10 us of 802.11a/g frames | 960 | not possible | - | 0 | cut before anything that could be tested |

**What this says.**
- **A name at verified or confirmed can be trusted.** On these sets none was shown to be false. 20 are not in the truth files: 18 are 802.11b (14 of them with a frame whose 32-bit check passes, 4 by the signature alone, at 10^-8), and 2 are frames with a DJI address and a passing check in files of other DJI aircraft.
- **The verifiers and demodulators work where they are asked.** The largest losses are the pipeline's: it does not ask (802.11n and ax at 2.4 GHz, LoRa behind other devices of its band), or drops the answer (short LTE bursts).
- **Nothing that phase 22T measured has changed on this tree**: 13,060 boxes of 1,818 presentations, the same label and level in every one. The 44 new ids cost no label and give no false one on these recordings; they also repair none of 22T's losses in file mode.

The four numbers of phase 22T, on the presentations that both runs have (true boxes):

| | 22T | now |
|---|---|---|
| confirmed labels right, by the letter of the truth | 146 of 154, 94.8 % (90.4 to 98.0) | the same |
| verified labels right | 318 of 321, 99.1 % (97.7 to 100) | the same |
| known waveforms found | 339 of 738, 45.9 % (33.4 to 62.2) | the same |
| unknown signals left without a name | 1,238 of 1,240, 99.8 % | the same |

The 11 wrong ones are the beacons in both columns. The shares differ from the headline of 22T's report because the scene's other presentations are still running. "Unknown left without a name" is high here because only the +14 dB scene at 5250 MHz is in it so far.
Intervals are 95 %, over recordings.

## 2. Every class

True emissions by the best label they got; "false" counts boxes with a wrong name at verified or confirmed. `boxes` is `truth` (the pipeline, given the true boxes), `detector` (the pipeline with a detector's boxes) or `direct` (stages 2 and 3 asked by
themselves).

<!-- card -->
| set | boxes | MHz | class | n | confirmed | verified | right guess | no name | no box | band label | ambient | kin | wrong guess | false |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| drone | direct | - | drone_AIR | 6 | 1 | 5 | - | - | - | - | - | - | - | 1 |
| drone | direct | - | drone_DIS | 4 | 4 | - | - | - | - | - | - | - | - | 0 |
| drone | direct | - | drone_INS | 6 | - | 6 | - | - | - | - | - | - | - | 0 |
| drone | direct | - | drone_MIN | 6 | 6 | - | - | - | - | - | - | - | - | 0 |
| drone | direct | - | drone_MP1 | 6 | 3 | 3 | - | - | - | - | - | - | - | 0 |
| drone | direct | - | drone_MP2 | 6 | 1 | 5 | - | - | - | - | - | - | - | 1 |
| drone | direct | - | drone_PHA | 5 | - | 5 | - | - | - | - | - | - | - | 0 |
| genesys | truth | 3600.0 | LTE_CBRS | 100 | - | - | - | 100 | - | - | - | - | - | 0 |
| loraiq | truth | 862.5 | LoRa | 384 | - | - | - | 384 | - | - | - | - | - | 0 |
| loraiq | truth | 915.0 | LoRa | 384 | 146 | 10 | - | 16 | - | 212 | - | - | - | 0 |
| oracle | truth | 2450.0 | wifi_a | 12 | - | - | - | 12 | - | - | - | - | - | 0 |
| oracle | truth | 2452.0 | wifi_a | 12 | - | 12 | - | - | - | - | - | - | - | 0 |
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
| scene | truth | 5250.0 | 16QAM | 360 | - | - | - | 360 | - | - | - | - | - | 0 |
| scene | truth | 5250.0 | 5G_Downlink | 264 | - | - | - | 253 | - | - | - | - | 11 | 0 |
| scene | truth | 5250.0 | 802_11ax | 96 | - | - | - | 96 | - | - | - | - | - | 0 |
| scene | truth | 5250.0 | BPSK | 360 | - | - | - | 359 | - | - | - | - | 1 | 0 |
| scene | truth | 5250.0 | Bluetooth | 84 | - | - | - | 84 | - | - | - | - | - | 0 |
| scene | truth | 5250.0 | Broadband_FM | 30 | - | - | - | 30 | - | - | - | - | - | 0 |
| scene | truth | 5250.0 | METADATA | 936 | - | - | - | 838 | - | - | - | - | 98 | 0 |
| scene | truth | 5250.0 | Narrowband_FM | 24 | - | - | - | 18 | - | - | - | - | 6 | 0 |
| scene | truth | 5250.0 | OFDM | 144 | - | - | - | 144 | - | - | - | - | - | 0 |
| scene | truth | 5250.0 | QPSK | 360 | - | - | - | 359 | - | - | - | - | 1 | 0 |
| scene | truth | 5250.0 | ZC | 936 | - | - | - | 936 | - | - | - | - | - | 0 |
| scene_lte | truth | 2000.0 | LTE | 1404 | - | - | 198 | 1206 | - | - | - | - | - | 0 |
| scene_lte | truth | 2000.0 | METADATA | 546 | - | - | - | 510 | - | - | - | - | 36 | 0 |
| scene_lte | truth | 2000.0 | ZC | 546 | - | - | - | 510 | - | - | - | - | 36 | 0 |
| scene_lte | truth | 2155.0 | LTE | 1404 | - | - | 162 | 1242 | - | - | - | - | - | 0 |
| scene_lte | truth | 2155.0 | METADATA | 546 | - | - | - | 510 | - | - | - | - | 36 | 0 |
| scene_lte | truth | 2155.0 | ZC | 546 | - | - | - | 510 | - | - | - | - | 36 | 0 |
| scene_lte | truth | 2593.0 | LTE | 1404 | - | - | 751 | 653 | - | - | - | - | - | 0 |
| scene_lte | truth | 2593.0 | METADATA | 546 | - | - | - | - | - | - | - | - | 546 | 0 |
| scene_lte | truth | 2593.0 | ZC | 546 | - | - | - | 492 | - | - | - | - | 54 | 0 |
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
| Air 2S (OcuSync 3) | 6 | 6 | 1 | 1 |
| Parrot Disco (Wi-Fi) | 4 | 4 | 4 | 0 |
| Inspire 2 (Lightbridge) | 6 | 6 | 0 | 0 |
| Mavic Mini (Wi-Fi, 5 MHz) | 6 | 6 | 6 | 0 |
| Mavic Pro (OcuSync 1) | 6 | 6 | 3 | 0 |
| Mavic 2 Pro (OcuSync 2) | 6 | 6 | 1 | 1 |
| Phantom 4 (Lightbridge) | 5 | 5 | 0 | 0 |
| **all** | 39 | 39 | 15 | 2 |
<!-- /drone -->

- The off-diagonal names are the two 3J found: frames with a DJI address and a passing checksum in `CLEAN/MP2_ON` and `WIFI/AIR_ON`. No OcuSync, Lightbridge or 5 MHz Wi-Fi name stands on another aircraft.
- **One thing got worse.** `CLEAN/DIS_FY` 4 was named Parrot's link in 3J and is now only Wi-Fi 802.11n / g, confirmed. The cause by reading is the audit's repair A8 (frames of one address count once in the maker's bound), which costs a file with one Parrot station. The table counts the plain Wi-Fi name as right.
- Against 3J's stored results the finds of 37 of the first 39 files are equal, channel by channel; the other two lose one channel each to the same repair.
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
| 1 | best guesses taken from the track or the band | **still there** | LTE scene at 2593 MHz: all 546 of the scene's own metadata bursts are named; scene runs pending |
| 2 | LTE that is not always on is dropped | **still there** | 0 of 432 bursts of 20 ms at +11 dB and more (144 at each of three frequencies); stage 2 asked directly verifies 142 of the 144, as in 22T |
| 3 | ids the band's record does not ask for | **still there** | 802.11ax and n: 0 of 200 single files, `wifi_he_80211ax` asked in 0 of 810 tracks. LoRa: 111 frames that verify directly were never asked for `lora_us915` |
| 4 | a signal at the tuned frequency becomes the receiver's leakage | **still there** | 9 of 9 surrogate meters, 2 of 7 NB-IoT, 1 of 9 802.15.4 say `~DC_spur_LO_leakage`, with true boxes |
| 5 | RFID reader verified on ambient meters | running | the same chunks with the same boxes |
| 6 | 802.11ax confirms less on a busy channel | pending | needs the +24 dB scene |
| 7 | Bluetooth BR/EDR confirms on bit errors | pending | stages alone at +4 dB, running |
| 8 | POWDER's stated rate hides LTE | **still there** (the set's fault) | 0 of 40 at 7.69 MSps, 39 of 40 at 7.68 |
| 9 | Bluetooth LE 2M and coded named `~Bluetooth_BR_EDR` | pending | scene at 2440 MHz |

## 7. New findings, by what they cost

1. **A laboratory's 802.11a at 5 MSps is labelled `~Drone_control_video_OFDM`, verified** (42 of 52 recordings of ORACLE and POWDER on a channel of `wifi_ofdm_5mhz`). The waveform id is right; the words a user reads are not. The record says "drone" of a format any 5 MHz Wi-Fi uses.
   To repeat: `python -m tools.truth_run run oracle --fc 2452e6 --work <scratch> --cpu`.
2. **The tries, not the verifiers, limit LoRa.** Of the 117 frames that verify directly and are missed in the pipeline, 111 were never asked for `lora_us915`. The generic record's ids went from four asked to seven, without a change here: those added take no try.
3. **Parrot's link lost on one file** (section 3).
4. **A sentence of 22T's report is wrong.** "49,512 questions, none verified" on foreign signals: its stored table holds one, `nr_fr1_dl` verified at 10^-19.1 on a plain OFDM burst at +54 dB. On this tree the same question to all 96 OFDM bursts of that recording verifies none.

## 8. Method, limits, and what is missing

- **Trees.** What finished before 22:47 on 2026-12-28 ran on `28b6695`; the rest on `964a670`, which adds the live loop and documents and changes nothing file mode runs. Tools are this branch's.
- **Engine.** NumPy only. 22T ran the LTE scenes on the device; the labels are the same.
- Denominators: by the second edition of the expectations. Scoring 22T's stored runs with either edition gives the same four numbers except the best guesses (8.3 and 8.5 %).
- `T-PRIME` is used at its corrected clock, `POWDER` LTE at 7.68 MSps, as 22T found them to be.
- **Running on NumPy**: DroneDetect `BLUE` and `BOTH`; x410 with the detector's boxes; stages 2 and 3 alone on T-PRIME, POWDER, ORACLE, LoRaIQ, x410, LTE and the scene, and on foreign signals; the composed scene at +24, +14 and +4 dB. A scene takes 76 minutes a presentation.
- **Owed on the device**: the detector's boxes on DroneDetect_V2, T-PRIME, LTE, the rest of x410 and the scene; the scene's other SNRs.
- **Not measured**: the detector's own share of the misses on every set with true boxes; the live loop; thorough mode (not merged). A rate of names on noise.

## 9. The test that stays

- `tools/truth_run_all.sh <work>`: everything, skipping what is done, then the comparison; exit 1 when something got worse.
- `tools/truth_score.py`: the scorecard, `compare` against `tests/data/truth_floor.csv`, `pin`. Floor: what was measured less 5 % of the emissions (less one below ten; nothing below three). Wrong names allowed: 0; those with a written reason in `KNOWN` are counted and printed.
- `tests/test_truth_sets.py`: the arithmetic and the pickle reader in the fast suite; `-m data` runs the small part on NumPy; `NACW_SLOW_REAL=1` with `-m "data and slow"` a longer one. `tests/data/truth_recordings.csv` names the recordings by set, case and place; no sample is committed.
