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
| **LoRaIQ**, moved to 915 MHz | LoRa frames, -17 to +46 dB | 384 | **156** | 146 | 0 | **111 verify when asked directly, but file mode never asks: 915.0 MHz is between two LoRaWAN channels** (section 7, 2); 6 are asked and lost; 111 do not verify directly either (22T's answers) |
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
| x410 | detector | 915.0 | SSM | 3 | - | - | - | - | - | - | - | - | 3 | 0 |
| x410 | detector | 915.0 | no truth | 0 | - | - | - | - | - | - | - | - | - | 10 |
| x410 | detector | 915.0 | smart_meter | 2 | - | - | - | 2 | - | - | - | - | - | 0 |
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
| 5 | RFID reader verified on ambient meters | **still there** | in the two chunks repeated so far the same 10 boxes verify, at 10^-6 (22T: 14 boxes in 3 chunks; the third is still to run). Whether a reader was there stays undecided, probably not |
| 6 | 802.11ax confirms less on a busy channel | pending | needs the +24 dB scene |
| 7 | Bluetooth BR/EDR confirms on bit errors | pending | stages alone at +4 dB, running |
| 8 | POWDER's stated rate hides LTE | **still there** (the set's fault) | 0 of 40 at 7.69 MSps, 39 of 40 at 7.68 |
| 9 | Bluetooth LE 2M and coded named `~Bluetooth_BR_EDR` | pending | scene at 2440 MHz |

## 7. New findings, by what they cost

1. **A laboratory's 802.11a at 5 MSps is labelled `~Drone_control_video_OFDM`, verified** (42 of 52 recordings of ORACLE and POWDER on a channel of `wifi_ofdm_5mhz`). The waveform id is right; the words a user reads are not. The record says "drone" of a format any 5 MHz Wi-Fi uses.
   To repeat: `python -m tools.truth_run run oracle --fc 2452e6 --work <scratch> --cpu`.
2. **LoRa off the LoRaWAN channel raster is not asked for, and 22T explained this loss wrongly** (so did the first state of this report). Of the 117 LoRaIQ frames that verify directly and are missed in the pipeline, 111 were never asked for `lora_us915`. The four tries are not the reason: three
   were used. 22T moved the frames to 915.0 MHz, which lies 100 kHz from the raster of 902.3 + 0.2 k MHz the record requires; that takes the record's score below 0.2, and records below 0.2 are not asked. So part of the loss is made by the presentation. The same frames at 914.9 MHz, a real channel, are in the queue. What stays true: LoRa devices
   that do not follow LoRaWAN's channels (many do not) are missed the same way.
3. **Parrot's link lost on one file** (section 3).
4. **A sentence of 22T's report is wrong.** "49,512 questions, none verified" on foreign signals: its stored table holds one, `nr_fr1_dl` verified at 10^-19.1 on a plain OFDM burst at +54 dB. On this tree the same question to all 96 OFDM bursts of that recording verifies none.

### Where in the code each loss happens (by reading; nothing was changed)

| | place | what it does |
|---|---|---|
| defect 1 | `pipeline/boxes.py`, `label_boxes`: the branch that sets `HOW_TRACK`, and the one that sets `HOW_ALWAYS_ON` | a box without evidence of its own takes its track's label, with the track's confidence, although the track's guess comes from other boxes. In licensed bands also `pipeline/leftovers.py`, `label_licensed` / `named` (any burst that fits the band's record) |
| defect 2 | `pipeline/attribution.py`, `Support.owns`, the branch `if e.window`, with `WINDOW_FRACTION` = 0.5; the event is made in `stage2_verify/waveforms/lte_downlink.py` (`window_event` from 0 to `window_s`) | the verifier states one event over its whole window of about 100 ms; a box or track that fills less than half of it does not own it. `pipeline/emitters.py` does not help: `MIN_ON` = 0.2 asks for a channel covered a fifth of the time |
| defect 3, Wi-Fi | `stage1_lut/waveforms/wifi_2g4.yaml`, `waveforms:` | lists 802.11a/g, b and WFB-ng; n is under `coexist:`, which only the live ledger probes; ax and ac are nowhere. The record's comment gives the reason: four tries |
| defect 3, LoRa (new finding 2) | `stage1_lut/band_score.py`, `score_entry`, part 5 (channel raster): `conf *= _gauss(d - tol, 2 * tol, 0.15)`; then `pipeline/cascade.py`, `ladder_steps`, where `order` is built (`m.conf >= 0.2`, or a verifier with fixed channels, which LoRa's is not) | off the raster the record is not asked at all |
| defect 4 | `pipeline/artefacts.py`, `explains`, the branch on `is_centre`, reached from `label_open` | a narrow box on the tuned frequency with a line in the average is the oscillator's leakage; a signal with a carrier of its own looks the same. The rule does not ask whether the line is there outside the box's time |
| new finding 1 | `stage1_lut/waveforms/drone_link_ofdm.yaml` (`label`, and `wifi_ofdm_5mhz` in its `waveforms:`); the text is put together in `pipeline/boxes.py`, `_label_for` | without a frame that passes, no variant is named, so the record's label stands alone |

## 8. Method, limits, and what is missing

- **Trees.** What finished before 22:47 on 2026-12-28 ran on `28b6695`; the rest on `964a670`, which adds the live loop and documents and changes nothing file mode runs. Tools are this branch's.
- **Engine.** NumPy only. 22T ran the LTE scenes on the device; the labels are the same.
- Denominators: by the second edition of the expectations. Scoring 22T's stored runs with either edition gives the same four numbers except the best guesses (8.3 and 8.5 %).
- `T-PRIME` is used at its corrected clock, `POWDER` LTE at 7.68 MSps, as 22T found them to be.
- **Queued on NumPy, state of 2026-12-29, 13:30** (it waits while the device chain fills the shared memory): LoRaIQ at 914.9 MHz; DroneDetect `BLUE` and `BOTH`; x410 with the detector's boxes (8 of 36 chunks done); stages 2 and 3 alone on T-PRIME, POWDER, ORACLE, LoRaIQ, x410, LTE and the scene, and on foreign signals; the composed scene at +24, +14 and +4 dB. A scene takes 76 minutes a presentation.
- **Owed on the device**: the detector's boxes on DroneDetect_V2, T-PRIME, LTE, the rest of x410 and the scene; the scene's other SNRs.
- **Noise**: three seconds of x410's cleared noise with the detector's boxes: 194 boxes, 3 `~ISM_900MHz_device`, none verified.
- **Not measured**: the detector's own share of the misses on every set with true boxes; the live loop; thorough mode (not merged). A rate of names on noise from more than three seconds.

## 9. The test that stays

- `tools/truth_run_all.sh <work>`: everything, skipping what is done, then the comparison; exit 1 when something got worse.
- `tools/truth_score.py`: the scorecard, `compare` against `tests/data/truth_floor.csv`, `pin`. Floor: what was measured less 5 % of the emissions (less one below ten; nothing below three). Wrong names allowed: 0; those with a written reason in `KNOWN` are counted and printed.
- `tests/test_truth_sets.py`: the arithmetic and the pickle reader in the fast suite; `-m data` runs the small part on NumPy; `NACW_SLOW_REAL=1` with `-m "data and slow"` a longer one. `tests/data/truth_recordings.csv` names the recordings by set, case and place; no sample is committed.
