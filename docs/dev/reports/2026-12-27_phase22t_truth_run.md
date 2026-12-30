# Phase 22T: the truth run. How often are the labels right, on recordings whose content is known

Branch `phase22t-truth`, from `main` `fecb00f`. Not pushed. 2026-12-27. No file under `nacw/` changed. Expectations: [`truth_expectations.md`](../truth_expectations.md), committed before the first run.
Scratch: `<scratchpad>/p22t/`. Intervals are 95 %, from resampling whole recordings.

## The four numbers

| | by the letter of the truth files | after looking at each error |
|---|---|---|
| **Hard labels right** | 173 of 181, **95.6 %** (91.3 to 98.7; 154 recordings) | **181 of 181** (at least 98.1 % of recordings): the 8 are real 802.11b beacons the truth does not list |
| **Soft labels right** (verified) | 523 of 540, **96.9 %** (90.8 to 99.5; 96 recordings) | 3 of the 17 are the same network; 14 are undecided (defect 5) |
| **Known waveforms found** (verified or better) | 442 of 848, **52.1 %** (36.8 to 68.7; 170 recordings) | every LTE burst missed (0 of 272); the rest 442 of 576, 77 % |
| **Unknown signals left without a name** | 10,948 of 15,756, **69.5 %** (64.3 to 100; 19 recordings) | the names are all best guesses: **none of the 15,756 was verified or confirmed** |

**A verified or confirmed label can be trusted; a best guess cannot.** Of the 17,866 best guesses on the scene 7.0 % were right, and the confidence written on them does not tell which: over all sets, of those stated at 0.86 on average, 11 % were right.
The library misses half of what it could name, and mostly not in the verifiers: given the emission itself, stages 2 and 3 name nearly all of it. The pipeline does not ask them, or asks and drops the answer.

"Unknown" is BPSK, QPSK, 16QAM and OFDM. The share depends on the band the scene is presented in: 99.8 % at 2000 MHz (as recorded), 90 % at 5250, 72 % at 2440, 47 % at 2593 MHz (true boxes, the SNRs that were run).

![Level against SNR](../../figures/phase22t_levels_snr.jpg)

*The composed scene. Top: stages 2 and 3 given each true emission on a channel of its own waveform. Middle and bottom: the whole pipeline. Missing columns were not run.*

## What was run, and what is still owed

**The GPU stopped taking new processes on 2026-12-27 at about 15:36.** Runs after that used NumPy; the harness refuses to start on the device without a GPU, so nothing fell back unseen. The one run that finished between the
restart and the failure was repeated on NumPy. One LTE capture run on both engines: 192 boxes, none differs. File mode's own counter of stage fallbacks was not recorded for the device runs.

| set | drawn | true boxes | detector's boxes | engine |
|---|---|---|---|---|
| composed scene (ARGUS main captures, 18) | 4 centres | +24 dB: 4 centres; +14 dB: 4; +4 dB: 2593 MHz | +24 dB: 4 centres | device at +24 dB, NumPy at +14 and +4 |
| the same, stages 2 and 3 alone | - | all 18 captures | - | NumPy |
| LTE companion (13) | 3 centres | all 13 | **not run** | device |
| T-PRIME | 650 files, seed 22 | all 650, twice (below) | **not run** | NumPy |
| x410_recordings | a second of each of 88 chunks | 88 | 34 chunks: LoRa 8, meters 15, 802.15.4 9, noise 2 | 9 device, 79 NumPy; detector's boxes NumPy |
| LoRaIQ | 384 frames, seed 22 | 384 at 915 MHz, 384 as recorded | not run | NumPy |
| POWDER / ORACLE / GENESYS_CBRS | 120 / 12 / 100 files | all | not run | NumPy |

**Owed**: the scene with true boxes at +4 dB (three centres) and at +54, +44, +34, +9, -6, -16 dB; with the detector's boxes at +44, +14, +4 dB; LTE and T-PRIME with the detector's boxes; the rest of x410 with them. `tools/truth_run_all.sh
<work folder>` runs all of it and skips what is there: about 5 GPU hours. **The scene's pipeline figures rest on three SNRs, those with the detector's boxes on one capture.** Chunks of x410 crossed by ambient meters were left out.

The detector is the fine-tuned one of `tools/detect_look.py`. Whether it was trained on these captures is not known to me; if so its boxes are better here than elsewhere.

## Defects, by what they cost

**1. A best guess names what it cannot know (16,614 wrong names on the scene).** Of the signals without an id, 2,059 boxes were named by the rule for licensed bands and 2,944 by the track (`track estimate`): a box takes the guess of
whatever else was seen at its frequency. In 2496-2690 MHz 72 % of the unknown signals of the +24 dB capture became `~cellular_TDD_2500`, half of them with the variant LTE_15kHz. Median confidence of these track estimates: 0.82. In the detector's runs
the scene's own sync bursts and pieces of noise get the same names. A user who takes soft labels as they come gets more wrong names than right ones; filtering on `nacw:level` verified removes all of it.

**2. LTE that is not always on is found and thrown away (0 of 272).** 20 ms bursts at +11 to +46 dB. Given its own box, stage 2 verifies 142 of the 144 at 10^-8.5 or better (272 counts them in three presentations). In the pipeline the same search verifies too: the track's `in_band` column says
`lte_downlink:verified` while the box says `signal` or a best guess. An LTE result is a statement about 100 ms, and `attribution.WINDOW_FRACTION` gives it to a track only if the track covers half of that. The rule is read from the code; the column was seen on one capture, on 7 of the tracks listed. It hits every short LTE burst: test ranges, lab transmitters, TDD with little traffic.

**3. Waveforms the band's record does not ask for.** Each is found when asked directly:
- 802.11ax at 2.4 GHz: 100 of 100 single-transmitter files confirm directly, 0 of 100 in the pipeline, all left `signal`. `wifi_2g4` tries 802.11a/g and b only. The same holds for n and ac.
- LoRa in 902-928 MHz: 117 of 273 frames that confirm or verify directly are left as `~ISM_900MHz_device` or `signal`. For at least 95 of them `lora_us915` was never tried: the generic record's five waveforms used the tries. Worst for SF10 at 250 kHz.

**4. A signal at the tuned frequency becomes the receiver's leakage.** With the detector's boxes, 859 boxes on the surrogate meters, the 915 MHz 802.15.4 and LoRa at 915.0 MHz say `~DC_spur_LO_leakage` . LoRa at 25 to 51 dB,
verified in 8 of 8 chunks with true boxes, is found in 1 of 8 with the detector's, whose boxes are also about 25 times too wide there. Lab users tune to the signal; this will be seen often.

**5. `uhf_rfid_gen2_reader_900` verifies on bursts of ambient meters (14 boxes, 3 chunks of one recording).** Each rests on one 22-bit Query with its CRC-5, bound 10^-5 to 10^-6. The set calls the traffic of that recording smart meters. The channels do lie on the
reader's 500 kHz raster, but half of the same hopper's bursts lie on a second one. Undecided, probably false; if so the bound is wrong by orders of magnitude, since one second holds hundreds of such bursts.

**6. 802.11ax confirms less the busier its channel is.** 26 of 39 emissions stop at verified that confirm alone, one of them with 727 PPDUs whose CRC-4 passed. The box's bits are taken net of log2 C(all PPDUs of the search, those in the box)
(`ofdm_demod.integrity_parts`), which outweighs 4 bits a PPDU when the box holds a minority of them. Right name, level too low. The cause is read from the code.

**7. Bluetooth BR/EDR confirms on bit errors.** The scene repeats one packet. At +9 dB and above it is verified (repeats count once, by design); at +4 dB 62 % confirm: errors in the header make copies look distinct. The name is right, the level is not earned.

**8. A sample rate wrong by 0.13 % hides LTE.** POWDER's metadata say 7.69 MSps; LTE's 5 ms repetition fits 7.68. As stated: 0 of 40. At 7.68: 39 of 40 verified, none confirmed.

**9. Bluetooth LE at 2M and coded is named `~Bluetooth_BR_EDR`** (18 of 18 emissions in band, best guess). Wave 3H is building those ids.

## Where the truth was wrong and the library helped to see it

- **T-PRIME's clock.** At the documented 31.25 MSps nothing verifies. The short training field repeats every 15.6 samples (10.4 in RM_573C_1): against the standard's clock the files are at 19.53 (13.02) MSps. The 802.11b chips run at 20 instead of 11 Mchip/s.
  The files at 62.5 MSps keep their rate but are centred on 2450 MHz, not 2442. Corrected (`tprime_clock`), directly: 802.11ax 100 of 100 confirmed, g 100 of 100 and b 90 of 90 verified. The headline uses the corrected files only.
- **Its "802.11n" is sent in the 802.11ac format**: in the five files looked at (three single, two pairs) all PPDUs are of the VHT class and none of HT; in the single ones the VHT-SIG-A CRC-8 passes. The other files were not checked for it. `wifi_ht_80211n` is right to refuse them.
- **The 8 hard labels "wrong by the letter"**: 802.11b beacons, 1 Mbit/s, FCS passing, chip rate 11 Mchip/s within 3 ppm, in eight overlap recordings. The set's own 802.11b is at 20 Mchip/s, so they are a network on the air.

## Where my expectations were wrong

The page was not edited. BR/EDR cannot confirm here (identical packets count once). LE 1M is not verified: the packets carry another access address than advertising. T-PRIME's g and b stop at verified (no FCS that passes). x410's LoRa stops at verified: chirps and preamble at SF9, no check
that holds. HE confirms directly from 0.2 ms at 160 MHz, sooner than I wrote, because every 20 MHz sub-channel counts.

## Per set

**Composed scene, true boxes, +24 dB** (share of emissions that are known in band with a ceiling of verified or better): 802.11ax at 5250 MHz 39 of 39 (13 confirmed); Bluetooth at 2440 MHz 8 of 8, all verified. With the detector's boxes the same. At +14 dB: 802.11ax 0 of 39, Bluetooth 8 of 8.

**Sensitivity, stages 2 and 3 alone** (SNR of the capture, an average over the scene; emissions of 1 ms or more): 802.11ax confirms from +14 dB at 20 MHz, +19 at 40, +24 at 80 and 160 MHz (the power is spread). BR/EDR verifies from +4 dB, all from +9.
LTE (20 ms) half at +1 dB, 89 % at +6, nearly all above. 5G downlink never: the sidecars list no SS/PBCH block.

**Foreign signals asked directly**: BPSK, QPSK, 16QAM, OFDM and others against 21 verifiers at +54, +34, +14 dB, 1 ms or longer: 49,512 questions (33,870 of them ran), **none verified**.

**LoRaIQ**, stages 2 and 3 on the frames themselves: 273 of 384 verified or confirmed; spreading factor and bandwidth are the table's in 269.

| SNR, dB | below -15 | -15 to -10 | -10 to -7.5 | -7.5 to -5 | -5 to 0 | 0 to 10 | above 10 |
|---|---|---|---|---|---|---|---|
| SF7, 125 kHz | - | 6 of 48 | 4 of 29 | 9 of 19 | 39 of 48 | 47 of 48 | 48 of 48 |
| SF10, 250 kHz | 0 of 9 | 11 of 23 | 12 of 15 | 17 of 17 | 32 of 32 | 32 of 32 | 16 of 16 |

Moved to 915 MHz through the pipeline: 146 confirmed, 10 verified, 212 `~ISM_900MHz_device`, 16 open. As recorded at 862.5 MHz: all 384 open, as they should be.

**T-PRIME, corrected, pipeline**: 802.11b 90 of 90 and g 100 of 100 single files verified; in the overlapping pairs g in 43 of 120. n and ax: open or a best guess.

**x410, true boxes**: LoRa 8 of 8 verified; OFDM 16 of 16 and 5G NR 8 of 8 open; surrogate meters 9 of 9 `~DC_spur_LO_leakage` (defect 4); NB-IoT 5 of 7 open. NB-IoT and 5G NR asked directly: none verified, at up to 46 dB; whether they carry NPSS or an SS/PBCH block is not documented.

**POWDER, ORACLE Wi-Fi** (802.11a at a quarter of the clock): 52 of 52 open. **POWDER 5G**: open. **GENESYS_CBRS** (standard pipeline on the LTE box only, labels read, nothing else looked at): 100 of 100 open.

**Noise.** Only two seconds were run with the detector's boxes: 124 boxes, 121 open, 3 `~ISM_900MHz_device`, so 1.5 names a second, none verified. With true boxes there is nothing to label. T-PRIME's noise folders were run with true boxes only, which says nothing: a rate of names on noise is **not measured**.

![The scene](../../figures/phase22t_scene.jpg)

*0.6 s of the +24 dB capture presented at 5250 MHz, true boxes; below, the labels by stage.*

## Calibration

![Calibration](../../figures/phase22t_calibration.jpg)

| stated | labels | wrong by the letter |
|---|---|---|
| verified, 10^-4 to 10^-6 | 79 | 1 (defect 5) |
| verified, 10^-6 to 10^-12 | 137 | 16 (13 of defect 5, 3 ambient beacons) |
| verified, below 10^-12 | 354 | 0 |
| confirmed | 181 | 8 (ambient beacons) |

Apart from defect 5 no bound was contradicted. The sample cannot test them: 570 labels cannot tell 10^-4 from 10^-3. Best guesses, stated confidence against the share right: 0.40: 11 %; 0.70: all 125 (one rule, LTE in its band); 0.73: 18 %; 0.86: 11 %; 0.95: 1 %. Of the last, 8,384 are `~spur_comb`
guesses in x410 where the truth lists nothing: whether such a comb is there was not checked, so read that point as undecided.

## Fit of the detector's boxes (+24 dB, one capture)

`main` does not hold phase 21T, so nothing is tightened. Median over the emissions that got a box:

| class | IoU | in frequency | in time | edge error, share of the width |
|---|---|---|---|---|
| 802.11ax / 5G / OFDM | 0.87 / 0.88 / 0.85 | 0.95 / 0.95 / 0.89 | 0.94 / 0.98 / 0.96 | 0.02 to 0.04 |
| BPSK, QPSK, 16QAM | 0.63 to 0.67 | 0.77 to 0.80 | 0.96 | 0.06 to 0.07 too wide each side |
| Bluetooth | 0.40 | 0.42 | 0.96 | 0.66 too wide each side |
| narrowband FM | below 0.01 | 0.01 | 0.01 | 30 widths; 19 of 24 without a box |

A detector column is 240 kHz here; 43 of 1,224 unknown emissions had no box.

## Time

A second of the 245.76 MSps scene takes 20 to 45 s on the device with true boxes, 46 to 112 s with the detector's, and 470 to 750 s on NumPy with other jobs running. x410 (30.72 MSps) 8 s device, 31 s NumPy.

## Method, and changes to it after the first results

- The scene is one recipe sent 18 times: SNR differs, content does not. Boxes and emissions are many, recordings few; the intervals are over recordings, and where one recording carries a number it has no useful interval.
- Moving the centre in the metadata asks other records of the same samples; it does not make the scene a recording of that band.
- Three rules of the scoring were fixed after first results and could look like fitting. A box drawn wider than its emission belongs to it (23 right Bluetooth boxes had counted as "on nothing"). A label right for the other transmitter of an overlapping pair is right. The label `~DC_spur_LO_leakage` on nothing is not
  counted: the line is there. The meters, for which the page says no label is owed, are left out of "found".

## Not measured

Level against SNR through the pipeline beyond three points; the live loop; FM and voice radio (the scene's are 20 ms long, the verifiers need 0.1 and 0.5 s); NR with an SS/PBCH block; anything against `DroneDetect_V2`, `RadSeg`, `RFChallenge`, `WiSig`.
**Tests**: `tests/test_truth_run.py` 18 passed on NumPy. The fast suite on NumPy was stopped at 37 % for the hand-back time, no failure until then; **it still has to be run**. Only a tool, its tests and texts were added. The GPU suite was not run: no GPU.
