# Truth repairs, part G: guesses that were wrong, a question that was not asked, words that said too much

Branch `integ-truthfix-g-2026-12-29`, from `303e502` (the integrated tree of 99 ids plus the truth harness). NumPy engine only; what the device owes is in the last section. Findings: [the truth run](2026-12-28_truth_run_on_integration.md).
Scripts and raw tables: `<scratchpad>/truthfix_g/`. "Before" is the truth run's own stored output, scored again with the same tools.

## 1. Results

| item | measured on | before | now | what it cost elsewhere |
|---|---|---|---|---|
| 1. wrong guess `~LTE-LAA_5GHz` | the scene at 5250 MHz, +24 dB, whole | 282 | **0** | none on Wi-Fi: 30 right guesses and 42 verified 802.11ax stay |
| 1. unknown signals left without a name | the scene's four classes, +14 and +24 dB together (2,448) | 1,940, 79.2 % | **2,193, 89.6 %** | 24 guesses at LTE-LAA_NR-U on 5G bursts are lost (they rested on a repeat) |
| 1. unknown emissions named `~cellular_TDD_2500` | the scene at 2593 MHz, +24 dB, everything but 5G | 2,916 | **2,428** | 26 of 242 guesses on 5G |
| 2. LoRa found | LoRaIQ at 915.0 MHz, 384 frames | 156 | **262** | no wrong name; 23 s of processor time on a 1 s look of 900 MHz |
| 2. the same on the raster | LoRaIQ at 914.9 MHz, 384 frames | 252 | **262** | none lost |
| 3. emissions called the receiver's leakage | x410, true boxes, the 35 at the tuned frequency | 12 | **0** | none of 155 recorded leakage boxes in 21 stored looks |
| 3. the same | the scene at 5250 MHz, 8 boxes at +14 and 8 at +24 dB | 16 | **0** (the 8 at +24 dB and one at +14 by the rule alone; at 2593 MHz a whole run of the final code: 8 -> 0) | |
| 4. "Drone_control_video_OFDM" on a laboratory's Wi-Fi | ORACLE and POWDER at 2452 MHz, verified | 42 of 42 | **0 of 42** (`~WiFi_OFDM_5MHz`) | the Mavic Mini keeps `Drone_control_video_OFDM/DJI_5MHz`, 3 of 3 files; the track's own column is not repaired (section 5) |
| 4. verified 802.11ax without its format | the scene at 5250 MHz, +24 dB | 42 | **0** (`~WiFi_5GHz/HE_ax`) | |

No name at verified or confirmed was lost on any set, and no wrong one appeared.

A guess lost on an unknown signal is a gain, one lost on the real waveform a cost:

| change | guesses lost on unknown signals | guesses lost on real ones | names gained |
|---|---|---|---|
| the spacing needs a prefix that can have made it; `requires_strict` | 5250 MHz, +24 dB: 300 (258 `~LTE-LAA_5GHz` on signals of no standard and 24 on 5G too wide for the record; 18 `~LTE-LAA_NR-U` on 802.11ax); 2593 MHz, +24 dB: 488 `~cellular_TDD_2500` | 24 (5G_Downlink of 17 to 20 MHz) at 5250 MHz, 26 of 242 (5G_Downlink) at 2593 MHz. 0 of 870 T-PRIME emissions, 0 of 1,404 LTE emissions at 2593 MHz (751 right guesses, all kept), 0 of 240 of RFChallenge at 2440 and 2600 MHz, 0 of 200 of POWDER at 2685 MHz (39 LTE verified before and after); 1 of 4,893 tracks of 48 recorded looks (section 8) | - |
| `grid: preferred` | none (no label changes) | none | 106 LoRa frames at 915.0, 10 at 914.9 MHz |
| the leakage rule | 12 on x410, 16 on the scene at 5250 and 8 at 2593 MHz, none of them right | 0 of 155 recorded boxes | - |
| texts | none | none | - |

## 2. A guess at LTE-LAA where there is none

**Why the subcarrier spacing counted as agreeing. The truth run's reading was half right.** The two tracks list 400 Hz because the strongest peak of the correlation is shown. That peak is a repeat: the scene's OFDM bursts send one frame of 2.5 ms again and again
(400 Hz; every class of the scene is such a loop). `t_ofdm` looks at the three strongest peaks, and the third is at 15 kHz: **the subcarriers of this signal are 15 kHz apart**, as LTE's are. What does not fit is the cyclic prefix.
The correlation at the useful symbol length is the share of the signal that the prefix repeats, cp / (Tu + cp):

| signal | height of the peak at the record's spacing | a prefix gives |
|---|---|---|
| LTE and NR of the synthetic set, 42 captures | 0.047 to 0.066 | 0.066 (4.7 us of 71.4) |
| LTE on the air, the AWS and 700 MHz downlink looks, tracks of 0.1 to 9 MHz | 64 tracks: 0.027 to 0.068 (weak ones lower); the right peak is the second or third in 25 | 0.066 |
| the scene's OFDM, measured by itself, 5298 and 5322 MHz | 0.207 and 0.210 (0.16 in the two tracks) | 0.066: here the prefix is a fifth of the symbol |
| the scene's tracks that read `~LTE-LAA_NR-U_5GHz` (30 kHz) | 0.58 to 0.76, and as high at 15, 10 and 7.5 kHz | 0.066: a content that repeats every 33.3 us, no prefix at all |

Asking the strongest peak alone would have been wrong. Under real LTE with few resource blocks the strongest peak is often the shape of the band (300 to 900 kHz: 4 captures of the narrow uplinks, 88 of 114 tracks of the LTE scene, 10 of 13 of POWDER), and under real Wi-Fi of T-PRIME it is
the interval at which a frame is sent again (556 and 581 Hz, 52 tracks). In both the second or third peak is the right one.

**Repair in the comparison** (`stage1_lut/descriptor_score.py`, `t_ofdm`, `cp_ceiling`): a peak at a spacing of the record agrees only where a cyclic prefix can have made it: it may be `CP_MARGIN` = 2 times as high as the record's longest prefix gives (preambles repeat their symbols too). Above that it
speaks against the record like any other wrong spacing (membership 0.25). This holds for every record that states a spacing, 27 of them; the ceilings: 0.13 to 0.16 (LTE, NR), 0.25 (30 kHz where the record also lists the 15 kHz prefix), 0.35 (satellite radio's repeaters), 0.4 (802.11ax, the half clock,
802.11ah), 0.26 to 0.75 (ATSC 3.0), 1.0 at 312.5 kHz (Wi-Fi: no limit, because the record lists the 3.2 us prefix of 802.11ax, and short frames are mostly preamble). A record without a stated prefix has no ceiling.

**Repair in the record.** `lte_laa_b46` asks for `requires: [channels, bandwidth, burst]`, but a verified spacing (weight 3) stood in for all three: the tracks are 20.7 MHz wide (the record: 17 to 20), 3 MHz off the channel, with bursts of 17 ms (10 at most). `wifi_5g` has the same waiver; it is
tier A, and its two spacings are Wi-Fi's own in this band. 15 kHz is not LAA's own: OcuSync's 18 MHz link at 5.8 GHz has it too, with the same prefix and the same bursts (in the synthetic set one of three such captures ties with an LAA record at stage 1). New field `requires_strict: true`, set on this record
only: what `requires` names is needed whatever else agrees. A second descriptor was not asked for: the 1 ms interval between subframes is not seen in the synthetic LAA captures (`pri` contradicts, 10 ms), so it would cost the guess on the waveform itself.
Either repair alone takes the 282 guesses away (each tried by itself on the stored measurements). `laa_5g` (frozen, 5150-5250 and 5725-5850 MHz) would deserve the field as well: listed, not changed.

Measured, the scene at 5250 MHz, +24 dB, all 3,594 emissions, true boxes (82 minutes; the first run took 197 on a busier machine). 475 boxes changed, no other:

| before | now | boxes |
|---|---|---|
| `~LTE-LAA_5GHz` | `signal` | **282, all** (72 each of BPSK, QPSK and 16QAM, 36 OFDM, 24 5G, 6 FM) |
| `~LTE-LAA_NR-U_5GHz` | `signal` | 42 (24 5G, 18 802.11ax) |
| `~WiFi_5GHz\|LTE-LAA_NR-U_5GHz` | `~WiFi_5GHz` | 109 (98 metadata bursts, 11 5G: wrong before and after) |
| `~WiFi_5GHz`, verified as 802.11ax | `~WiFi_5GHz/HE_ax`, verified | 42 (section 5) |

802.11ax keeps its 30 right guesses and 42 verified. The four unknown classes are left without a name in 970 of 1,224 emissions (79.2 %), before 718 (58.7 %).
**A cost by the letter of the expectations: 24 guesses `LTE-LAA_NR-U` on 5G_Downlink bursts of 17 to 20 MHz counted as right.** They rested on the 33.3 us repeat, not on a prefix; the same tracks named 18 bursts of 802.11ax so.

**The same scene at 2593 MHz, +24 dB, whole**, because `cell_2500_tdd` lists 15 and 30 kHz too and 5G is at home there: 488 unknown emissions lose `~cellular_TDD_2500` (390 ZC, 24 each of BPSK, QPSK and 16QAM, 12 OFDM, 12 802.11ax, 2 FM), and `/LTE_15kHz` stands on 54 boxes instead of 1,788 (none of them is LTE).
**The cost: 26 of 242 guesses on 5G_Downlink are lost** (216 stay; 22 of the 26 had read `/LTE_15kHz`, so the kind was wrong). These are tracks of 20 MHz whose content repeats. Nothing was verified there before or after.

**The other records of the burst of 2026-12-27.** The scene's stage-1 measurements were stored once (`s1dumpw.py`, all 25 windows of the +24 dB recording) and scored at other centres. `cv2x_pc5`, `dsrc_80211p`, `wifi_halow`, `sirius_xm_repeater`, `public_safety_4940`, `glonass_l1`, `galileo_e1`: none of them names a box of the scene at any of the seven centres, before or now; `lte_laa_b46` is the only one that did. (`wifi_halow` is tier C and never labels at stage 1; satellite navigation, 2.3 and 4.9 GHz have no scene here.)

Boxes of the scene named by stage 1, window by window (3,598 boxes; a whole run gives more, because a track takes one window's label for all its boxes, so compare columns and not with the tables above):

| centre | named by | with | before | now |
|---|---|---|---|---|
| 5250, 5775 MHz | `lte_laa_b46` | class, spacing, burst | 6, 8 | 0, 0 |
| 5250, 5775 MHz | `laa_5g` | class, spacing, burst | 16, 7 | 0, 0 |
| 5250, 5600, 5775 MHz | `wifi_5g` | class, burst, period, duty; the spacing contradicts | 70, 70, 42 | the same |
| 5800 MHz | - | | 0 | 0 |
| 2440 MHz | `cell_2500_tdd` (the part above 2496) | class, spacing, burst, period | 54 | 11 |
| 2440 MHz | `bluetooth_classic` (23 of 30 right), `wifi_2g4` (4 of 7 right) | symbol rate, hop; burst, period | 37 | the same |
| 2593 MHz | `cell_2500_tdd` | class, burst, period, duty | 312 | 190 |
| 837 MHz | `cell_850_ul` 61, `cell_700_ul` 50, `ism_900_generic` 43, `cell_850_dl` | class, burst, duty; licensed bands and the band's own label | 159 | 156 |

837 MHz stands for 900 MHz: the scene is 246 MHz wide and must stay under 960 MHz, so 902-928 MHz sees its upper part only. Not looked at: 4.9 GHz, 5.9 GHz (`cv2x_pc5`, half of `dsrc_80211p`), 2.3 GHz and L band, which the brief did not list; the ids the burst added to old records have no record of their own to guess with.

**What stays.** Most wrong guesses on this scene are not the new record's: `~WiFi_5GHz` on 1,213 emissions that are not Wi-Fi, as in phase 22T. They come from two tracks 50 and 98 MHz wide that hold every class, 802.11ax among them: the spacing contradicts (0.29, 0.59), burst, duty and class agree, and
each box takes the track's guess (defect 1, `pipeline/boxes.py`). A veto in stage 1 by the contradicted spacing would clear them and take the 30 right guesses at 802.11ax with them, and Wi-Fi whose frames repeat; it was not made.

## 3. LoRa off the LoRaWAN raster

At 915.0 MHz the raster **and** the list of 500 kHz channels each took a factor 0.15, so 0.89 became 0.02 (0.0225 of it, not 0.15 as read in the truth run). **Repair**: a record may say `grid: preferred` (documented in `_index.yaml`; only `lora_us915` does). Off its plan such a record keeps
the confidence it had, but not less than 0.2 when it would have passed 0.2 on the plan (`decide.asked_at`, `ASK_MIN`): the later stages ask it **last**, after every record that scored better, so no other waveform loses its try. Stage 1 still does not label it: `requires: [raster, ...]` holds. No other record's score can move.

Measured (20 runs a frequency, 384 frames, true boxes; the whole of the drawn set):

| LoRaIQ at | found before | found now | confirmed | wrong names |
|---|---|---|---|---|
| 915.0 MHz, between two channels | 156 | **262** | 146 -> 248 | 0 -> 0 |
| 914.9 MHz, on a channel | 252 | **262** | 238 -> 248 | 0 -> 0 |

No frame lost its name at either. At 914.9 MHz the ten more are frames whose own carrier error puts them off the raster. The two stages asked directly verify 273 of the 384: 11 are still lost, 6 of them asked (the pipeline drops the answer), 5 not asked because the record fails for other reasons too.
x410's LoRa: 8 of 8 verified as before. RFChallenge at 915 MHz, 120 foreign signals: nothing verified before or after, no label changed.

**What the question costs**: on the stored look 900-930 MHz (1 s at 30.72 MSps, 84 tracks, 2,111 boxes) 10 more tracks are asked (21 before, 31 now), 2.2 to 2.5 s of processor time each on NumPy, 23 s together, where the whole look takes about 135 to 170 s. Its 2,111 labels are the same.

**Records that would deserve the same mark** (not changed). Their verifiers follow the carrier from the box (`centre_rule = "box"`, no channel list of their own), so the plan is not needed to find them, and off it the record falls to 0.13 and is not asked:

| record | waveforms that need no channel | what off-plan use there is |
|---|---|---|
| `lmr_800_trunked` | P25 (3 ids), DMR, NXDN, analogue FM, MDC 1200, Motorola and EDACS control | 12.5 kHz raster; 6.25 kHz offsets of narrow channels |
| `frs_gmrs` | analogue FM, MDC 1200 | repeater inputs, radios off frequency |
| `murs_151` | P25, analogue FM, MDC 1200 | five channels only; anything beside them |
| `amateur_2m` | P25, DMR, APRS, System Fusion, D-STAR, 9600 packet, analogue FM | 5 kHz raster: hardly off it |
| `paging_929` | POCSAG, FLEX | 25 kHz raster |
| `ism900_fhss_beacon_a` | the beacon (searches the whole band) | a hopper whose grid was measured on one site |

Not on the list: `wifi_2g4`, `wifi_5g`, `wifi_6e`, `bluetooth_classic`, `bluetooth_le`, `wifi_halow`, `dsrc_80211p`, `public_safety_4940`, `laa_5g`, `lte_laa_b46`. Their rule is "box" too, but their `centres()` go to the standard's own channels, so an emission off the plan would not be found; what they lose off the
raster are boxes that cover a channel in part.

## 4. A signal on the tuned frequency

The rule named a narrow box on the tuned frequency with a steady line in the average. The surrogate meters send one keyed pattern again and again: their spectrum is some 15 steady lines 4 to 7 kHz apart, and one lies 1 kHz from the centre. Two faults: the line was not asked how much of the box it holds
(0.022 to 0.029 of it here; NB-IoT 0.008 to 0.018), and a box that fills the recording has nothing before or after it, which was read as "no step in power".
**Repair** (`pipeline/artefacts.py`, `explains`):
- the line holds at least `CENTRE_SHARE` = 0.05 of the box, in the average or during the box (recorded leakage: 0.116 at least);
- a box whose power steps up by `CENTRE_ON_DB` = 10 dB is a burst (recorded leakage: 9.2 dB at most), unless a line holds 0.4 of it; and by `CENTRE_LINE_ON_DB` = 15 dB even then, unless the box begins the recording. The four recorded boxes above 10 dB (15 to 26) begin at 0.0 s and are 95 to 99 % one
  line, the receiver settling: they keep the name. The scene at 5250 MHz had eight such boxes at each level, FM without speech and two pieces of BPSK and QPSK, 18 to 68 dB above the time around them;
- a box without a time outside it is not taken for steady, neither here nor for the phase noise's skirt (the 802.15.4 emission).

Measured, x410 with true boxes, the 35 recordings of the classes at the tuned frequency and of the hopping surrogate (of 88; of the rest, 5 of 16 plain OFDM ran and are unchanged, and 11 OFDM, 8 of 5G, 9 meters and 20 of noise are owed: `gpu_owed.sh truth`; none of these is narrow and at the tuned frequency):

| emission | labelled as leakage before | now | reads now |
|---|---|---|---|
| surrogate meters | 9 of 9 | **0** | `~ISM_900MHz_device` 6, `~ISM_900MHz_device/RFID_reader` 3: the band's label, as elsewhere in the band; the variant is stage 1's and not right |
| NB-IoT | 2 of 7 | **0** | `signal` |
| 802.15.4 | 1 of 9 | **0** | `signal` |
| LoRa | 0 of 8 | 0 | verified, 8 |

The composed scene, +14 dB, run whole on the repaired rule: 7 of its 8 boxes lost the name (6 FM bursts, 1 BPSK) and nothing else changed among 3,594; the eighth, a QPSK burst of 40 us, stood at 18.4 dB, under the 20 dB the limit was in that run; it is 15 dB now, and this box measured again by itself is not explained any more. At +24 dB the rule was asked by itself: none of the eight is explained any more.

**The cost on recorded looks: none of the boxes that had the name lost it.** Of all stored looks of both radios that reach none of the three bands out of bounds, 21 have boxes so labelled (19 of the N320, 2 of the X410). Their 181 boxes were measured again with the old and the new rule: the old one names 155 today
(the rest were stored by older code), the new one the same 155. The X410 gives one box only.

## 5. Label text

New field `shown_as: {waveform: {variant: text}}` of a record (`core/library.shown_as`), read by `_label_for`:
- `wifi_ofdm_5mhz` reads `WiFi_OFDM_5MHz`; with a maker's address in a frame that passes, `Drone_control_video_OFDM/DJI_5MHz` as before.
- Verified 802.11n, ac, ax and be name their format (`~WiFi_5GHz/HE_ax`), in the records of 2.4, 5 and 6 GHz that list them. These four share the rule by which equal signalling fields count once, and each verifier rests on the format's own signalling field. Where stage 1 had read "OFDM" from the non-HT part, the format replaces it.
- The other ids whose confirmations came down on 2026-12-28 lose nothing: the radiosondes name their maker from verified up already (`names_variant`), `iridium`, `gps_l1_ca`, `dsrc_80211p`, `public_safety_4940` and `wifi_halow_80211ah` are alone on their records. `itron_ert` and `zwave_lr_912`, which share the
  record of 902-928 MHz, read as the band's device and name themselves now (`~ISM_900MHz_device/ERT_meter`, `/Z-Wave_LR`; by test only, no set here has one at verified). The other ids of that report's list confirm on one frame and were not looked at.

Measured:

| | before | now |
|---|---|---|
| ORACLE at 2452 MHz, 12 recordings, 12 verified | `~Drone_control_video_OFDM` | `~WiFi_OFDM_5MHz`, 12 |
| POWDER at 2452 MHz, 40 recordings, 30 verified | `~Drone_control_video_OFDM` | `~WiFi_OFDM_5MHz`, 30 |
| DroneDetect_V2, Mavic Mini, CLEAN, the three files the harness draws | `Drone_control_video_OFDM/DJI_5MHz`, confirmed | the same, 3 of 3 |
| the scene at 5250 MHz, +24 dB | `~WiFi_5GHz`, 802.11ax verified | `~WiFi_5GHz/HE_ax`, 42 |

**Not complete: the track's own text.** `lut_boxes.csv` and the annotations of boxes are right; the `estimate` column of `lut_regions.csv`, boxes an emitter labels, the tight boxes made from emitters and the live loop still put record and variant together themselves (`cascade.ladder_steps`, `Emitter.label` and `Emitter.row`,
`tighten._of_emitter`), files that are not this package's. The change is one call in each; `<scratchpad>/truthfix_g/shown_as_elsewhere.patch` has it (one import and one or two lines a file). Tried in a copy of the tree: on the 12 ORACLE recordings the track says `~WiFi_OFDM_5MHz` as its boxes do, and the DJI capture of the synthetic set keeps `Drone_control_video_OFDM/DJI_5MHz`. The live loop (`scheduler.py`, `live_emitters.py`) is not in the patch.

## 6. Pinned cells that move (not edited)

**Synthetic set, stage 1.** 272 of the 300 captures, the measurements stored once on the old code and decided with the old and the new: no label, no list of records asked and no score moves, but one score nobody reads (`lora_us915` 0.011 -> 0.079 in one RFID capture, still not asked). **So stage 1 moves no pinned
cell of these.** The other 28 captures reach 960-1400 or 225-400 MHz and were not opened (`left_out.json`: DME, 1030 / 1090 MHz, UAT, L-band radar, 315 MHz remotes, one VHF television); no record of those bands states a subcarrier spacing except `atsc3_tv`, whose three captures elsewhere do not move, and none is
changed here, so nothing is expected to move. The reviewer's whole run will say.

| table | capture | row | column | old | new | why |
|---|---|---|---|---|---|---|
| `lut_synth_regions_ladder.csv` | `synth_drone_link_ofdm+wifi_ofdm_5mhz_01_c2411.229M_r10M_snr18` and `..._02_c2444.568M_r50M_snr20` | 0 | `box_labels` | `confirmed:Drone_control_video_OFDM/5MHz:7` | `confirmed:WiFi_OFDM_5MHz:7` | frames that pass, no maker's address (both captures and the third of the kind classified whole on NumPy: these two cells differ and no other) |
| the same, and `lut_synthetic_rows_ladder.csv` | the same two | 0 | `estimate` | `Drone_control_video_OFDM/5MHz` | unchanged here; `WiFi_OFDM_5MHz` with the patch of section 5 | the track's own text |
| `real_regions_ladder.csv` | `n320_ism900_900-930MHz_c915M_r30p72M_g60_ch1` | 21, 28, 29, 35, 53, 61, 65, 68, 72, 77 | `decode_attempts` | ... | ends `;lora_us915:candidate` more | asked off the raster |
| the same | the same | 29 | `in_band` | `ism900_fhss_beacon_a:confirmed` | `ism900_fhss_beacon_a:confirmed;lora_us915:confirmed` | a LoRa packet elsewhere in this wide band, found on its own channel before |

The other captures of `real_regions_ladder.csv`: seven (700 and 850 MHz, FM, television, the two at 2.4 GHz, channel 36) have the same stage-1 labels, scores and lists of records asked with the old and the new code, their leakage boxes keep the name, and none holds a verified 802.11n, ac, ax or be box whose
text would change: no cell should move. The eighth (1078-1102 MHz) was not opened; nothing changed here concerns it.

## 7. How to repeat

- Truth runs: `python -m tools.truth_run run <set> --fc <Hz> --work <scratch> --cpu`, then `score`, `tools.truth_score card` and `compare`.
- Stage 1 alone: `s1dump.py`, `s1dumpw.py` (stored measurements), `s1score.py` (the decision with the tree in `PYTHONPATH`), `cmp.py` (what moved), `unk.py` (the scene at another centre), `pk.py` (peaks at a record's spacing).
- Leakage: `looks2.py` (which stored looks have such boxes), `dcboxes.py` (measured again), `cen.py` (x410).
- Tests: `tests/test_truth_repairs.py`, `tests/test_artefacts.py` (`test_an_emission_on_the_tuned_frequency_is_not_the_leakage`: its three cases fail on the old rule).

Suites on NumPy: fast 6,504 passed, 575 skipped (90 minutes, at `0fb2c82`; one constant of `artefacts.py` went from 20 to 15 dB while it ran, and the truth branch was merged after it: the seven test files these touch were run again, 148 passed, 2 skipped); `tests/test_truth_sets.py -m data` 1 passed, 1 skipped (the slow part);
`truth_score compare` on everything run here: nothing worse, exit 0 (83 rows of the pinned table were not run); LoRaIQ stands at 262 against floors made from 252 and 156, which can be raised. `check-library`, `waveform_status --check` and `build_catalog_tables.py --check`: no problem. The stage-1 part of
the synthetic set was run by `s1dump.py` and `s1score.py` on copies of the metadata, not by `tests/test_lut_synthetic.py`, whose `--no-classify` scores an existing report only.

## 8. Not done, not known

- **The device.** Nothing here ran on it. `<scratchpad>/truthfix_g/gpu_owed.sh` (parts `tests truth scene looks synth`) runs the changed rules' tests, items 2 to 4 on their sets, the scene at 5250 MHz, six recorded looks and the synthetic set, each step waiting for the device. The new code is host arithmetic on
  numbers both engines already gave; `at_start` is a flag, not a measured number.
- **x410 whole**: 40 of 88 recordings with true boxes, 0 with the detector's.
- **An emission on the tuned frequency that steps up by less than 10 dB** and has a line in the average, or by less than 15 dB and is mostly one line, still reads as leakage: recorded leakage flickers by up to 9 dB. No data set here has such a signal.
- **A carrier without modulation that fills the recording at the tuned frequency** cannot be told from leakage by this rule and is still called so.
- **OcuSync's 18 MHz link on a Wi-Fi channel of 5.8 GHz** agrees with everything `lte_laa_b46` asks for; stage 1 guesses LAA until the drone's verifier answers (it does, in the synthetic set). Of the synthetic LAA captures one of three has a guess, before and after; no LAA from the air is on this machine.
- **The ceiling of 2** was set on synthetic LTE and NR, the scene, T-PRIME and the LTE scene. On 48 recorded looks (4,893 tracks, first pass of each, of the 73 looks in bounds and not recorded twice; the X410's five wide ones and 20 of the sweep's were not reached) it takes one guess: `~cellular_uplink_700` on a track 0.32 MHz wide at 704.5 MHz, peak 15.2 kHz at more than 0.17. That may be a real uplink of one or two resource blocks:
  over so narrow a band the correlation has not died out at 67 us. Everything else is as it was.
- **LoRa**: whether the 10 more questions a second of 900 MHz delay the live loop was not measured; its loop asks from the same scores.
- **Track text, emitters, tight boxes and the live loop** keep the old words until the patch of section 5 is taken.
- The 28 synthetic captures out of bounds, and any stored look that reaches those bands (14 of the wide ones), were not opened.

## Reviewer's section (2026-12-30)

Read: every changed line under `nacw/` and the records, the tests. Joined with the evidence package on `integ-truthfix-2026-12-29` (from `main` `8209d1e`), with the patch of section 5 taken (`7de52b8`: the track's text, the emitters' rows and the tight boxes say what was shown too). Everything below is that joint tree on the device, unless it says NumPy. The live loop keeps its words until its next package.

**Suites.** Plug-in, annotations and tight boxes 218 passed; fast suite 7,168 passed, 14 skipped, 2 failed, both in the other package's burst search and fixed (`86db21f`).

**The 27 stored looks** (35,565 boxes) against the device runs of the tree before: no box moved by this package. In particular every box called the receiver's leakage keeps that label, and asking LoRa off its raster changes no label in the four looks at 900 MHz (the list of what was asked grows by one id).

**Pinned cells, read one by one and written from NumPy reference runs of the joint tree** (`86db21f`):

| table | cells | what |
|---|---|---|
| recorded captures, 900-930 MHz | `decode_attempts` of 10 tracks, `in_band` of 1 | this report's list: `lora_us915` is asked, and one track now lists the LoRa that was confirmed in its band |
| recorded captures, 2419-2431 MHz | one box of track 158 from `~DC_spur_LO_leakage` to `signal` (three cells of the row, two of the box table) | **not in this report's list**. A box of 0.16 ms and 85 kHz at the tuned frequency, between leakage boxes of 61 kHz: keyed, so left open. In that band a hop crossing the centre is the likely thing; accepted |
| synthetic set | `estimate` and `box_labels` of two captures of 802.11 at 5 MHz | this report's list |

**One thing the label change needed and did not have.** The synthetic set's score compared the label with the record's name and would have called those two captures wrong at confirmed. `tests/test_lut_synthetic.py::score` now takes the record's own text for the waveform that was sent (`shown_as`) as the truth's label. The pinned scores: 272 exact and 0 wrong of 300, as before.

**Not taken from section 6 (suggestions), kept for the next package:** raster marks for six more records, `requires_strict` for another 5 GHz record, and the wrong best guesses a box takes from its track (1,213 `~WiFi_5GHz` on the composed scene), which is the larger repair.

**Still owed.** This package's own device script (`truth`, `scene`) and the whole truth run with this tree, into a new work folder; the numbers of section 1 are NumPy's until then.

