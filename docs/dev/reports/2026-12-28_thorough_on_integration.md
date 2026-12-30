# The thorough file mode on the integrated tree (99 ids)

Branch `integ-thorough-2026-12-28`, from `integ-final-2026-12-28` at `0a80951`. NumPy engine only: nothing here ran on the device (owed: `<scratchpad>/thorough2/gpu_owed.sh`). Not pushed.
Scratch: `<scratchpad>/thorough2/`. The mode itself: `2026-12-27_phase23e_thorough_file_mode.md`.

## Results

`--thorough` is on the tree of 99 ids. The default is byte for byte the base's wherever compared. Against the same boxes without the option:

| | default | `--thorough` |
|---|---|---|
| **finds more**: 2387-2487 MHz look, boxes confirmed / verified | 880 / 70 | **1,038 / 91** |
| 2350-2550 MHz | 553 / 55 | **686 / 114** |
| 2452-2472 MHz | 174 / 19 | 184 / 19 |
| 2418.75-2431.25 MHz | 148 / 2 | 151 / 2 |
| the other 14 stored looks | 1,536 / 1,314 | 1,537 / 1,314 |
| **costs**: seconds, the 14 / the four at 2.4 GHz | 2,197 / 3,789 | 2,878 / 6,421 |
| **gets wrong**: names on signals that are not in the library, on noise | 0 of 6,202 boxes | 0 of 6,202 boxes |
| verified or confirmed names lost on the 18 looks | | **0** |

- **The bands** (225-400, 960-1215, 1215-1400, 3450-3550 MHz) are kept out of by a table with a test, not by what the records hold. The earlier package did ask there: two of its four ways to plan an ask reached into 3450-3550 MHz (section 2).
- **The larger family** costs one find (BR/EDR at 2425 MHz) and probably one level on 8 boxes. None of the 44 new ids was found by the comb on a stored look.
- **ExpressLRS and the wireless microphone** are not asked: they cannot verify.
- **A folder run** lets each capture go when it is done: forty captures peak at 7.2 GB instead of 21.3 (batch), 9.9 instead of 26.8 (legacy), every file the same (section 7).

*Seconds are of a shared machine.*

## 1. The merge, and the default

`phase23e-thorough` `20ad460` merged as `a83ffb0`. Three files conflicted; in each both sides had added, neither had changed the other's rule:

| file | conflict | taken |
|---|---|---|
| `nacw/pipeline/emitters.py` | two imports in one place | both |
| `tools/wideband_looks.py` | options handed to the process of one look: the base's `--min-rate`, `--max-rate`; the branch's list `more` | the base's two, then `more` (it holds `--split-wide` already) |
| `docs/ANNOTATIONS.md` | a new section on each side at the end | both, the radiosondes first |

What merged without a conflict and still did not fit, because the tree has searches now that the branch did not know:

| what the tree has | what the comb did | now |
|---|---|---|
| satellite navigation searched box or no box (`emitters._buried`), without a note | asked the three ids a second time (8 to 60 times the cost of another id), and could have let them name a box | the search notes its channels; without the emitter search the comb asks them itself; they never go into the pool that names boxes |
| hoppers searched on every channel, box or no box (`UNBOXED`: the R900 and Gridstream meters, the oven) | asked them again at the pieces of each box, between their channels | not asked again |
| finds of one wide signal on neighbouring channels count once (`Verifier.same_within_hz`: the OcuSync downlink, Iridium) | would have listed each | the comb applies the same `_apart` once all channels of the id are in; Iridium is drawn at its bursts' own carrier, as in the search |
| levels by design (`ceiling`) | asked ids that cannot verify | section 3.2 |

One fault of the branch itself, found by a test on the larger family: under a time budget a waveform was missing from `unasked` when another search had asked *some* channel over the box. It is listed now, and is not called `refused`.

**The default is the base's.** Without the option, this branch against a copy of `0a80951`:

| set | compared | different |
|---|---|---|
| ten synthetic captures (`ais`, `bluetooth_le_ext_adv`, DroneID, 433 MHz sensors, 800 MHz trunked, `iridium`, ADS-B, `meteor_m_lrpt`, WFB video, satellite radio), annotations written | 25 files | 0 |
| six stored looks: 2418.75-2431.25 MHz, 2452-2472 MHz, 900-930 MHz, 73-123 MHz, 850-900 MHz, 1929-1991 MHz | 47 files | 0 |

Compared byte for byte; left out: run times (the seconds column of `lut_regions.csv` too), commit, date, folder names. The runs are of `a4f10d8`. The final tree (`f20379c`, with the live loop merged and the step of section 7) against the final base `964a670`, the same ten captures: 25 files, 0 different; section 7 compares 60 more captures and two looks.

## 2. The bands the comb keeps out of

One table, `nacw/pipeline/limits.py`, read before an ask is planned:

| band | asked |
|---|---|
| 225-400 MHz | nothing |
| 960-1215 MHz | `dme`; `ssr_interrogation_1030` at 1030 MHz; `mode_s_adsb_1090`, `ssr_mode_ac_reply_1090` at 1090 MHz; `uat_978`, `uat_978_ground_uplink` at 978 MHz; nothing on another channel than its own |
| 1215-1400 MHz | nothing |
| 3450-3550 MHz | nothing beyond the default (which searches the block of `nr_fr1_dl`) |

An ask whose channel (the width of the emission) overlaps a band is dropped and counted: `band_limited` per waveform in `run.json`, `<id>:band_limit` in the box's `unasked`. Where the place of a channel would have to be looked for in the samples, the box counts as one
ask, and the samples are not read: a box is cut into pieces only outside the band.

**It was not only a matter of the records.** The check by planning alone (`Plan`) finds nothing in 3450-3550 MHz, because it looks at one of the four ways an ask is made. The other ways did go there, by the record `cell_3450_tdd`:

| way in | before | now |
|---|---|---|
| channels of the open and the explained boxes (`Plan.asks`) | none, by the records | none, by the table |
| seldom drawn stations and cells (`emitters.find_rare`) | the 5G block search on channels that boxes cover for less than a fifth of the time, which the default leaves out | dropped |
| a box on its own time (`own_time`) | the 5G block search on the samples of each run of boxes | dropped |
| the caps on tracks (600 measured, 400 tried), which the mode lifts | lifted there too | the default's caps stay for tracks that touch a band of the table |

Tests (`tests/test_thorough.py`, 27 cases, no samples: the made-up source raises when read): every ask planned by each way for boxes in, over and at the edges of each band, on two recordings a band, with the records as they are and with a record more that puts all 99 ids
there; a verifier with a fixed channel at 3500 MHz; UAT on a second channel; the caps. With the rule switched off 18 of them fail. Where the table allows an id it is still asked (all six are).

On a stored look (3400-3600 MHz, a whole run, label and level columns read): 6 asks of `nr_fr1_dl` dropped, no label differs from the default's. The earlier package made such asks there (its report lists the look with five channels asked); it found nothing.

## 3. The forty-four ids

### 3.1 How each is asked, and what a channel costs

`centre_tolerance`: how far off the centre asked an emission may lie, as a share of the cut, measured as before (test transmitter, 20 dB, 6 cases, seven distances up to 0.3; and 20 more cases for eight of them): 0.25 where nothing is lost at 0.3, else a step of 0.05 or more
below the first loss. Seconds: one channel, one second of noise, one process.

| id | the comb finds its channels by | best level | tolerance | s |
|---|---|---|---|---|
| `analog_video_fpv` | pieces of a box as wide as it | verified | 0.25 | 1.73 |
| `bluetooth_le_ext_adv` | raster, where a box touches | confirmed | - | 1.75 |
| `cv2x_pc5` | the boxes' bands joined | confirmed | - | 0.32 |
| `dji_droneid_ocusync` | places: every channel by the emitter search, box or no box; the comb adds those at the edge | confirmed | - | 1.90 |
| `dji_lightbridge_link` | raster, where a box touches | verified | - | 1.63 |
| `dji_lightbridge_uplink` | raster, where a box touches | verified | - | 0.34 |
| `dji_ocusync_link` | raster, where a box touches | verified | - | 2.01 |
| `dji_ocusync_uplink` | places: every channel by the emitter search, box or no box; the comb adds those at the edge | verified | - | 0.39 |
| `drone_wifi_link` | its own channel plan | confirmed | - | 3.86 |
| `dsrc_80211p` | its own channel plan | confirmed | - | 1.95 |
| `edacs_control` | pieces of a box as wide as it | confirmed | 0.25 | 0.04 |
| `expresslrs_2g4` | not asked: cannot verify | candidate | - | 1.29 |
| `expresslrs_900` | not asked: cannot verify | candidate | - | 0.79 |
| `galileo_e1_os` | by the emitter search, box or no box; names no box | confirmed | - | 11.27 |
| `glonass_l1of` | by the emitter search, box or no box; names no box | confirmed | - | 7.09 |
| `gps_l1_ca` | by the emitter search, box or no box; names no box | confirmed | - | 5.01 |
| `iem_ifb_fm_stereo` | pieces of a box as wide as it | verified | 0.25 | 0.06 |
| `ils_localizer` | 40 fixed places, box or no box | verified | - | 0.04 |
| `iridium` | raster, where a box touches | confirmed | - | 0.11 |
| `itron_idm` | pieces of a box as wide as it | confirmed | 0.20 | 0.14 |
| `lte_laa_b46` | its own channel plan | verified | - | 4.95 |
| `meteor_m_lrpt` | pieces of a box as wide as it | confirmed | 0.25 | 0.09 |
| `microwave_oven` | every channel by the emitter search; the comb adds none | verified | - | 2.10 |
| `motorola_type2_control` | pieces of a box as wide as it | confirmed | 0.25 | 0.04 |
| `neptune_r900` | every channel by the emitter search; the comb adds none | confirmed | - | 0.26 |
| `nordic_esb_2g4_gfsk` | raster, where a box touches | confirmed | - | 6.83 |
| `packet_9600_g3ruh` | pieces of a box as wide as it | confirmed | 0.15 | 0.03 |
| `public_safety_4940` | its own channel plan | confirmed | - | 2.43 |
| `radiosonde_dfm` | pieces of a box as wide as it | confirmed | 0.05 | 0.03 |
| `radiosonde_imet4` | pieces of a box as wide as it | confirmed | 0.15 | 0.03 |
| `radiosonde_lms6` | pieces of a box as wide as it | confirmed | 0.10 | 0.04 |
| `radiosonde_rs41` | pieces of a box as wide as it | confirmed | 0.10 | 0.04 |
| `remote_id_astm_f3411` | 3 fixed places, box or no box | confirmed | - | 1.69 |
| `remote_id_wifi` | its own channel plan | confirmed | - | 4.71 |
| `sensor_telemetry_433` | pieces of a box as wide as it | confirmed | 0.25 | 0.11 |
| `sirius_xm` | 6 fixed places, box or no box | verified | - | 0.65 |
| `sirius_xm_terrestrial` | 3 fixed places, box or no box | verified | - | 0.47 |
| `vhf_dsc_ch70` | raster, where a box touches | confirmed | - | 0.03 |
| `vor` | 160 fixed places, box or no box | verified | - | 0.07 |
| `wfb_broadcast_video` | its own channel plan | confirmed | - | 4.36 |
| `wifi_halow_80211ah` | its own channel plan | confirmed | - | 1.04 |
| `wifi_ofdm_5mhz` | 13 fixed places, box or no box | confirmed | - | 1.00 |
| `wireless_mic_uhf` | not asked: cannot verify | candidate | - | 0.09 |
| `zwave_lr_912` | 2 fixed places, box or no box | confirmed | - | 0.48 |

### 3.2 Ids that stop at a best guess

`expresslrs_900`, `expresslrs_2g4` and `wireless_mic_uhf` have `ceiling == Level.CANDIDATE`: no answer of theirs can reach verified. **The comb does not ask them.** Nothing it could find would name a box, "asked, nothing shown" would be written as `refused` although the test may have
shown just what it can show, and each would take its share of W from the others. The box says `<id>:best_guess_only` in `unasked`, and is not told `refused` of them where the ladder asked. The best guess itself (`~ExpressLRS`) is made by the default as before.
The ids that have no check but can verify (`ceiling == Level.VERIFIED`: VOR, ILS, satellite radio, the DJI links, analogue video, the oven, LTE on unlicensed channels, in-ear monitors) are asked like any other, pay like any other, and stop at verified.

### 3.3 Known places without a box

One second of made-up noise, one box far from every channel, NumPy, seconds on a shared machine:

| recording | default | with the option | of which known places |
|---|---|---|---|
| 1575.42 MHz, 10 MSps (GPS, Galileo) | 16.5 | 16.0 | 15.4, by the emitter search, so in the default as well |
| 1601.7 MHz, 20 MSps (GLONASS) | 6.6 | 6.7 | 5.8, the same |
| 1590 MHz, 61.44 MSps (all three) | 30.5 | 29.2 | 26.6, the same |
| 2332.5 MHz, 31.25 MSps (satellite radio, 9 channels) | 3.8 | 3.2 | 2.1, the same |
| 113 MHz, 20 MSps (160 VOR and 40 ILS channels) | 1.2 | 13.6 | 2.4 |
| 915 MHz, 30.72 MSps (Z-Wave, 4) | 2.0 | 2.7 | 1.2 |
| 2437 MHz, 100 MSps (13 channels of 5 MHz Wi-Fi, 5 of DroneID, 3 advertising channels for 3 ids) | 3.6 | 65.5 | **62.5** |
| 5787 MHz, 125 MSps | 24.2 | 29.1 | 0 (none in the comb) |

So the ids below the noise cost the option nothing: the default searches them already, box or no box, and no budget holds that back. What is dear is 2.4 GHz at a high rate. **The order now:** open boxes first, then boxes on their own time, then the known places no box touches, then what lies under
confirmed boxes; a `--time-budget` cuts from the end. Before, the known places went in with the boxes by cost alone. `run.json` has their number and seconds (`known_places`).

### 3.4 The price

`looks = 4 W c`. W, the waveforms planned for a box, over the boxes the comb asks something of ("before": the 55 ids of the earlier package on the same boxes):

| looks | W before: median, largest | W now: median, largest |
|---|---|---|
| 900 MHz, three | 2 to 3, 5 | 3 to 5, 7 |
| 850 MHz, four | 2 to 6, 6 | 2 to 8, 8 |
| FM, three | 0, 1 | 1, 2 |
| 3400-3600, 3700-3900 MHz | 1, 1 | 1, 1 |
| 1929-1991, 2107-2157 MHz | nothing left to ask | the same |
| 2387-2487 MHz | 9, 11 | 12, 17 |
| 2350-2550 MHz | 3, 13 | 5, 21 |

So the family is up to 1.6 times larger: 0.2 of a decade on a bound, 0.7 of a bit on a check. Each find was judged with both charges:

- **One find is lost to the charge alone**: BR/EDR at 2425 MHz in the 2350-2550 MHz look, verified by the earlier package, 10^-7.7 before a charge of 5,440 looks: it now misses 10^-4 by a few hundredths. All 104 other finds of that look, and all of the other looks, keep their level.
- Box by box against the earlier package's stored runs: 8 boxes at 2.4 GHz that held a waveform confirmed hold it verified (LE data 6, BR/EDR 2). The charge is the likely cause (a box pays in bits too); not traced one by one.
- Not the charge: HD Radio at 92.5 MHz (17 boxes confirmed > verified) and one `nr_ul` box at 850 MHz are the same in the default of this tree, and come from its repairs.

**What is dear.** At 2350-2550 MHz the comb took 1,871 s, longer than the whole default; 878 s of them are 25 channels of `dji_ocusync_link` (18 MHz wide, 35 s each), which the default only samples in four short pieces, 382 s BR/EDR, 191 s LE data. Nothing was found on the 25.

## 4. False names with the option on

`tools/audit_thorough.py`: half a second at 20 MSps, up to 24 boxes a scene, half of them the burst's own, half five times as long and four times as wide; the whole file mode, default and with the option. To the earlier fourteen bands nine are added: 433.92, 1575.42, 2332, 5800, 5900 MHz as asked, and 137.5, 411, 1621 and 4965 MHz.
New as a source set, `returning`: the four `REPEATING` sources and noise that repeats at the own period of the waveform it is shaped like, up to 0.4 s long (the others last 0.08 s at most).

| source | scenes | boxes | verified or confirmed: default | `--thorough` |
|---|---|---|---|---|
| signals that come back | 46 | 1,104 | 0 | 0 |
| signals no waveform makes (all of `OTHER`: 20 kinds, the same four and `periodic noise` among them) | 46 | 1,104 | 0 | 0 |
| test transmitters of other bands | 23 | 435 | 0 | 0 |
| boxes on noise | 23 | 552 | 0 | 0 |
| recordings with nothing on the port, two radios, 50 to 125 MSps, their own detector's boxes | 24 | 3,007 | 0 | 0 |

There is no finding to name, so no expected failure was added to the tests. 0 of 6,202 boxes says less than 5 in 10,000 (95 %) for these sources, not 10^-4. Two scenes a band were run of the first two rows and one of the others (the earlier package: six, three and two); the machine was too crowded for more.

## 5. The stored looks

Default (`0a80951`) against `--thorough` (`a4f10d8`; the two 2.4 GHz looks of 100 and 200 MSps `49f9a80`), one process a look, NumPy, a shared machine: seconds are good to a third at best. The three FM looks again on the later base: below.

| look | boxes | default: confirmed / verified / best guess / open | thorough | tight boxes confirmed | channels the comb asked | seconds |
|---|---|---|---|---|---|---|
| OTA cell1900_pcs_downlink_1929-1991MHz | 572 | 195 / 1 / 130 / 246 | the same | 29 > 29 | 1 | 84 > 118 (comb 2) |
| OTA cell2100_aws_downlink_2107-2157MHz | 1,486 | 401 / 169 / 777 / 139 | the same | 13 > 13 | 1 | 260 > 285 (comb 2) |
| OTA cell850_downlink_850-900MHz_offcentre | 1,615 | 113 / 0 / 1139 / 363 | 114 / 0 / 1138 / 363 | 123 > 125 | 3,219 | 54 > 72 (comb 19) |
| OTA cell850_uplink_814-876MHz_wide | 2,493 | 389 / 1 / 1960 / 143 | the same | 208 > 208 | 2,950 | 73 > 106 (comb 18) |
| OTA fm_broadcast_69-119MHz_wide | 1,715 | 25 / 696 / 226 / 768 | the same | 24 > 24 | 226 | 45 > 80 (comb 5) |
| OTA fm_broadcast_88-108MHz | 1,804 | 64 / 169 / 1064 / 507 | the same | 9 > 9 | 44 | 32 > 35 (comb 3) |
| OTA ism900_900-930MHz | 2,111 | 5 / 0 / 2020 / 86 | the same | 6 > 6 | 152 | 163 > 205 (comb 69) |
| sweep cell_850_ul_wide_ul_dl_814.28-875.72MHz | 1,378 | 124 / 8 / 1104 / 142 | the same | 391 > 441 | 783 | 76 > 106 (comb 13) |
| sweep cell_cband_tdd_3400-3600MHz | 625 | 0 / 0 / 507 / 118 | the same | 0 > 0 | 5 | 452 > 480 (comb 35) |
| sweep cell_cband_tdd_3700-3900MHz | 253 | 38 / 26 / 189 / 0 | the same | 29 > 29 | 22 | 656 > 879 (comb 160) |
| sweep fm_broadcast_73-123MHz | 641 | 123 / 243 / 37 / 238 | 123 / 243 / 63 / 212 | 85 > 85 | 225 | 56 > 104 (comb 8) |
| sweep ism_900_generic_899.64-930.36MHz | 1,920 | 13 / 0 / 1819 / 88 | the same | 26 > 26 | 213 | 84 > 189 (comb 110) |
| sweep ism_900_generic_narrow_913.75-926.25MHz | 426 | 15 / 0 / 312 / 99 | the same | 14 > 14 | 78 | 63 > 97 (comb 45) |
| sweep wifi_2g4_2387-2487MHz | 1,828 | 880 / 70 / 659 / 219 | 1038 / 91 / 526 / 173 | 2738 > 3458 | 173 | 1371 > 1662 (comb 273) |
| sweep wifi_2g4_wide_2350-2550MHz | 2,191 | 553 / 55 / 1412 / 171 | 686 / 114 / 1256 / 135 | 2233 > 2916 | 277 | 1886 > 4074 (comb 1871) |
| sweep_b cell_850_dl_856.5-906.5MHz | 865 | 31 / 1 / 677 / 156 | the same | 30 > 30 | 419 | 99 > 125 (comb 14) |

And two narrower 2.4 GHz looks, not in the earlier table:

| look | boxes | default | thorough | tight boxes confirmed | channels | seconds |
|---|---|---|---|---|---|---|
| sweep wifi_2g4_between_ch3_ch5_2418.75-2431.25MHz | 346 | 148 / 2 / 157 / 39 | 151 / 2 / 156 / 37 | 609 > 623 | 5 | 169 > 249 (comb 9) |
| sweep wifi_2g4_ch11_2452-2472MHz | 374 | 174 / 19 / 150 / 31 | 184 / 19 / 147 / 24 | 202 > 221 | 8 | 363 > 435 (comb 4) |

Every box whose label changed, by kind (all 18):

| change | boxes |
|---|---|
| contents gained | 568 |
| best guess > confirmed | 258 |
| best guess > best guess, another name | 214 |
| open > best guess | 85 |
| best guess > verified | 65 |
| open > confirmed | 33 |
| best guess > open (what it holds is now listed) | 30 |
| open > verified | 29 |
| verified > confirmed | 14 |
| confirmed > confirmed, another name | 13 |
| verified > verified, another name | 1 |

- **Nothing verified or confirmed is lost**: no waveform that a box holds in the default (label, `also` or `contains`) is missing with the option or stands at a lower level; 0 of the boxes of the 18 looks. The 14 boxes with another name keep the old one in `also` or `contains`.
- **The gain is at 2.4 GHz**, as before: BR/EDR on hop channels nobody asked, LE data, some 802.11b. None of the 44 new ids was found by the comb on any look. The one new id on these looks, `bluetooth_le_ext_adv`, is found by the default.
- **850 MHz**: the P25 carriers at 853.8506, 856.7131 (verified) and 857.1861 MHz and the DMR station at 859.89 MHz, as in the earlier report.
- **`nr_ul`** at 826.43 and 828.35 MHz (10^-12.5, 10^-7.1 after the charge) and at 3845.5 MHz (10^-11.4): the same three as before. They verify on the repaired verifier, which wants a cyclic prefix beside the comb, so they are OFDM uplinks and no keyed signal.
  The prefix is LTE's as well: that they are NR rests on the comb alone still.
- **73-123 MHz**: 26 open boxes become best guesses by the FM station at 98.9 MHz, as before.
- **3400-3600 MHz**: six asks dropped (`band_limited`: `nr_fr1_dl` 6), no label changed. Labels, levels and counts are all that was read.

**Copies the receiver makes.** The rule for products (`images.find_products`) runs after the comb and took back **0** of its finds, on any look: there is no meter or P25 pair to ask about among them. The older rule for the mirrored place did work: at 2387-2487 MHz it holds 39 finds for
copies with the option against 22 without, at 2350-2550 MHz 48 against 23, nearly all BR/EDR packets. No channel the comb found rests on copies alone (0 of the 181 finds).

**Labels that spread** (boxes named by a piece of an event another box holds whole), with the option: 23 at 2387-2487 MHz, 11 at 2350-2550 MHz, 16 at 2452-2472 MHz, 0 elsewhere; the earlier package had 23 and 11 on the first two.

![2.4 GHz, default beside thorough](../../figures/thorough_on_integration_2g4.jpg)

*2387-2487 MHz look, 50 ms of it. Frequency hoppers (small boxes) and tight boxes gained; the Wi-Fi blocks were known already.*

The base's FM repair came in after these runs: the three FM looks again on it, default and `--thorough`, have the same counts of every level as in the table, and the same 26 boxes change at 73-123 MHz.

## 6. For and against making it the default

The owner's decision. From these numbers:

- **For:** nothing verified or confirmed is lost on 18 looks; 384 boxes at 2.4 GHz (four looks) that were open or a best guess are verified or confirmed (confirmed boxes: 18 % more at 100 MSps, 24 % at 200); no false name so far (section 4); every box says what was asked.
- **Against:** outside 2.4 GHz it named one box more on 14 looks, for a third more time. At 200 MSps it took more than twice the default's time on NumPy. Never run on the device on this tree. None of the 44 new ids has been found by the comb on air.

An option for looks at 2.4 GHz and for recordings whose boxes stay open is what the numbers support today; a default needs the device's times.

## 7. File mode over a folder lets each capture go

Asked for by the reviewer while this ran: `classify` over a folder kept every capture to the end (76 GB after 237 synthetic captures). At the end of a capture's turn, `cascade.let_go` now drops what only its own labelling read:

| of a capture | read after the loop by | now |
|---|---|---|
| `source` (the samples, spectra, cuts), `box_stats["_ctx"]` (samples, pool of stage results, spectrum), `copies`, `notes`, `artefacts` | nothing. `--split-wide`, `relabel_boxes`, the tight boxes and the comb read them inside the loop | dropped |
| `combed` (the comb's asks, emitters, spectrum) | `run.json` and `lut_summary.json` read its figures | its `stats` alone |
| `tracks_`, `emitters` | `lut_emitters.csv` (which boxes lie in an emitter) | kept |
| `box_stats` without the context | `lut_summary.json` | kept |
| the loader's fields (`meta`, `detections`, `regions`, `rate`, `fc`, `data_path`), `n_total`, `analysed_s` | `write_recording`, `--in-place`, `tight_annotation` (place in samples) | kept |
| the rows (`_track`, `_class`, `_boxes`, `_emitters_of`), the added regions, the tight set | the CSV files, `write_recording`, `write_labels` | kept |

`emitter_annotation`, `emitter_span` and `split_annotation` run inside the loop already. Nothing after it needed the samples, so nothing had to move. Results and labels point at one another, so a collection is forced after each capture; without it the arrays could wait past the next one.
Test: with the default, `--thorough`, `--split-wide` and `--no-write`, no recording opened is alive after its turn, three captures each.

**Peak memory** (`/usr/bin/time -f %M`), forty synthetic captures spread over the set of 300 (4.3 GB of samples, the largest 0.25 GB), NumPy, `--attempt-decode --no-write`; before is `2153ea2`, after is this branch's `995ea96`:

| engine | before | after | seconds |
|---|---|---|---|
| `--measure legacy` | 26.8 GB | **9.9 GB** | 859 > 808 |
| `--measure batch` | 21.3 GB | **7.2 GB** | 789 > 739 |
| twenty other captures, `batch`, default | 11.9 GB | 5.5 GB | 235 > 266 |
| the same, `--thorough` | 12.3 GB | 6.0 GB | 717 > 859 |

What is left after a capture is its rows; the peak is one capture's own work. (Seconds on a shared machine: no difference can be read from them.)

**The files are the same.** Byte for byte but for run times, commit, date and folder names; for `--thorough`, "before" is this branch without the step (`0e178e7`):

| run | files | different |
|---|---|---|
| forty captures, `--no-write`, legacy and batch | 46 and 46 | 0 |
| twenty captures, default, written and `--no-write` | 46 and 26 | 0 |
| twenty captures, `--thorough`, written and `--no-write` | 47 and 27 | 0 |
| four captures, `--split-wide` written, and `--split-wide --no-tighten --no-write` | 13 and 8 | 0 |
| four copies of captures, `--in-place`: the report, and the input files themselves | 9 and 8 | 0 |
| two stored looks (900-930 and 88-108 MHz), default and `--thorough`, each written and `--no-write` | 60 | 0 |

A single capture needs what it needed: 3.5 GB on the first look, 2.3 GB on the second, before and after.

## 8. Not done, not known

- Nothing ran on the device.
- False names are counted on made-up scenes and on noise; 0 of n shows less than 3 / n, not the 10^-4 of the bounds.
- The 8 boxes at 2.4 GHz that fell from confirmed to verified against the earlier package are put down to the charge without tracing them.
- `dji_ocusync_link` takes half of the comb's time at 200 MSps. Asking it whole only where one of its short pieces shows something (as the emitter search does) would save it, and would give up links that send in fewer places than the four pieces; not decided here.
- Cutting a box at the edge of a band kept out of reads a tenth of the box's width beyond the edge, for the noise floor beside it. Nothing is asked there.
- The default's own search in 3450-3550 MHz (block of `nr_fr1_dl`) is unchanged and is not under this table.
- The satellite-navigation ids are the default's work and no `--time-budget` holds them back (up to 27 s a recording at 61 MSps).
- The truth sets of the earlier package (T-PRIME, LoRaIQ, the LTE set) were not run again on this tree.
- The gain per second of a `--time-budget` is still not measured.

## 9. Suites

NumPy, on `e7d5d25` (the code of `f20379c`: `964a670` merged; later commits change this report alone):

| run | passed | skipped (not run) | failed |
|---|---|---|---|
| fast suite, 3 h 26 min beside some fifteen other processes | 6,519 | 575 | 1: `test_synth_reproducible.py::test_the_same_samples_in_every_process`, a time limit of 300 s on a process of its own; run again alone: passed (129 s) |
| `tests/test_thorough.py` again by itself | 73 | 0 | 0 |
| live list with data and slow marks, 378 tests, in two parts | 304 | 69 | 0; **5 not run**: `test_live_order.py::test_each_later_id_...`, cases 1 to 5 of 6, stopped after half an hour in one |
| `python -m tools.waveform_status --check` | exit 0 | | |

Not run: `tests/test_real_captures.py`, `tests/test_wideband_looks.py`, the synthetic set, the slow negative sets (no verifier, bound or record is changed here).

**Owed on the device**, `<scratchpad>/thorough2/gpu_owed.sh`: the tests of the changed parts; the sixteen looks, default and with the option, against each other and against the NumPy runs; two rounds of the scenes of section 4; forty captures in one folder before and after the step of section 7.

**Limits passed.** None of the memory limits for the audit and the looks except once: the default at 2387-2487 MHz reached 8.2 GB beside another run, was stopped, and ran again alone. The "before" runs of section 7 took 26.8 and 21.3 GB, alone, as allowed. For some minutes three small processes ran at once.

## Reviewer's section (2026-12-29): read, and run on the device

**Read.** `nacw/pipeline/limits.py` and every caller: `thorough.Plan.asks`, `_allowed`, `_energy`, `own_time`, `emitters.find_rare`, and the caps on tracks in `cascade.run_capture`, `climb` and `later_windows`. The table is read before an ask is planned in each of them; where a channel's place would have to be found in the samples, the box counts as one ask and the samples of that band are not read. The default's own search in 3450-3550 MHz is not under the table and is unchanged, as section 8 says. `cascade.let_go` and its call in `nacw/cli.py`; `nacw/pipeline/asks.py` (nothing is noted unless a `Notes` is in use, so the default pays nothing). Nothing found against it.

**On the device** (`<scratchpad>/thorough2/gpu_owed.sh`, and the reviewer's suites on the branch with `main` merged, `6985676`):

| run | result |
|---|---|
| tests of the changed parts | 381 passed |
| 16 stored looks, default against `--thorough` | verified 1,439 to 1,519 boxes, confirmed 2,969 to 3,261, open 3,483 to 3,375; 252 best guesses and 26 open boxes confirmed, 65 and 29 verified; no level falls |
| the same looks, `--thorough` on NumPy against the device | no box differs |
| **the default on the device against the reviewer's runs of the tree before this branch** | **16 looks, 21,923 boxes, all equal** in label, level, waveform, basis and bound |
| seconds on the device, the 16 looks | 368 to 485 (+32 %); the 200 MSps look at 2.4 GHz 116 to 145 (on NumPy 1,886 to 4,074) |
| false names: scenes of signals that come back and of other signals, own and wide boxes | 0 verified, 0 confirmed in 4 x 276 boxes, default and `--thorough` |
| 3400-3600 MHz look, whole runs, label and level columns | 625 boxes equal with and without the option; 6 asks of `nr_fr1_dl` dropped by the table |
| a folder of forty captures, peak memory on the device | 6.2 GB to 2.9 GB; every file equal but for the library's folder in `lut_summary.json` (the two trees lie in different folders) |
| plug-in, annotations, tight boxes | 218 passed |
| recorded captures | 13 passed |
| synthetic set, 300 captures in one folder | 1 passed: the pins of the default hold on all 300 |
| fast suite | 7,113 passed, 14 skipped |

**What the device changes in section 6, and the decision.** The time against the option was measured on NumPy, where the 200 MSps look took more than twice as long. On the device the option costs a third more over the 16 looks and a quarter more at 2.4 GHz, for 18 to 24 % more confirmed boxes at 2.4 GHz, one box more elsewhere and nothing lost. On these numbers the owner decided (2026-12-29): the thorough mode becomes the default of `nacw classify`, and a flag runs the quick mode that is the default in this tree. That change is a package of its own (`thorough-default-2026-12-29`); in this merge `--thorough` is still an option.

**Owed.** The truth sets with the option (the truth run's next step). `dji_ocusync_link` asked whole only where a short piece shows something: not decided; it is half of the comb's time at 200 MSps. The 8 boxes that fell from confirmed to verified against the earlier package were not traced.
