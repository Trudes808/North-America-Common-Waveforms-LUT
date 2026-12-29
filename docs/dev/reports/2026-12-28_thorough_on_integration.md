# The thorough file mode on the integrated tree (99 ids)

Branch `integ-thorough-2026-12-28`, from `integ-final-2026-12-28` at `0a80951`. NumPy engine only: nothing here ran on the device (owed: `<scratchpad>/thorough2/gpu_owed.sh`). Not pushed.
Scratch: `<scratchpad>/thorough2/`. The mode itself: `2026-12-27_phase23e_thorough_file_mode.md`.

## Results

@RESULTS@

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

Compared byte for byte; left out: run times (the seconds column of `lut_regions.csv` too), commit, date, folder names. The runs are of `a4f10d8`; the one code change after it (`49f9a80`) is in the comb alone.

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

Tests (`tests/test_thorough.py`, 19 cases, no samples: the made-up source raises when read): every ask planned by each way for boxes in, over and at the edges of each band, on two recordings a band, with the records as they are and with a record more that puts all 99 ids
there; a verifier with a fixed channel at 3500 MHz; UAT on a second channel; the caps. With the rule switched off 18 of them fail. Where the table allows an id it is still asked (all six are).

@LIMITRUN@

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

@PRICE@

## 4. False names with the option on

@NEG@

## 5. The stored looks

@LOOKS@

## 6. For and against making it the default

@DEFAULT@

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

@MEM@

## 8. Not done, not known

@OPEN@

## 9. Suites

@SUITES@
