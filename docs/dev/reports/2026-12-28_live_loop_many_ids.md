# The live loop with ninety-nine ids: the repair on the integrated tree, late work, and who waits for whom

2026-12-28, branch `integ-live-2026-12-28`, from the integrated tree `a6bd5cd`. Scratch: `<scratchpad>/live2/`.
Code: `nacw/pipeline/beside.py`, `nacw/pipeline/due.py` (new), `intake.py`, `scheduler.py`, `live_emitters.py`, `live_average.py`, `live_names.py`, `live_guesses.py`. Tool: `tools/live_bands.py` (new).

## 1. The merge of `wave3h-ism2g4`

One file conflicted: `tests/test_live_order.py`, where both sides had added tests: both kept. By the rule and not by the side:

- `nordic_esb_2g4_gfsk` left `sweep_waveforms`. All ids the tree added are beside the boxes: 26 of them by their records. 14 more are looked for by the band's own search (`EMIT`), 4 on entries that settled (`coexist`).
- `Intake._sweep_window` of this tree reads the signal a search was due on; what asks for a channel beside the boxes is remembered by frame as well, so those searches follow the same rule.

Found on the way, and repaired:

- The loop could stop with an error: an entry found beside the boxes was sent back to the measurement by the band's search, and then folded into itself (433 MHz sensors).
- A search beside the boxes handed the stages a box 0.5 MHz wide. Verifiers that ask that a box cover their channel (both SiriusXM ids) skipped it. The box is now as wide as it takes for the verifier to name the channel.
- `coexist_rare:` ids are looked for beside the boxes too, as file mode does. Extended advertising had been found only beside an LE entry on the same channel.
- Radiosondes: a frame is 0.53 s long and comes once a second, and the longest window was 1.0 s: now 1.6 s. A scan that listed no channel is made again after 0.25 s and later; the RS41 was lost when the first scan came at the first 26 ms of its frame.

## 2. Nothing is taken by ids that are not there

**Stored looks**, device engine, all the budget wanted, a clock that counts calls. "Without" is this tree with the 44 later ids taken out of every record.

| looks | with the later ids against without |
|---|---|
| 2.4 GHz: 12.5 and 20 MSps | equal, three modes |
| 2.4 GHz: 2387-2487 MHz | nothing gone; new `nordic_esb_2g4_gfsk` 2417 MHz (three modes) and `bluetooth_le_ext_adv` 2414 MHz (band), both on the air there; 50 / 50 / 57 boxes carry them |
| 900 MHz: 12.5, 30.72 and 30.72 MSps | equal, three modes |
| land mobile: 162, 460, 860 MHz, 25 MSps | equal, three modes |
| 5.8 GHz: 62.5 MSps | equal, three modes |
| FM 69-119 MHz; 850-900 MHz; 814-876 MHz (no band mode); 2107-2157 MHz | equal |
| 2404-2896 MHz, 491.52 MSps (band, time only); 354-846 MHz, 491.52 MSps (band) | equal |

The looks from 5.8 GHz on ran on `0afeab3`, the others on `f8ac01b`, before the last changes of sections 3 and 4.

**Made-up streams** (`tools/live_bands.py`): for each of the 44 ids, its band's usual signals (up to three of the ids of the list, their test transmitters) with and without all later ids: equal in every entry and box, best guesses included,
in the 25 bands that have usual signals; the other 19 (GNSS, 403, 1616, 2320, 4940, 5900 MHz, microphones, ...) have none. The same bands with the id on the air, NumPy, plug-in's frequency mode, 1.6 s (radiosondes 2.8 s):

| found | ids |
|---|---|
| confirmed | `bluetooth_le_ext_adv` `cv2x_pc5` `dji_droneid_ocusync` `drone_wifi_link` `dsrc_80211p` `edacs_control` `iridium` `itron_idm` `meteor_m_lrpt` `motorola_type2_control` `neptune_r900` `nordic_esb_2g4_gfsk` `packet_9600_g3ruh` `public_safety_4940` `radiosonde_dfm` `radiosonde_imet4` `radiosonde_lms6` `radiosonde_rs41` `remote_id_astm_f3411` `remote_id_wifi` `sensor_telemetry_433` `vhf_dsc_ch70` `wfb_broadcast_video` `wifi_halow_80211ah` `wifi_ofdm_5mhz` `zwave_lr_912` |
| verified, their ceiling | `analog_video_fpv` `dji_lightbridge_link` `dji_lightbridge_uplink` `dji_ocusync_link` `dji_ocusync_uplink` `galileo_e1_os` `glonass_l1of` `gps_l1_ca` `iem_ifb_fm_stereo` `ils_localizer` `lte_laa_b46` `microwave_oven` `sirius_xm` `sirius_xm_terrestrial` `vor` |
| not found | `expresslrs_2g4` `expresslrs_900` `wireless_mic_uhf`: candidate is their ceiling, in file mode too, and they are not searched for |

The level of each is that of its two stages on the whole stream at once, or better. File mode itself was not run on these streams. The slow test
`test_each_later_id_is_found_where_it_is_on_the_air_and_takes_nothing_where_it_is_not` repeats all of it (57 minutes on a loaded CPU).

Ids that are looked for on settled entries (`coexist`) take nothing in this sense but they do take time: at real time on the 2387-2487 MHz look `remote_id_wifi`, `wfb_broadcast_video` and `drone_wifi_link` used 0.6 s of 20.

## 3. Late work

`nacw/pipeline/due.py`. Every job has a stream time it was due at, the first frame after which it could have been done, and is done as of that time: the clock it reads, the detections it knows of, the band's cover and boxes are those
of that frame, and what follows from it is due from there. This covers the four places named (`_emit_view`, `_windows`, `_sib_job`, `_more_windows`) and those the test showed besides:

- the measurement and its evidence (a late one measured other boxes of the entry: this lost the 900 MHz beacons), follow-ups, spot, child and stale checks, splits, the NR average;
- the settling of a batch of channel searches: what was due at one frame is settled together, before what was due later;
- which boxes ask for a channel: every box now, no longer the first three of an entry and each sixteenth;
- `_more_windows`: a longer search was given up when the machine was thought too slow for it. It now comes later, behind the others.

An entry whose newest box is no longer held (`iq_horizon_s`) is not measured. It says "its signal was gone before it was worked: waits to be seen again", and is worked when it is.

**A loop that falls behind against one that keeps up**, the fixes package's measurement repeated (each reading of the clock 0.02 s; nearly all work after the stream is over; NumPy). Entries at verified or better, the same place and level:

| stream | mode | before | after | boxes equal after |
|---|---|---|---|---|
| 2.4 GHz, 20 MSps | frequency / time only | 23 of 32 / 25 of 34 | **28 of 28 / 29 of 29** | 1,809 of 1,809 / 1,809 of 1,809 |
| 2.4 GHz, 12.5 MSps | | 15 of 16 / 16 of 17 | **16 of 16 / 18 of 18** | 1,924 of 1,926 / 1,926 of 1,926 |
| 860 MHz | | 6 of 12 / 7 of 14 | **12 of 12 / 14 of 14** | 1,068 of 1,068 / 1,061 of 1,068 |
| 450 MHz | | 3 of 5 / 3 of 5 | **5 of 5 / 5 of 5** | 225 of 225 / 225 of 225 |
| 900 MHz, 12.5 MSps | | 0 of 2 / 0 of 2 | **2 of 2 / 2 of 2** | 411 of 426 / 423 of 426 |
| 900 MHz, 30.72 MSps | | 0 of 2 / 0 of 3 | 1 of 2 / **3 of 3** | 1,821 of 1,920 / 1,805 of 1,920 |

"Before" is that package's table; the on-time loop is a little different now, so the totals are not the same at 2.4 GHz, and its boxes were counted otherwise. The one entry not kept (a 900 MHz beacon at 913 MHz) is confirmed late and
verified on time. The boxes that differ are best guesses. On the 44 made-up streams the entries of the late loop are those of the loop on time in every case.

What this does not repair: a loop that stays behind for longer than the buffer holds searches other signal than one that keeps up. That is every real-time run below.

The on-time result moved too, because every box asks. Against `main`, both without the later ids, on the three 2.4 GHz looks of 100, 12.5 and 20 MSps: 10 entries at verified or better come, 4 go, 3 rise to
confirmed and 1 falls to verified. Gone: 802.11b 2432 MHz (frequency), LE data 2410 MHz (time only), BR/EDR 2429 MHz (frequency and time only). A channel asked for by every box uses up its three windows earlier. Which of them file
mode has was not looked up. One DMR carrier at 451.5 MHz falls to verified in all modes; the integrated tree did that before this branch.

## 4. Who waits

**The list** is `WAITS` in `nacw/pipeline/beside.py`: ten reasons, each with its ids (51, the ones that were on it). The other ids are ranked by `LIKELY` in the same place, the chance that a channel holds them before any was
searched, so that the common ones are searched first. The reasons and chances are judgement, not measurement: nothing here counts how often an id is on the air in a city.

**Nothing is promoted.** Enhanced ShockBurst was tried on the list. 2387-2487 MHz, 100 MSps, 20 s of stream at real time, overloaded, five runs each, mean (range):

| | others at verified or better | ShockBurst confirmed after |
|---|---|---|
| waited for | 117 (115 to 121) | 0.6 to 0.7 s, 5 of 5 |
| beside, 5 %, one channel at a time as before | 127 (122 to 129) | 11 to 14 s, 4 of 5 |
| beside, 2 %, batches with a bounded debt | 128 (128 to 129) | 0.2 to 0.5 s, 5 of 5 |

It was late because an overloaded loop never had the credit for more than one channel, at 28 ms each. Whole batches, with the debt every other channel search may make, cured it.

**The share**, with batches, the same look and number of runs:

| `beside_share` | others at verified or better | ShockBurst confirmed after | extended advertising found |
|---|---|---|---|
| 0 | 128 (127 to 128) | not found | 4 of 5, beside an LE entry |
| 2 % | 128 (128 to 129) | 0.2 to 0.5 s, 5 of 5 | 1 of 5 |
| 5 % (ten runs) | 125 (111 to 129) | 0.2 to 0.6 s, 10 of 10 | 1 of 10 |
| 10 % | 121 (116 to 126) | 0.2 to 0.6 s, 5 of 5 | 3 of 5 |
| 20 % | 118 (116 to 121) | 0.2 to 0.6 s, 5 of 5 | 3 of 5 |

**Set to 2 %.** The two lowest runs at 5 % fell in the minutes in which the CPU suites started. The integrated tree before this branch: 119 (118 to 122), three runs. On the 491.52 MSps look (15 s, five runs each) the spread hides any
effect: 63 (38 to 74) at 0, 66 (58 to 77) at 5 %, 64 (61 to 67) at 10 %.

**What takes the time.** In the 20 s of the 100 MSps look the stages have 7 to 8 s. The gate takes 7.0 (6.1 on `main`), naming the boxes 7.5 (7.9), choosing work 4.3 (3.7). The bookkeeping, not the stages, is what an overloaded loop
should be relieved of next.

## 5. Not done

- **A receiver's product in the live path** (step 5 of the brief): not begun.
- An id that the band's own search looks for (`EMIT`) still stands on the list its boxes wait for. No stream or look showed a cost; a stream that does was not searched for.
- The real-time runs hold one look with a later id on the air. How soon any other of them is found on a loaded radio is not known.
- File mode was not run on the made-up streams; its ceiling is taken from the two stages on the whole stream.

