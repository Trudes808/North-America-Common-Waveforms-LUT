# Fixes on the integrated tree: copies counted once, live order, pair tests (2026-12-28)

**A false verification of an id that is on `main`, found here and not repaired:** `atsc3_tv` says *verified* at 10^-10.4 on the keyed train of a 433 MHz sensor placed on its channel at 20 dB ("OFDM body: cyclic prefix of 8K symbols"). One seed
of 49 drawn; the same defect as in `DEFECTS` of `tests/test_degenerate_words.py` (a keyed signal has fewer independent samples than the bound assumes). It is an expected failure (strict) in `tests/test_negative_sets.py`, `FOUND`. To repeat:
`python -m pytest -q -m slow --runxfail tests/test_negative_sets.py -k "test_other_waveforms and atsc3_tv-sensor_telemetry_433"`.

Branch `integ-fixes-2026-12-28`, from `integ-2026-12-27` `a143c62`. NumPy engine only: nothing here ran on the device. Not pushed.
A skipped test is counted as not run. Device runs owed by this branch alone: `<scratchpad>/fixes/gpu_owed.sh`.

## 1. `burst-audit-constant` merged (`6c503f1`)

No conflict. `tests/data/decode_ladder.json`, old against new, the nine cases; no level, label, payload or field moved in any:

| case | level | bits | checks tried | pinned again |
|---|---|---|---|---|
| `pocsag` 10, 15, 20, 30 dB | confirmed | 528.1, 531.8, 528.1, 531.8 -> 163.7, 185.7, 130.9, 175.1 | same | yes |
| `dmr` 15 dB | verified | 7.1 -> 6.9 | same | yes |
| `dect` 10, 15, 20, 30 dB | confirmed | 138.9, 517.6, 605.5, 507.4 -> 59.9, 209.2, 339.1, 311.1 | 56, 78, 86, 72 -> 44, 34, 48, 44 | **no** |

DECT's `n_tried` moved with its bits (it counts each different A-field once now), so by the rule "only the bit count" it is left:
`test_levels_and_outputs_equal_the_ladder_baseline` fails on `dect@10` until that is accepted (`python -m tests.test_decode_synthetic --write-baseline`).

Slow negative cases of `wifi_ht_80211n`, `wifi_vht_80211ac`, `wifi_he_80211ax`, `wifi_eht_80211be` as targets, all of them on this tree: **480 passed, 0 skipped, 0 failed**.

**A hole in the merged repair, found here and closed:** `itron_ert` compared copies over all 96 (128) bits. The first 16 are the sync's, no check covers them, and the search allows wrong ones: nine copies of one SCM packet with another
preamble bit wrong in each **confirmed with 156 bits**. The word is now what the check covers. `itron_idm` had the same (one packet confirms there, so only the figure was wrong).

## 2. The audit on the 44 ids the integrated tree added

`tests/test_degenerate_words.py` holds all 99 ids: every table (generic keying, own modulator, behind the sync word, copies) names an id or gives the reason why it does not apply. Two tests are new:
`test_copies_add_nothing` (one frame confirms by itself: the figure must not rise with its copies) and `test_constant_content_with_a_right_check` (frames of zeros or ones with the check a sender would compute).

Signals shown to the 44 ids at 30 dB, quick and slow set:

| class | signals | candidate | verified | confirmed, as found | confirmed now |
|---|---|---|---|---|---|
| generic (carrier, hum, tones, square waves, frames of one byte) | 688 | 688 | 0 | 0 | 0 |
| own modulator, every bit constant or periodic | 136 | 136 | 0 | 0 | 0 |
| behind its own sync word | 336 | 137 | 199 (its own sync word) | 1 id (`iridium`) | 0 |
| zeros or ones with a right check | 92 | 28 | 64 | 5 ids | 0 |

Fifteen ids have no check and cannot confirm (`CHECKLESS` in the test file); `sirius_xm_terrestrial` is one of them.

### Labels that rested on equal copies or on constant content

| id | what confirmed | repair |
|---|---|---|
| `radiosonde_imet4` | two equal packets (16 bits each) | a packet once |
| `radiosonde_dfm` | copies of a frame of six values (under 24 bits alone) | a frame once, compared as decoded |
| `radiosonde_rs41` | one good block, the same in frame after frame | a block once, in one frame or several |
| `iridium` | two traffic bursts behind one link control word, whatever their payload | the word the code covers, once |
| `iridium` | a ring alert of ones with a wrong bit: mended into three constant code words (24.9 bits) | constant words refused after mending |
| `gps_l1_ca` | one word sent by six satellites; the same stream from all of them | a word once, whichever satellite sends it (as GLONASS and Galileo had it) |
| `dsrc_80211p`, `public_safety_4940` | frames of one repeated octet with a right CRC-32 (their text said they do not count; the test looked at the check too) | refused |
| `wifi_ofdm_5mhz`, `wifi_halow_80211ah` | the same | refused |
| `zwave_lr_912` | frames constant but for the length octet, right CRC | refused |
| `itron_ert` | section 1 | the bits its check covers |

**Copies raised the figure but one frame confirms by itself**, so a label could rest on them only where the search is long (a CRC-32 frame falls under 24 net bits beyond 256 frames tried): `bluetooth_le_ext_adv`, `drone_wifi_link`,
`dsrc_80211p`, `public_safety_4940`, `meteor_m_lrpt`, `packet_9600_g3ruh`, `radiosonde_lms6`, `remote_id_astm_f3411`, `remote_id_wifi`, `vhf_dsc_ch70`, `wfb_broadcast_video`, `wifi_halow_80211ah`, `wifi_ofdm_5mhz`, `zwave_lr_912`.
All count a frame once now. Copies are taken off "tried" as well, so that a beacon sent 300 times is not worth less than one.
**Right before:** `cv2x_pc5`, `dji_droneid_ocusync`, `edacs_control`, `motorola_type2_control`, `galileo_e1_os`, `glonass_l1of`, `neptune_r900`, `nordic_esb_2g4_gfsk`, `sensor_telemetry_433`.

One commit per id (the two half-clock ids share an engine and a commit); no verifier's bound changed. No case is left open, so there is no `xfail` among the new ids. The two expected failures of the audit branch stay
(`atsc3_tv`, `hd_radio_fm`).

### What this does not show
- The 38 older ids listed under `ALONE` in the test file (`aprs_ax25_1200`, `bluetooth_le`, `wifi_ofdm_80211ag` and others) confirm on one frame or have their own rule; whether copies raise their figure was not looked at.
  By reading, the shared `integrity_from` / `joint_from` count every event, so the CRC-32 and CRC-24 ids among them probably do.
- A periodic content with a right check (an alternation, 0x0F, one bit in 41) still confirms on most ids: the check was computed by a sender of that format, and does not hold for a trivial reason.
- No recording was run for the repairs of this section. At risk of going from confirmed to verified on air: an Iridium channel whose traffic bursts repeat one link control word; GPS looks of about 2 s with few satellites (the first two
  words of a subframe can be equal from all).
- Rows on the device: the new hashes are made of host octets; not run there.

Tests of the changed ids: their own files 412 passed, 2 skipped, 7 failed at first (all `meteor_m_lrpt`: `check()` had grown a field; put back, then 66 passed, 1 skipped); again after the refusals of constant content, six files:
213 passed, 1 skipped. Fast negatives, box negatives, tight boxes, round trips and rows of the 19 ids: 389 passed, 24 skipped.
`test_wf_meteor_m_lrpt.py::test_counts_come_out_and_no_content` asked that events carry no group; it now allows hashes (in memory, never written out).

## 3. Pair tests

`tests/test_negative_sets.py`: `cv2x_pc5` and `wifi_ofdm_5mhz` against `dsrc_80211p`, both directions, six seeds each, at 25 dB (`test_family_fast`) and at 10 dB (`test_family_weak`), the least SNR at which these formats' own frames must
verify. 8 passed.

## 4. `burst-flaky-order` merged (`b13fc96`), and the replay under load it owed

No conflict. "Before" is this branch in front of the merge, "after" the merge. Each stream was played twice on each tree through the plug-in's loop, in frequency and in time-only mode:
**on time** (all the budget it wants) and **late** (a budget of the stream's own length on `tests/_clock.py`, each reading of the clock 0.02 s: nearly nothing is worked while the stream runs, and what waits is worked to the end
afterwards). 0.1 and 0.4 s a reading give the same as 0.02. NumPy, seconds of `perf_counter` made up, so nothing depends on the machine.

On time, before and after are equal everywhere: every box and every entry of the 6 synthetic and 16 recorded replays. Late:

| stream | mode | boxes | changed by the merge | late = on time, before | late = on time, after | entries verified or better the merge changes |
|---|---|---|---|---|---|---|
| synthetic, seed 1 (LE advertising and 802.15.4, 1.6 s) | frequency | 318 | 318 | 0 | 318 | LE verified -> confirmed |
| synthetic, seeds 3 and 7 | frequency | 320, 316 | 20, 18 | 300, 298 | 320, 316 | none |
| synthetic, seeds 1, 3, 7 | time only | 954 | 0 | 954 | 954 | none |
| 900 MHz, four looks of 12.5 and 30.72 MSps | both | 11,026 | **0** | same | same | none |
| 450 and 860 MHz land mobile, 25 MSps | both | 2,586 | **0** | 2,467 | 2,467 | none |
| 2.4 GHz, 12.5 MSps | frequency | 346 | 236 | 91 | 297 | 2 leave, 3 come |
| 2.4 GHz, 12.5 MSps | time only | 346 | 288 | 84 | 320 | 3 leave, 3 come |
| 2.4 GHz, 20 MSps | frequency | 374 | 137 | 146 | 207 | 1 comes |
| 2.4 GHz, 20 MSps | time only | 374 | 114 | 157 | 194 | 1 comes |

The four 900 MHz looks hold no waveform that is searched for by channel, so they do not touch the change; the other looks were added for that reason.

**Which is right.** Of the 1,131 boxes that change, "after" is what the loop on time says in 939, "before" in 43, neither in 149. The synthetic ones: after, in all of them (the transmitters are known). Entries at verified or better
that change on the 2.4 GHz looks, against the loop on time and against file mode of the same look (run here, NumPy):

| entry | late before | late after | on time | file mode | right |
|---|---|---|---|---|---|
| LE data 2424 MHz (both modes) | confirmed | none | none | only in wider boxes | after |
| LE data 2430 MHz | verified | confirmed | confirmed | confirmed | after |
| LE data 2422, 2420, 2466 MHz | none | confirmed | confirmed | confirmed | after |
| BR/EDR 2426 MHz (both modes), 2454 MHz | none | confirmed | confirmed | confirmed (2454: only in wider boxes) | after |
| BR/EDR 2431 MHz | confirmed | verified | verified | verified | after |
| LE extended advertising 2422 MHz, time only | verified | none | verified | verified | **before** |

**The goal is not reached by this merge alone.** A late loop still names less than a loop on time. Entries at verified or better that are the same as on time, after the merge, frequency and time-only mode: 23 of 32 and 25 of 34 at
2.4 GHz, 20 MSps; 15 of 16 and 16 of 17 at 12.5 MSps; 6 of 12 and 7 of 14 at 860 MHz; 3 of 5 and 3 of 5 at 450 MHz; **0 of 2 and 0 of 2** (12.5 MSps) and 0 of 2 and 0 of 3 (30.72 MSps) in the two 900 MHz looks that hold any, all
`ism900_fhss_beacon_a`. Before the merge the losses at 450, 860 and 900 MHz are the same ones. What is left is what the branch names itself: the searches of stations and cells (`_emit_view`), `_windows`, `_sib_job` and `_more_windows` read
the signal of the moment the work is done. Not repaired here: a package of its own. One entry is named late and not on time (BR/EDR 2460 MHz at 20 MSps, confirmed), before and after alike.

Ledgers and replays were scratch and are deleted.

## 5. Final runs, NumPy, all with the repairs of section 6 in

The fast suite and the first slow row ran at `085b821`, the second slow row on the tree of the A6 commit, before A7 to A9; the commits after it change this report and one mark in the slow part of `tests/test_negative_sets.py`. The two lists and the last row ran at `94d321d`.

| run | passed | skipped (not run) | failed |
|---|---|---|---|
| whole fast suite, 1 h 11 min | 6,353 | 574 | 1: `test_levels_and_outputs_equal_the_ladder_baseline`, DECT's count (section 1) |
| live list | 278 | 66 | 0 |
| plug-in list | 85 | 17 | 0 |
| slow: every library source against eight changed ids, and those eight against every id | 1,510 | 0 | 1: `atsc3_tv` (top of this report) |
| slow: the new hard source against all 99 ids, and all of the oven's pairs | 341 | 0 | 0 |
| slow: `test_degenerate_words.py`, `test_wf_expresslrs.py` | 243, and 2 expected failures | 0 | 0 |

Eight changed ids: `radiosonde_imet4`, `sensor_telemetry_433`, `motorola_type2_control`, `drone_wifi_link`, `wifi_ofdm_5mhz`, `wifi_halow_80211ah`, `zwave_lr_912`, `iridium`. For the other changed ids only the fast negatives ran.
Not run: anything on the device; the synthetic set; looks of 100 MSps and more; the slow parts of the other test files.

## 6. Repairs from the evidence audit

An independent audit of the 44 ids came in while step 4 ran; its repairs in waveform files are here, one commit a row. Each test was run on the code before (it failed) and after.

| row | id | test | repair | what moved |
|---|---|---|---|---|
| A1 | `sensor_telemetry_433` | `test_another_makers_sum_confirms_nothing`: another maker's sensor, 56 and 64 bits, plain sum last, two reports | a sum of octets and parity count no bits (`FREE`); the format is named in `likely_format` and in the evidence, not in the label | `acurite_txr`: confirmed (24.0 bits) -> verified (0 bits), always. The La Crosse and Ambient digests are keyed and count as before. The id's test transmitter sends `lacrosse_tx141w` by default now, four reports |
| A2 | `sensor_telemetry_433` | `test_a_remote_control_verifies_as_what_it_is` | name, signature and evidence: a repeated keyed frame, "remote control or sensor" | text |
| A3 | three radiosondes | section 2 | section 2 | section 2 |
| A4 | `radiosonde_imet4` | `test_a_message_that_begins_like_a_packet_...`: a foreign message two and four times, and two to four different ones | equal packets once was not enough (two different foreign messages verify as well), so verified asks for one packet whose CRC-16 holds; bound 2^-16 for each different one, over the different packets found | foreign messages: verified -> candidate. One right packet alone: candidate -> **verified** (10^-4.8). Two different: confirmed as before |
| A5 | `expresslrs_900`, `expresslrs_2g4` | `test_wf_expresslrs.py`: the audit's 300 private-link recordings (two of six parts failed before, seeds 98 and 201), and a link that keeps 10 ms by design | **the simple form**: no bound was written, because a link that sends every 10 or 20 ms by its own design meets the interval always, and no simulation of random links covers that. Ceiling candidate; the interval is measured and supports the guess | verified -> candidate, always. At 900 MHz the packets verify as `lora_us915`. The 2.4 GHz record went from tier C to B: in tier C stage 1 names no box, and `~ExpressLRS_2.4GHz` would never have been said |
| A6 | `microwave_oven` | hard source "mains-clocked sweep" in `tools/audit_false_positives.py`, shown to every id in the slow set; `HARD_LIMITS` | text in the verifier | none |
| A7 | `motorola_type2_control` | `test_a_carrier_of_another_generator_is_not_confirmed`, the three generators the patents leave, 8 carriers each | at least half of the words located must pass; `share_ok` in the fields, the share in the evidence (for `edacs_control` too, without a limit) | carriers of a wrong generator: confirmed -> verified |
| A8 | `drone_wifi_link` | `test_wf_drone_wifi_link.py` | the different addresses count, not the frames; name and evidence say the maker, cameras and accessories included | a look with one station of the maker: bound n x 3.0e-6, so not verified beyond 32 headers read |
| A9 | eleven ids | `test_family_fast`, 19 pairs, three seeds each (`dsrc_80211p`: section 3) | none needed | 0 verified |
| F8 | text | | `docs/ANNOTATIONS.md`, the README's table, `nacw/stage3_demod/base.py`: confirmed is 24 bits jointly from the located structure and a demodulated check, the check alone at least 12 | text |

The assumption behind a verdict on one 802.11p frame (question 1 of the audit) is written in the `false_alarm` text of `dsrc_80211p` and `public_safety_4940`.

**Open, because it needs `nacw/pipeline/cascade.py`:** at 900 MHz the guess ~ExpressLRS is not said. The box is LoRa, verified; the interval stands in the attempt's evidence and in `measurements["supports"]`, but `_supported` reads that field only
for the record that is the best guess already. A verified label with a further guess beside it would have to be made there.

**Pins these rows move** (slow synthetic set, not run, not pinned again; expected by reading): in `lut_synth_regions_ladder.csv` and `lut_synthetic_rows_ladder.csv` the three `synth_expresslrs_2g4+expresslrs_2g4_*` captures,
`expresslrs_2g4` verified with variants `ExpressLRS_50Hz`, `_333Hz`, `_100Hz` -> candidate without a variant. Rows of other captures could tie with the 2.4 GHz record now that it is in tier B; it asks for a measured chirp. No pinned row holds an iMet, AcuRite,
Motorola or drone Wi-Fi label.

