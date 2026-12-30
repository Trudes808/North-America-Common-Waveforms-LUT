# Every possibility is what `nacw classify` does; `--quick` is what it did

Branch `thorough-default-2026-12-29`, from `6985676`. NumPy engine only: nothing here ran on the device (owed: `<scratchpad>/default/gpu_owed.sh`). Not pushed. Scratch: `<scratchpad>/default/`.
The owner's decision of 2026-12-29: "make it the default with the flag instead to run in quick mode". File mode only.

## Results

`nacw classify` goes through every possibility; `--quick` is the former default, to the byte.

| | |
|---|---|
| `--quick` against the former default | 0 files differ: options one by one, `--in-place`, four stored looks, 60 synthetic captures |
| default against `--quick`, 300 synthetic captures | 0 wrong labels, 0 lost, 86 boxes of one capture gained; +48 % seconds on NumPy |
| nine recorded captures | 0 lost, 56 boxes gained, all in the 100 MSps look at 2.4 GHz; +15 % |
| callers | 42: 30 pass `--quick`, 3 follow the command, 5 run both, 1 is quick unless told otherwise, 3 only parse. No pinned cell moved |
| the DJI downlinks at 2.4 GHz | no longer read whole where their short pieces were silent: 0 of 139 finds lost |
| **not known yet** | the 22 looks at 491.52 MSps: seconds and memory without a cap on tracks. Device only |

## 1. The command

| option | in the default | with `--quick` |
|---|---|---|
| (none) | every possibility: all stages, then the comb | the look-up alone, as before |
| `--attempt-decode` | always done; accepted, changes nothing | the ladder and the emitter search, the former default with this option |
| `--thorough` | accepted, changes nothing | an error |
| `--time-budget S` | asks no further once S seconds have gone | an error |
| `--max-tracks`, `--max-decode-tracks` | an error that asks for `--quick`: there is no cap (in the bands of `pipeline/limits.py` the caps of 600 and 400 stay) | as before |
| `--band-evidence` | an error that asks for `--quick`: the comb labels boxes from their own evidence | as before |
| `--first-part-only` | an error that asks for `--quick`: the comb reads the whole recording whatever this says. (Until now `--thorough --first-part-only` ran, and half of it was not what was asked for) | as before |
| `--no-emitters` | the emitter search is left out, the comb runs | as before |
| `--no-measure`, `--no-box-estimates`, `--no-artefacts`, `--receiver-profile`, `--split-wide`, `--margin`, `--measure`, `--stages`, `--ladder`, the inputs and the outputs, tightening | the same in both | as before |

An option of one mode never changes the mode. A run says which it was: `options.mode` in `nacw:run`, `mode` in `lut_summary.json` and `run.json` (the default's alone). The schema has the field and does not ask for it: files written before validate, and are quick unless
they say `thorough: true`. `cascade.run_capture(thorough=None)` is quick mode for callers in code, as it was.

**`--quick` is the former default.** New tree with `--quick` against `6985676` without it, every output file, byte for byte but for run times, commit, date, folder names and `mode`:

| run | files | different |
|---|---|---|
| five synthetic captures: `--attempt-decode`, written | 14 | 0 |
| the same: no option (the look-up alone) | 14 | 0 |
| `--split-wide`; `--band-evidence --no-write`; `--max-tracks 3 --max-decode-tracks 1`; `--first-part-only --no-emitters --no-artefacts --no-box-estimates`; `--no-tighten --no-added-regions --no-measure`, each with `--attempt-decode` | 14, 9, 14, 14, 13 | 0 |
| `--in-place` on copies: the report, the input files | 9, 10 | 0 |
| four stored looks (900-930, 88-108, 850-900, 2419-2431 MHz), detector's masks, written | 26 | 0 |
| sixty synthetic captures (chunks 0, 7 and 14 of the set), `--attempt-decode --no-write` | 75 | 0 |

## 2. Everything that calls the command

Forty-two calls: 30 quick, 3 follow the command, 5 run both, 1 quick unless told otherwise, 3 only parse. "Quick" passes `--quick` and says so in its head; "follows" is the default with `--quick` passed through.

| file | calls | mode | why |
|---|---|---|---|
| `tests/test_real_captures.py` (2), `test_lut_synthetic.py`, `test_wideband_looks.py`, `test_grouped_ladder.py` | `cli.main` | quick | the pinned tables were made by the former default |
| `tests/test_vor_ils_scene.py`, `test_wave3c_scene.py`, `test_wave3d_scene.py`, `test_wave3e_scene.py`, `test_wave3f_scene.py`, `test_wave3g_scene.py`, `test_wave3h_scene.py`, `test_wave3j_scene.py`, `test_vhf_dsc_scene.py`, `test_meteor_m_lrpt_scene.py`; the scenes in `test_wf_lmr_subaudible.py`, `test_wf_sensor_telemetry_433.py`, `test_wf_trunk_control.py`, `test_wf_wifi_halow_80211ah.py` | `cli.main` | quick | what they assert was set down for it |
| `tests/test_own_evidence_scene.py`, `test_pipeline_ladder.py` (3) | `cli.main` | quick | the ladder's own rules, `--band-evidence`, the look-up alone |
| `tests/test_annotations.py`, `test_tighten.py` | `cli.main` | quick | formats and rules of the writer; what the default adds is tested in `test_thorough.py` |
| `tests/test_thorough.py` (3) | `cli.main` | both | the default, its old spelling and `--quick` side by side |
| `tests/test_measure_batch.py` (3) | the parser | neither | nothing is run |
| `tools/wideband_looks.py` | `cli.main` | follows | labels recordings; `run.json` says the mode, and a folder of one mode is not filled up with the other |
| `tools/live_look.py` | `cli.main` | follows | the same; `look.json` says the mode |
| `tools/x410_491_lut_run.sh` | the command | follows | the same; second argument `--quick`, or `QUICK=1` |
| `tools/wideband_study.py` | `wideband_looks.classify` | quick | its `pin` writes the table `test_wideband_looks.py` holds |
| `tools/bench_ladder.py`, `audit_gpu_stages.py` | `cli.main` | quick | check pinned rows while they time; `mode` in their results |
| `tools/audit_false_positives.py` (`pool`) | `wideband_looks.classify` | quick | the audit is of that mode's pool; its `run.json` says so |
| `tools/audit_thorough.py` (2) | `cli.main`, `run_capture` | both | compares the two; they are called `quick` and `thorough` now, older results are still read |
| `tools/evaluate_live_replay.py` | `run_capture` | quick | what the live loop is compared with; its text says so |
| `tools/truth_run.py`, `truth_run_all.sh` | the command | quick, `--mode default` | section 3 |

Tests that call `cascade.run_capture` themselves (`test_emitters.py`, `test_images.py`, `test_windows.py`, `test_pulses_3450.py`, `test_wf_iridium.py`, `test_wf_gps_l1_ca.py`) keep its meaning. The plot tools start no run of their own. No pinned cell moved.

`tests/test_thorough.py` has a table of every option and how it stands to the two modes; an option that is in the command and not in the table fails it.

## 3. The truth harness

`tools/truth_run.py run` passes `--quick --attempt-decode` unless it is told `--mode default` (`--thorough` means the same). Each `run.json` has `mode`. Quick runs stay where they were (`out/<set>/truth/...`), runs of the default go to `out/<set>/truth_default/...` and are scored under that name.
`tools/truth_run_all.sh <work> --mode default` hands it on; the parts `direct` and `drone` ask the verifiers and are the same in both modes. Runs made with the old `--thorough` (`truth_thorough`) are read as runs of the default. The floors are untouched and nothing was measured.
One thing had to be guarded: the command itself writes a `run.json` in the default, which the harness took for the end of a run; a run cut off between the two would have counted as done.

## 4. What the default costs where the earlier package did not look

**The synthetic set**, all 300 captures in 15 chunks by name, NumPy, on a shared machine:

| | `--quick --attempt-decode` | default |
|---|---|---|
| captures by the set's own truth: exact / parent / tie / signal / none / **wrong** | 272 / 2 / 5 / 20 / 1 / **0** | the same, capture by capture |
| boxes confirmed / verified / best guess / open (27,595) | 5,145 / 3,039 / 18,852 / 559 | 5,145 / **3,125** / 18,766 / 559 |
| labels a box held at verified or confirmed and lost | | **0** |
| seconds | 6,066 | 8,983 (+48 %) |
| peak memory of a chunk of 20 | 8.1 GB | 9.8 GB |

All of the gain is one capture: an OcuSync 1 downlink at 5,830.6 MHz, 86 boxes from best guess to verified, the right name. These captures hold one transmitter with boxes that fit it, so there is little for the comb to add; that nothing wrong came in is what they show.
(Chunks ran on `aaa177e`, before the change of section 5; that capture ran again after it: the same files. The other captures at 2.4 GHz did not run again.)

*What pins would move.* None of `lut_synthetic_rows_ladder.csv`. In `lut_synth_regions_ladder.csv` one row: `synth_drone_link_ofdm+dji_ocusync_link_02`, columns `boxes_verified`, `boxes_candidate`, `box_labels`. Proposed tables of both modes, for the reviewer: `<scratchpad>/default/proposed/`. They hold the numbers of this NumPy run: measured numbers
(`sdw_dev_hz`, `sdw_chirp_hz_s`, `sdw_obw99_hz`) and 12 `decode_summary` cells differ from the pinned files in quick mode as well, so they are to be compared with one another, not copied over the pins.

**The recorded captures** of `tests/test_real_captures.py`:

| capture | boxes | quick: confirmed / verified / best guess / open | default | seconds | peak, GB |
|---|---|---|---|---|---|
| 88-108 MHz | 1,804 | 64 / 169 / 1064 / 507 | the same | 41 > 38 | 2.3 |
| 726-758 MHz | 172 | 54 / 19 / 99 / 0 | the same | 111 > 120 | 3.6 |
| 900-930 MHz | 2,111 | 5 / 0 / 2020 / 86 | the same | 124 > 169 | 3.6 |
| 1078-1102 MHz | 888 | 0 / 0 / 90 / 798 | the same | 75 > 74 | 2.4 |
| 499-531 MHz | 1,633 | 0 / 715 / 586 / 332 | the same | 64 > 74 | 3.6 > 3.7 |
| 5170-5190 MHz | 410 | 24 / 0 / 47 / 339 | the same | 76 > 73 | 2.7 |
| 825-835 MHz | 3,325 | 0 / 2 / 855 / 2468 | the same | 177 > 185 | 9.5 > **10.6** |
| 2419-2431 MHz | 1,926 | 343 / 20 / 402 / 1161 | the same | 449 > 501 | 5.4 |
| 2387-2487 MHz, 100 MSps | 1,969 | 929 / 74 / 722 / 244 | **937 / 122** / 707 / 203 | 692 > 846 | 6.8 > 6.7 |
| all nine | 14,238 | | 56 more verified or confirmed, **0 lost** | 1,809 > 2,080 (+15 %) | |

These have no truth of their own, so "nothing wrong" cannot be said of them, only that nothing was lost. Pins of `real_regions_ladder.csv` that would differ, quick against default on 1,932 tracks: at 2387-2487 MHz 18 estimates and 17 levels, with the columns that go with them; at 825-835 MHz `decode_attempts` of 59 tracks and at 2419-2431 MHz
`integrity_bits` of 18 and `verified_by` of 8, with no label, level or estimate changed (no cap on tracks any more is the likely cause; not traced). Proposed tables: `<scratchpad>/default/proposed/real_regions_{quick,default}.csv`.

**The looks at 491.52 MSps** (22: eleven recordings, each with two sets of boxes): not run. They are for the device; `gpu_owed.sh` runs each quick, as the default, and with quick mode's own time as budget, stops one that passes an hour or 60 GB, and prints labels, levels, seconds and memory. What a recording of thousands of tracks costs without a cap is therefore **open**.

## 5. `dji_ocusync_link`

The emitter search asks every channel of the two wide DJI downlinks in four pieces of 50 ms and reads whole those that answer. The comb then read whole every channel that had not. **It no longer does** (`emitters._pulsed` notes them as asked). Would a find be lost? The same cuts and charges as
file mode's, every channel both ways, on DroneDetect_V2 (one file of 2 s from each of the 48 folders of four aircraft, all four conditions of interference) and the four synthetic captures of the two links that lie at 2.4 GHz
(the other two are at 5.7 and 5.8 GHz, where neither link has a channel in the emitter search's list: they test nothing here):

| link | channels asked | verified over the whole | of these silent in the four pieces | files with a find: whole / pieces |
|---|---|---|---|---|
| `dji_ocusync_link` | 1,198 | 128 | **0** | 22 / 22 |
| `dji_lightbridge_link` | 250 | 11 | **0** | 11 / 11 |

Of the finds, 119 and 8 are on the recordings, 9 and 3 on the synthetic captures. **The change holds at 2.4 GHz only.** At 5.8 GHz the emitter search asks no channel of these links, nothing is noted, and the comb goes on reading them whole. It has to: on one synthetic capture at 5,830.6 MHz
that is the only way the link is found (section 4).

17 channels answer in a piece and do not verify over the whole. 0 of 128 says that less than about 2 % (95 %) of finds would be lost on signals like these, which are on for much of the file. A link that sends for a few milliseconds in a long recording can fall between the pieces, in `--quick` and now in the default.
On the 200 MSps look this was 878 of the comb's 1,871 s on NumPy, for nothing. `attempts` says `refused` of such a channel; `ANNOTATIONS.md` says what that rests on.

## 6. Not done, not known

- **The looks at 491.52 MSps.** This is the one place where the new default could be bad (thousands of tracks, no cap), and it has not been run. Until it has, `--quick` or `--time-budget` is the careful choice for such recordings.
- Nothing ran on the device.
- The truth sets were not run in the new mode; that is the truth run's next step, with `--mode default`.
- The time budget is looked at between batches of the comb only. The ladder without a cap on tracks comes before it and is not held back by it, so on a recording of thousands of tracks a budget may not bound the run. The third series of `gpu_owed.sh` shows it.
- At 5.8 GHz the comb still reads the DJI downlinks whole.

## 7. Suites

NumPy, on `fa130c0` (`main` `8209d1e` merged; every commit after it changes this report alone):

| run | result |
|---|---|
| fast suite, 86 min | 6,558 passed, 575 skipped (not run), **1 failed**: `test_annotations.py::test_the_input_stays_and_both_ways_of_writing_agree` |
| that test alone; the whole file again | passed; 28 passed |
| `tests/test_truth_run.py`, `tests/test_truth_sets.py` | 34 passed (2 deselected) |
| `python -m tools.waveform_status --check` | exit 0 |

The failed test runs the command twice and wants the same file. The file names the commit, and this report was being edited and committed while the suite ran: the likely cause, not proven. A suite on a tree nobody touches will say.

Limit passed: the 825-835 MHz capture needs 9.5 GB in quick mode and 10.6 in the default (resident memory, mapped files included), over the 8 GB for a process that is not alone; seen afterwards.

## 8. Reviewer's section (2026-12-30)

Read: the whole diff against `main` (the command, the looks tool, the truth harness, the callers, the new tests). No objection. The checks below ran on the device on `ae8e8d9` (this branch with `main` `6ba4118`, the truth repairs, merged in), one job at a time.

### The looks at 491.52 MSps (section 6, first point)

22 looks (11 bands, two sets), each as a whole run in three modes: `--quick`, the default, and the default with quick mode's own seconds as `--time-budget`. Label and level columns read; no figure.

| | `--quick` | default | default with the budget |
|---|---|---|---|
| seconds, 22 looks | 1,221 | 2,586 | 1,409 |
| slowest look | 146 | 298 | 154 |
| default over quick, per look | | 0.98 to 4.4, median 1.65 | |
| peak memory, largest | 5.1 GB | 5.1 GB | 4.6 GB |
| stopped at an hour or 60 GB | 0 | 0 | 0 |
| boxes (33,384) newly verified or confirmed | | 243 | 1 |
| boxes that hold a name at a lower level than in `--quick` | | **1** | 0 |

- **No blow-up.** The thousands of tracks without a cap cost little: the runs with the budget, where the comb asks next to nothing, take 15 % more than `--quick`. What the default costs is the comb.
- **Where the comb is dear and finds next to nothing:** below 1.15 GHz it asks every narrow channel (air-band voice, land mobile, P25) that a wide box touches: 4,786 and 4,140 asks at 4 to 496 MHz (121 and 118 s), 5,760 at 354 to 846 MHz (201 s), 4,404 at 654 to 1146 MHz (141 s), for one new name. At 5.45 to 5.95 GHz it takes 131 and 135 s, about 80 s of them the two DJI links and LTE-LAA, for 3 boxes each: section 5's open point, measured.
- **What it finds:** the 243 are 137 `bluetooth_classic` (116 confirmed), 47 `bluetooth_le_data` (44 confirmed), 44 `wifi_80211b_dsss` (5 confirmed), 7 `wifi_ofdm_80211ag`, 6 `wifi_awdl_apple`, 1 `wifi_direct_nan`, 1 `dmr`: the four looks over 2.2 to 2.9 GHz, the two over 5.45 to 5.95 GHz and one land-mobile channel.
- **The budget bounds a run.** With quick mode's time as the budget every look ends within 27 s of quick mode (36 s against 24 s at worst in proportion: the budget is looked at between batches, and one batch of LTE-LAA at 5 GHz is 12 to 14 s), and `unasked` lists what was left (up to 5,683 channels of 18 waveforms).

**The one box that loses.** 654 to 1146 MHz, the track of the 700 MHz downlink (confirmed, always on), one of its 24 boxes: 733.4 to 783.4 MHz, 21 ms. `--quick`: `cellular_downlink_700` confirmed as a slice of its always-on track, holding four confirmed P25 events. Default: the comb verifies one LTE uplink burst in it (780.3 to 782.5 MHz, 1 ms, 0.043 of the box's width: where `--quick` itself verifies uplink bursts in two narrow boxes of another track), and the box becomes `~cellular_downlink_700`, a best guess, holding both. The find is right and the tight boxes are the better for it: the three downlink carriers keep their levels (confirmed, confirmed, verified) and the burst is cut out as a part of its own, `~cellular_uplink_700` verified. Only the detector's box loses: the rule that lets a slice keep its track's label beside something small (`boxes._only_narrow`) knows the narrow land-mobile carriers only, and the default should never hold a name at a lower level than `--quick`. Not repaired here: `label_boxes` is being changed by the package on what a box takes from its track, and the repair is its item 6 (any content under a tenth of the box's width leaves the slice its label), with this box as its check.

### The recorded captures

Nine captures, 14,238 boxes: 125 s in `--quick`, 142 s in the default (0.96 to 1.38 a capture), peak 1.9 GB in both, 56 boxes newly verified or confirmed (48 `wifi_80211b_dsss` verified and 2 confirmed, 3 `bluetooth_le_data`, 3 `wifi_ofdm_80211ag`, all in the 2.4 GHz sweep at 100 MSps), none lower. The 825 to 835 MHz capture peaks at 1.4 GB (largest resident size) on the device in both modes; the 9.5 and 10.6 GB of section 7 were the NumPy runs.

### Suites on the device

On `ae8e8d9` with nothing changed in it, one after the other on the GPU:

| suite | result | time |
|---|---|---|
| fast suite | 7,177 passed, 14 skipped | 57 min |
| recorded captures against their pins | 13 passed | 2 min 53 s |
| synthetic set (300 captures) against its pins | 1 passed | 7 min 3 s |
| ARGUS plug-in | 218 passed | 1 min 46 s |

The pinned tests run `--quick`, so the pins did not move. The one failure section 7 lists (`tests/test_annotations.py::test_the_input_stays_and_both_ways_of_writing_agree`, NumPy) does not come back on a tree that nothing is committed to while the suite runs: the test compares two runs that both name the commit.

### Still open

- The truth sets in the default (`tools/truth_run.py ... --mode default`): the truth run's next step, on `main` after this merge.
- The comb on a look whose mask is flooded asks every narrow channel of the band of every such box. It is correct and it is what the mode is for, and it is two thirds of the time of those looks.
- The reviewer's device chain (`looks`) passes `--quick` from here on: its reference looks are quick mode's.
