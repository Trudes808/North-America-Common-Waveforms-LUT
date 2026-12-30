# Every possibility is what `nacw classify` does; `--quick` is what it did

Branch `thorough-default-2026-12-29`, from `6985676`. NumPy engine only: nothing here ran on the device (owed: `<scratchpad>/default/gpu_owed.sh`). Not pushed. Scratch: `<scratchpad>/default/`.
The owner's decision of 2026-12-29: "make it the default with the flag instead to run in quick mode". File mode only.

## Results

@RESULTS@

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

@REAL@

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

@OPEN@

## 7. Suites

@SUITES@
