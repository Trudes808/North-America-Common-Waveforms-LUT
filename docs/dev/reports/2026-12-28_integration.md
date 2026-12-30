# Integration of the branches of 2026-12-26 / 27

Branch `integ-2026-12-27`, from `wave3h-ism2g4` `47ca517`. NumPy engine only; nothing here ran on the device. Resume: the last row of "Merges" is the last branch done.
The reviewer added `burst-gnss-more` (after `burst-gps-l1`) to the order while this ran.

`main` moved to `41b92a3` meanwhile (phase 21T merged; one report section more than this branch's base, no code): merged as `9a34200` after the last branch, no conflict, so that this tree descends from the pushed `main`.

## Expected conflicts (dry runs against `47ca517`, before the first merge)

| branch | head | files that conflict |
|---|---|---|
| `wave3j-uas` | `5976b8b` | ANNOTATIONS, follow, emitters, bluetooth_le.yaml, verifier of lora_us915, three pinned CSV, test_lut_synthetic, test_narrowband_rows, test_negative_sets, test_stage_rows, audit_false_positives |
| `burst-vor-ils` | `bb737e2` | ANNOTATIONS, PLAN, emitters, test_negative_sets |
| `burst-radiosonde` | `dd0c2b7` | follow, emitters, test_narrowband_rows, test_negative_sets, test_stage_rows, test_tighten |
| `burst-meteor-lrpt` | `69286f1` | ANNOTATIONS, test_negative_sets |
| `burst-iridium` | `7755481` | emitters, test_stage_rows |
| `burst-dsc-vhf` | `67ccf06` | emitters, test_narrowband_rows, test_stage_rows |
| `burst-cv2x` | `2466ea9` | follow, emitters, test_negative_sets, test_stage_rows |
| `burst-r900` | `651d01c` | PLAN, emitters, test_grouped_ladder, test_narrowband_rows, test_stage_rows, audit_false_positives |
| `burst-zwave-lr` | `787e795` | PLAN, UNVERIFIED, test_grouped_ladder, test_narrowband_rows, test_negative_sets, test_stage_rows, test_tighten, audit_false_positives |
| `burst-trunking` | `5754081` | ANNOTATIONS, emitters, test_negative_sets |
| `burst-ax25-9600` | `23b5235` | follow, test_narrowband_rows, test_stage_rows |
| `burst-ctcss-dcs` | `fc51ce6` | `waveforms:` of `amateur_2m.yaml`, `amateur_70cm.yaml`: both kept; `nbfm.py` merged by itself (`grow_s` and `sub`) |
| `burst-wireless-mic` | `33a90c7` | ANNOTATIONS, emitters, test_stage_rows |
| `burst-sdars` | `6fc12bd` | UNVERIFIED, emitters, test_stage_rows |
| `burst-halow` | `8538640` | test_negative_sets, test_stage_rows, audit_false_positives |
| `burst-dsrc` | `6e914aa` | ANNOTATIONS |
| `burst-lte-laa` | `d9f171d` | test_negative_sets |
| `burst-gps-l1` | `7bb6a91` | ANNOTATIONS, PLAN, emitters, test_negative_sets, test_tighten, audit_false_positives |
| `burst-gnss-more` | `606df8c` | as `burst-gps-l1` |
| `burst-ism433` | `2ab609a` | test_negative_sets |

The burst branches also conflict with one another in the same list files, whatever the order. No order is clearly better: the order given is kept.

Resolution used throughout: where both sides add to a list or table, both are kept, ours first. A line both sides edited is merged token by token against the common ancestor.
Commit trailer: `Claude Code` (this session's own attribution rule), not the line named in the brief.

## Merges

| branch | head | conflicts and how each was resolved | tests on NumPy |
|---|---|---|---|
| `wave3j-uas` | `5976b8b` | lists: both kept. `emitters._pulsed`: 3H's oven clause first, then 3J's `channels_at_once` / `_answering` / `same_within_hz`; 3H's `hasattr(frames_together)` guard kept. `lora_us915.py`: 3J's move of the search to `core/dsp/lora_search.py` taken; 21T's `extent` kept in the verifier and its `emission=` applied in the moved `packet_events`. `bluetooth_le.yaml`: one `coexist` and one `synth_more` list of both. Three pinned CSV: see "Pins". | whole fast suite at `0090739`: 3,410 passed, 479 skipped, 0 failed |
| `wave3j-uas` extents | commit `0090739` | 13 `extent` lines by its report's table; `wifi_ofdm_5mhz.put_back` now stretches `Event.emission` as it stretches the event (its burst lay at a quarter of its time) | test_tighten 88 passed |
| `burst-vor-ils` | `bb737e2` | ANNOTATIONS, PLAN, emitters `BAND`, test_narrowband_rows, test_negative_sets: lists, both kept | common + own files: 240 passed, 134 skipped, 1 failed (native list, see below) |
| `burst-radiosonde` | `dd0c2b7` | follow, emitters, live_emitters, test_grouped_ladder, test_narrowband_rows, test_negative_sets, test_stage_rows, test_tighten `WIDER`, audit_false_positives: lists, both kept | common + own files: 1 failed, 306 passed, 196 skipped; negative sets of its ids: 84 passed |
| `burst-meteor-lrpt` | `69286f1` | lists: both kept. `core/fec/ccsds.py` existed on both branches: one file, the Meteor form (device rows, cached tables) with the LMS-6's `correct`, `coded` and constants added; its own copy of the field tables is dropped, `correct` reads the shared ones | common + own files: 1 failed, 232 passed, 3 skipped; negative sets of its ids: 23 passed |
| `burst-iridium` | `7755481` | lists: both kept. `emitters._pulsed`: the branch dropped a second find within 0.8 of the width by looking in `out`, which 3J fills only after the loop; the rule now uses 3J's `same_within_hz` (25.2 kHz, declared by the Iridium verifier): the better of the two stands, not the first, and no other id is touched by it | common + own files: 1 failed, 239 passed, 2 skipped; negative sets of its ids: 2 passed |
| `burst-dsc-vhf` | `67ccf06` | lists: both kept (emitters, live_emitters, test_grouped_ladder, test_narrowband_rows, test_stage_rows, audit_false_positives) | common + own files: 1 failed, 257 passed, 200 skipped; negative sets of its ids: 15 passed |
| `burst-cv2x` | `2466ea9` | lists: both kept. `FIXED` of `live_emitters.py`: neither form holds the other (DSC's asks from any box over the channel's centre after 0.55 s, whatever the columns' cover, and the box never asks for itself; C-V2X's asks from covered columns that touch any part of a 10 MHz channel, and an uncovered box still asks through its record), so both are kept: `FIXED` / `_emit_fixed` (DSC), `FIXED_COVERED` in `_emit_list` (C-V2X) | common + own files: 1 failed, 224 passed, 23 skipped; negative sets of its ids: 16 passed |
| `burst-r900` | `651d01c` | lists: both kept. The receiver of `itron_ert` moved to `core/dsp/ert_rx.py`: taken (nothing before it had changed the old place) | common + own files: 1 failed, 294 passed, 208 skipped; negative sets of its ids: 52 passed |
| `burst-zwave-lr` | `787e795` | lists: both kept (also `ism_900_generic.yaml` `waveforms:`). `UNVERIFIED.md`: ours, regenerated at the end. The 802.15.4 chip search moved to `core/dsp/oqpsk_dsss.py`: taken, no earlier branch had changed the old place | common + own files: 1 failed, 326 passed, 212 skipped; negative sets of its ids: 33 passed |
| `burst-trunking` | `5754081` | emitters, live_emitters, test_negative_sets: lists, both kept; the branch's reading of `HARD_LIMITS` in `test_other_waveforms` and `test_family_fast` taken as it is | common + own files: 1 failed, 243 passed, 2 skipped; negative sets of its ids: 47 passed |
| `burst-ax25-9600` | `23b5235` | lists: both kept. Address code moved from the APRS verifier to `core/dsp/ax25.py` and the frame builder to `synth/waveforms/_base.py`: taken; `_base.py` keeps the additions of `burst-vor-ils` beside it | common + own files: 1 failed, 291 passed, 216 skipped; negative sets of its ids: 42 passed |
| `burst-ctcss-dcs` | `fc51ce6` | `waveforms:` of `amateur_2m.yaml`, `amateur_70cm.yaml`: both kept; `nbfm.py` merged by itself (`grow_s` and `sub`) | common + own files: 1 failed, 344 passed, 3 skipped; negative sets of its ids: 30 passed |
| `burst-wireless-mic` | `33a90c7` | emitters, live_emitters, test_narrowband_rows, test_stage_rows: lists, both kept | common + own files: 1 failed, 835 passed, 167 skipped; negative sets of its ids: 4 passed |
| `burst-sdars` | `6fc12bd` | lists: both kept; `UNVERIFIED.md`: ours, regenerated at the end | common + own files: 1 failed, 283 passed, 3 skipped; negative sets of its ids: 23 passed |
| `burst-halow` | `8538640` | test_negative_sets, test_stage_rows, audit_false_positives: lists, both kept | common + own files: 1 failed, 307 passed, 3 skipped; negative sets of its ids: 12 passed |
| `burst-dsrc` | `6e914aa` | `_index.yaml`, test_library: lists, both kept | common + own files: 1 failed, 306 passed, 16 skipped; negative sets of its ids: 4 passed |
| `burst-lte-laa` | `d9f171d` | `_index.yaml`, test_library, test_negative_sets: lists, both kept | common + own files: 1 failed, 244 passed, 2 skipped; negative sets of its ids: 18 passed |
| `burst-gps-l1` | `7bb6a91` | lists: both kept | common + own files: 1 failed, 226 passed, 2 skipped; negative sets of its ids: 9 passed |
| `burst-gnss-more` | `606df8c` | lists: both kept. `ca_code.bits_of`: the C/N0 measured inside each bit (GPS branch) with the branch's `bit_ms` in place of the fixed 20 ms; `Family` and `fam=` taken. `galileo_e1.json` as the branch has it | common + own files: 1 failed, 281 passed, 2 skipped; negative sets of its ids: 29 passed |
| `burst-ism433` | `2ab609a` | test_negative_sets: lists, both kept | common + own files: 1 failed, 234 passed, 2 skipped; negative sets of its ids: 10 passed |

Commits of this branch beside the merges: `0090739` (3J's extents), the regenerated catalogue tables, `test_stage_rows.py` (`vor` and `ils_localizer` declare native rows, their branch had not listed them), the count of captures in the docstring of `test_lut_synthetic.py`.

The merges were made one after the other and tested behind them, each on a copy of its own merge commit; `test_stage_rows.py::test_native_declarations` therefore fails in every row from `burst-vor-ils` to `burst-ism433` and passes at the head.

How a merge was checked for losses: in every file both sides changed, the words gained in the result were counted against the sum of what each side gained over the common ancestor. They agree exactly in all of them except where a row above says that a hunk was written by hand.

## Not merged: what each would conflict with here (dry runs against the head)

| branch | head | conflicts |
|---|---|---|
| `burst-orbcomm` | `de5715d` | PLAN, emitters, live_emitters, vhf_satellite_137.yaml, test_negative_sets, test_stage_rows, audit_false_positives |
| `burst-audit-constant` | `6c503f1` | none by text. It counts equal copies once in nine existing ids; ids made since (3H, 3J, the burst) that share those engines have not been run with it |
| `burst-flaky-order` | `b13fc96` | none by text |
| `phase22t-truth` | `25307f4` | none |
| `phase23e-thorough` | `fbf0d75` (it was still moving) | ANNOTATIONS, emitters, wideband_looks |

## Generated documents

`tools/dev/build_catalog_tables.py` rewrote `docs/US_WAVEFORM_MAP.md` (16 rows); `US_BAND_MAP.md`, `US_SITE_PROFILES.md` and the block in `PLAN.md` came out unchanged. `UNVERIFIED.md` is made by another tool, `tools/dev/check_catalog_coverage.py`, which was run too; it also rewrote `COVERAGE.md` and `CORRECTIONS_TO_LIBRARY.md`, which no branch had regenerated since records were last changed.

## Pins

Nothing was measured again. Three pinned tables conflicted between waves 3H and 3J and were joined cell by cell (`lut_synth_regions_ladder.csv`, `lut_synthetic_rows_ladder.csv`, `real_regions_ladder.csv`): rows of either side kept, a cell one side changed taken from it, lists of attempts and of coexisting waveforms joined (8 + 167 and 3 + 17 cells). **The joined cells are what the tree should give, not what it gave.** They are held by slow or data tests, which were not run here.

To be re-pinned, by reading the branches (no run behind it unless a failing test is named below):

- the synthetic set: 300 captures now, 297 in the pins (three `synth_vhf_satellite_137+meteor_m_lrpt_*` missing); `decode_attempts` of rows in `marine_vhf` (`vhf_dsc_ch70`), `amateur_2m` and `amateur_70cm` (`lmr_analog_nbfm`, `packet_9600_g3ruh`), `ism_900_generic` (`neptune_r900`, `itron_idm`, `zwave_lr_912`), `ism_433` (`sensor_telemetry_433`, may rise to verified), and other records that gained ids; `wifi_5g` rows may tie with `lte_laa_b46`, `dsrc_80211p`
- `real_regions_ladder.csv`: the joined cells; five rows of the 100 MSps 2.4 GHz look that name HT (`burst-halow`'s pilots); rows of the 900 MHz looks (three ids more in what was tried)

## Whole fast suite, NumPy

| tree | result |
|---|---|
| after wave 3J and its extents, `0090739` | 3,410 passed, 479 skipped, 0 failed |
| after the sixth burst merge, `bfb10fc` | 3,945 passed, 531 skipped, 1 failed (native list) |
| after the twelfth, `d995b09` | 4,436 passed, 562 skipped, 1 failed (native list) |
| after the last, before the repairs below | 4,959 passed, 573 skipped, 2 failed (`test_every_how_has_a_basis`, `test_every_registered_stage_is_guarded`, both from `burst-sdars`) |
| **the head's code, `4c18a57`** (repairs and `main` in; only this log changed after it) | **4961 passed, 573 skipped, 15663 deselected, 14 warnings in 4046.48s (1:07:26)** |

For comparison `main` `41b92a3`: 3,049 passed, 426 skipped. 99 waveform ids are registered. No pinned test of the fast suite fails; the pins of the slow and data tests were not run. The three wall-clock tests known as unreliable passed in every run.
The last tree took 67 and 86 minutes on one core (wave 3J alone 51); the longest single test is 179 s, and `galileo_e1_os` alone costs 104 s in the noise cases.

## Edits beyond a merge

Each is a commit of its own. The last two repair something a branch had left, which its agent could not see because the whole fast suite was not run during the burst.

- `wifi_ofdm_5mhz.put_back`: the emission's place is stretched like the event's (found by `test_tighten.py`).
- `test_stage_rows.py`: `vor`, `ils_localizer` in the list of native rows.
- `test_annotations.py::test_every_how_has_a_basis`: `HOW_PLAN` (satellite radio) is an emitter's source like `HOW_AVERAGED`, so it is excepted beside it.
- `sirius_xm`, `sirius_xm_terrestrial`: `verify_iq` came from a mixin and so passed by the guard that counts a failing stage and repeats a device failure on the host; named in both classes, one line each.

## Device runs owed

`<scratchpad>/integ/gpu_owed.sh`: asks CuPy first, one job at a time, a log per step. It replaces the lists of the single reports and wave 3J's own script. In this order: rows and both engines alike; every id's own file; scenes; the whole fast suite; live and ARGUS lists and real captures; negative sets and bounds id by id (27 ids of the burst, 13 of wave 3J, 9 whose code moved or changed); memory per call (`row_bytes_factor` is an estimate in most new ids); wave 3J's scene and sensitivity; stored looks against the references; with `WITH_SYNTH=1` the synthetic set.
Not in the script: an overloaded replay before and after `burst-flaky-order` (belongs to that branch); the looks of 200 and 491 MSps over 137, 435, 470 to 608, 1575 and 1620 MHz that single reports ask for.

## Questions for the reviewer

1. `FIXED` and `FIXED_COVERED` in `live_emitters.py`: two mechanisms stay, for the reasons in the table. One could serve both if it had the trigger as a field; that would be a third design.
2. Iridium: of two finds within 25.2 kHz the better one stands now, by 3J's rule, where its branch kept the first. The branch's form would also have touched `nordic_esb_2g4_gfsk`, whose channels lie closer (1 MHz) than 0.8 of its width.
3. A microphone's supersonic tone (`measurements["supports"]`, `burst-wireless-mic`) now meets `cascade._supported` (`burst-ctcss-dcs`). Neither branch had both: where the look-up has already made `wireless_mic_uhf` its best guess, the tone now raises its confidence. The level stays candidate.
4. `public_safety_4940.yaml` says that `wifi_ofdm_5mhz` is to be named there once both are merged. Not done: that id does not search the 4.9 GHz centres.
5. `cv2x_pc5` against `dsrc_80211p` was owed after both merges. Measured here on NumPy, 6 seeds each way at 25 dB: 0 verified; the same for `wifi_ofdm_5mhz` against `dsrc_80211p`. Not added as a test.
6. The joined pins (section "Pins"): keep them until the device run, or go back to one side's?
7. `CORRECTIONS_TO_LIBRARY.md` and `COVERAGE.md` were rewritten by the tool that makes `UNVERIFIED.md`: keep?

## Reviewer's section (2026-12-28 and 29): the final branch, the device, the pins, the live loop

Everything above ran on NumPy. This section is what the device and the stored recordings said, what was repaired after it, and on what the merge to `main` rests. Branch `integ-final-2026-12-28`, from `integ-2026-12-27` `a6bd5cd`:

| commit | what |
|---|---|
| `041117c` | merge: bounds on dependent samples ([report](2026-12-28_bounds_on_dependent_samples.md)) |
| `0a80951` | three faults that only the device shows (below) |
| `fedbb8c` | `noaa_weather_radio`: a station never stops (`steadiness`) |
| `3812b20` | merge: `fm_broadcast` no longer refuses a strong station with an idle subsidiary carrier |
| `28b6695` | pins of the recorded captures |
| `2153ea2` | pins of the synthetic set |
| `601f1de` | merge: the generated status table (`docs/WAVEFORM_STATUS.md`, `python -m tools.waveform_status`), README, plan |
| `a57e179` | account and scratch paths in 48 documents replaced by `<repo>`, `<worktrees>`, `<scratchpad>` |
| `964a670` | merge: the live loop on 99 ids ([report](2026-12-28_live_loop_many_ids.md)); it brings `main` `4538684` |

### The first device run found five failures, all in packages that had run on NumPy only

| test | cause | repair |
|---|---|---|
| `test_stages_gpu::test_verifier_numpy_equals_cupy[cv2x_pc5]` | `sidelink._lambda` multiplied `math.comb()`, an integer beyond 64 bits, with a device array: OverflowError | a float (`0a80951`) |
| `test_cellular_rows::test_device_many_equals_each_alone[cv2x_pc5]` | bits 435.085019 on the host, 435.085045 on the device, compared to the sixth decimal | the test compares to 10^-5 relative |
| `test_grouped_ladder::..._on_the_device_equals_each_emission_alone[expresslrs_2g4]`, `[expresslrs_900]` | the tests asked for "verified"; the ids stop at a best guess since the audit's decision A5 | the tests follow the declared ceiling |
| `test_degenerate_words::test_generic[noaa_weather_radio-silence with a step]` | **verified at 10^-5 on the device and not on NumPy.** Both engines have exact zeros in the silence; the only "modulation" is the click of the carrier coming on, 8,283 Hz of peak deviation on NumPy (refused by luck) and 2,673 Hz on the device (verified) | `steadiness` (`fedbb8c`): the weakest 10 ms of the channel's power over the strongest must be at least 0.05, as `fm_broadcast.STEADY` |

The last is a false name the NumPy suite could not see. The rule that came of it is in the briefs of later packages: no Python integer that may pass 2^63 next to an array, no exact zero assumed after a filter, measured numbers compared between engines by a tolerance.

### The bounds package, and one finding against it

Read line by line: every repair divides an exponent by a measured figure of at least 1, counts copies once, or adds a condition; none can make a bound stronger. One finding of mine: after it `fm_broadcast` refused a strong station whose 67 or 92 kHz subsidiary carrier idles (unmodulated, 3 to 10 % injection): 4 of 4 verified at 15 dB, 0 of 4 at 30 dB. Repaired in `3812b20` (pilot harmonics 4 and 5 and the two strongest lines above 62 kHz are taken out before the likeness is measured): 4 of 4 in all six cases at 15 and 30 dB; periodic noise 0 of 6,000, returning sources 0 of 3,200. Stated limit: a comb of one or two lines above 62 kHz is not told from a station.

### The questions above

1. Both forms of `FIXED` stay until the live search for signals no detection points at is one mechanism (GNSS, satellite radio, DSC and C-V2X need the same thing).
2. Iridium's better-of-two stands. It is the same every run: `emitters._apart` sorts stably by level and bound over the channel order.
3. A microphone's tone reaching `cascade._supported` is the one path wanted. It adds an agreeing field to the best guess; no bound is printed and the level stays a best guess.
4. `public_safety_4940` does not name `wifi_ofdm_5mhz`.
5. The pairs `cv2x_pc5` / `dsrc_80211p` and `wifi_ofdm_5mhz` / `dsrc_80211p` should become permanent negative tests: owed, small.
6. The joined pins were not kept: both sets were made again from runs (below).
7. The regenerated `COVERAGE.md`, `CORRECTIONS_TO_LIBRARY.md` and `UNVERIFIED.md` stay.

### Stored looks: 27 recordings, 35,565 boxes

| compared | boxes | label or level moved |
|---|---|---|
| `a6bd5cd` against wave 3H's device runs (`47ca517`) | 35,565 | 0; over-wide named boxes 695 in both |
| `3812b20` against `a6bd5cd` | 35,565 | 1 |

The one: the wide look at the 850 MHz uplink, a track that is a clock line (25 MHz x 33, holding 0.78 of the box's power): one box went from `~cellular_uplink_850/NR`, verified by `nr_ul` at 10^-4.1, to `~clock_interference`. The bounds repair weakened its bound below the line, as it says it does. Two wider boxes of that track still verify as `nr_ul` (10^-5.6 and 10^-5.2). Whether a line alone can earn that label was tested on a made scene (a line at 0, 5.5, 12 and 20 dB over the box's noise, pure and 50 Hz wide, 420 kHz x 25.6 ms boxes on it in every frame): **702 boxes, 0 verified**. The two boxes are consistent with uplink slots at the lower edge of the carrier that the neighbouring tracks hold; an over-the-air look has no truth to prove it. No finding against the tree.

### Pins: made again from runs, not joined

- **Recorded captures.** On the device 6 of 13 failed, only in `decode_attempts` (the ids tried, in order) and two `alternatives` cells: the pins were older than eight ids (`vor`, `ils_localizer`, `wireless_mic_uhf`, `iem_ifb_fm_stereo`, `itron_idm`, `neptune_r900`, `zwave_lr_912`, `lte_laa_b46`). No label or level cell differed. Re-pinned from runs of the reference engine (`28b6695`); the columns that hold what was decoded stay empty, as before.
- **Synthetic set.** 300 captures now. Against the joined pins 185 cells in 88 rows differed and 3 rows were missing (Meteor LRPT, confirmed). Every class was read: the ids tried (74 cells); ExpressLRS at 2.4 GHz, three captures, verified to best guess (decision A5); VOR, three captures, best guess to verified by the new `vor` (10^-65); bits where copies now count once (DECT 1,633 to 935, POCSAG 183 to 50, 5 MHz Wi-Fi 350 to 246); ATSC 3.0's bound 10^-102.4 to 10^-100.1; one more best guess listed beside a verified one in five rows. `2153ea2`.
- **A defect found on the way.** `nacw classify` over a folder keeps every capture until the end: 76 GB after 237 of the 300, still growing. The reference run was made in 15 chunks of 20 instead (6 to 24 GB each), and the whole folder was then run on the device against the pins, which also shows that chunked and whole-folder rows agree. The reference-engine case of `tests/test_lut_synthetic.py` cannot run whole until file mode lets each capture go; that repair is with the thorough-mode package.

### Suites

| tree | engine | suite | result |
|---|---|---|---|
| `2153ea2` (chunks 00-03 on `28b6695`) | device | negative sets and bounds, 13 chunks | 12,991 passed, 2 skipped |
| `2153ea2` | device | recorded captures | 13 passed |
| `a57e179` | device | fast suite | 6,984 passed, 14 skipped (59 min) |
| `a57e179` | device | plug-in, annotations, tight boxes | 218 passed |
| `2153ea2` | device | synthetic set, whole folder | 1 failed: four cells of two `nordic_esb_2g4_gfsk` rows, the count of a search's checks (25,721 to 25,705; 16,487 to 16,488; frames, bits and bound equal). The rule for it (`tests/_helpers.py`, `_TRIES`: on the device that count may differ by a thousandth) was on `main` and not yet on this branch |
| **`964a670`** | device | synthetic set, whole folder | **1 passed** (300 captures, 10 min) |
| **`964a670`** | device | live list | **378 passed** |
| **`964a670`** | NumPy | live list with the slow tests | **309 passed, 69 skipped** |
| **`964a670`** | NumPy | plug-in, annotations, tight boxes, status table, text rule | 256 passed, 17 skipped |
| **`964a670`** | device | fast suite | **7,008 passed, 14 skipped** (1 h 43 min beside other jobs) |
| **`964a670`** | device | plug-in, annotations, tight boxes | **218 passed** |
| **`964a670`** | device | recorded captures | **13 passed** |

The negative sets were not run again after `964a670`: the merge changes the live loop only, and file mode imports none of it (`beside` and `due` are imported by `intake`, `scheduler`, `live_emitters` and one tool).

### The live loop

Read before the merge: the report, and that file mode imports none of the changed code. The live list passes on both engines (table above). Then nine stored looks were replayed through the loop on `main` `4538684` and on this tree (device engine, a thousand times the budget, a clock that counts calls; FM twice, 850 MHz down and up, 2107-2157 MHz, 3700-3900 MHz, 2387-2487 MHz at 100 MSps, 2404-2896 and 354-846 MHz at 491.52 MSps):

| mode | entries at verified or better: equal | new | gone | at another level | boxes equal | boxes that differ |
|---|---|---|---|---|---|---|
| band | 292 | 12 | 2 | 0 | 10,448 | 59 |
| frequency | 239 | 15 | 4 | 4, all up to confirmed | 12,575 | 484 |
| time only | 261 | 17 | 3 | 1, down to verified | 12,322 | 484 |

- **The same code twice** (three looks, two modes): 110 and 118 entries, 5,070 and 5,070 boxes, all equal.
- **Noise** (76 runs with nothing on the port): no entry and no box at verified or confirmed.
- Six of the nine looks have every box equal to `main`'s in every mode (the 354-846 MHz look but for 3 boxes; it folds into fewer entries with the same labels). What moved is at 2.4 GHz and in one cellular look.
- **2.4 GHz.** New: 40 of the 44 new entries are on the 2404-2896 MHz look, 36 of them Bluetooth BR/EDR or LE data channels; four BR/EDR channels go up from verified to confirmed. Gone: 802.11b at 2432 MHz (frequency) and LE data at 2410 MHz (time only) on the 100 MSps look, as the package's report says; on the 491.52 MSps look BR/EDR at 2450 MHz (frequency) and 802.11b at 2422 and 2432 MHz in two or three modes, where 802.11b at 2427 MHz is new: a 22 MHz signal answers on centres 5 MHz apart, and which of them carries the entry moved.
- **One carrier changes sides.** 2107-2157 MHz holds LTE carriers at 2115.1 and 2137.5 MHz (confirmed in every mode on both trees) and a weak one at 2125.0 MHz that is verified and never confirmed ("not confirmed in 4 searches of the channel"). Band mode has it on both trees. In frequency mode `main` has it and this tree does not (291 boxes verified there, open here); in time-only mode it is the other way round (290 boxes). Each tree repeats its own result. The carrier's search succeeds in some windows and not in others, and which windows are used changed: every box asks for its channel now, so a channel's searches are spent earlier in the stream. Net over the seven looks outside 2.4 GHz: 2,575 to 2,284 boxes at verified or better in frequency mode, 3,001 to 3,291 in time-only mode, 3,163 and 3,163 in band mode.

**Judged:** no name at verified or confirmed appears that `main` or file mode contradicts; what is gone is a weak carrier or a centre that moved, in a one-second stream. Owed, with the next live package: show on a longer stream that a channel given up early is asked again (in one second it is not), and spread the searches of an always-on carrier over the stream instead of spending them on its first boxes.

Not begun in the package: the receiver's products in the live path. Nothing live has run on the air since 2026-12-26.

### Owed after this merge

- Thorough file mode on this tree (its own branch and report), with the folder repair above.
- The open data sets as standing test sets (`integ-truth-2026-12-28`), and the repairs of what they showed: an RFID reader verified on meter bursts with the detector's boxes, LTE bursts of 20 ms dropped after they verified, a new record's wrong best guesses at 5 GHz, LoRa off the LoRaWAN raster not asked for.
- `lte_ul`, `nr_ul`: declare the ceiling their text states. "What is read" rows of seven ids in `docs/ANNOTATIONS.md`. The two negative pairs of question 5.
- The receiver's products in the live path (step 5 of the live package, not begun).
- Everything live waits for an antenna: nothing here was tested on the air since 2026-12-26.
