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
