# Integration of the branches of 2026-12-26 / 27

Branch `integ-2026-12-27`, from `wave3h-ism2g4` `47ca517`. NumPy engine only; nothing here ran on the device. Resume: the last row of "Merges" is the last branch done.
The reviewer added `burst-gnss-more` (after `burst-gps-l1`) to the order while this ran.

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
| `wave3j-uas` | `5976b8b` | lists: both kept. `emitters._pulsed`: 3H's oven clause first, then 3J's `channels_at_once` / `_answering` / `same_within_hz`; 3H's `hasattr(frames_together)` guard kept. `lora_us915.py`: 3J's move of the search to `core/dsp/lora_search.py` taken; 21T's `extent` kept in the verifier and its `emission=` applied in the moved `packet_events`. `bluetooth_le.yaml`: one `coexist` and one `synth_more` list of both. Three pinned CSV: see "Pins". | TESTS:wave3j-uas |
| `wave3j-uas` extents | commit `0090739` | 13 `extent` lines by its report's table; `wifi_ofdm_5mhz.put_back` now stretches `Event.emission` as it stretches the event (its burst lay at a quarter of its time) | test_tighten 88 passed |
| `burst-vor-ils` | `bb737e2` | ANNOTATIONS, PLAN, emitters `BAND`, test_narrowband_rows, test_negative_sets: lists, both kept | TESTS:burst-vor-ils |
| `burst-radiosonde` | `dd0c2b7` | follow, emitters, live_emitters, test_grouped_ladder, test_narrowband_rows, test_negative_sets, test_stage_rows, test_tighten `WIDER`, audit_false_positives: lists, both kept | TESTS:burst-radiosonde |
| `burst-meteor-lrpt` | `69286f1` | lists: both kept. `core/fec/ccsds.py` existed on both branches: one file, the Meteor form (device rows, cached tables) with the LMS-6's `correct`, `coded` and constants added; its own copy of the field tables is dropped, `correct` reads the shared ones | TESTS:burst-meteor-lrpt |
| `burst-iridium` | `7755481` | lists: both kept. `emitters._pulsed`: the branch dropped a second find within 0.8 of the width by looking in `out`, which 3J fills only after the loop; the rule now uses 3J's `same_within_hz` (25.2 kHz, declared by the Iridium verifier): the better of the two stands, not the first, and no other id is touched by it | TESTS:burst-iridium |
| `burst-dsc-vhf` | `67ccf06` | lists: both kept (emitters, live_emitters, test_grouped_ladder, test_narrowband_rows, test_stage_rows, audit_false_positives) | TESTS:burst-dsc-vhf |
| `burst-cv2x` | `2466ea9` | lists: both kept. `FIXED` of `live_emitters.py`: neither form holds the other (DSC's asks from any box over the channel's centre after 0.55 s, whatever the columns' cover, and the box never asks for itself; C-V2X's asks from covered columns that touch any part of a 10 MHz channel, and an uncovered box still asks through its record), so both are kept: `FIXED` / `_emit_fixed` (DSC), `FIXED_COVERED` in `_emit_list` (C-V2X) | TESTS:burst-cv2x |
| `burst-r900` | `651d01c` | lists: both kept. The receiver of `itron_ert` moved to `core/dsp/ert_rx.py`: taken (nothing before it had changed the old place) | TESTS:burst-r900 |
| `burst-zwave-lr` | `787e795` | lists: both kept (also `ism_900_generic.yaml` `waveforms:`). `UNVERIFIED.md`: ours, regenerated at the end. The 802.15.4 chip search moved to `core/dsp/oqpsk_dsss.py`: taken, no earlier branch had changed the old place | TESTS:burst-zwave-lr |
| `burst-trunking` | `5754081` | emitters, live_emitters, test_negative_sets: lists, both kept; the branch's reading of `HARD_LIMITS` in `test_other_waveforms` and `test_family_fast` taken as it is | TESTS:burst-trunking |
| `burst-ax25-9600` | `23b5235` | lists: both kept. Address code moved from the APRS verifier to `core/dsp/ax25.py` and the frame builder to `synth/waveforms/_base.py`: taken; `_base.py` keeps the additions of `burst-vor-ils` beside it | TESTS:burst-ax25-9600 |
| `burst-ctcss-dcs` | `fc51ce6` | `waveforms:` of `amateur_2m.yaml`, `amateur_70cm.yaml`: both kept; `nbfm.py` merged by itself (`grow_s` and `sub`) | TESTS:burst-ctcss-dcs |
| `burst-wireless-mic` | `33a90c7` | emitters, live_emitters, test_narrowband_rows, test_stage_rows: lists, both kept | TESTS:burst-wireless-mic |
| `burst-sdars` | `6fc12bd` | lists: both kept; `UNVERIFIED.md`: ours, regenerated at the end | TESTS:burst-sdars |
| `burst-halow` | `8538640` | test_negative_sets, test_stage_rows, audit_false_positives: lists, both kept | TESTS:burst-halow |
| `burst-dsrc` | `6e914aa` | `_index.yaml`, test_library: lists, both kept | TESTS:burst-dsrc |
| `burst-lte-laa` | `d9f171d` | `_index.yaml`, test_library, test_negative_sets: lists, both kept | TESTS:burst-lte-laa |
| `burst-gps-l1` | `7bb6a91` | lists: both kept | TESTS:burst-gps-l1 |
| `burst-gnss-more` | `606df8c` | lists: both kept. `ca_code.bits_of`: the C/N0 measured inside each bit (GPS branch) with the branch's `bit_ms` in place of the fixed 20 ms; `Family` and `fam=` taken. `galileo_e1.json` as the branch has it | TESTS:burst-gnss-more |
| `burst-ism433` | `2ab609a` | test_negative_sets: lists, both kept | TESTS:burst-ism433 |
