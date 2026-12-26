# Phase 19N: pinned data and older tests changed

Emitters of one record name a box only when they cover half of its width (`emitters.NAME_SHARE`); before, 0.3 with each counted at least eight detector columns wide. Remade with the legacy engine. 28 boxes of two captures are open now; no
other pinned capture, no synthetic row and no track's own label changed.

| file | rows | before | after | cause |
|---|---|---|---|---|
| `real_boxes_summary.csv`, 499-531 MHz capture | `~ATSC_TV`, verified, always-on track | 707 | 698 | boxes at 512 MHz that hold the edge of a station, less than half of the box |
| | `~ATSC_TV`, candidate, emitters | 5 | 0 | the same |
| | `signal`, open | 318 | 332 | these 14 boxes |
| `real_boxes_summary.csv`, 88-108 MHz capture | `FM_broadcast` and `FM_broadcast/stereo`, confirmed | 24, 41 | 20, 39 | boxes across the edge of a station (95.75, 92.7 MHz), and two 0.9 MHz wide over one station with HD Radio (0.4 MHz) |
| | `~FM_broadcast`, verified | 102 | 97 | boxes across an edge |
| | `~FM_broadcast`, candidate, emitters | 12 | 8 | the same |
| | `signal`, open; of these with `contains` | 492; 0 | 507; 2 | these 15 boxes |
| `real_regions_ladder.csv` | tracks 4, 11, 15, 26, 35, 36, 45, 46 (88-108 MHz) and 43, 50, 85 (499-531 MHz) | box counts by level, `box_labels`, `box_contains` | the same boxes | as above; label, level and evidence of the tracks are as they were |

Older tests changed, on purpose:

| test | before | after | why |
|---|---|---|---|
| `tests/test_emitters.py::test_a_track_wider_than_its_emitter_labels_only_the_boxes_on_it` | a 37.9 MHz box over a 14.6 MHz carrier keeps the carrier's name | open; a 24 MHz one keeps it | 0.39 of the box |
| `...::test_a_box_over_two_carriers_takes_the_better_one_it_holds` | a 40 MHz box over two 9 MHz carriers is named for them | open; a 26 MHz one is named | 0.45 of the box |
| `...::test_narrow_carriers_that_fill_a_box_together_keep_its_label` | four television channels name a 66 MHz box | a 40 MHz box | 0.36 against 0.6 |
| `tests/test_live_order.py::test_parked_boxes_go_to_the_entry_that_verifies_later` | the basis is read straight after an entry verified | after a step of the loop | names are asked again at the end of a step |

New tests: `tests/test_live_names.py`, `test_a_name_does_not_depend_on_waveforms_found_nowhere` in `tests/test_live_order.py`, `test_a_box_that_holds_a_station_lists_it` in `tests/test_emitters.py`.
