# Phase 17V: pinned rows that changed

Compared with `main` `a2ea4fa`, regenerated with the legacy engine on NumPy. 28 cells of 12 rows of the real captures and 1 of the synthetic set, and one pair of box counts. **No row lost a level; one gained one.**
Nothing else moved: `wideband_looks/expected.csv`, `lut_synthetic_rows_ladder.csv`, `decode_ladder.json`, the live replays and the stage-1 columns are unchanged.

## `real_regions_ladder.csv`

| capture | track | column | before | after | why |
|---|---|---|---|---|---|
| 825-835 MHz | 66 | `verified_by` | `nr_ul`, log10 Pfa -14.8 | -12.1 | the bound is the weaker of noise and of lines that are always there (`uplink_rx.contrast_many`) |
| 88-108 MHz | 35 | `verified_by` | names `hd_radio_fm` | names `fm_broadcast` | both are confirmed at 95.5 MHz; the pipeline names the one with the better bound, and HD Radio's counts repeated blocks as one now |
| 88-108 MHz | 35 | `integrity_bits` | 104.7 | 308.4 | the bits of the waveform named |
| 2387-2487 MHz | 106 | `estimate`, `entry`, `variant`, `confidence`, `verified`, `decoded`, `level`, `integrity_bits`, `payload`, `encryption`, `verified_by`, `decode_attempts`, `alternatives`, `resolved_by`, `coexist`, `box_labels` | `~Bluetooth_BR_EDR\|Bluetooth_LE`, candidate, 0.939 | `~Bluetooth_LE/2M`, verified, 0.968, log10 Pfa -5.2, 18.2 bits | two LE 2M packets on one CRCInit; access addresses no link may have (Core Specification Vol 6 Part B 2.1.2) no longer enlarge the search |
| 2387-2487 MHz | 146, 147 | `in_band` | `bluetooth_le_data:verified` | `bluetooth_le_data:confirmed` | the same: one more link reaches 24 bits |
| 2387-2487 MHz | 81, 114, 118, 197, 204, 245 | `integrity_bits` | 37.1, 70.0, 34.0, 35.2, 35.2, 76.9 | 37.0, 69.6, 33.8, 35.0, 35.0, 76.5 | a packet labelled by a link confirmed elsewhere pays for the number of links known, now one more (read from the rule, `check_linked`; not traced row by row) |
| 2387-2487 MHz | 101 | `verified_by` | "own regions: 4 of 16 LE 1M packets found ..." | the text without that part | the 12 other packets had addresses no link may have; bound and bits are the same |

## `real_boxes_summary.csv`

2387-2487 MHz: three boxes of track 106 move from candidate `~Bluetooth_BR_EDR|Bluetooth_LE` (5 -> 2) to candidate `~Bluetooth_LE/2M` (15 -> 18).

## `lut_synth_regions_ladder.csv`

`synth_lmr_uhf_450_02_c468.566M_r25M_snr15`, track 0, `verified_by`: `dmr`, log10 Pfa -96.2 -> -95.6. The sync's 24 outer bits are charged at the outer fraction measured around the syncs (just above 1/2 here).
