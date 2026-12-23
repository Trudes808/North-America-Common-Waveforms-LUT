# Phase 14P: pinned rows that changed

None. 3450-3550 MHz keeps the standard NR block search and decode: the record `pulses_3450` names `nr_fr1_dl` and has a label for each case. Compared with `cb8f191`.

| pinned file | why no row moved |
|---|---|
| `real_regions_ladder.csv`, `real_boxes_summary.csv`, `wideband_looks/expected.csv` | none of the nine captures and four derived looks holds the band |
| `lut_synth_regions_*.csv`, `lut_synthetic_rows_*.csv` | no synthetic capture lies in the band since phase 14N |
| `lookup_corrected.json` | the record is tier C: the look-up never labels a track from it, and no other record ties with it |
| `library_corrected.json`, `manifest_corrected.json`, `library_corrections_applied.json` | the record is listed in `tests/test_library.py`, `ADDED_SINCE_FREEZE`, and is not in the band-plan view |

What the record says is held by `tests/test_pulses_3450.py`, not by a pin.
