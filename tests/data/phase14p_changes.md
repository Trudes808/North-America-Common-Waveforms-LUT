# Phase 14P: pinned rows that changed

No row of a pinned data file. 3450-3550 MHz keeps the standard NR block search and decode through a record of its own, `cell_3450_tdd`. Compared with `cb8f191`.

One list in a test changed:

| where | what | before | after |
|---|---|---|---|
| `tests/test_library.py`, `ADDED_SINCE_FREEZE` | records added since the freeze | 4 | 5: `cell_3450_tdd` |

The counts that test derives from the list follow: 80 -> 81 entries, 25 -> 26 new ones.

| pinned file | why no row moved |
|---|---|
| `library_corrected.json`, `manifest_corrected.json`, `library_corrections_applied.json` | they hold the frozen records; a record added since is listed in the test, and `new: true` keeps it out of the band-plan view |
| `lookup_corrected.json` | the record is tier C: the look-up never labels a track from it, and it ties with no other |
| `lut_synth_regions_*.csv`, `lut_synthetic_rows_*.csv` | the record has no synthetic scene, and no synthetic capture lies in the band since phase 14N |
| `real_regions_ladder.csv`, `real_boxes_summary.csv`, `wideband_looks/expected.csv` | none of the nine captures and four derived looks holds the band |
