# Phase 14N: pinned rows that changed

3450-3550 MHz left the record `cell_cband_tdd` (3700-3980 MHz now) for a record of its own, `pulses_3450`. Compared with `b913d09`. No row moved to or from
verified or confirmed. No row of the real captures (`real_regions_ladder.csv`, `real_boxes_summary.csv`, `wideband_looks/expected.csv`) changed: none of the nine captures
and four derived looks holds the band.

## The library (`library_corrected.json`, `manifest_corrected.json`, `library_corrections_applied.json`): one record, correction C108

| record | field | before | after |
|---|---|---|---|
| `cell_cband_tdd` | `freq_ranges_hz` | 3450-3550 and 3700-3980 MHz | 3700-3980 MHz |
| `cell_cband_tdd` | `name`, `source` | name the 3.45 GHz Service as well | the 3.7 GHz Service only |
| `cell_cband_tdd` | `synth.ranges_hz` | absent | 3700-3980 MHz, twice (the number of random draws stays what it was) |

The new record is listed in `tests/test_library.py`, `ADDED_SINCE_FREEZE`, like the others added since the freeze.

## The synthetic set (`lut_synth_regions_*.csv`, `lut_synthetic_rows_*.csv`; `ladder` and `corrected`): one capture replaced

| before | after |
|---|---|
| `synth_cell_cband_tdd_01_c3489.294M_r61.44M_snr27`, ~cellular_TDD_C-band, candidate | `synth_cell_cband_tdd_01_c3812.782M_r61.44M_snr27`, ~cellular_TDD_C-band, candidate |

The scene of the C-band record stays on the C-band record: this draw lay in 3450-3550 MHz. Same signal, same noise, another centre; every other column is equal except the
frequency in the evidence. The other 188 captures of a new generation are the old ones, byte for byte. **A generation made before this phase no longer fits the pins.**

## The band-only look-up (`lookup_corrected.json`, 150 draws a record): three rows

| record | what | before | after | why |
|---|---|---|---|---|
| `cell_cband_tdd` | labelled exactly | 133 | 141 | the draws that lay in 3450-3550 MHz lie in 3700-3980 MHz, a wider block that fewer boxes run out of |
| `cell_cband_tdd` | negatives: off band, labelled otherwise / merged, labelled as the record | 1 / 12 | 2 / 13 | the same |
| `cbrs_3550` | labelled exactly | 118 | 120 | two boxes across 3550 MHz, cut by the lower edge of the capture, no longer tie with the C-band record |
| `cell_2500_tdd` | negatives: off band, labelled otherwise | 4 | 2 | two draws thrown into 3450-3550 MHz were called C-band cellular |

Over all records: exact 5,343 -> 5,353 of 7,650, ties that name the record 136 -> 134, no label 1,865 -> 1,857.
