# Phase 19L: pinned data and older tests changed

The live-loop part of the phase changed no pinned row. The integration let file mode judge a weak FM station beside a strong one by its programme (`emitters._fm_own`), and rows of FM looks
changed with it:

| file | rows | before | after | cause |
|---|---|---|---|---|
| `real_boxes_summary.csv`, 88-108 MHz capture | `~FM_broadcast`, verified, always-on track | 97 | 102 | the station at 95.9 MHz is verified (log10 Pfa -11.2). The old peak and skirt rules left it out beside 95.5 MHz |
| | `~FM_broadcast`, candidate, piece of an emitter | 678 | 1038 | boxes inside that station's channel |
| | `signal`, open | 857 | 492 | the same 365 boxes |
| `real_regions_ladder.csv`, 88-108 MHz capture | tracks 35 and 37 to 42 (95.2 to 96.2 MHz) | box counts by level | the same 365 boxes | as above |
| | track 35, `integrity_bits` | 308.4 | 307.4 | more channels tried, and paid for |
| `wideband_looks/expected.csv`, `pin_fm_broadcast` | FM 96.3 MHz | open | verified | a station of the truth table that the old skirt rule missed at this rate |

Older tests changed, on purpose:

| test | before | after | why |
|---|---|---|---|
| `tests/test_images.py::test_a_box_beside_a_carrier_is_its_own_carriers` | a box that lies past the edge of one carrier and inside the other lists its own carrier first and the neighbour second | it lists its own carrier only | a box that begins past a carrier's edge is no piece of that carrier any more, whatever the 3 % of slack; the box that crosses the edge still lists both |
| `tests/test_live_average.py` (of this phase) | the basis in free text | words of `core.annotation.BASES` | one vocabulary |
| `tests/test_fm_programme.py` | `live_emitters._fm_peak` | `emitters.fm_peak` | both modes use the one rule |
| `tests/test_negative_sets.py`, `HARD_LIMITS` | four pairs | six: `atsc_tv` on periodic noise, `noaa_weather_radio` on 4-FSK | found by the live audit; no verifier changed for them |

New tests: `tests/test_live_average.py`, `tests/test_live_labels.py`, two in `tests/test_wf_lte_m.py`, one each in `tests/test_fm_programme.py`, `tests/test_artefacts.py` and `tests/test_argus_stream.py`.
