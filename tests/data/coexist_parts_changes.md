# Rows re-pinned by phase 8P item 8: a record's coexisting waveforms are parts of one emission

Rule (nacw/pipeline/boxes.py, "one emission, several waveforms"): the waveforms a record lists under `coexist:` are parts
of one emission with the record's main waveform. A box is covered by the main waveform's own events and its coexisting
waveforms' own events together (their bands' union) and takes the main waveform's label at the main waveform's level; a
coexisting waveform never outranks its record's main waveform in a box (it stays listed in `also`); a box of an
always-on track whose contents (events narrower than the box) are a coexisting waveform of the track's own record keeps
the track's label, the contents still reported.

Re-pinned from legacy-engine runs of this tree (main 47d67a9 merged): tests/data/real_regions_ladder.csv (3 rows) and
tests/data/real_boxes_summary.csv (the 700 MHz capture). Nothing else in tests/data changes (the 189 synthetic rows, the
other seven stress captures, the live replays: unchanged).

| capture | track | columns | before | after | why |
|---|---|---|---|---|---|
| OTA FM 88-108 | 4 | box_contains | `fm_broadcast:verified:1` | (empty) | an FM event narrower than its box is no longer the box's contents: with the station's HD Radio sidebands it covers the box (the box's label, FM stereo confirmed as an always-on slice, is unchanged) |
| OTA 700 MHz | 21 | box_contains | `lte_downlink:verified:1;lte_m:verified:1` | `lte_m:verified:1` | the LTE events of one box cover it together with LTE-M's: the box is labelled by LTE from its own events (verified, as before it was as an always-on slice) |
| OTA 700 MHz | 41 | boxes_confirmed, boxes_detected, box_labels | 11 confirmed, 1 detected (`contains` nbiot) | 12 confirmed | the box holding the NB-IoT anchor's events (cell_700_dl lists nbiot under `coexist:`) keeps the always-on LTE track's label, LTE confirmed |

Box summary, OTA 700 MHz: `confirmed cellular_downlink_700/LTE always-on track` 53 -> 54; `detected signal contains` 1 -> 0;
`verified ~cellular_downlink_700/LTE always-on track` 19 -> 18; `verified ~cellular_downlink_700/LTE own events` 0 -> 1.

Not pinned, from the figure runs: the 2026-11-10 sweep FM look's track 7 (an FM station merged with its HD Radio
sidebands in a 1.1 MHz box) goes from `~FM_broadcast/MP3` verified (18.8 bits, the sidebands) to `FM_broadcast/stereo`
confirmed (58.6 bits); 7 of its boxes change (2 from HD Radio verified to FM confirmed, 5 from `contains` to FM, 1
confirmed and 4 verified). The 700 MHz b12/b13 sweep look: 6 of the 59 boxes of the LTE track go from `contains` nbiot
to the track's LTE confirmed.
