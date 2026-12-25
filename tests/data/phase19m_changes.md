# Phase 19M: pinned data and older tests changed

**No pinned row changed.** The live replays that are pinned (`live_replay_fm.json`, `live_replay_fm_sweep.json`) read the whole band, where nothing is filled; file mode does not use the code that changed.

Older tests changed, on purpose:

| test | before | after | why |
|---|---|---|---|
| `tests/test_live_average.py::test_a_carrier_only_the_average_shows_takes_its_boxes_back` | the averaging itself moves boxes (`average_boxes` > 0) | that, or the boxes come with the parked entry that is folded into the carrier (`merged_into_carrier`) | boxes of a folded parked entry go along now; the labels the test asserts are the same |
| `tests/test_argus_stream.py` | the channelizer's running `floor`; `_czt` returns the floors it saw | `SnippetStream.floor(stop)`; `_czt` returns the spectrum only | the floor is the stream's |

New tests: `tests/test_live_order.py`.
