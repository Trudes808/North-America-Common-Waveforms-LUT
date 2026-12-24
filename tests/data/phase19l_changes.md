# Phase 19L: pinned data and older tests changed

No pinned row changed: file mode's searches, labels and levels are as before.

One older test changed, on purpose:

| test | before | after | why |
|---|---|---|---|
| `tests/test_images.py::test_a_box_beside_a_carrier_is_its_own_carriers` | a box that lies past the edge of one carrier and inside the other lists its own carrier first and the neighbour second | it lists its own carrier only | a box that begins past a carrier's edge is no piece of that carrier any more, whatever the 3 % of slack; the box that crosses the edge still lists both |

New tests: `tests/test_live_average.py`, `tests/test_live_labels.py`, two in `tests/test_wf_lte_m.py`.
