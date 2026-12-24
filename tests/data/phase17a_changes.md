# Phase 17A: pinned rows that changed

**None.** No row of `real_regions_ladder.csv`, `real_boxes_summary.csv`, `wideband_looks/expected.csv`, `lut_synth_*_ladder.csv`, `live_replay_fm.json` or
`live_replay_fm_sweep.json` differs from `review-merge` `8909eee`: the nine captures and the four derived looks hold no box that borrowed a level or a waveform, and none of
the receiver's copies.

One record was added to the library, `receiver_image` (no waveform, `kind: cross_track`, outside the band-plan view). It is listed in `tests/test_library.py`,
`ADDED_SINCE_FREEZE`, like the others added since the freeze; the frozen library, its corrections and the band-only look-up are unchanged.

The labels that did change are in the 61 wide looks, which are not pinned: `docs/dev/reports/2026-12-24_phase17a_box_levels.md`, sections 1 and 2.
