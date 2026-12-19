# Phase 2B: library corrections (agent report, 2026-12-19)

Final report of the agent that did the work, as delivered.

## Phase 2b: library corrections. Done. 13 commits on `phase2b-library-corrections`, not pushed. Classifier is no worse.

Worktree: /home/sat3737/Documents/NACW-LUT-phase2b. The full record is in /home/sat3737/Documents/NACW-LUT-phase2b/docs/catalog/CORRECTIONS_APPLIED.md (C001–C107 = the order of CORRECTIONS_TO_LIBRARY.md, which is left untouched).

**Code changed:** 54 waveform YAMLs, `_index.yaml` (comments only), and `nacw/core/library.py`, which gains `skip_off_air`. An entry or variant marked `status: off_air` (with `off_air_since`) is kept in its file but neither loader returns it for matching. This is tested. The NOAA APT variant is marked off air since 2025-08-19. Each changed value carries a comment with the correction number, its source and the old value.

### Corrections by class

| Class | Applied | Text only | Skipped |
|---|---|---|---|
| 1 rejects (51) | 41, plus C046 in part | 3 (C020, C026, C044) | 6 |
| 2 mislabels (16) | 8 | 5 | 3 |
| 3 adds (7) | 1 (C054) | 1 (C081) | 5 |
| 4 text (33) | 4 | 23 | 6 |

Why the 20 were skipped:
- **The record lists the field as unverified:** C025, C030, C070, C072, C073, C074, C091, C094, C104.
- **C008 (1695–1710 MHz on `cell_aws_ul`):** the band carries Metop and Meteor direct-broadcast downlinks, and the entry is band-exclusive with requires_descriptors 0, so those passes would be labelled as handset uplinks.
- **C018 (BLE LE Coded / Channel Sounding) and C033 (SSR P6 pulse class):** stage 1 cannot express them without loosening a matched field.
- **New entries, variants or decoders:** C002, C045, C051, C085, C088.
- **Concern the research files, not the library:** C028, C107.
- **Not a trivial synth change:** C068.

**Two corrections were revised after the first evaluation made things worse:**
- **C046 (DME over 1030/1090 MHz):** the single 962–1213 MHz range turned two synthetic SSR interrogations from exact to signal, because their interval structure verifies DME's pulse-pair and PRI fields. Now only the named DME channels are added; ±0.5 MHz around 1030 and 1087.5–1093.5 MHz stay out.
- **C027 (LoRa):** lowering the band-plan burst floor to 3 ms made two real `ISM_900MHz_device` labels ambiguous. The floor stays at 20 ms; only the descriptor was widened.

### Before / after

| Run | exact / parent / signal / wrong |
|---|---|
| f60ea81 captures, f60ea81 library | 166 / 3 / 20 / 0, 47 decoded |
| f60ea81 captures, corrected library | 166 / 3 / 20 / 0, 47 decoded; no label changed, 4 confidences moved |
| corrected captures, f60ea81 library | 158 / 2 / 27 / **1** (+1 capture with no emission), 35 decoded |
| corrected captures, corrected library (new pinned baseline) | **163 / 2 / 23 / 0** (+1 capture with no emission), 38 decoded |

- The drop from 166 to 163 exact comes from new random draws, not the library: on the same new captures the old library does worse.
- The capture with no emission is a LoRa draw with no burst inside its 1 s (`n_bursts` 0), scored "none" under both libraries.
- The single-process and five-process runs of the corrected set agree cell for cell.

**Real data:** 0 labels inconsistent with the capture span, before and after.
- Nine stress captures (1932 tracks): labelled 284 → 285.
- November sweep (46 looks, 1084 tracks; 12 looks have no detector regions): labelled 395 → 396.

**Band-only look-up** (`nacw lookup`, no descriptors): recall 0.716 → 0.698, mislabel 0.004 → 0.003, negatives labelled as the entry 0.147 → 0.139.
- With a random stream per entry, the corrections alone move recall 0.720 → 0.704. Most of that is `vor_ils_nav`, which is intended: no longer band-exclusive because GBAS shares the band. The rest is the test drawing widths and bursts the real signals don't have.
- One unusual emitter (a narrow 1.3 GHz hopper) is now labelled L-band radar, because 409.6 µs radar pulses are now in range (C038). The test pins this.

### Every real label that changed
- **Stress set, ism2g4_full t182:** signal → `~Bluetooth_LE` (C017). It measures 493 kHz deviation at 2 Msym/s (LE 2M), which the old 320 kHz ceiling rejected. Two other BLE tracks keep their label with higher confidence.
- **Sweep, cell_850_ul_wide t30 and t32 (851.8 and 852.2 MHz):** signal → `~LMR_800MHz_trunked/P25` (C013). They measure as PSK with a 4.797 kHz symbol-rate line, the P25 simulcast signature.
- **Sweep, wifi_2g4 t114 and t32:** `~Bluetooth_BR_EDR` → signal, ambiguous with BLE (C017). Their measured 470–519 kHz deviation contradicts BR/EDR; it now fits BLE, so the two tie.
- **Sweep, wifi_2g4_wide t11:** signal → `~Bluetooth_LE` (C017, LE 2M).

### Where the corrections list was itself wrong
- **C046:** its premise that SSR is told apart from DME "by modulation" does not hold in this matcher (shown above).
- **C008:** ignores the satellite downlinks in 1695–1710 MHz that the catalog's own polar-orbiter record documents.
- **C020:** Wi-Fi 6E was already matching EHT 320 MHz (same subcarrier spacing, width set present).
- **C018:** LE Coded is already labelled `Bluetooth_LE/1M`; nothing is rejected.
- **C044:** amateur 2 m SSB is already accepted; only CW and narrow digital modes are rejected.
- **C025:** its fix (deleting the SiriusXM satellite centres) would itself reject every satellite carrier.
- **C004, C005, C009, C033, C026** are classed "rejects" but could not reject anything (C026 is a synth recipe).
- **C101** is classed text only but adds a channel.

### Tests
All tests pass:

| Set | Result |
|---|---|
| Fast (`pytest -q`) | 249 passed |
| Slow, measurement | 2 passed |
| Slow, end-to-end synthetic (`NACW_SYNTH_DIR` = corrected generation) | 1 passed, 24 min |
| Data, with `NACW_SLOW_REAL=1` | 10 passed: nine captures including 100 MSps, plus `--data-root` |

New pinned files in tests/data: `library_corrected.json`, `manifest_corrected.json`, `library_corrections_applied.json`, `lookup_corrected.json`, `lut_synth_regions_corrected.csv`, `lut_synthetic_rows_corrected.csv`, `real_regions_corrected.csv`. The `*_f60ea81` files are kept. `test_library.py` asserts the exact 137-change difference from f60ea81 and still checks the original split from git.

### Not done
- The X410 looks and `lut_sweep_2026-11-10_b` were not run.
- The sweep before/after comparison is documented but not pinned in a test.
- The old synthetic set classified with the corrected library is documented, not pinned.
- New entries, decoders, a multi-range pulse test, and per-channel synth symbol rates are left for later.
- CPU only throughout.

The corrected 189-capture generation (22 GB) is kept for reuse as `NACW_SYNTH_DIR`: /tmp/claude-1072903897/s/319337503655/scratchpad/phase2b/synth_new
