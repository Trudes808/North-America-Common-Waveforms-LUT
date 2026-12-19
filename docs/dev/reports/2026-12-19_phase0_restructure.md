# Phase 0: legacy classifier moved into the nacw package

_Final report of the implementing agent (Claude Opus 5.5), kept verbatim. Paths under `/tmp/.../scratchpad` were session scratch and no longer exist._

Phase 0 is finished on `phase0-restructure`. Every comparison I ran came out identical to the f60ea81 baselines, apart from the expected protocol-name → waveform-id renames listed below. Nothing was pushed, nothing was written under `/srv/shared`, and I did not touch the main checkout. The GPU was not used.

## 1. Commits (`f60ea81..HEAD`), git status clean
| commit | content |
|---|---|
| `008bb5e` | Library split: 76 `nacw/stage1_lut/waveforms/<id>.yaml` files plus `_index.yaml`, `tools/dev/split_library.py`, `manifest_io.py` → `nacw/core/library.py`, `integrations/argus/geometry.py`, `integrations/usrp_rates.py`, `tests/test_library.py` with the frozen JSON, the old YAML files removed with `git rm` |
| `dc7c779` | Renames only (`git mv` of the 13 scripts, content unchanged), so `git log --follow` works for every file. I checked it does. |
| `7ddde57` | core (`tracks`, `capture` + `SnippetSource`, `sigmf_io`) and stage 1 (`band_score`, `measure`, `descriptor_score`, `decide`) |
| `3d9f20c` | 12 stage-3 demodulators, 12 synth encoder files, shared code in `core` (`bits`, `fec/crc`, `fec/bch`, `dsp/basic`, `dsp/fsk4`, `dsp/paging`), `pipeline/` (`cascade`, `lookup`, `confidence`), `cli.py` |
| `8a8d5a4` | `tools/` and the pytest conversion |
| `205652e` | Two stale module names fixed in moved docstrings |

The repository root holds no `*.py` or `*.yaml`, the old test scripts are gone, there are no `sys.path` hacks, and `docs/` is unchanged.

## 2. Tests
Python is `/home/sat3737/Documents/North-America-Common-Waveforms-LUT/.venv/bin/python`, run from the worktree.

| set | command | result |
|---|---|---|
| fast | `python -m pytest -q` | 33 passed, 13 deselected (46–51 s) |
| slow | `NACW_SYNTH_DIR=<scratchpad>/baseline/lut_synth python -m pytest -q -m "slow and not data"` | 3 passed, 43 deselected (20 min 24 s) |
| data | `NACW_SLOW_REAL=1 python -m pytest -q -m data -rs` | 10 passed, 36 deselected (22 min 18 s) |

That is all 46 tests. They assert the following against the f60ea81 outputs:
- **Decode:** all 48 decoder results are equal (ok, weak, counts, variant, evidence, fields). 46/48 pass; RDS and P25 fail at 10 dB, as before.
- **Measure:** every printed case line matches. 17/17 at 20 dB, 17/17 at 30 dB, 15/17 at 12 dB.
- **Look-up:** every count matches (recall 0.716, mislabel 0.004, negatives 0.147).
- **Comb:** 61/61.
- **Synthetic end-to-end:** 189 captures, 166 exact / 3 parent / 20 signal / 0 wrong.
- **Real captures:** all 9, row for row, including the 100 MSps one.
- **`--data-root`:** on `fm_broadcast_85`, `sdw_measured` is true on all 20 tracks and RDS decodes KLBJ, KAMX and KKMJ.
- **New unit tests:** library equality, `centres_for` against the old `centre_for` (the same lists at every rate tried, including exact grid boundaries), `SnippetSource` against `CaptureIQ` (relative error ≤ 4.5e-4), registry coverage, and the AST import check.

Comparisons I ran outside pytest:
- **Full output files:** every column of `lut_regions.csv` (except `sdw_seconds`) and every `sdw_*.json` value (except `seconds`) is identical, for all 9 real captures and for the 189 synthetic ones. The only differences are the `decoded` and `decode_attempts` ids.
- **Synthetic generation:** I regenerated all 189 captures with `nacw synth`; all 568 files are byte-identical to the baseline.
- **Old commands vs new on real captures:** the band-only look-up's `lookup_regions.csv` and `nacw measure`'s SDW JSON are identical. `nacw decode` matches the old decoder on ADS-B (no decode in either), RDS, LTE and BLE.
- **Label writing:** written SigMF annotations and `manifest.csv`, on scratch copies, are identical for both classifiers.
- **Collector and plots:** the collector's plans are identical (band plan and library modes) and the overlay PNG is byte-identical.
- **Evaluation tools:** both evaluation tools give identical output apart from the id renames.
- **Function by function:** 375 of 481 old top-level definitions are byte-identical; the other 106 differ only by the mechanical import, rename and integrity-field edits, which I reviewed.

## 3. Wall time on the nine real captures (s)
| capture | old | new |
|---|---|---|
| adsb_dme | 97.68 | 96.01 |
| cell700_downlink | 137.10 | 139.16 |
| cell850_uplink_narrow | 231.42 | 232.76 |
| fm_broadcast | 35.46 | 37.76 |
| hdtv_uhf | 60.51 | 62.31 |
| ism2g4_full (100 MSps) | 306.71 | 308.55 |
| ism2g4_narrow | 218.38 | 220.58 |
| ism900 | 27.23 | 25.52 |
| wifi5g | 100.45 | 99.22 |
| **total** | **1214.9** | **1221.9** |

Classifying the 189 synthetic captures took about 17.5 min (old) and 17 min 54 s (new); generating them took 7 min (old) and 7 min 8 s (new). Both machines had other jobs running.

## 4. Deviations from the spec
1. **Outputs that changed on purpose:**
   - `decoded` / `decode_attempts` now hold stage-3 ids.
   - `argus:decode` keeps its `"protocol"` key, with the new id as its value.
   - The summary JSON `library` / `manifest` fields name the waveforms folder.
   - In `lut_synthetic_rows.csv`, `decodable` holds the new ids, and `murs_151` now lists `p25_phase1`. This follows from the spec's rule that every entry the registry mapped gets a `waveforms:` list. Behaviour is unchanged because p25 uses the "box" rule.
   - `nacw decode` prints `waveform_id` plus `integrity_bits` and `payload`.
2. **USRP rate table:** it is at `nacw/integrations/usrp_rates.py`, not `tools/usrp_rates.py`, because `nacw.synth.scenes` needs `snap_rate` and package code cannot import from `tools/`.
3. **Extra CLI command:** I added `nacw lookup`, which keeps the band-only look-up's command line. `check-library` checks the merged 76-entry library; `lookup --check-manifest` keeps the old 55-entry check.
4. **Band-plan view:** `load_manifest()` with no path returns the entries not marked `new`, with the descriptor-layer keys removed. Its entries deep-equal the old manifest load. Both loaders still read the two-file layout when given file paths; such a library is returned with its old `decode:` lists, and the CLI warns that they are not tried.
5. **Code placement:**
   - `core/sigmf_io.py` imports `integrations.argus.geometry`, because the readers need the detector geometry.
   - `oqpsk_chips_waveform` stays in the stage-3 802.15.4 file, because the decoder builds its reference table by running the modulator; synth re-exports it.
   - Synth files import some stage-3 functions, not only constants (e.g. `dect_rcrc`, `modes_remainder`).
   - `LOW_SNR_DB` lives in `stage1_lut/decide.py`, since stage 1 may not import `pipeline`; `confidence.py` re-exports it.
6. **Skeleton and config changes:**
   - `stage3_demod/base.py` gains an `integrity_bits()` helper, and `demod()` now times the whole call, as `attempt()` did.
   - `pyproject.toml` gains `pythonpath = ["."]` and `addopts = -m "not slow and not data"`.
   - `tests/__init__.py` and `tools/__init__.py` were added so imports work without `sys.path` hacks.
   - `LIBRARY_ONLY_KEYS` lists `waveforms` instead of `decode`.
7. **`integrity_bits` choices:**
   - DF11 frames count 17 bits (128 accepted remainders).
   - SCM+ counts 16.
   - RDS counts 40 per complete group.
   - `payload` is CLEAR as the spec lists, although POCSAG and FLEX read only addresses / frame info and 802.15.4 does not check the security bit; the `encryption` attributes say so.
8. **Emission bounds:** the cascade builds its `Emission` from the track's own `f_lo` / `f_hi`, so `fc` and `bw` are exact. The decode CLI uses `fc ± bw/2`, which can differ in the last bit.
9. **Crash path:** where the old `attempt()` crashed (every candidate band under 256 samples), the new code returns a not-attempted result.
10. **Smaller points:**
    - Synth modules have no `SYNTH` object, so `registry.synth()` returns `None`.
    - The missing-recording warning also prints for captures that `--select` later filters out.
11. **Commits:** there is one extra commit (the rename-only one). Intermediate commits do not run; only the final tree was tested.

## 5. Legacy code that looks wrong (not fixed; lines as of f60ea81)
- **`decode_waveforms.py:1467` and `:1767`:** DMR with 3 or more syncs, or UAT with 2 or more, comes back `ok` and not `weak`. A sync-only result therefore gets confidence 0.97 and stops the decode search. `ASSESSMENT.md` says these are "correctly marked weak", which the code contradicts. Their `integrity_bits` of 0 now makes this visible.
- **`decode_waveforms.py:1880`:** `out[:max(max_cands, 30)]` should probably be `min`; as written, `max_cands=15` never applies.
- **`decode_waveforms.py:1913`:** `best.seconds` raises `AttributeError` when every candidate band is too short.
- **`decode_waveforms.py:522`:** `fsr = 228e3` overwrites the rate `resample()` actually achieved.
- **`common_waveforms_look_up.py:834–835`:** a dead `for cand … : pass` loop; the per-capture `input` path in `preprocess_summary.json` is never used.
- **`common_waveforms_look_up.py:1021` and `lut_classify.py:845`:** they look for per-capture `manifest.csv` at `<root>/*/`, but `preprocess_dataset.py` nests it at `<root>/<cap>/<cap>/`, so those label columns are never updated. I confirmed this on a scratch copy.
- **`decode_waveforms.py:1274`:** the ERT evidence looks up a meter's type by id only, not by (kind, id).
- **Unused code:** `RDS_SEQ` (`decode_waveforms.py:430`), `_lowpass_complex` (`:493`), `DECT_P32_BITS` (`:1479`), the loop variable `sf` (`:913`), and the imports `field` (collector) and `defaultdict` (OTA evaluation script).
- **Old script names in outputs:** the VERSION strings and `core:description "synthetic (synth_lut_scenes.py)"` still name the old scripts. I kept them so outputs stay byte-identical.

Baselines, comparison scripts and logs are in `/tmp/claude-1072903897/s/319337503655/scratchpad/phase0/`; the definition-by-definition diff is `defs_report.txt` there.
