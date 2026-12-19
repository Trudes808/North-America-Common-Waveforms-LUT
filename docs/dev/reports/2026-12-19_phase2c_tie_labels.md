## Phase 2C report: ambiguous look-ups are now labelled "A or B" (`~A|B`)

Ambiguous look-ups now get a tie label, and no row that had a label before changed. Every track labelled before keeps its label, entry, variant, confidence and level. This holds on the synthetic set, the nine stress captures and the sweep. Every `signal` track with an "ambiguous" reason is now a tie (`~A|B`, CANDIDATE). The synthetic set still has zero `wrong`: all 5 synthetic ties name the truth. No threshold changed, and I did not have to restrict the tie rule.

**Before (ba6e17b, phase 2A) and after (this branch)**

| set | tracks | labelled, one label | tied (open) | resolved (`resolved_by` set) | `signal` with an ambiguous reason | wrong |
|---|---|---|---|---|---|---|
| Synthetic, 189 captures / 188 tracks | 188 | 165 → 165 | 0 → 5 | 0 → 1 | 5 → 0 | 0 → 0 |
| Nine N320 stress captures | 1932 | 305 → 305 | 0 → 21 | 0 → 3 | 21 → 0 | no ground truth; span check: 0 → 0 inconsistent |
| Sweep lut_sweep_2026-11-10 (46 captures, 34 with tracks) | 1084 | 401 → 401 | 0 → 16 | 0 → 1 | 16 → 0 | span check: 0 → 0 inconsistent |

- **Synthetic scores:** exact 163 → 163, parent 2 → 2, tie 0 → 5, signal 23 → 18, none 1 → 1, wrong 0 → 0.
- **No tie was newly resolved.** The 5 resolved rows (1 synthetic, 3 stress, 1 sweep) were already labelled CONFIRMED Bluetooth_LE before. Each was a stage-1 tie between Bluetooth_BR_EDR and Bluetooth_LE that the phase-2A ladder had already settled. They now record the tie set and `resolved_by = stage3:bluetooth_le`.
- **Why nothing new resolves:**
  - Every alternative is within 0.10 of an eligible record, so its confidence is at least 0.60, well above the ladder's 0.2 runner-up floor.
  - The phase-2A ladder therefore already tried each alternative's verifier, and any success had already labelled the row.
  - The 4-waveform budget skipped no alternative's waveform in any run.
  - So with today's 12 waveforms, ties add labels only where nothing verified.
  - No tie was narrowed at VERIFIED either.
- **Span check:** it now applies to every alternative of a tie.
- **Band-only look-up**, 7650 positives:
  - Unchanged: 5343 exact, 282 parent, 24 other.
  - The 2001 that are not labelled split into 136 ties that name the entry, 0 ties that do not, and 1865 none.
  - Negatives: 12 of 6331 are ties, 6 of which name the violated entry. Unusual emitters: 0 ties.

**Most common tie sets, stress captures plus sweep (37 open ties; only six distinct sets exist)**

| tie set | tracks | can be tested by stage 2 / 3 today | no verifier or demodulator |
|---|---|---|---|
| Bluetooth_BR_EDR \| Bluetooth_LE | 27 (21 stress, 6 sweep) | Bluetooth_LE (bluetooth_le) | Bluetooth_BR_EDR (lists no waveform) |
| Bluetooth_LE \| Zigbee_802.15.4 | 3 | bluetooth_le, ieee802154_oqpsk | – |
| Bluetooth_BR_EDR \| Bluetooth_LE \| Zigbee_802.15.4 | 3 | bluetooth_le, ieee802154_oqpsk | Bluetooth_BR_EDR |
| Bluetooth_BR_EDR \| Zigbee_802.15.4 | 2 | ieee802154_oqpsk | Bluetooth_BR_EDR |
| Bluetooth_LE \| WiFi_2.4GHz | 1 | bluetooth_le | WiFi_2.4GHz (lists no waveform) |
| Bluetooth_LE \| WiFi_2.4GHz \| Zigbee_802.15.4 | 1 | bluetooth_le, ieee802154_oqpsk | WiFi_2.4GHz |

- **Which verifiers to write first:**
  - Bluetooth BR/EDR has no verifier and is in 32 of the 37 ties, so it should come first.
  - The BLE verifier ran on all 35 ties that include Bluetooth_LE and failed every time.
  - The 802.15.4 verifier ran on 9 and failed every time.
  - WiFi 2.4 GHz is in 2 ties.
- **Synthetic tie sets:** MURS \| Narrowband_VHF_150-174 (3) and FRS_GMRS \| Narrowband_UHF_450-470 (2). In each, a specific record that cannot be labelled alone sits next to the eligible catch-all record that is the best.

**Commits** (branch `phase2c-alternatives`, not pushed)
- 40e095f Stage 1 returns the tie set.
  - `decide_v2` and the band-only `decide` return a `Decision`: the same `(best, matches, why)` tuple as before, plus `.alternatives`.
  - `choose()` keeps the old winner loop, so the winner is unchanged.
  - The tie set is the best eligible record plus every record that blocks it under the old rule, in confidence order, capped by `MAX_ALTERNATIVES = 3`. A tie among more stays unlabelled with the reason "ambiguous among N".
- 9f145e9 Label text, record and ladder.
  - The label is `~A|B`; `Classification` gains `alternatives` and `resolved_by`.
  - SigMF annotations gain `nacw:alternatives` and `nacw:resolved_by`.
  - Report rows gain an `alternatives` column (JSON) and a `resolved_by` column.
  - The tie handling is built into `apply_ladder`; `nacw lookup` and the CLI summaries handle ties.
  - Adds `tests/test_alternatives.py`.
- 3fc586b A waveform that two alternatives both list counts as evidence for both (example: the LMR catch-all and MURS both list P25).
- e9fde65 Scoring:
  - Synthetic status `tie` / `wrong`, and `LADDER_COLUMNS` now pins `alternatives` and `resolved_by`.
  - The stage-1 check skips `entry` only for rows that went from `signal` to a tie, and lists them.
  - The band-only test gains the labelled / tie / none split.
  - The span check runs on every alternative.
  - New tool `tools/evaluate_alternatives_changes.py`.
- ca2dc31 Re-pinned `lut_synth_regions_ladder.csv`, `lut_synthetic_rows_ladder.csv` and `real_regions_ladder.csv`, and added the generated `tests/data/alternatives_changes.md`. The `_f60ea81` and `_corrected` files are untouched.

**Tests** (with `NACW_BACKEND=numpy`)
- Fast set on ca2dc31: 882 passed, 67 skipped, 160 deselected. The 67 skipped are the GPU tests; I set `NACW_TEST_GPU=0` because the GPU is shared.
- `test_lut_synthetic` with `NACW_SYNTH_DIR`: 1 passed (21 min).
- `test_real_captures` with `NACW_SLOW_REAL=1`: 10 passed (26.6 min). This covers all nine captures, including the 100 MSps one, plus the `--data-root` test.
- The rest of the slow set: 149 passed (negative sets, measurement, detection curves, on-air DMR / LTE).
- The "before" runs come from a copy of ba6e17b. They reproduce the phase-2A pinned columns with 0 differences on all 188 synthetic tracks and all 1932 stress tracks.

**Every changed row, by category** (the full list is in `tests/data/alternatives_changes.md`)
- `signal` → tie (CANDIDATE):
  - 5 synthetic: frs_gmrs_00 and _02; murs_151_00, _01 and _02 (track 0 each).
  - 21 stress: n320_ism2g4_2387-2487MHz tracks 6, 13, 27, 34, 63, 71, 81, 106, 112, 118, 122, 139, 153, 172, 178, 190, 211, 232, 239, 253, and n320_ism2g4_2419-2431MHz track 267.
  - 16 sweep.
  - These are exactly the rows where the stage-1 check no longer compares `entry`.
- `signal` → resolved by stage 2: 0. `signal` → resolved by stage 3: 0. `signal` → tie narrowed at VERIFIED: 0.
- Labelled before and unchanged, now recording the tie that was settled: 1 synthetic, 3 stress (tracks 72, 258, 261), 1 sweep.

**Nothing in the tie rule had to be restricted.** These are the judgement calls I made:
- **Ladder order and budget are unchanged.** Alternatives are not moved ahead of other runners-up.
- **Existing ladder rule beats the spec's "exactly one alternative verified" rule in one case.** If a non-alternative's waveform (a runner-up or a fixed channel) verifies with higher confidence, it still settles the entry, as before. I chose this to protect rows that are already labelled. No such row occurred.
- **Shared waveforms:** if two alternatives list the same waveform and it verifies, the tie narrows to both. If it confirms, the first entry wins, as before.
- **Variant of a settled tie:** it takes only the variant the demodulator names. Each alternative's stage-1 variant is kept only in `alternatives`. This keeps labelled rows identical.
- **What an open-tie row holds:**
  - `variant`, `verified` and `contradictions` are empty.
  - `v1_confidence`, `descriptor_factor` and `support` are the first alternative's; none of these three is pinned.
- **Which records the tie set includes:** it is built around the best record at the point where the old loop stopped. It also includes records the old loop never reached, even one that would have replaced that best through the support tie-break. Including them is the conservative choice.
- **Other small changes:**
  - `VERSION` is now "nacw classify 0.4 (…)". It is written into `argus:estimate_source`.
  - The "ambiguous" reason now lists every record in confidence order.

**Not finished**
- **Untested on real data:** narrowing a tie at VERIFIED, and resolving a tie that was previously unlabelled. No data exercised either path, so only the stub-verifier unit tests cover them.
- **Docs not updated:** `docs/PLAN.md` and `README.md` were off-limits. PLAN says the first alternative to verify takes the label; the code narrows to the verified alternatives when two verify.
- **`tests/data/ladder_changes.md` not regenerated:** it stays as phase 2A's record.
- **GPU tests not run** (the GPU is shared).

Files:
- Worktree: /home/sat3737/Documents/NACW-LUT-phase2c-alternatives
- Change list: /home/sat3737/Documents/NACW-LUT-phase2c-alternatives/tests/data/alternatives_changes.md
- Before / after runs: /tmp/claude-1072903897/s/319337503655/scratchpad/p2c/before and /tmp/claude-1072903897/s/319337503655/scratchpad/p2c/after2
- Run script: /tmp/claude-1072903897/s/319337503655/scratchpad/p2c/run_all.sh

Nothing of mine is still running.
