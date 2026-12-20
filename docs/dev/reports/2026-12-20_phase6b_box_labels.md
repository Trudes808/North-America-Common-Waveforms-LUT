## Phase 6B report: in file mode, every detector box now gets its own label and level

Worktree `/home/sat3737/Documents/NACW-LUT-phase6b-box-labels`, branch `phase6b-box-labels`, HEAD **fb11461**. That is 10 commits on top of `main` at 5b4afcd. `main` had not moved when I re-pinned, so `git merge main` was a no-op ("Already up to date"). Nothing is pushed and nothing of mine is still running.

All three engines pass with zero fallbacks. No track row changed: the new box columns are the only re-pinned cells. One part of the brief cannot hold under the codebase's rules (a box holding one CRC-valid BLE packet is verified, not confirmed; see section 7). The GPU-marked fast tests did not run (section 4).

### 1. Box counts before and after

- **Before:** each box takes its track's level.
- **After:** each box's own label, as written to `lut_boxes.csv`.
- **Counts:** confirmed / verified / candidate / unlabelled.
- **How:** how the after-labels were reached.
- **Runs:** batch-numpy, `--attempt-decode`, run dirs in `/tmp/claude-1072903897/s/319337503655/scratchpad/p6b/runs/final/`. The table for the stress captures is also pinned as `tests/data/box_labels_changes.md`.

| capture | boxes | before | after | how (after) |
|---|---|---|---|---|
| FM 88–108 | 1804 | 49/170/18/1567 | same | always-on 232, own 5 |
| Cell 700 DL | 172 | 54/19/0/99 | same | always-on 72, own 1 |
| ISM 900 | 2111 | 0/0/2004/107 | same | always-on 1166, track estimate 838 |
| ADS-B/DME | 888 | 0/0/0/888 | same | – |
| HDTV | 1633 | 0/775/0/858 | same | always-on 775 |
| **Wi-Fi ch36** | 410 | 18/0/0/392 | **24/0/8/378** | own 24, estimate 8 |
| 850 UL narrow | 3325 | 0/4/946/2375 | 0/3/947/2375 | estimate 754, always-on 193, own 3 |
| **2.4 GHz narrow** | 1926 | 385/79/2/1460 | **181/42/312/1391** | identity-linked 142, own 81, estimate 312 |
| **2.4 GHz 100 MSps** | 1969 | 1115/214/271/369 | **519/425/722/303** | identity-linked 379, own 565, estimate 722 |
| **nine stress captures** | 14238 | 1621/1261/3241/8115 | 827/1434/4011/7966 | |

Six sweep looks (`stages_file_sweep.jpg`):

| look | boxes | before | after |
|---|---|---|---|
| FM 85.7–110.3 | 781 | 124/384/0/273 | 127/393/0/261 |
| Wi-Fi ch1 | 1637 | 916/42/65/614 | 273/331/489/544 (own 542, linked 62, estimate 489) |
| Cell 700 | 213 | 118/95/0/0 | same (always-on) |
| LMR UHF 450 | 225 | 57/0/0/168 | 51/6/0/168 |
| Paging 929 | 61 | 16/0/45/0 | same |
| Cell 850 UL | 1024 | 0/43/941/40 | 0/27/957/40 |

**The three captures to watch:**

- **Wi-Fi ch36.**
  - 14 boxes of the 227 burst tracks (tracks stage 1 never named) are now confirmed Wi-Fi OFDM from FCS-passing PPDUs of their own.
  - 378 boxes stay unlabelled. Of those, 362 have no PPDU from any Wi-Fi search within 0.1 ms, 15 are 60–390 kHz slivers at the channel edge, outside the 16.6 MHz occupied band, at a PPDU's time, and 1 lies inside a PPDU band at its time.
  - All 22 PPDUs found in analysed frames lie in boxes. 84 of the 106 PPDUs found are in frames the detector did not analyse.
  - The non-HT search also decodes at most 96 PSDUs per channel (`MAX_PSDUS`).
  - Most of these burst boxes are therefore emissions no search found, not a matter of attribution.
- **The 2.4 GHz captures.**
  - Confirmed boxes fall 385 → 181 and 1115 → 519, because a box confirms only from its own evidence (section 7).
  - In exchange, verified/confirmed boxes now name the waveform actually in them: 142 and 379 lone BR/EDR or LE packets are confirmed through identity linking.
  - 69 and 66 boxes of unlabelled tracks gained a label. Over all runs, 231 boxes of unlabelled tracks did.

### 2. What the regenerated figures show

`docs/figures/stages_file_stress.jpg`, `stages_file_sweep.jpg` and `stages_file_wave2.jpg` (same file names) were made with the new `--box-levels` option; I opened all three.

- Each box is drawn in its own level's colour.
- Each panel has a box tally line above the track tally line.
- The legend counts boxes per label and says how the boxes were labelled.

By panel:

- **2.4 GHz panels:** scattered vermilion (confirmed) BR/EDR and LE hops, green (verified) single-PDU BLE boxes, yellow (candidate) estimate boxes, concentrated in the advertising channel at 2426 MHz.
- **ch36:** red PPDU boxes, plus 8 yellow boxes of the channel-wide track; the slivers stay gray.
- **Unchanged panels:** FM, cell 700, HDTV, ISM 900, paging and cell 850 look as before, because they are always-on or estimate boxes.
- **LMR UHF 450:** six DMR repeater boxes drop to green.
- **Wave-2 set:** the LMR 800 parent boxes stay yellow, because split sub-channel results do not label boxes (section 8). Wi-Fi UNII-2e: 17 boxes confirmed, 45 yellow HE estimates.

Single-panel PNGs are in `/tmp/claude-1072903897/s/319337503655/scratchpad/p6b/figs/{A,B,C}/`. No identities appear in any figure.

### 3. Design (`nacw/pipeline/boxes.py`)

- **The pool.** `ResultPool` keeps every whole-band verifier and demodulator result the ladder ran, before any restriction, de-duplicated by the result's events. `apply_ladder(pool=)` fills it; the live loop and the splitter keep `pool=None`, so they are unchanged.
- **Ownership for one box.** For each box, `attribution.Support` is built for that box alone (padding of 1 row and 1 bin, analysed time). Every pooled result whose events the box owns is restricted with `restrict_verify`/`restrict_demod`, using the whole search's penalty, and laddered.
  - The best result wins: highest level, then the track's own waveform, then a ladder try before a coexisting waveform, then confidence.
  - Other waveforms that reach verified are listed in `also`.
  - Evidence from **any** pooled search counts, not only from the waveforms the box's own track tried.
- **Split events.** An event the detector cut over several boxes (inside no single box, inside their union) is owned by each piece. This affected 10 events on the 100 MSps capture and 4 on FM.
- **Outputs.**
  - `lut_boxes.csv`: one row per box, with track, box, frame, time, frequency, label, level, confidence, waveform, entry, how, own and split events, evidence, also, the track's label and level, and the annotation index.
  - `lut_regions.csv` gains `boxes_confirmed`, `boxes_verified`, `boxes_candidate`, `boxes_detected` and `box_labels`.
  - Each region's SigMF annotation (`annotate(..., region=)`) now carries that box's own `core:label`, `nacw:level`, `nacw:confidence`, `nacw:waveform` and `nacw:entry`, plus `nacw:box` ({how, own_events, evidence, also}).
  - The track's former `nacw:*` fields move into `nacw:track`. The `argus:*` estimate keys stay the track's stage-1 estimate.
  - `lut_summary.json` gains `box_stats`: per capture, the seconds taken and the event coverage.
- **Track rows.** Track labels are exactly what 5F computes: the evaluation tool found 0 differing cells in every pre-6B pinned column.

### 4. Identity-linked bound (BR/EDR and LE data)

**Interface.**
- `Demodulator.identity_linked`, `confirmed_identities(events, search)` and `check_linked(events, search, known, n_known)`.
- `Verifier.bound_linked(events, search, known, n_known)`.
- Defaults are none, so no other waveform changes.

**Which identities count.**
- The known set is every identity confirmed (≥ 24 bits net) by any pooled result in the recording. Its size K, over the whole recording, enters both the bound and the bits.
- A box's event counts only if its identity **stays confirmed after the box's own events are removed** (leave-the-box-out). So a box cannot vouch for itself.
- Inquiry access codes and the advertising AA are never treated as identities.
- The linked figure carries a factor 2 (one bit) for choosing between it and the box's own figure.
- The linked figure does not require the box's channel's whole result to be ok. The guard is the identity confirmed elsewhere: a lone packet's channel never confirms on its own.

**BR/EDR.**
- Per distinct packet: `p_link = p_i · K / 2^24`, where `p_i = 16·V(64,e)/2^40`, with a further 2^-4 for each exact preamble and trailer.
- Stage 2: Poisson bound over the linked packets, with N = windows of the channel's whole search.
- Stage 3: bits = Σ(−log2 p_i + 24 − log2 K) − log2 C(N,k), plus that LAP's payload CRC-16 passes (net, as `lap_bits`).
- Example: an exact packet with K = 17 and N ≈ 2^21 gives about 43 bits (confirmed); a packet with 3 errors gives about 23 bits (verified).

**LE data.**
- A PDU counts when its AA is a known link's and the CRCInit it implies equals that link's (its CRC-24 passes under the known CRCInit).
- Per PDU: K·2^−56 (32-bit AA plus CRC-24). Bits = k(56 − log2 K) − log2 C(N_win,k).
- `n_win` was added to the LE data search dicts; no existing figure changed.

**Limitation.** `le_packets` reads a CRCInit only for AAs seen at least twice on a channel, so a link's PDU whose AA appears once on its channel has no event. On the narrow capture that is 6 PDUs of known links among 42,841 one-off AA readings. I did not build a re-check for them.

**Other waveforms that could use this:**
- Mode S address/parity replies (DF0/4/5/16/20/21): AP = CRC XOR ICAO, so ICAO addresses confirmed by DF11/17 turn each reply into a 24-bit check. These replies are not decoded today.
- UAT, by ICAO address.
- BLE advertising, by AdvA in-process: CRC-24 plus 48 bits.
- 802.15.4, by PAN ID with FCS-16.
- P25 by NAC, DECT by RFPI.
- LTE uplink, by the cell's DM-RS group.
- DMR's colour code is too short (4 bits).

### 5. Boxes without own evidence: the choice and the data

- **Always-on track** (coverage ≥ 0.5): the box takes the track's label and level ("always-on track").
- **Bursty labelled track:** the box takes the track's label **as a candidate estimate** (`~label`, never verified; "track estimate", with the track's stage-1 confidence). `--no-box-estimates` makes these boxes `signal` instead.
- **Why:** where a box of a verified or confirmed bursty track has evidence of its own at verified or above, it carries the track's waveform in 1489 of 1627 boxes (91.5 %) across all the runs; on the three 2.4 GHz captures the figure is 1362 of 1500.
- **Caveat:** boxes without evidence are exactly those where the track's own search found nothing, so their real agreement is probably lower than that. They are therefore never written above candidate.

### 6. Frames the detector did not analyse

Pooled events, verifier events (or demodulator events where there are none), per capture:

| capture | boxed | split | no box | unanalysed |
|---|---|---|---|---|
| 2.4 narrow | 443 | 0 | 4 | 1545 |
| 2.4 100 MSps | 1440 | 10 | 22 | 772 |
| ch36 | 25 | 0 | 0 | 102 |
| HDTV (ATSC) | 14 | 0 | 0 | 68 |

The cellular, FM and uplink captures have no unanalysed events: uplinks search only the track's own time, and window evidence is excluded.

What an energy box over each unanalysed event's own time and frequency span (overlapping events merged) would reach:

- **ch36 Wi-Fi:** 83 confirmed and 1 unlabelled, of 84.
- **Narrow BR/EDR:** 391 confirmed, 55 verified, 6 unlabelled, 1 confirmed as LE data, of 453.
- **Narrow BLE advertising:** 98 confirmed, 85 verified, 762 unlabelled, of 951. These are AA hits without a CRC pass, and they cross-label: 6 BLE advertising events would come out as confirmed BR/EDR.
- **100 MSps BR/EDR:** 242 confirmed and 7 verified of 255.

So such energy boxes would be sound for events that carry a check. They need de-duplication across searches: BLE and beacon events are the same packets; Wi-Fi OFDM, AWDL and NAN events are the same PPDUs. Their frequency span is nominal (1 MHz for a BR/EDR hop, 16.6 MHz for Wi-Fi), and they exist only where some track's ladder searched. I did not build them: `boxes.event_coverage` computes the numbers, and they are reported per capture in `lut_summary.json`.

### 7. Where the brief conflicts with the code

**The whole-search penalty plus the 24-bit rule means a lone packet confirms only through linking.**
- Under the whole-search penalty the brief asks for, a box with one CRC-24 pass gets 24 − log2(tried) < 24 bits, so a box holding one CRC-valid BLE packet is **verified**, not confirmed.
- Even a penalty local to the box (3 alignments) gives 22.4 bits. The brief's example cannot hold under `CONFIRM_MIN_INTEGRITY_BITS = 24` unless the AA is counted as check bits, as I did for the linked LE data and BR/EDR scoring.
- The same applies to single DECT A-fields, ADS-B messages and 802.15.4 frames. On the synthetic set, confirmed boxes fall from 1531 to 87.

**Majority rule: 16 verified or confirmed tracks whose own-evidence boxes mostly carry another waveform.** I report them and did not change the rule:
- 100 MSps tracks 2, 39, 47, 56, 136, 153, 216, 224, 226, 230, 237 and 245. For example, track 224 is BLE 1M confirmed, but 7 of its boxes are BR/EDR and only 2 are BLE.
- Narrow tracks 67 and 95.
- Sweep Wi-Fi ch1 tracks 47 and 53. Track 53 is DSSS confirmed, but its boxes hold 8 BLE, 7 DSSS and 1 BR/EDR.

The cause: box-level linking confirms BR/EDR packets that the track-level ladder only counts as a share.

### 8. Suites (final tree unless noted)

| suite | result |
|---|---|
| real captures, legacy (`NACW_SLOW_REAL=1`, 9 captures + data-root) | 10 passed |
| real captures, batch-numpy | 9 passed, 0 fallbacks |
| real captures, batch-cupy | 9 passed, 0 fallbacks |
| synthetic, legacy / batch-numpy / batch-cupy | 1 / 1 / 1 passed |
| fast suite (NumPy, `NACW_TEST_GPU=0`) | 1504 passed, 95 skipped |
| negative sets (`-m "slow or not slow"`) | 1018 passed, 1 skipped |
| box-level negative sets (`tests/test_box_negative.py`, fast + slow) | 67 passed |
| live tests incl. data replays | 40 passed |

Notes on the runs:
- The real and synthetic suites now also assert the pinned box summary and box columns.
- The CPU suites ran on the commit with the re-pin. Later commits changed tests, the evaluation tool and the figures only.
- **Not run:** the GPU-marked fast tests (`-m gpu`). The GPU was held by the phase-7S worktree the whole time, so I stopped my waiting script.
- New tests: `tests/test_box_labels.py` (16, including the real BR/EDR and LE data hooks on their test frames), `tests/test_box_scene.py` and `tests/test_box_negative.py`.
- `tests/test_box_scene.py` (5 tests) checks that every box takes its own waveform, that a lone BR/EDR packet of a piconet confirmed on another channel is confirmed identity-linked (and only verified without the piconet's channel), that a lone LE data PDU of a known link is confirmed identity-linked, and that a noise box stays `signal`.

### 9. Cost

Box attribution over the nine captures takes 0.45 s in all; 0.25 s of that is the 100 MSps capture. The event-coverage statistics add 0.81 s. Both are pure Python, measured during batch-numpy runs while the machine had a load average of about 20 (my suites and other agents), so the timings are noisy.

### 10. Files

- **New:** `nacw/pipeline/boxes.py`, `tools/evaluate_box_labels.py` (check, before/after counts, re-pin), the three test files above, `tests/data/real_boxes_summary.csv` (78 rows), `tests/data/box_labels_changes.md`.
- **Changed:** `nacw/pipeline/cascade.py` (pool, `add_box_labels`, per-region `annotate`, VERSION 0.6), `nacw/cli.py` (`lut_boxes.csv`, `--no-box-estimates`, summary), `nacw/core/sigmf_io.py` (`write_labels` passes the region), both stage bases (hooks, `CONFIRM_BITS`), the BR/EDR and LE data stage-2/3 files, `tools/plot_spectrograms.py` (`--box-levels`), `tests/_helpers.py` (`BOX_COLUMNS` in `LADDER_COLUMNS`, box summary helpers), `tests/test_real_captures.py`, `tests/test_pipeline_ladder.py`, `tests/test_tools_plot_spectrograms.py`, `docs/PLAN.md` 3.6, and the three figures.
- **Re-pin, its own commit 2f2f574:**
  - In `real_regions_ladder.csv` (1932 rows) and `lut_synth_regions_ladder.csv` (188 rows), all five box columns are appended to every row. Every other cell is unchanged; I checked that each new line starts with the old line's text.
  - Plus the box summary file. The pinned box labels contain record labels only, no identities.

### 11. Choices you might want otherwise

- The track estimate is on by default (91.5 % agreement). `--no-box-estimates` turns it off.
- The whole-search penalty per box follows the brief. A penalty local to the box would be statistically valid, since detector boxes are fixed before decoding, but it is not implemented.
- Evidence from any pooled search labels a box.
- Split events are owned by every piece.
- The linked figure carries a factor of 2.
- In the annotation layout, the box's label sits in `core:label` and the track's row in `nacw:track`.

### 12. Not finished / merge notes

- The cross-channel re-check of one-off LE PDUs is not built (6 PDUs on the narrow capture).
- Sub-channel results from `--split-wide` are not pooled, so the confirmed P25 sub-channels do not label the LMR 800 parent boxes.
- Window-form evidence (LTE PSS, HD Radio, NOAA) never labels a single box; such boxes rely on the always-on rule.
- Energy boxes for events in unanalysed frames: numbers only (section 6).
- **Merge with phase 6G (preview with `git merge-tree`):** it conflicts in `nacw/pipeline/cascade.py` and `tests/data/real_regions_ladder.csv`. Phase 7S merges cleanly.
  - `cascade.py`: in `_stages_cached`, keep 6G's channel key and SNR change together with my `pool`/`role` arguments and the `pool.add` call.
  - `real_regions_ladder.csv`: take 6G's rows, re-run the 100 MSps capture on the merged tree, then run `python -m tools.evaluate_box_labels --runs <run> --write-pinned`. That re-appends the box columns and rewrites that capture's box summary.

**Scratch** (`/tmp/claude-1072903897/s/319337503655/scratchpad/p6b/`):
- `DESIGN.md`
- `runs/final/` (all the runs used for counts and figures)
- `runs/synth_numpy/`
- `suites/` (all suite logs)
- `figs/`
- `run_final.sh`
- `render_ABC.sh`
