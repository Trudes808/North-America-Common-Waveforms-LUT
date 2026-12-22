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

---

## Round 2 (2026-12-20): one packet confirms honestly, the track follows its boxes, Wi-Fi at the boxes' times, pooled sub-channels

Branch `phase6b-box-labels`, merged with `main` 60f76e4 (phases 6G and 7S) before the final re-pin; every number below
is from the merged tree. Runs: legacy stage-1 engine (the engine the baselines are pinned with), NumPy,
`--attempt-decode --no-write`, run dirs `/tmp/claude-1072903897/s/319337503655/scratchpad/p6b2/runs_m/`.

### R2.1 Boxes and tracks confirmed, before and after

Confirmed / verified. Before = main 60f76e4 (round 1 plus 6G's fixes; for the sweep looks 6G's own run of that state);
after = this round. The last column counts the tracks and boxes that moved from verified to confirmed.

| capture | tracks before | tracks after | boxes before | boxes after | verified -> confirmed (tracks / boxes) |
|---|---|---|---|---|---|
| 2.4 GHz 100 MSps | 56 / 34 | 131 / 11 | 598 / 417 | 947 / 68 | 34 / 349 |
| 2.4 GHz narrow | 11 / 9 | 78 / 2 | 181 / 42 | 345 / 20 | 8 / 22 (+123 boxes candidate -> confirmed) |
| Wi-Fi ch36 | 1 / 0 | 13 / 0 | 24 / 0 | 24 / 0 | 0 / 0 |
| FM, cell 700, HDTV, 850 UL, ISM 900, ADS-B | unchanged | | unchanged | | 0 / 0 |
| sweep Wi-Fi ch1 | 9 / 9 | 30 / 2 | 313 / 325 | 620 / 18 | 9 / 307 |
| sweep FM | 3 / 8 | 4 / 8 | 127 / 393 | 127 / 393 | 0 / 0 |
| sweep LMR UHF 450 | 2 / 0 | 2 / 0 | 51 / 6 | 57 / 0 | 0 / 6 (DMR) |
| sweep cell 700, paging, cell 850 UL | unchanged | | unchanged | | |
| LMR 800 (split; before = round 1) | 0 / 0 | 0 / 0 | 0 / 0 | 47 / 0 | parent boxes from pooled P25 sub-channels |
| Wi-Fi UNII-2e (before = round 1) | 2 / 0 | 6 / 0 | 17 / 2 | 17 / 2 | 0 / 0 |

No track and no box lost a level. Other track moves: 100 MSps detected -> confirmed 23, candidate -> confirmed 18,
detected -> verified 9, candidate -> verified 2; narrow detected -> confirmed 59, detected -> verified 1; ch36 detected
-> confirmed 12 (tracks labelled from their boxes, R2.4). Unlabelled boxes: narrow 1391 -> 991, 100 MSps 206 after,
ch36 378 -> 364, sweep Wi-Fi ch1 535 -> 433, LMR 800 189 -> 142; most of the drop is the evidence-less boxes of tracks
now labelled from their boxes, which take that label as an estimate.

**Figures** (`docs/figures/stages_file_{stress,sweep,wave2}.jpg`, `--box-levels`, opened): the 2.4 GHz panels turn
mostly vermilion (single BLE advertising PDUs and BR/EDR / LE packets now confirmed), the advertising channel at 2426 MHz
is red instead of green / yellow, and the yellow estimate boxes now carry the label their own track's boxes chose;
ch36 shows the same 24 red PPDU boxes, 22 yellow estimates of the 13 tracks now labelled from their boxes, the gray
slivers unchanged; the LMR UHF 450 DMR repeater turns red; the LMR 800 parent boxes at 851-854 MHz turn red (P25 from
the pooled sub-channels); the other panels are as in round 1.

### R2.2 The joint bound (`nacw/stage3_demod/base.py`: `joint_term`, `joint_from`, `Demodulator.joint_form`)

A check that passed on a packet the verifier located is one joint event with that packet's sync. Under the null a
window of the verifier's search passes the sync test with p_i (the verifier's own per-window term of that packet) and a
c_i-bit check at one of m_i hypotheses tried at that position, so k such packets among the N windows of the search:

    P <= C(N, k) prod_i p_i m_i 2^-c_i,     joint bits = sum_i (c_i - log2 m_i - log2 p_i) - log2 C(N, k).

The window penalty replaces the tries penalty; the sync term is counted once (the ladder takes the better of the
verifier's bound and the demodulator's bits and never adds them); a packet whose check did not pass contributes
nothing, so a sync alone still confirms nothing. Several checks on one packet (POCSAG / FLEX words, DMR / P25 checks)
carry the sync term once and C(N, k) counts packets (`nacw/core/joint_packets.py`, `nacw/core/lmr_joint.py`). The
identity-linked BR/EDR and LE data figures now go through the same `joint_from` (a known LAP / AA is the check), with the
same values as round 1. `CONFIRM_MIN_INTEGRITY_BITS` and `VERIFY_MAX_LOG10_PFA` are unchanged.

What one packet is worth (N typical of the test case unless stated):

| waveform | sync term (-log2 p) | check c, m | one packet before -> after | converted |
|---|---|---|---|---|
| BLE advertising, beacons | preamble + AA 8E89BED6, <= 2 errors, 2 patterns: 29.3 | CRC-24, m = 3 bit phases | 24 - log2 tried (13-20) -> 51.7 - log2 N (37.2 at N = 24320) | yes |
| 802.15.4 O-QPSK | preamble + SFD, 319 chips <= 80 errors, 2 polarities: 62.5 | FCS-16, m = 1 | 12.4 -> 60.6 (about 55.6 per second of record) | yes |
| Mode S / ADS-B | preamble + accepted PPM block (verifier's LOG10_Q): 34.0 | CRC-24 (17 corrected / DF11), m = 1 | DF17 19.1 -> 52.6 (N = 43); 43.7 at N = 20000 | yes (ok rule kept: a DF17/18 or two DF11) |
| UAT 978 | 36-bit sync <= 3 errors, 4 patterns: 21.1 | Reed-Solomon decode bits, m = 3-9 | Long 109.2 -> 117.0; Basic after 6 corrections < 24 -> 34.8 | yes |
| Itron ERT | SCM 21-bit / SCM+ 24-bit sync + id, <= 2 errors: 12.1 / 14.8 | BCH-16 m = 1 / CRC-16 m = 2 | SCM+ 12.0 -> 18.9, SCM 12.5 -> 17.6 (two packets 35.6) | yes (weak below two kept) |
| POCSAG | sync codeword per batch: 23.0 (anchor, <= 2 err), 19.6 (later batch) | BCH(31,21)+parity 11 per word, m = C(n, j) | full batch 176 -> 182.8; 3 words + sync 19.0 -> 30.7 | yes |
| FLEX | Sync 1, 64 bits <= 6 errors, 10 patterns: 34.4 | FIW / BIW 15, other words 11, m = C(n, j) | FIW alone 11.8 -> 33.0 (one FIW now confirms) | yes |
| DMR | 48-bit sync <= 5 errors, 9 patterns: 24.0 | TACT 3, slot type 1.6-12, CRC-CCITT 16, RS 12.4-24, m = 1 | CSBK burst 18.5 -> 40.6; idle burst 5.9 unchanged | yes, sync term only on bursts whose own checks reach 24 bits (below) |
| P25 phase 1 | frame sync <= 4 of 48: 26-29 (9.3 for 2-level FSK) | NID 21.7-48, TSBK / PDU CRC-16, RS words, m = 1 | clean NID 45.2 -> 60.5; NID + TSBK 55.8 -> 76.4 | yes |
| DECT | S-field sync 16 bits <= 2 errors, 2 patterns: 7.9 | R-CRC 16, m = 2 | would fall 13.4 -> 10.7 (sync term < log2 N) | no (worse) |
| EAS SAME | preamble + ZCZC / NNNN: 40.0 | message rule (grammar + repetition), not a CRC | one message already 766.5 | no (cannot help; best-message figure, an EOM has no check) |
| Wi-Fi formats | L-SIG / format bits are two separate bound terms, not one per-packet term | FCS-32 | unchanged | no (not converted this round; one FCS-32 already confirms where tried < 256) |
| BR/EDR, LE data (identity-linked) | hit term / AA vs K known: as round 1 | LAP 24 - log2 K / CRC-24 | unchanged values, now through joint_from | linked only |

DMR: a slot type corrected three times passes about a third of random words, so a genuine sync around random payload
reached 79.5 bits with the sync term on every burst (`tests/test_wf_dmr.py::test_sync_only_bursts_verify_but_never_confirm`
holds random payloads); the sync term is therefore given only to bursts whose own checks reach 24 bits (in practice a
slot type plus a CRC or RS block); random-payload records then peak at 2.7 bits.

**Negative sets at the box level** (`tests/test_box_negative.py`, every joint or identity-linked waveform, noise and
every other waveform's frames, every event in a box of its own, figures computed without the whole-result guard):
396 passed (12 waveforms, about 59 cases each, 6 500 to 33 500 boxes per waveform). The largest box bits seen on any
negative case: 0.0 (24 bits of margin); the smallest box log10 Pfa: -0.79 (POCSAG, noise seed 903: one lone sync
anchor, no codeword), 3.2 decades from -4. These margins are wide because no negative case put a passed check in any
box: the sets show the checks do not pass on foreign frames, not how close a structured sync comes. BLE against BR/EDR
frames at 1 Msym/s placed no BLE access-address hit at all. Structured stress beyond the sets: DMR / P25 genuine syncs
around random payloads (above: 2.7 bits after the DMR rule; 320 P25 frame syncs with random dibits, no NID passed).
Known gap: the Inmarsat Std-C unique word contains the ADS-B / UAT sync pattern; Inmarsat is not in the negative set (UAT
still needs Reed-Solomon to decode, so only heavily corrected frames could be lifted).

### R2.3 Wi-Fi at the boxes' own times

In file mode the cascade hands every stage the capture's detector boxes (`Emission.meta["boxes"]`); the Wi-Fi OFDM
verifiers put the boxes on their channel into the handoff (`ofdm_verify.box_spans`) and the non-HT / HT / VHT / HE /
EHT / AWDL / NAN demodulators decode every PSDU inside them, the cap (96, or 64 for AWDL / NAN) applying to the others
(`ofdm_demod.pick_in_spans`). The live loop passes no boxes: unchanged. The result is cached per channel as before (the
boxes are the capture's, not a track's), which is what reaches the burst tracks stage 1 never laddered.

Boxes holding a located PPDU (a Wi-Fi verifier event: L-SIG and its format checks) / boxes holding a passed FCS:

| capture | spans off (before) | spans on (after) |
|---|---|---|
| ch36, non-HT OFDM | 24 / 24 | 24 / 24 |
| 100 MSps, non-HT OFDM | 101 / 57 | 101 / 70 |
| 100 MSps, NAN | 30 / 28 | 30 / 29 |
| 100 MSps, AWDL; DSSS | 38 / 26; 53 / 14 | unchanged |
| 2.4 GHz narrow | no Wi-Fi OFDM search: 12.5 MSps cannot hold a 20 MHz channel | |

Boxes labelled Wi-Fi on the 100 MSps capture: 78 confirmed / 37 verified -> 79 / 37 (both runs on the merged tree). On ch36 the cap was not the limit:
every PPDU the non-HT search located in an analysed frame was already decoded and lies in a box. What the boxes hold
that no search placed an event in (level = mean power in the box over the 20th-percentile floor of its bins, the
waterfall's FFT; 10th / 50th / 90th percentiles):

| capture | boxes with no event | level dB | duration us | bandwidth kHz | boxes labelled from events: level dB, bandwidth kHz |
|---|---|---|---|---|---|
| ch36 | 386 | 6.6 / 8.3 / 13.3 | 51 / 154 / 691 | 59 / 117 / 410 | 10.9 / 14.9 / 35.6; median 4375 |
| 2.4 GHz 100 MSps | 776 | 6.8 / 12.1 / 22.1 | 102 / 256 / 563 | 391 / 1074 / 2539 | 14.5 / 21.9 / 33.3; median 1465 |
| 2.4 GHz narrow | 1426 | 7.7 / 11.0 / 18.9 | 82 / 246 / 655 | 49 / 98 / 1032 | 14.5 / 24.5 / 38.0; median 1233 |

On ch36 the empty boxes are narrow slivers (median 117 kHz of a 20 MHz channel) a few dB over the floor: fragments of
the detector's mask, not whole PPDUs; 15 of them sit at a located PPDU's time outside its 16.6 MHz occupied band (the
channel edges).

### R2.4 The track label follows its boxes

For a track that is not always-on, the label is now the waveform most of its own-evidence boxes carry (boxes labelled
from their own events or identity-linked, at verified or above; ties: the better level, then the ladder's waveform), at
the best level those boxes reach; the ladder's waveform never loses a level to its own boxes. The other waveforms its
boxes carry are listed in the new `box_minority` column, and `label_source` says `boxes` when the box rule changed the
row (`cascade.follow_boxes`, `boxes.from_boxes`). The track's evidence-less boxes take the new label as an estimate.
Always-on tracks keep the ladder's label. The rows that changed, by category, are listed one by one in
`tests/data/box_rows_changes.md` (real) and `tests/data/box_rows_changes_synth.md`:

| capture | other waveform from its boxes | higher level from its boxes | was unlabelled or candidate | joint form / Wi-Fi: bits and texts | box columns only |
|---|---|---|---|---|---|
| 2.4 GHz 100 MSps | 11 | 28 | 52 | 6 | 14 |
| 2.4 GHz narrow | 2 | 7 | 60 | 2 | 3 |
| Wi-Fi ch36 | 0 | 0 | 12 | 1 | 0 |
| other six | 0 | 0 | 0 | 0 | 0 |
| **real, all (198 rows)** | **13** | **35** | **124** | **9** | **17** |
| synthetic (188 tracks) | 0 | 0 | 0 | 12 (BLE, 802.15.4, Mode S, ERT, POCSAG) | 0 |

The 13 waveform changes include round 1's list: 100 MSps tracks 39, 47, 56, 216, 224, 230, 237, 245 (LE -> BR/EDR,
their BR/EDR boxes confirmed through the piconet's LAP), 153 (a BR/EDR|LE tie -> LE 2M), narrow 67 (LE 2M -> BR/EDR)
and 95 (BR/EDR -> LE 2M); every row is in `tests/data/box_rows_changes.md`. The rest of round 1's 16: 100 MSps tracks 2, 136, 226 keep BR/EDR and rise to confirmed
(their BR/EDR boxes confirm through the LAP); on the sweep look (not pinned) Wi-Fi ch1 track 47 keeps LE 2M, now
confirmed, and track 53 changes from Wi-Fi DSSS confirmed to BLE 1M confirmed (8 BLE advertising boxes, now confirmed by
the joint form, against 7 DSSS boxes; `box_minority` = wifi_80211b_dsss:7;bluetooth_classic:1). The "higher level" rows are BR/EDR tracks
verified at track level whose packets are confirmed one by one through their LAP. The 126 newly labelled tracks are burst
tracks stage 1 named nothing for (or only a candidate) whose boxes hold a confirmed packet: 22 LE 2M, 17 BR/EDR EDR, 12
LE 1M, 8 BR/EDR BR on the narrow capture; 12 Wi-Fi OFDM on ch36.

### R2.5 Split sub-channels

`split_capture(pool=)` adds every sub-channel's results to the capture's pool and `cascade.relabel_boxes` labels the
boxes again after the split: on LMR 800, 47 parent boxes are confirmed P25 (26 voice, 21 control channel) from the
sub-channels' events, where round 1 left them gray. The parent tracks are always-on, so their labels stay the ladder's.

### R2.6 The merge with main (6G, 7S)

- `cascade._stages_cached` (the conflict previewed in round 1): 6G's keys (`all_channels` waveforms by every channel of
  the box), 6G's file mode without the stage-1 SNR gate, and this round's `meta["boxes"]` together.
- `subchannels.split_capture`: 6G's shared `dec_cache` and this round's `pool`.
- 6G's `merge_channels` / `merge_search`: the joint form's `windows` is a size, so a merged result's window count is the
  sum over the channels searched (as for every other size); none of the joint-form waveforms is `all_channels` today.
- 6G's caveat on a merged demodulator result (payload and encryption of its first channel): `Demodulator.merge_channels`
  now lists each channel's own payload state in `fields["channels"]`, and a box, a track's restricted result
  (`attribution.restrict_demod`) and a track that owns the whole merged result (`apply_ladder`) take the payload and
  encryption of the channel that holds most of their own checks (`attribution.own_channel_payload`). On the nine
  captures the payload column changed only on BR/EDR rows that became confirmed; the encryption text of two Wi-Fi rows
  (100 MSps tracks 90 and 157, 157 being 6G's box over two channels) now counts more MPDUs, from the Wi-Fi box spans
  and / or this fix: I did not run them apart.
- 7S's memos (LTE results, uplink cuts) key results that do not read the box list or the joint figures; the Wi-Fi
  results the box list changes are cached per channel inside one capture only, and the list is the capture's.
- Baselines: main's files taken, then re-pinned from runs of the merged tree (`tools/evaluate_box_rows.py`, zero rows
  outside the categories, zero SDW cells different); the synthetic baseline of the pre-merge re-pin is reproduced
  exactly by the merged tree.
- No signature of `identity_linked`, `confirmed_identities`, `check_linked` or `bound_linked` changed (the live-speed
  package may call them as they are); `Demodulator.joint_form`, `joint_term` and `joint_from` are new.

### R2.7 Suites (merged tree)

All on the merged tree, NumPy, `NACW_TEST_GPU=0` unless stated.

| suite | result |
|---|---|
| real captures, legacy (`NACW_SLOW_REAL=1`, 9 captures + data-root; box summary and box columns pinned) | 10 passed |
| real captures, batch-numpy | 9 passed, 0 fallbacks |
| real captures, batch-cupy | not run on the merged tree: the GPU was held by the phase-7S worktree's test run for the whole 50 minutes I waited (before the merge, 7 of 9 had passed when I stopped it for the merge) |
| synthetic (188), legacy / batch-numpy | 1 / 1 passed |
| synthetic, batch-cupy | not run (GPU held, as above) |
| fast suite | 1609 passed, 101 skipped |
| GPU-marked fast tests (`-m gpu`) | not run: the GPU was never free when I could run them, in either round |
| negative sets (`-m "slow or not slow"`) | 1018 passed, 1 skipped |
| box-level negative sets (12 waveforms, 707 cases, 151 126 boxes) | 396 passed; largest box bits 0.0, smallest box log10 Pfa -0.79 (POCSAG, noise seed 903) |
| live tests incl. the data replays | 44 passed |
| waveform stage tests and the joint tests (`test_wf_*` of the converted waveforms, `test_joint_g1/2/3`, `test_own_evidence`) | in the fast suite; before the merge 311 passed, 1 skipped |


### R2.8 Cost

Box labelling (including identity linking and the track-from-boxes step) over the nine captures: 0.83 s in all, 0.44 s
of it on the 100 MSps capture; the event-coverage statistics 1.61 s (CPU, legacy runs under a load average of 10-56 from
my suites and the other packages: noisy). The Wi-Fi box spans decode more PSDUs: on the 100 MSps capture 13 more boxes
hold a passed FCS; I did not time the two runs apart on a quiet machine.

### R2.9 Files (this round)

- Base and helpers: `nacw/stage3_demod/base.py` (joint form; `merge_channels` lists each channel's payload state),
  `nacw/core/joint_packets.py` (POCSAG, FLEX), `nacw/core/lmr_joint.py` (DMR, P25), `nacw/core/ble/adv_phy.py`
  (`pdu_events`, `windows` in the handoff), `nacw/core/wifi/ofdm_verify.py` (`box_spans`), `nacw/core/wifi/ofdm_demod.py`
  (`in_spans`, `pick_in_spans`).
- Waveforms: stage-3 of bluetooth_le, ble_beacons_trackers, ieee802154_oqpsk, itron_ert, uat_978, mode_s_adsb_1090,
  pocsag, flex, dmr, p25_phase1 (joint form), dect and eas_same_afsk (docstrings: why not), bluetooth_classic and
  bluetooth_le_data (identity-linked figures through `joint_from`), the seven Wi-Fi OFDM demodulators (box spans); stage-2
  of ieee802154_oqpsk, itron_ert, uat_978, pocsag, flex, p25_phase1 (`windows` and sync terms in the handoff; verifier
  figures unchanged).
- Pipeline: `nacw/pipeline/boxes.py` (`from_boxes`, `minority_text`, `retarget_estimates`, `box_event_counts`, box
  bits / payload), `cascade.py` (`follow_boxes`, `relabel_boxes`, `capture_boxes`, `boxes=` through the ladder, the own
  channel's payload), `attribution.py` (`own_channel_payload`), `subchannels.py` (`pool=`), `nacw/cli.py`.
- Tools: `tools/evaluate_box_rows.py` (changed rows by category, re-pin).
- Tests: `tests/test_joint_g1.py`, `test_joint_g2.py`, `test_joint_g3.py`, `test_wifi_box_spans.py`, `test_box_negative.py`
  (every joint or linked waveform), `test_box_labels.py` (+3), `tests/_helpers.py` (`box_minority`, `label_source` in
  `BOX_COLUMNS`), `test_pipeline_ladder.py`; the stage tests of 802.15.4, UAT, Mode S, POCSAG, FLEX and P25 assert the
  joint figures (they pinned the old ones).
- Data: `tests/data/real_regions_ladder.csv`, `real_boxes_summary.csv`, `lut_synth_regions_ladder.csv`,
  `decode_ladder.json` (24 of 48 cases: integrity bits only), `box_rows_changes.md`, `box_rows_changes_synth.md`.
- Docs: `docs/PLAN.md` (sections 0 and 3.6), the three figures, this section.

Who wrote what: three opus sub-agents converted 802.15.4 / ERT / DECT / UAT, Mode S / POCSAG / FLEX / SAME, and DMR /
P25 to the joint form from a written brief; I wrote the base, BLE, the box pipeline, Wi-Fi and split pooling, reviewed
their changes and their stage-test patches, and re-ran their tests and every suite.

### R2.10 Choices you might want otherwise

- **The track follows its boxes by count of boxes**, not by airtime or bandwidth. Sweep Wi-Fi ch1 track 53, a Wi-Fi DSSS
  channel track of 172 boxes, is now labelled BLE 1M confirmed because 8 of its own-evidence boxes are BLE advertising
  packets against 7 DSSS PPDUs (`box_minority` = wifi_80211b_dsss:7;bluetooth_classic:1). Weighting by the boxes' time x
  bandwidth would keep it Wi-Fi.
- **A burst track is labelled from a single confirmed box** (124 tracks that were unlabelled or candidate): sound for the
  box, but it labels the whole track from one of its boxes; the other boxes get that label as an estimate.
- **DMR's sync term only on bursts whose checks reach 24 bits** (derived from the random-payload test, not from a bound):
  a lone CSBK burst confirms, an idle or voice burst counts as before.
- **ERT stays weak below two packets** although one packet now reaches 17-19 bits; DECT and SAME are not converted.
- **Wi-Fi is not in the joint form**: its bound is two terms (L-SIG / format bits, SERVICE bits) over different counts, not
  one per-packet term; one FCS-32 already confirms where fewer than 256 PSDUs were tried, which the box spans can push past
  on a busy channel.
- **The Wi-Fi box spans use the capture's boxes on the channel, not the track's own spans**: the burst tracks stage 1
  never named never run Wi-Fi themselves, and a per-channel result stays cacheable.

### R2.11 Not finished, and what went wrong

- The negative sets do not stress the joint bound: no noise or foreign case put a passed check in any box, so the
  measured margins are the full 24 bits; the structured-neighbour evidence is the DMR / P25 random-payload tests and the
  argument that the sync term is the verifier's own per-window term on disjoint bits. Inmarsat Std-C (whose unique word
  contains the UAT / ADS-B sync) is not in the negative set.
- The cross-channel re-check of one-off LE PDUs and energy boxes for events in unanalysed frames: not in this round, as
  agreed.
- On ch36 the Wi-Fi spans changed nothing: 362 of the gray boxes hold no PPDU the non-HT search can locate (narrow
  slivers a few dB over the floor, R2.3). What they are is still open.
- Incident: the DMR / P25 sub-agent ran a copy of `tests/test_wf_p25_phase1.py` from scratch, outside `tests/`, so the
  conftest that skips GPU tests was not loaded and `test_numpy_and_cupy_find_the_same_frames` ran once on the GPU (one
  0.5 s P25 case, a few seconds, memory pools freed). Nothing else of this round used the GPU outside the GPU suites below.
- The pre-merge suites of this round (fast 1570 passed / 95 skipped, live 40, real legacy 10, real batch-numpy 9,
  synthetic legacy and batch-numpy passed, real batch-cupy 7 of 9 passed when I stopped it) were superseded by the merge.

## Round 3 (2026-12-21): a floor on each packet's own check; a box is labelled only by what explains its band

Branch `phase6b-box-labels`, merged with `main` 2581269 (phase 7S round 2) and then ed2c20c (plan only) before the final
runs. Every number below comes from the final tree (3059daa plus the re-pin):
- runs: legacy stage-1 engine, NumPy, `--attempt-decode --no-write`, in `/tmp/claude-1072903897/s/319337503655/scratchpad/p6b3/runs_final/`;
- round 2: its own final runs (`.../p6b2/runs_m/`), the ones round 2's re-pin was made from.

The session was cut twice this round. Each time I re-ran the runs from scratch on the committed tree, and the decode
ladder was regenerated from the committed tree, not taken from the working tree.

### R3.1 Tracks and boxes confirmed, round 2 -> round 3

Counts are confirmed / verified per look. "contains" counts the boxes labelled by nothing that hold verified or
confirmed contents (R3.3).

| look | tracks confirmed r2 -> r3 | tracks verified r2 -> r3 | boxes confirmed r2 -> r3 | boxes verified r2 -> r3 | boxes "contains" r3 | boxes |
|---|---|---|---|---|---|---|
| 2.4 GHz 100 MSps | 131 -> 121 | 11 -> 13 | 947 -> 900 | 68 -> 74 | 35 | 1969 |
| 2.4 GHz narrow | 78 -> 77 | 2 -> 2 | 345 -> 343 | 20 -> 20 | 1 | 1926 |
| Wi-Fi ch36 | 13 -> 13 | 0 | 24 -> 24 | 0 | 0 | 410 |
| cell 850 UL narrow | 0 | 2 -> 2 | 0 | 3 -> 2 | 1 | 3325 |
| FM, cell 700, HDTV, ISM 900, ADS-B | unchanged | unchanged | unchanged | unchanged | 0 | |
| sweep Wi-Fi ch1 | 30 -> 28 | 2 -> 2 | 620 -> 548 | 18 -> 20 | 70 | 1637 |
| sweep FM | 4 -> 3 | 8 -> 9 | 127 -> 124 | 393 -> 386 | 10 | 781 |
| sweep cell 850 UL | 0 | 17 -> 17 | 0 | 27 -> 26 | 0 | 1024 |
| sweep LMR UHF 450, paging, cell 700 (both) | unchanged | unchanged | unchanged | unchanged | 0 | |
| LMR 800 (split) | 13 -> 13 | 0 | 47 -> 0 | 0 | 47 | 1068 |
| X410 VHF (split) | 1 -> 1 | 11 -> 11 | 1 -> 0 | 61 -> 54 | 8 | 1552 |
| ATSC, NR 2500, Wi-Fi UNII-2e | unchanged | unchanged | unchanged | unchanged | 0 | |
| **all 20 real looks** | **288 -> 274** | **66 -> 69** | **2517 -> 2345** | **1651 -> 1643** | **172** | 21281 |

Almost all of the effect comes from item 2:
- Boxes confirmed fall by 172, the same number as the boxes that now read `contains`. Packets narrower than 0.3 of their
  box no longer label it.
- The tracks that lose "confirmed" are the burst tracks round 2 labelled from such boxes.
- Boxes by how, round 2 -> round 3: own events 1626 -> 1497, identity-linked 686 -> 628, track estimate 4273 -> 4184,
  always-on 4410 -> 4417, none 10286 -> 10383, contains 0 -> 172.
- Tracks labelled from their boxes: 202 -> 188.

The floor (item 1) changes no level on any real look. Two numbers move:
- The LMR 800 DMR repeater sub-channel rises 171.6 -> 179.9 bits: bursts between 16 and 24 bits of checks now carry
  their sync.
- On the synthetic decode ladder, ERT and Mode S lose bits (R3.2).

The floor lowers no figure on any real look: no real track or box rested on a packet below the floor.

On the nine pinned captures, 187 rows change (`tests/data/box_rows_changes_round3.md`; zero rows outside the
categories, zero SDW cells different):
- 153 keep their label and level, with only the area share in `verified_by` (one also loses 0.8 bits);
- 14 change box columns only, mostly the new `box_contains`;
- 7 change the label or level their boxes give them;
- 12 no longer take their label from their boxes;
- 1 changes variant (100 MSps track 179, Wi-Fi OFDM -> Wi-Fi DSSS by area, R3.3).

Every row also gains the two new columns `label_share` and `box_contains`.

The synthetic set (188 tracks, `box_rows_changes_synth_round3.md`): no label and no level changes. Three rows lose bits
to the floor and the Mode S fix: ERT 102.6 -> 79.5 (SCM+ packets below the floor), and two Mode S rows 1991.4 -> 1982.0
and 3710.5 -> 3699.1 (non-accepted messages counted net of the messages tried). Three boxes change level, all on the
same ERT recording: verified -> candidate estimate. Each holds one SCM+ packet that now counts 12.0 bits alone instead of
18.9 with its sync (its CRC-16 under two hypotheses, 15 bits, is below the floor).

### R3.2 A floor on the check (`JOINT_MIN_CHECK_BITS = 16`, `nacw/stage3_demod/base.py`)

The joint form has two nulls, and its notes in `base.py` ("Two nulls, and the floor") now say so next to the bound:
noise or a foreign signal (random bits at the sync AND in the packet: what the bound covers), and a transmitter that
sends its genuine sync around content that is not a valid packet (the sync passes every time; only the checks are
evidence). Against the second null a check that random content passes with probability 2^-c lets one packet confirm
with probability about 2^-c. So a packet's sync term is credited only when that packet's own checks, net of their
alignments (`c - log2 m`, all its checks summed before the floor is applied), reach 16 bits; a weaker packet counts its
checks alone, net of log2 C(checks tried, passed), as before round 2 (`joint_from`, `joint_packets`,
`lmr_joint.packet_joint_bits`). 16 bits bounds the second null at 2^-16 per located packet.

DMR's stricter rule (24) is replaced by the general floor. At 16 a random-content DMR burst is credited with
probability 2^-18.1 (repeater) / 2^-18.5 (subscriber, direct mode). That was measured over all 2^20 slot-type words, the
exact TACT, and 1M random BPTC blocks through the demodulator's own decoders. At 24 it is 2^-26.3. 2^-18.1 is inside the
2^-16 budget, so 24 is not kept. The cost: a credited burst is worth at least 16 + 23.95 - log2 N. In recordings up to
about 1.3 s, one random-content burst that clears the floor therefore makes a confirmed box. A repeater sending genuine
syncs around garbage nonstop (33 bursts/s) would give one false confirmed box about every 2.4 h at 16, every 29 days at
24.

Found while doing this: Mode S called `joint_from` without the messages tried. A lone non-accepted message (below the
floor) therefore counted with no penalty and reached 24.0 bits. It now counts net of the messages tried (19.1). The
identity-linked BR/EDR and LE data checks now pass the windows as the tries, so a packet below the floor counts net of
the windows searched (BR/EDR past 256 known LAPs; never in these captures). No hook signature changed.

**Genuine sync, random payload.** These cover every joint-form waveform. Each frame carries the standard's genuine sync,
access code or preamble, a valid length field where there is one, a random payload and a random check, at 20 dB. Each
record is checked on the whole result and on a box around every demodulator and verifier event, computed without the
whole-result guard. Tests: `tests/test_joint_payload_{ble,g1,g2,g3}.py` with `-m "slow or not slow"`, 151 passed on the final tree.

| waveform | records (seeds) | located / tried | checks passed | packets credited | largest box bits | largest whole bits | smallest box log10 Pfa |
|---|---|---|---|---|---|---|---|
| BLE advertising (`bluetooth_le`) | 28 | not recorded | 0 | 0 | 0.0 | 0.0 | - |
| BLE beacons | 28 | not recorded | 0 | 0 | 0.0 | 0.0 | - |
| 802.15.4 O-QPSK | 43 | 550 / 550 | 0 | 0 | 0.0 | 0.0 | -27.2 (verified: genuine SHR) |
| Itron ERT | 43 | 358 / 521 | 0 | 0 | 0.0 | 0.0 | -2.7 |
| UAT 978 | 43 | 294 / 1437 | 0 | 0 | 0.0 | 0.0 | -10.2 |
| Mode S / ADS-B | 33 | about 950 messages tried | 0 | 0 | 0.0 | 0.0 | - |
| POCSAG | 33 | about 2600 codewords tried | 0 | 0 | 0.0 | 0.0 | - |
| FLEX | 33 | about 700 words tried | 0 | 0 | 0.0 | 0.0 | - |
| DMR (repeater, subscriber, direct mode) | 28 | 304 bursts | 124 | 0 | 7.0 | 7.1 (106.1 without the floor) | 0.0 |
| P25 phase 1 (control, voice) | 28 | 169 frames | 0 | 0 | 0.0 | 0.0 | -3.95 |

No box and no track was confirmed, and no packet's sync term was credited. DMR is the only waveform whose short checks
pass on random content: a slot type with 3 corrections passes about a third of random words, and so does the TACT.
Without the floor its records reach 106.1 bits; with it, 7.1. The DMR / P25 sub-agent also ran more records:
- DMR, 600 records: 6629 bursts, 2770 checks passed, none credited, largest 10.4 bits. 431 of the 600 would reach 24
  bits without a floor.
- P25, 300 records: 1944 frames, no NID passed. Random content passes a NID with a defined DUID at 2^-22.9 per frame.

Valid checks planted below the floor:
- A POCSAG frame with 2 valid codewords among random ones is VERIFIED at 11.9 bits (round 2: 19.8-21.0).
- A FLEX frame whose only valid word is its FIW is VERIFIED at 10.0-11.8 bits. Round 2 would have confirmed it at
  30.9-33.1.

Some verifier boxes reach log10 Pfa below -4 (802.15.4, UAT). These are genuine syncs, which verify a box by design;
none of them confirms.

**What one packet is worth, with the floor** (N typical of the test case unless stated):

| waveform | the packet's check, net (c - log2 m) | against 16 | one packet, round 2 -> round 3 |
|---|---|---|---|
| BLE advertising, beacons | CRC-24 at 3 bit phases: 22.4 | above | 37.2 at N = 24320, unchanged |
| 802.15.4 | FCS-16: 16.0 | on the floor (credited) | 60.6, unchanged |
| Mode S / ADS-B | CRC-24 of an accepted DF17/18 or DF11 (17 after correction) | above | DF17 52.6, corrected DF17 / DF11 45.6, unchanged; a non-accepted message 18.6 -> 19.1 (the fix above) |
| UAT 978 | Reed-Solomon decode, >= 34.8 | above | Long 117.0, corrected Basic 34.8, unchanged |
| Itron ERT SCM | BCH-16, m = 1: 16.0 | on the floor | 17.6, unchanged |
| Itron ERT SCM+ | CRC-16 under 2 hypotheses: 15.0 | below | 18.9 -> 12.0; two packets 38.9 -> 25.1 (still confirms) |
| POCSAG | 11 per codeword, - log2 C(n, j) | 1 or 2 words below; 3 above | 1 word 13.8 -> 7.0, 2 words 21.9 -> 15.1; 3 words 30.7 and a full batch 182.8 unchanged |
| FLEX | FIW 15; FIW + a word 26; block words 11 each | a FIW alone below | **FIW alone 33.0 -> 11.8 (36.7 -> 15.0 with one frame searched): no longer confirms**; FIW + one word 42.0, two block words 38.0, full frame 128.2, unchanged |
| DMR | TACT 3, slot type 1.6-12, CRC-CCITT 16, RS 12.4-24, summed per burst | the floor of 16 replaces round 2's 24 | CSBK burst 40.6, LC header 48.5 / 45.5, idle burst 5.9, unchanged; a subscriber CSBK whose slot type needed 1 / 2 / 3 corrections (23.6 / 20.3 / 17.6 net) 19.7 / 16.4 / 13.7 -> 34.4 / 31.0 / 28.4: **now confirms** |
| P25 phase 1 | NID >= 21.7 | above | clean NID 60.5, NID with 6 corrections 34.2, NID + TSBK 76.4, HDU 156.5, unchanged |
| BR/EDR, LE data (identity-linked) | LAP 24 - log2 K; CRC-24 | above while K <= 256 | unchanged |
| DECT, EAS SAME, Wi-Fi | not in the joint form | - | unchanged |

Only one single-packet case that confirmed in round 2 no longer confirms: a FLEX frame information word alone. DMR
bursts whose checks fall between 16 and 24 now confirm. On the pinned decode ladder (`decode_ladder.json`, regenerated
from the committed tree) five cases change their integrity bits and none changes its level:
- ERT at 10 / 15 / 20 / 30 dB: 100.9 -> 94.9, 143.1 -> 111.5, 122.1 -> 98.0, 140.2 -> 122.8 (the SCM+ packets below the
  floor);
- Mode S at 10 dB: 1970.5 -> 1932.5 (non-accepted messages counted net of the messages tried).

### R3.3 A waveform labels a box only if it explains the box's band (`nacw/pipeline/boxes.py`)

**The rule.** A box takes a waveform's label and level only when that waveform's own events in the box cover at least
`BAND_COVER_MIN = 0.3` of the box's width (`band_cover`: the union of the events' frequency spans, in the box's time,
over the box's width). Events of a waveform that cover less, at verified or above, are the box's **contents**: listed per
box (`contains` in `lut_boxes.csv`: waveform, level, count; `covers`: every waveform's cover), per track
(`box_contains`), and never its label. A box that no waveform explains but that holds confirmed or verified contents is
reported as such: `how = contains`, label `signal`, level detected, evidence "contains n <waveform> events at <level>,
covering x of its width". The figures draw it with a dashed outline in the colour of its contents' best level, with its
own tally ("N contain verified events") and legend line. One exception: when the contents are the track's own waveform,
the box keeps the track's estimate, as before.

**The box step.** No box is narrower than the step the detector draws boxes at, so a narrowband emitter can never
cover much of its own box. Two additions handle this:
- One event narrower than that step explains one step about its centre. Several narrow events add only their own widths.
- The step is the mask column (`Region.bin_hz`) or, among at least 20 boxes, the narrowest box the detector drew at that
  resolution (`box_quantum`), whichever is larger. The sweep's masks draw nothing narrower than 97.7 kHz at a 24.4 kHz
  column: 116 of the 225 LMR UHF 450 boxes are exactly that wide around 12.5 kHz channels.

Without the step rule the DMR repeater's ten burst boxes there (a 7.6 kHz event in a 97.7 kHz box: cover 0.08, then
0.25 with the column alone) were the contents of their own boxes. With it they are labelled DMR confirmed again.

**The fraction, from the data: 0.3.** The 100 MSps 2.4 GHz capture has the most mixed boxes. For every box I took the
best cover any waveform reaches there (1193 boxes with own events):

| best cover | boxes | box width, median (p10-p90) | what they are |
|---|---|---|---|
| 0.9-1 | 312 | | |
| 0.5-0.9 | 689 | 1.37 MHz (0.88-2.83) for all 1001 at >= 0.5 | one packet, its own box |
| 0.4-0.5 | 86 | 2.44 MHz (2.13-3.03) for all 149 at 0.3-0.5 | one 1-2 MHz packet in a mask box its skirts widen to 2-3 MHz (100 of the 149 hold one own event, 33 two) |
| 0.3-0.4 | 63 | | |
| 0.2-0.3 | 16 | 4.83 MHz (3.52-16.6) for all 30 at 0.1-0.3 | a packet inside a wider burst |
| 0.1-0.2 | 14 | | |
| < 0.1 | 13 | 17.2 MHz (13.7-20.1) | Bluetooth inside Wi-Fi-wide boxes |

The counts drop by a factor of four between 0.3-0.4 (63) and 0.2-0.3 (16), and the box widths jump from 2-3 MHz to 3.5
MHz and up. 0.3 sits at that step. At 0.5 the 149 single packets at 0.3-0.5 would all have become contents or
estimates; at 0.2 a 1 MHz packet would label a 5 MHz box. Over all 20 looks (3086 boxes) the picture is the same: 328
boxes at 0.3-0.5 (width median 2.41 MHz, Bluetooth and a few FM / HD Radio), 102 at 0.1-0.3 (median 5.3 MHz), 87 below
0.1 (mostly the P25 parent boxes and Bluetooth in Wi-Fi boxes). The 2.4 GHz narrow capture has only 17 boxes at 0.3-0.5
and 9 covers below 0.3 in all.

**The two examples.**
- *A 2 MHz LE packet in a 22 MHz Wi-Fi box.* On 100 MSps track 90, box 60 (20.7 MHz) reads **Wi-Fi OFDM confirmed**:
  the OFDM events cover 0.80 of it. `contains` there is "ble_beacons_trackers:confirmed:4; bluetooth_le:confirmed:4;
  bluetooth_le_data:confirmed:2": the LE 2M packets cover 0.098 and the advertising packets 0.052. Over the 41 boxes of
  18-23 MHz on that capture, 22 hold Bluetooth events; the largest Bluetooth cover is 0.11, and none is labelled
  Bluetooth. Where nothing Wi-Fi passed, the box reads `contains`. Example: track 20 box 0, 19.6 MHz, "contains 4
  ble_beacons_trackers events at confirmed, covering 0.06 of its width"; 6 such boxes on the capture.
- *Twelve P25 channels in a 2.7 MHz box.* The LMR 800 parent track 2 has 47 boxes, 2.03-3.61 MHz wide, over the
  sub-channels 2.0-2.11 (twelve P25 channels, all confirmed, 519-2940 bits). Every one of the 47 reads **`contains`**,
  never P25: "p25_phase1:confirmed:4" (31 boxes), ":8" (7), ":2" (6), ":6" (2), ":5" (1). The largest P25 cover is
  0.036 (the box step lets one channel count as one 73 kHz step; eight channels add their own widths). The track row reads
  `signal` detected, `box_contains` = p25_phase1:confirmed:47, 0 boxes confirmed (round 2: all 47 confirmed P25 from
  the pooled sub-channels).

**What LMR 800 shows now** (`docs/figures/stages_file_wave2.jpg`, centre bottom; opened). The 851-854 MHz parent boxes
are drawn as dashed vermilion outlines, the colour of their contents' level. Inside them run the solid vermilion
sub-channel boxes of the twelve P25 channels with their labels; 860 MHz carries the DMR repeater sub-channel. The panel
header reads "1068 boxes: 0 confirmed · 0 verified · 879 candidate or tie · 47 contain verified events · 142
unlabelled", and the legend has the line "contains (dashed: the box holds a narrower waveform's events, it is not that
waveform): confirmed (47)". The rest of the panel (spur combs and analog FM candidates, cellular 850 at the top edge)
is as in round 2.

**Sweep Wi-Fi ch1 track 53** (4.4 MHz, 172 boxes, the ladder's label Wi-Fi DSSS confirmed 149.0 bits). It now keeps
**Wi-Fi DSSS confirmed** from its own ladder (`label_source` empty):
- round 1: Wi-Fi DSSS;
- round 2 (by count): BLE 1M, and after the merge BR/EDR EDR, 73.3 bits.

Its boxes:
- 5 DSSS confirmed and 2 verified, own events;
- 3 BR/EDR and 1 LE 2M confirmed through their identities (boxes of a packet's own width);
- 19 boxes read `contains`;
- 142 boxes carry the DSSS estimate.

Its `box_contains` is "bluetooth_classic:confirmed:12; bluetooth_le:confirmed:9; ble_beacons_trackers:confirmed:4", and
`box_minority` is "bluetooth_classic:3; bluetooth_le_data:1". Weighted by area the DSSS boxes (0.3-2.4 ms x 3.8-6.6 MHz)
hold 0.77 of the labelled area, so the boxes no longer move the track off its own label.

**The track follows the airtime x bandwidth of the boxes its waveform labels** (`from_boxes`). Contents never count;
ties go to the better level, then the track's own waveform, then the count. A track labelled from its boxes carries
`label_share`, for example "5/13 boxes, 0.81 of the area": the boxes carrying that label, the boxes carrying any label,
and that waveform's share of the labelled area. `verified_by` repeats the share.

**The 124 tracks round 2 newly labelled from their boxes** (85 of them from exactly one confirmed box). All are listed
in `tests/data/box_rows_changes_round3.md`, section "followed", with the label then and now, the confirmed boxes then,
and `label_share` and `box_contains` now. Under round 3:

| | from one confirmed box (85) | from more (39) |
|---|---|---|
| same label and level | 77 | 34 |
| unlabelled now (`signal`, the packet is its box's contents) | 6 (100 MSps 30, 147, 176, 212, 238; narrow 272) | 1 (100 MSps 57) |
| back to the ladder's candidate (`~Bluetooth_LE`) | 2 (100 MSps 25, 135) | 0 |
| another confirmed label by area | 0 | 4 (100 MSps 20: BR/EDR -> Wi-Fi DSSS; 131: BR/EDR -> Wi-Fi OFDM; narrow 106, 335: LE 2M -> BR/EDR EDR) |

All 12 ch36 Wi-Fi tracks keep Wi-Fi OFDM confirmed. Of the 77 single-box tracks that keep their label, 73 read "1/1
boxes, 1.00 of the area" (one packet in a box of its own width; its other boxes carry no label), 3 read "2/2 boxes" and
1 "2/3 boxes". The band rule leaves them as they were. Whether one packet should name a whole burst track is still the
open question from round 2.

### R3.4 The merges with main (2581269, ed2c20c)

Both merged without conflicts.
- `cascade.py` keeps 7S's `blas_threads(1)` around `run_stages` and the live loop's verifier calls, together with this
  branch's boxes.
- `subchannels.py` keeps 7S's ranked children and this branch's `pool=`.
- ed2c20c is a plan-only change (PLAN section 8).

The live scheduler re-scores with the hooks `identity_linked`, `confirmed_identities`, `check_linked` and
`bound_linked`. **No signature changed.** `check_linked` goes through `joint_from` with the floor, and its figures stay
the same where it is used:
- LE data's check is 24 bits;
- BR/EDR's check is 24 - log2 K, which stays above 16 while K <= 256 known LAPs.

Past the floor the packets now count net of the windows searched (`n_win`), not their own number.
`tests/test_live_scheduler.py` and the two pinned replays passed right after the merge (46 live tests with ledger,
scenario and sub-channels), and again on the final tree (R3.5).

### R3.5 Suites (final tree)

All on the final tree. NumPy with `NACW_TEST_GPU=0` unless the row says GPU. Each GPU suite ran alone on the GPU,
after a check that no other process on the machine had a GPU backend.

| suite | result |
|---|---|
| fast suite | 1644 passed, 101 skipped |
| GPU-marked fast tests (`-m "gpu and not slow and not data"`), **GPU** | 101 passed |
| real captures, legacy (`NACW_SLOW_REAL=1`; 9 captures + data root; box summary and box columns pinned) | 10 passed |
| real captures, batch-numpy | 9 passed |
| real captures, batch-cupy, **GPU** | 9 passed |
| synthetic (188), legacy | 1 passed |
| synthetic, batch-numpy | 1 passed |
| synthetic, batch-cupy, **GPU** | 1 passed |
| negative sets (`-m "slow or not slow"`) | 1018 passed, 1 skipped |
| box-level negative sets (12 waveforms, 707 cases, 151 126 boxes) | 396 passed; largest box bits 0.0, smallest box log10 Pfa -0.79 (POCSAG, noise seed 903): as in round 2 |
| genuine sync, random payload (`tests/test_joint_payload_*.py`, `-m "slow or not slow"`) | 151 passed |
| live tests with the two pinned replays (`-m "slow or data or not slow"`) | 46 passed |

All three GPU suites ran this round.

### R3.6 Files (this round)

- Joint form:
  - `nacw/stage3_demod/base.py`: `JOINT_MIN_CHECK_BITS`, `check_term`, `joint_from(..., n_tried, min_check_bits)`, and
    the notes "Two nulls, and the floor";
  - `nacw/core/joint_packets.py`: `packet_check_bits`, the per-packet floor;
  - `nacw/core/lmr_joint.py`: the docstring;
  - stage 3 of pocsag, flex (the tries passed), dmr (the floor instead of 24) and p25_phase1 (the floor);
  - mode_s_adsb_1090 (the tries passed: a bug fix);
  - itron_ert (docstring);
  - bluetooth_classic, bluetooth_le_data: the linked checks pass the windows as tries.
- Boxes:
  - `nacw/pipeline/boxes.py`: `BAND_COVER_MIN`, `band_cover`, `box_quantum`, `HOW_CONTAINS`, `contains` / `cover` /
    `covers` per box, `contains_text`, `track_contents`, `box_area`, `share_text`, and `from_boxes` by area;
  - `nacw/pipeline/cascade.py`: `label_share`, `box_contains`, the share in `verified_by`;
  - `tests/_helpers.py`: both columns in `BOX_COLUMNS`.
- Tools:
  - `tools/plot_spectrograms.py`: dashed `contains` boxes, their tally and legend line;
  - `tools/evaluate_box_rows.py`: round-3 categories and `--follow`.
- Tests:
  - `tests/test_joint_payload_{ble,g1,g2,g3}.py` (new: genuine sync, random payload);
  - `tests/test_joint_g1.py`, `test_joint_g2.py`, `test_joint_g3.py`, `test_wf_flex.py` (moved to the floor);
  - `tests/test_box_labels.py` (+5: band cover, contents, area, sub-step events, box step);
  - `tests/test_tools_plot_spectrograms.py`.
- Data:
  - `tests/data/real_regions_ladder.csv`, `real_boxes_summary.csv`, `lut_synth_regions_ladder.csv`,
    `decode_ladder.json` (5 of 48 cases: integrity bits only);
  - `box_rows_changes_round3.md`, `box_rows_changes_synth_round3.md` (round 2's files kept as they were).
- Docs: `docs/PLAN.md` (sections 0 and 1), the three figures, this section.

Who wrote what: three opus sub-agents wrote the random-payload tests and the floor's test updates for 802.15.4 / ERT /
UAT, Mode S / POCSAG / FLEX, and DMR / P25, and measured DMR's credit rate. I wrote the base, BLE's payload test, the box
rule, the figures and the re-pin. I applied the DMR / P25 docstring patch, fixed the Mode S bug the second sub-agent
found, and re-ran every test of theirs.

### R3.7 Choices you might want otherwise

- **0.3, not 0.5.** A 1 MHz packet in a 2-3 MHz mask box still labels it. 0.5 would turn about 150 such boxes per
  2.4 GHz capture into contents.
- **The box step is a property of the capture, read from its narrowest box** (at least 20 boxes), not the detector's
  documented resolution. The 2026-11-10 sweep's masks draw no box narrower than 4 columns. Without the step rule the DMR
  repeater's ten 97.7 kHz boxes on LMR UHF 450 would be the contents of their own boxes. One narrow event counts as one
  step; several add their true widths, so a trunked system's channels stay contents.
- **Area decides even against a better level.** Two cases on the 100 MSps capture:
  - Track 136, a 1.2 MHz burst track: two Wi-Fi AWDL boxes verified (0.58 of the area) beat two BR/EDR boxes confirmed
    through their LAP. The track reads ~Wi-Fi verified, where round 2 had BR/EDR confirmed.
  - Track 179, an 18 MHz Wi-Fi channel: the ladder had OFDM confirmed at 551 bits. Its five DSSS boxes (three of them 11 ms
    long) carry 0.81 of the labelled area, so it now reads Wi-Fi DSSS confirmed at 27.2 bits, the best DSSS box's figure.

  Both follow your rule (airtime x bandwidth, not count). A rule "area among the boxes at the best level" would keep
  them.
- **A box whose only contents are the track's own waveform keeps the track's estimate**, not `contains`. Example: a
  DMR burst in a box wider than the step on a DMR track.
- **An FM station with HD Radio in a 1.1 MHz box** (sweep FM track 7): the analog carrier covers 0.18 and the HD Radio
  sidebands 0.36. Such a box is labelled by the HD Radio events (written `~FM_broadcast/MP3`) at verified, and the track
  moves from FM stereo confirmed (58.6) to ~FM_broadcast/MP3 verified (18.8). The two are one station; the rule does
  not add waveforms together.
- **DMR at the floor of 16** costs one false confirmed box about every 2.4 h from a repeater that sends genuine syncs
  around garbage nonstop (R3.2). 24 would make it about 29 days, at the price of the corrected-slot-type bursts that
  now confirm.

### R3.8 Not finished, and what went wrong

- The session was cut twice (a dropped connection, then the move to tmux). Each restart re-ran from the committed
  tree. Two rules were added after the first full set of runs, because those runs showed the DMR boxes of LMR UHF 450
  losing their label: the one-step rule (d25434e, 7054eb6) and the box step (c81f352). The pinned files were restored
  and regenerated each time.
- `nvidia-smi` fails (driver / library mismatch). GPU users were read from the process list instead: every pytest /
  nacw process outside this worktree ran with `NACW_BACKEND=numpy NACW_TEST_GPU=0` before each GPU suite. My check
  flagged three short-lived processes for a minute: my own helper scripts, run from the scratch folder.
- The load average read 150-170 throughout, from about 157 processes in uninterruptible sleep; `top` showed the CPUs
  68 % idle. Run times are no worse than round 2's (100 MSps 502 s against 658 s, sweep 573 s against 721 s; 7S's thread bound came in between), so I see no effect.
- Not done, as agreed: Wi-Fi in the joint form; what fills channel 36's gray boxes.
