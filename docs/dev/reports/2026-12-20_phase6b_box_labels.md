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
