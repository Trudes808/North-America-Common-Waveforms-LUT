## Phase 5F report: each file-mode track is now labelled from its own bursts

Branch `phase5f-own-bursts`, worktree `/home/sat3737/Documents/NACW-LUT-phase5f-own-bursts`. HEAD is **4d1a36a**. It includes your merge of `phase1b-stage1-batch` at 82e52c2 (merge commit d3a8ea5). The tree is clean, nothing is pushed, and nothing of mine is running.

All three engines pass on the final tree, with zero fallbacks. The labels move a lot on 2.4 GHz and on the 850 MHz uplink. Some of that is not a clear improvement; those rows are listed below.

### 1. What changed in the labels of the nine real captures

Before = the baselines of 82e52c2. After = the re-pinned `tests/data/real_regions_ladder.csv`. The generated list of every row is `tests/data/own_evidence_changes.md`.

| capture | kept label and level | lost a level (evidence was in band) | gained: a try was freed | gained: waveform tried before (stopgap removed) | changed label, same level |
|---|---|---|---|---|---|
| FM 88–108 | 66 | 16 | 0 | 0 | 0 |
| 700 MHz downlink | 38 | 4 | 0 | 0 | 0 |
| ISM 900 | 84 | 0 | 0 | 0 | 0 |
| ADS-B / DME | 267 | 0 | 0 | 0 | 0 |
| HDTV 499–531 | 95 | 0 | 0 | 0 | 0 |
| Wi-Fi ch36 | 228 | 0 | 0 | 0 | 0 |
| 850 MHz uplink | 360 | **124** | 0 | 0 | 0 |
| 2.4 GHz narrow | 364 | 13 | 1 | 1 | 2 |
| 2.4 GHz 100 MSps | 207 | 39 | 0 | 18 | 5 |
| **all, 1932 rows** | 1709 | 196 | 1 | 19 | 7 |

Level counts per capture (confirmed / verified / candidate / detected):

| capture | before | after |
|---|---|---|
| 100 MSps | 73 / 12 / 44 / 140 | 48 / 29 / 44 / 148 |
| narrow | 23 / 0 / 2 / 356 | 11 / 9 / 1 / 360 |
| 850 uplink | 0 / 126 / 88 / 270 | 0 / 2 / 110 / 372 |
| FM | 2 / 26 / 1 / 53 | 2 / 10 / 1 / 69 |
| 700 MHz | 2 / 5 / 0 / 35 | 2 / 1 / 0 / 39 |

The synthetic set (188 tracks) keeps every label and level. Scores are unchanged: 163 exact, 2 parent, 5 tie, 18 signal, 0 wrong, 1 none.

**Always-on captures** (FM, 700 MHz downlink, HDTV, ADS-B). Every station, carrier and ATSC row keeps its label and level. 20 rows lost a level, all of them fragments that do not cover most of the analysed time:
- **FM, 16 rows** (tracks 16, 17, 18, 21, 22, 23, 37, 39, 40, 46, 49, 50, 51, 52, 57, 59): verified → `signal`. These are fragment boxes next to stations, with coverage 0.001–0.163. The exception is **track 49** (96.32 MHz, "tdd") at 0.469, just under the 0.5 fraction.
  - The pilot is a whole-window test, and these fragments own no RDS chain or group.
  - The pilot verification is listed in their `in_band` column.
- **700 MHz, 4 rows** (tracks 18, 19, 20, 22): verified LTE → `signal`. These are bursty fragments of the PCI 95 cell, coverage 0.000–0.025. Track 21, which covers 0.72, keeps its label.
- HDTV and ADS-B: no change.

**Got worse or is doubtful (please look):**
1. **850 MHz uplink, 124 of 126 `nr_ul` rows lost "verified".**
   - These tracks were labelled from DM-RS slots found elsewhere in their band over the whole recording.
   - Searching only each track's own time (see the design), 2 tracks verify: 66 (log10 Pfa −14.8) and 78 (−12.1).
   - In a sub-agent's check of 60 of the others, 21 had no active segment in their spans and 37 had activity but no DM-RS pattern.
   - Most of these are 15–90 kHz boxes holding about 2.5 ms of detected time.
   - My reading: this is the rule working, but it is the biggest label loss in the package.
2. **The 2.4 GHz confirmed count fell from 73 to 48 (100 MSps) and from 23 to 11 (narrow).**
   - 33 BR/EDR rows went from confirmed to verified, detected or candidate: they own only 1–6 access codes, too few for 24 bits net.
   - 15 LE-data rows lost their level: their links are in band, not in their boxes.
   - 18 rows gained BR/EDR because the 1.6 MHz box rule is gone.
3. **Mixed tracks where the box's own stage-1 deviation suggests LE 2M are now labelled BR/EDR.** Each holds a few BR/EDR packets of its own, and its LE-2M packets form no link:
   - 100 MSps track 6 (643 kHz);
   - narrow tracks 16 (419 kHz), 109 (973 kHz) and 331 (346 kHz);
   - sweep 100 MSps track 114 (519 kHz).

   Under the rule this is "supported by own bursts", but the descriptor disagrees.
4. **100 MSps track 157** (44 MHz merged box): Wi-Fi OFDM confirmed → `signal`.
   - The Wi-Fi verifier stops at the first 20 MHz channel that verifies on the whole band; the box's own PPDUs are not on that channel.
   - Track 130 (11.9 MHz) gained Wi-Fi OFDM confirmed from one PPDU of its own (FCS), now that the 12 MHz rule is gone.
5. **100 MSps track 78**: BLE advertising confirmed → candidate.
   - Its 1.07 MHz box is centred 0.8 MHz off channel 38, so the advertising packets overlap it by less than half and are not its own.

**The seven rows of section 1, and track 5:**

| row | box deviation | before | now | why |
|---|---|---|---|---|
| 100 MSps t6 | 643 kHz | BR/EDR confirmed | BR/EDR confirmed | 10 of the 21 access codes in its band are inside its regions; LE data verified only in band. Supported by own bursts, but the deviation suggests the box is mostly LE 2M (see 3 above). |
| 100 MSps t13 | 119 kHz | LE 2M verified | BR/EDR confirmed | 6 of 16 access codes are its own; the deviation fits BR. |
| 100 MSps t239 | 224 kHz | LE 2M confirmed | BR/EDR confirmed | 4 of 12 access codes own; LE data verified on its own boxes. 224 kHz is inside the 205–235 kHz some piconets measure. |
| sweep 100 MSps t84 | 152 kHz | LE 2M verified | BR/EDR confirmed | 4 of 13 own; LE data also verified on own boxes, BR/EDR wins by level. |
| sweep 100 MSps t114 | 519 kHz | LE 1M confirmed | BR/EDR confirmed | 5 of 14 own; LE data confirmed only in band. The deviation disagrees (see 3 above). |
| sweep oddrate t0 | 181 kHz | LE 2M verified | BR/EDR verified | 5 own access codes, log10 Pfa −8.0; LE data in band only. |
| sweep oddrate t83 | 242 kHz | LE 2M confirmed | BR/EDR verified | 1 own access code, −7.7; LE data and BR/EDR confirmed in band. |
| 100 MSps t5 (2403.06 MHz) | – | BR/EDR confirmed | BR/EDR confirmed | Now from 3 own packets on hop channel 2403. The channel-37 advertising packets overlap the box by 10 %, so they are not its own. |

None of the seven now carries an LE label its own bursts do not support. The four sweep rows come from runs of three sweep looks with both trees (scratch, not pinned).

**Advertising track 178** (narrow, channel 38) keeps BLE confirmed (232 own packets), although BR/EDR also confirms on 6 own packets in its boxes. This relies on the majority rule (section 2).

**Sweep between_ch3_ch5 track 7:** the lost BLE confirmation is back (Bluetooth_LE/1M confirmed).

### 2. Design as built

**Event type** (`nacw/core/types.py`, additive):
- `Event(t0, t1, f_lo, f_hi, kind, log10_p, bits, window, group, identity, stats)`.
- `VerifyResult` and `DemodResult` gain `events` and `search` (the size of the whole search).
- `Classification` gains `in_band` and `coexist`. `as_annotation` writes `nacw:in_band` and `nacw:coexist`.

**Stage bases** (`nacw/stage2_verify/base.py`, `nacw/stage3_demod/base.py`):
- `evidence_form` ("events" or "window"); a waveform that declares neither fails a test.
- Verifier: `bound_events(events, search)`, defaulting to the Poisson form `poisson_bound`, (N p)^k/k!.
- Demodulator: `check_events(events, search)` → (bits, ok, weak), defaulting to `integrity_from`, sum(bits) − log2 C(tried, passed).
- `place()` moves events into the source's time. `window_event()` builds the single event of a window result, which carries the whole figure.
- Every waveform computes its whole-band figure through these functions, with N and tried taken from the whole search.

**Attribution** (`nacw/pipeline/attribution.py`):
- `Support.of(track, observed)`: the track's regions padded by 1 row and 1 bin; the analysed frames (new `cap["observed"]` from the loaders: masks list 12 of 19–59 frames); coverage; `always_on` = coverage ≥ 0.5.
- `owns(event)`, frequency: the event's band overlaps a padded region by at least 50 % of the narrower of the two.
- `owns(event)`, time: the part of the event inside analysed frames lies inside the padded regions. An event the detector never looked at is nobody's own.
- A window event is own when the track covers at least 0.5 of its analysed part.
- An always-on track owns everything in its band.
- `attribute()` recomputes the bound and the bits of the own subset with the waveform's code and the whole search's penalty. When own == all it returns the cached objects unchanged. The rest gets its own level, which goes to `in_band` (waveforms better in band than on the track).

**Switch:**
- `apply_ladder(..., support=None, skips_use_tries=True, coexist=False)`: the defaults are the old ladder, so the scheduler and the splitter are unchanged.
- `run_capture` turns all three on.
- `nacw classify --band-evidence` turns them off. It runs today's verifiers without the stopgaps and with the new BLE record order, so it is not the exact old output.

**Whole-window fraction 0.5, from the pinned captures.**
- Tracks labelled by whole-window tests that are stations or carriers cover 0.92–1.00 of the analysed time (FM 12, LTE 40 and 41, ATSC 50); track 21 (700 MHz) covers 0.72.
- Fragments cover 0.000–0.163, except FM track 49 at 0.469.
- 0.45 would keep track 49. I did not tune for it.

**Padding: 1 row and 1 bin.** Check on the 100 MSps capture (3 advertising channels, 7 hop channels, 4 LE channels):
- 739 owned events with padding, 611 without.
- Of the 128 admitted only by the padding, 126 stick out of their own region by at most 1 row (median 0.11 row).
- The other 2 are at frame edges, where only the analysed part counts.
- None belongs to another burst or channel: a neighbour channel 1 MHz away overlaps a padded 1 MHz box by about 10 %.
- On narrow channel 38, 5 of 330 packets end more than 1 row after their box and are not owned (1.5 %).

**Two additions not in your design; say if you want them otherwise:**
- **Majority of boxes** (`cascade.MAJORITY = 0.5`).
  - A detector track groups boxes by frequency, so the advertiser's track also holds the hopper's boxes on its channel.
  - A confirmed waveform ends the search only if its own events lie in at least half of the track's core boxes.
  - Among waveforms at the best level, the one explaining most boxes wins.
  - Always-on tracks are exempt (first to confirm wins, as before). Without the exemption, FM 90.5 became "FM_broadcast/MP3" via HD Radio; fixed in 69b2914.
  - The losing confirmed waveform remains only in `decode_attempts`.
- **Uplinks search the track's own time.**
  - In file mode the Emission carries `meta["spans"]` (the padded regions inside the analysed frames), and `lte_ul` / `nr_ul` take segments only there, with the bound of that smaller search.
  - Without it, 3 of the 126 `nr_ul` tracks would own any event.
  - Without spans every figure is bit-identical to before.
  - This also cut the 850 ladder from 356 s to 32 s.

**Search once per channel** is unchanged: the cascade cache plus the waveforms' own caches. Verifiers never run per burst.

### 3. Evidence form per waveform
- **"events" in both stages (27):** atsc_tv (field syncs; TS packets), all 4 Bluetooth ids, the 8 Wi-Fi ids, dect, dmr, p25_phase1, pocsag, flex, itron_ert, mode_s_adsb_1090, uat_978, ieee802154_oqpsk, lte_ul, nr_ul, nr_fr1_dl (SSBs), eas_same_afsk, fm_broadcast.
  - fm_broadcast mixes forms: a window event carries the pilot term, plus one event per RDS chain; the demodulator lists RDS groups.
  - lte_ul and nr_ul demodulators list no events (they have no check).
- **"window" verifier, "events" demodulator (4):**
  - lte_downlink: the PSS fold; MIB passes per frame.
  - lte_m: lte_downlink's window; its MIB events.
  - hd_radio_fm: binomial count over the window; PIDS PDUs.
  - noaa_weather_radio: envelope test; SAME headers.
- **Contract test:** `tests/test_own_evidence.py` checks every id declares a form, and that bound_events / check_events over all events reproduce the whole-band figures on its test frames. All 31 pass.
- **Whole-band figures unchanged:** the sub-agents compared about 1,400 results before and after. The only difference is one UAT integrity figure, off by 1e-13 from a compensated sum.
- **Who wrote what:** four opus sub-agents converted Wi-Fi, cellular, LMR/paging/aviation/IoT and broadcast. I re-ran their tests and the full suites.

### 4. Budget, coexist, Bluetooth LE record
- **Budget.** Skips no longer use a try. On the narrow capture, all 8 tracks that were cut short now try every listed waveform:
  - 7 still own nothing;
  - track 16 (formerly ~Wi-Fi candidate) is now BR/EDR confirmed; LE data is also confirmed on its own boxes, and BR/EDR explains more of them.
  - Listed tries went from 81 to 112 on the narrow capture, and from 412 to 380 on the 100 MSps capture.
- **Coexist column** (JSON: waveform, level, identity; tried only on tracks settled at verified or above; outside the budget):
  - LTE-M on both cells confirmed (PCI 208 and 319) and verified on PCI 95, with the cell identity;
  - FM 90.5: HD Radio confirmed, call sign KUT; HD verified on 2 other stations;
  - beacons confirmed on 6 advertising tracks;
  - Wi-Fi Direct and AWDL confirmed on one 2.4 GHz channel track, AWDL on ch36;
  - HT / VHT / HE are candidates (no own PPDU of those formats in the track's boxes).
  - Cost: 0.07–3.9 s per capture, 8.2 s over the nine (GPU engine).
- **Bluetooth LE record.** `waveforms: [bluetooth_le, bluetooth_le_data]`, `coexist: [ble_beacons_trackers]`.
  - I kept `bluetooth_le_data` as an alternative, not coexisting. Data from the first-run 2.4 GHz rows: LE data verified on its own boxes 13 times, all on data-channel boxes (0 of 1 attempt on an advertising-channel box). Advertising verified only on advertising-channel boxes. No track had both.
  - This also changes the live record: beacons is now probed as a sibling. The live tests pass.

### 5. Stopgaps
Both are removed:
- BR/EDR's 1.6 MHz box rule and its 10 % share rule;
- Wi-Fi's 12 MHz box rule. `channel_centres` keeps the `min_box_hz` argument, now defaulting to 0.

Effects: 18 BR/EDR gains on 100 MSps, 1 on narrow, plus Wi-Fi track 130. The doubtful mixed tracks are listed in section 1.

### 6. Tests (final tree unless noted)
| suite | result |
|---|---|
| real captures, legacy (`NACW_SLOW_REAL=1`, 9 captures + data-root), after your merge | 10 passed |
| real captures, batch-numpy | 9 passed, 0 fallbacks (asserted) |
| real captures, batch-cupy | 9 passed, 0 fallbacks |
| synthetic (189), batch-numpy | passed, 0 fallbacks |
| synthetic, batch-cupy | passed, 0 fallbacks |
| synthetic, legacy | passed, on the test code before your merge (see below) |
| fast suite | 1468 passed, 95 skipped (2 more failed under `OMP_NUM_THREADS=2`, see below) |
| `test_own_evidence_scene.py` | 5 passed |
| negative sets (`-m "slow or not slow"`) | 1018 passed, 1 skipped |
| live tests incl. the two data replays | 39 passed |

- The synthetic legacy run started before your merge, so it used the old legacy comparison. I checked the merged rule directly on its output: 0 differences, decode summaries included. I did not re-run that test after the merge. The real-capture legacy run was re-run after the merge (the row above).
- The two fast-suite failures are the known thread-count FFT tolerance in `tests/dsp/test_channelizer.py`. That file passes without the thread limit (9 passed).
- The batch-numpy and batch-cupy runs also used the test code from before the merge; the merge changed only the legacy branch.

### 7. Cost: GPU engine, `nacw classify --attempt-decode`, seconds

| capture | before: measure | before: ladder | after: measure | after: ladder | coexist (in ladder) | attribution |
|---|---|---|---|---|---|---|
| FM | 3.6 | 6.0 | 3.8 | 6.6 | 0.12 | 0.01 |
| 700 DL | 4.9 | 72.3 | 6.8 | 88.9 | 0.72 | 0.01 |
| ISM 900 | 1.6 | 3.9 | 2.0 | 4.0 | – | 0.00 |
| ADS-B | 6.0 | 0.0 | 5.8 | 0.0 | – | 0.00 |
| HDTV | 5.2 | 79.1 | 5.0 | 78.2 | 0.00 | 0.00 |
| ch36 | 6.4 | 1.6 | 6.7 | 2.1 | 0.07 | 0.00 |
| 850 UL | 11.6 | 356.4 | 11.9 | 31.6 | 0.00 | 0.01 |
| 2.4 narrow | 17.4 | 51.4 | 14.7 | 75.3 | 3.94 | 0.08 |
| 2.4 100 MSps | 27.9 | 80.6 | 24.3 | 89.1 | 3.37 | 0.11 |
| **total** | 84.6 | 651.3 | 80.9 | 375.8 | 8.2 | 0.22 |

- Totals: 741 s before, 462 s after.
- Attribution costs 0.2 s in all.
- The 2.4 GHz ladders grow by 24 s and 9 s: the freed tries, the removed stopgaps and the majority rule.
- The 850 uplink falls by 325 s (own-time search).
- Both runs were under heavy shared CPU load (my CPU suites, your CPU engines). The 700 MHz capture runs the same 98 tries before and after yet moved 23 %, so read differences under about 25 % as noise.

### 8. Existing files changed
- Pipeline: `nacw/pipeline/cascade.py`, `nacw/cli.py`, `nacw/core/sigmf_io.py`, `nacw/core/types.py`, both stage bases.
- Stage files: all 62 stage files, plus helpers in `nacw/core/ble/adv_phy.py`, `nacw/core/wifi/{ofdm_verify,ofdm_demod,special}.py`, `nacw/core/lte/{uplink,uplink_rx}.py`, `nacw/core/nr/uplink.py`, `nacw/core/dsp/same.py`.
- Library: `nacw/stage1_lut/waveforms/bluetooth_le.yaml`.
- Docs: `docs/PLAN.md` 3.6.
- Tests: `tests/_helpers.py` (`LADDER_COLUMNS` + `in_band`, `coexist`), `tests/test_alternatives.py` (its phase-2C invariant now reads the pre-5F baselines at 421a3f9), `tests/test_real_captures.py` (docstring), `tests/test_wifi_ofdm.py`, `tests/test_wf_lte_ul.py`, `tests/test_wf_nr_ul.py`.
- Three baselines, in their own commits: e430d29 (real) and 4d728ca (synthetic).
- New files: `nacw/pipeline/attribution.py`, `nacw/core/events.py`, `tests/test_own_evidence.py`, `tests/test_own_evidence_scene.py`, `tools/evaluate_own_evidence_changes.py`, `tests/data/own_evidence_changes.md`.
- Pinned decode summaries are now written only for lte_downlink, fm_broadcast, bluetooth_classic, ble_beacons_trackers and atsc_tv. This also removed 6 pre-existing rows that held BLE device local names. No SSID, device name or address is in any pinned file or in the change list; I checked.

### 9. Choices you might want otherwise
- **Analysed time:** an event in a frame the detector did not analyse is nobody's own, which discards about half to three quarters of a bursty track's evidence. Extending a track's support across unanalysed frames would recover some of it.
- **Thresholds:** window fraction 0.5; padding 1 row and 1 bin with containment; frequency overlap 50 % of the narrower band; majority 0.5 of core boxes.
- **Coexist:** tried only for tracks at verified or above. Identity comes from own events, or from the demodulator's fields when nothing was restricted.
- **`decode_attempts`** still lists a skipped waveform as `candidate`.
- **A restricted demodulator result** keeps the band's payload, encryption and variant when its own checks pass, and clears them otherwise.
- **The minority waveform of a mixed track** has no column of its own.

### 10. Not finished
- No clean cost pair on a quiet machine.
- LTE's PSS fold, HD Radio and NOAA stay window results (no per-period events).
- The uplink cut still covers only part of a long record, so span time beyond it is ignored (700 MHz: 18 of 434 tracks).
- The Wi-Fi verifier stops at the first channel that verifies (track 157).
- The `in_band` column names only waveforms tried on that track. On the scene the 802.15.4 and Wi-Fi boxes cannot name BR/EDR, whose search is the box's own hop channel; the scene test encodes that expectation.
- The sweep rows are compared in scratch runs only, for 3 of its 2.4 GHz looks.

Scratch: `/tmp/claude-1072903897/s/319337503655/scratchpad/p5f/`:
- `runs/` holds the legacy runs (`a4_legacy` is the re-pinned one) and the sweep runs before / after;
- `cost_before.jsonl` and `cost_after.jsonl` hold the cost runs;
- `padding.json` holds the padding check;
- `suites/` holds the suite logs;
- `DESIGN.md` and `SUBAGENT_BRIEF.md` are my design note and the sub-agents' brief.
