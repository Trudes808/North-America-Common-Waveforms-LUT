# Phase 11L: the live loop on wide looks

Branch `phase11l-live-wide` from `main` `7a60c59`, not pushed. 2026-12-22. Scratch: `/tmp/claude-1072903897/s/319337503655/scratchpad/p11l/`.

## In short

- **The wide looks now label their always-on emitters in the first second.** At 1x the FM look (50 MSps) holds 17 of 17 channels, was 12, and is real time in 3 runs of 3, was 0. The off-centre 850 MHz look holds 15 of 15, was 10 to 13, and is real
  time in 3 of 3, was 0. At 200 MSps the 2.4 GHz look reaches 122 to 126 of 131, was 102 to 104, and is still not real time.
- **On thirteen derived looks off centre at 61 to 125 MSps** the ledger holds 96 of the 96 emitters file mode verifies, was 27; 86 of them within a second, was 8.
- **The dense band (part C) did not improve.** On 2.4 GHz at 100 MSps the gain over `main` comes from a one-line warm-up fix, not from the new design.
- **The first version of this branch removed three real FM stations** (92.9, 93.3 and 95.9 MHz) as skirts of stronger ones; I had called them false. A weak station beside a strong one is now judged by its
  programme (section 11), and a channel the detector named by a box of its own does not pay for the band's search (section 12). The pinned FM replay passes as pinned. **The pinned FM sweep replay still fails**, by one real
  station it does not list, 95.9 MHz; the pins are untouched and the decision is the owner's.
- No live validation: the antenna ports are still deaf.

## 1. Before and after

`tools/evaluate_live_realtime.py`, 10 loops, CuPy, device stages. Three runs of each unit back to back inside a `QUIET_SLOT`:
- **before**: `main` `7a60c59` with this branch's version of the tool;
- **before, warm**: the same with one line of this branch: the replay's warm-up now uses the backend the plays use (until now it
  warmed the NumPy path, so the first LTE search compiled for 0.6 s inside the stream). This separates that fix from the design;
- **after**: `53c3d55`. The three `fm_sweep` runs at 1x are from `eef6d22` (section 11), which changes nothing outside FM; its 0.5x and 2x rows were not run again.

No other GPU process was seen in any run kept (48 of 48 units; five that shared the GPU were repeated at 18:17). CPU idle 63 to 87 %.
References: phase 7S round 2 for the four pinned bands; `main`'s own ledger at 1000x for the three wide looks. 1x is three runs, 0.5x and 2x one.
"Due" is what is unmeasured or due at the end. The verdict's rule is unchanged.

Each cell reads before -> before, warm -> after.

| band | budget | real time, runs of | channels reached | median s | last s | due | loop / stream |
|---|---|---|---|---|---|---|---|
| fm_wide50 | 1x | 0 -> 0 -> 3 of 3 | 12 -> 12, 13, 13 -> 17 of 17 | 1.35, 1.28, 1.28 -> 1.35, 1.28, 1.28 -> 0.25 | 2.69 -> 2.06, 4.59, 4.59 -> 2.00 | 1 -> 1 -> 0 | 0.96, 0.93, 0.93 -> 0.92, 0.85, 0.84 -> 0.51, 0.48, 0.48 |
| cell850_wide50 | 1x | 0 -> 0 -> 3 of 3 | 13, 11, 10 -> 13, 11, 14 -> 15 of 15 | 0.25 -> 0.25, 0.25, 0.38 -> 0.38, 0.38, 0.35 | 4.35, 4.69, 0.53 -> 1.85, 1.56, 5.00 -> 0.50, 0.53, 1.03 | 108, 160, 154 -> 3, 5, 2 -> 0 | 1.02, 1.06, 1.03 -> 0.98, 1.00, 1.01 -> 0.98, 0.97, 0.98 |
| ism_wide200 | 1x | 0 -> 0 -> 0 of 3 | 104, 102, 102 -> 108, 108, 107 -> 126, 125, 122 of 131 | 0.99, 0.39, 0.85 -> 0.57, 0.52, 0.52 -> 1.11, 1.14, 1.01 | 1.53, 1.78, 1.53 -> 1.91, 1.91, 2.01 -> 3.35, 3.12, 3.20 | 191, 192, 199 -> 184, 184, 182 -> 16, 18, 22 | 1.08, 1.19, 1.15 -> 1.08, 1.22, 1.13 -> 1.08, 1.01, 1.00 |
| ism100 | 1x | 0 -> 0 -> 0 of 3 | 95, 97, 98 -> 97, 98, 97 -> 98, 96, 98 of 100 | 0.81, 0.74, 0.74 -> 0.24 -> 0.24 | 4.61, 4.26, 4.24 -> 4.63, 3.60, 4.45 -> 3.10, 3.18, 4.50 | 4 -> 0 -> 34, 5, 31 | 1.08, 1.00, 1.01 -> 1.01, 1.00, 1.00 -> 0.98, 1.09, 0.95 |
| lmr800 | 1x | 3 -> 3 -> 3 of 3 | 13 -> 13 -> 13 of 13 | 1.25, 2.06, 1.25 -> 0.57, 0.55, 0.55 -> 0.25 | 3.29, 2.57, 1.25 -> 1.40, 1.19, 1.40 -> 0.78, 0.80, 0.73 | 0 -> 0 -> 0 | 0.46, 0.47, 0.43 -> 0.39, 0.36, 0.37 -> 0.31, 0.32, 0.28 |
| fm_sweep | 1x | 3 -> 3 -> 3 of 3 | 20 -> 20 -> 20 of 20 | 1.69, 1.44, 1.44 -> 1.62, 1.45, 1.45 -> 0.26 | 3.83, 3.73, 3.73 -> 3.73, 3.19, 3.19 -> 0.72 | 0 -> 0 -> 0 | 0.35, 0.33, 0.33 -> 0.33, 0.30, 0.30 -> 0.15 |
| lte700 | 1x | 3 -> 3 -> 3 of 3 | 6 -> 6 -> 6 of 6 | 3.30, 1.80, 2.95 -> 1.85, 1.63, 1.63 -> 0.14, 0.14, 0.18 | 3.62, 2.62, 3.18 -> 2.80, 2.00, 2.00 -> 2.00, 2.00, 0.27 | 0 -> 0 -> 0 | 0.56, 0.31, 0.52 -> 0.38, 0.34, 0.34 -> 0.16, 0.13, 0.13 |
| fm_wide50 | 0.5x | 0 -> 0 -> 1 of 1 | 1 -> 10 -> 17 of 17 | 3.97 -> 3.97 -> 0.25 | 3.97 -> 3.97 -> 1.50 | 154 -> 151 -> 0 | 0.51 -> 0.51 -> 0.43 |
| cell850_wide50 | 0.5x | 0 -> 0 -> 0 of 1 | 11 -> 13 -> 15 of 15 | 0.25 -> 0.25 -> 0.63 | 1.75 -> 3.35 -> 2.53 | 95 -> 109 -> 82 | 0.59 -> 0.54 -> 0.57 |
| ism_wide200 | 0.5x | 0 -> 0 -> 0 of 1 | 95 -> 108 -> 96 of 131 | 1.47 -> 1.19 -> 2.20 | 3.15 -> 3.26 -> 2.58 | 206 -> 193 -> 62 | 0.55 -> 0.58 -> 0.51 |
| ism100 | 0.5x | 0 -> 0 -> 0 of 1 | 83 -> 87 -> 89 of 100 | 0.87 -> 1.10 -> 1.03 | 4.18 -> 4.87 -> 4.89 | 66 -> 62 -> 52 | 0.51 -> 0.51 -> 0.50 |
| lmr800 | 0.5x | 0 -> 1 -> 1 of 1 | 13 -> 13 -> 13 of 13 | 4.04 -> 2.15 -> 0.32 | 4.04 -> 2.15 -> 2.25 | 1 -> 0 -> 0 | 0.37 -> 0.27 -> 0.23 |
| fm_sweep (before the fix of section 11) | 0.5x | 1 -> 1 -> 0 of 1 | 20 -> 20 -> 19 of 20 | 2.70 -> 2.62 -> 0.26 | 5.47 -> 4.92 -> 0.72 | 0 -> 0 -> 0 | 0.26 -> 0.23 -> 0.11 |
| lte700 | 0.5x | 1 -> 1 -> 1 of 1 | 6 -> 6 -> 6 of 6 | 4.36 -> 2.91 -> 0.23 | 6.17 -> 4.18 -> 0.37 | 0 -> 0 -> 0 | 0.31 -> 0.29 -> 0.14 |
| fm_wide50 | 2x | 1 -> 1 -> 1 of 1 | 17 -> 17 -> 17 of 17 | 0.88 -> 0.88 -> 0.25 | 3.69 -> 3.63 -> 0.50 | 0 -> 0 -> 0 | 1.40 -> 1.39 -> 0.60 |
| cell850_wide50 | 2x | 1 -> 0 -> 0 of 1 | 15 -> 12 -> 15 of 15 | 0.53 -> 0.25 -> 0.25 | 4.25 -> 4.00 -> 0.53 | 0 -> 0 -> 3 | 1.74 -> 1.56 -> 1.24 |
| ism_wide200 | 2x | 0 -> 0 -> 0 of 1 | 118 -> 122 -> 127 of 131 | 0.32 -> 0.32 -> 0.52 | 3.02 -> 3.15 -> 1.34 | 171 -> 168 -> 0 | 2.04 -> 1.90 -> 1.99 |
| ism100 | 2x | 0 -> 0 -> 0 of 1 | 97 -> 98 -> 98 of 100 | 0.18 -> 0.18 -> 0.18 | 2.24 -> 2.10 -> 3.55 | 0 -> 0 -> 0 | 1.99 -> 1.99 -> 2.02 |
| lmr800 | 2x | 1 -> 1 -> 1 of 1 | 13 -> 13 -> 13 of 13 | 1.06 -> 0.27 -> 0.25 | 1.25 -> 1.08 -> 0.57 | 0 -> 0 -> 0 | 0.56 -> 0.56 -> 0.42 |
| fm_sweep (before the fix of section 11) | 2x | 1 -> 1 -> 0 of 1 | 20 -> 20 -> 19 of 20 | 1.04 -> 0.85 -> 0.26 | 3.00 -> 2.00 -> 0.72 | 0 -> 0 -> 0 | 0.51 -> 0.43 -> 0.16 |
| lte700 | 2x | 1 -> 1 -> 1 of 1 | 6 -> 6 -> 6 of 6 | 0.99 -> 1.08 -> 0.14 | 1.45 -> 1.45 -> 1.00 | 0 -> 0 -> 0 | 0.35 -> 0.35 -> 0.15 |

**The wide references count some emitters several times.** `main`'s ledger at 1000x lists one NR carrier three times (850 MHz) and five times
(2.4 GHz at 200 MSps), and P25 channels again at a box centre 10 to 15 kHz off. The after loop holds each once; the tool's tolerance
counts the copies as reached.

**`fm_sweep`** missed 92.9 MHz and was "not real time" on `53c3d55`; with the fix it holds 20 of 20 and is real time in 3 of 3. The 0.5x and 2x rows still show the miss.

### Against file mode on the same recording

Known always-on emitters that file mode verifies (`lut_emitters.csv`), held by the ledger at verified or better, at 1x:

| band | held | confirmed | within 1 s | last, s |
|---|---|---|---|---|
| fm_wide50 | 11, 12, 12 -> 12, 13, 13 -> 16 of 16 | 0 -> 0, 1, 1 -> 4 of 4 | 0 -> 0 -> 16 | 2.69, 4.59, 4.59 -> 4.59 -> 0.25 |
| cell850_wide50 | 8, 8, 7 -> 8, 8, 9 -> 10 of 10 | 8, 8, 7 -> 8, 8, 9 -> 10 of 10 | 7 -> 7 -> 10, 10, 9 | 4.35, 4.69, 0.50 -> 1.85, 1.56, 5.00 -> 0.50, 0.50, 1.03 |
| ism_wide200 | 0 -> 0 -> 1 of 1 | 0 -> 0 -> 1 of 1 | 0 -> 0 -> 1 | - -> - -> 0.57 |
| lmr800 | 12 -> 12 -> 12 of 12 | 12 -> 12 -> 12 of 12 | 0 -> 11, 10, 10 -> 12 | 1.25, 2.54, 1.25 -> 1.40, 1.19, 1.40 -> 0.50 |
| fm_sweep | 19 -> 19 -> 19 of 19 | 8 -> 8 -> 8 of 8 | 0 -> 0 -> 19 | 3.19 -> 3.19 -> 0.30 |
| lte700 | 3 -> 3 -> 4 of 4 | 2 -> 2 -> 3 of 3 | 0 -> 0 -> 4 | 2.99, 1.89, 2.72 -> 1.72, 1.53, 1.53 -> 0.37, 0.27, 0.37 |

**This is not independent evidence.** Both modes run the same stages on channels found by similar rules: the table shows that live mode
keeps what file mode finds, not that either is right.

## 2. Off centre and at other rates

The four pinned looks of `tests/data/wideband_looks/` and ten looks of the 10W study, rates 61.44 to 125 MSps, target 0.10 to 0.37 of the rate
from the centre. Reference: file mode on the same look (thirteen looks; `d036`, 2.4 GHz only, has no always-on emitter and was not replayed).

| look | MSps at MHz | target's offset | held | confirmed | within 1 s | last, s |
|---|---|---|---|---|---|---|
| d002: atsc_tv | 100.00 at 556.2 | -0.35 | 2 -> 3 -> 5 of 5 | 0 -> 0 -> 0 of 0 | 0 -> 0 -> 5 | 2.56 -> 2.51 -> 0.24 |
| d009: fm_broadcast | 83.33 at 104.9 | -0.15 | 3 -> 3 -> 17 of 17 | 0 -> 0 -> 5 of 5 | 0 -> 0 -> 13 | 6.71 -> 5.66 -> 2.35 |
| d014: hd_radio_fm | 61.44 at 125.5 | -0.36 | 4 -> 5 -> 8 of 8 | 1 -> 1 -> 3 of 3 | 0 -> 0 -> 8 | 6.78 -> 7.07 -> 0.43 |
| d018: lte_downlink | 125.00 at 1934.2 | +0.11 | 3 -> 4 -> 6 of 6 | 3 -> 3 -> 6 of 6 | 0 -> 0 -> 4 | 4.67 -> 3.39 -> 2.01 |
| d024: lte_ul@0.8G | 81.92 at 813.2 | +0.27 | 3 -> 3 -> 7 of 7 | 3 -> 3 -> 7 of 7 | 3 -> 3 -> 7 | 0.27 -> 0.27 -> 0.52 |
| d029: nbiot | 81.92 at 1924.4 | +0.35 | 3 -> 3 -> 4 of 4 | 1 -> 2 -> 4 of 4 | 0 -> 0 -> 3 | 3.56 -> 2.25 -> 1.47 |
| d030: nr_fr1_dl | 81.92 at 3783.9 | +0.31 | 0 -> 0 -> 1 of 1 | 0 -> 0 -> 1 of 1 | 0 -> 0 -> 1 | - -> - -> 0.88 |
| d032: nr_fr1_dl | 62.50 at 2489.8 | +0.27 | 1 -> 1 -> 1 of 1 | 1 -> 1 -> 1 of 1 | 0 -> 0 -> 1 | 2.48 -> 2.19 -> 0.33 |
| d035: p25_phase1 | 125.00 at 808.4 | +0.37 | 4 -> 5 -> 13 of 13 | 4 -> 4 -> 12 of 12 | 4 -> 4 -> 11 | 0.25 -> 5.21 -> 4.63 |
| pin_fm_broadcast: fm_broadcast | 62.50 at 119.0 | -0.32 | 0 -> 0 -> 17 of 17 | 0 -> 0 -> 1 of 1 | 0 -> 0 -> 17 | - -> - -> 0.30 |
| pin_lte_downlink: lte_downlink | 122.88 at 1990.0 | -0.10 | 3 -> 3 -> 6 of 6 | 3 -> 3 -> 6 of 6 | 0 -> 1 -> 5 | 2.53 -> 1.89 -> 1.63 |
| pin_nr_fr1_dl: nr_fr1_dl | 125.00 at 3826.0 | -0.13 | 0 -> 0 -> 1 of 1 | 0 -> 0 -> 1 of 1 | 0 -> 0 -> 1 | - -> - -> 0.62 |
| pin_p25_phase1: p25_phase1 | 122.88 at 867.2 | -0.12 | 1 -> 1 -> 10 of 10 | 1 -> 1 -> 8 of 8 | 1 -> 1 -> 10 | 0.26 -> 0.26 -> 0.88 |

**Together: 27 -> 31 -> 96 of 96 held, 17 -> 18 -> 55 of 55 confirmed, 8 -> 9 -> 86 within the first second.** One run each.

## 3. Box by box against file mode (last loop, 1x)

Boxes file mode labels at verified or confirmed ("own"), and those it labels as a guess:

| recording | tree | own: same / several named / another / none | guess: same / several / another / none |
|---|---|---|---|
| fm_wide50 | before | 694 / 0 / 0 / 92 | 139 / 0 / 0 / 93 |
| fm_wide50 | after | 728 / 0 / 0 / 58 | 168 / 0 / 0 / 64 |
| cell850_wide50 | before | 99 / 0 / 76 / 803 | 1 / 0 / 0 / 0 |
| cell850_wide50 | after | 122 / 0 / 0 / 856 | 1 / 0 / 0 / 0 |
| ism_wide200 | before | 368 / 159 / 40 / 17 | 273 / 72 / 48 / 798 |
| ism_wide200 | after | 397 / 140 / 42 / 5 | 1012 / 111 / 56 / 12 |
| ism100 | before | 764 / 127 / 75 / 8 | 454 / 158 / 103 / 11 |
| ism100 | after | 791 / 101 / 74 / 8 | 439 / 164 / 108 / 15 |
| lmr800 | before | 42 / 0 / 0 / 3 | 44 / 0 / 0 / 799 |
| lmr800 | after | 45 / 0 / 0 / 0 | 44 / 0 / 0 / 799 |
| fm_sweep | before | 537 / 0 / 0 / 60 | 26 / 0 / 0 / 11 |
| fm_sweep | after | 593 / 0 / 0 / 4 | 37 / 0 / 0 / 0 |
| lte700 | before | 72 / 0 / 0 / 1 | 99 / 0 / 0 / 0 |
| lte700 | after | 73 / 0 / 0 / 0 | 99 / 0 / 0 / 0 |
| d002 | before | 32 / 0 / 0 / 0 | 6 / 0 / 0 / 7 |
| d002 | after | 32 / 0 / 0 / 0 | 8 / 0 / 0 / 5 |
| d009 | before | 67 / 0 / 0 / 3005 | 581 / 0 / 0 / 160 |
| d009 | after | 267 / 0 / 0 / 2805 | 736 / 0 / 0 / 5 |
| d014 | before | 0 / 0 / 0 / 0 | 447 / 0 / 0 / 58 |
| d014 | after | 0 / 0 / 0 / 0 | 494 / 0 / 0 / 11 |
| d018 | before | 31 / 0 / 0 / 1104 | 4 / 0 / 0 / 229 |
| d018 | after | 980 / 0 / 0 / 155 | 157 / 0 / 0 / 76 |
| d024 | before | 779 / 0 / 0 / 90 | 0 / 0 / 0 / 0 |
| d024 | after | 869 / 0 / 0 / 0 | 0 / 0 / 0 / 0 |
| d029 | before | 561 / 0 / 0 / 1182 | 0 / 0 / 0 / 0 |
| d029 | after | 1124 / 0 / 0 / 619 | 0 / 0 / 0 / 0 |
| d030 | before | 1 / 0 / 0 / 3500 | 35 / 0 / 0 / 102 |
| d030 | after | 2739 / 0 / 0 / 762 | 137 / 0 / 0 / 0 |
| d032 | before | 202 / 156 / 60 / 1290 | 221 / 207 / 45 / 27 |
| d032 | after | 1602 / 56 / 16 / 34 | 320 / 147 / 32 / 1 |
| d035 | before | 336 / 0 / 0 / 19 | 33 / 0 / 0 / 386 |
| d035 | after | 353 / 0 / 0 / 2 | 317 / 0 / 0 / 102 |
| pin_fm_broadcast | before | 0 / 0 / 0 / 7 | 0 / 0 / 0 / 112 |
| pin_fm_broadcast | after | 7 / 0 / 0 / 0 | 110 / 0 / 0 / 2 |
| pin_lte_downlink | before | 18 / 0 / 0 / 587 | 0 / 0 / 0 / 52 |
| pin_lte_downlink | after | 410 / 0 / 0 / 195 | 52 / 0 / 0 / 0 |
| pin_nr_fr1_dl | before | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 1167 |
| pin_nr_fr1_dl | after | 0 / 0 / 0 / 0 | 1167 / 0 / 0 / 0 |
| pin_p25_phase1 | before | 89 / 0 / 0 / 0 | 66 / 0 / 0 / 100 |
| pin_p25_phase1 | after | 89 / 0 / 0 / 0 | 103 / 0 / 0 / 63 |


- On the 850 MHz look 76 boxes carried another family before, none do now.
- **Many "none" boxes are right.** File mode writes 856 boxes between 856 and 868 MHz as confirmed NR although it places the carrier at 869 to 883.6 MHz, and
  about 2,800 boxes between 64 and 100 MHz of `d009` as FM: one wide always-on track hands its label to every box inside it. Live mode leaves them
  open. This is a finding for phase 11A.
- LMR 800: the 799 guesses are the receiver's 1 MHz spur comb, a cross-track record live mode does not have.

## 4. What was built

**A. Channels under a box** (`nacw/pipeline/live_emitters.py`, new; PLAN 3.6 describes it).
- A tuned band whose records hold FM, TV, weather radio, P25, DMR, paging, LTE or NR gets a *cover* (columns boxes hold for a fifth of the last 2 s), a
  *scan* (averaged spectrum from the chunk spectra, 3 to 45 ms) and batched *searches*, all charged like other work.
- Cost per channel on the GPU: FM and P25 about 1 ms, LTE raster point 2 to 3 ms, NR window 55 ms. A measurement costs about 17 ms a box.
- **LTE's empty DC sub-carrier orders the raster.** Of 27 carriers in wide recordings, about 24 rank in the first 32 of 250 to 2,500 raster points, and those are searched
  first. A carrier with oscillator leakage stands out as well (the test takes the absolute difference).
- **Paid for** through `emitters._judge` with every channel listed so far times the looks taken: at least what file mode pays. Not paid for: a channel named by a box of its own (section 12).
- Boxes are explained as a piece of an emitter, or as a merged box of whose power one record's emitters hold half (`emitters.explain`). Both stay
  estimates; a waiting box is `sighted`, never above an open detection.
- Newcomers: every fiftieth merged box spot-checks one emitter under it; a narrow channel missed twice is searched for the other narrow waveforms.
- **What remains of `subchannels.py`:** boxes on for less than a fifth of the time, bands with a raster record not searched here (ISM), snippets. Under searched
  channels a split would list the same channels again.

**B. Order.** A cell is worth one channel plus one per MHz of covered band nothing explains yet, over its cost. Work that can only describe waits for a new
band's first searches. On the 850 MHz look the ten emitters of file mode are held after 0.50, 0.50 and 1.03 s; before, 7 or 8 of them after up to 4.7 s, and the NR and LTE carriers often not at all.

**C. Dense band.**
- LE data (`nacw/pipeline/accumulate.py`): a search analyses only new signal; the union is judged by the verifier's own `bound_events`. **The gain at 1x is within the noise**: 97
  and 98 of 100 with it, 96 and 98 without (two runs each, development tree).
- In spare time an LE channel is looked at again after 1 s, then less often. With unlimited time no channel of the pre-9L loop is missing; `main` at `7a60c59` already
  had none missing, so the loss 9L reported was closed before this package.
- Beacon probes: first probes for coexisting waveforms are batched and compete with searches by their real cost (their prior was ten times too high).
- 802.11b goes to the channel its beacons name. It changes little: most entries on odd channels are probe requests that name that very channel.

## 5. A stream that does not repeat (`--chain`, 1x and 2x, each against its own tree's drained reference)

| recordings | budget | channels, before -> after | loop / stream |
|---|---|---|---|
| 2.4 GHz 100 MSps, two days | 1x | 89 of 126 -> 90 of 128 | 1.21 -> 1.19 |
| | 2x | 107 of 126 -> 106 of 128 | 2.28 -> 2.02 |
| FM 50 MSps, 94 then 98 MHz | 1x | 8 of 20 -> 18 of 20 | 1.25 -> 1.29 |
| | 2x | 11 of 20 -> 20 of 20 | 1.75 -> 1.77 |
| 850 MHz 50 MSps | 1x | 10 of 15 -> 11 of 11 | 1.30 -> 1.02 |

- The dense band gains nothing here either.

- **This test found a loss the looped tables hid**: stations verified in the first look never settled after the retune, and their HD Radio was never probed. Fixed in
  `53c3d55` with a test; every table here was taken after the fix.
- The 850 MHz chain tests one recording only: the second (another day, 856.5 to 906.5 MHz) has no detector boxes.
- **A true steady state is still unmeasured.** It needs a masked 2.4 GHz recording of ten seconds or more.

## 6. What got worse, and what is open

1. **One pinned live replay fails; the pins are untouched.** `live_replay_fm.json` passes as pinned. `live_replay_fm_sweep.json` differs, on NumPy and CuPy alike, by 95.9 MHz only: new (verified, 10^-12) in `stations` and in
   `hd_radio_absent`. The review's own measurement finds the station on that recording.
2. **2.4 GHz at 100 MSps gains nothing from the design at 1x.** The warm-up fix alone reaches 97 to 98 with nothing due; the finished branch reaches 96 to 98 and ends with 34, 5 and 31 boxes undescribed in
   three runs, because first probes now compete with descriptions. It is not real time in any run at any budget.
3. **2.4 GHz at 200 MSps at 0.5x reaches 96 channels, against 95 before and 108 with the warm-up fix alone** (one run): the search above 2496 MHz takes budget from Bluetooth. At 1x the median time to a channel is
   also later (about 1.1 against 0.5 s), while more are reached (122 to 126 against 107 or 108).
4. 850 MHz is real time in three runs of three at 1x with the budget nearly used up (0.97 to 0.98), not in the single runs at 0.5x and 2x. About 3 s of the 5 go into describing 160 to 180 weak boxes no stage labels.
5. With unlimited time the 200 MSps ledger lacks BR/EDR on 2403, LE data on 2430 and 802.11b on 2437 and 2457 MHz, and has LE data on 2422 and 802.11b on 2442 MHz instead. Not traced.
6. Not built: NR windows in a better order (a C-band look needs up to 0.9 s to find its carrier); cheaper descriptions.

## 7. Live antennas

Still deaf. Start: X310 all eight port and band combinations; the N320 was claimed by somebody else, so I left it. End: N320 all eight (`claimed: False`), X310 five of eight
before the scan was cut off by a time limit. The X310 does not report a claim state. No capture was taken.

## 8. Suites

On `53c3d55`, which differs from the final commit by this report only (logs in `suites/`):

| suite | engine | result |
|---|---|---|
| fast suite | GPU on | 2,232 passed |
| nine real captures with the 100 MSps one | batch-cupy-device | 9 passed |
| four derived looks | batch-cupy-device | 4 passed |
| synthetic set, 189 captures | batch-cupy-device | 1 passed |
| live tests, both pinned replays, grouped ladder, emitters, live look | CuPy | 131 passed, **2 failed** (the pins) |
| live tests, both pinned replays | NumPy | 81 passed, **2 failed** (the pins) |

**Not run:** file mode on legacy, batch-numpy and batch-cupy with host stages (no file-mode code changed); the full negative sets; the live timings on NumPy.

On `eef6d22` (the fix of section 11; logs in `suites3/`):

| suite | engine | result |
|---|---|---|
| fast suite | GPU on | 2,242 passed |
| live tests, both pinned replays, the programme test, emitters, live look | CuPy | 114 passed, **2 failed** (the pins, section 6) |
| the same | NumPy | 111 passed, 3 skipped (GPU), **2 failed** (the pins) |

On `611dfe8` (named channels, section 12; the final code; logs in `suites6/`):

| suite | engine | result |
|---|---|---|
| fast suite | GPU on | 2,248 passed |
| live tests, both pinned replays, the programme test, emitters, live look | CuPy | 121 passed, **1 failed** (the sweep pin, 95.9 MHz) |
| the same | NumPy | 118 passed, 3 skipped (GPU), **1 failed** (the same) |

The file-mode suites were not run again: no file-mode module imports what changed.

## 9. Figures (opened)

`docs/figures/stages_live_{fm_wide50,cell850_wide50,ism_wide200}_1x.jpg`, before above after. They come from development runs at 1x just before `53c3d55`, not from the table's runs.
- FM: the merged box over 94.7 and 95.5 MHz turns from open to confirmed; HD Radio appears.
- 850 MHz: one NR and one LTE carrier hold 869 to 893.5 MHz, where before one undecided box waited.
- 2.4 GHz at 200 MSps: the NR carrier above 2496 MHz explains its boxes, about 1,200 of which were pending.

## 10. Files

New: `nacw/pipeline/live_emitters.py`, `accumulate.py`, `fm_programme.py`, `tests/test_live_emitters.py` (20 tests), `tests/test_fm_programme.py` (12). Changed: `scheduler.py`, `intake.py`, `ledger.py`, `replay.py`, `subchannels.py` (docstring),
`tools/evaluate_live_realtime.py`, `tools/plot_spectrograms.py` (7 lines: boxes explained by emitters), `docs/PLAN.md` 3.6. **No file of phase 11A was edited.** `live_emitters.py`
imports one private function, `emitters._judge`; a change of its signature breaks the live loop.

## 11. A weak station beside a strong one (after the review)

**What was wrong.** The level-only rule (`FM_SKIRT_HZ` 401 kHz, `FM_SKIRT_DB` 8) took any pilot that close to a much stronger station for that station's. File mode still uses it, so file mode still drops these stations.
A second cause hid behind it: a channel had to be stronger than both neighbours 200 kHz away, and 95.9 MHz lies below 95.7, which is only the slope of 95.5.

**What it does now.**
- `nacw/pipeline/fm_programme.py` (new, for either mode): both channels are cut from the search's window and demodulated, and their audio (300 Hz to 8 kHz) is correlated within 1 ms of zero lag, on the arrays' own backend.
- A find is dropped only when it carries the strong station's programme. An unclear value waits for the next, longer look; on the last look only a clear match is held against it.
- A neighbour that is only a strong station's slope no longer keeps a channel from being searched.

**Calibration**, four recordings of one site (24.576 and 50 MSps, two days, twelve stations):

| | 0.25 s | 0.5 s | 1.0 s |
|---|---|---|---|
| 66 pairs of unrelated stations, largest | 0.18 | 0.12 | 0.07 |
| 200 kHz beside 94.7 MHz (true skirts), smallest | 0.14 | 0.18 | 0.35 |
| 92.9, 93.3, 95.9 MHz against their strong neighbour, largest | 0.06 | 0.04 | 0.03 |
| "same programme" from | 0.20 | 0.12 | 0.08 |
| "own programme" below | 0.10 | 0.07 | 0.05 |

- **Limits of the test.** Beside weaker stations a skirt sinks into noise and reads like an unrelated programme, so the test answers only where a skirt can be heard. Two stations that carry one network's programme at the same moment would
  look like a skirt; none is in these recordings. The thresholds come from the recordings they were checked on, of one site.
- **Cost:** 2 ms and 8 ms per look on the GPU (one and two comparisons), 20 to 30 ms on the CPU, inside the charged search. A station already held is not compared again.

**Effect**, `53c3d55` against `eef6d22`, back to back in a quiet slot (CPU idle 86 to 90 %, no other GPU process):

| look | runs | channels of the reference | real time | loop / stream | stations gained |
|---|---|---|---|---|---|
| FM, 24.6 MSps (`fm_sweep`) | 3 | 19 -> 20 of 20 | 0 -> 3 | 0.14 -> 0.15 | 92.9, 95.9 |
| FM, 50 MSps (`fm_wide50`) | 3 | 17 -> 17 of 17 | 3 -> 3 | 0.51 -> 0.51 | none |
| three X410 looks (`d009`, `d014`, `pin_fm_broadcast`) | 1 each | 42 -> 42 of 42 | 0 -> 0 | 1.01-1.14 -> 1.03-1.07 | 96.3 on each |

No station was lost. 96.3 MHz on the X410 is one the 10W report lists as missed because it is "not a local peak". On `d014` the last channel came at 1.6 s instead of 1.0, on `pin_fm_broadcast` at 0.6 instead of 0.3.

## 12. A channel named by its own box does not pay for the search

**The rule** (the coordinator's decision): the search is paid for where the classifier chose to look. A channel counts as named when a detection's geometry admits the waveform there, the box is narrower than 1.5 channel steps, and
its centre lies within half a step of the channel. It is then judged with one trial. Channels from the cover, the spectrum or a merged box pay as before, and so do LTE and NR always. The entry's first attempt says
"named by its own box" or "channel inside boxes, N tried". One rule for FM, weather radio, TV, P25, DMR and paging; no threshold changed.

**Effect**, `eef6d22` against `611dfe8`, 1x, back to back in a quiet slot:

| look | runs | channels of the reference | levels and channels held | last channel, s |
|---|---|---|---|---|
| `fm_sweep` | 3 | 20 -> 20 of 20 | the same | 0.73 -> 0.73 |
| `fm_wide50` | 3 | 17 -> 17 of 17 | the same | 2.0 -> 2.0, 2.0, 2.5 |
| `lmr800` | 3 | 13 -> 13 of 13 | the same | 0.73-0.84 -> 0.73-0.82 |
| `d035`, P25 at 125 MSps | 3 | 12, 13, 12 -> 13, 13, 13 of 13 | one NB-IoT level varies from run to run | 3.9-5.3 -> 5.3 |
| `pin_p25_phase1`, 123 MSps | 3 | 10 -> 10 of 10 | the same | 1.0-1.2 -> 1.0-1.2 |
| `d009`, FM at 83 MSps | 1 | 17 -> 17 of 17 | 97.1 MHz new | 3.2 -> 3.2 |
| `d014`, FM at 61 MSps | 1 | 8 -> 8 of 8 | 97.1 and 98.9 MHz new | 1.8 -> 1.4 |
| `pin_fm_broadcast`, 62.5 MSps | 6 | 17 in 5 runs and 16 in one -> 17 of 17 in 6 | 101.5 and HD Radio 95.5 MHz: see below | 0.6 -> 0.5-1.2 |

The verdicts are the same on both. **The gate got slower where the mask flickers**, because every new narrow box is looked up: 0.39 -> 0.42 of the stream on `d009`, 0.35 -> 0.42 on `d014`, about 0.20 -> 0.23 on `pin_fm_broadcast`,
and on `d009` and `d014` 30 and 60 more boxes are left undescribed. The median time to label rises there too (0.51 -> 0.92 s and 0.31 -> 0.49 s, one run each). Hardly anything changes on the other looks.

**What to know**
- **P25 does not change, because no P25 channel is ever named at these rates.** A detector column is 24 kHz wide at 25 MSps and 49 kHz at 50 MSps; 1.5 P25 steps are 18.75 kHz. The rule can act on narrow channels only in looks of a few MSps.
- **On a flickering mask nearly every FM channel gets named.** The three X410 looks name 53 to 73 of about 100 FM channels, `fm_wide50` 49 and `fm_sweep` 17: slivers of the mask are boxes too. There the exemption is wide: with 70 channels and three
  looks at a bound of 10^-4, up to about 0.02 false stations per look are to be expected. Asking for a box that comes back in several frames would narrow it; not built.
- **97.1 MHz is new and unconfirmed** (both X410 looks come from one recording). It verifies at 10^-5.0 on half a second only because it does not pay. On the full second of that recording its pilot rises to 12.7 dB (10^-6.6, which would pass even paid),
  both halves show it, and it does not carry 96.7 MHz's programme (0.017). None of the four N320 recordings shows a pilot there (2 to 5 dB, as on empty channels). A weak station only the X410 heard, or a product of that receiver: open.
- **Naming first cost a station, and the pinned tests did not show it.** On `pin_fm_broadcast` the first version (`3bee212`) lost 101.5 MHz in 6 runs of 6, where the paid tree held it in 6 of 6. A channel was listed only when it was the
  peak of one scan's spectrum; naming moved the second scan from 0.30 to 0.45 s, and there 101.7 MHz reads 0.2 dB higher. A named FM channel is now searched unless a neighbour is 3 dB stronger, and of two finds one channel apart the one with
  the stronger pilot stands. 101.5 MHz is held in every run since; 98.9 MHz, a known station, is new on `d014`.
- **HD Radio on 95.5 MHz varies on that look, on both trees**: held in 5 of 6 clean runs before and 6 of 6 after, but in 3 of 6 after in an earlier set that shared the GPU. Its first probe, on 0.25 s, has 10^-5.1; paying for the 13 stations
  leaves 10^-3.97. The retry on the full 0.3 s has 10^-9.3 and always passes, but at 1x it can wait behind some 280 boxes to be described. Not changed.


## 13. The sweep pin (2026-12-23, after the owner's answer)

The failure of section 6, item 1 is closed. The owner approved the addition on 2026-12-23, and
`tests/data/live_replay_fm_sweep.json` now lists 95.9 MHz: verified in `stations`, with no RDS identity, and in
`hd_radio_absent`. The file was written from a run of `run_fm_sweep()` on this branch (NumPy backend); the run differs
from the old pin by those two entries and by nothing else. `tests/data/live_replay_fm.json` is unchanged: its test
passed as pinned throughout. Where sections 1, 6 and 8 say that a pinned replay fails, they describe the branch
before this commit.
