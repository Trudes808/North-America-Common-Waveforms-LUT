# Phase 14N: 3450-3550 MHz named as unknown pulses; the NR sync block averaged over the recording

Branch `phase14n-nr-blocks` from `main` `b913d09`. Not pushed. 2026-12-23. Code: `0037244` (later commits hold pins, documents, a figure and this report).
Scratch: `/tmp/claude-1072903897/s/319337503655/scratchpad/p14n/` (`final/` the 61 wide looks, `synth/` the synthetic set).

## In short

- **Part A.** A burst in 3450-3550 MHz is `~pulses_3.45GHz_cellular_or_radar` now, "unknown pulses, potentially cellular or radar": a best guess, confidence 0.4, from the band and from
  being a burst. The record names no waveforms; no stage and no carrier search runs because of it. 928 boxes of the 61 looks carry it.
- **Part B.** Measured first: every carrier in 2496-2690 MHz already had a confirmed block. In 3700-3980 MHz one had none in the two N320 looks: SSB 3851.04 MHz. **Averaged over 1 s its block
  verifies in both recordings, with the same cell identity** (log10 Pfa -23.7 and -9.9, everything paid for). Built, for those two bands only.
- **61 looks, 60,960 boxes: 1,019 differ, all inside 3450-3550 MHz (938) or 3700-3980 MHz (81).** No CBRS box changed. No box lost verified or confirmed; 30 rose from open to verified.
- **One track row lost "confirmed"** (part A, section 1): it was confirmed by a decode inside 3450-3550 MHz, which no longer runs. The brief's two sentences exclude each other there.
- Adding the sums of |correlation|^2 over the periods, the obvious way, is wrong: it "verified" cells that are not there. Section 2.

## 1. Part A

**What changed.** `cell_cband_tdd` keeps 3700-3980 MHz. New record `pulses_3450`: tier C (stage 1 never labels a track from it), no waveforms, no OFDM descriptor, `band_guess: burst`.
`pipeline/leftovers.py` gives its label, how = "burst in a shared band", before the place where the cyclic prefix is measured. A width of 0.05 to 130 MHz and a length up to 7.5 ms are
allowed: the old lower limits (1 MHz, 25 us) were an NR carrier's. Also followed: the band plan in `docs/catalog/04_cellular.yaml` and the map made from it, `CORRECTIONS_APPLIED.md`
(C108), the C-band record's synthetic scene, `tools/survey_emitters.py` (it searched NR from 3450 MHz), `tools/unlabelled_account.py` (it measured open boxes there; now it counts them).
`tools/dev/check_catalog_coverage.py` holds only the ids of old corrections and needed no change. The sweep plan is as it was, 3500 MHz included.

**Boxes that lie in 3450-3550 MHz**, all 61 looks (four hold the band), `b913d09`'s stored runs -> `0037244`:

| old label | new label | level | boxes |
|---|---|---|---|
| ~cellular_TDD_C-band | ~pulses_3.45GHz_cellular_or_radar | best guess -> best guess | 882 |
| ~cellular_TDD_C-band/NR_TDD_30kHz | ~pulses_3.45GHz_cellular_or_radar | best guess -> best guess | 28 |
| signal | ~pulses_3.45GHz_cellular_or_radar | open -> best guess | 18 |
| ~cellular_TDD_C-band | signal | best guess -> open | 9 |
| ~cellular_TDD_C-band/NR_TDD_30kHz | signal | best guess -> open | 1 |
| signal; ~clock_interference | the same | the same | 467; 61 |

The 18 are bursts narrower or shorter than the old limits. The 10 had the label from their track, not from a burst of their own.

**The track.** `x410/x410_cbrs_3550_3404.24-3895.76MHz`, track 4 (29 boxes, 3490.6-3501.6 MHz): `cellular_TDD_C-band/NR_TDD_30kHz` confirmed -> `signal`. Its boxes were best guesses before and are now
(28 of 29). The confirmation came from the NR verifier and demodulator, tried because the old record named them. "No verifier and no demodulator is ever run for a box on account of
this record" and "no row may move from confirmed because of part A" cannot both hold for it; I followed the first. No pinned row is concerned.

**Side effects outside the band.** In the looks that hold both bands the NR search tries fewer windows (56 -> 52, 11 -> 7), so three carriers' bounds and bits rise by up to 0.7; no level moved.
In the band-only look-up test two of 150 CBRS draws, boxes across 3550 MHz cut by the capture's lower edge, no longer tie with the C-band record and read CBRS. No recorded box does that.

**Pins**: `tests/data/phase14n_changes.md` lists every row. One synthetic capture of 189 lay in the band and is drawn again in the C-band; the other 188 are byte for byte the old ones.

## 2. Part B

### What the stored runs hold (`b913d09`, each recording once)

| | 3700-3980 MHz | 2496-2690 MHz |
|---|---|---|
| boxes: confirmed / verified / best guess / open | 114 / 0 / 808 / 51 | 113 / 0 / 2,026 / 58 |
| carriers with a block (SSB, MHz), all confirmed | 3709.92, 3809.28; 3851.04 in the X410 look only | 2506.95, 2606.55 |
| best guess or open, inside a carrier that has a block | 752 / 0 | 2,010 / 0 |
| ... outside any carrier found | 56 / 51 | 16 / 58 |

- Outside, at 2.5 GHz: flooded boxes wider than the band, a few bursts at 2670-2690 MHz. In the C-band: all but the flooded ones at 3856-3920 MHz, whole-frame boxes up to 80 MHz wide among them.
- **What exists already.** `windows.py` runs stage 1 and the ladder on every window of a long recording and pays log10 K, but the NR verifier reads 0.1 s of each window and combines nothing across windows. The emitter
  search looks at the first 0.1 s only. Neither finds 3851.04 MHz in the N320 looks; the best five periods in a row there reach a per-block log10 p of -6 before any search is paid for.
- **Boxes inside a confirmed carrier that are still best guesses** (752 and 2,010): by the rules. "Piece of an emitter" is a best guess always, and a box takes a level only from its own events or
  as a slice of an always-on track; these are bursts without a block of their own. Left as they are.
- `x410_rt`, 2204-2696 MHz (the second detector geometry of a look counted above): 2606.55 MHz is confirmed on tracks and missing among the emitters, because boxes cover that band for less than 20 % of the time (`MIN_ON`) and it is
  not searched. 220 best guesses and 195 open boxes stay outside a carrier for that reason. Not changed.

### Why averages and not sums of energies

First try: fold |PSS|^2, then add the SSS and DM-RS energies over 48 periods against a Gamma tail. It gave log10 p = -64 one raster step beside the strong cell, -19 at 3768.96 MHz, and at
3851.04 MHz a wrong identity. Whatever repeats every 20 ms correlates a little with some sequence, every time alike, and the sum grows without end. Averaged in phase, 50 blocks are one block: its statistics are normalised over
its subcarriers, and a repeated something is one draw of the same Beta tails as noise. At some 400 raster positions of four recordings without a cell the lowest per-block log10 p is -5.2; -4 is asked after 72 candidates and all positions are paid for, some -8.

### What was built

- `nacw/core/nr/accumulate.py`: per raster position, the three PSS at 3.84 MSps folded at 5, 10, 20, 40, 80 and 160 ms (TS 38.213 clause 4.1) and 17 clock offsets (+-2 ppm) to choose 72 places; each averaged in phase, the phase line
  measured on the PSS alone; SSS and DM-RS of the average tested by the functions the ordinary search uses. Both halves of the periods must name the same cell; no credit is taken for that. Clauses are cited at the constants.
- Paid for: the 72 candidates, then every raster position. -4 or less verifies. **There is no decode, so it never confirms**: a box that only such a carrier fills is held at verified even where its track is confirmed.
- `NrFr1DlVerifier.verify_band`, the batched entry point: many positions share one transform, each result is independent of the others (tested for equality). `pipeline/emitters.py` `_nr_averaged` calls it on
  3700-3980 and 2496-2690 MHz, where boxes cover the band, beside no carrier already found, in recordings of 0.2 s or more (at most 1.3 s used). 30 kHz blocks only.
- Transmitter: `SYNTH.long_case`. At -8 dB the ordinary search finds none of 4 cases, the average all 4, down to -12 dB in 3 of 3 (log10 Pfa -16 or lower).
- Do not verify (`tests/test_nr_accumulate.py`): noise, zeros, repeated noise, LTE TDD, Wi-Fi OFDM at 20 / 40 / 80 MHz, pulses, a clock line, a spread-spectrum clock, the rasters beside a strong cell.

### What it gives on the recordings

| look | before | after |
|---|---|---|
| N320 3700-3900 MHz, 200 MSps | 3709.92, 3809.28 | and 3851.04 verified, log10 Pfa -23.7 over 115 positions |
| N320 3800-4000 MHz, 200 MSps | 3809.28 | and 3851.04 verified, -9.9 over 71 positions |
| the other looks of the two bands | | nothing new, nothing false |

Boxes in 3700-3980 MHz: 30 open -> verified, 21 open -> best guess, 27 best guesses with another reason, 3 `~clock_interference` -> `~cellular_TDD_C-band`. Open boxes in the two looks: 32 -> 0 and 21 -> 2.
Figure: `docs/figures/phase14n_cband_200M_before_after.jpg` (opened).

## 3. Timings

Quiet slot, GPU otherwise free, CPU 91 to 98 % idle, `b913d09` and this branch (`b6070b8`) in turn, three runs each: median (range), seconds, whole command. Peak device memory from one further run each
(CuPy's pool / taken from the device). 0 fallbacks.

| look | whole command | device memory, GB |
|---|---|---|
| X410 2404-2896 MHz, 491.52 MSps, 1 s | 30.2 (30.1-35.0) -> **36.2** (35.7-36.2) | 7.6 / 9.2 -> 9.1 / 11.1 |
| N320 3700-3900 MHz, 200 MSps, 1 s | 23.9 (23.8-25.7) -> **29.1** (29.0-29.3) | 6.1 / 8.5 -> 7.7 / 9.0 |

The search costs some 40 ms a raster position. The X410 look gains nothing for its 6 s: both its carriers were known.

## Proof

| run | commit | result |
|---|---|---|
| 61 wide looks against `b913d09`'s stored runs | `0037244` | 60,960 boxes, 1,019 differ as listed; 0 fallbacks |
| fast suite, GPU on | `fbc273c` | 2,421 passed (2,383 and 38 new) |
| fast suite, NumPy only | `aef76b4` | 2,119 passed, 302 skipped |
| nine captures and four derived looks: `legacy` / `batch-numpy` | `0037244` | 13 / 13 passed |
| ... `batch-cupy-device` | `fbc273c` | 13 passed |
| nine captures, `batch-cupy` (the derived looks have no such case) | `aef76b4` | 9 passed |
| synthetic set (`p14n/synth`): `batch-numpy` / device engine | `aef76b4` | passed / passed, 189 captures each |
| live-loop tests: CuPy / NumPy | `aef76b4` | 121 passed / 106 passed, 15 skipped |
| `tests/test_argus_*.py`, data ones included: GPU / NumPy | `aef76b4` | 52 passed / 41 passed, 11 skipped |
| `tests/test_nr_accumulate.py`, `tests/test_wf_nr_fr1_dl.py` with the data and GPU cases | `aef76b4` | 43 passed |

No file under `nacw/` changed after `0037244` but for one figure in a comment (`b6070b8`). Several suites ran side by side on a shared machine.

```
NACW_RECEIVER_PROFILES= NACW_BACKEND=cupy python -m tools.wideband_looks run --out <dir>
python <scratch>/p14n/cmp_boxes.py <scratch>/p13s/new <dir>        # counts; <scratch>/p14n/moves.py: old label -> new label by band
nacw synth --out <dir> --draws 3 --dur 1.0 --snr 10 30 --seed 1    # the synthetic set these pins need
```

## Worse, doubtful, not done

**Worse**
- File mode is slower on looks that hold one of the two bands (section 3), also where nothing is found.
- Three boxes on a steady clock line at 3864 MHz read as pieces of the new carrier. That is the existing order of the rules (a piece of an emitter before a clock line).
- The confirmed track of section 1. In 3450-3550 MHz a real cell is no longer told from a radar; that was the decision.
- **The shared synthetic set `phase2b/synth_new` no longer fits the pins** (one capture has another name). Use `p14n/synth` or generate a new one.

**Doubts**
- The recording of 2026-11-16 has another identity at 3851.04 MHz than the two of 2026-11-10, which agree. Another cell on the same frequency is likely; I cannot show it.
- The carrier's edges come from the spectrum as for every NR carrier: 3801-3900 MHz, though the boxes suggest 3840-3920.
- One real carrier in two recordings, both N320, is all the evidence from the air. At 491.52 MSps the search was tried on known cells only (2506.95 and 2606.55 MHz, both found, 156 positions).

**Not done**
- The live loop and the ARGUS plug-in: neither gives the new label (stage 1 does not know it, and `leftovers` is file mode's) nor averages. A burst in 3450-3550 MHz reads `signal` there.
- `docs/figures/phase11a_cband_200M_before_after.jpg` still shows the old label at 3400-3600 MHz; no figure of that band was drawn. Older reports are left as written.
- 15 kHz blocks in band n41, a combined PBCH decode over the periods, the full negative sets, the synthetic set on `legacy` and `batch-cupy`. No radio was used.

**Requests**
- Live loop: label an unexplained burst from a record with `band_guess`, as file mode does.
- `pipeline/cascade.py` prints "found inside the boxes" for source "search" only; the averaged carriers are counted in the total and not there.

**Notes**: no signal of 3450-3550 MHz was studied by any script of this package; the band was touched by the whole runs of the pipeline and by reading label columns. No safety stop, no refused action. Commits carry the session's attribution lines.
