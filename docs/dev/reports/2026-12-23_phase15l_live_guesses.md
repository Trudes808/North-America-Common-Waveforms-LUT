# Phase 15L: the last best guesses in the live loop and the plug-in

Branch `phase15l-live-guesses` from `main` `cb8f191`. Not pushed. 2026-12-23. Code: `866d635` (later commits hold the figure, PLAN 3.6 and this report).
Scratch: `/tmp/claude-1072903897/s/319337503655/scratchpad/p15l/`.

## In short

- **The live loop now gives file mode's last best guesses, by file mode's own functions.** On 15 wide looks the boxes file mode labels by its last rules carry the same label live: a line of the receiver or of
  a clock 98.6 % (12,471 of 12,652), a burst in a licensed or shared band 91 % (972 of 1,067). Before: 3 in all.
- **3700-3900 MHz at 200 MSps:** open boxes 78 -> 50 of 249. File mode leaves 0 because it averages the NR carrier there; the last rules alone cannot reach that (section 6).
- **File mode is unchanged:** 61 looks, 60,960 boxes, every column of every box equal to `p14n/final`; 0 fallbacks.
- **Nothing else changed in the live loop:** every entry equals `main`'s, field by field, the guess taken off (1,600 entries).
- **Snippets:** time-only ones get the rules where they cover the time; **frequency-mode ones, which ARGUS sends today, get none**, because they do not hold what the rules need.
- **At 1x no channel is lost and the median time to a channel is unchanged**, but a loop that is at its limit never gets to the guesses: on 3700-3900 MHz none in 3.4 s. `guess_min_share` (off) lets them in; I recommend 0.05.
- The price: a guess is an entry's, so 591 boxes file mode leaves open inherit one.

## 1. What was built

`nacw/pipeline/live_guesses.py` (new, mixed into `LiveClassifier`). The rules themselves are file mode's: `label_open` was cut into `artefacts.question` (could a rule name this box,
is it worth measuring), `measure_boxes` and `artefacts.answer`; `label_licensed` into `leftovers.guess`, `prefix_sigmas` and `named`. File mode and the live loop call the
same functions; no threshold and no rule exists twice.

**An entry, not a box.** An entry's two newest boxes are measured, and up to four when the two do not agree, each once (then one more every 10 s). A line, or a burst in a licensed band, must explain at least half of them: the measure
`track_artefact` uses for a track. Stage 1's guess is withdrawn only when all of them are noise. The label goes to the entry with the rule's `how` and evidence text, at most a
best guess; earlier and later boxes of that shape carry it, the later ones for nothing.

**Which states are read and written.**

| entry | rules |
|---|---|
| parked, or settled on stage 1's word alone; no waveform; no sub-channel | asked |
| pending, and no stage has anything to test on it (it waits for a measurement that can only describe) | asked; the measurement still comes, then asked again |
| pending otherwise (waits for a search, an attempt, a longer window) | not asked |
| named by a verifier or demodulator, now or before | never touched |

A guess writes label, record, level, confidence, `how` and `evidence`; what the stages had left moves to `Entry.was`. **The loop goes on deciding by what the stages said** (`Entry.stage_level`): ranking at
the gate, folding into a carrier, splitting, spot checks and the novelty test treat a guessed unknown as the unknown it was. A detection with new parameters opens a new
entry through the spot check, as before; a stage's result replaces the guess.

**The average is what the look has shown so far** (`artefacts.Growing`, on the device).
- First after 0.25 s, then each time that time has doubled (0.5, 1, 2 s), at last every 4 s; older signal fades, 8 s are remembered.
- 0.25 s because 32 half-overlapping transforms of file mode's length (2^19) need that long at 50 MSps, and because file mode's rules are tested on recordings of that length.
- Each time 32 transforms are added, weighted by the time they stand for. With every new average all entries of the look are asked again from their stored measurements, without IQ; a
  label the longer average does not bear is taken back.
- Not the band scan's chunk spectra: they have no window, and a strong line's side lobes would be read as lines.

**Causal.** No sample past the time reached is read (tested by a spy on the reader). A box is measured when the signal just after it is there, as file mode needs it: milliseconds later.

**Order and cost.** Behind stage work, searches, first probes and splits; before the measurements that can only describe, which cost ten times as much and whose results it does not need, and, as they do, before repeated probes. All of it is charged,
in `seconds["guesses"]`. An item is one average or a batch of at most 128 boxes, sized by half the credit at learned costs; it starts when the credit is twice what it should cost. Device memory: 0.4 GB for a batch of box spectra, 128 MB for the cuts
of the prefix test, 8 MB per look for the average.

**The prefix test on the device** is one kernel for all bursts (`leftovers.prefix_sigmas`); every phase of every burst is a serial sum over its own samples. NumPy is `prefix_sigma`, unchanged.

## 2. Snippets

The stream fills what was not delivered with noise, so its spectra must not be read for this. `SnippetStream` now says what it holds of the whole band (`holds`, `held_runs`) and refuses to read
anything else (`read_rows` raises).

| rule | time-only snippets | frequency-mode snippets |
|---|---|---|
| 1, a line | yes, where whole-band snippets cover 75 % of the time; below that only a line on the tuned frequency that holds the box's power | no |
| 2, licensed band | yes, for a box whose snippet goes on before or after it | no |
| 3, noise | yes, where both conditions hold | no |

- **Why 75 %.** Snippets of a band that is quiet most of the time exist only while something is on: every burst on a clock's frequency would look like a steady line. A line 20 dB up that is off for a
  quarter of the time just fails file mode's own test of steadiness.
- **A step in power nobody saw** counts as a possible burst for a line, and as no burst for a licence.
- **Why nothing in frequency mode.** The snippet holds neither the band beside its box (the noise floor) nor the time around it (the step), and what folds in from 1.3 MHz around can be a line.
  A full-rate snippet of one box in the middle of the band is not taken for a whole-band one: it was low-passed.
- The message does not say which radio it is. `StreamLoop(receiver={"core:hw": ...})` does; without it the site's clocks and the radio's usable band are unknown and only the property rules work.
- Tests: for each mode a steady emission and bursts in a licensed band, cut out exactly. Nothing is labelled; with a reader that returns zeros instead, the same scene is labelled, so the test would see it.

## 3. Live, before and after

`main` against this branch, each look replayed through the live loop with 1000 x real time and as much credit as it wants, on a clock that counts calls (`p13s/vclock.py`'s idea, with a step of 1/256 s so that
sums of it are exact). Boxes are those of the last loop.

**Entries: every field of every entry equals `main`'s, a guess taken off, on all 15 looks (1,600 entries).** Of the 32,579 detections not under a guess two differ: they lay under a guessed entry that a
confirmed NR carrier took in later, and follow it to the carrier; in `main` they stay `signal` for ever.

| look | MSps | loops x s | open boxes, before -> after | entries named: line / band |
|---|---|---|---|---|
| **3700-3900 MHz** | 200 | 2 x 1.0 | 78 -> 50 of 249 | 1 / 10 |
| 3800-4000 MHz | 200 | 2 x 1.0 | 15 -> 9 of 261 | 0 / 6 |
| **X410 1254-1746 MHz** (the most artefact boxes in file mode) | 491.52 | 2 x 1.0 | 5,548 -> 115 of 5,550 | 42 / 0 |
| X410 5054-5546 MHz | 491.52 | 2 x 1.0 | 1,481 -> 255 of 2,164 | 18 / 0 |
| **2387-2487 MHz** (dense) | 100 | 4 x 0.5 | 112 -> 87 of 1,969 | 3 / 0 |
| **FM 69-119 MHz** | 50 | 4 x 0.5 | 805 -> 805 of 1,715 | 0 / 0 |
| 850-900 MHz | 50 | 4 x 0.5 | 1,472 -> 186 of 1,615 | 134 / 1 |
| 814-876 MHz, November 3 | 61.44 | 4 x 0.5 | 1,540 -> 48 of 2,493 | 155 / 0 |
| 814-876 MHz, November 10 | 61.44 | 2 x 1.0 | 668 -> 115 of 1,339 | 41 / 0 |
| **derived, 3763-3888 MHz** (off centre) | 125 | 3 x 0.3 | 337 -> 221 of 1,598 | 3 / 30 |
| **derived, 806-929 MHz** (off centre) | 122.88 | 3 x 0.3 | 730 -> 704 of 1,035 | 6 / 6 |
| 3400-3600 MHz | 200 | 2 x 1.0 | 611 -> 73 of 611 | 6 / 63 |
| 3525-3725 MHz | 200 | 2 x 1.0 | 422 -> 106 of 780 | 1 / 29 |
| X410 3404-3896 MHz | 491.52 | 2 x 1.0 | 1,981 -> 51 of 2,039 | 32 / 24 |
| X410 3404-3896 MHz, second detector geometry | 491.52 | 2 x 1.0 | 1,470 -> 900 of 1,655 | 27 / 11 |

Of the last four only label and level columns were read. No stage-1 guess was withdrawn on any look (rule 3; below).

### Parity with file mode

What the live loop's last loop says of the boxes file mode's last rules label (the derived looks: file mode run on this branch; the others: `p14n/final`):

| look | rule 1: same / another / none | rule 2 | rule 3 | open in file mode: open / named live |
|---|---|---|---|---|
| X410 1254-1746 | 5,281 / 0 / 1 | - | - | 112 / 79 |
| X410 5054-5546 | 1,174 / 0 / 0 | - | - | 235 / 60 |
| 2387-2487 | 22 / 3 / 0 | - | - | 67 / 177 |
| FM 69-119 | - | - | - | 731 / 11 |
| 850-900 | 1,085 / 43 / 3 | - | - | 182 / 178 |
| 814-876, November 3 | 1,891 / 56 / 9 | 0 / 1 / 0 | 0 / 1 / 0 | 39 / 103 |
| 814-876, November 10 | 897 / 44 / 1 | - | 0 / 3 / 0 | 114 / 18 |
| derived 3763-3888 | 5 / 1 / 0 | 75 / 12 / 3 | - | 217 / 108 |
| derived 806-929 | 8 / 1 / 2 | 7 / 0 / 7 | 1 / 9 / 0 | 652 / 42 |
| 3400-3600 | 108 / 0 / 1 | 385 / 0 / 2 | - | 70 / 45 |
| 3525-3725 | 37 / 0 / 0 | 219 / 0 / 4 | - | 102 / 60 |
| 3800-4000 | - | 2 / 0 / 0 | - | 2 / 0 |
| X410 3404-3896 | 1,557 / 0 / 7 | 262 / 52 / 3 | - | 31 / 15 |
| X410 3404-3896, second geometry | 406 / 4 / 5 | 22 / 2 / 9 | - | 751 / 59 |
| **all** | **12,471 / 152 / 29 (98.6 %)** | **972 / 67 / 28 (91 %)** | **1 / 13 / 0** | **3,305 / 955** |

Why they differ:
- *Rule 1, another* (152): 108 carry another last guess, nearly all the other of the two clock labels, because two kinds of line share a footprint; 44 lie on a channel or carrier a stage confirmed.
- *Rule 1, none* (29): 25 of entries whose measured boxes were mostly not explained; 4 of entries still waiting for an attempt.
- *Rule 2, another* (67): 54 of entries most of whose boxes a clock line explains (51 of them CBRS boxes on one X410 look); 13 carry a stage's result.
- *Rule 3* (14 boxes in all): 9 lie on a confirmed channel, 4 under a clock line. **So rule 3 is proven by its tests only**: no entry of these looks held noise and a stage-1 guess and nothing else.
- *Open in file mode, named live* (955): 591 inherit a last guess, 364 a stage's result or stage 1's guess. **The 591 are the price of deciding per entry**: file mode measured each of them by itself and
  found the rule not met.
- **3700-3900 MHz is not in the table because file mode's last rules label nothing there**: since phase 14N the averaged NR carrier at 3851 MHz explains those boxes first. The live loop does not average, so there 25 of
  file mode's "pieces" are `~cellular_TDD_C-band` by the band's licence, the same label, and 3 are `~clock_interference` (item c). Of the 50 that stay open 25 are as long as
  the frame, longer than any TDD burst, so the rule rejects them; 17 had stage 1's guess from their track in file mode before the averaging, and the live loop has no tracks; 8 were open in file mode then too.
- On the X410's second geometry 66 boxes that file mode gives to an NR carrier (47 of them as slices of a confirmed always-on track) are `~clock_interference` live, `signal` before.

![before and after](../../figures/phase15l_live_cell850dl_50M_before_after.jpg)

850-900 MHz, seven frames, opened. Orange: the clock lines and the comb; the grey block at 860-867 MHz is what no rule explains.

### Cost

`tools/evaluate_live_realtime.py`, real clock, 10 loops, `main` and this branch in turn inside a quiet slot, CPU 94 to 99 % idle, no other GPU process, warm device. Three runs each at 1x, one at 4x. Each cell: before -> after.

| look | budget | channels reached | median time to a channel, s | loop / stream | seconds of last guesses, of 5.0 | overruns (seconds) | deferred | undone at the end |
|---|---|---|---|---|---|---|---|---|
| FM 69-119 MHz | 1x | 17 -> 17 of 17 | 0.25 -> 0.25 | 0.42, 0.42, 0.41 -> 0.45, 0.47, 0.45 | 0.12 | 4, 7, 5 (0.6) -> 5, 5, 6 (0.6) | 28, 21, 24 -> 30, 30, 28 | 0 -> 0 |
| 850-900 MHz | 1x | 11 -> 11 of 11 | 0.25 to 0.28, both | 0.91, 0.93, 0.91 -> 0.97 | 0.54 to 0.58 | 15, 20, 17 (2.0 to 2.1) -> 19, 20, 18 (2.0 to 2.3) | 51, 50, 51 -> 55, 57, 59 | 0 -> 0 |
| 814-876 MHz | 1x | 12 -> 12 of 12 | 0.31 -> 0.31 | 0.99, 1.01, 1.00 -> 0.97, 1.00, 1.02 | 0.45, 0.38, **0** | 8, 12, 11 (1.3 to 1.7) -> 12, 11, 10 (0.8 to 1.4) | 90, 77, 88 -> 99, 86, 105 | 94, 60, 97 -> 126, 96, 146 |
| 2387-2487 MHz | 1x | 119, 119, 117 -> 121, 117, 118 of 124 | 0.24 to 0.37, both | 1.04, 1.00, 0.99 -> 0.99, 1.01, 1.04 | 0.07 to 0.09 | 24, 28, 27 (3.3) -> 21, 23, 23 (2.6 to 3.5) | 32, 16, 26 -> 46, 31, 25 | 0 -> 0 |
| 3700-3900 MHz | 1x | 2 -> 2 of 2 | 0.39 -> 0.39 to 0.40 | 0.91, 0.90, 0.95 -> 0.97, 0.98, 0.94 | **0** (of 3.4) | 4, 6, 8 (0.3) -> 5, 7, 9 (0.3) | 103, 102, 98 -> 101, 101, 97 | 12 -> 12, 11, 12 |
| FM / 850 / 814 / 2387 / 3700 | 4x | the same | the same but 3700: 0.13 -> 0.14 | 0.69, 1.23, 1.87, 1.78, 3.59 -> 0.77, 1.42, 1.88, 1.82, 3.48 | 0.20, 0.84, 0.82, 0.16, 0.13 | 0, 4, 7, 20, 5 -> 0, 6, 9, 17, 5 | 2, 10, 26, 6, 67 -> 2, 10, 30, 10, 72 | 0, 0, 0, 0, 1 -> the same |

- **No channel is lost and the median time to one is the same.** The last channel came later in 2 of 15 runs (814 MHz: 1.7 s, else 1.4; FM: 2.0 s, else 1.5). Dropped items: 0 in every run, before and after. Overruns are as many as before within the scatter, but 4 or 5 of the some 15 items on the 850 MHz look do overrun
  (an item takes up to 0.14 s).
- **Cost:** an average with its lines 45 to 90 ms, three in the first two seconds and then one every 4 s; a box 1 to 1.5 ms. On the look with most artefact boxes for its rate that is 11 % of the stream for 260 labels, on FM 2 % for nothing (its
  112 unknowns are nameless to every rule, and the average must be made to know that).
- 814-876 MHz ends with more boxes undescribed (94, 60, 97 -> 126, 96, 146): the guesses go before the descriptions.
- **When the first last guess comes at 1x:** after 0.7 s (nothing to name) on FM, 1.6 s at 850 MHz, 3.7 and 4.1 s and once not in 5 s at 814 MHz, 4.1 to 4.6 s at 2.4 GHz, **never in 3.4 s at 3700 MHz**: these loops have no
  time to spare.
- **With `guess_min_share=0.05`** (one run each): 3700 MHz gets its first at 1.8 s and names 6 of 7 entries for 0.07 s of work, 814 MHz at 0.8 s, 850 MHz at 1.3 s. Channels reached are the same; the last one at 814 MHz came at 1.9 instead of 1.4 s.
- **Peak device memory** (CuPy's pool at the end of the replays of this section, `main` -> this branch): largest 8.5 -> 8.7 GB (X410 3404-3896 MHz); largest rise 0.8 GB (814-876 MHz, 2.6 -> 3.4).

## 4. The plug-in

`tools/evaluate_argus_snippets.py`, 1000 x, call-counting clock, two loops, `main` against this branch; "recorded" is the sink's own frequency-mode output, "time-only" is cut from the recording in memory. The tool now tells the
loop which radio it was.

| look | way | channels held (confirmed), before = after | open boxes, before -> after | last guesses on boxes | share of the time held |
|---|---|---|---|---|---|
| 814-876 MHz, 61.44 MSps | band | 20 (13) | 1,420 -> 280 | 2,030 clock | 1.00 |
| | recorded | 15 (11) | 1,532 -> 1,532 | none | 0 |
| | time-only | 22 (13) | 2,207 -> 2,066 | 138 licensed band | **0.63** |
| 3700-3900 MHz, 200 MSps | band | 2 (2) | 46 -> 36 | 10 licensed band | 1.00 |
| | recorded | 2 (2) | 50 -> 50 | none | 0 |
| | time-only | 2 (2) | 44 -> 28 | 12 licensed band, 4 clock | 0.86 |
| 2387-2487 MHz, 100 MSps | band | 108 (106) | 406 -> 352 | 52 clock | 1.00 |
| | recorded | 109 (108) | 404 -> 404 | none | 0 |
| | time-only | 111 (108) | 438 -> 384 | 52 clock | 0.88 |

- **Frequency mode gains nothing** (section 2). It is the mode ARGUS runs in today: open bursts there stay open.
- Time-only snippets give what the band gives where they cover the time. At 814-876 MHz they cover 63 %: no line can be called steady, and 2,000 clock boxes stay open.
- Entries equal `main`'s in all nine runs but one: in the recorded 2.4 GHz run two entries differ in the last digit of a measured number. `main` against itself differs there in four (the stream adds overlapping snippets with atomic
  additions, whose order varies).

## 5. The small items

**a. `nacw live --ledger-in`.** Reproduced first, in a test and with the command on a recording (`KeyError: 'E000001'` in `_attempt`). An entry that was being worked lost its samples and measurements with the process. The plug-in
already dropped those not verified (they come back with their next detection) and kept the verified ones waiting for a longer search; that rule is `Ledger.resume()` now and `LiveClassifier` applies it to any ledger it is given. Stream time goes on
from the saved ledger's end.

**b. The emitter line** now reads, for example, "3 emitters (1 found inside the boxes, 1 more by averaging over the recording, ...)" (`cascade.how_found`).

**c. Pieces of an emitter that lie on a clock line** (measured, nothing changed). `p15l/linebox.py`: the average of each look and `explains` on its boxes. Four looks hold 3450-3550 MHz and were not opened: their 316 narrow pieces are counted by
their columns only.

| | boxes |
|---|---|
| labelled as a piece of an emitter, 61 looks | 3,454 |
| of these at most 15 MHz wide, in the 57 looks opened | 2,902 |
| ... with a named line in the box | 815 (NR 553, LTE 253, ATSC 9) |
| ... and rule 1 would name the box | **176 (LTE 107, NR 69)** |

| look | carrier | on a named line | rule 1 would name |
|---|---|---|---|
| 2107-2157 MHz, 50 MSps (two recordings) | LTE | 229, 24 | 87, 20 |
| 2350-2550 MHz, 200 MSps (two recordings) | NR | 147, 188 | 58, 3 |
| 3700-3900, 3800-4000 MHz, 200 MSps | NR | 44, 33 | 3, 1 |
| X410 second geometry: 2404-2896, 2204-2696, 354-846 MHz | NR; ATSC and NR | 77, 58, 15 | 3, 1, 0 |

With the profiles in `docs/dev/wideband/receivers` the numbers are the same; 46 of the 58 are then the receiver's own line instead of a clock's.
*Recommendation:* let rule 1 go first only for a carrier that was verified by averaging alone, and leave confirmed carriers as they are. Of the 176 only the 4 in the two C-band looks were the reason for the question. The LTE ones lie inside a
carrier that is always on, where every box is "quiet" and a line has to stand out of the carrier itself: whether those lines are clocks or the carrier's own was not studied.

## 6. Item d: averaging the NR block in the live loop (not built)

- **IQ held.** The loop holds 5 s of the band (recording or ring buffer), so the 1 to 1.3 s `search_band` needs are there. Snippets: only time-only ones in a band that is on all the time.
- **Memory.** One second of a 100 MHz cut is about 1 GB and its transform as much again (the module's own figure: 1.6 GB for 1 s at 50 MSps), plus 0.6 GB for the position in work. Keeping the folds instead and adding to
  them as time passes would need, per raster position, three PSS x 17 clock offsets x 315 ms of periods at 3.84 MSps: about 250 MB. So: recompute on the held signal, not accumulate.
- **Cost.** About 40 ms a raster position (phase 14N), 1.44 MHz apart: 2.8 s for 100 MHz of the C-band, once. At 1x that is more than the band has to spare in its first seconds; in batches of
  4 to 8 positions (0.2 to 0.3 s, most of it the shared transform) it fits between other work.
- **Place in the order.** A second kind of NR `Spot` in `live_emitters.py`, listed when the ordinary windows of a covered stretch were looked at twice without a cell: class 1.2, behind first looks and attempts,
  before repeated probes and before descriptions; worth 1 + the MHz nothing explains, at a chance of some 0.1. Again only after `resweep_after_s`.
- **Bound.** `verify_band`'s bound plus every position listed so far, as `_emit_work` pays. Verified at most; it has no decode.
- What it would bring: on 3700-3900 MHz the open boxes of section 3 are whole-frame boxes of that carrier, which no last rule can name.

## 7. Proof

| run | commit | result |
|---|---|---|
| 61 wide looks against `p14n/final` | `bb746b5` | 60,960 boxes, every column equal; 0 fallbacks |
| fast suite: GPU on / NumPy only | `866d635` | 2,457 passed / 2,153 passed, 304 skipped (`main`: 2,421 / 2,119 and 302) |
| nine captures and four derived looks: `legacy` / `batch-numpy` | `3eb9d0b` | 13 / 13 passed |
| ... `batch-cupy-device` | `4182386` | 13 passed |
| nine captures, `batch-cupy` | `866d635` | 9 passed |
| synthetic set (`p14n/synth`): `batch-numpy` / device engine | `bb746b5` / `866d635` | passed / passed |
| live-loop tests, `test_live_emitters.py` and the new file included: CuPy / NumPy | `866d635` | 177 passed / 160 passed, 17 skipped |
| `tests/test_argus_*.py`: GPU / NumPy | `866d635` | 52 passed / 41 passed, 11 skipped |

The live comparisons of sections 3 and 4 ran on `4182386` and `866d635`, which differ only in how much credit an item waits for (there the credit is unlimited). After `3eb9d0b` only `scheduler.py`, `ledger.py`, `live_guesses.py`,
`tools/evaluate_live_realtime.py` and tests changed: nothing file mode runs. Suites ran side by side with another package's on a shared machine.

Tests new here: `tests/test_live_guesses.py` (34), one in `test_live_scheduler.py` (item a: it failed with the KeyError before the fix), one in `test_emitters.py` (item b).

```
# scratch = /tmp/claude-1072903897/s/319337503655/scratchpad ; p15l/run.sh main|dev runs the project's Python in that tree on the GPU
python -m tools.wideband_looks run --out p15l/final        # NACW_RECEIVER_PROFILES= NACW_BACKEND=cupy
python p13s/cmp_boxes.py p14n/final p15l/final             # file mode, every box
p15l/run.sh main p15l/live.py p15l/v5/main <look id> --loops 2 --whole      # one look, call-counting clock; the list: p15l/looks3.sh
p15l/run.sh dev  p15l/live.py p15l/v7/dev  <look id> --loops 2 --whole
python p15l/cmp.py p15l/v5/main p15l/v7/dev                # entries equal, a guess taken off; parity by rule and why
python p15l/tab.py p15l/v5/main p15l/v7/dev                # the tables of section 3
p15l/run.sh main|dev p15l/vclock.py --out p15l/sn2/main|sn7/dev --select ... --ways band recorded time_only ; python p15l/ledcmp2.py p15l/sn2/main p15l/sn7/dev
bash p15l/timing4.sh ; python p15l/rtab.py rt4            # section "Cost" (p15l/rt/main1 holds the reference channels)
p15l/run.sh dev p15l/linebox.py                            # item c
```

## 8. Worse, doubtful, not done

**Worse**
- **591 boxes that file mode leaves open inherit a guess** (section 3), and 80 that it gives to an NR carrier are called a clock line on two X410 looks.
- At 1x the 850 MHz look uses 0.97 of the stream (0.91 to 0.93 before), and the 814 MHz look ends with some 40 more boxes undescribed.
- The live loop costs a little on bands where no rule can name anything (FM: 0.12 s in 5).
- `nacw live --ledger-in` drops unverified entries that were being worked, with their counts (item a), as the plug-in did already.

**Doubts**
- **At 1x a saturated loop gives no last guesses at all.** The order is the brief's: behind every search and attempt. On 3700-3900 MHz (this very look) the loop never gets to them in 3.4 s of stream. `LiveConfig.guess_min_share` (new, 0 by
  default) lets them have a share of the budget whatever else is due; 0.05 was tried (section 3, Cost). Whether an early guess is worth a slightly later confirmation is the owner's choice.
- Two boxes decide for an entry. A footprint that a burst and a clock line share gets one label, the one its newest boxes show.
- 75 % of the time held (section 2) is a limit derived from file mode's constants, tested on one synthetic scene and three recordings.
- Rule 3 withdrew nothing on any recording: tests only.
- Replays repeat a recording, so an average over several loops sees the same signal again: steadiness beyond the recording's length is not tested by them. The one test of a line that ends is synthetic.
- The receiver is taken from the first recording's metadata of a look, or from what the caller of the plug-in says. `nacw argus-follow` has no option for it yet.

**Not run:** the full negative sets; the synthetic set on `legacy` and `batch-cupy`; a source that is a bare `Channelizer` (it has no raw samples to average, so it gets no last guesses); a live radio.

**Requests**
- `tools/plot_spectrograms.py` (live panels) draws every box of a parked entry grey, also when it carries a last guess: it should colour by the entry's level.
- `nacw/pipeline/emitters.py`: item c, if the recommendation is taken.
- ARGUS: a frequency-mode snippet with a few milliseconds of lead-in and lead-out and the band's noise floor in its message would allow rule 2 there.

**Notes.** 3450-3550 MHz: no sample of that band was opened, cut, plotted or measured by any script of this package; the four looks that hold it were replayed whole by the live loop and by file mode, and their label, level and rule columns
counted. No figure of them was made. No safety stop. One action was refused by the session's permission check: stopping a queue of my own runs, whose processes I had looked up by name. I let the queue finish. No radio was used.
Commits carry the attribution lines the session gave.
