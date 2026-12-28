# The thorough file mode on the integrated tree (99 ids)

Branch `integ-thorough-2026-12-28`, from `integ-final-2026-12-28` at `0a80951`. NumPy engine only: nothing here ran on the device (owed: `<scratchpad>/thorough2/gpu_owed.sh`). Not pushed.
Scratch: `<scratchpad>/thorough2/`. The mode itself: `2026-12-27_phase23e_thorough_file_mode.md`.

## Results

@RESULTS@

## 1. The merge, and the default

`phase23e-thorough` `20ad460` merged as `a83ffb0`. Three files conflicted; in each both sides had added, neither had changed the other's rule:

| file | conflict | taken |
|---|---|---|
| `nacw/pipeline/emitters.py` | two imports in one place | both |
| `tools/wideband_looks.py` | options handed to the process of one look: the base's `--min-rate`, `--max-rate`; the branch's list `more` | the base's two, then `more` (it holds `--split-wide` already) |
| `docs/ANNOTATIONS.md` | a new section on each side at the end | both, the radiosondes first |

What merged without a conflict and still did not fit, because the tree has searches now that the branch did not know:

| what the tree has | what the comb did | now |
|---|---|---|
| satellite navigation searched box or no box (`emitters._buried`), without a note | asked the three ids a second time (8 to 60 times the cost of another id), and could have let them name a box | the search notes its channels; without the emitter search the comb asks them itself; they never go into the pool that names boxes |
| hoppers searched on every channel, box or no box (`UNBOXED`: the R900 and Gridstream meters, the oven) | asked them again at the pieces of each box, between their channels | not asked again |
| finds of one wide signal on neighbouring channels count once (`Verifier.same_within_hz`: the OcuSync downlink, Iridium) | would have listed each | the comb applies the same `_apart` once all channels of the id are in; Iridium is drawn at its bursts' own carrier, as in the search |
| levels by design (`ceiling`) | asked ids that cannot verify | section 3.2 |

One fault of the branch itself, found by a test on the larger family: under a time budget a waveform was missing from `unasked` when another search had asked *some* channel over the box. It is listed now, and is not called `refused`.

**The default is the base's.** Without the option, this branch against a copy of `0a80951`:

@EQUAL@

## 2. The bands the comb keeps out of

One table, `nacw/pipeline/limits.py`, read before an ask is planned:

| band | asked |
|---|---|
| 225-400 MHz | nothing |
| 960-1215 MHz | `dme`; `ssr_interrogation_1030` at 1030 MHz; `mode_s_adsb_1090`, `ssr_mode_ac_reply_1090` at 1090 MHz; `uat_978`, `uat_978_ground_uplink` at 978 MHz; nothing on another channel than its own |
| 1215-1400 MHz | nothing |
| 3450-3550 MHz | nothing beyond the default (which searches the block of `nr_fr1_dl`) |

An ask whose channel (the width of the emission) overlaps a band is dropped and counted: `band_limited` per waveform in `run.json`, `<id>:band_limit` in the box's `unasked`. Where the place of a channel would have to be looked for in the samples, the box counts as one
ask, and the samples are not read: a box is cut into pieces only outside the band.

**It was not only a matter of the records.** The check by planning alone (`Plan`) finds nothing in 3450-3550 MHz, because it looks at one of the four ways an ask is made. The other ways did go there, by the record `cell_3450_tdd`:

| way in | before | now |
|---|---|---|
| channels of the open and the explained boxes (`Plan.asks`) | none, by the records | none, by the table |
| seldom drawn stations and cells (`emitters.find_rare`) | the 5G block search on channels that boxes cover for less than a fifth of the time, which the default leaves out | dropped |
| a box on its own time (`own_time`) | the 5G block search on the samples of each run of boxes | dropped |
| the caps on tracks (600 measured, 400 tried), which the mode lifts | lifted there too | the default's caps stay for tracks that touch a band of the table |

Tests (`tests/test_thorough.py`, 19 cases, no samples: the made-up source raises when read): every ask planned by each way for boxes in, over and at the edges of each band, on two recordings a band, with the records as they are and with a record more that puts all 99 ids
there; a verifier with a fixed channel at 3500 MHz; UAT on a second channel; the caps. With the rule switched off 18 of them fail. Where the table allows an id it is still asked (all six are).

@LIMITRUN@

## 3. The forty-four ids

### 3.1 How each is asked, and what a channel costs

`centre_tolerance`: how far off the centre asked an emission may lie, as a share of the cut, measured as before (test transmitter, 20 dB, 6 cases, seven distances up to 0.3; and 20 more cases for eight of them): 0.25 where nothing is lost at 0.3, else a step of 0.05 or more
below the first loss. Seconds: one channel, one second of noise, one process.

| id | the comb finds its channels by | best level | tolerance | s |
|---|---|---|---|---|
@IDS@

### 3.2 Ids that stop at a best guess

`expresslrs_900`, `expresslrs_2g4` and `wireless_mic_uhf` have `ceiling == Level.CANDIDATE`: no answer of theirs can reach verified. **The comb does not ask them.** Nothing it could find would name a box, "asked, nothing shown" would be written as `refused` although the test may have
shown just what it can show, and each would take its share of W from the others. The box says `<id>:best_guess_only` in `unasked`, and is not told `refused` of them where the ladder asked. The best guess itself (`~ExpressLRS`) is made by the default as before.
The ids that have no check but can verify (`ceiling == Level.VERIFIED`: VOR, ILS, satellite radio, the DJI links, analogue video, the oven, LTE on unlicensed channels, in-ear monitors) are asked like any other, pay like any other, and stop at verified.

### 3.3 Known places without a box

@KNOWN@

### 3.4 The price

@PRICE@

## 4. False names with the option on

@NEG@

## 5. The stored looks

@LOOKS@

## 6. For and against making it the default

@DEFAULT@

## 7. Not done, not known

@OPEN@

## 8. Suites

@SUITES@
