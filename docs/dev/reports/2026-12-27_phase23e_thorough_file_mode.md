# Phase 23E: a thorough file mode

Branch `phase23e-thorough` from the head of phase 21T (`3106819`). Scratch: `<scratchpad>/p23e/`.

## Results

`nacw classify --thorough` asks every built waveform a box could be, on every channel of it the box touches, and says per box what it asked. The default is unchanged. All figures: NumPy engine, branch of this report.

**What it finds more** (default > thorough)

| set | what is counted | default | thorough |
|---|---|---|---|
| 30 synthetic captures, boxes 5 x too long and 4 x too wide | waveforms, of the six with real frames, that verify | 2 as the brief counts; UAT too, by the emitter search | **6 of 6** |
| T-PRIME, 802.11ax presented at 2.4 GHz | files confirmed | 0 of 100 | **100 of 100** |
| LoRaIQ, presented at 915 MHz | frames named, of the 273 that verify when asked directly | 156 | **267** |
| LTE companion set at 2155 MHz, bursts of 20 ms, 4 SNRs (+6 to +36 dB) | boxes named `lte_downlink`, of the 16 whose carrier lies on LTE's 100 kHz raster there | 0 | **16** |
| stored look 2387-2487 MHz, 100 MSps | boxes confirmed / verified | 876 / 70 | **1,035 / 91** |
| the same | tight boxes confirmed / verified | 2,728 / 166 | **3,452 / 298** |
| 2350-2550 MHz, 200 MSps | boxes confirmed / verified | 549 / 55 | **685 / 111** |
| the same | tight boxes confirmed / verified | 2,224 / 154 | **2,941 / 323** |
| the other 14 stored looks | boxes confirmed | 1,536 | 1,537 |

The six LoRa frames still missing are not in their box: asked directly, the verifier found another frame of the same recording.

**What it costs.** The 16 stored looks took 76 min before and 103 min with the option (one process each, on a shared machine: the times are good to about a third). The comb is cheap where bands are narrow-band or cellular and costs most at 900 MHz and 2.4 GHz.

**What it gets wrong.** No name at verified or confirmed on 3,536 boxes of signals that are not in the library and 3,007 boxes of recordings with nothing on the port, default or thorough. On the stored looks no verified or confirmed name was lost and no level fell.

![Wi-SUN frames in wide boxes](../../figures/phase23e_wide_boxes.jpg)

*Synthetic. All eight boxes on the left were open in the default.*

## 1. Design (1.1 to 1.5 written before any code; where the build differs, section 3 says so)

`nacw classify --thorough [--time-budget S]`. Without the option nothing changes: no output file differs by a byte.

### 1.1 What is there, and where it stops

A verifier already searches a channel over the whole recording, not only over the box (`stage_emission` gives no time window); boxes are labelled afterwards from the
events that lie in them, and phase 21T draws what lies in a wide box as a box of its own. So a box needs no search of its own: what is missing are **channels nobody asks**:

| Today | Consequence |
|---|---|
| the ladder tries four waveforms of the look-up's candidates, at the box's centre | a box four times too wide has no candidate, or is asked beside the carrier |
| `emitters.py` asks channels inside boxes, for ids named in its tables, where boxes cover the channel for a fifth of the time | bursts of ids that are not in the tables are never asked inside a wide box |
| `emitters._pulsed` asks every fixed channel that any box touches, over the whole recording, and pays for all of them | the right mechanism, for eight ids |
| 600 tracks measured, 400 decoded | the rest is `signal` |

### 1.2 What is built

**One more pass after the ladder and the emitter search: the comb** (`nacw/pipeline/thorough.py`). It is `_pulsed` generalised: a list of *asks* (waveform, channel), each run once over
the whole recording, its result put in the pool all boxes are labelled from. The ladder and the first emitter search stay as they are, so what the default finds is found first and with the
same figures; the comb only adds.

1. *Which waveforms*: every built waveform of every record whose bands hold a box that is not explained yet. *Explained* is phase 21T's word: something confirmed lies in the box and the box
   is not clearly too wide for it. A waveform that only rides on another (`coexist:`) is asked where that other one was found.
2. *Which channels* (`nacw/core/places.py`), by declaration. `Verifier.places` is new, with the default `None`: then it follows from what every verifier states already.
   - `fixed:` and `set:` centre rules: those channels. They are known places: asked when the recording covers them, box or no box.
   - `raster:` centre rule, or the channel raster of the waveform's record: every raster channel an open box touches.
   - a verifier that finds its carriers inside the band it is given (Wi-Fi, the uplinks): the bands of the open boxes, joined.
   - all others (`box`): where the energy is. `subchannels.split_box` cuts the box at the resolution of the waveform's own width; every piece of about that width is a channel, at its power centroid.
     It gains a resolution argument, nothing else.
   - ids of the emitter tables (stations, cells, land-mobile and paging channels): a second round of `find_emitters` on the channels that boxes touch for less than a fifth of the time, with the
     strongest frame of the spectrum beside its average.
   Waveform files are not touched. An id of another branch works from its centre rule and its record.
3. *Not twice*: every search is noted (waveform, channel) where it is made: ladder, emitter search, comb. A noted channel is not asked again.
4. *The whole recording*: asks are cut from the recording to its end (`CaptureIQ.whole`), also where the ladder goes through it in windows. A signature that needs seconds gets all there are.
5. *Order*: the look-up's own candidates come first because the ladder runs first. In the comb the cheapest waveform comes first: its estimate is channels x seconds of recording x bandwidth x
   the verifier's `cost`, replaced by the measured rate once one batch of it has run. After every waveform the boxes it explained leave the list, and channels only they touched are not asked.
6. *No caps*: `--max-tracks` and `--max-decode-tracks` do not apply. `--time-budget S` is looked at before every batch of the comb. What it cuts off is listed by waveform and number of channels in
   `run.json`, on the console, and per box (`unasked`). The ladder and the first emitter search are the default's work and are always done.
7. *What it says it did*: `lut_boxes.csv` gains `attempts` ("waveform:level", the words of the track's `decode_attempts`: `candidate` = asked, not verified) and `unasked`; the box annotation gains the same.
   Only with the option.

### 1.3 The price

Every verifier's bound pays for what it searches in one channel. The comb adds waveforms and channels, so it pays for both. A find on a channel is charged `W x c`: `W` the waveforms the comb plans for a
box, `c` the channels of that waveform in that box, the largest product over the boxes that touch the channel. log10 of it goes on the bound, log2 off the integrity bits (`Pooled.looks`, the rule
of the windows).

- Default: a box is asked at most four waveforms at 10^-4 each, `extra_try` and coexisting ones beside them: about 4 x 10^-4 a box by the bounds.
- The comb adds **at most 10^-4 a box in all**, however many waveforms and channels it asks: the sum over W waveforms and c channels of 10^-4 / (W c).
- A false "confirmed" needs 24 bits after the same charge: 6 x 10^-8 a box.

These are the bounds' figures, which hold for noise. What they are worth is measured on the negative sets, on noise recordings and on recordings with nothing on the port, with the option on.

The other cost: a weak emission in a wide box needs one to three decades more than in a box of its own.

### 1.4 What can go wrong

- A box that has a best guess today gets a verified name of another waveform: intended, listed box by box.
- A narrow find in a wide box names the child, not the box (`BAND_COVER_MIN` is not changed): count children as well as boxes.
- Receiver images: the comb runs before `images.py` looks at the finds, so its finds are asked too.
- Memory: asks are cut in chunks of at most 512 MB (`grouped.GROUP_BYTES`).

### 1.5 Order of work

The option, the comb with places and notes (spec items 1, 2, 4), budget and `run.json` (5), columns and annotations (7), known places (3), charge measured (6), then the stored looks.

### 1.6 Added the same evening, on the reviewer's input

**The band's record does not list the waveform** (802.11ax at 2.4 GHz, truth run defect 3). Records alone are not enough. A verifier whose `centres()` is a channel plan of its own (it answers on its channels and
nowhere else) is asked wherever its plan holds the box. The plan is what the standard says; a record of the band that names a relative gives the label. LoRa at 915 MHz needs nothing special: the comb has no limit on tries.

**A cell that sends in bursts** (defect 2). `attribution.WINDOW_FRACTION` stays: what was found in 100 ms of a channel is no evidence about 20 ms of it. The comb instead asks what is `on for as long as it is looked at`
(`extent.time == STRETCH`) again, on the samples of the box's own time alone, and gives each box of the run its own event. *What keeps a continuous carrier from naming an unrelated burst over it*: the same channel is
then asked in a stretch beside the box where the detector drew nothing. A carrier that is always on shows there too. The find counts only when nothing is there (log10 Pfa above -2); if there is no such stretch at
least half as long as the box (or half of 0.1 s), it does not count. Boxes inside a carrier already known are not asked.

**A second emitter under a confirmed one** (licensed-assisted LTE under Wi-Fi). Rule 1.2 (1) said an explained box is asked no further. It is now asked last: when all open boxes are done, every waveform is asked on the channels the
explained boxes touch as well. What is found stands beside the name (`also`, `contains`), never in its place: its pool role ranks behind. Cost: the channels of the band's waveforms that no open box had touched, once
each; on a busy band most are asked already. A time budget cuts these first.

**`attempts` for a later rule about best guesses.** Per box and waveform one of four words: `confirmed`, `verified`, `refused` (searched for on its channels here, not found), `absent` (no piece of the box is as wide as it, so there was
no channel). What could not be asked at all (cut too short, budget over) is not in the list; the budget's are in `unasked`. So "asked, refused" can be told from "never asked".

**The price, again.** A box can now get four kinds of question (open, riders, own time, under). Each pays for all four: `looks = 4 W c`. The sum over everything asked of a box stays at 10^-4.

**Labels that spread to boxes of another emission** (`boxes._piece_of`, `_Cover`) are not changed here. More waveforms per box can multiply them; the count before and after is measured (`tools/audit_thorough.py look`).

## 2. Measurements

### 2.1 The stored N320 looks

"Before" is the reviewer's CPU run of `main` (`<scratchpad>/review_21t/cpu`). My own default runs of 15 looks (14 of these, and 914-926 MHz) have the same `lut_boxes.csv`, `lut_tight.csv` and `lut_emitters.csv` to the byte; `lut_regions.csv` differs in the
seconds column only.

| look | boxes | before: confirmed / verified / best guess / open | thorough | tight boxes confirmed | channels the comb asked | seconds |
|---|---|---|---|---|---|---|
| OTA cell1900_pcs_downlink_1929-1991MHz | 572 | 195 / 1 / 130 / 246 | the same | 29 > 29 | 1 | 99 > 130 |
| OTA cell2100_aws_downlink_2107-2157MHz | 1,486 | 401 / 169 / 777 / 139 | the same | 13 > 13 | 1 | 303 > 327 |
| OTA cell850_downlink_850-900MHz_offcentre | 1,615 | 113 / 0 / 1139 / 363 | 114 / 0 / 1138 / 363 | 123 > 125 | 2,598 | 57 > 83 |
| OTA cell850_uplink_814-876MHz_wide | 2,493 | 389 / 1 / 1960 / 143 | the same | 208 > 208 | 2,316 | 82 > 104 |
| OTA fm_broadcast_69-119MHz_wide | 1,715 | 25 / 696 / 226 / 768 | the same | 24 > 24 | 5 | 46 > 70 |
| OTA fm_broadcast_88-108MHz | 1,804 | 64 / 169 / 1064 / 507 | the same | 9 > 9 | 0 | 35 > 35 |
| OTA ism900_900-930MHz | 2,111 | 5 / 0 / 2020 / 86 | the same | 6 > 6 | 188 | 126 > 165 |
| sweep cell_850_ul_wide_ul_dl_814.28-875.72MHz | 1,378 | 124 / 9 / 1103 / 142 | the same | 391 > 441 | 620 | 104 > 115 |
| sweep cell_cband_tdd_3400-3600MHz | 625 | 0 / 0 / 507 / 118 | the same | 0 > 0 | 5 | 439 > 510 |
| sweep cell_cband_tdd_3700-3900MHz | 253 | 38 / 26 / 189 / 0 | the same | 29 > 29 | 22 | 688 > 844 |
| sweep fm_broadcast_73-123MHz | 641 | 123 / 243 / 37 / 238 | 123 / 243 / 63 / 212 | 85 > 85 | 20 | 59 > 65 |
| sweep ism_900_generic_899.64-930.36MHz | 1,920 | 13 / 0 / 1819 / 88 | the same | 26 > 26 | 213 | 72 > 153 |
| sweep ism_900_generic_narrow_913.75-926.25MHz | 426 | 15 / 0 / 312 / 99 | the same | 14 > 14 | 94 | 55 > 103 |
| sweep wifi_2g4_2387-2487MHz | 1,828 | 876 / 70 / 664 / 218 | 1035 / 91 / 531 / 171 | 2728 > 3452 | 136 | 795 > 1284 |
| sweep wifi_2g4_wide_2350-2550MHz | 2,191 | 549 / 55 / 1416 / 171 | 685 / 111 / 1260 / 135 | 2224 > 2941 | 202 | 1474 > 2035 |
| sweep_b cell_850_dl_856.5-906.5MHz | 865 | 31 / 1 / 677 / 156 | the same | 30 > 30 | 378 | 112 > 137 |

Every box whose label changed, by kind, all looks:

| change | boxes |
|---|---|
| best guess > confirmed | 255 |
| best guess > best guess, another name | 216 |
| contents gained | 151 |
| open > best guess | 81 |
| best guess > verified | 63 |
| open > verified | 28 |
| open > confirmed | 27 |
| best guess > open | 27 |
| verified > confirmed | 14 |
| confirmed > confirmed, another name | 13 |
| verified > verified, another name | 1 |

- **2387-2487 MHz.** The comb asked 136 channels of 11 waveforms; nearly all of the gain is Bluetooth BR/EDR on hop channels no track had named. 5 boxes have another name at the same level: one changes variant (BR > EDR), four go from
  802.11b or LE data to a BR/EDR packet of their own, and the old name stays in `also`. 3 boxes "lose" contents only in level: verified became confirmed.
- **2350-2550 MHz.** The same picture: 202 channels of 14 waveforms. 9 boxes have another name at the same level: four change only the variant, in the other five the old name stands in `also`.
- **850 MHz, three looks.** New: P25 control channels at 857.1869 and 853.8506 MHz (confirmed), 856.7131 MHz (verified), a DMR base station at 859.8875 MHz (confirmed in one look, verified in another of another day).
  The one `guess > open` is a box named clock interference that now lists three DMR bursts.
- **Undecided:** `nr_ul` verified twice at 826.4 and 828.4 MHz (10^-15.9, 10^-7.1, reference-signal comb only) and once in the 3700-3900 MHz look. These are 5G uplink or TDD bands, but nothing else supports it. An FM station at 98.9 MHz verified weakly in the 73-123 MHz look; it is there where no box was
  drawn, too. It turns 26 open boxes into best guesses.
- **900 MHz:** nothing new. The boxes there are clock lines and frames of kinds the library does not know: they now say `refused` for the waveforms asked.

### 2.2 Boxes that take a label from an event another box holds whole

Counted as the reviewer asked (name rests on split events, no event of the waveform held whole, another single box holds it whole). 2387-2487 MHz: **25 before, 23 after**. 2350-2550 MHz: **8 before, 11 after** (all 802.11b, whose boxes there went from 24 named by split events to 42). 14 other looks: 0 with the option; 0 without on the 12 of them counted. So 33 before, 34 after: the option does not multiply the effect on these looks;
no look with two emissions of long bursts over one another was available.

### 2.3 Family-wise chance of a false name

By the bounds: the default asks a box up to four waveforms at 10^-4 (more with `extra_try` and coexisting ones), about 4 x 10^-4. The comb adds at most 10^-4 a box over everything it asks, and stations and cells at most 10^-4 a recording. A false
"confirmed": 6 x 10^-8 a box from the comb. These hold for noise.

Measured, `tools/audit_thorough.py`:

| source | recordings | boxes | verified or confirmed: default | thorough |
|---|---|---|---|---|
| test transmitters of other bands, the same boxes | 42 scenes, 14 bands | 848 | 0 | 0 |
| signals no waveform makes (15 kinds: tones, chirps, random FSK, PSK, OFDM, combs, clipped and periodic noise ...), half of the boxes 5 x too long and 4 x too wide | 84 scenes, 14 bands | 2,016 | 0 | 0 |
| boxes on noise | 28 scenes, 14 bands | 672 | 0 | 0 |
| nothing on the port, two radios, 50 to 125 MSps | 24 | 3,007 | 0 | 0 |

0 of n cannot show 10^-4; it shows less than 3 / n (95 %).

**`uhf_rfid_gen2_reader_900`** (truth run, defect 5). On `x410_recordings` (five one-second pieces of the surrogate meters, detector's boxes, 1,578 boxes) it verified in 32 boxes before and in the same 32 after: the default already asks it there, and the option adds none. It was asked at every one of the other
1,546 boxes and refused. On 194 boxes of the set's noise: none. (Run while RFID was asked up to 0.25 of its cut off centre; it is asked at 0.1 now, on more channels: not measured again here.) So the option does not multiply this fault, and does not repair it: its bound is a matter for its own package.
The same runs hold LoRa pieces (three, 840 boxes): boxes that hold a verified LoRa packet 79 before, 171 after.

### 2.4 `--time-budget`

Looked at before every batch of 16 channels, so a run overshoots by at most one batch, and by the default's own work, which is always done. With the budget at 0 the comb asks nothing, and `run.json` and every box list all that was planned (tests).
Not measured: how much of the gain a given number of seconds brings.

## 3. What is built, and what is not

| Brief | State |
|---|---|
| 1 every possibility | done. Order: the look-up's candidates (the ladder), then the cheapest first. Channels under confirmed boxes last |
| 2 inside wide and merged boxes | done, by what verifiers declare; `split_box` gained a width argument |
| 3 known places | done for every `fixed:` / `set:` centre rule. An id whose channels are only in its own `centres()` is asked where a box touches them, not without a box |
| 4 whole capture | done: every ask of the comb reads the recording to its end. The ladder's own asks in a recording longer than one pass stay per window |
| 5 no caps, `--time-budget` | done |
| 6 price | done, measured as far as above |
| 7 `attempts`, `unasked` | done: `confirmed`, `verified`, `refused`, `absent` per waveform, on the detected boxes (`lut_boxes.csv`, `nacw:box`); tight boxes do not carry them |

Different from section 1: there is no `core/places.py` and no `Verifier.places`; where a waveform is asked is worked out in `thorough.py` from the centre rule, the verifier's own `centres()` and its kind. The channel raster of a record is not used. Land-mobile and paging
ids are asked by the comb at the pieces of each box, not by a second round of `find_emitters`; that round (`find_rare`) is for stations and cells only. Wi-Fi is asked channel by channel. A find pays 4 W c looks, not W c (1.6). Stations and cells found on seldom drawn channels count only if they show where nothing was drawn: without that, LTE bursts became "always-on" carriers and named every box in their band.

**Limits**
- A waveform without channels is asked no farther apart than its verifier was measured to tolerate: 0.25 of its cut for nine ids, 0.1 for all others (`Verifier.centre_tolerance`; new ids get 0.1). Measured at 20 dB on test transmitters: verified, and with all its check bits. Wi-SUN loses half of its check bits at 0.25, so it stays at 0.1.
- A burst below the noise of its box shows no piece: such a waveform is `absent`, not `refused`.
- LTE off its raster by 50 kHz is not found (8 of the 24 boxes of the LTE set, by the choice of the presented centre). Bursts shorter than 11 ms are not asked.
- Best guesses are made as before. Where a track gets a verified name, its other boxes take it as an estimate: more best guesses, by the old rule (10 to 20 a capture on the LTE set, where they are right).
- LoRa costs most: about 4 s a channel and second on NumPy.
- One look was not run: 914-926 MHz (OTA). The default itself needs more than 8 GB there on NumPy. An earlier state of the code ran on it: no box changed.

### Shared files changed

| File | Change |
|---|---|
| `pipeline/cascade.py` | `run_capture(thorough=)`; the calls into the comb; `attempts` in the annotation |
| `pipeline/emitters.py` | `Cover(min_on=)`, `band_of` (an id without a row in `BAND`), `find_rare`, a note in `_pulsed` |
| `pipeline/grouped.py` | one line: what was asked is noted |
| `pipeline/boxes.py` | `BoxLabel.attempts`, `.unasked`; two columns when set |
| `pipeline/subchannels.py` | `split_box(width_hz=)` |
| `stage2_verify/base.py` | `Verifier.centre_tolerance = None` |
| `core/annotation_schema.json` | `attempts`, `unasked` in `nacw:box` |
| `cli.py`, `tools/wideband_looks.py` | the options |

No waveform file and no record changed.

### Suites (NumPy)

- Fast suite, whole: 3,076 passed, 426 skipped (`main`: 3,049 and 426; the rest are `tests/test_thorough.py`). It ran before the last code change (which waveforms may be asked 0.25 of their cut apart, in `thorough.py` only); the 13 files that touch the changed
  parts ran again after it: 371 passed, 36 skipped.
- Live list: 272 passed, 45 skipped, as `main`.
- Recorded captures and wide looks (`tests/test_real_captures.py`, `tests/test_wideband_looks.py`, `batch-numpy`): 12 passed, 1 skipped (the slow capture that needs `NACW_SLOW_REAL=1`).
- Default against the base, 10 synthetic captures with annotations: every file equal but for run times, commit, date and folder names. The 15 stored looks above: the same.

The stored looks, scenes and truth sets ran on commits between 20:46 and the last one on 2026-12-27. What changed after a run touches only what a budget says, the price of LTE and NR on seldom drawn channels (they found none in these runs) and the spacing of Wi-SUN and RFID; the 900 MHz looks and the widened captures of that band ran again after the last.

### Owed

The device engine: `<scratchpad>/p23e/gpu_owed.sh` runs the tests of the changed parts and the 17 looks with the option. Not run: the synthetic set (it runs the default, which is equal to the base wherever compared) and `tests/test_negative_sets.py` (it asks verifiers one by one; no verifier, bound or record changed). The brief's "negative sets with the option on" is answered by the scenes of 2.3, through the whole file mode.

### For a later package

- `lora_us915`, `itron_ert` and others could state `centre_tolerance` themselves; the table in `thorough.py` then goes.
- A best guess whose waveform is `refused` in the same box is now visible: the rule for best guesses can use it.
- Known places from an id's own channel plan, without a box, for ids that want it.
