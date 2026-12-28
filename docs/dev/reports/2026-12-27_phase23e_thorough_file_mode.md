# Phase 23E: a thorough file mode

Branch `phase23e-thorough` from the head of phase 21T (`3106819`). Scratch: `<scratchpad>/p23e/`.

## 1. Design (written before any code)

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
