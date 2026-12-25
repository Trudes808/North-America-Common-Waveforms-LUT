# Phase 19M: a live label depends on the snippets, not on the order of work

Branch `phase19m-live-floor` from `01e8d51` (phase 19L). 2026-12-25. Scratch: `<scratchpad>/p19m/`.

Two things phase 19L had left open (its section 5.8): the noise that fills the gaps between snippets had a floor learnt in the order in which searches asked for chunks, and boxes parked at a best guess were not handed to a station that verified later.

SUMMARY

## 1. What changed

**The floor** (`integrations/argus/stream.py`). It is fixed for each frame when its snippets arrive: the 20th percentile of what the up to 16 longest snippets of that frame and of the 31 before show in their quietest sixteenth (at the full rate: the 20th percentile of 256 cells of the band). A chunk of spectrum takes the floor of the last frame that began before the chunk's end.
- *Why this form is exact.* Nothing a search does is read: not the number of chunks made, not their order, not the time. A frame's floor never changes once set. A chunk that was made before a frame arrived which begins inside it is made again, so what a chunk holds is a function of the snippets received so far, whenever and however often it is made. An average over all
  chunks, or a floor per chunk smoothed over its neighbours, would have needed chunks nobody asked for.
- *Why the last 32 frames (0.7 to 1 s).* The value must not follow which channels happen to be on: with eight frames it fell by 4 dB within the FM look when quiet channels at the edge of the band came up. A running average would also be exact, but remembers how the stream began.
- *Short snippets.* The least of sixteen means of few bins lies below the noise; that is given back, and below 32 bins a sixteenth a snippet is not asked.
- *The noise samples* did not depend on order before and do not now: they are read from one table made from a fixed seed, at a place given by the chunk's number (its time) and the bin's (its frequency). The table differs between the NumPy and the CuPy engine, as before.
- *How high it is*, against the 20th percentile of the recording's own spectrum in the same frames: FM +1.4 dB, 2.4 GHz -0.4, C-band -2.3, X410 354-846 MHz -3.3 (its 5th percentile lies at -4.2: most of that band is occupied), 2107-2157 MHz -7.2 (nearly all occupied). It costs 3 to 6 ms a frame on one processor core.

**Parked boxes** (`scheduler._take_parked`, `live_emitters._emit_resolve`). When an entry verifies or confirms, a parked entry in its band goes to it with all its boxes if
- its best guess is one name, no tie, and the record of the verified entry;
- every shape of it is a footprint of the entry, or lies in its channel or carrier, or (found by the channel search) in the band the emitter reaches: what the gate and the measured novelty test ask of a box that comes later;
- of all entries there it is the one `Ledger.novelty` names for what was measured of the boxes: the rule a new box is measured against. An entry whose measurements contradict them is not named, and of several waveforms on one channel only the best known is.

The boxes then say what they would have said had the entry come first, basis included: `channel_entry` on a packet channel, `emitter_piece` in the band of a station that is always on. (The request named `channel_entry` for all; for a station that would make the basis depend on the order again.)
A related gap closed with it: a parked entry without a guess was folded into the station already, but its boxes stayed open; they go along now.

## 2. Proof

PROOF

## 3. Before and after

TABLES

## 4. Suites

SUITES

## 5. Limits

- The two engines still fill gaps with different noise tables, so a borderline label can differ between NumPy and CuPy.
- The budget still decides what is searched when. A label says what the searches found that ran; on a stream too fast for the machine a new waveform can still delay another's search.
LIMITS
