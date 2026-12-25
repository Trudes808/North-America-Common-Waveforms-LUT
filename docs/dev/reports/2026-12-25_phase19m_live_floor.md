# Phase 19M: a live label depends on the snippets, not on the order of work

Branch `phase19m-live-floor` from `01e8d51` (phase 19L). 2026-12-25. Scratch: `<scratchpad>/p19m/`.

Two things phase 19L had left open (its section 5.8): the noise that fills the gaps between snippets had a floor learnt in the order in which searches asked for chunks, and boxes parked at a best guess were not handed to a station that verified later.

**Now neither matters.** With the waveforms of wave 3C, or the air-band records of wave 3D, taken out of the library, every label of the two looks of 19L's traces stays as it is (0 of 517, 0 of 641). Over the 9 + 17 stored replays 1,447 boxes changed once: 928 came to agree with whole-band or file mode, 58 ceased to.
Three real entries at their limits were lost and three found; one new Bluetooth entry is not confirmed by the other modes.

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

All on main `225ed9d` with this phase merged; "before" is `225ed9d`.

| experiment, device engine, frequency mode | labels, levels or bases that differ | entries that differ |
|---|---|---|
| X410 354-846 MHz, the four waveforms of wave 3C taken out of every record | 0 of 517 | none |
| 73-123 MHz, the three air-band records as before wave 3D | 0 of 641 | none |

(Wave 3E edited some of the records of wave 3C, so its waveforms were taken out by name.)

`tests/test_live_order.py`: one more search after every frame leaves the floors, the spectra and the labels as they are, on both engines; a chunk is the same whenever and in whatever order it is asked for; the floor is within 1.5 dB of a known one; parked boxes say the same whichever came first, and stay for a tie, another record, the next channel, a contradicting measurement, or
another waveform known better on the channel. On the device the spectra are equal to rounding (3e-6 of the largest value), not to the bit: overlapping snippets are added there in no fixed order. That was so before.

## 3. Before and after

26 looks in frequency mode, 9 of them also in time-only mode. A changed box is compared with the same box in whole-band mode and in file mode, by the record it is named for:

| the label | boxes |
|---|---|
| agrees with one of them now, did not before | 928 |
| agreed and agrees (another level, or a second name) | 409 |
| agreed, does not any more | 58 |
| never agreed | 52 |

By level, in the nine looks: 732 open boxes became verified and 224 confirmed, 26 went from confirmed to verified.

- *Most gains* are boxes of parked entries that go along now: 2107-2157 MHz (OTA), 431 in frequency and 221 in time-only mode; 69-119 MHz, 472; 814-876 MHz, 65.
- *The 58*: 37 at 2472 MHz (2387-2487 MHz) follow the LE entry of that channel instead of the BR/EDR one, both confirmed before and after; the basis is `channel_entry`. The rest are single boxes.
- *3700-3900 MHz*: 24 boxes across the edge between two carriers say 3851.04 MHz, verified, instead of 3809.28 MHz, confirmed. Whole-band mode gives them the other carrier.
- *3404-3896 MHz, X410*: 46 best guesses became open boxes; the other modes call them clock lines.

Entries at verified or confirmed, all looks:

| | entry | the other modes |
|---|---|---|
| new | LTE 2125.0 MHz; FM 92.5 and 98.1 MHz | whole-band mode has all three |
| new | `bluetooth_classic` 2466 MHz, verified (X410 2404-2896 MHz) | **not on the whole band; not shown to be true or false** |
| lost | P25 851.59 MHz, verified (850-900 MHz) | true: both name its box P25, confirmed |
| lost | LE data 2470 MHz, verified, 22.4 bits (2387-2487 MHz, OTA) | true: whole-band mode has it |
| lost | `bluetooth_classic` 2436 MHz, confirmed, 31.6 bits (X410 2404-2896 MHz) | true: whole-band mode has it |

Uplinks at 780 to 783 MHz changed their resource blocks, not their number.

## 4. Suites

SUITES

## 5. Limits

- The two engines still fill gaps with different noise tables, so a borderline label can differ between NumPy and CuPy.
- The budget still decides what is searched when. A label says what the searches found that ran; on a stream too fast for the machine a new waveform can still delay another's search.
- The change moves labels at their limits once, both ways: three true entries were lost for three found. They rest on one packet or two, or on a bound close to -4.
