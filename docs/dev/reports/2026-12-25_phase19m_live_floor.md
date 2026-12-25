# Phase 19M: a live label depends on the snippets, not on the order of work

Branch `phase19m-live-floor` from `01e8d51` (phase 19L). 2026-12-25. Scratch: `<scratchpad>/p19m/`.

Two things phase 19L had left open (its section 5.8): the noise that fills the gaps between snippets had a floor learnt in the order in which searches asked for chunks, and boxes parked at a best guess were not handed to a station that verified later.

**Now neither matters.** With the waveforms of wave 3C, or the air-band records of wave 3D, taken out of the library, every label of the two looks of 19L's traces stays as it is (0 of 517, 0 of 641). Over the 9 + 17 stored replays 1,447 boxes changed once: 928 came to agree with whole-band or file mode, 58 ceased to.
Three real entries at their limits were lost; four were found, all real.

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
- *The 58*, by where and why:

| boxes | where | from, to | why |
|---|---|---|---|
| 34 | 2472 MHz (2387-2487 MHz) | BR/EDR, confirmed, to LE, confirmed | two real links on one channel, both confirmed before and after. An unknown box joins the entry that explains it first; with the new floor that is the other one. No box went by the parked rule (0 in this replay). `channel_entry` before and after, one box `packet_here` before |
| 15 | 2.4 GHz (9), X410 354-846 MHz (6) | open, to Wi-Fi DSSS, ATSC, an LTE uplink | the references leave the box open or name something else. `channel_entry` all: something of that kind is on the channel, not proven of the box. Not traced one by one |
| 9 | 2.4 GHz (8), 851.6 MHz (1) | BR/EDR (6), LE (2), P25 (1), to open | labels lost; the P25 box with its entry (below) |

- *3700-3900 MHz*: 24 boxes across the edge between two carriers say 3851.04 MHz, verified, instead of 3809.28 MHz, confirmed. Whole-band mode gives them the other carrier.
- *3404-3896 MHz, X410*: 46 best guesses became open boxes; the other modes call them clock lines.

Entries at verified or confirmed, all looks:

| | entry | the other modes |
|---|---|---|
| new | LTE 2125.0 MHz; FM 92.5 and 98.1 MHz | whole-band mode has all three |
| new | `bluetooth_classic` 2466 MHz, verified, one access code without a bit error, bound -4.8 (X410 2404-2896 MHz) | not in the other modes, but **true**: see below |
| lost | P25 851.59 MHz, verified (850-900 MHz) | true: both name its box P25, confirmed |
| lost | LE data 2470 MHz, verified, 22.4 bits (2387-2487 MHz, OTA) | true: whole-band mode has it |
| lost | `bluetooth_classic` 2436 MHz, confirmed, 31.6 bits (X410 2404-2896 MHz) | true: whole-band mode has it |

Uplinks at 780 to 783 MHz changed their resource blocks, not their number.

**BR/EDR at 2466 MHz.** The verifier, run on the recording itself in windows of 10 ms, finds the same 24-bit device part of the access code three times at 2466 MHz (once with no bit error) and once at 2436 MHz; the snippets show it on both channels too. Chance repeats 24 bits once in 17 million. It is one hopping link, and no guard is needed. Over a window of a second the same
code does not verify, because the longer search is paid for: that is why whole-band mode has no entry.

**The three lost entries** (replayed on `1620492` with the floor at 0.7, 1 and 1.4 times its value):

| entry | before | 0.7 | 1 | 1.4 |
|---|---|---|---|---|
| LE data 2470 MHz | verified, 22.4 bits | confirmed, 48 bits | - | - |
| BR/EDR 2436 MHz | confirmed, 31.6 bits, one check | confirmed, 25.8 | - | confirmed, 31.6 |
| P25 851.59 MHz | verified, two frame syncs | - | - | - |
| (BR/EDR 2466 MHz) | - | verified | verified | - |

The first two come and go with the level of the noise under them: packets with up to three wrong bits, on a limit. No level is right for all, so none was chosen for them. The P25 entry does not come back at any of the three; what tipped it I did not trace further. With all samples the other modes confirm the two Bluetooth entries (39 and 72 bits), so what is missing is signal the
snippets do not carry, not a rule; more stream time on the same channel is what recovers such an entry.

## 4. Suites

On `1620492`, with main `7bd02ad`:

| suite | GPU | NumPy |
|---|---|---|
| fast | 3,300 passed, 2 skipped | 2,886 passed, 416 skipped |
| live list with `tests/test_live_order.py` | 302 passed | 261 passed, 41 skipped |
| `tests/test_argus_*.py`, `tests/test_annotations.py` | 102 passed | 85 passed, 17 skipped |

**The merge of main `7bd02ad`** came after the replays above. Repeated on it, frequency mode: 73-123 MHz, 0 of 641 boxes differ; X410 354-846 MHz, 82 of 517, all of them open boxes that are the ATSC 3.0 station at 473 MHz now, wave 3F's. The other looks were not repeated on it.

**No emission**, frequency and time-only mode:

| set | runs a mode | verified or confirmed |
|---|---|---|
| deaf ports, looks of about a second | 27 (18 on the GPU, the rest on NumPy) | none in frequency mode; one in time-only mode: `bluetooth_le` at 2480 MHz, one packet, -5.4, X310 at 2397-2497 MHz |
| white noise, 19 tunings (NumPy) | 19 | none |
| hard sources (NumPy) | 276 scenes, for all 52 ids of `225ed9d` | none confirmed; verified: `atsc_tv` at 521 MHz in both modes (-5.3, -6.9), `noaa_weather_radio` at 162.475 MHz in time-only mode (-5.0) |

The two are the declared limits (`HARD_LIMITS`), on the same scenes in which phase 19L found them: noise repeated at ATSC's own field period, and 4-FSK on a weather channel. The runs without emission were made before the merge of `7bd02ad`, so `atsc3_tv` had no scene.

The packet at 2480 MHz is that of the emitter phase 12G heard with nothing connected to that X310, in file mode (its report: "the X310 heard Bluetooth at 2480 MHz with nothing connected"); phase 19L's audit had it in all three modes, its fixed code on the whole band and in time-only mode. A device beside the radio sent it; the label is true.

## 5. Limits

- The two engines still fill gaps with different noise tables, so a borderline label can differ between NumPy and CuPy.
- The budget still decides what is searched when. A label says what the searches found that ran; on a stream too fast for the machine a new waveform can still delay another's search.
- The change moves labels at their limits once, both ways: three true entries were lost for four found. They rest on one packet or two, or on a bound close to -4.

## 6. Reviewer's runs

On the head `09d69af` (main `7bd02ad` merged), 2026-12-25. "Before" is main `7bd02ad`.

| suite | GPU | NumPy |
|---|---|---|
| fast | 3,302 passed | 2,888 passed, 414 skipped |
| live list with `tests/test_live_order.py` | 302 passed | 261 passed, 41 skipped |
| `tests/test_argus_*.py`, `tests/test_annotations.py` | 102 passed | 85 passed, 17 skipped |
| real captures and wideband looks | 13 passed (device) | 13 passed (batch-numpy) |
| synthetic set, 243 captures | 1 passed (device) | |
| complete negative sets and verifier bounds | 4,043 passed, 1 skipped | |

**File mode** is untouched: 23 looks, 30,052 boxes, none changed against the runs of the wave 3F head.

**Live replays, before and after**, device engine, nine looks (the four of section 3 with the largest changes and five others):

| look | frequency | time-only | whole band |
|---|---|---|---|
| 2107-2157 MHz | 431 of 1,486 | 221 | 2 |
| 69-119 MHz | 472 of 1,715 | 0 | 6 |
| 814-876 MHz (OTA) | 79 of 2,493 | 0 | not run |
| 3700-3900 MHz | 24 of 253 | not run | 0 |
| 2387-2487 MHz (OTA) | 17 or 23 of 1,969 | 0 | 0 |
| 850-900 MHz | 10 of 1,615 | 0 | 0 |
| X410 2404-2896 MHz | 9 of 2,370 | 5 | 0 |
| X410 354-846 MHz, real time | 1 of 517 | 11 | 13 |
| 73-123 MHz | 4 of 641 | 0 | 0 |

- *Entries at verified or better.* Frequency mode: LTE 2125.0 MHz, FM 92.5 and 98.1 MHz and `bluetooth_classic` 2466 MHz are new; P25 851.59 MHz, LE data 2470 MHz and `bluetooth_classic` 2436 MHz are gone, as section 3 says. The other
  two modes gained and lost none.
- *Against file mode* (my runs of the wave 3F head): it has LTE 2125.0 MHz verified (-57.5) and FM 92.5 and 98.1 MHz verified, so the three new stations are real; it confirms P25 at 851.5873 MHz with 427 bits, so that lost entry is a real
  station. Why it does not come back was not traced.
- *Boxes at verified or confirmed, eight looks, against older file-mode runs:* frequency mode 4,197 before, 4,932 after; of the 735 more, 440 are verified or confirmed in file mode too, 282 are a best guess there (166 of the same name), 11 are open
  and 2 are named for another waveform. Time-only mode 5,152 before, 5,378 after: 100 more agree, 115 are a best guess of the same name there.
- *3700-3900 MHz.* The 24 boxes that say 3851.04 MHz now: of the ten with the lowest centres, nine lie wholly inside the carrier of 3809.28 MHz (3799.9 to 3839.75 MHz in file mode), so the carrier named is the wrong one for them. File mode gives boxes there a best guess only.
- *814-876 MHz (OTA).* 79 boxes at 836.8 MHz lost the best guess `~cellular_uplink_850`; file mode calls them a spur comb.

![2107-2157 MHz, frequency mode, before and after](../../figures/phase19m_aws_frequency_before_after.jpg)

**The same code twice** (three looks, frequency and time-only mode, device engine): every entry and all 5,070 boxes equal, before and after. One difference between two runs was seen all the same: six boxes at 2446 MHz went to the other of
two confirmed entries on that channel (BR/EDR and LE data) in one of two before-and-after pairs of the 2387-2487 MHz look. Not traced.

**The title claims more than is shown.** With `ieee802154_oqpsk` taken out of its record, the 2387-2487 MHz look (OTA) still changes on this head: 25 of 1,969 boxes in frequency mode (15 on main), and 23 in time-only mode, the same 23 as on
main. The time-only part therefore has a cause this phase did not touch; it is not the floor. On 69-119 MHz, without `eas_same_afsk`, `air_band_voice`, `atsc_tv` and `atsc3_tv`, nothing changes in either mode, on main as on this head. So
the floor no longer depends on the order of work, and the two looks of phase 19L's traces are free of it; a label can still depend on what else the library holds in a band where several waveforms share channels. Open.

**Boxes far wider than a channel take its label** (the gate a later box passes too, so not new, but handed-over boxes add to it): in time-only mode on the X410 real-time look, 11 boxes 144 to 323 MHz wide are `~ATSC_TV`, verified, for the
6 MHz station at 587 MHz inside them (file mode does the same for six); in whole-band mode 13 boxes 0.5 to 2.9 MHz wide carry the DMR channel confirmed at 463.9125 MHz. Their basis says `channel_entry`. Open.

**White noise** through the plug-in's loop on the device engine, 19 tunings at 50 and 100 MSps: 38 runs a mode, nothing verified or confirmed in frequency or time-only mode.
