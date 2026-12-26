# Phase 19N: what a live label depends on, and boxes wider than what they are named for

Branch `phase19n-live-labels` from `main` `1a098ab`. 2026-12-25. Scratch: `<scratchpad>/p19n/`.

**What holds now.**
- A box is named by a rule that asks the box and what is held, not by the way it took through the queues. On five of the six looks of the proof, in all three modes, taking out one waveform or a group that nobody sends moves **no box and no entry at verified or better** (it was 15 to 25 of 1,969 boxes on the 2387-2487 MHz look).
- Two held entries that explain a box equally both name it, `A|B`. Ten runs of the same code gave the same labels.
- A region that holds a station is not that station: entries of one record name a box only if they cover half of its width; else it lists them (`contains`). The boxes 24 to 350 MHz wide that said `~ATSC_TV` for one or two 6 MHz stations are open, in the live modes and in file mode.
- The boxes inside the carrier at 3809.28 MHz say 3809.28 MHz (44 of 44). No true entry was lost.

**What does not.**
- **On X410 2404-2896 MHz the target is missed:** without `ieee802154_oqpsk` 6 / 2 / 16 boxes at verified or better and 1 / 1 / 4 entries still differ (whole band / frequency / time-only of about 2,350 boxes). The cause is known and not fixed: 1.4.
- Best guesses on the land-mobile band still depend on one waveform (`lmr_analog_nbfm`).
- File mode does not fill `contains` for every box it opens. Part E was not done. The work stopped at the weekly budget, not at the end of the list: section 8.

## 1. A: a label must not depend on waveforms that are found nowhere

### 1.1 What moved the labels

Traced on the 2387-2487 MHz look (OTA) without `ieee802154_oqpsk`, and on 850-900 MHz without the land-mobile waveforms nobody sends there.
**On the 2.4 GHz look no entry at verified or better ever differed.** What the review saw as entries "no longer confirmed" were boxes that had joined another one.

| mechanism | what the removed search did | now |
|---|---|---|
| the look-up's order | a box that fits 802.15.4 best was "searched, nothing there" at the gate, although a held BR/EDR channel fitted it a little less well; it was measured and joined whatever its measurement allowed (most of the 15 to 23 boxes) | what was not found is not asked: rule 4 below |
| which entry a box joins first | while the box waited for the 802.15.4 search it was a new entry of its own; another box had by then given its shape to a neighbour (`Entry.footprints`, at most 16, the least seen out) | the shapes an entry was seen with name nothing (only an uplink, which has no channel) |
| one of two, by order | of two entries on one channel the gate names those with the box's shape, a fold only one; packets of two entries in one box: the first found kept a tie | both are named |
| the order the entries stand in | `A\|B` was written in the order of level and detections, so the same stack read two ways | ordered by fit, level, distance |
| who is searched for by channel | a box that also admits analogue FM voice, which no channel search looks for, was not searched for by channel at all; it went to the ladder on its own centre. Without `lmr_analog_nbfm` the P25 station at 853.55 MHz was found and an entry at 853.857 MHz was not | the packet channels of a box are searched whatever else it admits, the rest is tried on the measured box after that (`Intake._enlist`) |
| the end of a recording | a search waits 0.1 to 0.4 s of stream before the next, longer one; what was asked for in the last frames never got it | no wait once a recording is over (`Intake._sweep_rested`) |

By design, and left: **best guesses**. A box that admits only `lmr_analog_nbfm` besides what is searched by channel is measured at full length and tried before the last rules are asked about it; without that waveform they are asked at once, with other boxes and an earlier
average of the band. So the choice between `clock_interference`, `spur_comb`, `LMR_800MHz_trunked` and open can move (table below). Not traced further.

### 1.2 The rule (`nacw/pipeline/live_names.py`)

An entry verifies by what was measured of its channel, as before. Which boxes carry its name is no longer the way they took through the queues, but asked of the box and of what is held now, and asked again when an entry in the box's band changes
(for as long as the loop holds the samples of that time, `iq_horizon_s`):

1. the box's own samples were decoded: that;
2. packets were found in it: their entry; two entries whose packets fill it alike (within 10 %): both;
3. the band's emitters: the one whose band holds most of the box, else those of one record that hold half of its power;
4. the packet channels that are held, if the box fits them: the look-up admits such a packet there, or box and channel cover the larger part of each other. All of them are named, `A|B`;
5. a piece of a channel (not of Wi-Fi's, in which others hop); a box about a held narrow channel; for an uplink, the shapes it was found in.

Below verified a box says what its own entry says. If that entry is verified but the rule does not give the box to it, the box is open.
The look-up's score is not used to choose between held waveforms in 4. Against file mode's own decodes on the 2.4 GHz look, whole band: with the look-up's margin of 0.1 the name was wrong in 65 boxes and right in 476; with 0.2 or more, 52 and 489.

### 1.3 Proof

Boxes and entries that differ without the named waveforms, device engine. *One*: `ieee802154_oqpsk` (2.4 GHz), `nxdn` (850-900, 354-846), `lte_ul` (814-876), `atsc_tv` (69-119). *Group*: 2.4 GHz: 802.15.4 and the four later Wi-Fi formats (2404-2896: also
`lte_downlink`, `nr_ul`); land mobile: `dmr`, `nxdn`, `lmr_analog_nbfm`, `mdc1200`, `p25_phase2_tdma_outbound`, `lte_m` (814-876: also `lte_ul`, `lte_downlink`; 354-846: also `dstar`, `ysf_c4fm`, `nr_ul`, not `dmr`, `lte_m`); 69-119: all four that are absent.

Boxes: at verified or better in one of the two runs + best guesses or open in both. Entries at verified or better: gone / new.

| look (boxes) | mode | one | group |
|---|---|---|---|
| 2387-2487 MHz (1,969) | all three | 0 + 0; 0/0 | 0 + 0; 0/0 |
| 69-119 MHz (1,715) | all three | 0 + 0; 0/0 | 0 + 0; 0/0 |
| 354-846 MHz (513; 517) | all three | 0 + 0; 0/0 | 0 + 0; 0/0 |
| 850-900 MHz (1,615) | whole band | 0 + 0; 0/0 | 0 + 52; 1/1 (one station, entered at 853.850 or 853.857 MHz) |
| | frequency | 0 + 0; 0/0 | 0 + 12; 0/0 |
| | time-only | 0 + 0; 0/0 | 0 + 179; 0/0 |
| 814-876 MHz (2,493) | whole band | 0 + 0; 0/0 | 0 + 155; 0/0 |
| | frequency | 0 + 0; 0/0 | 0 + 26; 0/0 |
| | time-only | 0 + 0; 0/0 | 0 + 84; 0/0 |
| X410 2404-2896 MHz (2,339; 2,370) | whole band | **6 + 3; 0/1** | the same |
| | frequency | **2 + 6; 0/1** | the same |
| | time-only | **16 + 4; 2/2** | the same |

On `main` the experiment was run on 2387-2487 MHz only: 15 / 19 / 23 boxes with one waveform removed, 16 / 25 / 23 with the group, entries 0/0. The other looks have no "before".
The best guesses of the group on 850-900 MHz all come from `lmr_analog_nbfm` (removed alone on NumPy, time-only: the same boxes; `dmr` or `p25_phase2_tdma_outbound` alone: none). What is gone with it is the full-length stage-1 measurement of a box, which is made because this waveform is tried on the box itself.
814-876 MHz was not split up.

### 1.4 What is left on X410 2404-2896 MHz

The entries that come and go are Bluetooth channels confirmed by a channel search on 24 to 84 bits (2424, 2436, 2444, 2446, 2474 MHz). **When a channel is searched, and over which signal, still depends on the way of the boxes**: a channel remembers the newest box that asks for it (`Channel.last`), and only boxes that open an
entry, or every sixteenth of a known shape, are told to it (`Intake._enlist`, `_watch`). A box that also admits 802.15.4 opens an entry where it would else have been known. So the search moves by a frame or is not repeated, and on a hopping link a packet more or less decides. The remedy that follows is to tell every box to the channels it admits and not to ask whether an entry waits; it is written, passes 60 tests of the
live loop on NumPy, and was **not** replayed, so it is not on the branch (`<scratchpad>/p19n_untested_channel_asks.patch`). It will move entries at their limits once more and needs the nine looks again.

## 2. B: a region that holds a station is not that station

### 2.1 What was asked before

| | a box wider than an entry's band was named for it when |
|---|---|
| file mode, boxes | the emitters of the record hold half of its power and cover 0.3 of its width, each counted at least eight detector columns wide (3.8 MHz on the X410: `emitters.fills`); from a track: the same. A box with frames or a signature of its own (`own events`): 0.3 of its width by those events |
| file mode, tracks | half of the power, no width asked of stations (`explain(stations=True)`); its boxes then as above |
| live, the band's search | **half of the power, no width asked** (`_emit_hits`). A 6 MHz station that stands 20 dB above an empty band names any box around it: the 144 to 323 MHz boxes at 587 MHz, and the 0.5 to 2.9 MHz ones at 463.9125 MHz |
| live, any entry | the box has a shape the entry was seen with, centre and width within a quarter and a third. A wide box once joined to an entry handed it to every box like it: Bluetooth LE was the name of boxes up to 302 MHz wide |

### 2.2 The rule

Entries (emitters) of one record name a box only when their bands together cover **half of its width** (`emitters.NAME_SHARE`, `cover_share`). A band narrower than the detector may draw it counts as eight columns, at most 400 kHz, at least one column. Otherwise the box is
what its own samples make it, a best guess at the same record included, and **`contains`** lists what is held in it: always-on emitters and narrow channels by place, packet channels when a packet was found during the box. The live label has the field
(`SnippetLabel.contains`, `DetectionLabel.contains`), and it goes to `nacw:contains` in the sidecars and to `labels.jsonl`. File mode asks the same of everything emitters say of a box (`fills`), and once more at the end of a box that has the name by its track or by a station's or a
narrow channel's own frames (`not_filled`). Packets in a box stay at file mode's 0.3 (`boxes.BAND_COVER_MIN`): they are the box's own samples.

**Why half.** Of the live boxes at verified or better, by the share their entries covered on `main`: 20 MHz Wi-Fi 0.8 or more (one 33 MHz box over it 0.55), carriers' boxes 0.8 or more, an 24 to 27 MHz box over the 14.6 MHz carrier at 876.3 MHz 0.54 to 0.59, P25 and DMR in boxes of up to 0.8 MHz 0.5 or more.
Below: 0.49 the largest share of a television or cellular box that lost its name, 0.45 a 44 MHz box over one Wi-Fi channel, 0.33 to 0.48 boxes of 1.2 to 2 MHz over one or two FM stations. There is no gap in between; half is where "most of the region is this" begins.

### 2.3 What changed

Live, `main` against this branch, the nine looks of section 5 (boxes; whole band 13,000, frequency 13,059, time-only 13,059):

| | whole band | frequency | time-only |
|---|---|---|---|
| equal | 10,279 | 11,147 | 10,878 |
| open now, its entries cover less than half of it | 295 | 265 | 276 |
| open now, for another reason (a sliver under 0.15 of the channel, a piece of a Wi-Fi channel, beside the channel) | 69 | 93 | 93 |
| a stack that holds the old name (`A` to `A\|B`) | 935 | 721 | 933 |
| one name of the old stack | 20 | 34 | 38 |
| another record | 82 | 72 | 114 |
| named, was open or a guess | 123 | 176 | 170 |
| the same record, with another variant text, waveform or level | 1,196 | 551 | 533 |

Opened for width, by what they were named for (whole band / frequency / time-only), widths and the largest share covered: ATSC 1.0 49 / 50 / 55, 36 to 350 MHz, 0.49; ATSC 3.0 8 / 8 / 8, 2.4 to 20 MHz, 0.46; Bluetooth LE 108 / 101 / 125, 4.3 to 302 MHz, 0.46;
LTE 43 / 33 / 42, up to 197 MHz, 0.48; P25 10 / 3 / 1, 0.7 to 21 MHz, 0.48; DMR 7 / 0 / 4, 1.4 to 2.9 MHz, 0.33; the rest FM, BR/EDR, NR and Wi-Fi.
The two cases of the brief on 354-846 MHz: `~ATSC_TV` on boxes over 24 MHz wide 73 / 74 / 79 before (widest 350 MHz), 24 now, all with stations over half of them (widest 48 MHz). The DMR channel at 463.9125 MHz named 13 boxes in whole-band mode, now the 6 that are one detector column (0.48 MHz) wide.

File mode, 27 looks against the stored runs (`review_3f`), 28,692 boxes: **181 changed, 29 of them in `how` only** (label, level and waveform equal). The other references (88-108 MHz and four television looks) are below the run tool's default rate and were not run; 88-108 and 499-531 MHz are pinned captures (28 boxes, `tests/data/phase19n_changes.md`).

| look | boxes changed | what |
|---|---|---|
| X410 354-846 MHz, real time | 51 | 31 of `~ATSC_TV` (13 by the track, 13 by a signature of their own, 5 best guesses), 7 `~ATSC3_TV`, 13 best guesses at cellular downlinks: open (one is a clock line now) |
| X410 654-1146 MHz, real time | 64 | 15 P25 boxes, confirmed, up to 9.6 MHz wide: open; 29 P25 by `how` only; 18 cellular: open; 2 open ones now list what they hold |
| X410 4-496 MHz, real time | 12 | 8 `~ATSC_TV`, 4 `~ATSC3_TV`: open |
| 69-119 and 73-123 MHz | 20, 2 | FM: boxes of 1.2 to 2 MHz over one or two stations, and across a station's edge |
| 2107-2157, 1929-1991 MHz | 17, 1 | boxes across a carrier's edge; 6 are clock lines now |
| 814-876 MHz (sweep) | 6 | P25 |
| 170-220 MHz (sweep_b) | 8 | `~ATSC_TV` |
| 18 others | 0 | |

Of the 150 that are open or a guess now, boxes that an older rule (`keep_inside`) opens say nothing of what they hold: `contains` is written by the last rule only. **That part of the brief is not finished in file mode.**

![354-846 MHz, time-only mode, before and after](../../figures/phase19n_wide_boxes_time_only_before_after.jpg)

## 3. C: P25 at 851.5873 MHz in frequency mode

**No fault: the snippets hold 0.09 s of the 0.47 s of this channel**, and one frame sync more or less decides. Compared with the recording piece by piece, the stream's samples of the channel are the recording's (coherence 1.0) at 0-0.03, 0.095-0.125 and 0.159-0.189 s and filler elsewhere. Boxes lie over the
channel for longer, but their cut-outs are not used: the snipper's low-pass lets a stronger neighbour fold into them above -25 dB (`SnippetStream._decide`), and decoding a neighbour at the wrong frequency is what that rule prevents.
The recording has nine syncs there, two of them in those pieces: 0.179 s, always found, and 0.164 s, 5 ms after a piece begins. The verifier needs two. With twelve other draws of the filler the second was found in seven, at any level from -10 to +10 dB. What tipped it in phase 19M was the draw under a sync
at the edge of a cut-out, not the floor's height.
Stream time: nine syncs in 0.5 s of signal and a fifth of the time usable make 3 to 4 a second; two are there with 95 % after about 1.5 s.
With this phase's change of `_enlist` the channel search looks at 851.587 MHz itself in frequency mode: on NumPy it verifies there, on the device, with the other table of filler, it does not.

The others file mode confirms, for the same reason: at 851.387, 852.087 and 853.550 MHz none of the recording's syncs lies in a usable piece (8, 3 and 3 of them); at 855.237 MHz one of three does. 851.812, 852.187 and 853.100 MHz, the strongest of their neighbourhood, are confirmed.

## 4. D: a box inside one carrier named for another

The plug-in knew the wrong edge. In frequency mode the carrier at 3809.28 MHz ended at 3819.8 MHz and that of 3851.04 MHz began there; file mode, whole-band and time-only mode have 3839.7 to 3840.1 MHz. The edge is put where the spectrum changes least from frame to frame, and in
a band put together from cut-outs nothing changes less than the filler. There the detector's boxes are asked now (`live_emitters.BoxGuard`): the edge is the frequency between the two blocks that boxes cross for the least time (0.50 s at 3840 MHz, 0.66 s around it), and
the spectrum only where no place stands out by a tenth. Result: 3839.8 MHz, and all 44 boxes inside 3799.8-3839.9 MHz say 3809.28 MHz, confirmed (21 before). A box over an edge names the carrier that holds most of it (it was: the better known one that holds half).

## 5. Before and after on recordings

Nine looks (2387-2487, 850-900, 814-876, 69-119, 2107-2157 MHz of the OTA set; 3700-3900 and 73-123 MHz of the sweep; X410 2404-2896 and, real time, 354-846 MHz), device engine, `before` is `1a098ab`.

**Entries at verified or better:** 304 / 245 / 268 before, 304 / 246 / 267 now.

| | entry | |
|---|---|---|
| new, frequency | `bluetooth_classic` 2458 MHz, verified (X410) | real: whole-band mode confirms it |
| raised, whole band | the same entry, verified to confirmed | |
| gone, time-only | P25 853.850 MHz, confirmed (850-900 MHz) | the same station twice before, from a box centred on 853.850 and one on 853.857 MHz; one entry now |
| renamed, whole band | P25 853.850 to 853.857 MHz | the same station, found on the other box |

No true entry was lost, no other gained.

**Names against file mode's own decodes** in the same box (runs `p17v/lfin`), boxes in which file mode decoded something itself:

| | right alone | right in a stack | wrong | open |
|---|---|---|---|---|
| 2387-2487 MHz, whole band | 141 to 23 | 357 to 472 | 53 to 51 | 3 to 8 |
| frequency | 144 to 26 | 353 to 464 | 46 to 49 | 11 to 15 |
| time-only | 135 to 17 | 365 to 484 | 48 to 44 | 6 to 9 |
| X410 2404-2896 MHz, whole band | 18 to 8 | 129 to 149 | 3 to 1 | 4 to 6 |
| frequency | 20 to 6 | 132 to 151 | 10 to 3 | 3 to 5 |
| time-only | 18 to 14 | 124 to 139 | 10 to 3 | 13 to 9 |

(A stack counts Wi-Fi formats and beacons found beside an entry too. One to eleven boxes a row that file mode gives two waveforms are left out.)

**Against file mode on this branch's code** (`audit_live_labels compare`; seven of the nine looks have such a run; a stack agrees when one of its waveforms does):

| boxes at verified or better | n | agrees | file mode names another waveform | best guess of the same name | another best guess | open |
|---|---|---|---|---|---|---|
| whole band | 3,730 to 3,596 | 2,273 to 2,222 | 29 to 4 | 1,141 to 1,149 | 130 to 122 | 150 to 91 |
| frequency | 2,692 to 2,575 | 1,578 to 1,528 | 34 to 4 | 901 to 893 | 126 to 120 | 52 to 30 |
| time-only | 3,376 to 3,254 | 2,046 to 1,995 | 31 to 4 | 1,157 to 1,160 | 18 to 10 | 114 to 77 |

(The rest: verified in file mode, confirmed live.) Entries: 95 / 70 / 86, of them 82 / 60 / 72 agree, as before.

**The same code ten times** (2387-2487 MHz, frequency mode): all eleven runs (with that of section 5) equal in every label, level, basis, content and entry. The six boxes at 2446 MHz went to the other entry because both explained them and the order decided; both name them now.

**Time.** the plug-in's work a frame with all the budget it wants, under the quiet slot, second and third of three runs: 2387-2487 MHz 337 and 342 ms before, 347 and 348 ms now; 850-900 MHz 205 and 206 ms before, 225 and 231 ms now. Naming is 12 ms of the
first and 9 ms of the second (104 and 108 boxes a frame), charged to the budget and counted in `seconds["names"]`.

## 6. Nothing new that is false

| set, frequency and time-only mode | runs a mode | verified or confirmed |
|---|---|---|
| white noise, 19 tunings, device | 19 | none |
| the same, NumPy | 19 | none |
| recordings with nothing on the port, device | 27 | none in frequency mode; time-only: `bluetooth_le` at 2480 MHz, one packet, -5.4, X310 at 2397-2497 MHz: the entry of phase 19M's report, a device beside the radio |
| the same, NumPy | 11 of 27, stopped | none |
| hard sources, NumPy | 53 of about 280 scenes, stopped (up to 5 minutes a scene) | none |
| hard sources, device | **not run** | |

The noise, the scenes and the device runs were made after the last change to intake; naming was made faster between them, with equal labels.

## 7. Suites

| suite | GPU | NumPy |
|---|---|---|
| fast | 3,313 passed, 2 skipped | 2,897 passed, 418 skipped (before the last two changes to intake) |
| live list with `tests/test_live_order.py`, `tests/test_live_names.py` | 315 passed | 271 passed, 43 skipped, 1 failed; the failing file passes since the fix (`explained` for a box the rule opens), the list was not repeated |
| `tests/test_argus_*.py`, `tests/test_annotations.py` | 102 passed | within the fast suite only |
| nine captures and four derived looks | 13 passed (`batch-cupy-device`), with the new pins | 13 passed (`batch-numpy`) |
| synthetic set, 243 captures | 1 passed (device) | |

The GPU columns of the first three rows and the synthetic set were run one commit before the head's code: after it came only the faster search for the entries that name a box (2387-2487 and 850-900 MHz replayed on both: every label, level, basis and entry equal). A second run of the live list on the head was cut off.

## 8. What got worse, and what is not finished

- **Fewer single names on 2.4 GHz.** 720 to 940 boxes a mode say `A|B` where they said one name. Where file mode knows, the one name was right more often than not (first table of section 5, "right alone"). The stack is what is known of them; a packet found in the box still decides.
- **Boxes that lost a name that was right.** On 850-900 MHz in frequency mode 10 boxes in which file mode decodes P25 were named for the held channel 100 kHz beside them; their own (852.087 MHz) is not found in the snippets (section 3), so they are open now.
- `waveform` and `entry` of a stack are its first one's. Whoever reads only these sees one of two.
- Best guesses can still depend on whether `lmr_analog_nbfm` is in the library (1.3).
- P25 at 851.587 MHz in frequency mode is verified on NumPy and not on the device: **part E was not done**, the two engines still fill gaps from different tables, and such a station hangs on the draw.
- 28 pinned boxes changed (`tests/data/phase19n_changes.md`), among them two boxes 0.9 MHz wide about one FM station: open, with the station in `contains`.
- Not done of the brief: E; `contains` for boxes that `keep_inside` opens; the removals on `main` for five looks; the hard sources on the device; the X410 2.4 GHz residue (1.4).

## 9. Files

- New: `nacw/pipeline/live_names.py`, `tests/test_live_names.py`.
- `emitters.py`: `NAME_SHARE`, `DRAWN_HZ`, `cover_share`, `not_filled` new; `fills` rewritten; `explain`, `carriers_of` and their three callers take the detector's column instead of eight of them. `cascade.py`: one call after `label_boxes_from`.
- `live_basis.py` (packets of every entry in a box), `live_emitters.py` (`_emit_hits`, `BoxGuard`, a station as wide as its HD Radio), `intake.py` (`_enlist`, `_sweep_rested`), `scheduler.py` (hooks), `loop.py`, `follow.py`, `annotation.py` (`contains`).
- `tools/audit_live_labels.py`: reads the names; a stack agrees with file mode when one of its waveforms does.
- `docs/PLAN.md` (live loop), `docs/ARGUS_BRIDGE.md`, `docs/ANNOTATIONS.md`.

No bound, threshold or gate of a verifier or demodulator was changed.

## 10. Reviewer's runs

Replays on the head before the merge with wave 3G against `main` before this package; suites, file mode and negative sets on the head merged with wave 3G (55 waveforms). Device engine unless said. Rows are whole band / frequency / time-only mode.

**Suites, merged head**

| suite | GPU | NumPy |
|---|---|---|
| fast | 3,403 passed | 2,977 passed, 426 skipped |
| live list | 317 passed | 272 passed, 45 skipped |
| `tests/test_argus_*.py`, `tests/test_annotations.py` | 102 passed | 85 passed, 17 skipped |
| nine captures and four derived looks | 13 passed (`batch-cupy-device`) | 13 passed (`batch-numpy`) |
| synthetic set, 249 captures | 1 passed (device) | |
| negative sets and verifier bounds, complete | 4,336 passed, 1 skipped | |

**Replays of nine looks**

| check | result |
|---|---|
| the same code twice | equal: 5,070 boxes and 110 entries in frequency mode, 5,070 and 116 in time-only mode |
| white noise, 38 runs a mode | no entry verified or confirmed |
| groups of absent waveforms removed | no box differs (6,111 / 6,111 / 1,615 boxes) |
| one waveform removed | no box differs on 850-900, 69-119 and 2387-2487 MHz. X410 2404-2896 MHz without `ieee802154_oqpsk`: 9 / 8 / 20 boxes differ; entries: one new in whole-band and in frequency mode, two gone and two new in time-only mode. This is the remainder of 1.4 |
| entries at verified or better, before and after | 290 / 245 / 264 equal. Whole band: one P25 station held at 853.857 instead of 853.850 MHz, `bluetooth_classic` at 2458 MHz confirmed instead of verified. Frequency: `bluetooth_classic` at 2458 MHz new, verified. Time-only: the second entry of that P25 station gone |
| boxes that differ | 2,378 of 10,507 / 1,912 of 13,059 / 2,181 of 12,806 |

| kind of change, boxes | whole band | frequency | time-only |
|---|---|---|---|
| one name to a stack `A\|B` | 933 | 718 | 936 |
| a stack to one name | 311 | 272 | 95 |
| another name or variant, verified or better both times | 572 | 375 | 565 |
| verified or confirmed to open | 351 | 358 | 368 |
| open or best guess to verified or confirmed | 123 | 176 | 170 |
| confirmed to verified | 63 | 43 | 49 |
| verified to confirmed | 78 | 46 | 7 |

Boxes at verified or better that are over twice as wide as the entry they are named for: 2,438 before, 1,566 now, all modes together. X410 2404-2896 MHz 202 / 231 / 240 to 27 / 22 / 17; X410 354-846 MHz 134 / 117 / 131 to 42 / 42 / 45; 2.4 GHz at 100 MSps 18 / 6 / 9 to none. The FM sweep rises, 82 / 76 / 85 to 100 / 103 / 103: boxes over several stations, named for the stations together.

Against file mode in boxes where file mode has evidence of its own (seven looks; the two 2.4 GHz looks have no such reference in this check):

| | before | now |
|---|---|---|
| named for a waveform file mode contradicts | 1 / 11 / 1 | 0 / 0 / 0 |
| right, one name | 157 / 135 / 208 | 108 / 73 / 154 |
| right, in a stack | 45 / 23 / 45 | 80 / 82 / 82 |
| open | 0 / 79 / 12 | 16 / 93 / 30 |

Against older file-mode runs of all nine looks, boxes at verified or better: 6,031 / 5,305 / 5,777 before, 5,801 / 5,123 / 5,578 now; of them file mode names another waveform in 229 / 162 / 607 before and 188 / 147 / 545 now.

**File mode, merged head**

23 looks against runs of `main` before this package, 30,052 boxes: 190 changed, 29 of them in `how` only and 2 open ones that now list what they hold. Look for look the counts are those of section 2 (51, 64, 12, 20, 2, 17, 1, 6); 170-220 MHz was not run here, 88-108 MHz was (17 boxes, the pinned ones). Four ISM 900 looks against runs of wave 3G's head, 5,513 boxes: none changed.

| the other 159 boxes | boxes |
|---|---|
| confirmed to open | 48 |
| confirmed to a best guess (`~clock_interference`, 2144.3-2145.5 MHz) | 6 |
| confirmed to verified | 2 |
| verified to open | 43 |
| best guess to open | 60 |

No box gained a name and none changed to another waveform's. 96 of the 159 are on the three X410 looks at 491.52 MSps: boxes 1 to 150 MHz wide over 6 MHz stations, 12.5 kHz channels and carriers. The narrow ones were looked at one by one on the FM looks: the seven verified boxes at 92.71-92.73 and 95.74-95.77 MHz (48 to 168 kHz wide) lie beside the stations at 92.5 and 95.5 MHz with their HD Radio sidebands (to 92.7 and 95.7 MHz), not on them. They had the neighbour's name through the track.

**Judgement**

- The hand-back holds in every count that was repeated.
- What it buys: no live box named for a waveform that file mode's own evidence contradicts (13 before); over-wide named boxes down by a third, by nine tenths on the 2.4 GHz looks; names that do not depend on which absent waveform groups are in the library.
- A stack is the usual answer now where several waveforms are held on one channel: 718 to 936 boxes a mode, most of them on 2.4 GHz. On the seven looks with a reference, right with one name falls from 500 to 335 boxes over the three modes and right in a stack rises from 113 to 244. A deterministic choice between held waveforms by shape would give single names back; it is not in this package.
- Where the entries of a record on a channel are of several kinds the label is the record's name (`~WiFi_2.4GHz`, `~FM_broadcast`) and the variant is in the entries only.
- 351 to 368 boxes a mode went from verified or confirmed to open. Most are far wider than what was found in them. Among them are 14 boxes of the 354-846 MHz look and 10 P25 boxes of 850-900 MHz in frequency mode in which file mode has evidence of the box's own (section 8).
- `NAME_SHARE` (half) and `DRAWN_HZ` (400 kHz) were chosen on these recordings. At 491.52 MSps a 12.5 kHz channel cannot name a box of several detector columns any more; such a box is open and lists the channel.
- The remainder on X410 2404-2896 MHz stands (8 to 20 boxes, up to four entries). A remedy was written and not replayed; it is not in the repository.
- Not done, as section 8 says: one noise table for both engines, `contains` for the boxes `keep_inside` opens, the hard sources on the device.
