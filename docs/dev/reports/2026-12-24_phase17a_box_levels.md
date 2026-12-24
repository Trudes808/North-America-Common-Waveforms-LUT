# Phase 17A: a box claims only what the carrier in it earned, and never the receiver's image of a packet

Branch `phase17a-box-levels` from `review-merge` `8909eee`. Not pushed. 2026-12-24. Code: `beb5503` (later commits hold documents, figures and this report).
Scratch: `/tmp/claude-1072903897/s/319337503655/scratchpad/p17a/`, called `<s>` below. "Before" is `p14p/r2`, "after" `<s>/r3`.

## What a confirmed box means now

**What is in a confirmed box was confirmed, at that frequency.** Its level and its waveform are those of the carrier that lies in it, not those of another carrier of the same merged track, and what it holds is not
the receiver's copy of an emission elsewhere in the band. A box over two carriers takes the better one; a confirmed box can still hold a second, weaker thing (`also`, `contains` and `nacw:emitters` name it).
Two limits: a copy is recognised only where the recording holds the mirrored frequency, and what folds in from outside the band is not recognised at all (section 6).

**372 of 60,960 boxes in the 61 wide looks changed label, level or waveform**: 345 take another level or waveform from the carrier in them, 8 are copies made by the receiver, 19 best guesses followed the tracks that
rested on such copies. No other box changed. **Seven false confirmed boxes were found on copies, not two**: the audit's command sees only copies whose original was decoded too.

## 1. A box takes the level and the waveform of the carrier in it

`emitters.keep_inside`, with `carriers_of` (new). For a box that has its label from an always-on track, among the carriers of the record that were placed on channels of their own:

- **In the box**: a carrier that holds a tenth of the box's width. **It gives its level** when it fills the box (0.3 of the width, a detector column of padding, as before), or when the box holds at least half of the carrier. A slice
  of a confirmed neighbour at the edge of a box gives nothing.
- **Two carriers**: the better one gives the level; `also` names the waveform of the other. The box keeps the track's waveform where a carrier of that waveform has the level, else it names that of the carrier with the widest part.
- **Better than the track?** Never where the ladder settled the track. A track labelled from these carriers has the level they reach *together*, so there each box has its own, up or down.
- **One station is one carrier**: FM and the HD Radio at the same centre count with their joint band (else 18 sideband boxes of a pinned station would have lost `/stereo`).
- A level that is lowered is written `~label` with the reason in the evidence ("here the lte_downlink carrier at 2125.0000 MHz, verified"). The annotation of such a box no longer copies the payload state from the track's decode.

| look | boxes | before | after |
|---|---|---|---|
| OTA AWS downlink 2107-2157 MHz | 169 on LTE 2125.0 MHz | confirmed | verified |
| OTA FM 69-119 MHz | 68 on FM 96.3 MHz (the audit's 67 and one beside it) | confirmed, `hd_radio_fm` | verified, `fm_broadcast` |
| the same; FM 73-123 MHz | 2; 12 on FM 94.7 MHz | confirmed, `hd_radio_fm` | confirmed, `fm_broadcast` |
| OTA PCS downlink 1929-1991 MHz | 62 on LTE 1977.5 MHz | confirmed, `nr_fr1_dl` | confirmed, `lte_downlink` |
| PCS 1929-1991 MHz (sweep_b) | 9 on NR 1938.15 MHz | verified, `lte_downlink` | verified, `nr_fr1_dl` |
| X410 PCS / AWS, both geometries | 4 + 3 on NR 1938.15 MHz | confirmed, `lte_downlink` | confirmed, `nr_fr1_dl` |
| X410 PCS / AWS | 3 on LTE 2175.0 MHz; 1 on LTE 2160.0 MHz with a slice of the confirmed 2150 MHz | confirmed | verified |
| 850 MHz downlink, OTA; sweep_b | 2; 1 on LTE 889.0 MHz | confirmed, `nr_fr1_dl` | confirmed; verified, `lte_downlink` |
| C-band 3700-3900 MHz | 8 on NR 3851.04 MHz (3840 to 3900 MHz) | confirmed | verified |
| C-band 3800-4000 MHz | 1 on the same carrier | confirmed | verified |

**The C-band row: why 100 MHz wide.** `Spectrum.extent` ends a carrier where the averaged power falls 6 dB. These carriers send now and then: in the average they stand 1 to 4 dB above the noise, nothing falls by 6 dB, and every
TDD carrier reached the search's limit, 50 MHz to both sides of its block. Fixed (`_nr_apart`, `Spectrum.quietest`): two NR carriers do not overlap, and they meet in the guard band, the 1.4 MHz between their blocks whose power changes least from frame to
frame (0.8 to 1.0 dB there, mostly 2 dB and more in a carrier that sends; an idle stretch can come down to 1.05 dB, so a guard cannot be recognised by itself, only as the quietest place between two known blocks). It puts the edges at 3799.9 and 3839.7 MHz in one N320 recording, at 3839.7 MHz in a second one, at 3799.5 and 3839.6 MHz in an X410 recording, and at 2595.8 to 2595.9 MHz between the two carriers at 2.5 GHz (two X410 recordings). **Where no neighbour was found the reach is still 50 MHz.**
Eight of the audit's nine boxes are verified now. The ninth, 3800.6 to 3899.8 MHz, holds the whole decoded carrier at 3800 to 3840 MHz and stays confirmed.
In the look 3800-4000 MHz 22 boxes hold that carrier too and stay confirmed. The two tracks themselves (3840-3900 and 3800-3921 MHz) are now verified: with the right edges the confirmed carrier holds less than half of their power.

**Boxes where no carrier fills a tenth of the box.** The audit counted six. Four are 25 to 66 MHz wide and hold several television channels, each verified, as the box says: right. Two FM boxes lie beside a station (a 250 kHz box that ends 20 kHz inside the
band of 94.7 MHz; one beside 96.3 MHz): they keep the label at that station's level, because the detector draws no edge finer than that. `borrowed` still lists all six.

**Trunked and paging channels the ladder settled on the track** stay exempt. The always-on P25 boxes are 548 in 15 tracks; two of the tracks are of this kind, each 0.25 MHz wide around its own channels. No false case.

![2125 MHz](../../figures/phase17a_aws_2125_box_level.jpg)
![96.3 MHz](../../figures/phase17a_fm_963_box_level.jpg)

## 2. The receiver's image

`nacw/pipeline/images.py`, one test for every waveform, after the ladder and the search for emitters. **It asks the recording, not the decoders**, and it goes further than the brief: a find needs no twin.

**The question.** For each find of any stage: is the power at its first instant (64 / bandwidth, at least 20 us) the mirrored copy of what lies at 2 fc - f at that instant? With the spectrum X of that instant an image has X(-k) = a conj(X(k)). The share of the find's power that is such a copy is
|sum X(k) X(-k)|^2 / (sum |X(k)|^2 sum |X(-k)|^2) over the channel. **An image: share 0.5 or more, 20 dB weaker or more, and 0.1 of the whole event.**

- *Why the samples and not the identity*: few events carry one, and two channels of one trunked system carry the same. In the tests a P25, DMR, FM or 802.11b signal 30 dB below its own copy from a moment earlier, at the mirrored frequency, keeps its label; its image loses it.
- *Why no twin is needed*: of 41 copies in the 61 looks only 19 had a decoded original. The others are as clear (same share, same 37 dB).
- *The share*: images 0.86 to 0.99 at first instants; on the 100 MSps look where I compared all 4,446 places, nothing else had more than 0.27. One 802.11b frame has 0.65.
- *The margin*: the images lie 35 to 37.6 dB down, on both N320 recordings that show any. 20 dB leaves room for a worse receiver; since the content decides, the margin only says which of the two is the copy.
- *0.1 of the whole event*: an event is a burst. One burst at 2426 MHz begins with an image and goes on with an advertising packet of its own, 17 dB stronger.
- A narrow channel's first instant is long (5 ms for P25), so such a channel is asked four times, and every time only when one of these is an image.

**What becomes of a copy.** Its events leave the pool, so no bound, no integrity bit and no identity counts them; an emitter or a track that rests on them loses its level (`settle_again`). A box it fills is `~receiver_image`, a best guess, `how = receiver artefact`, in the colour of
the other receiver artefacts. Its evidence: "the receiver's image of the bluetooth_classic emission at 2466.97 MHz at the same instant, mirrored about the tuned 2437.0000 MHz, 37.1 dB weaker, its spectrum reversed" (the last part where the original was found and the
waveform reports the sense: BR/EDR and P25; reversed in all 19). New record `receiver_image`, no waveform.

| look | finds | copies (with a decoded original) | boxes they fill: before | after |
|---|---|---|---|---|
| sweep 2.4 GHz, 100 MSps at 2437 MHz | 6,494 | 21 (14): BR/EDR 19, LE data 2 | 2 confirmed BR/EDR (2407.03 and 2408 MHz), 1 best guess | 3 `~receiver_image` |
| sweep 2.4 GHz, 200 MSps at 2450 MHz | 5,927 | 20 (5): BR/EDR 19, 802.11b 1 | 4 confirmed BR/EDR (2455, 2470.00, 2471, 2473 MHz), 1 confirmed 802.11b (2458.6-2472.3 MHz) | 5 `~receiver_image` |
| the other 59 wide looks, X410 included | | 0 | | |

The audit knew 2407.03 and 2470.00 MHz; the other five confirmed boxes lie on images whose original was not decoded. Two tracks rested on images: one is open again (its 7 best guesses with it), one is now `Bluetooth_LE/2M`, which two
of its own boxes confirm (12 best guesses follow).

Labels at verified or confirmed in the 61 looks, before and after, every difference one of the above:

| | BR/EDR | 802.11b | P25 | DMR | FM (with HD Radio) | LE, LE data |
|---|---|---|---|---|---|---|
| before | 1,753 | 253 | 654 | 0 | 1,105 | 2,288, 317 |
| after | 1,747 | 252 | 654 | 0 | 1,105 | 2,288, 317 |

![The packet and its image](../../figures/phase17a_bluetooth_image.jpg)
(The colour scale is each panel's own.)

**Below 50 MSps** (the six 2.4 GHz looks, run before and after): 13 more images, on seven boxes that said confirmed (one at 2427 MHz, six in the look tuned to 2462 MHz of the sweep). With the seven copies at the edge of a band (next paragraph) 14 boxes and
32 that followed their tracks changed: 21 are open, 11 follow their track to `~WiFi_2.4GHz/DSSS`.

**The edge of the band.** Built: of two finds of one waveform one sample rate apart, at one instant, the lower keeps its label and its evidence names both frequencies; the other is a copy (`~receiver_image`, "the edge of the band"). In the 20 MSps recording tuned to 2462 MHz 31 packets had been found at 2452 and at 2472 MHz: the seven boxes at 2472 MHz are copies now, three boxes at 2452 MHz keep "confirmed" and name both.

**Folding from outside** (counted, not fixed). In the label files of the 61 looks no box is verified or better, on its own events, outside the bands of its waveform (7,763 boxes). 74 lie within 6 % of the rate of an edge, in a band the
waveform also uses one rate away; one look cannot say which of the two places is right.

## 3. The live loop and the plug-in

**A level.** An entry has one channel, and its level comes from results on that channel, so an *entry* cannot borrow. A *box* could, in two ways, both closed:
the extents of NR carriers overlapped as in file mode (now `_nr_apart` here too), and a box in the 3 % of slack around a confirmed carrier was given to it although it lay in a verified neighbour's own band (`Ledger.carrier_match`, `_carrier_holding`). A merged box
takes the best level at which the emitters *of that level* hold half of its power, so its level is always earned inside it.

**An image.** `live_images.py`: a result that would open or raise an entry is asked the same question first, once for every rise in level. An entry whose newest boxes are copies takes the best guess `~receiver_image`. `LiveConfig.images`, on by default.

| replay (`c4fa726`), a clock that counts calls, NumPy | entries | boxes | what changed |
|---|---|---|---|
| OTA AWS 2107-2157 MHz | 33, as before | 2,972 | 2 boxes on the edge of 2125 MHz had the level of 2137.5 MHz (confirmed); now verified |
| OTA FM 69-119 MHz | 135, as before | 3,430 | nothing; no box had another station's level |
| C-band 3700-3900 MHz | 13 -> 14 | 168 | 2 boxes above 3859 MHz lose "confirmed". **46 boxes between 3840 and 3859 MHz still name the carrier at 3809.28 MHz**: the live loop does not average, so it does not know the carrier at 3851.04 MHz |
| sweep 2.4 GHz at 2437 MHz | 154, as before | 2,168 | nothing: one copy was taken out of one result, no entry rested on copies |

A live label is written `~` and `entry_level` is the level its entry proved, not a claim about the box; bare is only what decoded itself. So the 46 name the wrong carrier; they do not say that the box was confirmed. **Whoever reads `entry_level` (in the plug-in: `level`) as the box's own is misled there**, and a fix needs the averaging search in the live loop.

**The plug-in** runs this loop and has no level or waveform of its own. The image test needs whole-band samples: with time-only snippets it works, **with frequency-mode snippets, which ARGUS sends today, it cannot** (the mirrored frequency was not delivered), and an image there
is still confirmed. The edge of the band is not joined in the live loop.

## 4. What was run

Final code `beb5503`. What differs from the commit named in a row cannot reach what the row tests: after `d6df259` only `Copies.label` / `clean` (they run where there are copies) and `Ledger.beside_carrier` (live) changed.

| what | commit | result |
|---|---|---|
| 61 wide looks against `p14p/r2`, `cmp_boxes.py` | `d6df259` | 60,960 boxes; every changed box in a class of sections 1 and 2; 0 fallbacks in either stage engine |
| the two looks with copies again | `10db43c`; the 100 MSps one also `beb5503`, equal | equal but for the 802.11b box, which `d6df259` left open because a Bluetooth packet crosses it |
| `audit_false_positives borrowed` | the same runs | no box with another carrier's level or waveform; the six boxes no carrier fills a tenth of are left (section 1) |
| `audit_false_positives images`, the two looks | `10db43c` | 13 and 5 pairs found, no Bluetooth label on a weaker one. The pools, which held addresses, are deleted |
| nine captures and four derived looks | `beb5503`; `d6df259` | 13 `batch-cupy-device`, 9 `batch-cupy`; 13 `batch-numpy`, 13 `legacy`. **No pin changed** (`tests/data/phase17a_changes.md`) |
| synthetic set | `beb5503`; `d6df259` | passes on the device engine; on `batch-numpy` |
| fast suite | `beb5503` | GPU 2,502 passed; NumPy 2,189 passed, 313 skipped |
| live-loop tests | `beb5503`; `8ea321f` | CuPy 185 passed; NumPy 182 passed, 18 skipped (with `tests/test_images.py`) |
| `tests/test_argus_*.py` | `beb5503`; `8ea321f` | GPU 52 passed; NumPy 41 passed, 11 skipped |
| new tests | `beb5503` | 8 in `tests/test_emitters.py`, 16 in `tests/test_images.py` (one compares the device with the host) |

**Cost** (quiet slot, three alternating runs, seconds of a whole run and what the new parts take):

| look | whole run before | after | the new parts, seconds | share |
|---|---|---|---|---|
| OTA AWS 2107-2157 MHz, 50 MSps | 14.1, 13.4, 13.6 | 14.0, 14.0, 13.9 | 0.004 asking 74 results, 0.006 more in `keep_inside`, 0.02 more in the averaged spectrum | 0.2 % |
| sweep 2.4 GHz, 100 MSps (6,494 finds) | 25.1, 25.0, 25.2 | 25.3, 25.3, 26.1 | 0.13 asking, 0.045 taking copies out, 0.015 tracks and boxes | 0.8 % |

The first row was timed on `10db43c`, which made the cleaned pool twice; nothing else differs there. The sums over the channels are made on the device in batches, four numbers a find come back.

## 5. What got worse

- **258 boxes are no longer confirmed**: 251 are verified, 7 are copies. That is the purpose; but the carrier at 2125.0 MHz (169 boxes) is real, and the X410 recording confirms it.
- **7 best guesses became open and 12 name another waveform in the wide looks, 21 and 11 in the narrow ones**, because the track they followed rested on images. Some of the open ones are surely Bluetooth.
- **One box** of the look 3800-4000 MHz lost "confirmed" though 16 MHz of the decoded carrier lie in it (3824 to 3928 MHz): less than half of the carrier, less than a third of the box.
- **Time**: 0.8 % on the busiest of the two timed looks (the table above).

## 6. Not done, and doubts

- **Frequency-mode snippets** see no images (section 3). ARGUS would have to send the mirrored band with a weak find; `wanted_cuts` could ask for it.
- **An NR carrier without a neighbour** still reaches 50 MHz to both sides of its block. A box there could take its level from up to 50 MHz away if another carrier lies there that nobody found.
- **A burst that begins with an image**: the BR/EDR find of the 2426 MHz burst above is kept, because the event does not say where in the burst the packet lies.
- **Images were seen on one radio only** (five recordings of one N320 on one day, 2.4 GHz). The tests make them for P25, DMR, FM and 802.11b; no real one was found, except the 802.11b frame.
- The guard-band rule rests on three guards in five recordings. It chooses the quietest place, whether or not there is a guard.
- 3450-3550 MHz: whole runs only; labels, levels and evidence read, nothing else.
