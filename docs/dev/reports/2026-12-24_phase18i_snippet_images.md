# Phase 18I: the receiver's image in ARGUS's frequency-mode snippets, and the image 17V lost

Branch `phase18i-snippet-images` from `main` `ad7d398`. Not pushed. 2026-12-24. Code: `6241ce2`, then the fix of section 6, `510fc97`; other commits hold documents and the figure.
Scratch: `/tmp/claude-1072903897/s/319337503655/scratchpad/p18i/`. "Before" is `main`, "after" is `6241ce2`.

## Result

**The question can be decided from what ARGUS sends.** The two cut-outs at mirrored frequencies give the same statistic as the whole band, so 17A's thresholds stay. Of 1,024 finds asked about on three
replays, the snippets and the recording name the same 10 as images and no other.

| replay, frequency mode | confirmed boxes on an image, before -> after | verified or confirmed entries with no box but images, before -> after |
|---|---|---|
| 2.4 GHz, 100 MSps at 2437 MHz (1,150 boxes) | 12 -> 1 | 0 -> 0 |
| 2.4 GHz, 200 MSps at 2450 MHz (721 boxes) | 14 -> 1 | 2 -> 0 |
| FM 73-123 MHz (641 boxes; no image expected) | 0 -> 0, every label equal | 0 -> 0, every entry's level equal |

The box at 2472 MHz, 0.2716 s reads `~receiver_image` again in file mode.

**A defect of `main` found on the way is fixed in a commit of its own (section 6): some snippet spectra of the plug-in were wrong.** The tables of this report were made before that fix; it changes none of their numbers except the entries of the FM look.

## 1. What was built

**A. Frequency mode** (`nacw/integrations/argus/mirror.py`; `images.compare` asks the source itself when it holds cut-outs).

- *The statistic* is 17A's: share = |sum X(k) X(-k)|^2 / (sum |X(k)|^2 sum |X(-k)|^2), an image when the share is 0.5 or more at the first instant and 0.1 or more over the whole find, and the place is 20 dB
  weaker or more. X is computed at the two places only, each from its own snippet: mixing frequency, first sample, decimation and low-pass are undone and both land on the band's own bins, under one Hann window.
- *What differs*: the sums run only over times and frequencies that both sides hold (at least half of the channel and 32 independent values); the first instant is the first one both hold, because a detector's box may
  begin after the packet. A stretch where the find goes on and nothing was delivered at the mirrored place counts against the image. The noise the stream fills gaps with is never read.
- *A neighbour folded into a cut.* Such frequencies are left out as elsewhere; where that leaves no answer the snippet is read as it came. What folds in is the copy of nothing, so it can hide an image, not make one.
- *Results* that would open or raise an entry are asked in the place 17A gave the question (`live_images.py`).
- *Boxes are asked too, which the brief did not ask for.* Most image boxes lie on channels where a real packet was confirmed at another time, and took that entry's label: of the 26 confirmed image boxes above, 3 belong to an entry with no
  other box. Every box with a mirrored box of ten times its energy or more is asked over its whole length; with a share of 0.5 or more it is `~receiver_image`, a best guess, and `evidence` (a new field of the label) names the frequency and the
  level. The ledger is not touched by this. At most a quarter of the time given to `work` goes there; the rest waits.

**When nothing was delivered at the mirrored frequency** the result stands, the entry's `verified_by` ends with "not asked whether it is the receiver's image: nothing was delivered at ... MHz then", and `wanted_cuts` lists the mirrored cut, after all
other requests. How often, and whether that was right:

| replay | finds without an answer | of these, images by the recording | entries at verified or better that say so |
|---|---|---|---|
| 100 MSps | 188 of 495 | 0 | 11 of 103 |
| 200 MSps | 231 of 501 | 0 | 21 of 82 |
| FM | 15 of 28 | 0 | 6 of 19 |

**B. Packets a search does not count** (`VerifyResult.places`). LE data packets with a CRCInit and an access address no link may have, of both symbol rates, are handed on as places and times without address or content. `find_images` asks about them. A copy found that way
labels the box it fills; no event, bound or track is changed by it (`Copy.listed`). File mode: the look's one lost image is back. Live loop: the places are asked and remembered; on the replays below that changed no label.

Time-only snippets and the whole-band loop keep the path of 17A.

## 2. Does it separate?

**Synthetic** (`tests/test_argus_images.py`): Bluetooth BR, LE 1M and DMR, each against its image (25 and 36 dB weaker), the same transmitter a moment later, and another transmitter (20.5, 25 and 36 dB weaker), at mirrored frequencies at the same
time. Every image is found; no emission of its own is called one; the share is above 0.5 for every image and below 0.1 for everything else; the answers equal those from the whole band. Two transmitters whose packets begin with the very same signal at the same instant stay two.
In the loop, two piconets at mirrored frequencies, 25 dB apart, both stay confirmed.

**Real**: every box with a mirrored partner in the whole sink folders, by the snippets and by the recording (`cmp.py`; share 0.5 over the box):

| look | boxes asked | images by the recording | by the snippets too | by the snippets only | no answer |
|---|---|---|---|---|---|
| 100 MSps | 363 | 41 | 40 | 0 | 15 |
| 200 MSps | 680 | 51 | 47 | 1 (share 0.52; 0.45 by the recording, 34 dB weaker) | 26 |
| FM | 93 | 0 | 0 | 0 | 7 |

Where the other side was less than 20 dB stronger the largest share was 0.08.

## 3. Measurement 1: plug-in replays

The sink's recorded snippets, one pass, budget 1000 x real time, a clock that counts calls (`plug.py`); `main` run twice gave the same labels and entries (checked on the 200 MSps look). "On an image": more than half of the box's power in the recording is the mirrored copy and it is 20 dB weaker (`judge.py`).

- **100 MSps**: 25 boxes lie on an image. Before: 12 confirmed, 13 open. After: 24 `~receiver_image`, 1 confirmed (2408.5 MHz at 0.560 s, share 0.4999: the box is three times as wide as the packet).
- **200 MSps**: 22 boxes. Before: 14 confirmed, 8 open. After: 20 `~receiver_image`, 1 open, 1 confirmed (2474.1 MHz at 0.096 s: a neighbour 20 dB stronger than the image folded into its cut).
- **By file mode's list** (3 and 5 rows on these looks; 2 and 1 of them lie in frames these replays contain): before, both boxes of the 100 MSps look confirmed and that of the 200 MSps look open. After, one is `~receiver_image`, one is the box at 2408.5 MHz above, the third stays open (share 0.49).
- **The audit's `images` command** on the plug-in's labels: 1 confirmed BR/EDR box where only the weaker packet lies before, 0 after (100 MSps); 0 and 0 (200 MSps).
- **Results refused**: 3 and 7 finds taken out, 1 and 2 results that rested on nothing else.
- **FM 73-123 MHz**: all 641 labels equal, all 52 entries at their level. Only the sentence in `verified_by` and the extra `wanted_cuts` are new.
- **Time-only, the same three looks**: every label and every entry equal. **The whole-band live loop** (CuPy, the same three looks): ledger and boxes equal, value for value.

![before and after](../../figures/phase18i_snippet_image.jpg)
The packet at 2467 MHz is an open detection in both: no stage decoded it. Its image shows that no twin is needed.

**The one box only the snippets call an image** (2420.4 MHz at 0.166 s, 200 MSps, share 0.52; 0.45 by the recording) was an open detection before, and nothing speaks for an emission of its own: file mode gives the same place and time only a best guess that followed its track, "no own evidence".

**A box that itself passed a demodulator** keeps its label whatever the box question says (`StreamLoop._read`); on the three replays no box was both. The rule is for a box that holds an image and a packet of its own: that packet was asked by itself before, and was no image or had no answer.

## 4. Measurement 2: file mode, 61 wide looks

Whole runs on the device engine against `p17v/lfin`: **1 of 60,960 boxes changed**, no fallback in either stage engine, no verified or confirmed label changed.

| look | box | before | after |
|---|---|---|---|
| 100 MSps | 2472.2 MHz, 0.2716 s | `~Bluetooth_BR_EDR/BR`, best guess (followed its track) | `~receiver_image`: of what lies at 2401.99 MHz at the same instant, 37.2 dB weaker |

The other seven image boxes of the 61 looks are the same as before.

## 5. Measurement 3: suites, on `6241ce2`

| suite | result | `ad7d398` had |
|---|---|---|
| fast, GPU | 2,558 passed | 2,540 |
| fast, NumPy | 2,241 passed, 317 skipped | 2,227, 313 |
| nine captures and four derived looks | 13 passed on `batch-cupy-device`, 13 on `batch-numpy` | 13, 13 |
| synthetic set, device engine | passes | passes |
| live-loop list | CuPy 201 passed; NumPy 183 passed, 18 skipped | the same |
| `tests/test_argus_*.py` | GPU 70 passed; NumPy 55 passed, 15 skipped | 52; 41, 11 |

After the fix of section 6, on the same tree as `510fc97`: `tests/test_argus_*.py` 72 passed on the GPU, 56 passed and 16 skipped on NumPy; live-loop list on NumPy 183 passed, 18 skipped. File mode was not repeated: it reads nothing from `stream.py`.

18 tests are new (`tests/test_argus_images.py`), and one for the fix. Not run: the engines `legacy` and `batch-cupy`, and the complete negative sets (the brief does not ask for them; the bounds of LE data are untouched).

No pin changed (`tests/data/phase18i_changes.md`); one assertion of an older test was narrowed there.

## 6. A defect of `main`, fixed in 510fc97

`_SnippetChannelizer._czt` (`stream.py`) batched cuts whose transform length fits each cut alone (its samples + its bins), but used the longest cut and the most bins of the *batch*. Where the two together exceed the length, the spectra of the long cuts came out wrong,
in every plug-in run in frequency mode since phase 4A. The length now holds both (one line). The test `test_a_cut_s_spectrum_does_not_depend_on_its_batch` fails without the fix, passes with it on NumPy and on the device, and compares with the transform written out.

| replay, frequency mode, clock counting calls | batches too short, before -> after | spectra wrong by more than 1 %, before -> after | labels changed (name, level) | entries changed |
|---|---|---|---|---|
| 100 MSps | 36 of 378 -> 0 | 27 -> 0 | 0 of 1,150 | none |
| 200 MSps | 39 of 391 -> 0 | 29 -> 0 | 0 of 721 | none |
| FM | 53 of 315 -> 0 | 111 -> 0 | 0 of 641 | 2 more, verified |

No label and no entry is lost, and the image counts of section 3 are the same (12 -> 1, 14 -> 1, entries 2 -> 0). In FM, 8 boxes now list HD Radio under `also`, 45 boxes go from confidence 0.824 to 0.830, and 87 name the same entry by another number. The two new entries:

- **HD Radio at 93.7 MHz**: file mode's stored run has it there too, verified (and FM at 93.7 MHz confirmed).
- **FM at 95.1 MHz: file mode does not have it, and I think it is false.** It lies between the confirmed stations at 94.7 and 95.5 MHz, 25 and 21 dB below them, with a weak pilot (2 % injection, 12.6 dB, log10 Pfa -6.4) and no RDS. On the wide recording the verifier passes it over the whole
  second and not over 0.3 s. The whole-band live loop and time-only mode have the same entry on `main`: the fix makes frequency mode agree with them. It is a matter for `fm_broadcast`, not for the snippets.

The loop's time (wall clock, three alternating runs, **while the review's suites ran**, so noisy): 100 MSps 6.3, 7.6, 6.9 s before and 6.5, 7.7, 6.7 s after; 200 MSps 15.9, 13.8, 14.5 and 15.1, 15.5, 14.2; FM 1.8, 1.6, 1.5 and 1.8, 1.6, 1.9. No difference beyond the noise.

## 7. Cost

Quiet slot, wall clock, three alternating runs, snippets on the device, seconds of the loop's work (before the quarter limit was added, which does not act at this budget):

| look | before | after | asking results | asking boxes | share of the loop's time |
|---|---|---|---|---|---|
| 100 MSps, 25 frames | 5.87, 6.07, 6.00 | 6.30, 6.48, 7.05 | 0.14 to 0.15 | 0.24 | 6 % |
| 200 MSps, 12 frames | 12.61, 12.92, 12.35 | 13.28, 13.13, 12.81 | 0.11 to 0.12 | 0.24 | 3 % |

The boxes of one frame take 1 to 33 ms (10 ms in the mean) at 100 MSps and 6 to 39 ms (20 ms in the mean) at 200 MSps. **At 200 MSps that is most of a frame's 28 ms**; hence the limit of a quarter of the loop's time. A loop with little time will name some image boxes late, or not at all if their samples are gone by then.

## 8. What got worse

- **11 boxes lost a confirmed label without lying on an image**: 4 near 2456 MHz (100 MSps), 7 between 2460 and 2467 MHz (200 MSps). They had it from entries that were opened by an image, or whose channel is searched at another time now. For 7 of them file mode names another waveform (LE/2M or 802.11b), so BR/EDR was wrong there; for 4 it agrees with the lost label (LE/2M three times, BR/EDR once). 27 more boxes name another waveform or variant for the same reason.
- **One real entry is missing after one pass at 200 MSps**: BR/EDR at 2460 MHz, confirmed before. Its channel was not searched, because the order of the work changed. In a second pass over the same recording it is found. BR/EDR at 2480 MHz is verified instead of confirmed: one of its two packets was an image.
- **Time**: 3 to 6 % of the loop's work.

## 9. Not done, and doubts

- Two of the 47 image boxes are still confirmed (section 3).
- The label of an image box comes with the first `work` after its batch; `classify_batch` answers with the channel's label first.
- The tuned centre must be right. ARGUS does not send it in frequency mode; with a guessed one no image is found (`docs/ARGUS_BRIDGE.md`).
- The C++ side does not carry the new `evidence` field. Nothing there was changed or compiled.
- Images were seen on one radio only, at 2.4 GHz; the DMR and LE cases are synthetic.
- The edge of the band is still not joined in the live loop.
- 3450-3550 MHz: whole runs of the pipeline only; label and level columns read.
