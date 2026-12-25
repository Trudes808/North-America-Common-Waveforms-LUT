# Phase 19L: are the live loop's and the plug-in's verified and confirmed labels true?

Branch `phase19l-live-audit` from `main` `676d209`. Not pushed. 2026-12-24.

**The owner's question, for the live path: are the verified and confirmed labels false?** As a list of what is on the air, hardly: no confirmed entry was found false in any of the three modes, and of 945 / 838 / 860 verified or confirmed entries (whole band / frequency / time-only snippets) 2 / 5 / 2 were false in kind (LTE-M beside one LTE cell; in frequency mode three uplinks that ARGUS's mixer made, found while tracing, section 5.8) and
1 / 1 / 1 was an uplink true of another place than its box; those are fixed. As a statement about one box, often unproven and sometimes false: the level is the channel's, file mode finds that waveform decoded in only 41 to 44 % of such boxes, and decodes another one in 4.0 to 4.5 % (3.6 to 4.2 % after the fixes). Every box now says
in a new field, `basis`, what its label rests on, and **`emitter_piece` ("the carrier" in the tables below) carries file mode's name in 98 to 100 % of its boxes, `packet_here` ("a packet in the box") is borne out by a decode in 75 % and contradicted in 3 %, and `channel_entry` ("the channel") is no more than an estimate, whatever its level says.**

Scratch: `<scratchpad>/p19l/` (`<s>` below). File mode's runs: `<scratchpad>/p17v/lfin`.

## Part 1: the audit (written before any file under `nacw/` was changed)

Tool: `tools/audit_live_labels.py`. Three modes: the whole band through the live loop (`band`), and the plug-in on frequency-mode snippets (the sink's own files where they exist, else cut the same way) and on
time-only snippets cut in memory. One pass over the whole recording, unlimited budget, a clock that counts calls. 42 looks: every wide look of the N320 with a detector box, and 8 of the X410 (all 15 of
phase 15L but its two derived looks, which have no stored file-mode run; every look 16F, 17A and 18I named). Four looks touch 3450-3550 MHz: whole band and the sink's own snippets only, label columns read.

### 1.1 Findings, most serious first

**1. "Confirmed" on a box is mostly not about the box.** Of the boxes that are handed verified or confirmed, file mode finds that waveform at that level *in the box* in 41 to 44 %; in 4.0 to 4.5 % it decodes something else there.
See 1.4. Nothing in the plug-in's fields tells the two apart: `level` is the entry's, and only 0 to 3 boxes of a mode were ever marked as decoded themselves.

**2. LTE-M verified where there is none (2 looks, all three modes: 6 entries).** The LTE cell at 2137.5 MHz (OTA and sweep_b, 2107-2157 MHz) gets an `lte_m` entry "PBCH repeated", log10 Pfa -4.4 to -8.0. Its own MIB, read with a passing CRC in
both recordings, says that no SIB1-BR is scheduled, that is, no LTE-M. Cause: the repetition test correlates each PBCH symbol with the places where TS 36.211 6.6.4 puts copies and takes any likeness for a copy. In this cell
all symbols are alike: the same statistic at places that hold no copy (the same table moved by 4, 6, 8 and 14 slots) passes the verifier's 10^-4 in 25 of 40 cases, down to 10^-23.9; at the table's own places in 9 of 10, down to 10^-19.6. A steady line in the
middle of a cell does it (made: 10^-775 at the copies' places, 10^-715 elsewhere). File mode has the entry nowhere, because it does not ask about LTE-M on a merged track.

**3. An uplink's evidence can lie outside the box it is written to (4 entries).** `nr_ul` and `lte_ul` have no channel of their own; the verifier reads a band wider than the box, and the live loop takes whatever it finds there. A box over
3862.9-3919.7 MHz is "NR uplink, verified" in all three modes, on 6 or 7 resource blocks at 3850.6 or 3860.0 MHz (real uplinks, bounds to 10^-26.9; the box is a frame of the downlink at 3851 MHz), and it hands the label to 7 to 17 boxes.
In frequency mode a box over 834.2-842.4 MHz is an LTE uplink for two blocks at 832.2 MHz (corrected later: that signal does not exist, 5.8 A). File mode counts only events inside the box (`attribution`).

**4. The live loop does not know the carrier at 3851.04 MHz (known).** Over the whole second 71 of the 249 boxes of the 3700-3900 MHz look lie between 3840 and 3859 MHz and are told "confirmed" from the carrier at 3809.28 MHz; the brief's 46 are those of the first
0.34 s. The same in the 3800-4000 MHz look and in both plug-in modes.

**5. A line beside a carrier is the carrier's (61 / 55 / 50 boxes in band / frequency / time-only).** A carrier's band has 3 % of slack. A box that lies wholly in the slack, past the edge, is taken for a piece: clock lines at 883.9 and 868.9 MHz (NR carrier 869.0 to 883.6 MHz), 2144.5 and
2145.3 MHz (between two LTE carriers) are told "confirmed". File mode names 55 / 44 / 44 of them clocks.

**Not false: FM at 95.1 MHz** (thought so by 18I). It is a weak station of its own, and so are 92.9, 95.9 and 98.9 MHz, which file mode lacks as well. Section 2.2 has the evidence.

**6. The plug-in left boxes open that its ledger explains** (under-claiming, found on the way). `StreamLoop.changes()` looks for entries that changed since the last call. An entry that is opened and folded into another one between two calls was never seen, and its boxes stay
`signal` for good. In my replays, which ask once at the end, that was 5,430 of 84,548 boxes; the tables below count them as the ledger has them.

No confirmed *entry* was found to be false in any mode, and no verified one but those of findings 2 and 3.

### 1.2 Entries against file mode

"Agrees": the same waveform on that channel at the entry's level or better.

| mode | entries at verified or confirmed | agree | file mode verified only | file mode has it, in a wider box over the place | another 802.11 format | file mode names another waveform | file mode has nothing there |
|---|---|---|---|---|---|---|---|
| band | 945 | 786 | 43 | 92 | 3 | 12 | 9 |
| frequency | 838 | 701 | 29 | 81 | 3 | 12 | 12 |
| time-only | 860 | 714 | 39 | 81 | 3 | 11 | 12 |

The disagreements, by cause, with the verdict (band / frequency / time-only):

| cause | entries | who is right, and by what |
|---|---|---|
| Bluetooth packets (BR/EDR, LE data) that file mode labels too, inside a box wider than the channel, or under another name at that place | 84 / 71 / 72 | both: the same packets. The table of boxes gives no frequency inside a box |
| confirmed live, verified in file mode | 43 / 29 / 39 | live. File mode cuts a recording above 64 M samples into windows and pays log2 K; the live loop reads one window or adds up packets (LE data: exactly 24 bits, one pair of PDUs, less 1 bit). FM at 491 MSps: RDS over a second instead of 0.137 s |
| FM 92.9, 95.1, 95.9, 98.9 MHz; 96.3, 97.1 MHz in the X410 look | 6 / 5 / 6 | live. A spectral hump of its own on the channel in every N320 recording (97.1: X410), a programme unlike the neighbours'. File mode drops any station 8 dB weaker within 400 kHz of another |
| HD Radio 90.5, 95.5 MHz (X410) | 2 / 2 / 2 | live: confirmed in the N320 looks |
| LTE-M 2137.5 MHz | 2 / 2 / 2 | **file mode. False** (finding 2) |
| LTE-M 739, 751 MHz (X410) | 2 / 2 / 2 | live: MIB with SIB1-BR scheduled, 156 bits; confirmed in other recordings |
| uplinks beside their box | 1 / 2 / 1 | **false for the box** (finding 3) |
| other uplinks: 3884.5, 837.3, 834.3, 1877.8, 674-783 MHz | 3 / 4 / 4 | live, except 674.9 and 678.9 MHz in frequency mode, which are **false** (corrected later, 5.8 A). 837.3 MHz has a weak bound (-4.3), but its slot begins at 0.0167 ms of the 1 ms grid on which the four known finds of the recording begin (0.0167 to 0.0177); 3884.5 MHz: -44 |
| NR 874.85 MHz at the edge of an 814-876 MHz look; NR 1959.85 MHz (X410) | 2 / 2 / 2 | live: PBCH CRC, 81 to 101 and 38 bits; the first is confirmed in file mode's 850-900 MHz looks |
| DMR 452.26 and 463.91 MHz, P25 464.55 MHz (X410, second geometry) | 3 / 2 / 3 | live: 216 to 361 bits of checksums |
| Wi-Fi formats and 802.11b beside each other, 5 GHz channels 5500, 5745, 5785 MHz | the rest | live: frame checksums, or the format's own header checks. Weakest: `wifi_ht_80211n` at 2437 MHz, one PPDU, -4.5, in two recordings |

So **2 of 945, 5 of 838 and 2 of 860 entries are false in kind (LTE-M; and three uplinks in frequency mode, 5.8 A), and 1 each is true of another place than its box.** (As first written: 2, 2, 2 and 1, 2, 1.) In the other direction file mode misses six FM stations, one NR carrier and some uplinks.

### 1.3 Where nothing can be true

Written when 27 deaf looks of about a second (the detector's own boxes), 21 noise scenes and the first 7 scenes of hard sources had run; the complete counts are in the table at the end of this section, which was filled in later from the same frozen code.

- **Deaf ports**: one verified entry a mode, `bluetooth_le` at 2480 MHz on the X310: one or two advertising packets (-5.4, -9.6). Phase 12G found the same in file mode: a bare port is not deaf to a phone beside it. Not false in kind.
- **Noise**: none.
- **Hard sources**: `atsc_tv` on noise repeated at exactly ATSC's field period, all three modes (-4.6 to -26.4 as the window grows from 0.2 to 0.6 s; not verified on the 0.05 s that 16F's trials used). This is what the live path adds to the verifier alone: longer windows.

| set (code before the fixes) | runs, band / frequency / time-only | verified entries | which |
|---|---|---|---|
| deaf looks of about a second, the detector's boxes | 27 / 27 / 27 | 1 / 1 / 1 | `bluetooth_le` 2480 MHz, X310: real leakage |
| deaf surveys, short looks, boxes in tiles | 68 / 0 / 0, a third of them; stopped there | 0 / - / - | |
| white noise | 21 / 21 / 21 | 0 / 0 / 0 | |
| hard sources (scenes of up to 8 sources, 20 dB) | 184 / 60 / 60 | 2 / 1 / 1 | `atsc_tv` 521 MHz, all modes; `noaa_weather_radio` 162.475 MHz on 4-FSK, `band` (its scenes were not run in the other two modes) |

No confirmed entry in any of them. The weather radio is the known weakness 16F and 17V describe: its verifier asks for constant envelope and voice-like audio on one of seven channels, so another FM emission there passes, and its bound is floored at 10^-5 for that reason. It is not fixed here.

Again on the fixed code, a part: white noise at 19 tunings, 38 runs a mode: 0; the hard sources for `nr_fr1_dl` and `lte_m`, 10 a mode: 0; deaf surveys of the two TDD bands, 24 a mode: 0. The other scenes were not repeated on it.

### 1.4 What a box is told

Boxes that are handed verified or confirmed (band / frequency / time-only), against what file mode finds in the same box:

| the box's label is | file mode finds in the box | band | frequency | time-only |
|---|---|---|---|---|
| packets (Bluetooth, Wi-Fi, trunked radio, uplinks) | the same waveform, verified or better | 5,232 | 4,940 | 4,864 |
| | a best guess of the same name (followed its track) | 3,199 | 3,183 | 3,213 |
| | another best guess, or a clock line | 1,052 | 842 | 973 |
| | nothing: open | 1,139 | 879 | 971 |
| | **another waveform, decoded** | 833 | 646 | 713 |
| a carrier that is always on (LTE, NR, FM, TV) | the same waveform, verified or better | 2,979 | 2,248 | 2,600 |
| | a best guess of the same name (a piece of the carrier) | 3,750 | 3,455 | 3,164 |
| | a clock line | 183 | 58 | 56 |
| | open; another carrier | 73 | 41 | 60 |
| all | | 18,440 | 16,292 | 16,614 |

- **For packets the level says that such packets were decoded on this channel at some time.** 45 to 47 % of the packet boxes hold them for certain. In 6 to 7 % file mode decoded something else in the box: BR/EDR and LE under each
  other's name (510 of 833 in `band`), Bluetooth under Wi-Fi's and the reverse, one 802.11 format under another's (109). The largest single case: 136 bursts 0.24 MHz wide at 2456.9 MHz, 0.1 to 0.3 ms long, that file mode cannot name, are all "BR/EDR, confirmed" because one
  piconet hopped over 2457 MHz once.
- **For a carrier the level is the box's too**, where the box lies in the carrier's own band: it sends all the time. The exceptions are findings 4 and 5.
- **Where the evidence lies.** The entry's channel or carrier covers less than half of the box in 1,629 / 978 / 1,652 boxes (12.5 kHz trunked channels in detector columns of 60 kHz and more, mostly) and none of it in 97 / 90 / 85.
- **What the plug-in's fields say.** `label` "~name": an estimate from the channel's entry. `level`: how far the *entry* got. `waveform`, `identity`, `payload`: the entry's. `also`: other waveforms on the channel. `final`: no work pending. `docs/ARGUS_BRIDGE.md` says so, but
  the word "confirmed" stands in a record about a box, and nothing in the record says whether anything in the box was looked at. **A reader can be misled, and a labelling tool that keeps boxes at "confirmed" as ground truth would keep some 4 % with a wrong name and 29 to 31 % with an unproven one.**

## Part 2: the fixes

### 2.1 The NR block averaged in the live loop

`nacw/pipeline/live_average.py`: file mode's search (`core/nr/accumulate.py`, the same bound, every position paid for) as live work, for the records `cell_cband_tdd` (3700-3980 MHz) and `cell_2500_tdd` (2496-2690 MHz) only. In 3450-3550 MHz nothing is averaged: no
position is ever listed there, and a test holds that.
- *When*: a second of the band is there, and the ordinary windows have been looked at; where at least 1 MHz with signal is explained by no carrier, it competes with attempts and probes by value per cost; elsewhere it comes behind them, before descriptions. A position again after 60 s, then 120, and so on.
- *How*: 32 MHz of the band are cut once; then at most eight positions an item, as many as the credit pays for.
- *After a find*: the edges between the band's carriers are placed again, by file mode's 16 windowed frames over the second (a scan's eight unwindowed ones put the guard at 3817 and 3845 MHz instead of 3840), and the box shapes and labels a neighbour had been given are
  given to the new carrier, labels already written included.
- *Snippets*: in both modes, for positions whose whole block one delivered snippet at a time held for a quarter of the second. On noise cut into random snippets the bound stays a bound (124 positions with ragged cuts and 31 with wide ones: lowest -1.6).
- It never confirms, and its entry is not spot-checked: the ordinary verifier does not see such a carrier.

| 3700-3900 MHz look, one pass | before | after |
|---|---|---|
| carriers known | 3709.92 and 3809.28 MHz confirmed | the same, and 3851.04 MHz verified in all three modes: log10 Pfa -25.8 / -22.1 / -25.1 over 115 positions (file mode: -23.7), after 1.0 s of stream |
| edges, MHz | 3809.28: 3799.9 to 3859.3 | 3799.7-3799.9 to 3839.9-3840.1, then 3851.04 to 3900 |
| the 71 boxes between 3840 and 3859 MHz (the brief's 46 are among them) | "confirmed", from 3809.28 MHz | all name 3851.04 MHz, verified, basis "the carrier" (72 of 72 counted by box centre, each mode) |
| open or guessed boxes: 249 in `band`, 253 in the others | 78 / 81 / 77 | 0 / 0 / 0 |

The carrier is also found in the 3800-4000 MHz look and in both X410 looks that hold it. On the recorded looks of the two bands no other position verified. Trials with nothing there, final code (band / frequency / time-only): 199 / 93 / 201 positions on white noise, 171 / 54 / 174 on the hard sources, none verified. On the deaf surveys no position was searched at all, so the search has no trial on a real receiver's empty band.

*Cost* (at `a4ec916`; real clock at 1x, eight passes of the one-second look, three runs each inside a quiet slot): 90 to 92 positions take 4.8 s of work, 52 ms a position with the cuts; the longest item 0.39 s. Spread over the seven seconds after the first that is some 18 ms of every 26 ms frame, once; afterwards nothing for a minute, then again after two. Seconds of work per second of stream: 0.96, 0.95, 1.05 before, 0.99, 0.99, 0.99 after; overruns 8, 9, 8 (0.5 to 1.3 s in all) before, 10, 11, 10 (0.5 s) after. The carrier is known after 3.8 to 3.9 s. **The loop stays within its
budget.** My first version put the search behind all attempts, as 15L had proposed: at 1x it never ran in 5 s, because the loop kept trying to decode the very boxes the carrier explains. A stretch with band that no carrier explains now competes with them. On 2350-2550 MHz, a look
without unexplained cellular band, it did not run at 1x in 4 s, and channels reached (123 to 124 against 124 to 125) and overruns are as before.

### 2.2 FM at 95.1 MHz: a station; file mode is the one that misses it

*Why the two differ.* File mode drops every FM find within 400 kHz of a station 8 dB stronger, and does not even look at a channel weaker than its neighbour (`_fm_centres`, `FM_SKIRT_DB`). The live loop (11L) compares the programmes instead. The window, accumulation and the
47 CFR 73 condition of 17V are the same in both.

*Which is right.* Four N320 recordings of two days, 95.1 MHz against its neighbours and against empty channels (91.5, 98.5, 101.1, 106.5 MHz):

| | 95.1 MHz | the empty channels | 94.9 MHz (the strong station's slope) |
|---|---|---|---|
| spectrum across the channel | a hump centred on 95.1 MHz, 2.1 to 2.6 dB, in all four | flat, 0.2 to 1.7 dB, at no fixed place | falls from one side |
| strongest line within 10 Hz of 19 kHz, 2 ln L | 47, 40 (November 10), 14, 8 (November 3; weaker reception, one of them 0.5 s) | 5 to 9 | 4 to 29 |
| where it lies | 19000.03, 19000.31, 19000.04, 19000.08 Hz | anywhere from 18990 to 19009 | |
| audio against the stations 400 kHz away | 0.005 to 0.037 (unrelated programmes: up to 0.07 over a second) | | 0.22 against 94.7 MHz |

A skirt has no hump of its own and carries the strong station's programme; an empty channel has no steady line. 92.9, 95.9 and 98.9 MHz show the same, stronger. **So the live loop is right, nothing is changed there, and 18I's "probably false" is withdrawn.**

*Making the two agree* means changing file mode, which this package may not. The change is small and tried (`<s>/filemode_fm.patch`: the live loop's peak rule and programme comparison in `emitters.py`): on the two 50 MSps FM looks file mode then has 92.9, 95.1 and 95.9 MHz verified in the
sweep look, and 1 of 2,356 boxes changes (an open one becomes FM, confirmed). I recommend it; it needs the reviewer's word.

### 2.3 What part 1 found

| finding | change |
|---|---|
| LTE-M (2) | `core/lte/lte_m.py`: the repetition statistic is also taken at four sets of places without a copy. Where those are below 10^-3 themselves it says nothing; else only what the copies' places give beyond them counts. A repeated PBCH still verifies (synthetic, below 10^-100). A verifier's change: `lte_m` in file mode uses it too |
| uplinks beside their box (3) | `scheduler._in_its_box`: a waveform without channels of its own counts for an entry by its events inside the entry's boxes, with file mode's functions. Cells are not asked: a block may lie beside a piece of its carrier |
| lines beside a carrier (5) | `Entry.in_carrier`: a box that begins past the edge is no piece, whatever the slack |
| what a box is told (1) | every box says what its label rests on (`live_basis.py`; `basis` in the plug-in's records, `labels.jsonl` and the sidecars): *these samples*, *a packet in the box*, *the carrier*, *the channel*. And a packet a search finds in a box takes the box to its own entry when nothing of the entry it had been given was found in it |
| boxes left open (6) | `StreamLoop.changes()` also looks at entries that are gone |

In time-only mode no box is said to hold a packet: ARGUS drops the detector's times there and the loop measures them again; packets put into boxes by those times were wrong more often than right (27 boxes against 14 in a first version). Of LE data's search only the packets of its links count (two different PDUs of one access address that imply one CRCInit): it also lists advertising packets and chance addresses.

### 2.4 Before and after, the same 42 looks

| | band | frequency | time-only |
|---|---|---|---|
| entries at verified or confirmed | 945 -> 946 | 838 -> 837 | 860 -> 859 |
| of these equal, at their level | 942 | 834 | 857 |
| gone | LTE-M 2137.5 MHz (2), the uplink beside its box (1) | the same and the LTE uplink (4) | 3 |
| new | 3851.04 MHz in four looks | in three | in two |
| boxes told verified or confirmed | 18,440 -> 18,675 | 16,292 -> 16,391 | 16,614 -> 16,650 |
| ... where file mode decoded another waveform | 837 -> 754 | 652 -> 585 | 717 -> 705 |
| boxes of a carrier that lie wholly past its edge | 61 -> 0 | 55 -> 6 | 50 -> 0 |

**Every entry part 1 judged true is there, at its level.** The 6 boxes left lie in the X410's second geometry on snippets, where the block at 3851 MHz was not found: they name 3809.28 MHz, with the basis "the channel".

Boxes whose label changed, judged by file mode: 98 went from another waveform's name to the right one and 13 the other way (`band`); 79 and 8 in frequency mode, 12 and 0 in time-only mode.

*These samples* stood on 0 to 1 boxes a mode, too few to judge. What `basis` is worth, over the same looks (share of the boxes with it):

| basis | boxes, band / frequency / time-only | file mode finds the waveform in the box, verified or better | it decodes another one there |
|---|---|---|---|
| a packet in the box | 1,155 / 1,250 / - | 75 / 76 % | 3.2 / 3.4 % |
| the carrier | 6,661 / 5,392 / 5,415 | 39 / 34 / 40 %; with best guesses of the same name (pieces of the carrier) 98 / 100 / 99 % | 0 |
| the channel | 10,859 / 9,748 / 11,232 | 45 / 46 / 47 % | 6.6 / 5.5 / 6.3 % |

![3851.04 MHz](../../figures/phase19l_cband_3851_before_after.jpg)
(One detector frame and a little more; opened. Every box above 3840 MHz changes its owner; the box over the whole stretch belongs to a frame-long box down to 3709.92 MHz and stays.)

## 3. Proof (before the integration; section 5 has the runs after it)

The final code is `67f4759`. Where a later commit changed what a look shows, that look was replayed: `a4ec916` (when the averaging runs), `e8c13eb` (which packets a basis counts) and `67f4759` (which boxes the new carrier takes) each touch only `live_average.py` or `live_basis.py`.

| run | GPU | NumPy | `676d209` had |
|---|---|---|---|
| fast suite | 2,577 passed | 2,259 passed, 318 skipped (`67f4759`) | 2,558 (and one more); 2,241, 317 |
| nine captures and four derived looks | 13 passed | 13 passed on `batch-numpy` (on `019199b`; no file that file mode runs changed after it) | 13; 13 |
| synthetic set, device engine | 1 passed (the whole set is one test) | not run | passes |
| live-loop list with the two new files | 216 passed (`67f4759`) | 198 passed, 18 skipped (`67f4759`) | 201; 183, 18 |
| `tests/test_argus_*.py` | 72 passed (`67f4759`) | 56 passed, 16 skipped (`67f4759`) | 72; 56, 16 |
| negative sets, `lte_m` and `lte_downlink` | 170 passed | not run | |

**File mode** (run before the last changes of `live_average.py` and `live_basis.py`; nothing else under `nacw/` changed after `019199b`, and file mode does not use these two): 13 wide looks run whole against `p17v/lfin`, those with LTE carriers and those of this package's findings: 11,700 boxes, 1 differs, the one 18I declared; 0 fallbacks. The other looks were not rerun in file mode. No pin changed (`tests/data/phase19l_changes.md`).

**The live path on the X410's looks in 3404-3896 MHz and the two N320 looks that touch 3450-3550 MHz**: whole band and the sink's own snippets, label columns only.

```
# <s> = the scratch folder; in the worktree, NACW_RECEIVER_PROFILES= NACW_BACKEND=cupy
python -m tools.audit_live_labels replay --out <dir> --look <look id> ...                # three modes
python -m tools.audit_live_labels compare --replays <s>/before --runs <s>/../p17v/lfin --show      # 1.2 (entries by cause), 1.4
python -m tools.audit_live_labels told --replays <s>/before                              # 1.4, where the evidence lies
python -m tools.audit_live_labels deaf|noise|scenes --out <dir> ... ; ... false --replays <dir>      # 1.3
python -m tools.audit_live_labels diff <s>/before <s>/after                              # 2.4
python -m tools.audit_live_labels replay --clock wall --budget 1 --loops 8 --modes band ...         # the timed runs
```

## 4. Worse, not done, doubts

**Worse**
- 13 / 8 boxes lost a right name to a packet of another waveform that crosses them (2.4).
- Boxes past a carrier's edge that said "confirmed" are open or clock lines now (the 50 to 61 of finding 5).
- An averaging search costs 1 to 5 s of work once a minute at most on bands of the two records, also where it finds nothing (on 2496-2595 MHz: 65 positions, nothing).
- The plug-in's records have a new field, `basis`. The C++ side does not carry it; nothing there was changed or compiled.

**Not done**
- **File mode and FM** (2.2): done in the integration, section 5.3.
- **ATSC on noise that repeats at its own field period** verifies once the window is 0.2 s or longer (section 1.3). The bound takes 511 signs of every field as fair coins; when fields repeat they are the same 511 coins. The remedy is the one 17V gave HD Radio (the weaker of this bound
  and that of all fields as one), a verifier's change with consequences for weak stations in file mode. Nothing on the air is known to look like it.
- **Clock search on thousands of lines**: a source with a period of milliseconds at 5.7 GHz shows thousands of equidistant lines, and `receiver_profile.fit_clocks`, which the last best guesses call in both modes, did not come back in 8 minutes. In the live loop that stops everything. It was met on a synthetic scene
  only; a limit on the number of lines would do. Bounded in the integration, section 5.4.
- **A box's packet where it cannot be known**: in time-only mode (the message drops the detector's times), and on a channel that is confirmed and no longer searched: there the answer is `the channel` for good. ARGUS's request 4 in `docs/ARGUS_BRIDGE.md` would give the first.
- The live loop still takes stage 1's or a neighbour's word for bursts nobody can name (2456.9 MHz): they read "the channel" now, but keep the name.

**Doubts**
- File mode is the yardstick for boxes, not the truth; section 1.2 lists where it is wrong itself. I judged entries by cause, and those of one cause by examples, not one by one.
- One real carrier in four recordings is all the averaging found; that is all there is to find in them.
- The control places of the LTE-M test were chosen by me; a cell that repeats its PBCH and has a strong line in its middle would now be missed unless its MIB says so.
- 1.3's scenes are 0.6 s long and one trial per source and target; frequency and time-only modes had 60 scenes of 184. Two thirds of the deaf survey looks were not run, and the plug-in modes saw surveys on the fixed code only (24 looks).
- One of the FM stations, 95.1 MHz, rests on a hump, a weak pilot and a programme unlike its neighbours'; nothing was decoded from it.

**Notes.** 3450-3550 MHz: no sample of that band was cut, plotted or measured by a script of this package; four looks that hold it were replayed whole, or from the sink's snippets, and label, level and entry columns read. No radio was used. No safety stop, no refused action. Commits carry the trailer the brief names, not the session's
own attribution lines.

## 5. Integration (2026-12-24, afternoon)

### 5.1 Merged

Wave 3C (`b09b6d1`) and phase 20A (`f2bd9cf`), then `main` `635d513`, which holds the same two and changed nothing (`git diff HEAD^ HEAD` of that merge is empty). One conflict, in `integrations/argus/follow.py`: 20A's
form stands, every sidecar annotation comes from `annotation.snippet_fields`. Sections 5.2 to 5.6 were measured on `f1917b0` (the commits up to `529cc7b` add pins and documents).

Then `main` `79a480e` with wave 3D, merge `73cae3d`. **The final code is `125603a`**, one fix later (5.8 A). One conflict, in `pipeline/emitters.py`: `fm_peak` and wave 3D's `_pulsed` stand side by side, both kept whole. Section 5.7 says what was run again on it.

### 5.2 One vocabulary for the basis

`SnippetLabel.basis`, `labels.jsonl`, the bridge's records and the sidecars' `nacw:basis` now hold one closed set, `core/annotation.py` `BASES`. Schema version 1.1.0: one value more.

| in this report's tables | id | `nacw:own_evidence` | occurs on |
|---|---|---|---|
| these samples | `decoded_here` | true | a bare label |
| a packet in the box | `packet_here` (new) | true | an estimate, from verified up |
| the carrier | `emitter_piece` | false | an estimate, from verified up |
| the channel | `channel_entry` | false | an estimate, from verified up; and every best guess, as 20A had it |
| - | `rule_receiver_image`, `none` | false | an image; an open box |

- One step beyond the request: below verified the field is filled as well (it was empty), so `labels.jsonl` and the sidecar say the same of every box.
- `check_meta` lets a soft label stand at `confirmed` with `packet_here` or `emitter_piece` only in a live sidecar (one that has `nacw:level_text`); file mode's rules are as strict as before. `packet_here` below verified, on a hard
  label or in file mode is an error.
- Live sidecars written by `nacw argus-follow` on the integrated code (NumPy engine) from the sink's snippets of 3700-3900, 2387-2487 and 73-123 MHz: `nacw check-annotations` finds 2,722 files, 0 with errors. `emitter_piece`, `packet_here`, `channel_entry`, `rule_receiver_image` and `none` occur; no box was labelled
  bare, so `decoded_here` is covered by tests only. `labels.jsonl` has the same counts by basis.

### 5.3 File mode and FM

`emitters.fm_peak` (the live loop's rule, now one function for both) lists the channels, and `_fm_own` compares a find with every station 8 dB stronger within 400 kHz by programme over the first second. Two additions to the patch I had tried, both the live loop's: of two finds
one channel apart the stronger pilot stands; and a recording shorter than a second must show a clearly unrelated programme, else the find is dropped as before.

Every stored look that holds any of 88-108 MHz, run whole in file mode on the integrated code (device engine). The four at 50 MSps and above against `p17v/lfin`; that folder has none of the four smaller ones, which are compared with my own runs of the merge without
this change (`a59066c`):

| look | boxes | changed | newly verified stations (log10 Pfa) |
|---|---|---|---|
| sweep, 73-123 MHz | 641 | 1 | 92.9 (-10.9), 95.1 (-5.3), 95.9 (-10.9) |
| OTA, 69-119 MHz | 1,715 | 0 | none |
| X410, 4-496 MHz, both geometries | 46 and 1,552 | 0 | 96.3 (-10.4) in both |
| OTA, 88-108 MHz | 1,804 | 365 | 95.9 (-11.2) |
| sweep, 85.7-110.3 MHz | 781 | 4 | 92.9 (-11.2), 95.9 (-11.2) |
| OTA and sweep, 98-108 MHz | 783 and 213 | 0 | none |

The changed boxes, by cause; all were open before, none lost or changed a name:
- 365: inside or across the channel of 95.9 MHz: 360 a piece of the station (best guess), 5 slices of it (verified).
- 4: slices of the station at 92.9 MHz (verified).
- 1: the box over 91.1 to 93.0 MHz. With 92.9 MHz known, stations explain the box and it takes its track's label (`FM_broadcast`, confirmed).

No station was lost. On the two 50 MSps looks file mode's stations are now a subset of those the live loop finds on the whole band: 16 of its 17 in the sweep look (98.9 MHz is missing) and 13 of 14 in the OTA look (100.1 MHz is missing). Pins changed: `tests/data/phase19l_changes.md`; one is a
station of the truth table, 96.3 MHz, which a derived look had pinned as missed.

### 5.4 The search for clocks

`fit_clocks` looks at the 800 strongest lines at most, in blocks that fit the processor's cache, and after a find counts only the spacings that still had enough lines (taking lines away gives none more). Without the limit the result is the same as the old code's: 60 made sets of
4 to 250 lines with 85 clocks, 0 differ. Noise repeated every 0.1, 0.4 and 1 ms at 5.7 GHz (4,942, 8,492 and 9,589 lines): 1.6, 1.7 and 2.0 s for all of the naming, against more than 8 minutes. A test holds that.

**The limit is not reached on the recorded looks**: the first part of each look outside 3450-3550 MHz gives it at most 423 lines (856-906 MHz). Inside whole pipeline runs, those that hold 3450-3550 MHz included, it was given at most 305 in file mode (24 looks) and 297 in the live replays of 5.6.

**File mode is unchanged by it**: 20 wide looks run whole against `p17v/lfin`, my 13, the other FM looks and the four that hold 3450-3550 MHz: 20,261 boxes, 19 differ. One is the FM box of 5.3, one the box 18I declared, and 17 (X410, 354-846 MHz, second geometry) are open boxes that now list
the P25 frames they contain: that is wave 3C's, the reviewer's run of its head has the same rows.

### 5.5 Declared limits

`HARD_LIMITS` is in `tests/test_negative_sets.py` (not in the tool): `atsc_tv` on periodic noise and `noaa_weather_radio` on 4-FSK are added, each with its reason. No verifier changed.

### 5.6 The after-tables on the integrated code

Nine looks in all three modes, 27 replays: the two C-band looks, 2107-2157 MHz (OTA and sweep_b), the two uplink looks (814-876 MHz; X410 354-846 MHz, second geometry), the two 50 MSps FM looks and 2387-2487 MHz. Against section 2's runs, 24,632 boxes in all:

- **Every label and level is the same but for 5 boxes, and every basis is the one the table of 5.2 maps it to.** LTE-M at 2137.5 MHz and the uplink at 3891 MHz stay gone, 3851.04 MHz is verified, the FM stations are the same.
- The 5 boxes are in one replay, the X410 look in frequency mode: an uplink at 678.9 MHz (bound -4.1) went, one at 841 MHz (-27.0) came. Traced in 5.8 A: both are false, and gone since.
- New in that look: P25 entries at confirmed, 769.22 MHz in all modes and one more on the whole band and in time-only mode. They come with the merge.

Labels at verified or confirmed by basis, in these replays (band / frequency / time-only): `emitter_piece` 3,140 / 1,856 / 2,633; `channel_entry` 1,811 / 1,686 / 1,924; `packet_here` 120 / 141 / 0; `decoded_here` 0 / 0 / 1.

### 5.7 Runs

On `73cae3d` (synthetic captures: the reviewer's set of wave 3D):

| run | GPU | NumPy |
|---|---|---|
| fast suite | 2,989 passed | 2,616 passed, 373 skipped |
| live list | 227 passed | 198 passed, 29 skipped |
| `tests/test_argus_*.py` and `tests/test_annotations.py` | 100 passed | 84 passed, 16 skipped |
| real captures and derived looks | 13 passed | 13 passed |
| negative sets and bounds of `lte_m`, `lte_downlink`, `fm_broadcast`, `hd_radio_fm` | 426 passed | not run |
| synthetic set, device engine | 1 passed (one test over the set) | not run |

- **The eight FM looks** in file mode against `79a480e` itself: 7,535 boxes, the same 370 changed as in 5.3 and the same stations.
- **Two looks in the three live modes** against 5.6. 3700-3900 MHz: identical. 73-123 MHz: identical on the whole band and in time-only mode; in frequency mode 85 of 641 boxes have another label, all but one from open or best guess to verified or confirmed FM, the one from a tie to one of its two names, and the station at 94.7 MHz is confirmed instead of
  verified. Traced in 5.8 B: right.
- Section 5.8 C has what was run after that.

### 5.8 Two label changes traced, and a fault

*How.* Replays with a log of every chunk of spectrum built from snippets, every ladder and every channel search with its window, tries and bound (`<s>/trace.py`). **A replay is deterministic**: the same code twice gives the same labels and entries (A: `67f4759` and `73cae3d` twice each, 517 boxes; B: `f1917b0` and `73cae3d` twice each, 641 boxes; 0 differ).

**What A and B share.** In frequency mode the time and band that no snippet covers are filled with noise at the floor the snippets show. The estimate of that floor is updated with each chunk built, in the order in which searches ask for them. A new waveform means more searches, more chunks, and a slightly other floor under the same samples: a
result close to its limit can tip. No false-alarm bound suffers (it is noise at 1 dB more or less), but a label can depend on work that has nothing to do with it. The whole band has no such filler; a time-only snippet has it only between intervals.

**A. X410, 354-846 MHz, second geometry, frequency mode.**
- *Which merge*: wave 3C (`99e234a`), alone: it gives the entries of the later merges. 20A changes nothing.
- *Mechanism*: the floor. The box at 677.28-679.68 MHz is tried on the same three windows with the same two waveforms before and after. On the last (168.4 to 488.4 ms) the bound is -4.10 with 12,398 chunks built in the run and -3.74 with 15,332; the limit is -4. With the floor held constant, `67f4759` and `99e234a` give the same seven uplinks with the same
  bounds and the same label on all 517 boxes.
- *Right or wrong*: **678.9 MHz was right to lose, and 841.0 MHz wrong to gain; 675.0 MHz, verified before and after, was wrong too.** Whole-band and time-only mode and file mode have none of the three, and the uplink's verifier finds nothing there on the recording itself, over windows of the same length. They are images of a real LTE uplink at 780 to 784 MHz, made by ARGUS's snipper: its mixer
  computes omega x index in float32, and late in a frame of 21 ms the phase moves in steps of 1/4 to 1 rad. The error is a sawtooth and puts copies of every strong signal tens of MHz away. In the frame at 874.67 ms (one box, 505 to 821 MHz) the copy lies at 675 MHz, at the very slot (882.764 ms) in which the uplink sends at 780 MHz:

| the samples of that frame, 672.96-676.80 MHz | uplink verified |
|---|---|
| the recording | no |
| the recording, cut as ARGUS does but with an exact mixer | no |
| ARGUS's own snippet | **yes, -24.4** |
| ARGUS's snippet, the mixer's rounding undone | no |

  The same at 832.2 MHz (frame at 341.33 ms: -5.1 from the snippet, else none) and at 841.0 MHz (533.33 ms: -19.1, else none). For 678.9 MHz one frame alone verifies nothing in any of the four; that it is an image rests on its slot (356.764 ms, that of the copy at 832.2 MHz), on its place (twice the 51.1 MHz between copies in that frame, below 780.5 to 783.7 MHz) and on the recording, which has nothing there.
- *Fault, fixed* (`125603a`): the loop put such snippets back with the ideal phase. It now undoes the phase as the mixer had it, rounding included (`snipper.mixer_phase`), for snippets at the full rate. The three uplinks are gone, the four at 780 to 782 MHz stay. In decimated snippets a copy that folded in cannot be
  taken out again. `docs/ARGUS_BRIDGE.md`, request 2, says what it does and which setting to change when ARGUS computes the phase in double precision (`SnipperConfig.mixer_float32`).

**B. 73-123 MHz, frequency mode.**
- *Which change*: the three air-band records (`acars_vhf`, `air_band_voice`, `vdl2_136975`) now name their waveforms, and 118 to 123 MHz lies in the look. With these three files as before wave 3D and all else of `73cae3d`, every label is as before (0 of 641 differ, NumPy engine). They act in two ways: tried on the look's own boxes, and, being in
  `emitters.PEAKS`, searched for by channel; with the names taken out of `PEAKS` only, the 64 boxes of the second kind below stay as they were and the 21 of the first still move. My resolution of the conflict and `follow.py` have no part in it.
- *Mechanism, two*. (1) The floor, 21 boxes and the entry at 94.7 MHz: 124 chunks built instead of 102. The last search of the channel reads the same window (0 to 0.975 s) and finds two RDS groups instead of one, 58.7 integrity bits instead of 28.9. One group does not confirm by the demodulator's rule; two do. With the floor held constant both codes find two groups.
  (2) The order of work, 64 boxes: the loop measures leftover boxes when no first look of a channel is waiting for signal. At 0.25 s it had none waiting, measured the boxes at 94.7 and 105.9 MHz, and parked them as best guesses; the stations verified at 0.50 s, and parked boxes are not handed to them. The air-band searches need 0.5 s for a first look, so now the loop waits, the stations verify
  first and take their boxes.
- *The boxes*: 45 went to 105.9 MHz (verified), 20 to 92.5 MHz (verified; 4 of them to its HD Radio), 12 to 94.7 MHz (confirmed), 7 to 95.5 MHz (confirmed), 1 lost the second name of a tie. Basis: `emitter_piece` for 63 (all at 105.9 and 94.7 MHz, the rest at 92.5 MHz), `channel_entry` for 22.
- *Why not in the other modes*: with all samples there the stations verify at the first search, 0.25 s, and 94.7 MHz has its two groups then. They said "105.9 verified, 94.7 confirmed" all along.
- *Right or wrong*: right. Frequency mode now says what the other two modes and file mode say of these stations. No code changed for B.

**C. On `125603a`.**
- *The nine looks of 5.6 in three modes*, against the runs before wave 3D: 18 whole-band and time-only replays: 0 boxes differ. The nine in frequency mode:

| look | boxes that differ | cause |
|---|---|---|
| 3700-3900, 2107-2157 (OTA), 814-876, 69-119 MHz | 0 | |
| 73-123 MHz | 85 | B |
| X410, 354-846 MHz | 7: 6 with false uplinks, and a best guess that followed them; open now | the fix |
| 2107-2157 MHz (sweep_b) | 22, verified to confirmed: the LTE cell at 2150 MHz is decoded (86.6 bits). Before, it was verified with a wrong cell number (242; the other modes: 245) | the fix |
| 2387-2487 MHz | 18, at 2460 MHz: LE data verified to confirmed (22 to 48 bits), as in the other modes | the fix |
| 3800-4000 MHz | 1, a box over two carriers goes to the other one: the edge between them moved by 0.1 MHz | the fix |

  "The fix": the same replay on `73cae3d` has the old labels.
- *Every other look with full-rate snippets off the band's centre*, frequency mode: 17 looks, 17,823 boxes, against `67f4759`: 4 boxes differ. Three at 1929-1991 MHz (sweep_b) lost a best guess; one at 3404-3896 MHz (X410) lost the second half of its label at the same level. **Worse, at 2404-2896 MHz (X410)**: no box differs, but two Bluetooth channels (2408, 2442 MHz) fell from confirmed to verified, with the floor held constant too;
  the other modes confirm them. (A Wi-Fi Direct entry at 2462 MHz went as well; the other modes never had it.) The two rest on weak packets with up to 3 wrong bits in the sync word. Of three such packets the recording itself gives two on its frame, the snippet put back the old way one, the new way two, and not the same ones: with steps of 1 rad
  the correction is not perfect, because the snipper's low-pass has cut away a part of the error
- *Sidecars* written by `nacw argus-follow` on the device engine, 2387-2487 and 3700-3900 MHz: 2,081 files, 0 with errors.
- *No emission*: 27 deaf looks of about a second in the three modes: one verified entry each on the whole band and in time-only mode, the leaked `bluetooth_le` packet at 2480 MHz of 1.3; none in frequency mode. White noise at 19 tunings, 19 runs a mode: none. Hard sources for `nr_fr1_dl` and `lte_ul`, 8 scenes a mode: none. Not run again: the deaf surveys and the other scenes
- *Suites*: fast 2,991 passed (GPU), 2,617 passed and 374 skipped (NumPy); live list 227 (GPU), 198 and 29 skipped (NumPy); ARGUS and annotation tests 102 (GPU), 85 and 17 skipped (NumPy). Not run again, because the fix touches only the snippet stream: real captures, synthetic set, negative sets, file-mode looks

**Left open.** The floor's dependence on the order of work is not changed: a floor taken per frame when its snippets arrive would end it, and would move borderline labels once in every frequency-mode look. So is the loop's habit of not handing parked boxes to a station that verifies later (their label is a best guess of the right name).
