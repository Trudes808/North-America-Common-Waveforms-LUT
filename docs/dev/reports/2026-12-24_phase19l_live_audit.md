# Phase 19L: are the live loop's and the plug-in's verified and confirmed labels true?

Branch `phase19l-live-audit` from `main` `676d209`. Not pushed. 2026-12-24.
Scratch: `/tmp/claude-1072903897/s/319337503655/scratchpad/p19l/` (`<s>` below). File mode's runs: `<scratchpad>/p17v/lfin`.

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
In frequency mode a box over 834.2-842.4 MHz is an LTE uplink for two blocks at 832.2 MHz. File mode counts only events inside the box (`attribution`).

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
| other uplinks: 3884.5, 837.3, 834.3, 1877.8, 674-783 MHz | 3 / 4 / 4 | live. 837.3 MHz has a weak bound (-4.3), but its slot begins at 0.0167 ms of the 1 ms grid on which the four known finds of the recording begin (0.0167 to 0.0177); 3884.5 MHz: -44 |
| NR 874.85 MHz at the edge of an 814-876 MHz look; NR 1959.85 MHz (X410) | 2 / 2 / 2 | live: PBCH CRC, 81 to 101 and 38 bits; the first is confirmed in file mode's 850-900 MHz looks |
| DMR 452.26 and 463.91 MHz, P25 464.55 MHz (X410, second geometry) | 3 / 2 / 3 | live: 216 to 361 bits of checksums |
| Wi-Fi formats and 802.11b beside each other, 5 GHz channels 5500, 5745, 5785 MHz | the rest | live: frame checksums, or the format's own header checks. Weakest: `wifi_ht_80211n` at 2437 MHz, one PPDU, -4.5, in two recordings |

So **2 of 945, 2 of 838 and 2 of 860 entries are false in kind (all LTE-M), and 1, 2 and 1 more are true of another place than their box.** In the other direction file mode misses six FM stations, one NR carrier and some uplinks.

### 1.3 Where nothing can be true

Written when 27 deaf looks of about a second (the detector's own boxes), 21 noise scenes and the first 7 scenes of hard sources had run; the complete counts are in the table at the end of this section, which was filled in later from the same frozen code.

- **Deaf ports**: one verified entry a mode, `bluetooth_le` at 2480 MHz on the X310: one or two advertising packets (-5.4, -9.6). Phase 12G found the same in file mode: a bare port is not deaf to a phone beside it. Not false in kind.
- **Noise**: none.
- **Hard sources**: `atsc_tv` on noise repeated at exactly ATSC's field period, all three modes (-4.6 to -26.4 as the window grows from 0.2 to 0.6 s; not verified on the 0.05 s that 16F's trials used). This is what the live path adds to the verifier alone: longer windows.

NEGATIVE_TABLE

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
- *When*: a second of the band is there, and the ordinary windows have been looked at; behind first looks, attempts and first probes, before descriptions and repeated probes. A position again after 10 s.
- *How*: 32 MHz of the band are cut once; then at most eight positions an item, as many as the credit pays for.
- *After a find*: the edges between the band's carriers are placed again, by file mode's 16 windowed frames over the second (a scan's eight unwindowed ones put the guard at 3817 and 3845 MHz instead of 3840), and the box shapes and labels a neighbour had been given are
  given to the new carrier, labels already written included.
- *Snippets*: in both modes, for positions whose whole block one delivered snippet at a time held for a quarter of the second. On noise cut into random snippets the bound stays a bound (124 positions with ragged cuts and 31 with wide ones: lowest -1.6).
- It never confirms, and its entry is not spot-checked: the ordinary verifier does not see such a carrier.

AVERAGE_TABLE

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

In time-only mode no box is said to hold a packet: ARGUS drops the detector's times there and the loop measures them again; packets put into boxes by those times were wrong more often than right (27 boxes against 14 in a first version).

AFTER_TABLES
