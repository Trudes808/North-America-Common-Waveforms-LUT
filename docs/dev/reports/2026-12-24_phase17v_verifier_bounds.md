# Phase 17V: "verified" against signals that are neither noise nor the waveform

Branch `phase17v-verifier-bounds`, rebased on `main` `a2ea4fa` (17A merged). Not pushed. 2026-12-24. Code and pins: `ace5a1e`; the commit after it holds this report only. Pins that changed: `tests/data/phase17v_changes.md`.
Scratch: `/tmp/claude-1072903897/s/319337503655/scratchpad/p17v/` (`<s>` below). Before: the audit's own files, `p16f/`, and the 61 wide looks run whole on `main` `a2ea4fa`, `<s>/lmain`.

## What "verified" means now

For `nr_ul`, `lte_ul`, `fm_broadcast`, `hd_radio_fm`, `dmr`, `p25_phase1`, `lora_us915` and `bluetooth_le_data`, a verified result now excludes, besides noise, the clocks, line combs, chirps,
analogue FM, random FSK and periodic noise of the audit: **164 false verifications in 4,072 trials before, 0 after, the same trials and seeds.** Each new test rests on something the
standard puts in the signal, not on a tuned threshold. **No verified or confirmed label of the 61 wide looks was lost.**

It still does not mean more than that:
- `noaa_weather_radio`: any continuous FM voice on a weather channel verifies (72 of 84). Unchanged, on purpose (below).
- `fm_broadcast` by its pilot alone: "not another line" is worth 10^-4.4 to 10^-5.6, whatever the 10^-12 against noise in its evidence says.
- `nr_ul`: an NR or LTE **downlink** still verifies as an uplink (38 of the audit's 816 other-band pieces, 55 before). It has the same reference signal; only the band list keeps it out.
- `fm_broadcast` outside its band: one slice of an LTE downlink (2118.86 MHz, 10^-6.1) verifies; its 1 ms frame has a line at 19 kHz.
- `hd_radio_fm`: a station's signal reversed in time still verifies. Nothing on the air is known to look like that.
- `nr_fr1_dl`, `pocsag`: noise repeated at exactly their own frame period can verify. Not touched; declared in the tests.

![Target x source, before and after](../../figures/phase17v_matrix_before_after.png)

## 1. The negative tests

`tests/test_negative_sets.py` counted "not verified" as a pass. Now:
- a stage that raises fails the test (strict mode, and an "error ..." result);
- a verifier that was never tried fails it. `tests/_stages.py` `foreign_case` appends further frames until the signal is long enough for the target;
- on CuPy the stages run on the device engine inside a stage scope, and the module checks that every cut handed out was a device array.

The `IndexError` of `ism900_fhss_beacon_a` came from `core/fhss_beacon.search_rows`: it returned float arrays as indices for a cut too short for one packet. Fixed.

**The longer signals found a new false verification at once**: Wi-Fi 802.11ac frames as an FM station (a line at 19,004.2 Hz, 10^-12). The new pilot test refuses it.

New: `test_hard_sources_fast`, 16 cases (46 trials) that all fail on the starting code and pass now, and `test_hard_sources` (`-m slow`), 34 waveforms x 18 sources.
`tests/test_verifier_bounds.py` checks each new bound against 2 to 4 x 10^5 trials of the alternative it is written for.

## 2. Per waveform

"Before / after" are false verifications in the audit's trials. "Real" is the audit's `real` test on pieces of recordings, as received.

| waveform | hard source | before | after | real, before | real, after |
|---|---|---|---|---|---|
| nr_ul | clocks 11 of 84, combs 6 of 84, constant 5 of 44 | 22 | 0 | 27 of 30 | 27 |
| lte_ul | analogue FM 17, chirps 3, combs 3, clocks 1, of 84 each | 24 | 0 | 24 of 28 | 24 |
| fm_broadcast | periodic noise 30 of 44, chirp 1, clock 1 | 32 | 0 | 58 of 60 | 58 |
| hd_radio_fm | periodic noise 30 of 44 | 30 | 0 | 13 of 13 | 13 |
| dmr | random 2-FSK 35 of 124 | 35 | 0 | 9 of 9 | 9 |
| p25_phase1 | random 2-FSK 8 of 124 | 8 | 0 | 70 of 70 | 70 |
| lora_us915 | chirps 13 of 84 | 13 | 0 | 1 of 1 | 1 |
| bluetooth_le_data | two advertising packets, one address bit wrong | confirmed | not a link | 137 of 214 | 137 |
| noaa_weather_radio | analogue FM 72 of 84, chirp 1 | 73 | 73 | - | - |

I also ran 60 to 150 trials per level of the hard pairs beyond the audit's (another 9,300 for `dmr` and `p25_phase1`): none verified.

**`nr_ul`: lines about 30 kHz apart.** Old test: every second subcarrier empty in 2 to 4 symbols. In a PUSCH that is so in the DM-RS symbols only; the symbols between them carry data on every
subcarrier (TS 38.211 6.3.1.6, 6.4.1.1.3). New (`uplink_rx.contrast_many`): the level on the comb the DM-RS leaves empty, in the symbols between against the DM-RS symbols (or these and the symbols beyond the
slot), as a likelihood bound for one constant level, times the places searched. The result is the weaker of this and of the bound against noise. The clock line at 5781.19 MHz: 10^-11 before, 10^-1.7 now, in both
recordings. The ten finds of the wide looks keep label and level. Three of them lie on top of a steady line; a first version of the test (ratio of the two combs only) lost them, so the ratio is a gate at 10^-4 and the level carries the bound.

![The clock line](../../figures/phase17v_clock_line_nr_ul_before_after.jpg)

*The audit asked the verifier about this line; the pipeline does not run `nr_ul` at 5.8 GHz and names the line a clock, before and after.*

**`lte_ul`: a chirp is a Zadoff-Chu sequence.** New (`uplink.add_structure_evidence`): the cyclic prefix of the subframe's 14 symbols (TS 36.211 5.6; independent phases without one), and a sequence in the two DM-RS symbols
but not in the 12 data symbols (F test). Both are independent and combined (Fisher). Coherence of the prefix: 0.84 to 1.00 on real subframes, 0.42 at most on the false ones. The weakest real subframe (1877.5 MHz) goes from 10^-19.5 to 10^-11.5.

**`fm_broadcast`: the pilot against 47 CFR 73.** The line must be the only one of the 16-22 kHz guard band (73.322), at 19 kHz +- 2 Hz, with a pilot's injection, on a carrier at the centre of its 200 kHz channel (73.201,
73.1545), with power in every millisecond (weakest over strongest: 0.21 at least on the stations, below 0.001 on Bluetooth LE bursts). Both Bluetooth LE pieces of the audit are refused. I made this a **condition, not a term of the bound**: the pipeline multiplies the bound by the channels searched (`emitters.py`), so 10^-4.4 written there would have lost most stations. RDS blocks count as before.
Stations tuned half a channel off: 29 of 60 verified before, 0 now.

**`dmr`, `p25_phase1`: two levels are not four.** The 24 magnitude bits of a sync are worth something only when the payload has inner symbols (TS 102 361-1 10.2; TIA-102.BAAA-A 9.2). New: the share of outer symbols among the 24 around each
sync, against that sync's own level; it replaces the 1/2 in the bound. The test transmitters measure 0.26 to 0.69 (the highest at 3 dB), the 2-FSK that verified 0.63 to 1. DMR also needs at least half of its syncs on a common 30 ms grid.

**`bluetooth_le_data`.** The rules of Core Specification Vol 6 Part B 2.1.2 for a link's access address (one-bit distance, runs, octets, transitions), and a PDU that implies the advertising CRCInit is no link's. In the 46 recordings of the pools all 217 links
with two or more PDUs obey them; the one that does not is the false pair of the audit.

**`hd_radio_fm`.** The bound took 1,100 decisions as fair coins. They are not when blocks repeat. New: the same tail with all blocks as one; the weaker counts. A second look is taken when the first fails it. I also computed the tail with all 22 references as
one coin, which would exclude the reversed station, but 0.137 s of a 491 MSps look cannot reach 10^-4 with it: it lost three real stations and is only reported (`log10_tail_refs`).

**`lora_us915`.** A run without a preamble needs symbol values that follow one another at random (LoRa whitens its payload). A repeated sweep steps by about the same number of bins each time (mean step phasor 0.8 to 1; limit 0.6, which costs 0.5 % of the shortest runs).

**`noaa_weather_radio`: verified stays.** Its voice has nothing of its own, so by the principle of the brief a best guess would be the honest ceiling. I kept verified because the verifier runs on the seven weather channels only and its evidence already says "other NBFM voice on the
channel". Two labels of the wide looks rest on it. **This is the owner's call**: requiring the 1050 Hz tone or SAME would make every voice-only station a best guess.

## 3. The 61 wide looks

Whole runs on `main` `a2ea4fa` (`<s>/lmain`) and on `ace5a1e` (`<s>/lfin`), device engine: 61 looks, 60,960 boxes, compared in label, level, waveform and how.

| waveform | verified, before / after | confirmed, before / after |
|---|---|---|
| nr_ul | 10 / 10 | - |
| lte_ul | 6 / 6 | - |
| fm_broadcast | 941 / 941 | 95 / 126 |
| hd_radio_fm | - | 69 / 38 |
| p25_phase1 | - | 654 / 654 |
| bluetooth_le_data | 78 / 73 | 239 / 245 |
| every other waveform | equal | equal |

**No verified or confirmed label was lost**, and no carrier of `lut_emitters.csv` changed level. 49 boxes changed, in five classes:

| class | boxes | why |
|---|---|---|
| LE data, verified -> confirmed | 6 | addresses no link may have no longer enlarge the search |
| LE data, best guess -> verified | 1 | the same |
| best guess of another name (`~Bluetooth_LE`, `~Bluetooth_BR_EDR\|Bluetooth_LE` -> `~Bluetooth_LE/2M`) | 10 | the same: another track of theirs is labelled now |
| `~receiver_image` -> `~Bluetooth_BR_EDR/BR`, both best guesses | 1 | **worse**, see below |
| waveform column `hd_radio_fm` -> `fm_broadcast`, label and level the same | 31 | one FM look; both are confirmed on the same carrier, the pipeline names the one with the better bound |

The interim comparison had 17 and 43. The 43 are 31 because 17A already names each box by its own carrier; the 18th box is 17A's new label.

**The lost image.** At 2472 MHz, 0.2716 s, 17A recognised the receiver's image of a packet at 2402 MHz because the LE data search listed a packet there. Its access address breaks the rules for a link, so it is no longer listed, and nothing asks about that place.
The other two image boxes of the look stay. Listing such packets without counting them would bring it back; I did not change verifier logic for it.

**Borrowed levels** (`audit_false_positives borrowed`): no box has another carrier's level or waveform, before or after. Six boxes (four ATSC, two FM) lie where no carrier fills a tenth of the box, the same six on `main`.

The looks that touch 3450-3550 MHz were compared by these columns only.

## 4. Cost

Stage 2 wall time per waveform in a file-mode run on the device engine, median of three alternating runs under the quiet slot (`8909eee` against `b23e3c9`; ms):

| waveform | look | emissions | before | after |
|---|---|---|---|---|
| nr_ul | 814-876 MHz sweep / OTA | 25 / 28 | 2,708 / 517 | 2,583 / 460 |
| lte_ul | 697-717 MHz sweep / OTA | 26 / 395 | 509 / 2,968 | 523 / 3,024 |
| fm_broadcast | 73-123 / 69-119 MHz | 21 / 45 | 85 / 57 | 80 / 55 |
| **hd_radio_fm** | the same | 22 / 50 | **70 / 145** | **96 / 201** |
| dmr | 447-472 MHz / X410 354-846 MHz | 4 / 61 | 9 / 14,232 | 7 / 13,923 |
| p25_phase1 | the same | 6 / 62 | 44 / 14,398 | 11 / 14,021 |
| bluetooth_le_data | 2387-2487 MHz sweep / OTA | 103 / 70 | 2,086 / 2,152 | 2,149 / 1,973 |
| lora_us915 | 900-930 MHz sweep / OTA | 3 / 21 | 93 / 978 | 94 / 962 |

Only `hd_radio_fm` costs more: about 1 ms an emission, the two sign-flip tails on the host. The rest is inside the spread of the runs. The uplink tests run only on a match that would verify against
noise, with one read for all emissions of a call; the others use values the search reads already (`dmr` and `p25_phase1` a few more symbols per sync, `lora_us915` one more integer per run).

## 5. Proof

Every row on `ace5a1e`:

| run | GPU | NumPy |
|---|---|---|
| fast suite | 2,538 passed, 2 skipped | 2,225 passed, 315 skipped |
| nine captures and four derived looks | 13 passed `batch-cupy-device`; 9 passed `batch-cupy` | 13 passed `batch-numpy`; 13 passed `legacy` |
| synthetic set | passed `batch-cupy-device` | passed `batch-numpy` |
| live-loop tests, with `test_images.py`, `test_emitters.py`, `test_live_emitters.py` | 201 passed | 183 passed, 18 skipped |
| `tests/test_argus_*.py` | 52 passed | 41 passed, 11 skipped |
| complete negative sets and `test_verifier_bounds.py` | 1,869 passed, 1 skipped (device engine) | 1,869 passed, 1 skipped |

**Memory** of the synthetic set on `batch-numpy` (`/usr/bin/time -v`, maximum resident set):

| run | `main` `a2ea4fa` | this branch |
|---|---|---|
| all 189 captures | 76.3 GB (the machine was swapping, so too low) and 97.6 GB (repeated with memory free) | 81.8 GB |
| the uplink captures only (`--select _ul_`), twice each | 11.66 and 11.69 GB | 11.67 and 11.67 GB |

This branch needs no more than `main`. The full run's figure depends on what else runs; the uplink captures, where `keep_samples` would show, are equal. The size is the test's own: two such runs at once are what filled the machine in the interim round.

The audit trials of section 2, `own` and the timings of section 4 ran before the rebase, on the same verifier code (`b23e3c9` or, where a verifier did not change after it, an earlier commit). The rebase changed no verifier, so they were not repeated.

`own`: 34 of 34 waveforms verify in 6 of 6 trials, at the levels they had.

## 6. What got worse, what is open, what I doubt

- **Bounds of real signals are weaker now**, sometimes much: HD Radio from as low as 10^-300 to between 10^-13 and 10^-90. Where the pipeline ranks by bound, the order can change (the 31 boxes above).
- One receiver image goes unrecognised (section 3).
- The FM condition is not in the number: a reader of `log10_pfa` alone sees 10^-12 for a station known by its pilot.
- `nr_ul` could use the slot timing the audit found (bursts that begin with a subframe). I did not need it and did not add it.
- A link's access-address rules cost a legitimate broadcast stream (BIS), whose address is derived otherwise, if it breaks one. None of the 217 links does.
- Spectrum-mirrored pieces of LE data verify in 4 of 509 trials (10^-4.7 to 10^-5.0), all in one 200 MSps look; the audit saw one. Not explained.
- The LoRa evidence on real signals is one packet train.
- The live loop was tested by its suites only; I made no ledger comparison.
- `HARD_LIMITS` in the tests lists the four pairs that still verify. `pocsag` and `nr_fr1_dl` on noise repeated at their own period are real gaps, small ones.
