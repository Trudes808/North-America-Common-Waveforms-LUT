# Phase 17V: "verified" against signals that are neither noise nor the waveform

Branch `phase17v-verifier-bounds` from `review-merge` `8909eee`. Not pushed. 2026-12-24. **Interim: no pinned row was regenerated** (17A merges first).
Scratch: `/tmp/claude-1072903897/s/319337503655/scratchpad/p17v/` (`<s>` below). Before: the audit's own files, `p16f/`, and the 61 stored looks, `p14p/r2/`.

## What "verified" means now

For `nr_ul`, `lte_ul`, `fm_broadcast`, `hd_radio_fm`, `dmr`, `p25_phase1`, `lora_us915` and `bluetooth_le_data`, a verified result now excludes, besides noise, the clocks, line combs, chirps,
analogue FM, random FSK and periodic noise of the audit: **165 false verifications in @N@ trials before, 0 after, the same trials and seeds.** Each new test rests on something the
standard puts in the signal, not on a tuned threshold. **No verified or confirmed label of the 61 wide looks was lost.**

It still does not mean more than that:
- `noaa_weather_radio`: any continuous FM voice on a weather channel verifies (72 of 84). Unchanged, on purpose (below).
- `fm_broadcast` by its pilot alone: "not another line" is worth 10^-4.4 to 10^-5.6, whatever the 10^-12 against noise in its evidence says.
- `nr_ul`: an NR or LTE **downlink** still verifies as an uplink (25 trials, 37 before). It has the same reference signal; only the band list keeps it out.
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

New: `test_hard_sources_fast`, 16 cases (50 trials) that all fail on the starting code and pass now, and `test_hard_sources` (`-m slow`), 34 waveforms x 18 sources.
`tests/test_verifier_bounds.py` checks each new bound against 2 to 4 x 10^5 trials of the alternative it is written for.

## 2. Per waveform

"Before / after" are false verifications in the audit's trials. "Real" is the audit's `real` test on pieces of recordings, as received.

| waveform | hard source | before | after | real, before | real, after |
|---|---|---|---|---|---|
| nr_ul | clocks 11 of 84, combs 6 of 84, constant 5 of 44 | 22 | 0 | @nr@ | @nr2@ |
| lte_ul | analogue FM 17, chirps 3, combs 3, clocks 1, of 84 each | 24 | 0 | @lte@ | @lte2@ |
| fm_broadcast | periodic noise 30 of 44, chirp 1, clock 1 | 32 | 0 | @fm@ | @fm2@ |
| hd_radio_fm | periodic noise 30 of 44 | 30 | 0 | @hd@ | @hd2@ |
| dmr | random 2-FSK 35 of 124 | 35 | 0 | @dmr@ | @dmr2@ |
| p25_phase1 | random 2-FSK 8 of 124 | 8 | 0 | @p25@ | @p252@ |
| lora_us915 | chirps 13 of 84 | 13 | 0 | @lora@ | @lora2@ |
| bluetooth_le_data | two advertising packets, one address bit wrong | confirmed | not a link | @ble@ | @ble2@ |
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
73.1545), with steady power. I made this a **condition, not a term of the bound**: the pipeline multiplies the bound by the channels searched (`emitters.py`), so 10^-4.4 written there would have lost most stations. RDS blocks count as before.
Stations tuned half a channel off: 29 of 60 verified before, @half@ now.

**`dmr`, `p25_phase1`: two levels are not four.** The 24 magnitude bits of a sync are worth something only when the payload has inner symbols (TS 102 361-1 10.2; TIA-102.BAAA-A 9.2). New: the share of outer symbols among the 24 around each
sync, against that sync's own level; it replaces the 1/2 in the bound. Real signals measure 0.3 to 0.6, 2-FSK 0.7 to 1. DMR also needs at least half of its syncs on a common 30 ms grid.

**`bluetooth_le_data`.** The rules of Core Specification Vol 6 Part B 2.1.2 for a link's access address (one-bit distance, runs, octets, transitions), and a PDU that implies the advertising CRCInit is no link's. In 46 recordings all 217 links
with two or more PDUs obey them; the one that does not is the false pair of the audit.

**`hd_radio_fm`.** The bound took 1,100 decisions as fair coins. They are not when blocks repeat. New: the same tail with all blocks as one; the weaker counts. A second look is taken when the first fails it. I also computed the tail with all 22 references as
one coin, which would exclude the reversed station, but 0.137 s of a 491 MSps look cannot reach 10^-4 with it: it lost three real stations and is only reported (`log10_tail_refs`).

**`lora_us915`.** A run without a preamble needs symbol values that follow one another at random (LoRa whitens its payload). A repeated sweep steps by about the same number of bins each time (mean step phasor 0.8 to 1; limit 0.6, which costs 0.5 % of the shortest runs).

**`noaa_weather_radio`: verified stays.** Its voice has nothing of its own, so by the principle of the brief a best guess would be the honest ceiling. I kept verified because the verifier runs on the seven weather channels only and its evidence already says "other NBFM voice on the
channel". Two labels of the wide looks rest on it. **This is the owner's call**: requiring the 1050 Hz tone or SAME would make every voice-only station a best guess.
