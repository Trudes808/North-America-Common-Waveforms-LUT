# What the open data sets showed, part V: evidence in stages 2 and 3 (2026-12-29)

Branch `integ-truthfix-v-2026-12-29`, from `integ-truth-2026-12-28` `303e502`. NumPy engine only: nothing here ran on the device (owed: `<scratchpad>/truthfix_v/gpu_owed.sh`). Not pushed. "Before" is `303e502`.

## 1. Results

| item | before | after | what it cost elsewhere |
|---|---|---|---|
| 1. RFID reader on x410's meters | 32 boxes verified, thought false | **the names are right**: a reader is on the air beside the meters. Verifier not changed; 32 boxes, 1,578 of 1,578 boxes of the five pieces with the same label | nothing |
| 2. Bluetooth BR/EDR confirmed by bit errors, composed scene, stages alone, +4 dB | 15 confirmed and 8 verified of 36 | **0 confirmed**, 22 verified (14 confirmed ones are verified, one is a best guess). +14 and +24 dB: 30 of 36 verified, none confirmed, as before | test transmitter: 8 dB 16 / 15 of 30 verified / confirmed -> 10 / 8; 9 dB 27 / 27 -> 26 / 26; from 10 dB on 30 / 30, both. Cut to 40 ms (one to four packets): 10 dB 26 / 19 -> 25 / 17, 11 dB 28 / 24 -> 27 / 23, from 12 dB equal. Two recordings: every box keeps its label |
| 3. LTE bursts of 20 ms at +11 dB and more, through the pipeline (whole runs: 13 recordings, three frequencies) | 0 of 432 verified | **150 of 432**: 77 of 144 at 2593 MHz, 29 at 2155, 44 at 2000. Of the 156 on LTE's raster in tracks the pipeline asked, 147. At +6 dB 8 of 54, below none | no wrong name: every box verified in the 39 runs is LTE (162). POWDER 39 of 40 as before, all 161 boxes equal. A stored 700 MHz look: all 213 boxes and every compared cell equal |
| 4a. POWDER 802.11a, 10 of 40 not verified | cause unknown | the ten are one site's, received at about 2 dB; the verifier needs 3. No fault of the library | - |
| 4b. T-PRIME "802.11n" | 0 of 220 as `wifi_ht_80211n` | the files hold 802.11ac frames: `wifi_vht_80211ac` verifies 167 of 220. The set's label is wrong; the truth run now expects and asks both | - |

## 2. The RFID reader (defect 5)

**Found: a reader.** The recordings called ambient meters hold, in seven of nine pieces of one second, a transmitter that no meter is. Every one of the 50 channels of 500 kHz was searched over each whole piece (not only the detector's boxes); printed were counts and times, never what a command says.

| measured | value | what a meter sends |
|---|---|---|
| carrier | on without a break for up to 0.39 s, on 902.75 + 0.5 k MHz, then on another such channel | bursts of 6 to 45 ms (the library's meter ids) |
| commands (delimiter, Tari, RTcal, symbols of two lengths) | 1,595, **every one a command of the standard by code and length**; none is left over | none |
| symbol lengths | Tari 19.5 to 21 us, RTcal 2.92 to 3.04 Tari, TRcal 1.41 to 1.44 RTcal, the same in all seven pieces | - |
| Queries | 83, and the CRC-5 holds in **83 of 83**. Only two contents in all, one a piece: as chance goes that is two checks of 5 bits, 10^-3, not 83 | - |
| QueryRep and QueryAdjust | 1,423 on channels where a Query was read, and **1,423 name the session that Query opened** (two bits; by chance a quarter would) | - |
| order | an inventory round every 36 ms: a Query, 11 QueryReps, 5 QueryAdjusts | - |

The verifier rests on one Query and its check: 10^-6.0 a box (10^-5.1 for one). That is a bound on one box. The structure around it is what settles that the name is right: short commands have no check, and the verifier does not count them, but 1,595 of 1,595 cannot be chance.
So the brief's second outcome: **the verifier stays as it is.** Asked by itself on the 32 boxes, with a cut made here that is not the pipeline's, 26 verify; in the other 6 the Query is not found in that cut.

**The 32 boxes themselves**: every one lies on the raster (centre within 40 kHz of 902.75 + 0.5 k MHz, where boxes are drawn in steps of 30 kHz), 31 of 32 lie whole inside one unbroken stay of the carrier (stays of 61 to 389 ms), and in 26 my search finds a passing Query inside the box, 26 as with the verifier alone. The other 6
rest on the pipeline's own cut, which is not repeated here.

**A second analysis, made independently the same day** (`docs/dev/reports/2026-12-29_unnamed_signals_review.md`, branch `unnamed-review-2026-12-29`, own code, the first 4 s of each recording; here the middle second) agrees: 247 of 248 Queries pass, two contents, 31 channels of the same raster, stays up to 388 ms, a delimiter of 12.5 us (here 13.0, the
notch at half height). It finds passing Queries in five of nine recordings, here in seven of nine pieces: other seconds were read, and it asks for no more than the envelope's edges. One Query of its 248 fails; none of the 83 here, where a command counts only when every symbol and notch fits.

*Why the truth run called it false*: the set's metadata names the meters only, and the detector's boxes on the reader had no true emission. `tools/truth_score.py`, `KNOWN`, now says so. The floor's count stays (32 names are still not in the truth file).

*The negatives asked for*: 11 waveforms of 902-928 MHz (`itron_ert`, `itron_idm`, `neptune_r900`, Gridstream, SUN FSK, Z-Wave, Z-Wave LR, the hopping beacon, LoRa, ExpressLRS, HaLow), 140 draws each from 0 to 40 dB: 0 of 1,540 verify and **no command at all is read in any**.
Those not yet in the fast negative set are there now. Sensitivity of the reader's test transmitter (not changed): 0 of 20 at 10 dB, 1 at 12, 20 of 20 at 15 dB and above.

To repeat: `python -m tools.truth_run run x410 --boxes detector --select x410_smart_meter --work <scratch> --cpu` (needs the detector's masks).

## 3. Bluetooth BR/EDR (defect 7)

**Cause, as the truth run read it.** Two packets of one LAP counted as different when 8 of the 54 bits after the trailer differed. Those bits are the header's 18, sent three times, and noise reaches 8. Among copies of one packet from the test transmitter 16 % of the pairs did at 10 dB (1,553 of 9,776), 0.6 % at 12 dB.

**Repair** (`stage2_verify/waveforms/bluetooth_classic.py`, `distinct_packets`; stage 3 uses the same). The headers are compared as their repetition code reads them:
- a header tells packets apart only when at most 6 of its 18 triples disagree within themselves (random bits do that with 10^-3.6);
- a second packet is one whose header says the opposite in at least 4 triples that are unanimous in both. For a copy at bit error rate p that is C(18,4) (2 p^3)^4: 10^-7.3 a pair at p = 0.1, 10^-10.9 at 0.05;
- a packet without a header, or with a worse one, cannot be shown to be another one and adds nothing beside others (before, an ID packet or a cut-off copy counted as a second one).

Two more ways a copy counted, closed in stage 3: equal headers a multiple of 64 slots apart agree on the UAP whatever they are (now one vote), and their payload CRC is one check.

**Measured.** 71,728 pairs of copies at 8 to 15 dB: not one has even a single opposite unanimous triple (four are needed). Two different headers of one link differ in fewer than 4 of 18 triples in 0.6 % of pairs: that is what the rule costs a clean signal.

**The bound after it.** Unchanged in form: C(N,k) prod p_i / 2^(24(k-1)) over k different packets. What it now rests on: a chance match of a sync word that comes back in every copy is one, unless two of the copies carry clean and opposite headers. For another transmitter that repeats a word and changes what follows, each frame gets a clean header by chance with 10^-3.6, on top of the chance match itself.

`ALONE` in `tests/test_degenerate_words.py` no longer names the id; it is in `REPEATED` and passes. New tests: copies at 10, 12 and 25 dB, 6 and 64 slots apart, never confirm; four packets of one link, and of each of two links, do.

**The same pattern elsewhere** (a copy made distinct by an error):

| where | state |
|---|---|
| SUN FSK, Z-Wave, Gridstream, R900 **verifiers**: "frames of different content" compared the raw bits, which no check has passed | **repaired**, the same few lines: `core.events.alike`, two frames of one length are one content when at most a fifth of their bits differ. One frame verifies by itself in all four, so levels did not rest on it; the bound did (it grew by a factor h or p for every noisy copy). Two frames of a sender that differ in a counter only now count once too |
| `iridium` (symbols of a burst), `sensor_telemetry_433` (its FSK frames) verifiers | the same form, **not repaired**: Iridium's hash is also what stage 3 counts by, and its broadcast bursts share long beginnings. `itron_idm`: raw bits too, but its bound is capped at one packet's |
| Bluetooth LE data, hopping beacon | safe: an error changes the CRC start value the packet implies, so it does not agree |
| Wi-Fi SIG fields (CRC-4, CRC-8) | an error passes the check one time in 16 (256); the tries it takes are subtracted and outweigh it |
| ids that count frames whose CRC passed | safe: a flipped bit fails the check. Bits outside the check were `itron_ert`'s case, repaired on 2026-12-28 |

## 4. LTE that is on for 20 ms (defect 2)

**The cause has four parts; the truth run named the first.**
1. The event covered the whole analysed record. *Now* it runs from the SSS before the first half-frame whose PSS was there to the end of the last such PSS (`found_span`). A half-frame counts as there when its term of the fold is at least 5 (a unit exponential under noise) and a tenth of the largest.
2. **The verifier never looked at the bursts.** It analyses the first 0.1 s of a recording, and the scene's bursts begin at 0.15 s. *Now*, when the track (its own time, `Emission.meta["spans"]`, which the uplink verifiers read already) fills less than half of that record, its longest stretches of 11 ms or more are searched as well, six at most.
3. A box takes a name only from events that cover 0.3 of its width, and the PSS is 1.08 MHz wide: a carrier of 5 MHz or more could not be named. A continuous carrier takes the name of its track instead. *Now* the event of a burst is as wide as **the cell's own reference signals** are found (`core/lte/crs_width.py`): their values follow from the identity and timing just verified, and each part of the spectrum between two standard bandwidths, on both sides, has to show them at 10^-5. Of 29 bursts of 20 ms that verified, at -4, +1, +11 and +31 dB, 28 gave the true width and one the central six blocks; with a wrong identity always six.
4. Left as it is: bursts whose centre is not on LTE's 100 kHz raster, or not in the band's downlink. Both are the presentation's doing: every recording is 200 MHz wide and moved as a whole, so carriers fall between the raster's points and
   outside the band. The truth run's 142 of 144 moved each burst onto a channel of its own; here:

   | bursts of 20 ms, +11 dB and more | on the raster, asked: verified | on the raster, not asked: verified | off the raster |
   |---|---|---|---|
   | 2593 MHz | 74 of 80 | 3 of 8 | 0 of 56 |
   | 2155 MHz | 29 of 30 | 0 of 58 | 0 of 56 |
   | 2000 MHz | 44 of 46 | 0 of 42 | 0 of 56 |

   (*asked*: the track's list of tries names `lte_downlink`; on the raster: centre within 10 kHz of a multiple of 100 kHz.) What is not asked is outside the band's downlink or scored too low by stage 1: not this package's files.

Continuous carriers (a track on for half of the first 0.1 s or more) take the same path as before, with one record and the same bound.

**The bound for a burst.** The fold's bound is unchanged: over K half-frames, the largest term dropped. 20 ms hold K = 3; the two smaller terms have to sum to 30, and a term is some 100 at most, so a burst has far less to spare than a record of 0.1 s, but at +11 dB it reads 10^-26 to 10^-73. Every event pays log10(records searched), at most 0.85. A burst of 10 ms can verify when padding gives it K = 2 (two occurrences 5 ms apart, one of them dropped); shorter ones never. Where the bound fails 10^-4 the burst stays a best guess.
*False alarms on short records*: 19,200 draws of 12, 20 and 40 ms (noise and all sources of the audit, the returning ones among them): 0 verified. The PSS fold alone passed 10^-4 in 175 of them, all signals that repeat after 5 ms or a divisor; the SSS condition (z >= 6) refused every one, the largest z was 5.5. As the report on dependent samples says, for such a signal the printed bound is not right and the SSS is what holds.

**Measured.** `python -m tools.truth_run run scene_lte --fc 2593e6 --work <scratch> --cpu` (and 2155e6, 2000e6), all 13 recordings each. Four bursts of 10 ms verify as well (LTE too). Beside the verified ones, boxes of the same tracks that were `signal` or the bare band now carry the guess `/LTE`.
Recordings where LTE is always on: POWDER (whole set) and the 700 MHz look give the same boxes, 39 of 40 and 213 of 213. **No box of that look gains the label**, none loses it. It holds no burst, so a real recording of LTE that is on and off has not been tested here (section 7).

**The other verifiers that state a window.** Each was given a signal that is on for a fifth of the record (3 draws at 30 dB):

| id | window | on for a fifth of it |
|---|---|---|
| `lte_downlink`, `lte_m` (which takes over its event) | first 0.1 s; now where the PSS is | verified and owned |
| `nbiot` | whole frames of the first second | verified, **not owned**: the same loss. Left: an anchor carrier is never off |
| `meteor_m_lrpt` | the whole cut | verified, **not owned**. Left: a pass lasts minutes |
| `fm_broadcast` | the cut; its RDS events are placed | verified, owned in 2 of 3 |
| `hd_radio_fm` | 1.5 s at most | verified in 1 of 3, not owned. Left: a station is never off |
| `vor`, `ils_localizer`, `noaa_weather_radio`, `sirius_xm`, `sirius_xm_terrestrial` | 0.25 to 4 s from the start | not verified on such a record: nothing to own. Never off |
| `analog_video_fpv`, `iem_ifb_fm_stereo` | the cut | not verified either. These **can** be switched on during a recording; to find them the search would have to go where the track is, as for LTE. Not done |
| `wireless_mic_uhf` | the cut | no draw verified even alone at this SNR definition: nothing shown |
| `gps_l1_ca`, `galileo_e1_os`, `glonass_l1of` | the cut | not run (satellites are never off) |

## 5. Two causes (item 4)

**POWDER, 802.11a at 5 MSps.** The ten recordings that do not verify are all those of one of the four sites, on both days. They hold the same frames every 5.44 ms (the training field's repetition shows it), but the band lies only 4 dB above the noise at its edges, an SNR of about 2 dB; the other thirty are at 8 to 19 dB. Noise added to two good recordings: 110 of 110 frames found at 5 dB, about 40 at 3 dB, 0 and 5 at 2 dB. The front end finds no frame because its test of the short training field needs a correlation of 0.67, 3 dB. A limit of sensitivity, not a fault; not changed.

**T-PRIME, 802.11n.** All single-transmitter files hold one frame whose preamble is 802.11ac's: `wifi_vht_80211ac` verifies 91 of 100 of them and 76 of the 120 in overlapping pairs (10^-4.8 each: the CRC-8, tail and reserved bits of VHT-SIG-A hold); `wifi_ht_80211n` verifies none of the 220. The 9 single files that do not verify are of one room, recorded at two thirds of the others' rate, narrower than the channel; there all fields read the same and only the last tail bit is wrong.
**At fault: the set's label**, and with it the truth run's expectation. `tools/truth_expect.py` takes both ids as right and `direct` asks both. No verifier was changed. In 2.4 GHz file mode asks neither (defect 3).

## 6. Suites and pinned tables

All on NumPy, on `484a075` (every later commit changes the harness, its tables and this report only), unless said.

| what | result |
|---|---|
| fast suite (`-m "not slow and not data"`) | 6,505 passed, 578 skipped (not run: device), 98 minutes |
| the files of the ids touched, `test_degenerate_words.py`, `test_events.py`, `test_decode_synthetic.py`, slow cases included | 1,727 passed, 4 skipped, 1 expected failure (as before) |
| negative sets, slow ones included, every case that names a touched id | 1,826 passed |
| `test_truth_sets.py -m data` | on `484a075` **1 failed**: seven names on `rfchallenge` that are right but had no pinned row there; the row came with the truth run's last commits. On the merged head: passes, with `test_truth_run.py` and `test_events.py` 39 passed, 1 skipped (the slow part) |
| `truth_score compare` on what was run here | nothing worse |

**Cells that move in the large pinned tables** (not edited). `real_regions_ladder.csv`, 2.4 GHz narrow capture (2419-2431 MHz), column `decode_summary` only, tracks 16, 24, 46, 71, 91, 109, 331 (Bluetooth BR/EDR): the count of distinct packets falls by one or the sum of bits changes, because a copy or a packet with a poor header is not counted; label, level and `integrity_bits` stand. No other capture of that table was run here.
`lut_synth_regions_ladder.csv`, column `box_contains`, empty -> `lte_downlink:verified:1`, track 0 of four captures: `synth_cell_850_dl_00_c882.188M_r50M_snr14`, `synth_cell_aws_dl_00_c2010.990M_r50M_snr15`, `synth_cell_aws_dl_01_c2183.816M_r50M_snr24`, `synth_cell_aws_dl_02_c2008.079M_r50M_snr18`: a box that held too
little of the 0.1 s window now owns the shorter event, which covers less than 0.3 of its width, so it is listed as contents and labels nothing. Column `verified_by`, track 0 of `synth_zwave_908+zwave_908_00_c922.989M`, `_01_c916.376M` and `_02_c912.387M` (names shortened to their centre): the bound of the Z-Wave verifier is weaker, frames alike in four fifths of their bits counting once; confirmed before and after. From 42 of the 300 synthetic captures, before and after, by name (LTE and NR downlinks, 900 MHz ISM, Z-Wave, Bluetooth BR/EDR): **no label, level or waveform changed**, and no other cell but these seven. The three Bluetooth BR/EDR captures and three of the six Z-Wave ones verify nothing on either tree, so they show nothing about it. The
other 258, and `lut_synthetic_rows_ladder.csv`, were not compared.

`tests/data/truth_floor.csv`, raised for the four rows measured whole: LTE of `scene_lte` at 2593 MHz (0 -> 85 found), 2155 (31), 2000 (46), and `wifi_n` of `tprime_clock` asked directly (0 -> 167). At 2155 and 2000 MHz the floor stays 0, because 2 to 3 % less its allowance of 5 % is nothing.

## 7. Not done, not known

- Nothing ran on the device. The new device path (bursts through `verify_many`) has a test that is skipped here.
- The time-division looks at 2500 MHz (100 MSps) and every other wideband LTE look but the ones in section 4: not run. They are where LTE is on and off in a real recording; `gpu_owed.sh`, part `looks`.
- `GENESYS_CBRS` was not run: its recordings last 6.7 ms, below the 11 ms any LTE search needs, and the band's record asks for 5G only.
- Whether copies raise the figure of the 37 ids left in `ALONE` was not looked at.
- LTE below +6 dB: the stages find some bursts when asked, the pipeline none, because stage 1 does not name them. Not a verifier's matter.

## Reviewer's section (2026-12-30)

Read: every changed line under `nacw/`, the tests, the floor table. Joined with the guesses-and-labels package on `integ-truthfix-2026-12-29` (from `main` `8209d1e`); everything below is that joint tree on the device, unless it says NumPy.

**Two faults found in the joint tree, both in the burst search, both fixed there.**

1. `50d2ae8`. With thorough mode, a box drawn over a carrier that is always on became that carrier's burst and took its name (`tests/test_thorough.py::test_a_burst_over_a_cell_that_is_always_on_is_not_the_cell`). Now a cell that the first record also finds while the track is off (`found_beside`, two half-frames or more, 5 ms away from the track's own time) is no burst of the track, and the box is labelled as before bursts were looked at.
2. `86db21f`. The burst search read `em.meta`; a caller's own object with `fc`, `bw` and `source` has none (`tests/test_stages_gpu.py`, the device comparison of `lte_downlink` and `lte_m`). It is read as empty.

**Suites.** Plug-in, annotations and tight boxes 218 passed. Fast suite 7,168 passed, 14 skipped, 2 failed (fault 2; both pass after it). The package's own device script: 147 + 149 + 1,345 + 128 passed, every step exit 0.

**NumPy and the device agree** on this package's truth runs with true boxes: 1,928 of 1,928 boxes (the LTE scene at three frequencies and three levels, POWDER). With the detector's boxes on the five meter recordings both give 32 verified names, 28 of them the RFID reader.

**The 27 stored looks** against the device runs of the tree before (35,565 boxes): 10 boxes moved, none appeared or vanished, 1,120 s before and 1,143 s now.

| look | moved | what |
|---|---|---|
| 2387-2487 MHz, 100 MSps | 8 of 1,828 | Bluetooth BR/EDR, confirmed before: 7 verified now, 1 a best guess. 872 stay confirmed. None rises |
| 1929-1991 MHz | 2 of 572 | a swap: the first frame's box goes from verified to confirmed and the last frame's from confirmed to verified |
| the other 25 | 0 | |

The swap, and three cells at 700 MHz below, have one cause. The cell's event used to cover the whole record of 100 ms and now runs from 2.9 ms to 98 ms, where the sync was found. A box owns a window event from half of the event's analysed time: the first frame held 51 % of the old event and holds 49.6 % of the new one, the last frame the other way round. Which of the two boxes lists the cell changed; no name did.

**Pinned cells, read one by one and written from NumPy reference runs of the joint tree** (`86db21f`; the device run moves the same cells):

| table | cells | what |
|---|---|---|
| recorded captures, 2419-2431 MHz | `decode_summary` of 7 tracks | this report's list: Bluetooth counts |
| recorded captures, 2387-2487 MHz at 100 MSps | `decode_summary` of 18 tracks, `integrity_bits` of 4, `verified_by` of 7 | **not in this report's list** (the package ran without this capture). The same rule: fewer packets counted, weaker bounds. No label and no level moved |
| recorded captures, 726-758 MHz | `box_contains` of 3 tracks; in the box table one box from "own events" to "slice of an always-on track" | **not in the list**: the 50 % edge above. Label and level of all 172 boxes as before |
| synthetic set | `box_contains` of 4 captures, `verified_by` of 3 | this report's list |

The Bluetooth summaries in that table are sentences of counts that were pinned before; they were rewritten only where the table already held one and the new text is the same sentence with other numbers.

**Still owed.** The negatives of the touched ids with the slow ones, and the recorded captures and the synthetic set against the new pins, ran after this was written; their results are in the merge commit's message. The whole truth run on the device with this tree (the LTE floors at 2155 and 2000 MHz are still 0).

