# Phase 16F: an audit of false positives at the verified and confirmed levels

Branch `phase16f-false-positives` from `main` `cb8f191`. Not pushed. 2026-12-23. No file under `nacw/`, no existing test and no pinned data changed. Tool: `tools/audit_false_positives.py`.
Scratch: `/tmp/claude-1072903897/s/319337503655/scratchpad/p16f/` (called `<s>` below; `<runs>` = `.../scratchpad/p14n/final`).

## The answer

**Yes, there are false positives, and the gates do not make them impossible.** The 61 wide looks hold 11,405 boxes at verified or better outside 3450-3550 MHz (2,104 verified, 9,301 confirmed).

- **No label in them was found to name a kind of signal that is not there.** No confirmation in 97,998 negative trials (80,118 on pieces of recordings, 17,880 synthetic) was given to a signal that is not the waveform.
- **Two confirmed Bluetooth boxes are at the wrong frequency**: the receiver's mirror image of a packet elsewhere in the band, 37 dB weaker.
- **249 confirmed boxes borrow the level of another carrier** in the same merged track; 67 of them also name a waveform (HD Radio) that is not on that frequency. Their own carriers are
  verified only. 84 more are rightly confirmed but name the neighbour's waveform.
- **Verified is weaker than its bound says.** Signals that are neither noise nor a library waveform verified in 238 of 11,184 synthetic trials; on real recordings one clock line verified as an NR uplink
  (4 trials, two recordings) and Bluetooth LE bursts as an FM station (2 trials). Weakest: `nr_ul` (comb only), `fm_broadcast` (pilot line), `noaa_weather_radio`, `lte_ul`, `dmr`.

For a ground-truth assistant: a confirmed box labelled from its **own** events can be trusted as to what it is. Not yet to be trusted: a confirmed level a box **inherits**, and the frequency of a
weak Bluetooth, P25 or FM label when a strong one sits at the mirrored place.

## 1. Findings, by how much they matter

All were reproduced by running something; where the cause is read from the code only, it says so.

**1. A box takes "confirmed" from another carrier (249 boxes confirmed, 84 with a neighbour's waveform).** 84 of them: 62 boxes on the LTE carrier at 1977.5 MHz say `nr_fr1_dl`, the rest are like it. A track merged over several carriers gives its level to its boxes; a box over one
carrier gets the level the best of them earned. `emitters.keep_inside` asks whether the record's carriers fill the box, not whether the one that fills it reached the level; it lowers the level only for a carrier found
by averaging (read from the code).

| look | boxes | the carrier in the box | what it reached there | taken from |
|---|---|---|---|---|
| OTA AWS downlink, 50 MSps | 169 | LTE 2125.0 MHz | verified | LTE 2137.5 and 2150 MHz |
| OTA FM, 50 MSps | 67 | FM 96.3 MHz | verified by its pilot | HD Radio at 95.5 MHz |
| C-band 3700-3900 MHz, 200 MSps | 9 | NR 3840-3900 MHz, block 3851.04 MHz | verified by averaging | NR 3809.28 MHz (3800-3840 MHz) |
| X410 PCS / AWS; 850 MHz downlink, 50 MSps | 3; 1 | LTE 2175.0; LTE 889.0 MHz | verified | neighbours |

For the 67 boxes I checked the `waveform` they name: there is no HD Radio at 96.3 MHz in any of five recordings (agreement 54 to 56 %, the level of noise). Their label, `FM_broadcast`, is right. The 9 are
missed by the command below (the 3809.28 MHz carrier is taken to be 100 MHz wide); the spectrogram shows three separate blocks.
`python -m tools.audit_false_positives borrowed --runs <runs>`. Figures: `phase16f_fm_963_borrowed_level.jpg`, `phase16f_aws_2125_borrowed_level.jpg`, `phase16f_cband_3851_borrowed_level.jpg`.

![96.3 MHz](../../figures/phase16f_fm_963_borrowed_level.jpg)

**2. Bluetooth confirmed at the receiver's image.** The same access code, at the same instant, mirrored about the tuned centre, 36 to 37 dB weaker, FSK polarity inverted: 26 packets in five N320 2.4 GHz
recordings, none in the X410's. Labelled there: two confirmed boxes of the wide looks (2407.03 MHz, image of 2466.97; 2470.00 MHz, image of 2430.00) and three of the narrow looks. The BR/EDR search accepts both polarities, and nothing compares
a weak packet with a strong one at the mirrored place. **Mirrored, P25, DMR, BR/EDR, 802.11b and FM with RDS confirm just as well** (section 2), so they are exposed too; no such label was found.
`python -m tools.audit_false_positives pool --look <id> --out <s>/x`, then `images --look <id> --pool <s>/x`, id `sweep/n320_wifi_2g4_2387-2487MHz_c2437M_r100M_g50_ch0` or `sweep/n320_wifi_2g4_wide_2350-2550MHz_c2450M_r200M_g50_ch0`.

![Bluetooth images](../../figures/phase16f_bluetooth_image_confirmed.jpg)

Two relatives. *The edge of the band*: 2452 and 2472 MHz are one frequency in a 20 MSps recording tuned to 2462 MHz; 31 packets were found at both ends and seven boxes at the second end labelled (six confirmed). *Folding*:
beyond the band edge the N320 folds what lies outside: Bluetooth confirmed at 2395-2398 MHz in a look that ends at 2432 MHz, and P25 at 729.231 MHz in a 40 MSps look (769.231 MHz is a public-safety channel; that
it comes from there is inferred). The look-up asked for neither waveform there, so no label resulted.

**3. `nr_ul` verifies lines about 30 kHz apart.** Its CP-OFDM form asks only that every second 15 kHz subcarrier is empty. A synthetic spread-spectrum clock gave bounds down to 10^-439; the real line at 5781.19 MHz
that the pipeline itself names a clock (156.25 MHz x 37) gave 10^-11 to 10^-16.5 in two recordings. NR and LTE downlinks verified as uplink in 53 trials; that is known, and why the form runs in FDD uplink bands only. **Clock
lines are in those bands too** (1,956 boxes in one 814-876 MHz look). The ten labels in the wide looks are real all the same (section 3).
`python -m tools.audit_false_positives other --target nr_ul --source "spread-spectrum clock" --snr 10 30 --trials 40 --out <s>/x.csv`

**4. The DMR bound is wrong for two-level FSK.** Random 2-FSK at 4800 Bd verified as DMR in 35 of 124 trials, bounds to 10^-80. The bound takes 48 fair bits for the sync; all its symbols are outer ones, so on a two-level signal
half of the bits match always (cause read from the bound the class states; `p25_phase1` measures this and still verified 8 of 124, bounds to 10^-10.8). Several sync types on no common 30 ms grid were accepted. None confirmed.
`... other --target dmr p25_phase1 --source GFSK --snr 10 30 --trials 60 --out <s>/x.csv`

**5. A periodic signal passes tests derived for noise.** Noise repeated periodically: `fm_broadcast` 30 of 44 (a harmonic falls on 19 kHz), `hd_radio_fm` 30 of 44, `nr_fr1_dl` 1 of 44. Most used the target's own frame period, the worst case.
Repeated chirps: `lora_us915` 13 of 84, `lte_ul` 3 of 84 (its reference sequences are chirps). Analogue FM: `lte_ul` 17 of 84; `noaa_weather_radio` 72 of 84, which its bound declares: only the channel plan separates it from other FM voice.

**6. Two advertising packets with the same wrong address bit are "LE data, confirmed".** `python -m tools.audit_false_positives ledata`. Built: two BLE advertising PDUs with one bit of the access address flipped give `bluetooth_le_data` 24.0 integrity bits, confirmed. In the
recordings: one such pair (2426 MHz, OTA 200 MSps look), kept from confirming only by the 1 bit its two windows cost. **No verified or confirmed LE data box of the 14 looks that hold any rests on such an address.**

**7. The negative tests pass on crashes and on signals too short to test.** `tests/test_negative_sets.py` counts "not verified" as a pass. Of 2,225 verifier calls in it 150 were skipped (the signal shorter than the verifier needs) and 9 ended in an exception: `ism900_fhss_beacon_a` raises `IndexError` in `search_rows_of` on a short cut with nothing in it (NumPy and CuPy alike); the
handler turns it into "not verified". The file also never ran the device engine: outside a stage scope the stages get NumPy arrays whatever the backend. I ran it inside one.

## 2. The trials

Part B.1, `tests/test_negative_sets.py` complete (`-m "slow or not slow"`): **NumPy 1,219 passed, 1 skipped; device engine (CuPy) 1,219 passed, 1 skipped.** Zero false verifications, zero false passes of a demodulator alone.

Part B.2: every test transmitter against every other target, and 18 sources of no library waveform, at 0, 10 and 30 dB, off the channel centre by up to half its width, at the rates a 50 to 491.52 MSps look delivers.
Part C: 97 looks; those that touch 3450-3550 MHz were not opened. "0 of n": the 95 % upper bound on the rate is 3 / n. "conf.": confirmed.

![Target x source](../../figures/phase16f_matrix.png)

| waveform | B: other library waveforms | B: other sources | C: own signal reversed | C: mirrored | C: half a channel off | C: another band | C: no box | D: boxes verified / confirmed |
|---|---|---|---|---|---|---|---|---|
| atsc_tv | 0 of 198 | 0 of 504 | 0 of 112 | 0 of 112 | 0 of 112 | 0 of 1382 | 0 of 756 | 184 / 0 |
| ble_beacons_trackers | 0 of 192 | 0 of 176 | 0 of 109 | 0 of 109 | **61** of 109 (10 conf.) | 0 of 1624 | 0 of 1132 | 0 / 0 |
| bluetooth_classic | 0 of 198 | 0 of 176 | 0 of 214 | **212** of 214 (164 conf.) | **7** of 214 (4 conf.) | **8** of 1629 (4 conf.) | 0 of 1160 | 51 / 1702 |
| bluetooth_le | 0 of 192 | 0 of 176 | 0 of 109 | 0 of 109 | **105** of 109 (87 conf.) | 0 of 1626 | 0 of 1126 | 67 / 2221 |
| bluetooth_le_data | 0 of 198 | 0 of 176 | 0 of 214 | **1** of 214 | 0 of 214 | 0 of 1531 | 0 of 953 | 78 / 239 |
| dect | 0 of 198 | 0 of 400 | - | - | - | 0 of 1760 | 0 of 1391 | 0 / 0 |
| dmr | 0 of 198 | **35** of 400 | 0 of 9 | **9** of 9 (7 conf.) | **9** of 9 (9 conf.) | 0 of 1750 | 0 of 1107 | 0 / 0 |
| eas_same_afsk | 0 of 198 | 0 of 176 | - | - | - | 0 of 1786 | 0 of 1172 | 0 / 0 |
| flex | 0 of 198 | 0 of 400 | 0 of 3 | **3** of 3 (2 conf.) | **3** of 3 (2 conf.) | 0 of 1752 | 0 of 973 | 0 / 0 |
| fm_broadcast | 0 of 198 | **32** of 504 | **58** of 60 | **58** of 60 (9 conf.) | **29** of 60 | **13** of 1771 | 0 of 1226 | 873 / 81 |
| hd_radio_fm | 0 of 198 | **30** of 504 | **12** of 13 | **13** of 13 | 0 of 13 | 0 of 1767 | 0 of 1142 | 0 / 151 |
| ieee802154_oqpsk | 0 of 198 | 0 of 176 | - | - | - | 0 of 1477 | 0 of 1152 | 0 / 0 |
| ism900_fhss_beacon_a | 0 of 198 | 0 of 176 | 0 of 24 | 0 of 24 | 0 of 24 | 0 of 1676 | 0 of 1219 | 0 / 0 |
| itron_ert | 0 of 198 | 0 of 176 | - | - | - | 0 of 1801 | 0 of 1494 | 0 / 0 |
| lora_us915 | 0 of 198 | **13** of 504 | **1** of 1 | 0 of 1 | **1** of 1 (1 conf.) | 0 of 1788 | 0 of 1203 | 0 / 0 |
| lte_downlink | 0 of 192 | 0 of 504 | 0 of 18 | 0 of 18 | 0 of 18 | 0 of 1285 | 0 of 881 | 48 / 1291 |
| lte_m | 0 of 192 | 0 of 176 | 0 of 6 | 0 of 6 | - | 0 of 1283 | 0 of 882 | 0 / 0 |
| lte_ul | 0 of 198 | **24** of 792 | **21** of 28 | **21** of 28 | - | 0 of 1528 | 0 of 1149 | 6 / 0 |
| mode_s_adsb_1090 | 0 of 198 | 0 of 176 | - | - | - | 0 of 1558 | 0 of 857 | 0 / 0 |
| nbiot | 0 of 198 | 0 of 504 | 0 of 3 | 0 of 3 | - | 0 of 1506 | 0 of 1093 | 0 / 0 |
| noaa_weather_radio | 0 of 198 | **73** of 504 | - | - | - | 0 of 1787 | 0 of 1184 | 0 / 0 |
| nr_fr1_dl | 0 of 198 | **1** of 504 | 0 of 48 | 0 of 48 | **47** of 48 (46 conf.) | 0 of 913 | 0 of 578 | 36 / 609 |
| nr_ul | 0 of 198 | **22** of 792 | **28** of 30 | **27** of 30 | - | **55** of 1519 | **2** of 1160 | 10 / 0 |
| p25_phase1 | 0 of 198 | **8** of 400 | 0 of 70 | **70** of 70 (70 conf.) | **69** of 70 (69 conf.) | **1** of 1753 (1 conf.) | 0 of 1079 | 0 / 654 |
| pocsag | 0 of 198 | 0 of 400 | - | - | - | 0 of 1753 | 0 of 961 | 0 / 0 |
| uat_978 | 0 of 198 | 0 of 400 | - | - | - | 0 of 1774 | 0 of 1319 | 0 / 0 |
| wifi_80211b_dsss | 0 of 198 | 0 of 176 | 0 of 101 | **100** of 101 (84 conf.) | 0 of 101 | 0 of 771 | 0 of 217 | 54 / 199 |
| wifi_awdl_apple | 0 of 198 | 0 of 176 | 0 of 117 | 0 of 117 | 0 of 117 | 0 of 761 | 0 of 272 | 35 / 0 |
| wifi_direct_nan | 0 of 198 | 0 of 176 | 0 of 112 | 0 of 112 | 0 of 112 | 0 of 762 | 0 of 272 | 15 / 0 |
| wifi_eht_80211be | 0 of 198 | 0 of 176 | - | - | - | 0 of 767 | 0 of 270 | 0 / 0 |
| wifi_he_80211ax | 0 of 198 | 0 of 176 | 0 of 83 | 0 of 83 | 0 of 83 | 0 of 765 | 0 of 264 | 8 / 0 |
| wifi_ht_80211n | 0 of 198 | 0 of 176 | 0 of 20 | 0 of 20 | 0 of 20 | 0 of 762 | 0 of 273 | 2 / 0 |
| wifi_ofdm_80211ag | 0 of 186 | 0 of 176 | 0 of 244 | 0 of 244 | 0 of 244 | 0 of 762 | 0 of 275 | 637 / 2154 |
| wifi_vht_80211ac | 0 of 198 | 0 of 176 | 0 of 14 | 0 of 14 | 0 of 14 | 0 of 765 | 0 of 270 | 0 / 0 |
| all | 0 of 6696 | **238** of 11184 | **120** of 1762 | **514** of 1762 (336 conf.) | **331** of 1695 (228 conf.) | **77** of 47894 (5 conf.) | **2** of 30462 | 2104 / 9301 |

The D column counts boxes; `lut_emitters.csv` adds channels found inside wide boxes (115 verified, 134 confirmed rows over the 61 looks).

How to read part C:
- **Another band / no box**: 78,356 trials, 79 verified or better. Certainly false: `nr_ul` on the clock line (4) and `fm_broadcast` on Bluetooth LE bursts (2; bounds 10^-4.1 and 10^-5.5). A known limit: `nr_ul` on cellular downlinks (53). Right waveform, wrong place: Bluetooth 8 (4 confirmed) and
  P25 1 (confirmed), folded or mirrored by the receiver; FM stations 11, all in one 117.5-137.5 MHz look. No other of the 34 waveforms verified once.
- **Mirrored**: what an image does. Not false as to the waveform. **Half a channel off**: P25, NR and BLE decode there, which is tolerance; `fm_broadcast` verified half of its stations 100 kHz off.
- One mirrored LE data piece of 214 verified (17 bits). Not explained; probably a link at the mirrored channel whose image lay in the piece.
- **Reversed**: no waveform confirmed. `fm_broadcast`, `lte_ul`, `nr_ul` and `lora_us915` verify by construction (a line, symmetric sequences, a comb, a chirp): no evidence against them. `hd_radio_fm` does not: its known bits read backwards
  still agree in 60 to 74 %, which the bound calls impossible.
- **Every test can find something**: each verifier verified its own test signal through the same path (34 of 34 waveforms, 6 trials each). Real signals as received were verified for 25 waveforms; for the others no recording holds one.
- "No box" in the target's own band (not in the table, it may be real): `atsc_tv` 1, `ism900_fhss_beacon_a` 3, `lora_us915` 1, `lte_ul` 2, `nbiot` 3, `nr_ul` 1 verified: signals the detector missed, or false; not told apart.

## 3. The labels the recordings have

**Margins.** Verified within one decade of 10^-4: 20 boxes (Wi-Fi 9, BR/EDR 3, FM 3, LE data 2, ATSC 2, NR uplink 1). All have other support: the same access code in another recording, frames with a passing CRC-32 on the channel, a known station,
the common slot timing. Confirmed within 3 bits of 24: 726 boxes, 713 of them one 802.11 frame whose CRC-32 passed, less the number of frames tried; also 10 BR/EDR and 3 LE data. I did not judge those 726 one by one.

**One sync word is enough for "verified" BR/EDR**, so I checked the codes: of the 91 such boxes in the re-run looks, 88 carry a code heard in another recording too, 3 one heard again in the same recording. None was heard once only.

**The stored runs are what the code gives**: 51 of the 61 looks run again on `cb8f191`, 55,712 boxes, none differs in label, level, waveform or how it was labelled. The nine narrow captures of the end-to-end tests, run once: 1,008 verified, 1,396 confirmed boxes; all 56 looks below 50 MSps: 1,711 and 3,248.

**The 42 labels the truth table does not list**

| label | where (MHz) | looks | verdict | support |
|---|---|---|---|---|
| Wi-Fi confirmed, 15 | 5260, 5300, 5320, 5600, 5620, 5720 | OTA 1, sweep_b 1, x410 6, x410_rt 7 | real | on the 20 MHz raster, 4 to 714 frames with a passing CRC-32; at 5300, 5600, 5620, 5720 MHz the access points were heard on other days (they change channel). The table's service bands simply stop short |
| LTE downlink, 8 | 2150, 2160, 2167.5, 2175 | x410, x410_rt | real | one cell identity at one 5 ms timing in seven separate windows (2160 MHz: six of seven, a second cell in the other); 2150 MHz also in the N320 looks |
| LTE uplink verified, 5 | 780.3 (2), 1877.5, 1723.6 (2) | x410 1, x410_rt 4 | real | each find sits in a burst that begins with a subframe and is 14 symbols long, which the verifier does not test; where a look has two finds both keep one 1 ms timing |
| ATSC verified, 2 | 183, 605 | sweep_b, x410_rt | real | the same field phase, to 1 us, in 7 of 7 and 5 of 7 separate windows; neighbouring empty channels 0 of 7 |
| DMR confirmed, 3 | 452.2625, 461.7375 (2) | x410 2, x410_rt 1 | real | 452.2625: same colour code in the N320 look of another day. 461.7375: checksums (240 bits), raster; one recording |
| P25 confirmed, 2 | 851.7375 | x410, x410_rt | real | network code of the system on 851.3875 MHz, checksums (680 bits); one recording |
| NR downlink, 4 | 3839.7-3888.9; 2495.9-2505.0; 2521.5-2526.8; 3840-3900 | x410_rt 3, sweep 1 | 3 real; 3840-3900 real, **its "confirmed" false** | block 3851.04 in three recordings; 2506.95 MHz decoded in five. 2521.5-2526.8 is a slice of that carrier, itself untested |
| NR downlink confirmed, 1 | 3891.9-3895.3 | x410_rt | unsupported | inherited, 41 MHz from the block, at the edge of the receiver's band; not examined, the recording holds 3450-3550 MHz |
| NOAA weather radio verified, 2 | 162.400 | x410, x410_rt | unsupported, probably real | one recording; a continuous FM voice carrier on a weather channel, which is all the verifier tests; not heard by the N320 on another day (`phase16f_noaa_1624_unsupported.jpg`) |

So 39 real (one with a false level), 3 unsupported, none contradicted as to what it is. Also checked: HD Radio at 96.7 MHz (verified at 10^-7.2, not in the truth table) verifies in 7 of 7 windows and at 10^-38 over 0.9 s: real.

**The uplinks** (verified is their ceiling). The verifiers do not use the cell's timing, so it is a check of its own: all 10 `nr_ul` finds of the 814-876 MHz sweep look start within 3 us of one 1 ms grid, 59 of 59 in the 824-849 MHz look, 46 of 46
`lte_ul` finds at 700 MHz. The lone `nr_ul` find in the OTA 814-876 MHz look sits in a burst that begins 2 symbols before the first reference symbol and is 14 long, as the standard has it.

**Contradictions between `x410` and `x410_rt`**: 131 boxes at 2.4 GHz carry another waveform in the other geometry. Every one is a small box (median 3 MHz) inside a whole-frame box (about 50 MHz) of the coarser run: two emissions, no contradiction. All other
differences are verified in one, open or a best guess in the other.

**One identity at two frequencies**: besides the Bluetooth images, none. FM programme codes, network codes and cell identities stay on their own channels; one cell identity on 3709.92 and 3809.28 MHz is one site with two carriers.

**Boxes that hold more than their label**: of 294 confirmed Wi-Fi boxes in the first 16 looks 75 have less than a fifth of their time filled by the frames that label them.

## 4. What each level rests on (part A, read from the code)

Bold: statistics or shape rather than known content.

| waveform | evidence | the verified level rests on; the bound pays for | the confirmed level rests on | the same check in |
|---|---|---|---|---|
| atsc_tv | known sequence | PN511 of the field syncs, 511 signs each: binomial tail x 313 field phases x 1664 segment phases x clocks | Reed-Solomon RS(207,187) of two packets, net of the packets tried | nobody |
| ble_beacons_trackers | header | bluetooth_le's access address (<= 2 errors), plus a beacon format in the PDU (required, not counted) | CRC-24 of that PDU, joint with the access address | bluetooth_le: same packet, same CRC |
| bluetooth_classic | known code, unknown word | 64-bit sync word with 40 check bits (<= 3 errors) at any LAP; two polarities, 4 phases, every window; one packet can verify | the same sync word on two packets of one LAP (40 bits each, + 24 for the repeat); HEC and CRC-16 add to it. No payload check is needed | nobody |
| bluetooth_le | known sequence | 40 bits: preamble and advertising access address (<= 2 errors), 8 phases, 2 preambles | CRC-24 of one PDU, joint with the access address | ble_beacons_trackers; the CRC-24 also bluetooth_le_data |
| bluetooth_le_data | checksum agreement | two different PDUs of one access address imply one CRCInit (24 bits a pair), net of the pairs of every address group; the address itself is not tested against the advertising one | the same 24 bits a pair: three PDUs, or two in a quiet channel | bluetooth_le: its packets with a wrong bit in the address |
| dect | known sequence | 16-bit sync word of the S-field (32 bits required), <= 2 errors, + the 10 ms slot grid | A-field CRC-16 of two bursts | nobody |
| dmr | known sequence | 48-bit sync (<= 5 errors) twice, 9 patterns, + the 30 ms grid | Golay, Hamming, CRC-CCITT, RS(12,9); joint with the sync | nobody |
| eas_same_afsk | known sequence | 60 bits: preamble and ZCZC / NNNN (<= 4 errors) | no checksum: the header's grammar (about 158 bits) and the agreement of its copies | noaa_weather_radio uses the same sync |
| flex | known sequence | 64-bit Sync 1 (<= 6 errors), 10 patterns, 8 phases | BCH(31,21) + parity words (11 bits each), joint with the sync | pocsag: the same code word (another sync) |
| fm_broadcast | **statistics** | a line at 19 kHz +- 6 Hz in the demodulated multiplex: tail of one periodogram bin x bins; no modulation test. RDS blocks add when read | two RDS groups: 40 check bits each, net of the alignments | nobody |
| hd_radio_fm | known sequence | 15 known bits a block on 22 reference carriers: binomial tail x 1.7e7 hypotheses | CRC-12 of three SIS PDUs | nobody |
| ieee802154_oqpsk | known sequence | 319 chips of preamble + SFD (<= 80 errors) | FCS CRC-16, joint with the preamble | nobody |
| ism900_fhss_beacon_a | known sequence | 63 alternating + 31 sync bits, packets on three channels of its raster | CRC-16 agreement of distinct packets on one preset | nobody |
| itron_ert | known sequence | 21 or 24 bits (<= 2 errors), Manchester validity required, not counted | 16-bit check, two packets, joint | nobody |
| lora_us915 | **signal shape** | runs of windows that dechirp to one bin; gamma tail for white noise x W^2 positions. Against other signals two empirical rules (purity, frame structure) | Hamming parity of the code words, header checksum, CRC-16, joint with the run | nobody |
| lte_downlink | known sequence | PSS fold over 16 half-frames: Erlang tail x 9600 offsets x 9 templates x 15 carriers; the SSS (z >= 6) required, not counted | MIB CRC-16 in two frames under one hypothesis | lte_m, nbiot (same CRC-16, other place) |
| lte_m | checksum / known repetition | lte_downlink's bound and the MIB's SIB1-BR field, or the repeated PBCH | the host cell's MIB CRC-16 | lte_downlink: same MIB |
| lte_ul | known sequence | DM-RS base sequence on every subcarrier of an allocation in two symbols one slot apart; Beta tail x allocations x 60 labels | none: verified is its ceiling | nr_ul (other comb and spacing) |
| mode_s_adsb_1090 | **signal shape** + format | preamble pulses and one pulse in each bit of 56 or 112: binomial (1/2 a bit) | CRC-24 parity, joint | nobody |
| nbiot | known sequence | NPSS on noise, NPSS coherent, NSSS: the weakest of three bounds | MIB-NB CRC-16 | lte_downlink (same CRC-16) |
| noaa_weather_radio | **statistics** | constant envelope (binomial of pairs), deviation, voice-band audio, no digital line; bound floored at -5; the channel frequency does the rest | SAME header grammar only: the voice has no check | eas_same_afsk |
| nr_fr1_dl | known sequence | SSS and PBCH DM-RS coherent with the PSS, two blocks of one cell; or one block averaged over the recording | PBCH CRC-24C in two blocks that agree | nobody |
| nr_ul | known sequence, or **comb statistics** | DFT-s-OFDM: low-PAPR sequence on the comb. CP-OFDM: only that every second subcarrier is empty in 2 to 4 symbols (F test), in FDD uplink bands | none: verified is its ceiling | lte_ul |
| p25_phase1 | known sequence | 48-bit frame sync (<= 4 errors), 10 phases, 2 polarities, + the microslot grid | NID BCH(63,16) 48 bits, CRC-16, RS; joint with the sync | nobody |
| pocsag | known sequence | 32-bit sync code word with a second one or the preamble | BCH(31,21) + parity words, joint with the sync | flex: same code word |
| uat_978 | known sequence | 36-bit sync (<= 3 errors) twice, or once at a burst of the right length | RS(48,34), RS(30,18), RS(92,72), joint | nobody |
| wifi_80211b_dsss | known sequence + checksum | SYNC, SFD and PLCP header CRC-16 (22 bits with SIGNAL) | FCS CRC-32 of one frame | the CRC-32 of every 802.11 frame |
| wifi_awdl_apple | header | 144 fixed bits of a decoded action frame | FCS CRC-32 of that frame | wifi_ofdm_80211ag: same frame |
| wifi_direct_nan | header | 56 or more fixed bits of a decoded frame | FCS CRC-32 of that frame | wifi_ofdm_80211ag: same frame |
| wifi_eht_80211be | header with a **CRC-4** | L-SIG, repeated L-SIG, U-SIG: 31 bits against noise, 10 against another Wi-Fi format, a PPDU | CRC-4 of seven PPDUs or more | HE, HT, VHT: same L-SIG |
| wifi_he_80211ax | header with a **CRC-4** | L-SIG, repeated L-SIG, HE-SIG-A: 27 bits against noise, 9 against another Wi-Fi format, a PPDU | CRC-4 of seven PPDUs or more | EHT, HT, VHT: same L-SIG |
| wifi_ht_80211n | header with a checksum | L-SIG, HT-SIG CRC-8: 24 / 15 bits a PPDU | HT-SIG CRC-8, FCS CRC-32 | every 802.11 frame's CRC-32 |
| wifi_ofdm_80211ag | header, few bits | L-SIG and nine zero bits of SERVICE: 18 bits against noise, 9 against another Wi-Fi format, a PPDU | FCS CRC-32 of one frame | every 802.11 frame's CRC-32 |
| wifi_vht_80211ac | header with a checksum | L-SIG, VHT-SIG-A CRC-8: 25 / 16 bits a PPDU | CRC-8 of four PPDUs or more | HT: same CRC-8 |

## 5. Not tested, and doubts

- **Nothing of 3450-3550 MHz.** Four wide looks touch it (`sweep` 3400-3600 and 3525-3725 MHz, `x410` 3404-3896 MHz in both geometries); they were counted, not opened. The count of borrowed levels leaves out boxes that touch the band.
- **No real signal** of `dect`, `eas_same_afsk`, `ieee802154_oqpsk`, `itron_ert`, `mode_s_adsb_1090`, `noaa_weather_radio`, `pocsag`, `uat_978`, `wifi_eht_80211be`: for them part C.1 is empty.
- **Trials are not independent.** Pieces of one recording share emitters; 3 / n is optimistic for them. A wide source against a narrow target is a slice of it.
- **"False by construction" is not certain** where the receiver folds or mirrors: the 20 Bluetooth, P25 and FM verdicts "from another band" were real signals at a wrong place, and are counted apart.
- **"No box" is not "no signal"**: the mask detector looks at one frame in two to four, and pieces up to 1 s cross frames it never saw.
- The synthetic sources were made to be hard (rates within 1.5 % of the target's, periods equal to its frame). The rates among them say where the evidence is thin, not how often it happens on air.
- The live loop and the ARGUS plug-in were not audited. Their channel-level labels have no box attribution, so finding 1 does not carry over as it stands.
- The Wi-Fi HE labels (8 boxes, CRC-4 only) had no independent check beyond none of 83 reversed pieces verifying.
