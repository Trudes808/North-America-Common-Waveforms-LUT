# Degenerate inputs: which checks hold for a trivial reason (2026-12-27)

Question: can a verified or confirmed label be a false positive because a check holds on a word without information (all zeros, all ones, one octet
repeated, an alternation, a short period), or because one chance match is repeated? Every built id (55) was read and measured.
Test file: `tests/test_degenerate_words.py`. NumPy engine only; the device run is owed.

## Result in short
- No generic signal (carrier on and off centre, hum, two tones, square-wave FSK, frames of one byte, silence with a step) reached **confirmed** on any
  id. Two reached **verified**: `atsc3_tv` (a defect, marginal) and `noaa_weather_radio` on 1050 Hz, its own warning tone (allowed).
- Three ids **confirmed on degenerate content behind their own sync word** and are fixed: `dmr`, `p25_phase1` / `p25_phase1_lsm` (one shared line), `wisun_sun_fsk_900`.
- Nine ids confirmed on **one short-checked frame sent again and again**, because every copy counted as a new check. Changed afterwards, one commit a family (section 7): equal words count once.
- `hd_radio_fm` verifies on its own OFDM with another short word on the reference subcarriers. Its docstring says so already; now it is a test.

## 1. The checks, by id
Columns 0, 1, A5, 01, 011: does the BARE check (before any refusal) hold on a word of zeros, ones, the octet A5, an alternation, the three bits 011
repeated (`test_which_checks_hold_for_nothing`; octet checks at every length tried there). "-": no. `s3/`: `nacw/stage3_demod/waveforms/`, `s2/`: `nacw/stage2_verify/waveforms/`,
`fec/`: `nacw/core/fec/`.

| id | check that confirms | start value | 0 | 1 | A5 | 01 | 011 | what refuses it |
|---|---|---|---|---|---|---|---|---|
| acars_vhf | CRC-16, 0x1021 reflected | 0 | holds | - | - | - | - | octets of zero have even parity and no ETX: a block needs ETX / ETB of odd parity (`core/dsp/acars.py` 145) |
| air_band_voice | none (verified at most) | | | | | | | speech statistics; carrier, tone and square waves verify nothing |
| ais | CRC-16 X.25 | ones, inverted | - | - | - | - | - | FF FF FF FF (4 octets) holds; the least frame is 7 octets, and bit stuffing forbids it |
| aprs_ax25_1200 | CRC-16 X.25 | ones, inverted | - | - | - | - | - | the same, least frame 17 octets |
| atsc3_tv | CRC-32 of L1 | ones | - | - | - | - | - | also `0 < sum < n` (`core/atsc3/l1.py` 162) |
| atsc_tv | RS(207,187) | linear | holds | - | - | - | - | `s3/atsc_tv.py` 82, after the correction |
| ble_beacons_trackers | CRC-24 | 0x555555 | - | - | - | - | - | also whitened |
| bluetooth_classic | sync word, HEC, CRC-16 | UAP | - | - | - | - | - | any 18 header bits fit some UAP: worth 0 bits alone, 8 for each further packet; CRC on zeros `s3/bluetooth_classic.py` 205 |
| bluetooth_le | CRC-24 | 0x555555 | - | - | - | - | - | also whitened |
| bluetooth_le_data | CRC-24, start value solved for | the link's | any | any | any | any | any | one PDU proves nothing; different PDUs must agree; runs, equal octets, alternations are no access address (`core/ble/le_phy.py` `link_aa_allowed`) |
| dect | R-CRC 16 | 0, last bit inverted | - | - | - | - | - | the inversion. Copies counted; once since section 7 |
| dme | none (verified at most) | | | | | | | constant interval refused (`s2/dme.py` 168) |
| dmr | Golay(20,8), TACT, CRC-16, RS(12,9) | linear / inverted and masked | slot type, TACT | TACT | - | TACT | - | **was not refused**; now `s3/dmr.py`, in the TACT and slot type tests. CRC and RS blocks: their masks |
| dstar | CRC-16 X.25 | ones, inverted | - | - | - | - | - | |
| eas_same_afsk | header grammar | | - | - | - | - | - | |
| flex | BCH(31,21) + parity; checksum | linear | holds | holds | - | - | - | `s3/flex.py` 230, 245; no correction; the checksum holds on none |
| fm_broadcast | RDS check words | offset words | - | - | - | - | - | the offsets |
| hd_radio_fm | CRC-12 | XOR 0x955 | - | - | - | - | - | also `constant_pdu` (`s3/hd_radio_fm.py` 256). Copies counted; once since section 7 |
| ieee802154_oqpsk | CRC-16 KERMIT | 0 | holds | - | - | - | - | `s3/ieee802154_oqpsk.py` 176 |
| ism900_fhss_beacon_a | CRC-16, start value solved for | the system's | any | any | any | any | any | one packet proves nothing; different fields must agree |
| itron_ert | SCM BCH 16; SCM+ CRC-16 | 0; ones, inverted | SCM | - | - | - | - | id 0 refused (`s3/itron_ert.py` 68, 84). Copies counted; once since section 7 |
| landis_gyr_gridstream_900 | CRC-16, start value listed or solved for | the network's | any | any | any | any | any | at most two octet values refused (`s2/landis_gyr_gridstream_900.py` 95); equal frames once |
| lmr_analog_nbfm | none (verified at most) | | | | | | | a pitch that moves is asked for |
| lora_us915 | Hamming, header checksum, CRC-16 | 0 / linear | holds | Hamming 4/6 to 4/8 | Hamming 4/5, 4/6 | Hamming 4/5 | - | constant words and equal symbols (`s3/lora_us915.py` 173, 204, 274) |
| lte_downlink | CRC-16, port mask | 0 | one port | - | - | - | - | `fec/lte_bch.py` 105 |
| lte_m | that of lte_downlink | | one port | - | - | - | - | the same, and SIB1-BR must be named |
| lte_ul | none (verified at most) | | | | | | | |
| mdc1200 | CRC-16 | 0, inverted | - | - | - | - | - | |
| mode_s_adsb_1090 | CRC-24 | 0 | - | - | - | - | - | zeros leave no remainder, but DF 0 is not decoded: only DF 11, 17, 18 |
| nbiot | CRC-16, port mask | 0 | one port | - | - | - | - | `core/lte/nbiot.py` 406 |
| noaa_weather_radio | SAME grammar | | - | - | - | - | - | |
| nr_fr1_dl | CRC-24C | 0 | holds | - | - | - | - | `s3/nr_fr1_dl.py` 120 |
| nr_ul | none (verified at most) | | | | | | | |
| nxdn | CRC-6, 12, 15, 16 | ones | - | - | - | - | CRC-6 | 6 bits alone are below the floor; equal frames dropped (`s2/nxdn.py` 238) |
| p25_phase1, p25_phase1_lsm | BCH(63,16) of the NID; CRC-16; RS | linear; inverted; linear | NID, RS | NID (one bit off) | - | - | - | constant NID as received (`core/p25/frames_demod.py` 361); **not when it had an error**, now 364; RS 183; CRC-16: its inversion |
| p25_phase2_tdma_outbound | I-ISCH (40,9); RS and CRC-12 | offset; inverted | - | - | - | - | - | the offset word |
| pocsag | BCH(31,21) + parity | linear | holds | holds | - | - | - | `s3/pocsag.py` 115. Copies counted; once since section 7 |
| ssr_interrogation_1030 | parity over the address of ones | 0 | - | - | - | - | - | the overlay |
| ssr_mode_ac_reply_1090 | none (verified at most) | | | | | | | |
| uat_978, uat_978_ground_uplink | RS(30,18), (48,34), 6 x (92,72) | linear | holds | - | - | - | - | after the correction: `s3/uat_978.py` 310, `s3/uat_978_ground_uplink.py` 74 |
| uhf_rfid_gen2_reader_900 | CRC-5; CRC-16 | 01001; ones, inverted | - | - | - | - | - | equal commands once |
| vdl2_136975 | RS(255,249); CRC-16 X.25 | linear; ones, inverted | RS | RS | RS | RS | RS | a whole block of any constant octet, or of a period that divides 255, is a code word; the frame check must hold (`s3/vdl2_136975.py`) |
| wifi_80211b_dsss | CRC-32; PLCP CRC-16 | ones | - | - | - | - | - | FF x 8 holds; `len(set(..)) <= 1` (`s3/wifi_80211b_dsss.py` 80) |
| wifi_ofdm_80211ag, wifi_awdl_apple, wifi_direct_nan | CRC-32 | ones, inverted | - | - | - | - | - | FF x 8 holds; no frame of 14 octets or more |
| wifi_ht_80211n, wifi_vht_80211ac | CRC-8 of the SIG field (HT also CRC-32) | ones, inverted | - | - | - | - | - | Copies counted; once since section 7 |
| wifi_he_80211ax, wifi_eht_80211be | CRC-4 of the SIG field | ones, inverted | - | - | - | - | - | Copies counted; once since section 7 |
| wisun_sun_fsk_900 | CRC-16 KERMIT or CRC-32 | 0; ones, inverted | CRC-16 | CRC-32, 8 octets | - | - | - | **was not refused**; now `s3/wisun_sun_fsk_900.py` 37 |
| ysf_c4fm | CRC-16 of the FICH | 0, inverted | - | - | - | - | - | |
| zwave_908 | XOR octet from 0xFF; CRC-16 | 0xFF; 0x1D0F | - | XOR, odd lengths | - | - | - | the length octet must be the length (`s2/zwave_908.py`); equal frames once |

## 2. What was sent
All at 30 dB over the id's band, each piece at the id's own rate and at most its transmitter's length (2 M samples).

| class | what | must not reach | signals | candidate | verified | confirmed |
|---|---|---|---|---|---|---|
| GENERIC | 8 kinds at the id's rates and deviation | verified | 927 | 925 | 2 | 0 |
| KEYED | its own modulator, every bit zeros / ones / 01 / 0x0F (40 ids; the other 15 have no signal of their own without their training: listed with the reason) | verified | 319 | 318 | 1 | 0 |
| BEHIND | its own sync word, then zeros / ones / 01 / 0x0F / constant but for one bit in 41; on the line, and before the scrambler where there is one (51 ids) | confirmed | 768 | 311 | 457 (its own sync word) | 0 (after the fixes) |
| REPEATED | one good frame again and again (11 ids with a short check) | confirmed | 13 | 0 | 4 | 9 |

The two GENERIC ones: `atsc3_tv` on frames of 0x0F at 768 kbit/s, bound 10^-5.1; `noaa_weather_radio` on a square wave of 1050 Hz, 10^-5.0. The KEYED one: `hd_radio_fm`, 0x0F, 10^-17.4. The nine
REPEATED ones are the state before section 7 (a defect's case stops at its first seed, so the 11 ids gave 13 signals); after it none confirms. Every verifier ran on every signal (none skipped as too short), none raised.
GENERIC was counted before the fixes of section 3. Before them BEHIND confirmed on `dmr` (zeros, nearly ones), `p25_phase1_lsm` (zeros) and `wisun_sun_fsk_900` (zeros).

The quick set holds 721 of the 919 cases (the 15 wide-band ids show it 5 signals each): 712 passed, 9 expected failures, 16.6 min on a machine shared with a dozen
other runs. That is long for the quick suite: more of it can go to `slow` by adding ids to `SLOW`. `-m "slow or not slow"` runs all.

## 3. Fixed
| id | what it did | the line | its own tests |
|---|---|---|---|
| p25_phase1, p25_phase1_lsm | sync, then a constant: a network id with 1 to 6 bits wrong was corrected to the constant code word, "NAC 000, HDU": one frame confirmed with 38.9 bits | `core/p25/frames_demod.py` 364 refuses NAC 000 / DUID 0 and NAC FFF / DUID F. A network with one of those two codes would lose that data unit | pass |
| wisun_sun_fsk_900 | PSDUs of zeros hold their CRC-16 (start value 0): 20 of 20 frames, 281 bits, confirmed | `s3/wisun_sun_fsk_900.py` 37 | pass |
| dmr | the slot type "colour code 0, PI header" is the word of zeros, and a constant or alternating CACH holds a valid TACT: 15 bursts, 183 bits, confirmed | 293: a CACH that repeats after 8 bits is not tried (cost: 3 bits a burst where the TACT and the short LC are both zero); 315: the zero slot type counts only with its PI header's CRC | pass |
| dmr | a third of all 20-bit words decode with three corrections (1.6 bits); the same wrong word in 15 bursts added up to 24.0 bits, confirmed | first a rule for corrected words; since section 7 an equal slot type counts once, corrected or not | pass |

`dmr` is four lines rather than one, and the P25 line is in the engine the two P25 ids share.

## 4. Defects left (expected failures in the test file)
1. **Copies of one frame counted as independent checks** (`dect`, `dmr` idle bursts, `hd_radio_fm`, `itron_ert`, `pocsag`, `wifi_ht` / `wifi_vht`, `wifi_he` / `wifi_eht`): changed, section 7. For HE
   and EHT six equal signalling fields had been claimed as 24 bits and are worth 4.
2. `atsc3_tv`, OFDM body, verified at 10^-5.1 on frames of 0x0F at 768 kbit/s with pauses. A further draw of 100 random byte frames: 1 at or below 10^-4 (10^-7.9); 40 of random
   bits: none. The spread of the prefix products is that of independent samples, and a periodic keyed signal has fewer. Proposed: take the spread
   from sums over blocks of a guard interval's length outside the prefixes.
3. `hd_radio_fm`, verified at 10^-17 (0x0F) and 10^-31 (011) with those words on its reference subcarriers. Proposed: at high quality the
   disagreements must go (here 21 % and 16 % of decisions disagree without noise; the own transmitter: 0 to 4 % at 30 dB).

## 5. What this does not show
- NumPy only; no recording was run, so the cost of the three fixes on real traffic is not measured (they refuse words, they tune nothing).
- Bits are degenerate, levels and timing are the test transmitter's. Clipped, saturated or zero-filled captures are only touched by "silence with a step".
- On 14 ids no BEHIND signal verified, because their signature already asks for content (`acars_vhf`, `ais`, `aprs_ax25_1200`, `ble_beacons_trackers`, `bluetooth_le_data`, `fm_broadcast`,
  `p25_phase2_tdma_outbound`, `uhf_rfid_gen2_reader_900`, `wifi_awdl_apple`, `wifi_direct_nan`, `wifi_ht_80211n`, `wifi_vht_80211ac`, `wifi_he_80211ax`, `wifi_eht_80211be`). There the signals show that
  nothing confirms, not that the check was reached; for the check itself the word table of section 1 is the evidence.
- `dmr`: a clean 20-bit code word at the slot type's place in repeated foreign content (2^-12) still counts in every burst.
- `fm_broadcast`, `nxdn`, `p25_phase2`: read, not in REPEATED: one RDS group (40 bits) or one NXDN frame confirms or stays weak by its own rule.

## 6. Runs
NumPy engine, one process each. This file: 306 BEHIND passed (26 min on a busy machine); KEYED, REPEATED and the bare checks 163 passed, 10 expected failures (9 min). The ids changed: their own
test files with `tests/test_joint_payload_g1.py` and `_g3.py`, 90 passed, 2 skipped; the quick negative, box-negative, tight-box, own-evidence, registry, round-trip and row tests with
`-k "dmr or p25_phase1 or wisun or registry"`, 92 passed. The full quick suite, the slow negative sets, the device engine and the recordings are owed.

## 7. Copies count once
The rule: a word sent again with the same bits is one check. One helper, `core.events.distinct` (it was in the Gridstream and Gen2 verifiers), and `distinct_checks` for packets of several checks: the first
check of a word stays, the packet's sync term moves to the first of its checks that is left. Only stage 3 is changed: the bounds of the verifiers still count every packet.

| commit | ids | the word | what still confirms | what no longer does |
|---|---|---|---|---|
| Itron ERT | `itron_ert` | the packet's 96 or 128 bits | two packets that differ (another meter, another reading) | one reading sent again |
| Wi-Fi HE and EHT | `wifi_he_80211ax`, `wifi_eht_80211be` | the 52 signalling bits | six different signalling fields | the same field six times (4 bits) |
| Wi-Fi HT and VHT | `wifi_ht_80211n`, `wifi_vht_80211ac` | the 48 signalling bits | three different fields; one MPDU with its CRC-32 (HT) | the same field three times (8 bits) |
| DECT | `dect` | the 64 bits of the A-field | two different A-fields | a base that sends nothing but its identity |
| POCSAG | `pocsag` | the 32-bit codeword; the penalty stays that of all codewords read | three different codewords of a batch | idle batches |
| HD Radio | `hd_radio_fm` | the 80-bit SIS PDU | three different PDUs | one PDU again and again |
| DMR | `dmr` | TACT (7 bits), slot type as decoded, block | a burst with a CRC or RS block; idle bursts with four different TACTs (12 + 3 each) | idle bursts with fewer |

Measured on recordings, NumPy, "passes" counted as before and "different" as now:

| recording | id | before | after |
|---|---|---|---|
| four 900 MHz looks (12.5 and 30.72 MSps), whole, file mode: 5,513 boxes, 311 tracks | `itron_ert` | no box verified or confirmed | the same; no box and no track of any id changed label, level, waveform or how |
| 5 GHz channel 36, 20 MSps (pinned) | `wifi_vht_80211ac` | 13 passes, 104 bits, confirmed | 5 different, 40 bits, confirmed |
| the same, whole, against its pinned rows | all | | equal |
| FM band, 24.576 MSps (pinned), 90.5 MHz | `hd_radio_fm` | 10 passes, 120 bits, confirmed | 9 different of 10, 104.7 bits, confirmed |
| the same, 95.5 MHz | `hd_radio_fm` | 9 passes, 108 bits | 9 different, 108 bits |
| the same, whole, against its pinned rows | all | | equal |
| 450 MHz land mobile, 25 MSps, 463.9125 MHz | `dmr` | 246.0 bits, confirmed | 69.4 bits, confirmed |
| 856-906 MHz, 50 MSps, 859.8875 MHz | `dmr` | 650.5 bits, confirmed | 50.0 bits, confirmed |

So the four 900 MHz looks hold no Itron packet that verifies, and say nothing about the cost for `itron_ert`. Neither the 12.5 MSps DECT look (five carriers), the 5 MSps paging look (118 channels of 25 kHz) nor
2.4 GHz channel 11 at 20 MSps verified `dect`, `pocsag` or HE, VHT, HT, EHT when cut directly. What would measure the cost: `itron_ert` a look with meters that repeat; `wifi_he` / `wifi_ht` the 100 MSps 2.4 GHz look
(HT) and any 5 or 6 GHz look with HE and few stations; `dect` an active base with no call; `pocsag` a paging transmitter between messages; `dmr` an idle repeater. A label at risk goes to verified, not away.

Test transmitters, 40 cases each at 25 dB: `itron_ert`, HE, EHT, HT, VHT, `pocsag`, `hd_radio_fm` 40 of 40 confirmed, `dmr` 60 of 60, `dect` 39 of 40 (before: 40; the one holds the identity alone).
Each id's own test file has a case for equal copies (not confirmed) and one for different frames (confirmed). Tests changed because they had confirmed on copies: `test_wf_itron_ert` (three equal packets), `test_wf_wifi_he`,
`_eht`, `_ht` (equal PPDUs), `test_wf_dect` (three equal A-fields), and the formulas of `test_joint_g1`, `_g2`, `_g3` and `test_wf_pocsag`.

Slow negative and box-negative cases (NumPy, the changed id as the target, every other transmitter and hard source): `itron_ert` 135 passed; `dect`, `pocsag`, `dmr` 347 passed; `hd_radio_fm` 77 passed;
the four Wi-Fi ids: stopped by the clock after 89 of about 300 cases, 0 failed (the rest is owed).

Pinned files that move (not re-pinned):
- `tests/data/decode_ladder.json`: 9 cases, bits only, no level: `dect` at 10, 15, 20, 30 dB (138.9, 517.6, 605.5, 507.4 to 59.9, 209.2, 339.1, 311.1, and the count tried), `pocsag` at the same four (528 to 532, now 131 to 186), `dmr` at
  15 dB (7.1 to 6.9). `test_levels_and_outputs_equal_the_ladder_baseline` fails until then.
- Likely, not run (no synthetic set today): the integrity bits of `dmr`, `dect`, `itron_ert`, `pocsag` and `hd_radio_fm` rows in `tests/data/lut_synth_regions_ladder.csv` and `lut_synthetic_rows_ladder.csv`.
- `tests/data/real_regions_ladder.csv` and `real_boxes_summary.csv`: equal on the FM and the 5 GHz channel 36 capture; the other captures not run.
