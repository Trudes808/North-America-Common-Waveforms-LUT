# Phase 21T: tight boxes

Branch `phase21t-tight-boxes` from `main` `fecb00f`. 2026-12-26. Scratch: `<scratchpad>/p21t/`. The page for users is [`docs/ANNOTATIONS.md`](../../ANNOTATIONS.md), "Tight boxes".

## 1. What goes out now

A detector box that is clearly too wide for what was found in it gives way to one box per emission, with the emission's own start, stop and band edges. What is left of it stays as open `signal` where it holds energy.

- On the 27 stored looks 2,604 of 35,565 boxes give way: 1,307 of them are divided into two or more. 9,713 tight boxes and 1,680 open remainders take their place; 495 boxes stay whole, as the open parents of what was drawn inside them.
- On the 2387-2487 MHz look half of all boxes do (934 of 1,828), and 2,894 packets have a box of their own. Median width 2.05 > 1.05 MHz, median length 0.82 > 0.26 ms.
- **Against the truth** (the synthetic set with a third of its boxes drawn too wide): median overlap of box and emission 0.08 > 0.93, mean 0.13 > 0.87, and of 1,290 tight boxes none is worse than the box it came from. The same holds for the other two sets of boxes, 3,376 children in all.
- With emissions that are only verified let in as well (`--tighten-level verified`): 25 of 1,982 are worse, 22 of them on two captures.
- Live, in all three modes, the labels carry the same tight boxes as `children`.

Nothing that file mode decides changed: `lut_boxes.csv`, `lut_emitters.csv` and `lut_regions.csv` of the 27 stored looks are equal to the reference in every column but the seconds. `--no-tighten` writes the annotation file of `main` to the byte, commit and date apart.

![One detected box over Bluetooth LE and Wi-Fi packets](../../figures/phase21t_divided_box.jpg)

![Detected boxes over Bluetooth LE packets on 2480 MHz](../../figures/phase21t_tightened_in_time.jpg)

`tools/plot_tight.py` draws such figures from `lut_boxes.csv`, `lut_tight.csv` and the samples.

## 2. The rule

1. **Emissions.** The events of stages 2 and 3 are put together to packets, transmissions and always-on emitters, once each. The label and level of each are what the box rule gives its own events, with the penalty of the whole search (`boxes._judge`).
2. **Clearly too wide.** The box reaches more than one detector cell beyond the emission on a side, and in all by more than 0.25 of its duration (`SHARE_S`) or 0.5 of its bandwidth (`SHARE_HZ`). Only axes the waveform states are asked.
3. **Replaced.** A box that is too wide for everything found in it, at least one of it confirmed (`--tighten-level verified`: verified), gives way to one child per emission. An emission reached from two boxes is one child.
4. **What is left** is cut in frequency first, then in time inside a child's band. Strips with energy stay as `remainder`, each from its first to its last row with energy. More than six of them, or more than half of the box: the box stays whole, as the open parent of its children.
5. **Everything else stays.** A box that one of its emissions fits, a box named by something that has no place in it, inherited labels and guesses tighten nothing.

Decisions the brief left open:

- **A replaced box gives children to everything verified in it**, not only to what is confirmed. Else a verified packet beside a confirmed one would vanish from the output. A confirmed emission is what triggers it.
- **"More than one cell" is asked per side.** A box drawn exactly on the detector's grid is up to one cell larger on each side.
- **A burst is drawn with all of its extent**, also where the box held only a part. A transmission of many frames and an always-on emitter are drawn within the box.
- **Packets that reach the box's level only together stay one emission**, from the first to the last. A Wi-Fi box confirmed by two frame checks of 32 bits, neither enough alone, is not divided. If that span fits the box, the other packets in it stay contents, as today.
- **Skirts are no remainder.** Beside a child, while it is on, power 20 dB below its density (13 dB within half its width) is what transmit masks allow. Such strips are dropped and counted apart (`skirts`).
- **A box that is mostly something else stays whole** (more than half of it holds energy beside the children): cutting an undecoded burst at a passing packet would spoil it.
- `--in-place` keeps the detector's boxes: the file is the input's own record. It says so.
- A detector box that is a piece of a packet, and fits, stays beside the packet's own box from another detector box. The packet then has two annotations, as it had before.

**The shares.** Boxes that hold one confirmed emission and reach more than a cell beyond it on a side, by the excess as a share of the emission's own extent:

| | 0-0.1 | 0.1-0.2 | 0.2-0.25 | 0.25-0.3 | 0.3-0.4 | 0.4-0.5 | 0.5-1 | 1-5 | over 5 |
|---|---|---|---|---|---|---|---|---|---|
| synthetic set as generated, time | 40 | 4 | 0 | 0 | 12 | 21 | 107 | 0 | 0 |
| synthetic set, band | 153 | 0 | 0 | 5 | 0 | 44 | 181 | 178 | 0 |
| 13 recorded looks, time | 49 | 32 | 16 | 23 | 46 | 54 | 179 | 437 | 135 |
| 13 recorded looks, band | 25 | 36 | 44 | 22 | 158 | 91 | 314 | 392 | 308 |

The generated boxes have a gap between 0.15 and 0.3 in time and between 0.1 and 0.25 in band; the recorded ones have none. 0.25 in time lies in that gap, and the starts and stops are good to a tenth or better. In band 0.5 was taken, because the stated widths themselves are up to 1.45 times what the test transmitters occupy.

## 3. What each waveform states

One line beside the signature, in the verifier's file: `extent = Extent(band, width, source, time, source)` (`nacw/core/extent.py`). `band` is occupied bandwidth throughout: 99 % of the power, or the necessary bandwidth of the emission designator, or the main lobe of hard-keyed pulses. Channel spacing is not used.

- **standard**: the width given, about the carrier as measured. **decoded**: from the frame. **measured**: from the averaged spectrum.
- **burst**: the whole packet. **frames**: first to last frame found, within the box. **stretch**: the box's time. **not stated**: the box's extent on that axis.

| waveform | band | rests on | time | rests on |
|---|---|---|---|---|
| `acars_vhf` | 6 kHz | AM of 2400 bit/s MSK about 1800 Hz (ARINC 618): 2 x (1800 + 1200) Hz | not stated | the block is placed; the carrier is keyed up to 128 characters before it |
| `air_band_voice` | 6 kHz | emission designator 6K00A3E (47 CFR 87.137) | frames, keyed carrier | the keyed carrier, measured to 10 ms |
| `ais` | 10 kHz | GMSK at 9600 bit/s, BT 0.4 (ITU-R M.1371-5 annex 2): 99 % of the power | burst | training sequence to end flag (M.1371-5 annex 2); the ramps, 8 bits at each end, are outside |
| `aprs_ax25_1200` | 10.4 kHz | Carson: 2 x (3.0 kHz deviation + 2.2 kHz tone) | not stated | the frame is placed; the flags sent before it (TXDELAY) have no fixed length |
| `atsc3_tv` | 5.83 MHz | ATSC A/322: 6913 carriers of 843.75 Hz (8K, C_red_coeff 0) | stretch | a station is on all the time |
| `atsc_tv` | 5.51 MHz | ATSC A/53 part 2: 10.762 Msym/s vestigial sideband, roll-off 0.0576, 5.38 MHz at half power; 99 % of the power | stretch | a station is on all the time |
| `ble_beacons_trackers` | 1.05 MHz | GFSK at 1 Msym/s, BT 0.5, index 0.5 (Bluetooth Core, vol 6 part A, 3.1): 99 % of the power | burst | preamble to CRC by the length its header states |
| `bluetooth_classic` | 1 MHz | 20 dB bandwidth at most 1 MHz (Bluetooth Core, vol 2 part A) | burst | the packet's own burst, preamble to its last symbol |
| `bluetooth_le` | 1.05 MHz | GFSK at 1 Msym/s, BT 0.5, index 0.5 (Bluetooth Core, vol 6 part A, 3.1): 99 % of the power | burst | preamble to CRC by the length its header states |
| `bluetooth_le_data` | decoded | the PHY the packet was demodulated at: LE 1M or LE 2M | burst | preamble to CRC by the length its header states |
| `dect` | 1.2 MHz | GFSK at 1.152 Mbit/s, BT 0.5 (ETSI EN 300 175-2): 99 % of the power | burst | S-field to the end of the packet type (EN 300 175-3) |
| `dme` | 500 kHz | 3.5 us pulses (ICAO Annex 10 vol I, 3.5): 99 % of the power lies within 0.4 MHz | burst | a pulse pair, half a pulse beyond both centres |
| `dmr` | 7.6 kHz | emission designator 7K60FXD (ETSI TS 102 361-1, 4FSK at 4800 sym/s) | frames, gaps to 5 ms joined | bursts of 27.5 ms from their sync (TS 102 361-1); a base station's follow each other in 2.5 ms |
| `dstar` | 6 kHz | emission designator 6K00F7W (GMSK at 4800 bit/s) | frames, gaps to 450 ms joined | header and voice frames of 420 ms |
| `eas_same_afsk` | not stated | tones in the audio of a station: the station's own waveform has the carrier | not stated | part of a station's programme |
| `flex` | 16 kHz | emission designator 16K0F1D | not stated | a frame of 1.875 s is placed; a paging transmitter is keyed before it and stays on between frames |
| `fm_broadcast` | 180 kHz | emission designator 180KF3E: 2 x (75 + 15) kHz (47 CFR 2.202); recorded stations: 84 to 178 kHz | stretch | a station is on all the time |
| `hd_radio_fm` | 396.8 kHz | NRSC-5-D: subcarriers to +-546 of 363.4 Hz about the station | stretch | a station is on all the time |
| `ieee802154_oqpsk` | 2.4 MHz | O-QPSK of 2 Mchip/s with half-sine pulses (IEEE 802.15.4-2020): 99 % of the power, 1.2 x the chip rate | burst | preamble to the length its PHY header states |
| `ism900_fhss_beacon_a` | 66 kHz | measured: 2-FSK, 9.6 kBd, 20 kHz deviation (docs/dev/reports, wave 3B); 99 % of the power | burst | unmodulated lead-in, preamble and body as measured, 12.1 to 12.4 ms on the air |
| `itron_ert` | 131 kHz | on-off keyed 32.768 kchip/s Manchester: to the second nulls, 98 % of the power | burst | preamble to the last bit of the message type |
| `landis_gyr_gridstream_900` | decoded | the data rate: 99 % of the power at 9.6, 19.2 or 38.4 kbit/s | burst | the burst its frame lies in, preamble included |
| `lmr_analog_nbfm` | 11 kHz | emission designator 11K0F3E (47 CFR 90.207, 90.209): Carson, 2 x (2.5 + 3.0) kHz | frames, keyed carrier | the keyed carrier, measured to 5 ms |
| `lora_us915` | decoded | the spreading bandwidth the packet was dechirped at | burst | first preamble symbol to the last data symbol, to one symbol |
| `lte_downlink` | decoded | dl-Bandwidth of the MIB x 180 kHz (3GPP TS 36.331, 6.2.2; TS 36.101, 5.6); without one, the widest carrier the spectrum holds | stretch | a cell sends all the time (reference signals in every slot) |
| `lte_m` | not stated | narrowbands inside an LTE carrier: the carrier's own waveform has the band | stretch | a cell sends all the time |
| `lte_ul` | decoded | the resource blocks its reference signals occupy (3GPP TS 36.211, 5.5) | frames, gaps to 0.2 ms joined | subframes of 1 ms on the cell's timing |
| `mdc1200` | 11.2 kHz | emission designator 11K2F2D | not stated | a burst inside a voice transmission: the carrier is keyed before and after it |
| `mode_s_adsb_1090` | 4 MHz | 0.5 us pulses (ICAO Annex 10 vol IV, 3.1.2.2): the main lobe, null to null | burst | preamble and 56 or 112 bits, 64 or 120 us |
| `nbiot` | 180 kHz | one resource block (3GPP TS 36.101, 5.6F) | stretch | an anchor sends all the time |
| `noaa_weather_radio` | 16 kHz | emission designator 16K0F3E | stretch | a station is on all the time |
| `nr_fr1_dl` | measured | the carrier's edges in the averaged spectrum: the block does not say its carrier's width (SIB1 does) | stretch | a cell sends all the time |
| `nr_ul` | decoded | the resource blocks its reference signals occupy (3GPP TS 38.211, 6.4.1.1) | not stated | the symbols between its reference signals are placed; the allocation can begin before and end after them |
| `nxdn` | decoded | the symbol rate: 4K00F1E at 2400, 8K30F1E at 4800 sym/s | frames, gaps to 85 ms joined | frames of 40 or 80 ms |
| `p25_phase1` | 8.1 kHz | emission designator 8K10F1E (C4FM, TIA-102.BAAA) | frames, gaps to 190 ms joined | frames from their sync, up to 180 ms |
| `p25_phase1_lsm` | 8.7 kHz | emission designator 8K70D1W (CQPSK, TIA-102.BAAA) | frames, gaps to 190 ms joined | frames from their sync, up to 180 ms |
| `p25_phase2_tdma_outbound` | 9.8 kHz | emission designator 9K80D7W (H-DQPSK, TIA-102.BBAB) | frames, gaps to 65 ms joined | slots of 30 ms |
| `pocsag` | 16 kHz | emission designator 16K0F1D | not stated | the batches are placed; the preamble before them is 576 bits or more |
| `ssr_interrogation_1030` | 6 MHz | 0.8 us pulses and 0.25 us phase chips (ICAO Annex 10 vol IV, 3.1.1.4 and 3.1.2.1): nine tenths of the power | burst | P1 to P3 or P4, or to the end of P6 |
| `ssr_mode_ac_reply_1090` | 4.4 MHz | 0.45 us pulses (ICAO Annex 10 vol IV, 3.1.1.6): the main lobe, null to null | burst | framing pulse to framing pulse, 20.75 us |
| `uat_978` | 1.3 MHz | CPFSK at 1.041667 Mbit/s, index 0.6 (RTCA DO-282B): 99 % of the power | burst | sync to the length its type states |
| `uat_978_ground_uplink` | 1.3 MHz | CPFSK at 1.041667 Mbit/s, index 0.6 (RTCA DO-282B): 99 % of the power | burst | sync to the last of 4416 bits (DO-282B) |
| `uhf_rfid_gen2_reader_900` | 250 kHz | Gen2 v2 (6.3.1.2) commands at Tari 6.25 to 25 us: 99 % of the power of such a carrier lies within 0.2 to 0.35 MHz | not stated | commands are placed; the reader's carrier stays on between and after them to power the tags |
| `vdl2_136975` | 14 kHz | emission designator 14K0G1D (47 CFR 87.137) | burst | training sequence to the length its header states; the ramp of 5 symbols is outside |
| `wifi_80211b_dsss` | 16.2 MHz | 11 Mchip/s (IEEE 802.11-2020, 15 and 16) inside the +-11 MHz mask: 99 % of the power | burst | SYNC to the LENGTH of its PLCP header |
| `wifi_awdl_apple` | decoded | the format and width its SIG field states, placed by the channel raster; 40 MHz at 2.4 GHz and 320 MHz are not placed | burst | L-STF to the end its L-SIG states |
| `wifi_direct_nan` | decoded | the format and width its SIG field states, placed by the channel raster; 40 MHz at 2.4 GHz and 320 MHz are not placed | burst | L-STF to the end its L-SIG states |
| `wifi_eht_80211be` | decoded | the format and width its SIG field states, placed by the channel raster; 40 MHz at 2.4 GHz and 320 MHz are not placed | burst | L-STF to the end its L-SIG states |
| `wifi_he_80211ax` | decoded | the format and width its SIG field states, placed by the channel raster; 40 MHz at 2.4 GHz and 320 MHz are not placed | burst | L-STF to the end its L-SIG states |
| `wifi_ht_80211n` | decoded | the format and width its SIG field states, placed by the channel raster; 40 MHz at 2.4 GHz and 320 MHz are not placed | burst | L-STF to the end its L-SIG states |
| `wifi_ofdm_80211ag` | decoded | the format and width its SIG field states, placed by the channel raster; 40 MHz at 2.4 GHz and 320 MHz are not placed | burst | L-STF to the end its L-SIG states |
| `wifi_vht_80211ac` | decoded | the format and width its SIG field states, placed by the channel raster; 40 MHz at 2.4 GHz and 320 MHz are not placed | burst | L-STF to the end its L-SIG states |
| `wisun_sun_fsk_900` | decoded | the data rate: 99 % of the power at 50 to 300 kbit/s | burst | the burst its frame lies in, preamble included |
| `ysf_c4fm` | 9.4 kHz | emission designator 9K36F7W | frames, gaps to 105 ms joined | frames of 100 ms from their sync |
| `zwave_908` | decoded | the data rate: 99 % of the power at 9.6, 40 or 100 kbit/s | burst | the burst its frame lies in, preamble included |

**What had to be made to say it** (`Event.emission`, a field no bound, label or attribution reads):

| waveform | the event said | the emission is |
|---|---|---|
| `zwave_908`, `wisun_sun_fsk_900`, `landis_gyr_gridstream_900` | from the last preamble bits; the front end's filter width | from the burst's start, up to 3 ms earlier; 99 % width of the rate |
| `bluetooth_le`, `ble_beacons_trackers`, `bluetooth_le_data` | the energy burst around the packet, which can hold two on a dense advertising channel | preamble to CRC by the header's length |
| Wi-Fi OFDM, seven ids | 16.6 MHz about the 20 MHz channel, whatever the PPDU | the width its SIG field states, placed by the 5 and 6 GHz raster: 17.8 / 36.6 / 76.6 / 156.6 MHz for HT and VHT, 19.1 / 38.2 / 78.2 / 158.2 MHz for HE and EHT |
| `ism900_fhss_beacon_a` | half the lead-in to the end of the check | lead-in to the end of the burst, 12.2 ms |
| `lora_us915` | the run of symbols | the same; without a decoded start of frame no time |

`lte_downlink` states its width only where the MIB was read. A carrier without one has a width guessed from the spectrum; it gets no box, and a box named for it is not cut.

**Against the test transmitters** (20 dB, six draws each; median error of start and stop as a share of the packet): at most 1.1 % in 23 of the 28 waveforms that state a burst. `vdl2_136975` 1.3 % and `ais` 3.2 %: the ramps, 0.4 and 0.8 ms, are left out. `landis_gyr_gridstream_900` 2.5 %: 0.4 ms too wide at each end, the smoothing window of its front end. `dme` 5 %: its pulses have no edge. `ble_beacons_trackers` decoded nothing in these draws; it places packets with `bluetooth_le`'s code. The stated width is 0.8 to 1.45 times what 99 % of the power takes, except pulses (0.3 to 0.6: main lobe) and voice (up to 3.5: the designator).

**On the air** (2387-2487 MHz look, confirmed packets 15 dB or more over the floor, 99 % width, 10th / 50th / 90th percentile): Bluetooth LE 1M 1.03 / 1.05 / 1.12 MHz (n 1,038; stated 1.05), BR/EDR 0.85 / 0.93 / 1.25 (712; 1.0), 802.11b 9.8 / 14.8 / 24.7 (24; 16.2). FM stations without HD Radio on two looks: 84 to 178 kHz (stated 180).

## 4. Truth: the synthetic set

249 captures of `<scratchpad>/review_3g/synth`. Their generator was run again and its clean signal measured: every burst's first and last sample, and the band that holds 99 % of the power (for hard-keyed pulses the generator's nominal width, which 99 % exceeds many times). The generator's resampler is off by up to 0.5 % (a ratio of small integers), so late bursts of the set lie away from the boxes it writes; the truth here is corrected for it.

The set's own boxes are the truth moved out to the detector's grid, so they test only that nothing gets worse. Two more sets of boxes on the same samples stand for a detector that overestimates: each burst's box four times as long and three times as wide (two columns beyond at least), off centre, joined where they then touch, cut at the detector's frames. **a third**: every third box so; **all**: every box.

Overlap is intersection over union with the true extents, box before > tight box after. The Bluetooth LE and LoRa captures were classified on the final file-mode code, the others a few commits before it: what came between touches only those two.

| boxes | level asked | replaced (divided) | children | overlap, median | mean | 10th percentile | children worse than their box |
|---|---|---|---|---|---|---|---|
| a third too wide | confirmed | 1,083 of 15,981 (221) | 1,290 | 0.08 > 0.93 | 0.13 > 0.87 | 0.03 > 0.73 | 0 |
| | verified | 1,564 (318) | 1,982 | 0.07 > 0.89 | 0.13 > 0.80 | 0.02 > 0.32 | 25 |
| all too wide | confirmed | 1,326 of 13,139 (133) | 1,475 | 0.08 > 0.94 | 0.09 > 0.87 | 0.03 > 0.56 | 0 |
| | verified | 1,937 (342) | 2,846 | 0.08 > 0.88 | 0.10 > 0.75 | 0.01 > 0.07 | 62 |
| as generated | confirmed | 611 of 20,919 (0) | 611 | 0.48 > 0.89 | 0.41 > 0.84 | 0.09 > 0.77 | 0 |
| | verified | 711 (0) | 711 | 0.48 > 0.89 | 0.41 > 0.85 | 0.09 > 0.76 | 5 |

**With confirmed emissions no child is worse than its box in any of the three.** Of those verified: 22 and 62 are `atsc3_tv` on two captures whose station the generator put off the television raster; it verifies on both channels it lies across, one of them mostly beside it. 3 and 5 are `uat_978_ground_uplink`, where the box was already within a hundredth.

In the as-generated set 611 boxes are replaced because the generator's box is wide itself: the nominal 200 kHz of a Z-Wave or Wi-SUN capture whose signal fills 60 to 120 kHz, and the drift above.

Per waveform, "a third too wide", confirmed; (v): the set confirms none of it, verified. Medians of the absolute edge errors, start / stop and lower / upper, before > after in detector cells, then after as a share of the emission's duration and width:

| waveform | n | overlap, median | worse | start and stop, cells | band edges, cells | after: start, stop, edges as a share of the emission |
|---|---|---|---|---|---|---|
| `acars_vhf` | 45 | 0.06 > 0.74 | 0 | 0 / 0 > 0 / 0 | 2.8 / 2.8 > 0.02 / 0.03 | 0 / 0, 0.067 / 0.1 |
| `air_band_voice` (v) | 14 | 0.01 > 0.24 | 0 | 0 / 0 > 0 / 0 | 3 / 3 > 0.12 / 0.12 | 0 / 0, 1.617 / 1.62 |
| `ais` | 11 | 0.02 > 0.89 | 0 | 65.7 / 78.8 > 9.9 / 10 | 3.9 / 3.9 > 0.01 / 0 | 0.032 / 0.032, 0.031 / 0.012 |
| `aprs_ax25_1200` | 18 | 0.15 > 0.87 | 0 | 0 / 0 > 0 / 0 | 5.1 / 5.1 > 0.13 / 0.13 | 0 / 0, 0.069 / 0.067 |
| `atsc3_tv` | 33 | 0.33 > 0.99 | 0 | 0 / 0 > 0 / 0 | 116.9 / 124.9 > 0.57 / 0.57 | 0 / 0, 0.005 / 0.005 |
| `bluetooth_le` | 21 | 0.06 > 0.91 | 0 | 9.9 / 10.8 > 0 / 0 | 72.7 / 57.8 > 1.77 / 1.75 | 0 / 0, 0.047 / 0.046 |
| `dmr` (v) | 48 | 0.04 > 0.75 | 0 | 0 / 0 > 0 / 0 | 3.8 / 3.8 > 0.02 / 0.02 | 0 / 0, 0.06 / 0.066 |
| `dstar` | 8 | 0.17 > 0.80 | 0 | 0 / 0 > 0 / 0 | 2.5 / 2.5 > 0.11 / 0.1 | 0 / 0, 0.112 / 0.102 |
| `fm_broadcast` | 30 | 0.15 > 0.48 | 0 | 0 / 0 > 0 / 0 | 12.7 / 12.2 > 1.97 / 1.91 | 0 / 0, 0.544 / 0.527 |
| `ieee802154_oqpsk` | 59 | 0.08 > 0.96 | 0 | 38.6 / 25.6 > 0 / 0 | 55.4 / 51.6 > 0.9 / 1.01 | 0 / 0, 0.018 / 0.02 |
| `itron_ert` (v) | 3 | 0.09 > 0.91 | 0 | 95.3 / 104.8 > 0 / 0.4 | 10.1 / 9.1 > 0.45 / 0.45 | 0 / 0.005, 0.046 / 0.045 |
| `landis_gyr_gridstream_900` (v) | 51 | 0.06 > 0.94 | 0 | 191.8 / 367.8 > 4.8 / 4.9 | 9.3 / 9.3 > 0.03 / 0.03 | 0.008 / 0.008, 0.019 / 0.021 |
| `lmr_analog_nbfm` | 8 | 0.06 > 0.74 | 0 | 0 / 0 > 0 / 0 | 2.9 / 2.9 > 0.07 / 0.05 | 0 / 0, 0.215 / 0.147 |
| `lora_us915` (v) | 5 | 0.24 > 0.68 | 0 | 84.5 / 53.1 > 84.5 / 53.1 | 17.3 / 11.3 > 0.34 / 0.3 | 0.198 / 0.147, 0.025 / 0.022 |
| `mdc1200` | 8 | 0.06 > 0.73 | 0 | 0 / 0 > 0 / 0 | 2.9 / 2.9 > 0.08 / 0.06 | 0 / 0, 0.227 / 0.158 |
| `mode_s_adsb_1090` | 240 | 0.09 > 0.99 | 0 | 1.7 / 4.7 > 0 / 0 | 139.2 / 119.7 > 0.14 / 0.14 | 0 / 0.001, 0.001 / 0.001 |
| `noaa_weather_radio` (v) | 9 | 0.10 > 0.38 | 0 | 0 / 0 > 0 / 0 | 5.4 / 5.3 > 1.03 / 1 | 0 / 0, 0.826 / 0.806 |
| `nxdn` | 96 | 0.05 > 0.94 | 0 | 0 / 0 > 0 / 0 | 2.8 / 2.8 > 0.01 / 0.01 | 0 / 0, 0.036 / 0.027 |
| `p25_phase1` | 47 | 0.13 > 0.96 | 0 | 0 / 0 > 0 / 0 | 1.6 / 3.6 > 0.01 / 0.02 | 0 / 0, 0.018 / 0.03 |
| `p25_phase1_lsm` | 21 | 0.03 > 0.56 | 0 | 0 / 0 > 0 / 0 | 2.9 / 2.9 > 0.08 / 0.08 | 0 / 0, 0.391 / 0.394 |
| `p25_phase2_tdma_outbound` | 21 | 0.14 > 0.83 | 0 | 0 / 0 > 0 / 0 | 2.6 / 2.6 > 0.08 / 0.09 | 0 / 0, 0.102 / 0.107 |
| `pocsag` | 3 | 0.19 > 0.96 | 0 | 0 / 0 > 0 / 0 | 6.3 / 8.3 > 0.07 / 0.08 | 0 / 0, 0.021 / 0.022 |
| `ssr_interrogation_1030` | 5 | 0.04 > 1.00 | 0 | 2.1 / 1.4 > 0 / 0 | 241 / 202 > 0 / 0 | 0.001 / 0.004, 0 / 0 |
| `ssr_mode_ac_reply_1090` (v, all wide) | 1 | 0.02 > 0.07 | 0 | 5 / 2.5 > 4.1 / 0 | 172.5 / 81.5 > 29.17 / 29.17 | 8.183 / 0.001, 0.233 / 0.233 |
| `uat_978` | 6 | 0.08 > 0.84 | 0 | 60.5 / 48.1 > 0 / 0 | 124.8 / 160.3 > 11.81 / 9.33 | 0 / 0, 0.106 / 0.084 |
| `uat_978_ground_uplink` (v) | 29 | 0.75 > 0.77 | 3 | 0.4 / 0.6 > 0 / 0 | 26.3 / 26.3 > 19.71 / 20.87 | 0 / 0, 0.114 / 0.12 |
| `uhf_rfid_gen2_reader_900` | 76 | 0.28 > 0.47 | 0 | 5.4 / 0.5 > 5.4 / 0.5 | 4.3 / 4.3 > 0.52 / 0.52 | 0.149 / 0.014, 0.056 / 0.055 |
| `vdl2_136975` | 2 | 0.06 > 0.85 | 0 | 66.7 / 32.5 > 0.4 / 0.4 | 25.9 / 15.7 > 1.02 / 0.89 | 0.011 / 0.011, 0.082 / 0.071 |
| `wisun_sun_fsk_900` | 239 | 0.07 > 0.91 | 0 | 118.9 / 91.1 > 0.7 / 0.7 | 8.7 / 9.1 > 0.26 / 0.25 | 0.008 / 0.008, 0.034 / 0.033 |
| `ysf_c4fm` | 19 | 0.08 > 0.60 | 0 | 0 / 0 > 0 / 0 | 2.8 / 2.8 > 0.15 / 0.16 | 0 / 0, 0.337 / 0.338 |
| `zwave_908` | 274 | 0.05 > 0.89 | 0 | 31.2 / 38.1 > 0.9 / 1 | 12.5 / 12.1 > 0.32 / 0.29 | 0.01 / 0.01, 0.039 / 0.05 |

- Where time is not stated or a stretch, the box's time stands (0 cells: these captures are continuous, or the frame is).
- Low overlaps after are stated widths above what this transmitter fills: FM (180 kHz stated, 90 kHz generated with quiet audio, 84 to 178 kHz measured on the air), CQPSK, voice in 16 and 6 kHz designators, a reader at its lowest rate.
- 31 of 55 waveforms occur. The set's Wi-Fi, DECT and BR/EDR captures are generic signals that do not decode, and cells confirm nothing in it. For these section 3 and the scenes are the proof.

**Remainders.** The set holds nothing but its emission, so every remainder is either an undecoded packet or false. "A third": 92 strips kept of 3,104 looked at, 74 of them beside ADS-B messages (the side lobes of hard-keyed pulses and messages not decoded), 14 undecoded Bluetooth LE packets 18 dB over the floor, 4 beside interrogations.

**The added scenes** (22 dB, detector cells 51.2 us x 19.5 kHz):

| scene | emission | overlap | edges off, cells: start, stop, lower, upper |
|---|---|---|---|
| two of one waveform side by side | 802.15.4, 2425 MHz | 0.10 > 1.00 | 4.7, 14.1, 93, 605 > 0.0, 0.0, 0.2, 0.2 |
| | 802.15.4, 2435 MHz | 0.12 > 0.99 | 6.6, 4.0, 605, 93 > 0.0, 0.0, 0.4, 0.4 |
| two waveforms in one box | 802.15.4 | 0.06 > 0.99 | 2.7, 45, 707, 195 > 0.0, 0.0, 0.4, 0.4 |
| | Bluetooth LE | 0.00 > 0.94 | 81, 2.4, 280, 690 > 0.0, 0.1, 1.2, 1.2 |
| a box four times too long | 802.15.4 | 0.25 > 1.00 | 63, 62, 0.6, 0.6 > 0.0, 0.0, 0.3, 0.3 |
| an emission that sticks out on one side (30 % outside) | 802.15.4 | 0.23 > 1.00 | 83, 12, 0.6, 0.6 > 0.0, 0.0, 0.3, 0.3 |

(True widths here are the stated ones.) With a second, unknown signal in the box, a remainder stays over it; without one, none does (`tests/test_tighten.py`).

## 5. The 27 stored looks, file mode

`tools/wideband_looks` on `8cf3083`, device engine, against `<scratchpad>/review_19n/`: 35,565 rows of `lut_boxes.csv`, 220 of `lut_emitters.csv`, 1,892 of `lut_regions.csv`: **0 differ in any column but `sdw_seconds`**. 0 fallbacks.

One look had to be run again. The first run of 1929-1991 MHz differed in 12 boxes: its one wide track got no stage-1 band features, a step that swallows its exception (`run_capture`, `iq_features`; on the device for long pieces). Two other agents used the GPU and the memory at that time. Three other runs of the look, two of them on the same code, are equal to the reference. The cause was not shown, because the report files do not keep the exception. This package does not touch that code.

| | |
|---|---|
| boxes | 35,565 |
| replaced | 2,604 (7.3 %), of which divided into two or more 1,307 |
| children | 9,713: 7,722 confirmed, 1,991 verified; 7,189 with their own time and band, 2,524 with their own band |
| too wide for everything found but kept: one emission fits | 453 |
| ... named by something that cannot be placed | 7 |
| strips beside children: with energy, kept as `remainder` | 1,680 |
| ... at the floor, dropped | 6,675 |
| ... with no more than a skirt, dropped | 1,587 |
| ... of a cell or two, too narrow to tell, dropped | 30,833 (between packets of dense channels) |
| boxes kept whole as an open parent | 495 |
| annotations going out | 44,849 |
| boxes that stay and are a piece of a packet drawn beside them | 11 |

Per look (10th / 50th / 90th percentile of the replaced boxes and of their children; energy / floor / skirt / too narrow are strips):

| look | boxes | replaced (divided) | children (confirmed) | strips: energy / floor / skirt / too narrow | parents kept | width kHz before > after | ms before > after | s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1929-1991 MHz | 572 | 12 (12) | 29 (29) | 12 / 4 / 3 / 1 | 0 | 38300/39400/54100 > 13500/13500/15300 | 25.6/25.6/25.6 > 25.6/25.6/25.6 | 0.2 of 15 |
| 2107-2157 MHz | 1486 | 9 (3) | 13 (13) | 10 / 8 / 3 / 1 | 2 | 17200/24300/37900 > 9000/9000/13500 | 31.5/31.5/31.5 > 31.5/31.5/31.5 | 0.2 of 41 |
| 69-119 MHz | 1715 | 13 (11) | 27 (24) | 0 / 37 / 0 / 0 | 0 | 1260/1660/1920 > 180/180/397 | 31.5/31.5/31.5 > 31.5/31.5/31.5 | 0.1 of 13 |
| 3400-3600 MHz | 625 | 0 (0) | 0 (0) | 0 / 0 / 0 / 0 | 0 | - > - | - > - | 0.0 of 33 |
| 3700-3900 MHz | 253 | 15 (15) | 36 (29) | 7 / 14 / 0 / 7 | 0 | 149000/163000/200000 > 39800/60300/99000 | 26.2/26.2/26.2 > 26.2/26.2/26.2 | 0.2 of 56 |
| 2387-2487 MHz | 1828 | 934 (357) | 2894 (2728) | 782 / 3229 / 589 / 14977 | 111 | 1370/2050/17000 > 1000/1050/2000 | 0.307/0.819/4.15 > 0.081/0.256/0.389 | 2.2 of 48 |
| 2350-2550 MHz | 2191 | 697 (336) | 2378 (2224) | 539 / 1893 / 362 / 13014 | 180 | 1560/2730/21700 > 1000/1050/2000 | 0.307/1.18/6.3 > 0.128/0.264/0.376 | 2.4 of 124 |
| X410 3404.24-3895.76 MHz | 2089 | 45 (45) | 135 (135) | 3 / 42 / 0 / 36 | 0 | 198000/207000/232000 > 40100/56200/99500 | 21.3/21.3/21.3 > 21.3/21.3/21.3 | 1.9 of 77 |
| X410 1254.24-1745.76 MHz | 5671 | 0 (0) | 0 (0) | 0 / 0 / 0 / 0 | 0 | - > - | - > - | 0.2 of 45 |
| X410 4.24-495.76 MHz | 46 | 46 (46) | 789 (99) | 0 / 176 / 69 / 417 | 46 | 489000/490000/490000 > 16/180/5510 | 21.3/21.3/21.3 > 21.3/21.3/21.3 | 2.0 of 67 |
| X410 654.24-1145.76 MHz | 60 | 46 (46) | 766 (583) | 0 / 213 / 131 / 457 | 46 | 403000/491000/492000 > 8.7/8.7/9000 | 21.3/21.3/21.3 > 21.3/21.3/21.3 | 1.6 of 66 |
| X410 954.24-1445.76 MHz | 1072 | 0 (0) | 0 (0) | 0 / 0 / 0 / 0 | 0 | - > - | - > - | 0.0 of 68 |
| X410 4.24-495.76 MHz | 1552 | 15 (5) | 23 (23) | 2 / 7 / 0 / 2 | 13 | 10700/29300/42300 > 7.6/8.1/5830 | 11.9/21.3/21.3 > 12.5/21.3/21.3 | 0.4 of 73 |
| X410 654.24-1145.76 MHz | 761 | 92 (92) | 604 (512) | 26 / 182 / 84 / 456 | 22 | 2880/28300/108000 > 8.7/8.7/9000 | 21.3/21.3/21.3 > 21.3/21.3/21.3 | 1.3 of 61 |
| X410 954.24-1445.76 MHz | 588 | 0 (0) | 0 (0) | 0 / 0 / 0 / 0 | 0 | - > - | - > - | 0.0 of 87 |
| 88-108 MHz | 1804 | 9 (3) | 12 (9) | 0 / 14 / 0 / 5 | 0 | 408/672/878 > 180/288/397 | 21.3/21.3/21.3 > 21.3/21.3/21.3 | 0.1 of 10 |
| 73-123 MHz | 641 | 66 (51) | 229 (85) | 5 / 99 / 0 / 169 | 2 | 342/1290/2290 > 180/180/397 | 31.5/31.5/31.5 > 31.5/31.5/31.5 | 0.4 of 13 |
| 900-930 MHz | 2111 | 6 (0) | 6 (6) | 1 / 5 / 1 / 7 | 2 | 195/240/450 > 64.2/66/66 | 7.33/8.83/17.1 > 12.2/12.2/76.8 | 0.1 of 23 |
| 914-926 MHz | 1056 | 5 (0) | 4 (4) | 2 / 11 / 0 / 1 | 1 | 139/159/391 > 66/66/66 | 10.6/14.4/31.2 > 12.2/12.2/12.2 | 0.0 of 44 |
| 899.64-930.36 MHz | 1920 | 27 (0) | 26 (26) | 4 / 19 / 1 / 38 | 21 | 210/450/648 > 66/66/66 | 9.95/17.1/17.1 > 12.2/12.2/12.2 | 0.2 of 14 |
| 913.75-926.25 MHz | 426 | 15 (0) | 14 (14) | 4 / 36 / 0 / 5 | 4 | 122/220/562 > 66/66/66 | 9.44/12.6/41.9 > 12.2/12.2/12.2 | 0.2 of 17 |
| 850-900 MHz | 1615 | 84 (37) | 123 (123) | 6 / 98 / 21 / 103 | 1 | 146/293/24400 > 8.7/8.7/9000 | 8.57/31.5/31.5 > 6.76/31.5/31.5 | 0.1 of 10 |
| 814-876 MHz | 2493 | 209 (19) | 208 (208) | 0 / 49 / 0 / 391 | 9 | 120/120/420 > 8.7/8.7/8.7 | 0.35/1.6/25.6 > 0.35/2.02/25.6 | 0.1 of 8 |
| 814.28-875.72 MHz | 1378 | 129 (107) | 391 (391) | 2 / 117 / 18 / 408 | 6 | 180/360/1200 > 8.7/8.7/8.7 | 25.6/25.6/25.6 > 25.6/25.6/25.6 | 0.2 of 13 |
| 856.5-906.5 MHz | 865 | 30 (30) | 60 (30) | 59 / 29 / 0 / 0 | 0 | 25000/26100/26800 > 9000/11800/14600 | 31.5/31.5/31.5 > 31.5/31.5/31.5 | 0.2 of 12 |
| X410 354.24-845.76 MHz | 230 | 46 (46) | 649 (281) | 169 / 280 / 235 / 243 | 2 | 408000/492000/492000 > 8.1/5510/9000 | 21.3/21.3/21.3 > 21.3/21.3/21.3 | 2.2 of 66 |
| X410 354.24-845.76 MHz | 517 | 54 (46) | 297 (146) | 47 / 113 / 70 / 95 | 27 | 15000/134000/325000 > 8.1/5510/9000 | 12.5/21.3/21.3 > 21.3/21.3/21.3 | 1.2 of 105 |

What was drawn, most first: Bluetooth LE 2,675 confirmed (0.18 / 0.27 / 0.38 ms), BR/EDR 1,547 (0.14 / 0.15 / 0.42 ms), P25 CQPSK 1,521 and C4FM 278, FM 748 verified and 118 confirmed, LTE 410 confirmed (and 168 verified ones whose MIB was read), ATSC 1.0 406 verified, LE data 374, Wi-Fi OFDM 262, NR 218, ATSC 3.0 107, 802.11b 94, DMR 68, the 900 MHz beacon 49.

**With `--tighten-level verified`** (13 looks, 18,396 boxes, same events):

| level asked | boxes | replaced (divided) | children confirmed / verified | too wide for all but one fits |
|---|---|---|---|---|
| confirmed (default) | 18,396 | 2,088 (833) | 5,498 / 474 | 285 |
| verified | 18,396 | 2,323 (839) | 5,498 / 708 | 1,040 |

It adds 235 boxes, most of them over FM stations (161 more children); on 2.4 GHz almost everything that has a place is confirmed anyway. The synthetic truth has the verified level at the same median with a longer tail. The default follows the request; the choice is the owner's.

## 6. Live modes

`SnippetLabel.children`, `LiveClassifier.tight_of(detection)`: the same rule (`pipeline/live_tight.py`). Packets a search found in the detection, or its own decode gave, have their own time and band. Where the name comes from a held channel only the band is tightened. The detection stays, as the open parent.

Nine looks replayed (`tools/audit_live_labels replay`, a clock that counts calls). Against `main`: every label, level, basis and content of 36,372 boxes and all 802 entries equal.

| look | mode | boxes | replaced (divided) | children: own time and band / band | width, kHz | tightening, ms a frame |

|---|---|---|---|---|---|---|

| 2107-2157 MHz | whole band | 1486 | 1 (1) | 0 / 3 | 48600 / 48600 / 48600 > 9000 / 9000 / 12600 | 0.9 |

| 2107-2157 MHz | frequency | 1486 | 0 (0) | 0 / 0 | - > - | 2.4 |

| 2107-2157 MHz | time-only | 1486 | 9 (3) | 0 / 13 | 17200 / 24300 / 37900 > 9000 / 9000 / 13500 | 1.3 |

| 850-900 MHz | whole band | 1615 | 97 (39) | 1 / 138 | 146 / 244 / 24300 > 8.7 / 8.7 / 9000 | 0.3 |

| 850-900 MHz | frequency | 1615 | 47 (0) | 0 / 47 | 146 / 244 / 527 > 8.7 / 8.7 / 8.7 | 1.1 |

| 850-900 MHz | time-only | 1615 | 61 (26) | 0 / 89 | 146 / 244 / 488 > 8.7 / 8.7 / 8.7 | 1.2 |

| 814-876 MHz | frequency | 2493 | 0 (0) | 0 / 0 | - > - | 1.4 |

| 814-876 MHz | time-only | 2493 | 208 (17) | 0 / 227 | 120 / 120 / 360 > 8.7 / 8.7 / 8.7 | 1.2 |

| 69-119 MHz | whole band | 1715 | 13 (11) | 0 / 27 | 1260 / 1660 / 1920 > 180 / 180 / 397 | 0.8 |

| 69-119 MHz | frequency | 1715 | 0 (0) | 0 / 0 | - > - | 21.4 |

| 69-119 MHz | time-only | 1715 | 12 (11) | 0 / 26 | 1610 / 1680 / 1940 > 180 / 180 / 397 | 2.3 |

| 2387-2487 MHz | whole band | 1969 | 356 (44) | 295 / 125 | 1170 / 1760 / 2880 > 1000 / 1050 / 2000 | 3.6 |

| 2387-2487 MHz | frequency | 1969 | 416 (46) | 317 / 164 | 1220 / 1760 / 3080 > 1000 / 1050 / 1050 | 7.4 |

| 2387-2487 MHz | time-only | 1969 | 194 (0) | 0 / 194 | 1560 / 1810 / 2640 > 1000 / 1050 / 1050 | 4.9 |

| 3700-3900 MHz | whole band | 249 | 15 (15) | 0 / 36 | 149000 / 163000 / 200000 > 40200 / 59900 / 99000 | 0.1 |

| 3700-3900 MHz | frequency | 253 | 0 (0) | 0 / 0 | - > - | 0.1 |

| 73-123 MHz | whole band | 621 | 63 (49) | 0 / 221 | 342 / 1320 / 2290 > 180 / 180 / 397 | 0.2 |

| 73-123 MHz | frequency | 641 | 44 (31) | 0 / 187 | 293 / 1860 / 2340 > 180 / 180 / 397 | 0.6 |

| 73-123 MHz | time-only | 641 | 66 (51) | 0 / 229 | 342 / 1290 / 2290 > 180 / 180 / 397 | 0.9 |

| 2404.24-2895.76 MHz | whole band | 2339 | 448 (53) | 195 / 421 | 2400 / 3360 / 88200 > 1000 / 1050 / 63000 | 0.7 |

| 2404.24-2895.76 MHz | frequency | 2370 | 449 (27) | 230 / 358 | 2400 / 3360 / 4800 > 1000 / 1050 / 2020 | 1.4 |

| 2404.24-2895.76 MHz | time-only | 2370 | 366 (0) | 0 / 366 | 2400 / 3360 / 3840 > 1000 / 1050 / 2020 | 1.2 |

| 354.24-845.76 MHz | whole band | 513 | 72 (59) | 1 / 317 | 3550 / 121000 / 320000 > 8.1 / 5510 / 9000 | 0.2 |

| 354.24-845.76 MHz | frequency | 517 | 65 (44) | 0 / 246 | 3070 / 102000 / 322000 > 8.1 / 5510 / 9000 | 1.7 |

| 354.24-845.76 MHz | time-only | 517 | 65 (53) | 0 / 257 | 3070 / 102000 / 322000 > 8.1 / 5510 / 9000 | 0.5 |


(Widths: 10th / 50th / 90th percentile. Whole band / frequency / time-only over all: 1,065 of 10,507 / 1,021 of 13,059 / 981 of 12,806 boxes, 1,780 / 1,549 / 1,401 children.)

- Against file mode's children in the same detected box: carrier, station and channel centres equal within 0.3 kHz (LTE, FM: 0), widths equal.
- A box two hop channels explain equally gets one child over both, with both names: one of them sent the packet, and which is not known.
- Few boxes of the frequency mode are tightened on cellular looks: the width of an NR carrier is not stated there. In a band put together from cut-outs it came out as 6.7 MHz for a carrier of 14.6.
- Time-only mode has no times of its detections, so none of its children has a time of its own. On the 2387-2487 MHz look 295 of 420 children in whole-band mode and 317 of 481 in frequency mode have one.
- **Time:** 0.1 to 7.4 ms a detector frame that had boxes, median 1.2 ms, and once 21 ms (1.6 when that replay was repeated; another one then took 16.5 instead of 1.4: the load of the machine is not ruled out, nor shown); on a machine shared with two other agents, not under the quiet slot. A frame lasts 21 to 31 ms and its work 200 to 350 ms at full budget. The time is counted in `LiveClassifier.tight_s` and **not charged to the budget**: most of it falls when labels are read, outside `work`.

## 7. `--split-wide` and `subchannels.py`: kept

It answers another question. It cuts a wide box where its spectrum has valleys and asks the stages about each piece, so it finds; tightening draws what was found. In file mode its results go into the pool, and tightening then draws from them like from any other.

| look, `--split-wide` | split children: confirmed / best guess / open | tight children without > with it | detected boxes whose label it changes |
|---|---|---|---|
| 2387-2487 MHz | 42 / 0 / 46 | 2,894 > 3,076 | 102 |
| 899.6-930.4 MHz | 2 / 0 / 13 | 26 > 26 | 5 |
| 850-900 MHz | 10 / 93 / 1 | 123 > 125 | 19 |

On the busy 2.4 GHz look it finds hop channels of Bluetooth that no box pointed to, and 182 more packets are drawn. On the others it adds little.

In the live loop it works on boxes nothing explains, which tightening never touches. Nothing in it was changed.

## 8. Suites

| suite | device engine (CuPy) | NumPy | `main` before (device / NumPy) |
|---|---|---|---|
| fast | 3,475 passed (a) | 3,048 passed, 426 skipped (b) | 3,403 / 2,977 passed, 426 skipped |
| live files | 317 passed (a) | 272 passed, 45 skipped (c) | 317 / 272 passed, 45 skipped |
| bridge, annotations, `test_tighten.py` | 174 passed (c) | 157 passed, 17 skipped (a); with the live name and label tests 172 and 17 (c) | 102 / 85 passed, 17 skipped (without `test_tighten.py`) |
| nine recorded captures and four derived looks | 13 passed (c) | 13 passed (a) | 13 / 13 |
| synthetic set | 1 passed (c) | not run | 1 |
| complete negative sets and verifier bounds | 4,336 passed, 1 skipped (c) | not run | 4,336 passed, 1 skipped |

Commits: (a) `711e8ce`, (b) `8cf3083`, (c) `fc36132`, the last one that touches code. Between them only `live_tight.py` and `test_tighten.py` changed, so the file-mode results hold for the last one. The fast suite was not repeated on it.

`tests/test_tighten.py` (new, 72 tests): every id's declaration against the table and against its transmitter's clean frames; the rule on places alone; the scenes; remainders unnamed; a child never above its emission; packets that confirm only together; the output read back as an input; `--no-tighten`; the live children and the follower's sidecars, and equal labels with the feature off.

`--no-tighten` against `main` `fecb00f`: seven annotated files of synthetic captures (1.2 MB; Bluetooth, LTE, NXDN, Wi-Fi, FM, Z-Wave), equal byte for byte once commit and date are blanked.

**Time.** File mode: 17.9 s of 1,209 s on the 27 looks (1.5 %), at most 2.4 s a look (a frame of the detector is transformed once to see what is left).

## 9. What got worse, and what is not finished

- **More annotations, most of them small.** 35,565 boxes become 44,849. Whoever trains on boxes of a fixed kind has to filter by `nacw:source`.
- **A box can lose its name on what is left.** A box that said `WiFi_2.4GHz` over a decoded and an undecoded PPDU is now one hard box and one open strip. What was only a guess about the rest is gone from the output (not from `lut_boxes.csv`).
- **Boxes that packets confirm only together keep their size** when the packets span them; the other emissions in them stay contents (453 boxes that something fits; not counted apart).
- **Stated widths are the standard's, not each transmitter's.** An FM station of 90 kHz is drawn 180 kHz wide.
- **Eight waveforms state no time** and two of 55 no band: section 3. Most could with more work: the decoded blocks lie inside a keyed carrier whose edges their front ends do not measure.
- **BR/EDR packets are placed by their energy burst**, not by the payload length: two packets closer than the burst detector resolves would be one box. Slots keep them 0.2 ms apart.
- **Strips of one or two cells beside children are dropped unasked** (30,833).
- 40 MHz PPDUs at 2.4 GHz and 320 MHz ones state no band. No PPDU wider than 20 MHz was met on the looks, so that placement is proved by its raster arithmetic only.
- `--in-place` writes the detector's boxes.
- The C++ side does not carry `children` ([`docs/ARGUS_BRIDGE.md`](../../ARGUS_BRIDGE.md) says what it needs).
- **Wave 3H's new ids** need an `extent` line; `tests/test_tighten.py` fails for an id without one. An id without a declaration is drawn with nothing: its boxes stay as they are.
- **Verified level:** the longer tail against the truth is a reason to leave the default at confirmed.
- The live labels were compared with `main` on these commits: 2387-2487, 2404-2896 and 850-900 MHz (c), the other six looks (a) or a little before. The replays of those six were repeated on (c) for their children only: every count and width of the 16 replays came out equal. No radio was used.

## 10. Files

- New: `nacw/core/extent.py`, `nacw/pipeline/tighten.py`, `nacw/pipeline/live_tight.py`, `tools/plot_tight.py`, `tests/test_tighten.py`.
- One line in each of the 55 verifiers; `Event.emission` (`core/types.py`); the places of section 3 (`core/dsp/fsk_packets.py`, `core/ble/adv_phy.py`, `core/wifi/ofdm_verify.py`, `core/fhss_beacon.py`, the verifiers of LE data, LoRa, Z-Wave, Wi-SUN, Gridstream and the beacon).
- `boxes.py`: the second half of `_one_box` is `_judge`, same code. `cascade.py`: the recording is kept for the step. `cli.py`: two options, `lut_tight.csv`. `sigmf_io.py`, `annotation.py`, `annotation_schema.json`: schema 1.2.0; a file without tight boxes still says 1.1.0.
- `live_basis.py`, `live_names.py`, `scheduler.py`, `loop.py`, `follow.py`: hooks and the field.
- `tests/test_annotations.py` runs with `--no-tighten`: it is about the labels of the detector's boxes.
- `emitters.py` was not touched.

No bound, threshold or gate of a verifier or demodulator was changed.

## 11. Reviewer's runs

On head `3106819`, 2026-12-27, with runs of `main` `fecb00f` of my own as the reference. Every count below equals the one this report gives.

**Suites.**

| suite | device engine | NumPy |
|---|---|---|
| fast | 3,475 passed | 3,049 passed, 426 skipped |
| live list | 317 passed | 272 passed, 45 skipped |
| plug-in, annotations, tight boxes | 174 passed | 157 passed, 17 skipped |
| recorded captures and derived looks | 13 passed | 13 passed |
| negative sets, verifier bounds | 4,336 passed, 1 skipped | |
| synthetic set (249 captures) | 1 passed | |

**File mode.** The 27 stored looks on the device engine: 35,565 boxes, none changed in any column but seconds. The 17 looks at 12.5 to 200 MSps also on the CPU engine (NumPy, host stages): 22,979 boxes, none changed.

**Tight boxes of those runs** (`lut_tight.csv`, both engines): 2,604 detector boxes replaced or kept as parents, 9,713 tight boxes (7,722 confirmed), 1,680 remainders, 495 parents; per look the table of section 5. A check of my own over every row found no fault: a remainder is unnamed and lies in its box and on none of its box's tight boxes; a parent is open, lists its children and has not moved; a tight box is verified or confirmed with the label form of its level and overlaps its box; an axis that is not stated has not moved; a replaced box has a confirmed emission; a box that stays has not moved.

**The switch.** `--no-tighten` on two looks (914-926 MHz, 88-108 MHz, CPU engine) against `main`: `lut_boxes.csv` and `lut_emitters.csv` byte-equal, `lut_regions.csv` equal in every column but `sdw_seconds`, no `lut_tight.csv`.

**Live.** Nine looks replayed through the plug-in in their modes on `main` and on this head: 36,372 boxes and all entries equal (band 10,507, frequency 13,059, time only 12,806); the comparison with file mode and the truth tables are equal line by line. Three looks a second time on this head: equal. White noise, 76 runs: nothing verified.

**The fit, measured another way.** Thirty synthetic captures with every box drawn five times as long and four times as wide, joined and cut at the detector's frames; edges of the bursts taken from the samples, not from the set's boxes. Mode S: tight boxes start 0.6 us after and stop 0.4 us before the measured burst of 121 us (overlap in time 0.99). Wi-SUN: 24 us early and 26 us late on bursts of 2,957 us (0.98). The set's own boxes lie late by a median of 89 us, as section 4 says.

**A limit this found, not of this phase.** With every box four times too wide the look-up proposes no candidate for Bluetooth LE, 802.15.4, Gridstream and UAT, so nothing is decoded and nothing tightened there; Mode S and Wi-SUN still decode because their searches cover the band. Of the six waveforms that verify with the set's own boxes in those captures, two do with the widened ones. A tight box needs something found; finding it in a box that is much too wide is the subject of phase 23E.

**One failure that is not of this phase.** `tests/test_live_order.py::test_a_name_does_not_depend_on_waveforms_found_nowhere[numpy-frequency]` failed once on NumPy on a loaded machine and passed in the full run. Its cause is on `main` as well: a live channel search read the signal of the moment the work was done, not of the moment it was due (found on 2026-12-27, to be merged separately).
