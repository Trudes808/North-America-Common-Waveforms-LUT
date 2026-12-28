# VOR and ILS localizer: the VHF navigation aids of 108 to 117.95 MHz

Branch `burst-vor-ils`, from phase 21T (`3106819`). NumPy only (no device run). Two waveform ids, `vor` and `ils_localizer`. **Both stop at VERIFIED by design: neither format carries a check. Both rest on their test
transmitters alone: the two stored recordings that cover the band hold neither.**

## 1. What each one tests

| | `vor` | `ils_localizer` |
|---|---|---|
| signature | a 9960 Hz subcarrier on the carrier's amplitude, itself frequency-modulated at 30 Hz with a deviation ratio of 16 | 90 and 150 Hz on the carrier's amplitude, locked to each other, holding 60 % or more of the modulation between 40 and 250 Hz |
| channels | 160: even tenths of a megahertz below 112 MHz, every 50 kHz from there | 40: odd tenths, 108.10 to 111.95 MHz |
| carrier | two strongest lines within 5 kHz of the channel | two strongest within 9 kHz (a two-frequency localizer has two, 5 to 14 kHz apart) |
| bound | best block of 1/30 s: (1 - r)^(D - 1), D = 50, x about 5,000 templates and frequencies x blocks x lines; or all blocks together (from 0.13 s): gamma tail, x about 200,000 x lines; each doubled | best block of 0.2 s: (1 - r)^b (1 + b r), D about 80, x 11 frequency scales x blocks x lines |
| conditions | side bands in phase, 8 to 60 % deep, held in half of the blocks | side bands in phase, each tone 5 % or more and deeper than any other line, 15 to 80 % together, held in half of the blocks |
| least look | **20 ms** | **0.2 s** |
| extent | 20.9 kHz (20K9A9W), the box's own time | the carriers found +- 1.02 kHz (2K04A2A), the box's own time |

- r is the share of the energy that the best template explains. For white noise its distribution is exact; the channels are counted by the caller as for every emitter (`channels_tried`).
- **A stored look of 20 to 30 ms can verify a VOR** (0.6 of a period of the 30 Hz is enough to tell the swung subcarrier from a tone), at 10 dB or so more signal than a second needs. It **cannot verify a localizer**: 90, 120 and
  150 Hz are not told apart in it. The localizer stays with stage 1's candidate there. The 30 Hz amplitude modulation of a VOR is reported from 67 ms on.
- Blocks are multiplied only where they are independent. Noise that repeats at a period which fits 30 Hz brings its chance match back in every block (10^-37 without the guard). What the template leaves must not repeat from block to
  block (correlation below 0.15; noise 0.02 to 0.11, such repetition 0.85 to 0.95). 150 mixtures of repeating and fresh noise: none verified.
- **The second form of the VOR bound (all blocks together) was added after the first form had been run on the recordings**, which showed weak lines and no VOR. It changed no result there: 0 verified before and after. Its control is noise: of 2,400
  records of 0.6 s, 14 came to 10^-1 or lower, one to 10^-2, none to 10^-3.

## 2. What stage 3 returns

The figures of stage 2, and the station's identification: two to four Morse letters on 1020 Hz, read only when the group stands whole between two silences. It names published infrastructure. A VOR repeats it about every 10 s, a localizer six times a minute or
more, so **a cut of 15 to 16 s holds one for certain, one of 5 to 7 s may, a shorter one does not**. The letters carry no check and add nothing to the level. In 15 s records of random letters (12 each): read in 12 at 25 dB, 9 at 10 dB, 1 at 5 dB; with speech of 30 %
beside it 9, 6 and 1; never a wrong one of 144 with the smoothing used (one wrong with a shorter one).

Never returned: the phase between a VOR's two 30 Hz modulations and the difference of a localizer's two depths (each says where the receiver stands), and speech, which is not demodulated.

## 3. Measured

Verified of 40 transmitter cases, random carrier offset, letters, Doppler or conventional station, one or two carriers:

| SNR, dB | -12 | -10 | -8 | -6 | -4 | -2 | 0 | 2 | 4 | 6 and more |
|---|---|---|---|---|---|---|---|---|---|---|
| `vor`, 0.6 s, in 20.9 kHz | 1 | 24 | 40 | 40 | 40 | 40 | 40 | 40 | 40 | 40 |
| `ils_localizer`, 0.8 s, in 8 kHz | 0 | 0 | 0 | 0 | 0 | 10 | 30 | 39 | 40 | 40 |

By length of the look, `vor` (of 20): 21 ms all from 4 dB on; 31 ms all from 2 dB; 0.1 s all from 0 dB; 1 s all from -10 dB.

Time on NumPy, one thread, on a machine under heavy load: 41 ms (`vor`) and 23 ms (`ils_localizer`) of processor time for a second of one channel, in calls of 8 to 32 rows; a call of one row 50 and 25 ms.

Negative sets, NumPy: the complete pairs of both ids with every other waveform of the library (each way, 20 dB) and with every hard source (10 and 30 dB), and noise over many seeds: 260 passed, nothing verified (run on the tree before the last change
of the VOR's arithmetic from single to double precision). The fast cases, repeated for both ids: 44 passed, before the same change. They hold air-band voice, ACARS, VDL2, FM broadcast, HD Radio and weather radio against both ids, both ways. An unmodulated
carrier, mains hum, a plain tone or a comb at 9960 Hz, half the deviation, 60 Hz deviation, the same tones as frequency modulation, one tone of the pair alone: none verifies (the ids' own tests).

A synthetic look of 10 MSps with two VORs, two localizers (one 350 kHz from a VOR) and an FM station goes through file mode: each aid is a verified emitter on its own channel, and nothing verifies as another (`tests/test_vor_ils_scene.py`).

## 4. Recorded data

**Nothing of 108 to 118 MHz is in the two stored looks.** Both N320 looks at 50 MSps, `OTA/n320_fm_broadcast_69-119MHz_wide_c94M_r50M_g40_ch1` (0.5 s) and `sweep/n320_fm_broadcast_73-123MHz_c98M_r50M_g40_ch1` (1.0 s; both longer than the 31 ms first
assumed, so that localizers could be tested too), whole in file mode: 26 and 13 boxes lie in 108.05 to 117.975 MHz, all "signal, detected"; no emitter, no `vor`, no `ils_localizer` anywhere among 1,715 and 641 boxes.

Then the band alone, cut out, the first 0.5 s of each, all 200 channels asked whether a box lies there or not: 0 verified. 6 and 3 VOR channels and 0 and 4 localizer channels hold a line 20 dB or more over the noise in its transform's bin (about 2 Hz). The strongest carry
no 30 Hz (3 to 7 % where a VOR has 30 %) and no 90 / 150 Hz pair (7 to 21 % of the low modulation), and several lie 1 to 5 kHz off a channel: lines of the receiver or its surroundings. At the levels of these lines a VOR's 30 Hz would have shown for
those above 25 dB; below that nothing can be said.

## 5. Sources

- ILS: ICAO Annex 10 Vol I 3.1.3 (an edition with the amendment of 1999, public copy): 3.1.3.2.1 carriers, 3.1.3.5.1 to 3.1.3.5.3.6.1 tones, tolerances, lock and depths, 3.1.3.9 identification. 14 CFR 171.47 makes it US rule.
- VOR: 14 CFR 171.7 (Annex 10 Vol I 3.3, **whose text was not found publicly and not read**); ITU-R SM.1009-1 and SM.1140 (30 and 9960 Hz); an FAA report of 1978 (DTIC ADA087311, read as search extracts: 480 Hz, index 16, 30 %). The tolerances of 3.3.5 are therefore not cited: the
  verifier allows 9960 Hz +- 110, a ratio of 15 to 17 and 30 Hz +- 1 %, which are choices of this package.
- Channels: AIM 1-1-3, 1-1-9 and its table. Designators: FAA Order 6050.32B, appendix 6.

## 6. What would prove it: a receive-only capture

Within 50 km of an airport, any antenna for 100 to 140 MHz, vertical or (better) horizontal: the aids are horizontally polarised.
1. 50 MSps centred at 125 MHz (100 to 150 MHz: off the centre of every aid), 1 s, three gains. FM broadcasting below 108 MHz is the limit: with a filter that stops it, 10 dB more gain.
2. The same at 131 MHz, so that a spur moves against the aids.
3. One of 20 s at the lowest rate the radio allows that keeps 108 to 118 MHz whole, for the identifications.
Expect: VORs within line of sight, one localizer for each runway end in use.

## 7. Limits and what is owed

- **No device run.** The code uses the library's backend throughout; the agreement of NumPy and CuPy is owed, as are the whole fast suite, the end-to-end and live lists and the synthetic set.
- The stage-1 record `vor_ils_nav` asks for a width of 6 kHz or more. A localizer measured at a fine resolution is under 3 kHz wide and would not match on width. The field was left alone (a matched field; the pins rest on it); the emitter search does not depend on it.
- A localizer received so far off its course that one tone is under 5 % is missed. An avionics test set or a VOR test facility verifies as a VOR: it is the same signal.
- A VOR with speech is amplitude-modulated speech as well. `air_band_voice` is asked from 118 MHz on only, so the two never compete; a VOR with speech is not in the negative sets.
- GBAS bursts (`gbas_vdb`) share the band and have no verifier.
- The live loop looks at 0.1 and 0.5 s for a VOR and 0.25 and 1 s for a localizer; no live window is long enough for the identification.
