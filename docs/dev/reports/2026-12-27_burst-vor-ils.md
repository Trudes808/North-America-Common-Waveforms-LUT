# VOR and ILS localizer: the VHF navigation aids of 108 to 117.95 MHz

Branch `burst-vor-ils`, from phase 21T (`3106819`). NumPy only (no device run). Two waveform ids, `vor` and `ils_localizer`. **Both stop at VERIFIED by design: neither format carries a check. Both rest on their test
transmitters alone: the two stored recordings that cover the band hold neither.**

## 1. What each one tests

| | `vor` | `ils_localizer` |
|---|---|---|
| signature | a 9960 Hz subcarrier on the carrier's amplitude, itself frequency-modulated at 30 Hz with a deviation ratio of 16 | 90 and 150 Hz on the carrier's amplitude, locked to each other, holding 60 % or more of the modulation between 40 and 250 Hz |
| channels | 160: even tenths of a megahertz below 112 MHz, every 50 kHz from there | 40: odd tenths, 108.10 to 111.95 MHz |
| carrier | two strongest lines within 5 kHz of the channel | two strongest within 9 kHz (a two-frequency localizer has two, 5 to 14 kHz apart) |
| bound | best block of 1/30 s: (1 - r)^(D - 1), D = 50, x about 5,000 templates and frequencies x blocks x lines; or all blocks together (from 0.13 s): gamma tail, x about 200,000 x lines; each doubled | best block of 0.2 s: (1 - r)^b (1 + b r), D about 80, or the like for noise that repeats every 1/30 s (28 dimensions) if that is larger, x 11 frequency scales x blocks x lines |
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

- **The localizer's bound was wrong for noise that repeats every 1/30 s, and is corrected.** Such noise has seven lines below 250 Hz, two of them the pair's: in 16 of 4,000 records it met every condition, and the bound for white noise
  gave 10^-14 or better. The pair's share of the energy on those seven lines, in phase and in quadrature, now gives a second probability, exact for that noise, and the larger of the two counts: 0 of 4,000 verify, at 0.2 s and at 1 s. The change came after the
  recordings had been looked at and rests on synthetic noise only. Cost: none seen (section 3). The VOR has no such gap: noise repeating at 1/15 to 1/120 s, 1,000 records each at 33 ms and 0.3 s, none verified.

## 2. What stage 3 returns

The figures of stage 2, and the station's identification: two to four Morse letters on 1020 Hz, read only when the group stands whole between two silences. It names published infrastructure. A VOR repeats it about every 10 s, a localizer six times a minute or
more, so **a cut of 15 to 16 s holds one for certain, one of 5 to 7 s may, a shorter one does not**. The letters carry no check and add nothing to the level. In 15 s records of random letters (12 each): read in 12 at 25 dB, 9 at 10 dB, 1 at 5 dB; with speech of 30 %
beside it 9, 6 and 1; never a wrong one of 144 with the smoothing used (one wrong with a shorter one).

Never returned: the phase between a VOR's two 30 Hz modulations and the difference of a localizer's two depths (each says where the receiver stands), and speech, which is not demodulated.

## 3. Measured

Verified of 40 transmitter cases, random carrier offset, letters, Doppler or conventional station, one or two carriers, a third with speech (the first form of the localizer's bound, on
transmitters without speech, gave 10, 30, 39 from -2 dB on):

| SNR, dB | -12 | -10 | -8 | -6 | -4 | -2 | 0 | 2 | 4 | 6 and more |
|---|---|---|---|---|---|---|---|---|---|---|
| `vor`, 0.6 s, in 20.9 kHz | 0 | 25 | 40 | 40 | 40 | 40 | 40 | 40 | 40 | 40 |
| `ils_localizer`, 0.8 s, in 8 kHz | 0 | 0 | 0 | 0 | 0 | 7 | 32 | 40 | 40 | 40 |

By length of the look, `vor` (of 20): 21 ms all from 4 dB on; 31 ms all from 2 dB; 0.1 s all from 0 dB; 1 s all from -10 dB.

Time on NumPy, one thread, on a machine under heavy load: 41 ms (`vor`) and 23 ms (`ils_localizer`) of processor time for a second of one channel, in calls of 8 to 32 rows; a call of one row 50 and 25 ms.

Negative sets, NumPy, on the final code: the complete pairs of both ids with every other waveform of the library (each way, 20 dB), with every hard source (10 and 30 dB) and noise over many seeds: 260 passed, nothing verified. `air_band_voice` against
everything else, because it changed: 127 passed (one commit earlier; what followed changed only the localizer's bound, which it does not read). The fast cases of the three ids with their own tests, the tight boxes, rows, round trip and scene: 116 passed, 9 skipped (GPU). Library, registry, own evidence, channels: 162 passed. They hold air-band voice, ACARS,
VDL2, FM broadcast, HD Radio and weather radio against both ids, both ways. An unmodulated carrier, mains hum, a plain tone or a comb at 9960 Hz, half the deviation, 60 Hz deviation, the same tones as frequency modulation, one tone of the pair alone: none
verifies (the ids' own tests).

A synthetic look of 10 MSps with two VORs, two localizers (one 350 kHz from a VOR) and an FM station goes through file mode: each aid is a verified emitter on its own channel, and nothing verifies as another (`tests/test_vor_ils_scene.py`).

### Speech on the carrier

Both transmitters carry a voice-band signal of 300 to 3000 Hz in a third of their cases, half of it synthetic speech, half noise falling 6 dB an octave in syllables with pauses: 30 % deep on a VOR (the catalogue's figure; the clause was not read), 50 % at the peak on a
localizer, with its identification a ninth of that (Annex 10 3.1.3.8.3.2, the most it allows). Test signals only.

| of 60, the same cases without and with speech | | | | | |
|---|---|---|---|---|---|
| `vor`, dB | -12 | -11 | -10 | -9 | -8 |
| without / with | 13 / 13 | 30 / 30 | 51 / 51 | 59 / 59 | 60 / 60 |
| `ils_localizer`, dB | -2 | -1 | 0 | 1 | 2 |
| without / with | 4 / 6 | 28 / 31 | 56 / 55 | 60 / 60 | 60 / 60 |

- **No loss that can be measured** (0 dB for the VOR, under 0.2 dB for the localizer): speech lies between the navigation tones. (The localizer's row was taken before its bound was corrected.)
- Speech alone, 30, 50 and 95 % deep at 30 dB, on a VOR and on a localizer channel: 0 of 60 each verify as either.
- **`air_band_voice` did take them** when it was asked on their channels: 30 of 30 VORs with speech at 30 dB. It now asks, where all else passes, whether a VOR's subcarrier or a localizer's pair is on the carrier (`navaid.aid_on`), and leaves it alone if so: 0 of 60
  at 5, 10, 15 and 30 dB for each aid. Its own transmitter verifies as before: 41, 58 and 60 of 60 at 10, 15 and 20 dB with and without the question.
- In the permanent fast cases: `air_band_voice` on ten seeds of `FAMILY_FAST`, nine of which carry speech and verified before, and one test each in the ids' own files.

### Not built: the pair over a whole second

The localizer's 90 / 150 Hz pair could be fitted once over 1 s in place of blocks of 0.2 s. The form of the bound would stay ((1 - r)^b (1 + b r), D about 400, 51 frequency scales), but it would be a second try beside the block (both doubled), and it gains nothing while r must
reach 0.6: at -4 dB r is about 0.5 whatever the length. A lower r needs another guard against what repeats, as for the VOR. Expected gain: 3 to 4 dB in a look of 1 s, none in a shorter one. Left out, because it changes the conditions.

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
- The recordings were run before speech was added and the localizer's bound corrected. Nothing verified then; the correction can only make a bound worse.
- GBAS bursts (`gbas_vdb`) share the band and have no verifier.
- The live loop looks at 0.1 and 0.5 s for a VOR and 0.25 and 1 s for a localizer; no live window is long enough for the identification.
