# Burst package ctcss-dcs: squelch signalling below 300 Hz as a second look of `lmr_analog_nbfm`

2026-12-27, branch `burst-ctcss-dcs` from `3106819`. NumPy only; the device tests and the whole fast suite are owed (section 8).

## 1. What is built, and where it stops

- **A keyed FM carrier nobody speaks into is now verified as analogue land mobile by its CTCSS tone or its DCS word.** Before, `lmr_analog_nbfm` needed speech (voiced frames at a pitch that moves); a repeater between
  two speakers or a pressed key stayed a candidate. Where the speech test fails, `nacw/core/dsp/subaudible.py` looks below 300 Hz.
- **Kinds of `lmr_analog_nbfm`, not ids of their own.** A tone or word is on the same carrier, channel and box as the speech over it. An id of its own would compete with its parent for one box, and would have to verify
  on every voice transmission. The `rides_on` form (`ble_beacons_trackers`) fits a format inside a packet that has a check of its own; there is none here. The result says which way it verified:
  `verified_by` = `speech`, `ctcss` or `dcs`.
- **Verified is the ceiling for both.** A listed tone is worth 1.3 bits against another steady line. A DCS word is worth 7 to 9 bits net, however often it repeats (library's line for confirmed: 24).
- **The number of a DCS code is no longer returned.** Stage 3 used to report it (`dcs_code`, `dcs_same_word`); it now says `dcs` true or false, and `dcs_turn_off`. Polarity is not reported because it cannot be told: each of
  the 104 listed words, inverted, is another listed word. The tone's frequency is returned.
- `amateur_2m` and `amateur_70cm` did not name `lmr_analog_nbfm`, so an amateur repeater could never reach it. They do now.

## 2. Sources

| Constant | Source |
|---|---|
| 39 tones; +-0.75 % | ETSI TS 103 236 V1.1.1, table 1; 6.1.3 |
| 12 more tones (51 in all, all counted) | catalogue record `ctcss` |
| Word: 9 code bits, fixed 100, 11 check bits (Golay 23,12), 134.4 bit/s, a 1 is a positive shift | ETSI TS 103 236, 4.2.1 to 4.2.3, table 2: all 83 printed words equal the generator's |
| Deviation 300-500 Hz (12.5 kHz), 400-800 Hz (25 kHz) | ETSI TS 103 236, table 3 |
| Bit rate +-0.4 bit/s, turn-off code 0.2 s at 134.4 Hz, 500 Hz to 1 kHz of deviation in amateur sets, hum opening 118.8 and 179.9 Hz | repeater-builder.com, `tech-info/ctcss/ctcss-overview.html`, which describes TIA-603 |

TIA-603 itself was not opened (it is sold). ETSI allows the DCS bit rate +-2 %; the search covers +-0.3 % (TIA-603's figure).

## 3. The bound

**Tone.** The transmission is cut into pieces of 140 ms. A piece agrees when its strongest line of 60 to 262 Hz lies within 2 Hz + 0.5 % of the tone and its phase within 0.6 rad of one continuous sine. By chance a
piece does so with q = 4 x (2 (2 + 0.005 f) / 202) x (0.6 / pi); the 4 covers the uneven spectrum of discriminator noise (3.6 was the largest measured, at 250 Hz). The bound is the binomial tail of k of M pieces,
summed over all 51 tones, times 4 / (0.6 / pi)^2 for the fitted phase and frequency, times 3 ways to verify. Floor 10^-5.

**Code.** n bits against the repeated word with e errors: log10(2,392 words x timings and rates tried) + log10 of the ways to place e/2 errors - (n/2) log10 2, times 3. Two neighbouring bits count as one. Floor 10^-8. The repeats
bound what does *not* repeat (noise, speech, drift); against another repeated word only the 7 to 9 bits hold.

**Conditions, not in the number:** near-constant envelope, 200 to 1,100 Hz of deviation, no multiple of 60 Hz within 0.4 Hz (179.9 Hz never verifies alone), one line with 70 % of the sub-audible power, and a voice band that is either quiet
or partly voiced (a data carrier is neither).

**What the bound does not cover.** Another steady line within 0.5 % of a listed tone is a tone to it: 108 of 300 lines placed at random in 60-260 Hz verified (38 % of the band is that near a tone). The stated 10^-5 is therefore true against noise, speech,
drift, hum and data, and not against a machine that modulates a land-mobile carrier with its own line at 200 Hz of deviation or more. The reviewer can take the stricter line with one constant,
`TONE_VERIFIES = False` in the verifier: the tone is then only reported and DCS still verifies.

**Words that prove nothing:** all zeros, all ones, and code 000 with a valid check and fixed bits do not verify (tested).

## 4. How long each needs

| | Keyed carrier needed | Stored looks of 20 to 30 ms | Live path (windows 0.75 and 1.0 s) |
|---|---|---|---|
| Speech | 0.5 s | not tried | as before |
| CTCSS | 0.74 s (5 pieces) | 2 to 7 cycles: not tried, says so | both windows, if keyed throughout |
| DCS | 0.58 s (3 words of 171 ms) | under a fifth of a word: not tried | both windows |

`min_duration_s` stays 0.5 s (speech). Between 0.5 s and the need, the evidence names the tone or word and says it is not enough.

## 5. Measurements on the test transmitter (NumPy)

SNR is in 12.5 kHz, carrier on. 60 transmissions of 1.0 s per point; 179.9 Hz left out.

| Share verified at | 4 dB | 4.5 dB | 5 dB | 6 dB | 8 dB |
|---|---|---|---|---|---|
| CTCSS, 600 Hz deviation | 0.03 | 0.93 | 1.00 | 1.00 | 1.00 |
| DCS, 600 Hz | 0.13 | 0.98 | 1.00 | 1.00 | 1.00 |
| CTCSS, 300 Hz | 0.00 | 0.05 | 0.50 | 1.00 | 1.00 |
| DCS, 300 Hz | 0.00 | 0.00 | 0.03 | 1.00 | 1.00 |

Time: 16 ms per second of one channel for the verifier, of which 1.7 ms is the second look, on a machine shared with about a dozen other jobs.

False verifications by tone or code: 0 of 500 each for a bare carrier, speech with its fundamental left in, drift, hum of several mains lines, one mains line, and slow random NRZ (4.5 to 30 dB).
Neighbours' own frames, 100 seconds each of `p25_phase1`, `p25_phase1_lsm`, `dmr`, `nxdn`, `ysf_c4fm`, `dstar`, `pocsag`, `flex`, `aprs_ax25_1200` and `mdc1200`: 0 verified by tone or code. Their frame-rate lines sit at one place up to 14 times
more often than chance (DMR read as a tone in 31 of 100), above the factor 4 the bound charges; against them the conditions hold, not the number.
File mode on two synthetic looks of 10 MSps, channels 0.9 to 3.2 MHz off the centre: tone and code carriers verified, the bare carrier a candidate, at 462 MHz and at 145-147 MHz.

**An old fault found on the way:** the speech test took mains hum for speech in 6 of 300 cases (two hum lines read as "two pitches", 10^-8). Two pitches now count only where the power below 262 Hz is no more than twice that of
300-1,200 Hz: 0 of 500 since, and the share of speech verified did not change (275 and 278 of 300 before and after).

## 6. Stored recordings

Seven stored looks of 1 s (144-148, 440-450, 447.5-472.5, 149.5-174.5, 160-165, 928-933 and 847.5-872.5 MHz) in file mode, before (`3106819`) and after: 1,530 boxes, none changed. **No analogue transmission with a tone or code was found on air, so nothing here is proven on air.**

What they did give is the hardest negative. Two digital carriers at 451.5 and 452.3 MHz have lines at 200.0 and 233.3 Hz (12 and 14 times 1 / 60 ms, the TDMA frame), 360 to 400 Hz strong, within 0.3 % of the listed 199.5 and
233.6 Hz, and steady in every piece. The first form (one line with 50 % of the power) would have verified the first had it been keyed longer; the other held 41 %. The line was raised to 70 % and the condition on the voice band added **after seeing them**.
Control not used for the change: the P25 carriers of 851-869 MHz (45 occupied channels), none verified by a tone. A synthetic TDMA comb with the same lines is now a test.

## 7. What recorded data would prove it, and how to capture it (receive only)

- FRS / GMRS and business UHF: centre 455 MHz at 50 MSps (430-480 MHz; the channels lie 7 to 12 MHz off centre). MURS and business VHF: centre 140 MHz at 50 MSps. Amateur 2 m is in the same look.
- Recordings of 5 s or more, repeated through a working day; whatever is on air by itself. An event venue, a campus in term or a building site is likeliest.
- To look for: `verified_by` of `ctcss` or `dcs` on 0.75 s and more, and the same transmission `speech` a second later. That agreement between two independent tests is the proof this package lacks.

## 8. Owed

- Device tests: `NACW_TEST_GPU=1 python -m pytest tests/test_wf_lmr_subaudible.py -m gpu`, `... tests/test_stage_rows.py tests/test_stages_gpu.py -k lmr_analog_nbfm`, `... tests/test_negative_sets.py -k lmr_analog_nbfm`.
- The whole fast suite; `tests/test_lut_synthetic.py` with the synthetic set: rows of `amateur_2m` and `amateur_70cm` will list `lmr_analog_nbfm` among what was tried (the record lines above), and must be re-pinned. No other pin is expected to move.
- The live-loop lists and replays.
- Not built: the CTCSS reverse burst (a phase step of 120 or 180 degrees in the last 0.15 to 0.2 s).
