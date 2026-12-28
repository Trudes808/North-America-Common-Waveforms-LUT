# Burst package ctcss-dcs: squelch signalling below 300 Hz as a second look of `lmr_analog_nbfm`

2026-12-27, branch `burst-ctcss-dcs` from `3106819`. NumPy only; the device tests and the whole fast suite are owed (section 8).

## 1. What is built, and where it stops

- **A DCS word verifies a keyed FM carrier nobody speaks into as analogue land mobile. A CTCSS tone alone does not** (reviewer's decision, 2026-12-27): it is measured, reported and raises the best guess, and the level stays candidate unless
  speech or DCS verifies. Before this package such a carrier was a candidate and the tone was not looked at. The second look is `nacw/core/dsp/subaudible.py`, below 300 Hz only.
- **How a tone raises the best guess.** The verifier hands over what it measured and did not prove (`measurements["supports"]`). `pipeline/cascade._supported` counts it as one more field of the record that agrees (`ctcss_tone`, weight 1, as the
  deviation) and lifts the confidence by the look-up's own formula. In a tie between two records it is said in the evidence and favours neither.
- **Kinds of `lmr_analog_nbfm`, not ids of their own.** A tone or word is on the same carrier, channel and box as the speech over it. An id of its own would compete with its parent for one box. `verified_by` says `speech` or `dcs`.
- **Verified is the ceiling.** Nothing here can confirm: a DCS word is worth at most 11.8 bits, however often it repeats, and 24 confirm.
- **The number of a DCS code is no longer returned.** Stage 3 used to report it (`dcs_code`, `dcs_same_word`); it now says `dcs` true or false, and `dcs_turn_off`. Polarity cannot be told: each of the 104 listed words, inverted, is another listed
  word. The tone's frequency is returned.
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

## 3. The bounds

### Tone: reported only
The transmission is cut into pieces of 140 ms; a piece agrees when its strongest line of 60 to 262 Hz lies within 2 Hz + 0.5 % of a listed tone and its phase within 0.6 rad of one continuous sine. That gives 10^-5 and less against noise, speech
and drift, summed over all 51 tones. **It says nothing against another steady line: 108 of 300 lines placed at random in 60-260 Hz passed**, and two digital carriers on air have such lines (section 6). The number is used only to decide whether the tone is reported as support.

What would let a tone verify later, each to be measured first:
- a tone together with its **reverse burst** (a phase step of 120 or 180 degrees in the last 0.15 to 0.2 s of the transmission): a machine's line does not turn its phase just before the carrier drops;
- a tone together with **keying that follows speech**: the same tone in several transmissions on one channel, at least one of them verified by speech, and gone when the carrier is;
- the same tone on both channels of a **repeater pair** at the same time.

### DCS: verifies, and why
| Term | Against noise, speech, drift, data that does not repeat | Against a sender that repeats itself |
|---|---|---|
| Fixed bits (3) and Golay check (11) | 14 bits | 14 bits |
| 23 places in the word | -4.5 bits | -4.5 bits |
| 104 listed codes of 512 | +2.3 bits | +2.3 bits |
| **One word, together** | **11.8 bits (10^-3.5)** | **11.8 bits (10^-3.5)** |
| Polarity | 0: the list is closed under inversion | 0 |
| Repeats | half a bit for each bit read | **0** |
| Timings and rates tried (30 to 70) | -5 to -6 bits | 0: the fit picks one, one word is read |
| Repeats after 171.1 ms (rate and length lock) | not counted | measured, below |
| Three ways to verify | -1.6 bits | -1.6 bits |

Measured on 30,000 senders of each kind, on the sub-audible signal, at 1.0 s and at 0.6 s:

| Sender | Fits after 171.1 ms | Taken for DCS | Lock x word |
|---|---|---|---|
| Random NRZ, 50 to 300 bit/s | 0 / 0 | 0 / 0 | - |
| Random NRZ at 134.4 bit/s | 0 / 0 | 0 / 0 | - |
| Square wave, 5 to 260 Hz, any duty | 0.005 / 0.008 | 0 / 0 | 0: none of the 4,554 sign patterns of a wave that fits is a listed word |
| Repeated frame of 4 to 64 bits, 50 to 300 bit/s | 0.003 / 0.004 | 0 / 0 | 10^-6.1 / 10^-5.9 |
| Repeated frame of 23 bits, 50 to 300 bit/s | 0.009 / 0.012 | 0 / 1 | 10^-5.6 / 10^-5.5 |
| Repeated frame of 4 to 64 bits at 134.4 bit/s | 0.015 / 0.015 | 1 / 1 | 10^-5.4 / 10^-5.4 |
| **Repeated frame of 23 bits at 134.4 bit/s** | 1 / 1 | 8 / 8 | **10^-3.5: above 10^-4** |

**Decision: DCS verifies.** The word alone would not (10^-3.5, 10^-3.1 with the three ways). With the lock it is 10^-4.9 for a sender that already runs at 134.4 bit/s, which is the worst row that is not DCS's own format. Any sender with less than 12 % chance
of repeating after 171.1 ms stays under 10^-4; measured were 0.3 to 1.5 %.

The verifier's number is therefore floored at **10^-4.8** (it was 10^-8), more repeats do not lower it, and several keyings of one word count as one. On a channel with seven or more separate transmissions in one look it no longer reaches 10^-4.

**What fails it:** the last row, a sender of 23-bit frames at 134.4 bit/s with an arbitrary word. That is the squelch format with a code nobody lists; no other sender of it is known to me. The lock figures also depend on the rates and
lengths I chose for the senders. If that row is to count, `DCS_VERIFIES = False` in the verifier makes DCS reported only, as the tone is.

**Conditions, not in the number:** near-constant envelope and 200 to 1,100 Hz of deviation. **Words that prove nothing:** all zeros, all ones, and code 000 with a valid check and fixed bits do not verify (tested).

## 4. How long each needs

| | Keyed carrier needed | Stored looks of 20 to 30 ms | Live path (windows 0.75 and 1.0 s) |
|---|---|---|---|
| Speech | 0.5 s | not tried | as before |
| CTCSS (reported) | 0.74 s (5 pieces) | 2 to 7 cycles: not tried, says so | both windows, if keyed throughout |
| DCS | 0.58 s (3 words of 171 ms) | under a fifth of a word: not tried | both windows |

`min_duration_s` stays 0.5 s (speech). Between 0.5 s and the need, the evidence names the tone or word and says it is not enough.

## 5. Measurements on the test transmitter (NumPy)

SNR is in 12.5 kHz, carrier on. 60 transmissions of 1.0 s per point; 179.9 Hz left out.

| Share at which the tone is reported, the code verified | 4 dB | 4.5 dB | 5 dB | 6 dB | 8 dB |
|---|---|---|---|---|---|
| CTCSS, 600 Hz deviation | 0.03 | 0.93 | 1.00 | 1.00 | 1.00 |
| DCS, 600 Hz | 0.13 | 0.98 | 1.00 | 1.00 | 1.00 |
| CTCSS, 300 Hz | 0.00 | 0.05 | 0.50 | 1.00 | 1.00 |
| DCS, 300 Hz | 0.00 | 0.00 | 0.03 | 1.00 | 1.00 |

Time: 16 ms per second of one channel for the verifier, of which 1.7 ms is the second look, on a machine shared with about a dozen other jobs.

False verifications by tone or code: 0 of 500 each for a bare carrier, speech with its fundamental left in, drift, hum of several mains lines, one mains line, and slow random NRZ (4.5 to 30 dB).
Neighbours' own frames, 100 seconds each of `p25_phase1`, `p25_phase1_lsm`, `dmr`, `nxdn`, `ysf_c4fm`, `dstar`, `pocsag`, `flex`, `aprs_ax25_1200` and `mdc1200`: 0 verified by tone or code. Their frame-rate lines sit at one place up to 14 times
more often than chance (DMR read as a tone in 31 of 100), above the factor 4 the tone's number charges. These two paragraphs were measured before a tone was barred from verifying and before the floor of section 3; both changes only take verifications away.
File mode on two synthetic looks of 10 MSps, channels 0.9 to 3.2 MHz off the centre: the code carrier is verified, the one with a tone and the bare one are candidates, at 462 MHz and at 145-147 MHz. At 146.94 MHz the tone is among the verified fields of the best guess (confidence 0.90).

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
- To look for: a tone or a code on 0.75 s and more, and the same transmission verified by `speech` a second later. That agreement between two independent tests is the proof this package lacks, and the ground on which a tone could verify.

## 8. Owed

- Device tests: `NACW_TEST_GPU=1 python -m pytest tests/test_wf_lmr_subaudible.py -m gpu`, `... tests/test_stage_rows.py tests/test_stages_gpu.py -k lmr_analog_nbfm`, `... tests/test_negative_sets.py -k lmr_analog_nbfm`.
- The whole fast suite; `tests/test_lut_synthetic.py` with the synthetic set: rows of `amateur_2m` and `amateur_70cm` will list `lmr_analog_nbfm` among what was tried (the record lines above), and must be re-pinned. No other pin is expected to move.
- The live-loop lists and replays.
- Not built: the CTCSS reverse burst (section 3).
- `tests/dsp/test_make_refs.py::test_make_refs_regenerates_the_frozen_references` (slow) fails here and **on `3106819` too**, with fingerprints that differ in six reference files. It is not this package's; the cause was not looked for.
