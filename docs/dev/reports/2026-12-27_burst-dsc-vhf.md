# Digital selective calling on marine VHF channel 70

Branch `burst-dsc-vhf`, from `3106819`. Not pushed. 2026-12-27. NumPy only: the GPU was down, the device tests are owed (section 7).

**`vhf_dsc_ch70` is built through both stages: one whole call confirms.** Everything said of it rests on its own test transmitter. The one stored look below 100 MSps that covers 156.525 MHz holds no
transmission on the channel, so nothing is proven on air.

| | on the test transmitter |
|---|---|
| highest level by design | confirmed |
| verified | 100 of 100 calls down to 4 dB, 72 of 100 at 3 dB |
| confirmed | 100 of 100 down to 7 dB, 96 at 6 dB, 99 at 5 dB, 84 at 4 dB, 12 at 3 dB |
| least signal to verify | 55 ms, all of it inside the phasing sequence |
| least signal to confirm | the whole call, 0.45 to 0.53 s |
| time on NumPy, for 1 s of one channel | 19 ms with a call in it, 4 ms of noise |

SNR is the carrier over the noise in 16 kHz while it is on. 100 calls a step, kinds and content drawn at random, carrier up to 1.5 kHz off.

## 1. What it tests and reads

**Stage 2** looks for the phasing sequence: the character 125 in six places and the characters 111, 110 ... 104 in eight, ten bits each, in tones of 1300 Hz (a one) and 2100 Hz (a zero) at 1200 bit/s.
The dot pattern before it is counted and reported, not charged: any tone pair keyed at the bit rate makes one.

**Stage 3** reads the characters behind it, adds the two copies of each before anything is looked at, and tries every check once. It returns the number of calls, the kind of each (distress, all ships, group,
individual) and its length in characters. The rest of a call (who, where, when, which channel) is summed for the error-check character and never leaves the function. Only the two tones' energies
are taken from the audio.

**The second reading of the bits.** The two tones are 800 Hz apart at 1200 bit/s and overlap by 0.41, so one bit alone is a weak decision. Behind a phasing sequence the bits are read again, each over the five
around it with the phase running on (`nacw/core/dsp/tone_sequence.py`). At 6 dB the first form confirmed 7 of 40 calls; at the same 6 dB this one, with the fix of the next line, 38 of 40.
Before that, one call in forty was lost at 20 dB because a carrier's end is known to 5 ms only: the bits there are now left out.

## 2. The bound

- **Per place**: V(n, e) / 2^n over n judged bits: the eight RX characters (80 bits) and the DX character **once** (10 bits, its mean number of errors rounded up). The same character six times is one character. Counted
  six times, anything that repeats every 20 bits (16.7 ms, one period of 60 Hz) could match 60 bits by one chance.
- **Search**: every bit place of ten bit phases, the places where only a part of the sequence lies in the stretch as well: 7,900 places for a call. One polarity: the standard fixes which tone is the one, and
  an inverted spectrum changes neither tone. The carrier is measured, not searched.
- **Several calls**: the bound is that of the best one. The sequence is the same in every call, so a second one is no second chance.
- **Size**: a clean call 10^-23. A place needs 10^-12 to be kept (14 of 90 bits wrong at most), so with 10^4 places a call that is kept is at 10^-8 or better.
- 72 s of test voice: one place below 10^-5, the best 10^-5.3.

## 3. What the checks are worth

| part | bits | counted |
|---|---|---|
| ten-bit character: number of zeros in its seven bits | 3 | once for every **different** character of the call |
| the second copy, five places later | 0 | it is the same character |
| error-check character | 7 | once |

A call of 16 characters is worth 55 bits when all differ, one of 21 up to 70. **One call confirms** (24 needed). No sync term is added.

What constant words give:

| input | result |
|---|---|
| ten zeros, ten ones, the dot pattern | the character's own check fails |
| one valid character without end (0, 64, 111, 125, 127) | no phasing, not verified |
| a true phasing sequence with constant content | **the error-check character holds**: refused, since fewer than six different characters |
| a true phasing sequence, wrong error-check character, unassigned format or no end | verified, not confirmed |

## 4. How much of a call is needed

At 15 dB, wherever the look lies inside the phasing: 30 and 40 ms never verify, 45 ms in 15 of 66, 50 ms in 51 of 63, 55 ms and more always.

**A stored look of 20 to 30 ms reaches nothing.** It holds 24 to 36 bits, and the phasing is a quarter of a call. A look has to hold 55 ms of the 133 ms of phasing to verify and the whole call to confirm. A call
cut off before its end stays verified.

## 5. Neighbours and the pipeline

- **Negative sets, complete, both ways, on NumPy: 129 passed.** Every other waveform's transmitter against this one, this one against every other, and the hard sources, at the rates of the suite. No limit was declared. The
  neighbours of the band (`ais`, `lmr_analog_nbfm`, `aprs_ax25_1200`, `eas_same_afsk`, `mdc1200`, `noaa_weather_radio`, `pocsag`, a carrier) are in the id's own tests as well.
- **A synthetic look** at 50 MSps, centred 11.5 MHz above channel 70, with a call, a voice channel and AIS: the call is confirmed at its channel and named `Marine_VHF/DSC`; AIS is confirmed; nothing else takes the name.
- **Channel 70 is searched as one fixed channel** wherever a detector box covers it, over the whole recording: half a second now and then never covers a channel for long.
- **Marine voice** keeps its label and confidence (three synthetic captures, before and after). Its list of attempts gains `vhf_dsc_ch70:candidate` in front.
- **Suites run on NumPy**: `test_stage_rows`, `test_stage_fallbacks`, `test_own_evidence`, `test_registry`, `test_library`, `test_annotations` and the id's own file, 212 passed, 3 skipped; `test_emitters`,
  `test_box_labels`, `test_wave3e_scene`, 65 passed; this id's cases of the narrow-band rows, tight boxes, transmitter and round-trip files passed.
- **A stored look**: `sweep/n320_lmr_vhf_high_149.5-174.5MHz` (25 MSps, 1.0 s). No carrier is keyed on channel 70. File mode: 10 boxes, none verified, as this waveform or any other.

## 6. Sources

- Recommendation ITU-R M.493-16 (12/2023), Annex 1: 1.1 and Table A1-1 (characters), 1.2 (second copy), 1.3.2 (tones, rate, index 2.0), 1.4 (which tone is the one), 3.2 to 3.4 (phasing, 20-bit dot pattern), 4.1 (format
  specifiers), 9 and 10 (end, error check), 11.1 (alerts without a gap), Figure A1-1, Tables A1-4.1 to A1-4.11 (lengths). The code's 128 characters were compared with the table: all equal.
- 47 CFR 80.359(b) and 80.373(f), through the catalogue record. Recommendation ITU-R M.541 (operation) was not opened: no constant rests on it.

**The catalogue record was wrong in one place**: the second copy comes five places after the first (four characters lie between them), not four. Corrected, with the call lengths.

## 7. Owed

1. The device tests, first of all:
   - `NACW_TEST_GPU=1 python -m pytest -q tests/test_narrowband_rows.py tests/test_stage_rows.py tests/test_grouped_ladder.py -k vhf_dsc_ch70`, and `tests/test_stage_rows.py` whole
   - `NACW_BACKEND=cupy python -m pytest -q tests/test_wf_vhf_dsc_ch70.py tests/test_vhf_dsc_scene.py`
   - `NACW_BACKEND=cupy python -m pytest -q -m slow tests/test_negative_sets.py -k vhf_dsc_ch70`
   - `row_bytes_factor` (20, taken from `aprs_ax25_1200`) measured with `tools/audit_gpu_stages.py`
2. The whole fast suite.
3. The pinned synthetic set: the three `synth_marine_vhf_*` rows of `lut_synthetic_rows_ladder.csv` gain the attempt named above. `synth_more` was left out of the record so that no capture is added unasked.
4. The stored 491.52 MSps look `x410/x410_atsc_tv_vhf_high_4.24-495.76MHz` (0.137 s analysed in one pass, 1 s in file mode), not run.
5. The generated tables (`US_WAVEFORM_MAP.md`, `UNVERIFIED.md`) after the change of the catalogue record.
6. The live loop's search (section 9) on the device and on a real stream.

Not read: the position expansion that may follow a distress alert (M.821), and MF/HF calls (`mf_hf_dsc`: the same characters at 100 bit/s, below 20 MHz for the most part).

## 8. What recorded data would prove it, and a capture plan

One call confirmed on air, with an error-check character that holds, proves the format. Receive only: nobody is asked to call.

| where | look | how long | a pass |
|---|---|---|---|
| a harbour, coast, lake or river with commercial traffic, antenna for 156 MHz | 50 MSps at 170 MHz (channel 70 lies 13.5 MHz below centre), gain so that the strongest carrier does not clip | the catalogue's estimate is a few calls an hour at a busy harbour: several hours, 2 s records kept only where channel 70 has a carrier | one call confirmed on 156.525 MHz; a second one at another tuning |
| the same place | the same look | the same | `ais` confirmed in the same records shows that the receiver hears ships |

Records of 1 s cut half of all calls: 2 s or more, one after the other without a gap. What would count against the verifier: a carrier on channel 70, 10 dB or more above the noise and 0.4 to 0.6 s long, that does not verify.

## 9. Added the same evening: the live loop

**A box over channel 70, of any width, now asks for the channel, and the search waits 0.55 s, until a call that has just begun is over.** It then reads the last second. The usual rule, a channel is searched
where boxes cover it for a fifth of the last two seconds, hardly ever holds for a call of half a second. A box that stays has the channel searched every half second or so, 1 s of it at a time, until a call
is confirmed. Every look pays for the ones before it.

On twelve synthetic streams at 8 MSps (one to three calls at different times, under a box 50 kHz, 500 kHz or 1.2 MHz wide), on NumPy:

| | before | after |
|---|---|---|
| confirmed | 0 of 12 | 12 of 12 |
| verified only | 8 | 0 |
| neither | 4 | 0 |

Under the wide boxes the call has its own entry in the ledger; the box itself keeps `signal` in most cases, since the call fills little of it.
`FIXED` in `live_emitters.py` takes further waveforms of the kind by name, from `emitters.PULSED`.

## 10. Added the same evening: the two-tone reader on two other waveforms

Measured in scratch on their own test transmitters, 40 cases a step; neither waveform was changed. Verified / confirmed of 40:

| `aprs_ax25_1200`, SNR in 12.5 kHz | 10 dB | 9 | 8 | 7 | 6 | 5 | 4 |
|---|---|---|---|---|---|---|---|
| as it is | 40 / 39 | 40 / 31 | 39 / 16 | 39 / 3 | 30 / 0 | 19 / 0 | 2 / 0 |
| five bits at a time, levels evened as measured | 40 / 39 | 40 / 38 | 40 / 33 | 40 / 25 | 40 / 14 | 40 / 2 | 9 / 0 |
| five bits at a time, tones weighted by 1 / f | 40 / 39 | 40 / 38 | 40 / 31 | 40 / 23 | 40 / 9 | 40 / 1 | 9 / 0 |

**The gain is 1.0 dB at 90 % confirmed and 1.7 dB at 50 %, about 1.8 dB at 90 % verified: under the 2 dB set for a change, so nothing was changed.** The figures are read between steps of 1 dB. Tones 1000 Hz apart
overlap by 0.19 only, against 0.41 on channel 70, so a single bit says more there to begin with.

| `eas_same_afsk`, SNR in 10 kHz | 6 dB | 3 | 1 | -1 |
|---|---|---|---|---|
| as it is | 40 / 36 | 20 / 10 | 1 / 0 | 0 / 0 |
| five bits at a time, levels evened as measured | 40 / 36 | 20 / 11 | 2 / 0 | 0 / 0 |

**No gain: the bits are not what limits it.** The burst finder is. Of 60 header bursts it finds 53 whole at 6 dB, 10 at 3 dB and none at 1 dB; at 3 dB it misses 26 altogether. Its threshold on the tones' share of the
audio (`same.find_bursts`) is the place to look for sensitivity.
