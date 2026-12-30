# Analogue wireless microphones and stereo in-ear monitors (burst of 2026-12-27)

Two ids, both built through all stages; neither can be more than **verified** (analogue sound carries no check), and `wireless_mic_uhf` **stops at candidate for now**. Both rest on the test transmitter alone: no recording was
opened. CPU only; the device engine has not run.

| id | what is tested | level it reaches | catalogue record |
|---|---|---|---|
| `wireless_mic_uhf`, tone at 32.768 or 29.997 kHz | the tone's place and level on a constant-envelope FM carrier that is on all the time | candidate with the tone, its deviation and both figures reported (`TONE_VERIFIES = False`) | `wireless_mic_uhf` |
| `wireless_mic_uhf`, tone elsewhere from 25 to 32 kHz | the same, and a programme beside it | candidate with the tone reported, never more | |
| `iem_ifb_fm_stereo` | the 19 kHz pilot and the difference signal locked to twice it, outside 87 to 109 MHz | verified; a mono mix is a candidate but in long looks | `iem_ifb_fm_stereo` |

## What is built

- `nacw/core/dsp/wbfm.py`: the shared measuring. Recentring, discriminator, spectrum above 15.5 kHz, three statistics of the deviation, evenness of the power, 99 % band. The bins of the
  programme (0 to 15.5 kHz) are dropped where the spectrum is computed; no sound is filtered out, returned or kept (a test holds it to that).
- Stage 1: `wireless_mic_uhf` (the existing record) now names both waveforms. No matched field was changed. Output labels: `Wireless_microphone_UHF/analog_FM` and `.../in_ear_monitor`.
- Stage 2 and 3, test transmitters and tests for each id. Extent: band measured (99 % of the power above the floor), time as long as the box. `min_duration_s` 0.02.
- File mode and the live loop search the peaks of a merged box for the monitor (`emitters.PEAKS`). A microphone's tone cannot pay for a search over two channels (its bound is 10^-4.1 at best), so microphones
  under one merged box are not looked for; a box of its own is needed.
- `fm_broadcast` no longer looks outside 87.7 to 108.1 MHz (`centres`): given a monitor at 540 MHz it could have verified on its pilot.

## Tones and their sources

| tone | tone's deviation | programme's peak deviation | source |
|---|---|---|---|
| 32.768 kHz, quartz | not stated | 45 kHz | Shure U2 service manual (read); UC1 / UC2 (search text) |
| 32.768 kHz | not stated | 40 kHz | TOA WS-5225 data (search text) |
| 32.768 (or 30.720) kHz | 6 kHz | about 25 kHz | tuning procedure of FCC ID BEK9E3UH16 (search text; the page refuses automated reading) |
| 29.997 kHz | 2 kHz | 20 kHz | Lectrosonics IFBR1a data (read) |
| one of 256, 25 to 32 kHz | 3 to 5 kHz | 75 kHz | Lectrosonics UM400 manual, SMWB data (read), LT data (search text) |
| 19 kHz pilot | 5 kHz | 48 kHz | Sennheiser ew G4 specifications (as the catalogue has them; not reopened) |
| 19 kHz pilot | not stated | 34 kHz nominal | Shure PSM 300 and PSM 900 sheets (search text) |

"Search text" is what a search engine quotes from the page, not a page read. Rules: 47 CFR 74.861(e)(3) +-75 kHz, (e)(4) 0.005 %, (e)(5) 200 kHz; 74.802(c) and 15.236(f) 25 kHz steps from
the band's edge; masks ETSI EN 300 422-1 V2.2.1 clause 4.2 through 15.236(g). **30.720 kHz is not on the list**: that filing is its only public source; until there
is a second it counts as one of the range. Not found: the tone of Sennheiser, Audio-Technica, AKG and Sony systems. A system with a tone outside
the table's list and outside 25 to 32 kHz is refused.

## The bound: the worse of two figures

**Noise.** P <= n (1 + r / m)^-m: the strongest of n periodogram bins against a floor taken from the median of the bins beside it, worth m independent ones; floored at 10^-12. It counts every bin
searched (24.9 to 33.1 kHz; 19 kHz +- 6 Hz and what the window resolves). On 16,000 rows of 20 ms and 6,000 of 100 ms of noise, each id, it was reached 0.17 to 0.81 times as often as it allows at
10^-1, 10^-2 and 10^-3; at 10^-4 one row in 16,000 passed for each id (allowed: 1.6).

**A line of another origin**, anywhere in the band searched, its level even in the logarithm from the weakest line this look would have shown to 100 kHz:

| factor | microphone, listed tone | one of 256 | monitor |
|---|---|---|---|
| place | (50 ppm for the crystal and three standard deviations of the reading), both sides, of 8.2 kHz | 7.0 of 8.2 kHz | (2 Hz and the reading), both sides, of 5 kHz |
| level | 2.25 to 7.5 kHz (32.768), 1.5 to 2.5 kHz (29.997) | 1.2 to 9 kHz | 2.5 to 5.8 kHz |
| summed over | the two tones listed | | |
| structure | nothing | nothing | the difference signal's lock |
| together | 10^-3.0 to 10^-3.9 at 22 and 30 ms, 10^-4.1 at best | 10^-0.4 to 10^-0.7 | place and level 10^-3.1 to 10^-4.1, times the lock |

- *The reading*: three standard deviations are 1.35 / (T sqrt(r)), plus a hundredth of a bin. On 600 tones of 22 ms at 8 dB 0.3 % lay beyond it, as three standard deviations should.
- *The lock*: the bins at +k and -k of 38 kHz form a pair whose phases must add up to four times the pilot's and half a turn. With K pairs and a sum of cosines C, P <= exp(-C^2 / K) (exact inequality for free phases). It
  counts from 10^-1 on. It is worth, in the median, for a wide mix (difference 0.8 of the sum) 10^-8 at 22 ms and 20 dB, 10^-12 at 30 ms, 10^-65 at 0.25 s; for a narrow one (0.3) 10^-2.0, 10^-2.4 and 10^-18.
  With no signal at 38 kHz or with a mono programme squared by the receiver it reached 10^-1 in 2 % of 600 carriers and 10^-2 in 0.3 %. What it does not exclude is another
  double-sideband signal exactly about twice the line with a phase of its own: its pairs agree with one another, and with the pilot every other time.
- *Left out*, because a clock's line has it as well or because no honest figure can be put on it: the tone's steadiness, the programme beside it, constant envelope, the 25 kHz steps of the carrier (its tolerance is
  as wide). They stay conditions: failing one refuses the carrier.
- *The assumption that carries it*: foreign lines are spread evenly. 32.768 kHz is the crystal of every clock; a device that lets its clock into its own carrier at some kHz of deviation would be taken for a microphone.
  A listed tone that verifies does so at 10^-4.0 to 10^-4.1, at the edge of the rule, and does not get better.

Changed after seeing a result: (1) the band in which another line excludes the tone began at 17 kHz; a carrier with 15.734 kHz and its double 31.468 kHz (a television set's line rate) then passed for one
of the 256 tones; it begins at 15.6 kHz now. (2) The pilot's upper limit went from 6.5 to 5.8 kHz, because the station transmitter's pilot measured 6.4 to 6.8 kHz (the rule: 6.0 to 7.5). (3) The lock counted from 10^-0 on at
first; 4 of 13 mono mixes then verified at 22 ms and 20 dB on a lock of 10^-0.1 to 10^-0.8; none does now. All three refuse more than before. The tolerances and levels of the table above were set before the
first run and not moved.

## Why a microphone stops at candidate, and what would lift it

By its own figure a listed tone reaches 10^-4.0 to 10^-4.1, and only if foreign lines are spread evenly. 32.768 kHz is the one frequency where they are not. So `TONE_VERIFIES` in
`nacw/stage2_verify/waveforms/wireless_mic_uhf.py` is False: the tone, its deviation, the conditions met and both figures are reported, no bound is claimed, and the ceiling is candidate. Setting it
to True restores the levels of the table below; nothing else changes.

Proof on air that would lift it, all of it from receive-only recordings, the numbers fixed before the first is opened:
- a hall with microphones known to be on: the same carriers report a listed tone in at least 9 of 10 looks of 0.25 s or more, at 25 dB or more in 200 kHz, on the frequencies the venue has on its list;
- the same bands at two or more other places and hours without such equipment, and the band of a laboratory full of clocks: no carrier reports a listed tone in at least 100 looks. That measures how often a foreign line sits at 32.768 kHz, which
  is the figure the even spread stands in for today;
- the deviation of the tones seen, against the 2.25 to 7.5 kHz taken from makers' figures.

One gap: in file mode a box whose only claim is a microphone's tone still reads "signal", level detected, because the record is of tier C and asks for a strong descriptor. The tone is in the verifier's result
(`evidence`, and `measurements["supports"]` in the form the squelch-tone package's `cascade._supported` reads), and `decode_attempts` says `wireless_mic_uhf:candidate`. That function acts on a best guess or a tie
only; to show the tone on such a box it has to take the first record that matched as the guess. Not done here, because that branch changes the same lines.

## Measurements (test transmitters, NumPy, SNR in 200 kHz)

The microphones' rows are with `TONE_VERIFIES` set to True; as delivered they are 0 throughout, and the number in brackets is what is reported. Verified, of 22 microphones at 32.768 kHz, 8 at 29.997 kHz, 10 with one of the 256 tones; of 16 wide monitors, 11 narrow, 13 mono. In brackets: tone or pilot reported at 10 dB.

| window | case | 5 dB | 10 dB | 15 dB | 20 dB | 25 dB | 30 dB |
|---|---|---|---|---|---|---|---|
| 22 ms | 32.768 kHz | 0 | 0 (22) | 0 | 0 | 0 | 0 |
| | 29.997 kHz | 0 | 0 (8) | 0 | 0 | 0 | 0 |
| | one of 256 | 0 | 0 (5) | 0 | 0 | 0 | 0 |
| | monitor, wide | 3 | 9 (16) | 16 | 16 | 16 | 16 |
| | monitor, narrow | 1 | 0 (11) | 5 | 9 | 11 | 11 |
| | monitor, mono | 0 | 0 (13) | 0 | 0 | 0 | 0 |
| 30 ms | 32.768 kHz | 0 | 0 (22) | 0 | 0 | 0 | 0 |
| | 29.997 kHz | 0 | 0 (8) | 0 | 0 | 0 | 0 |
| | one of 256 | 0 | 0 (5) | 0 | 0 | 0 | 0 |
| | monitor, wide | 1 | 11 (16) | 16 | 16 | 16 | 16 |
| | monitor, narrow | 3 | 0 (11) | 2 | 10 | 11 | 11 |
| | monitor, mono | 0 | 0 (13) | 0 | 0 | 0 | 0 |
| 0.25 s | 32.768 kHz | 0 | 0 (22) | 0 | 0 | 22 | 22 |
| | 29.997 kHz | 0 | 0 (8) | 0 | 0 | 8 | 8 |
| | one of 256 | 0 | 0 (9) | 0 | 0 | 0 | 0 |
| | monitor, wide | 5 | 16 (16) | 16 | 16 | 16 | 16 |
| | monitor, narrow | 0 | 6 (11) | 11 | 11 | 11 | 11 |
| | monitor, mono | 0 | 0 (13) | 9 | 13 | 13 | 13 |

In 1 s a listed tone verifies from 15 dB (13 of 13; 0 of 13 at 10 dB), one of the 256 never. Under the first form of the bound (noise alone) the listed tones had verified from 9 dB at 22 ms: those are candidates now.

Time of stage 2 on one carrier, one second of signal at 600 kHz, two threads, on a loaded machine, before the lock was added: 0.19 s of CPU for the microphone, 0.20 s for the monitor.

What a stored look of 20 to 30 ms reaches: a stereo monitor verified from about 15 dB; a microphone reported with its tone, not verified.

Negatives (NumPy):
- every other waveform's frames at 25 dB, 3 seeds each: 0 of 168 verified by either id (first form of the bound; every change since refuses more);
- the audit's 18 hard sources at 10 and 30 dB, 12 pieces each: 0 of 432 for either id (first form of the bound); again on the final code with 4 pieces each: 0 of 144;
- the ATSC pilot at the centre of the box and 40 kHz off it: refused, no line above the noise in 36 ms;
- the other way round, frames of each new id at 25 dB offered to the other verifiers but Wi-Fi, television, LTE and NR downlinks: 0 of 126 for the microphone, 0 of 129 for the monitor. The
  two television verifiers were offered both in the ids' own tests (3 seeds each but `atsc_tv` with the microphone): none taken.
- `iem_ifb_fm_stereo` and `fm_broadcast` are declared as overlapping in the test transmitter: the multiplex is the same, the band divides them.

Through file mode, 8 MSps, 0.5 s, 20 dB, carriers 1.2 to 2.9 MHz off the look's centre, the monitor in a box of its own is looked up and verified under the right name (two microphones with a listed tone were too, before they
were stopped at candidate); with carriers under one box the monitor is found on its carrier and the microphones are not looked for.

## What tells a monitor from a station

The band. Beyond it: the pilot's deviation (5 kHz against 6.0 to 7.5), the peak deviation (48 against 75 kHz), RDS on 57 kHz. A studio-to-transmitter link at 944 to 952 MHz carries a station's multiplex: refused by the pilot's
deviation; it stays a look-up candidate. **Declared limit**: a link set to 50 kHz passes for a monitor and is verified (3 of 3; `HARD_LIMITS` and a test document it). Its RDS
on 57 kHz could tell where there is any; it is not read.

## Digital wireless microphones

Nothing built. The systems the catalogue's `wireless_mic_digital` names (Shure ULX-D, QLX-D, SLX-D, Axient Digital; Sennheiser EW-DX, Digital 6000 and 9000; Sony DWX; Audio-Technica;
Lectrosonics) are proprietary; it knows no public description of an air interface, and no further search was made today. Public descriptions exist only where the maker uses a public standard: DECT microphones (ETSI EN 300 175, the library's `dect`) and Bluetooth. Wireless multichannel audio systems have a public
mask (EN 300 422-1), not a public air interface.

## What would prove it: a receive-only capture plan

1. 470 to 608 MHz at 50 or 61.44 MSps, centres 500, 545 and 590 MHz (so that no vacant channel sits at the look's centre), 0.5 s, five looks a centre, near a lecture hall, theatre or place of worship on a
   day of use. Count verified ids, tones and offsets only.
2. 941.5 to 960 MHz at 50 MSps, centre 935 MHz; 653 to 663 MHz with centre 640 MHz.
3. The same centres where no event is on, as a control: nothing may verify.
Nobody is asked to operate anything, and nothing is listened to.

The stored looks over 470 to 608 MHz are at 491 MSps: owed.

## Tests run (NumPy)

On the final code, one after the other: `test_stage_rows.py` whole 11 passed, 1 skipped (GPU); `test_wf_fm_broadcast.py` 19 passed; `test_annotations.py` 28 passed; `test_wf_hd_radio_fm.py` 25 passed; the ids'
two files 44 passed; the microphone in the shared lists (round trip, rows, own evidence, extents, noise) and the registry 34 passed, 3 skipped (some of the 44 among them).

On the code before a microphone was stopped at candidate:
- the ids' own files, round trip, own evidence, extents, noise, rows alone and in a batch (`test_stage_rows.py` native rows), registry and library: 89 passed, 7 skipped (6 want the GPU);
- `test_emitters.py`, `test_live_emitters.py`, `test_box_labels.py`, `test_live_names.py`: 91 passed;
- `test_other_waveforms_fast`: 57 passed.

On the first form of the bound: all of `test_stage_rows.py`, `test_wf_fm_broadcast.py`, `test_wf_hd_radio_fm.py`, `test_annotations.py`: passed (196 with the ids' own, 1 skipped).

## Limits and what is owed

- 902 to 928 MHz: no record asks for these waveforms there. Consumer analogue sets of that band are the catalogue's analogue audio record; adding the band to the microphone record would put
  a new candidate on every continuous ISM box 100 to 300 kHz wide. The verifiers work there if a record names them. 1435 to 1525 MHz and 54 to 88 MHz are in the record.
- A microphone without a tone, narrow-band VHF microphones (54 kHz) and mono cue links with an unknown tone are not verified.
- The monitor's lock does not exclude another double-sideband signal at exactly twice the line, with a phase of its own: such a signal on a carrier with a line at 19 kHz agrees with the pilot every other time.
  No emission of that kind is known in these bands; none was looked for.
- A fade of 20 dB within a window refuses the carrier ("not on all the time").
- One of the 256 tones that lies within some Hz of 29.997 or 30.720 kHz is named after the listed tone (their list is not public; 256 in 7 kHz are 27 Hz apart on average).
- Owed: the whole fast suite; the device tests; the synthetic set (`synth_more` for both ids is not in the record, so that the reviewer's folder of captures stays complete); the time the peak search adds on a television-band look; the
  catalogue tables through their generator (the YAML was edited, the tables were not made anew); the stored looks.
