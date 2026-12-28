# Analogue wireless microphones and stereo in-ear monitors (burst of 2026-12-27)

Two ids, both built through all stages, both stop at **verified** by design (analogue sound carries no check). Both rest on the test transmitter alone: no recording was
opened. CPU only; the device engine has not run.

| id | verified by | confirmed | catalogue record |
|---|---|---|---|
| `wireless_mic_uhf` | one supersonic tone at a maker's frequency and deviation on a constant-envelope FM carrier that is on all the time | never | `wireless_mic_uhf` |
| `iem_ifb_fm_stereo` | the 19 kHz pilot of stereo FM at 2.5 to 5.8 kHz deviation on such a carrier, outside 87 to 109 MHz | never | `iem_ifb_fm_stereo` |

## What is built

- `nacw/core/dsp/wbfm.py`: the shared measuring. Recentring, discriminator, spectrum above 15.5 kHz, three statistics of the deviation, evenness of the power, 99 % band. The bins of the
  programme (0 to 15.5 kHz) are dropped where the spectrum is computed; no sound is filtered out, returned or kept (a test holds it to that).
- Stage 1: `wireless_mic_uhf` (the existing record) now names both waveforms. No matched field was changed. Output labels: `Wireless_microphone_UHF/analog_FM` and `.../in_ear_monitor`.
- Stage 2 and 3, test transmitters and tests for each id. Extent: band measured (99 % of the power above the floor), time as long as the box. `min_duration_s` 0.02.
- File mode and the live loop search the peaks of a merged box for both (`emitters.PEAKS`). Before that line a box over two carriers 1.3 MHz apart stayed open; with it both are found and listed.
- `fm_broadcast` no longer looks outside 87.7 to 108.1 MHz (`centres`): given a monitor at 540 MHz it could have verified on its pilot.

## Tones and their sources

| tone | tone's deviation | programme's peak deviation | source |
|---|---|---|---|
| 32.768 kHz, quartz | not stated | 45 kHz | Shure U2 service manual (read); UC1 / UC2 (search text) |
| 32.768 kHz | not stated | 40 kHz | TOA WS-5225 data (search text) |
| 32.768 or 30.720 kHz | 6 kHz | about 25 kHz | tuning procedure of FCC ID BEK9E3UH16 (search text; the page refuses automated reading) |
| 29.997 kHz | 2 kHz | 20 kHz | Lectrosonics IFBR1a data (read) |
| one of 256, 25 to 32 kHz | 3 to 5 kHz | 75 kHz | Lectrosonics UM400 manual, SMWB data (read), LT data (search text) |
| 19 kHz pilot | 5 kHz | 48 kHz | Sennheiser ew G4 specifications (as the catalogue has them; not reopened) |
| 19 kHz pilot | not stated | 34 kHz nominal | Shure PSM 300 and PSM 900 sheets (search text) |

"Search text" is what a search engine quotes from the page, not a page read. Rules: 47 CFR 74.861(e)(3) +-75 kHz, (e)(4) 0.005 %, (e)(5) 200 kHz; 74.802(c) and 15.236(f) 25 kHz steps from
the band's edge; masks ETSI EN 300 422-1 V2.2.1 clause 4.2 through 15.236(g). Not found: the tone of Sennheiser, Audio-Technica, AKG and Sony systems. A system with a tone outside
the table's list and outside 25 to 32 kHz is not verified.

## The bound

P <= n (1 + r / m)^-m: the strongest of n periodogram bins against a floor taken from the median of the bins beside it, worth m independent ones; floored at 10^-12. It counts every bin searched
(24.9 to 33.1 kHz; 19 kHz +- 6 Hz and what the window resolves). On 16,000 rows of 20 ms and 6,000 of 100 ms of noise, each id, it was reached 0.17 to 0.81 times as often as it allows at
10^-1, 10^-2 and 10^-3; at 10^-4 one row in 16,000 passed for each id (allowed: 1.6), and those rows fail the envelope test.

That is a statement about noise. Against a line of another origin the conditions decide: constant envelope, on all the time, the only line of its band, deviation, frequency. A listed tone
meets place and level by chance in one line of 10^2.8 (20 ms) to 10^3.2 (0.25 s), the pilot in one of 10^3.6 to 10^4.0, one of the 256 tones in one of 10^0.7 only. So a tone that is not listed counts only on a carrier
that something else modulates as well (1.5 kHz rms or more beside tone and noise): a spread-spectrum clock sweeps at 30 to 33 kHz and carries nothing else. **The evidence for one of the 256 tones is the weakest here.**

Changed after seeing a result: the band in which another line excludes the tone began at 17 kHz; a carrier with 15.734 kHz and its double 31.468 kHz (a television set's line rate) then
passed for one of the 256 tones in 20 of 20 cases at 30 dB. It begins at 15.6 kHz now, and that case is a test. The pilot's upper limit went from 6.5 to 5.8 kHz, because the station transmitter's pilot measured
6.4 to 6.8 kHz (the rule: 6.0 to 7.5).

## Measurements (test transmitters, NumPy, SNR in 200 kHz)

Verified, of 43 microphones with a listed tone (one in five silent), 17 with one of the 256 tones, 60 monitors:

| window | id | 5 dB | 7 dB | 9 dB | 10 dB | 12 dB | 20 dB | 90 % from |
|---|---|---|---|---|---|---|---|---|
| 22 ms | listed tone | 25 | 31 | 41 | 43 | 43 | 43 | 9 dB |
| | one of 256 | 0 | 0 | 5 | 6 | 6 | 10 | not reached (10 of 17 at 30 dB) |
| | monitor | 54 | 60 | 60 | 60 | 60 | 60 | 5 dB |
| 30 ms | listed tone | 28 | 36 | 42 | 43 | 43 | 43 | 8 dB |
| | one of 256 | 0 | 2 | 5 | 5 | 6 | 8 | not reached (8 of 17 at 30 dB) |
| | monitor | 59 | 60 | 60 | 60 | 60 | 60 | 5 dB |
| 50 ms | listed tone | 33 | 40 | 43 | 43 | 43 | 43 | 7 dB |
| | one of 256 | 0 | 0 | 4 | 6 | 6 | 8 | not reached (8 of 17 at 30 dB) |
| | monitor | 60 | 60 | 60 | 60 | 60 | 60 | 5 dB or less |
| 0.25 s | listed tone | 43 | 43 | 43 | 43 | 43 | 43 | 5 dB or less |
| | one of 256 | 0 | 3 | 12 | 16 | 17 | 17 | 10 dB |
| | monitor | 60 | 60 | 60 | 60 | 60 | 60 | 5 dB or less |

A 256-tone microphone misses in short windows because the synthetic speech pauses there, and below 10 dB because the discriminator's noise hides the programme.

Time of stage 2 on one carrier, one second of signal at 600 kHz, two threads, on a machine under heavy load: 0.19 s of CPU for the microphone, 0.20 s for the monitor (0.20 and 0.37 s by the clock).

What a stored look of 20 to 30 ms reaches: a listed tone and the pilot as in the table; one of the 256 tones only when somebody speaks in those milliseconds.

Negatives (NumPy):
- every other waveform's frames at 25 dB, 3 seeds each: 0 of 168 verified by either id (before the two limits above were tightened, which can only refuse more);
- the audit's 18 hard sources at 10 and 30 dB, 12 pieces each: 0 of 432 for either id, on the final limits;
- the ATSC pilot at the centre of the box and 40 kHz off it: refused, no line above the noise in 36 ms;
- the other way round, frames of each new id at 25 dB offered to the other verifiers but Wi-Fi, television, LTE and NR downlinks: 0 of 126 for the microphone, 0 of 129 for the monitor. The
  two television verifiers were offered both in the ids' own tests (3 seeds each but `atsc_tv` with the microphone): none taken.
- `iem_ifb_fm_stereo` and `fm_broadcast` are declared as overlapping in the test transmitter: the multiplex is the same, the band divides them.

Through file mode, 8 MSps, 0.5 s, 20 dB, carriers 1.2 to 2.9 MHz off the look's centre: two microphones and one monitor in boxes of their own are looked up and verified under the right names; under one box
they are found on their carriers.

## What tells a monitor from a station

The band. Beyond it: the pilot's deviation (5 kHz against 6.0 to 7.5), the peak deviation (48 against 75 kHz), RDS on 57 kHz. A studio-to-transmitter link at 944 to 952 MHz carries a station's multiplex: refused by the pilot's
deviation; it stays a look-up candidate. A link set to lower deviation would pass for a monitor.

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

- the ids' own files, round trip, own evidence, extents, noise, rows alone and in a batch: passed;
- `test_other_waveforms_fast`, `test_stage_rows.py`, `test_wf_fm_broadcast.py`, `test_wf_hd_radio_fm.py`, both own files, registry, library, annotations: 196 passed, 1 skipped;
- `test_emitters.py`, `test_live_emitters.py`, `test_box_labels.py`, `test_live_names.py`, with the two ids in the peak search: 91 passed.

## Limits and what is owed

- 902 to 928 MHz: no record asks for these waveforms there. Consumer analogue sets of that band are the catalogue's analogue audio record; adding the band to the microphone record would put
  a new candidate on every continuous ISM box 100 to 300 kHz wide. The verifiers work there if a record names them. 1435 to 1525 MHz and 54 to 88 MHz are in the record.
- A microphone without a tone, narrow-band VHF microphones (54 kHz) and mono cue links with an unknown tone are not verified.
- A fade of 20 dB within a window refuses the carrier ("not on all the time").
- One of the 256 tones that lies within 5 to 9 Hz of 29.997 or 30.720 kHz is named after the listed tone (their list is not public; 256 in 7 kHz are 27 Hz apart on average).
- Owed: the whole fast suite; the device tests; the synthetic set (`synth_more` for both ids is not in the record, so that the reviewer's folder of captures stays complete); the time the peak search adds on a television-band look; the
  catalogue tables through their generator (the YAML was edited, the tables were not made anew); the stored looks.
