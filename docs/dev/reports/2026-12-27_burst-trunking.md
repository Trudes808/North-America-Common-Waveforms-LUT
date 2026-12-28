# Control channels of the older trunked radio systems

Branch `burst-trunking`, from `3106819`. Not pushed. 2026-12-27. NumPy engine only (the GPU is down).

**Two waveforms are built: `motorola_type2_control` (SmartNet / SmartZone, 3600 bit/s) and `edacs_control` (9600 bit/s).** Both reach confirmed on their own test transmitters.
**Neither is in the two stored looks that cover 851 to 869 MHz.** No recorded or live signal has been read, so everything about reception rests on the test transmitters.

| id | verified by | confirmed by | on the test transmitter (12 cases a level, SNR in 12.5 / 16 kHz) |
|---|---|---|---|
| `motorola_type2_control` | the preamble 10101100 every 84 bits, over words that differ | two distinct words that pass parity and the 10-bit cyclic check | verified 12/12 at 3 dB, confirmed 12/12 at 5 dB, system number right 12/12 at 6 dB |
| `edacs_control` | the 16-bit Barker field every 288 bits, over frames that differ | three distinct messages whose copies agree and whose BCH check holds | verified and confirmed 12/12 at 6 dB; at 5 dB 10/12 and 3/12; at 3 dB none |

Both verifiers skip a box below 6 dB (`min_snr_db`), so the figures under 6 dB are the search called directly.

Time, both stages, one second of signal at 57.6 or 76.8 kHz: 10 to 80 ms on a machine that was heavily loaded.

## Sources

Every constant below is in the module docstrings with its document.

| constant | first source | second source |
|---|---|---|
| Type II: 3600 bit/s, 27 bits sent as 84 | US 4,692,945 | US 5,239,680 |
| preamble 0xAC | US 5,784,388 figs. 2, 6 | open receivers (cross-check) |
| parity rule, interleaving | US 5,784,388 | US 4,312,070 |
| sequence added to the 37 bits, 0x198703565B | US 5,784,388 | open receivers: their two inversion masks are its first 16 and its last 10 of 27 bits |
| cyclic (45, 35) code shortened to (37, 27) | US 4,312,070 | US 5,784,388 |
| **its generator** x^10+x^6+x^3+x+1 | **not printed in either patent** | one of the only three generators that give a code of length 45; the open receivers' check constants equal this one and neither of the others |
| kinds 308, 30B, 3C0; the system's number | US 5,239,680 | US 4,692,945 (308) |
| EDACS: 9600 bit/s, 288 bits, 30 ms, three copies, middle one inverted | US 5,864,762 | US 7,546,135 |
| 48-bit opening 5555 5712 5555 | US 7,546,135 (16 dotting, 5 dotting and an 11-bit Barker word, 16 dotting), US 4,939,746 | open receivers (cross-check) |
| 12 BCH bits on 28 | US 5,864,762, US 7,546,135 ("standard BCH code") | the shortened (63, 51) code of any textbook; the test shows that it corrects two errors in 40 |
| deviation 3 kHz (Type II), 2.8 kHz (EDACS) | public descriptions only | **none** |

The generator of the Type II check is the one constant that rests on one kind of source. A wrong one would let nothing pass; it cannot confirm anything falsely.

US 4,312,070 also has a flow chart with a generator in hexadecimal. It does not fit any of the three and its bytes look misprinted; it was not used.

## Bounds

- **Stage 2.** N V(m b, e) / 2^(m b): b sync bits that count (8; 16), m distinct frames of a stretch of about a second, e their wrong bits, N = 8 bit phases x 84 (288) places x 2 polarities x stretches x channels: 1344 (4608) a second.
  Three distinct Type II words or two distinct EDACS frames, all bits right, are the least that verify.
- **Only frames that differ count** (20 bits of 76; 40 of 272). A signal that repeats at the frame length shows one chance match again and again; it counts as one frame. The 32 dotting bits of EDACS count for nothing.
- **Stage 3, Type II.** 49 check bits a word, less 11.5 for the 2927 patterns of up to two wrong bits put right: 37.5. By the numbers one word is enough; two distinct ones are asked for.
- **Stage 3, EDACS.** 12 bits a message, nothing corrected; three distinct messages, net of the choice among those tried. The agreement of the three copies (48 bits) pays for the places searched and is not counted.
- **Constant words.** All zeros, all ones and alternating bits do not pass the Type II check. For EDACS they fail the inverted middle copy. The all-zero message in a correct frame is a BCH codeword: it is refused, as is the all-one one.

## Negatives

| what | result |
|---|---|
| 80 s of noise, each id | none verified, best bound above 10^-3 |
| 14 structured sources of the audit, 32 pieces each (448 an id) | none verified |
| P25 phase 1, P25 simulcast, DMR, NXDN, analogue FM, MDC1200, POCSAG, FLEX, and each other: both ways | none |
| all 55 older waveforms shown these two, 2 pieces each (220 cases) | one finding, below |

**`noaa_weather_radio` verifies on EDACS frames in 4 of 20 pieces**, never confirmed. It needs an EDACS carrier on a weather channel of 162 MHz. It is the limit already declared there for 4-level FSK. The weather verifier was not changed.
The pair is declared in `HARD_LIMITS` by the reviewer's decision: no band plan puts an EDACS carrier there. The negative tests now let a declared pair verify and still fail if it confirms.

## Recordings

Both looks were run on this branch and on the base commit (NumPy, `--measure batch --stages host`). The branch was at `9e0d0f3`: later commits moved the shared code and let a
wrong flush bit be put right in a Type II word, neither of which touches another waveform. The tables of candidates name the two new ids beside the old ones.

| look | boxes | boxes whose label, level, confidence or annotation changed | new ids |
|---|---|---|---|
| OTA, 850-900 MHz | 1615 | 0 | 0 |
| sweep_b, 856.5-906.5 MHz | 865 | 0 | 0 |

Every 12.5 kHz channel of 851-869 MHz was also searched directly, boxes or not, half a second at a time: 1440 channels of the first look and 2 x 976 of the second (from 856.8 MHz). Nothing verified.
In the first, 18 channels stand 8 dB above the floor, the strongest 44 dB; P25 is what the pipeline confirms there. In the second none does (7.5 dB at most).
As a control the transmitter was added in memory to the quietest channel of each piece, 12 dB above it: verified and confirmed every time, both ids.

**So no control channel of either kind was receivable there and then.** The looks last half a second and one second; a control channel is on all the time, so length is not the reason. Antenna and place may be.

## What comes out

Counts of words by kind, distinct words, the bit rate, and for Type II the system's number when it was announced twice. A test holds the fields and events to that list. No other field of a word is kept.
EDACS messages are not read at all: their layout has one public source for each generation, so no site number is given.

## Not covered

- EDACS at 4800 bit/s (one description only).
- EDACS systems that add a pattern to the check bits (US 7,546,135): verified, not confirmed.
- **935-940 MHz has no record in the library**, so neither id is looked for there. 150-174 and 470-512 MHz: not listed either.

## What would prove it

A receive-only recording of a system known to be on the air, from the public licence data: 2 s or more, 50 MSps, centre 5 MHz or more off the channel, 851-869 MHz first, then 935-940 MHz. One confirmed word stream would settle the Type II generator, the
polarity and the deviations.

## Owed

- Device runs (below), the whole fast suite, the complete negative sets.
- A batched `verify_rows` on the device: today the rows are read one after the other (`rows_native` is false). The search itself is array code and is written for CuPy; it has not run there.

    NACW_TEST_GPU=1 python -m pytest -q tests/test_wf_trunk_control.py tests/test_stages_gpu.py tests/test_stage_rows.py tests/test_stages_roundtrip.py -k "motorola_type2 or edacs or trunk"
