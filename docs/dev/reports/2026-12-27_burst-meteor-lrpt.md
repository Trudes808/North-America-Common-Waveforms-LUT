# Meteor-M LRPT downlink, 137.1 and 137.9 MHz (`meteor_m_lrpt`)

Branch `burst-meteor-lrpt`, from `3106819`. NumPy only: the device tests are owed (last section).

## What is built

| Stage | What | Reaches |
|---|---|---|
| 1 | `vhf_satellite_137` names `meteor_m_lrpt`; no matched field changed | - |
| 2 | QPSK or offset QPSK at 72,000 symbols/s whose axes obey the parity of the K = 7 convolutional code; then the sync marker every 8192 bits | verified from 20 ms |
| 3 | frames whose Reed-Solomon words are right, frames of zeros, the spacecraft number | confirmed from one whole frame with content (114 ms on the grid, 228 ms from any instant) |
| Test transmitter | 0.26 s with random content, QPSK or offset QPSK with NRZ-M, root raised cosine 0.6, up to 4 kHz off | - |

**No signal of a satellite has been through it.** The radio side rests on the test transmitter. The frame side was checked on 3,293 frames received in 2009.
Not read: the mode of 80,000 symbols/s, whose coded bits are interleaved over 16 s. A signal in that mode stays a candidate.
Never returned: what a frame holds. No picture is decoded.

## Sources

| Constant | Source | Second source |
|---|---|---|
| 72 kbit/s, frame of 8192 bits, marker 1ACFFC1D, randomiser, Reed-Solomon depth 4, code 1111001 / 1011011, QPSK with Gray mapping, root raised cosine 0.6, spacecraft number of 8 bits | CGMS 04, LRPT/AHRPT Global Specification 1.0 (1998), 3, 4.5 to 4.8, 5.1 | CCSDS 131.0-B-5 (3.3, 4.3, 9.3.1, 10.4.2); NASA/TM-2002-211608 |
| 137.1, 137.9, 137.9125 MHz, 150 kHz | WMO OSCAR, as the catalogue quotes it (not opened again) | - |
| Offset QPSK, NRZ-M in front of the code | URSI GASS 2026, paper 0572 (passes of N2-3 and N2-4 in December 2025) | open receivers, as the catalogue quotes them |
| Conventional basis of the Reed-Solomon symbols, where CCSDS prescribes the dual one | the received frames below | open receivers, as the catalogue quotes them |

- No signal description by the operator was found. No code or table was taken from an open receiver.
- **Received frames**: `meteor-lrpt.rar` at `r00t.cz/Misc/LRPT` (one pass of 2009-11-03, 137.1 MHz, 1024 bytes a frame). All 13,172 words decode with 0 to 7 symbols corrected.
- CGMS 04 leaves the marker of the interleaved mode "TBD"; 0x27 stays under `unverified` in the catalogue.

## The bound

At every symbol ten coded bits add up to zero. In random bits each such equation is a fair coin and all are independent, so g right of n give `log10 48 - 2 n (g/n - 1/2)^2 / ln 10`.
48 = 4 carriers x 6 readings (QPSK: 2 orders of the axes; offset QPSK: 2 orders x 2 pairings) x 2 senses. In a look over 0.5 s, read in pieces of 0.4 s, the number of pieces is paid too.

It is a bound against bits that are not coded. What else could pass is refused by measurement:

| Refused | Because |
|---|---|
| Symbols alike at lags of 1 to 64, over 0.3 | a carrier, AM or an idle pattern obeys the code; the downlink is randomised |
| A symbol clock line elsewhere (0.6 to 1.4 of the rate) 4 times stronger, or a clock 300 ppm off | the same code at 70,000 or 80,000 symbols/s passed at first |
| Fewer than 54 % of the equations right | sweeps in noise reached 52 % of 18,711 and verified at 10^-4.7 |
| No marker where two are due, or fewer than half of them at few errors | another link with this code |

The second and the third were added after a test had failed; the fourth was tightened then (one marker at least at any error rate). The limit of 54 % was set on one sweep; 40 other pieces each of 14 kinds of structured signal then gave none verified. **A look under 0.23 s cannot tell this downlink
from another link with this code at this rate**; none is known in the band.

**Integrity.** A word without errors counts 256 bits, one with sixteen corrections 45, less 20.6 bits (8192 places x 4 senses x 48) and the pieces.
**Words that say nothing.** Zeros pass the Reed-Solomon check, so does any repeated byte, patterns of 3 and 5 bytes, and the randomiser itself: a dead stream passes with it on or off.
A word counts only if its 32 check symbols hold 12 different values or more, before and after the randomiser is taken off. The others give 0 bits.
This matters on the air: **47 % of the 3,293 received frames are zeros**, up to six in a row. They verify and confirm nothing.

## Measurements

SNR over 115.2 kHz (Es/N0 is 2 dB more). 40 trials each; the box as wide as the emission.

| Length | -1 | 0 | 1 | 2 | 3 | 4 to 6 dB |
|---|---|---|---|---|---|---|
| QPSK, 20 ms: verified | 0 | 0 | 29 | 39 | 39 | 40 |
| QPSK, 30 ms: verified | 0 | 7 | 39 | 40 | 40 | 40 |
| QPSK, 240 ms: verified and confirmed | 0 | 37 | 40 | 40 | 40 | 40 |
| Offset QPSK, 20 ms: verified | 0 | 1 | 32 | 40 | 40 | 40 |
| Offset QPSK, 30 ms: verified | 0 | 16 | 40 | 40 | 40 | 40 |
| Offset QPSK, 240 ms: verified and confirmed | 0 | 39 | 40 | 40 | 40 | 40 |

**A stored look of 20 to 30 ms reaches verified, by the code alone, and never confirmed.**

| Length of the look | 100 | 120 | 140 | 160 | 180 | 200 | 220 | 230 ms |
|---|---|---|---|---|---|---|---|---|
| Test transmitter at 15 dB, frames with content: confirmed, of 60 | 0 | 5 | 12 | 25 | 34 | 43 | 57 | 60 |

With the frames of zeros where the received recording has them, the share of looks that hold a whole frame with content: 0.17 at 150 ms, 0.40 at 200, 0.53 at 228, 0.75 at 400, 0.85 at 500, 0.95 at 700, 1.00 at 1 s.

- Time on NumPy per second of signal at 288 kHz, on a machine with other work: stage 2 0.20 to 0.23 s (0.11 to 0.19 s on noise), stage 3 0.16 to 0.31 s. The looks per second on the device are not known.
- Rates of 0.4, 2.4, 10 and 50 MSps with the channel up to 13.7 MHz off centre, a drift of 45 Hz a second, a clock 50 ppm off and roll-off 0.5 are in the tests.
- A synthetic look at 50 MSps with air-band voice, VDL2 at 136.65 MHz, both LRPT channels and DMR: each reaches its level, nothing else verifies. The live loop confirms both channels.
- **With VDL2 at 136.975 MHz in that look, VDL2 was not named**: at columns of 49 kHz the detector's track joins it to the LRPT carrier 127 kHz away, and its boxes take the LRPT label, verified. Not
  repaired: it is how the pipeline labels one track, not this waveform. It needs looks with finer columns, or a rule in the pipeline.

## Neighbours

- Orbcomm (branch `burst-orbcomm`, both sets of files side by side): 24 seeds at 12 and 25 dB, on its own channel and on the other's: 0 of 96 either way. To be repeated once both are merged.
- `noaa_weather_radio`, `lmr_analog_nbfm`, `air_band_voice`, `vdl2_136975`, `acars_vhf`: none either way (3 seeds at 12 and 25 dB), each moved to the other's channel.
- Look-alikes, 6 seeds each, none verified: QPSK and offset QPSK of 72,000 symbols/s with other bits, the same frames at 57,600, 70,000, 72,060 and 80,000, another rate-1/2 code, this code without a frame, on
  zeros and on a repeated byte, a carrier, noise.
- The library's negative sets for this id, slow ones included: every other id both ways and all hard sources, 152 passed.

## Capture plan (receive only, when a radio is available)

A VHF antenna with a view of the sky; 50 MSps or more centred at 125 or 150 MHz, so that the band is 12 MHz or more off centre; one second a minute for two hours. A pass lasts about ten minutes. Expected: one
carrier 115 kHz wide at 137.1 or 137.9 MHz, up to 3.4 kHz off. One second is enough to confirm.

## Tests run (NumPy)

- `tests/test_wf_meteor_m_lrpt.py` with the received frames, `tests/test_meteor_m_lrpt_scene.py`, library, registry: 63 passed.
- Every fast test of the suite whose name holds `meteor`, the two files above left out: 33 passed. The negative sets of `meteor_m_lrpt`, slow ones included: 152 passed.
- Channels, annotations, alternatives: passed. Emitters, live emitters, live order, live names: 71 passed.
- The emitters and live lists ran while the last change was made (all three channels are tried under a box that touches them); everything else ran after it.

## Owed

1. A real signal: none of the tests holds one. The stored look at 491 MSps covers the band; at 20 to 30 ms it can verify, not confirm.
2. The device tests (below), the whole fast suite, the complete negative sets, the synthetic set (three more captures: `synth_more` of `vhf_satellite_137`), the end-to-end and live lists.
3. The mode of 80,000 symbols/s: its marker of 8 bits in every 80 could verify a short look; confirming needs 16 s.
4. `python tools/dev/build_catalog_tables.py` for the generated tables of the catalogue.
5. At the merge with `burst-orbcomm`: `waveforms: [orbcomm, meteor_m_lrpt]` and both entries under `synth_more` in `vhf_satellite_137.yaml`.

    pytest -q tests/test_wf_meteor_m_lrpt.py tests/test_meteor_m_lrpt_scene.py
    pytest -q tests/test_stage_rows.py tests/test_stages_gpu.py tests/test_row_independence.py tests/test_negative_sets.py tests/test_tighten.py -k meteor

`NACW_LRPT_FRAMES=<the unpacked file>` turns the test on the received frames on.
