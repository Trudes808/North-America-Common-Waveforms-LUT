# Wave 3D: civil aviation in the VHF air band and in 960-1215 MHz

Branch `wave3d-aviation`, from the wave-3C head `b09b6d1`, `main` `635d513` (3C and 20A) merged. Not pushed. All final runs are on the merged tree unless a line says otherwise. 2026-12-24. Pins that changed: `tests/data/wave3d_changes.md`. Scratch: `<scratchpad>/w3d/`.

**Seven waveforms are built. One of them, DME, is on the stored recordings:** aircraft interrogating at 1096 MHz (N320) and 1060 MHz (X410) are verified emitters in file mode, and at 1102 MHz (N320) the verifier finds them but file mode does not look,
because no detector box reaches that channel (section 3). The other six are proven on their own test transmitters and negative sets only. **The recordings hold no air-band voice, no ACARS, no VDL2, no Mode A / C, no Mode S and no UAT that these receivers can find.**

| id | highest level by design | reached | on a recording |
|---|---|---|---|
| `air_band_voice` | verified (speech carries no check) | yes | no |
| `ssr_mode_ac_reply_1090` | verified (a reply carries no check) | yes | no |
| `dme` | verified (pulse pairs carry no check); a beacon's Morse letters are read when the look is long enough | yes | **yes, aircraft interrogators** |
| `acars_vhf` | confirmed (block check, CRC-16) | yes | no |
| `vdl2_136975` | confirmed (Reed-Solomon, AVLC frame check) | yes | no |
| `uat_978_ground_uplink` | confirmed (six Reed-Solomon blocks) | yes | no |
| `ssr_interrogation_1030` | confirmed for Mode S to everybody (24-bit parity); verified for the rest | yes | no |
| `tacan` | - | left out: no beacon was found, so no train to show reference bursts | - |

![Before and after](../../figures/wave3d_aviation.jpg)

*Two bands of stored X410 looks with every box and every verified emitter, before and after, and all DME pairs of the three channels that verify. Top: 118-137 MHz, nothing gained. Middle: the DME channel at 1060 MHz.
Bottom: the power behind the matched filter around every pair, the first pulse at 0; the dotted lines are 12 us apart.*

## 1. What each one tests, proves and reads

| | verifier: what is tested | bound | demodulator |
|---|---|---|---|
| `air_band_voice` | a steady carrier within 9 kHz of the channel's centre; sidebands that mirror each other in 300-2500 Hz; nothing beyond the voice band; a level that rises and falls | binomial tail over 44 audio bands of 50 Hz: is the in-phase power larger than the quadrature power? A fair coin for noise around a line and for lines beside a line | nothing to prove; channel, carrier offset, seconds keyed, modulation |
| `ssr_mode_ac_reply_1090` | pulses of 0.45 us, F1 and F2 20.3 us apart, the others on the 1.45 us grid, X empty, equal, alone | against pulses at random instants: (j + 1) a (12 a)^j a reply with j pulses, a = 0.36 / 20.3, over every pulse | counts of replies, of equal ones in a row, of codes that could be an altitude, of SPI |
| `dme` | pairs of equal 3.5 us pulses at the spacing the channel plan gives (12, 30, 36 us), on the 1 MHz channel's centre, at irregular instants | n c^k / k!, c = pairs seen at all other spacings of 8 to 60 us (at least one assumed), n = spacings asked | sender (interrogator or beacon, X or Y), pairs a second, spacing; a beacon's letters |
| `acars_vhf` | carrier, 2400 bit/s MSK of 1200 / 2400 Hz, SYN SYN SOH, characters of odd parity to ETX or ETB | 24 bits within 2 errors x tail of the parity, over every sample | block check, joint: about 35 bits a block; blocks by kind |
| `vdl2_136975` | 16-symbol unique word in D8PSK at 10,500 symbols/s, header check and reserved bits | the larger of (1 - rho^2)^15 and 2^-45, 8 bits of header, samples x 17 offsets | descrambling, RS(255,249) with untransmitted octets, AVLC frame check; frames by direction and type |
| `uat_978_ground_uplink` | sync `153225B1D` at the start of a burst of 4452 bits, bit rate, deviation | 667 / 2^36 for 52 places a burst; two syncs anywhere otherwise | six RS(92,72) blocks; slot, TIS-B site id, information frames by type |
| `ssr_interrogation_1030` | Mode A / C: P1, P3 (8 or 21 us), P2, P4 in place; Mode S: P1 - P2, P6 of 16.25 or 30.25 us keyed by 180 degrees at 4 Mbit/s, silence around them | random instants (n! (0.44 / 24.5)^n x 2); tail of 56 or 112 phase changes, capped at 10^-12 | parity of messages to the address of all ones |

What one event is worth, plainly:
- **A Mode A / C reply** of four pulses between the frames: 10^-3.8, before the places searched. One does not verify, two do, one of eight pulses does. Equal replies in a row are reported and count for nothing: whatever repeats a pattern repeats it whole.
- **A DME pair**: 10^-1.7 in a quiet channel. Three pairs verify one channel; five or so are needed when a wide look searches 180 to 250 channels.
- **An all-call or a broadcast at 1030 MHz** has a parity over a known address: 24 bits. **An addressed interrogation has none**: whatever is received fits some address. It is counted, and no address is worked out.
- Air-band voice: any speech-like double-sideband AM on an air-band channel verifies. That is what the waveform is; the pair is declared in `HARD_LIMITS`.

No address, squawk code, altitude, registration, flight number, label, text, position or audio is returned by any of the seven; the tests hold them to it.

## 2. Sensitivity and speed

SNR is the power of the transmitter's bursts over the noise in the reference bandwidth named. One ci16 recording a level, trials side by side on the raster or, on fixed channels, one after the other, tuned 0.05 to 0.3 of the rate away, cut by the pipeline's
channelizer. Steps of 1 dB (voice, VDL2: 2 dB). "90 %" is the first level at which at least 90 % did, from which on it stayed there.

| waveform | reference | trials a level, 50 / 491.52 MSps | verified 90 %, 50 MSps | 491.52 MSps | confirmed 90 %, 50 MSps | 491.52 MSps |
|---|---|---|---|---|---|---|
| `air_band_voice` | 8 kHz | 40 / 40 | 16 dB (39/40; 12 dB 38, 14 dB 35) | 16 dB (36/40) | by design never | |
| `ssr_mode_ac_reply_1090` | 3 MHz | 20 / 12 | 9 dB (18/20) | 10 dB (12/12; 9 dB 10) | by design never | |
| `dme` | 0.5 MHz | 15 / 40 | 4 dB (15/15) | 4 dB (37/40) | by design never | |
| `acars_vhf` | 8 kHz | 40 / 40 | 8 dB (40/40; 6 dB 35) | <= 6 dB (39/40) | 9 dB (38/40) | 9 dB (36/40) |
| `vdl2_136975` | 16.8 kHz | 18 / 18 | 14 dB (18/18; 10 dB 17, 12 dB 16) | 10 dB (17/18) | 16 dB (18/18) | 20 dB (18/18; 18 dB 16) |
| `uat_978_ground_uplink` | 1.3 MHz | 24 / 20 | 7 dB (24/24) | 7 dB (18/20) | 7 dB (24/24) | 7 dB (18/20) |
| `ssr_interrogation_1030` | 6 MHz | 20 / 12 | 8 dB (19/20) | <= 7 dB (11/12) | 8 dB (19/20) | 8 dB (12/12) |

These counts were made with the host engine (NumPy); the device engine gives the same results on the parity tests (section 5). The input rate makes no difference beyond the scatter of so few trials.

**Time per emission**, stages 2 and 3, 50 MSps, 20 dB: device engine, warm, 15 in one call: `air_band_voice` 3.4 ms, `acars_vhf` 2.4, `vdl2_136975` 3.1, `uat_978_ground_uplink` 5.1, `dme` 6.4, `ssr_mode_ac_reply_1090` 9.2, `ssr_interrogation_1030` 11.7. The GPU was mine, the
CPU was not.

## 3. The stored recordings

Whole runs in file mode, device engine, final code, against `p17v/lfin`: the two X410 looks of the brief and the look of 654-1146 MHz, each in both detector runs; outside the two bands FM 73-123 MHz, 856.5-906.5 MHz and 2387-2487 MHz. Nine runs, 7,554 boxes. **No label and no level was lost or
changed.** Nine boxes differ (`how` none -> contains): the P25 carrier at 769 MHz that wave 3C already lists. Of my waveforms one emitter is new: DME at 1060 MHz. On the pinned 1090 MHz recording (888 boxes) one more: DME at 1096 MHz; its boxes are as pinned. Of 118-137 MHz I also ran the final verifiers of voice, ACARS and VDL2 on all 760 channels of the X410 look and of the
N320 look of 117.5-137.5 MHz over their whole second, whether a box lay there or not: none verifies, none comes near.

**The one gain: DME, and why it is real.**

| recording | channel | pairs | instants (s) | spacing (us) | carrier from the channel | chance count | bound: channel / with the channels searched |
|---|---|---|---|---|---|---|---|
| N320, 1078-1102 MHz, 2026-11-03 | 1096 MHz | 5 | 0.422, 0.432, 0.920, 0.936, 0.972 | 11.8, 12.2, 11.9, 12.3, 11.9 | -5 kHz | 0.02 | 10^-9.9 / 10^-8.6 (23) |
| N320, 1079-1103 MHz, 2026-11-10 | 1102 MHz | 4 | 0.159, 0.184, 0.459, 0.519 | 12.0, 11.8, 11.8, 12.4 | -4 kHz | 0.02 | 10^-7.6 / 10^-6.2 (23) |
| X410, 654-1146 MHz, 2026-11-16 | 1060 MHz | 5 | 0.030, 0.055, 0.518, 0.526, 0.562 | 12.3, 12.2, 12.2, 11.8, 11.9 | -8 kHz | 0.07 | 10^-7.5 / 10^-5.3 (179) |
| X410, 954-1446 MHz, 2026-11-16 | 1060 MHz | 3 | 0.158, 0.656, 0.713 | 12.1, 11.8, 12.1 | +7 kHz | 0.02 | 10^-5.3 / 10^-2.9 (252): **not verified** |

- The channels are found by the search; that the pulses' own carriers then lie within 8 kHz of a whole megahertz is no part of the bound. Any carrier up to 90 kHz off would have passed.
- On 1096 and 1060 MHz every pulse of 13.4 dB and more in the whole second belongs to such a pair.
- 1060 MHz carries them in both X410 recordings, taken with different tunings: no image, no spur. File mode verifies it in the first with the native detector boxes; with the boxes of the live geometry (`x410_rt`) no box reaches 1060 MHz, so it is not
  looked for there. **So the brief's test "the same emitter in both detector runs" is not met**, for want of a box, not of a signal; the second recording stands in for it.
- 1025-1150 MHz is where aircraft interrogate X channels at 12 us. No pair turns up on the ground beacons' channels (962-1024, 1151-1213 MHz), as one expects of an antenna without line of sight to a beacon.
- Control: the same bound and conditions at nine spacings nobody uses (15, 18, 21, 24, 27, 33, 40, 44, 48 us) on every DME channel of the four recordings, 4,293 tests: none reaches 10^-4 and one 10^-3 (4 allowed). At the real spacings the four best values
  of all channels are the four rows above, all at 12 us; next come two channels with two pairs each (10^-3.6).
- Weak points: the pulses read 2.3 to 3.0 us wide where 3.5 +- 0.5 is the rule (the reading falls short by about half a microsecond at 10 to 15 dB on the test transmitter as well), and on 1102 MHz eight pulses of 11.5 dB and more have no partner.
- **The bound was changed after I had seen these pairs.** My first form multiplied by the three spacings once a pair instead of once: stricter than the union bound asks. With it 1096 and 1102 MHz verified and 1060 MHz did not. The looser, correct
  form let sweeping clocks and half-lost pulse trains through (5 of 1,500 trials), which the stricter one had hidden; the conditions "stands out ten times" and "silence beside the pulse" stop them. And the control above, in its first run, had one
  false find at 33 us on a recording (10^-17): a clock that sweeps through the channel. The last condition, a carrier that stands still within the pulse, came from that; its limit is the reading error on the test transmitter. The four finds pass it.
- For the 30 and 36 us spacings this family of clocks stays the nearest danger. No find rests on them.

**What the open boxes are.** Not one open box in the two bands got a label. Counted on `p17v/lfin` and on my runs, the numbers are the same:

| look | detector run | open boxes, before = after | already named as a clock or the receiver |
|---|---|---|---|
| 4-496 MHz, 118-137 MHz | `x410` / `x410_rt` | 0 / 122 | 0 / 34 |
| 954-1446 MHz, 962-1213 MHz | `x410` / `x410_rt` | 61 / 124 | 10 / 3 |
| 654-1146 MHz, 962-1146 MHz | `x410` / `x410_rt` | 13 / 64 | 1 / 63 |

  In 118-137 MHz the 49 carriers that stand for 0.3 s and more on the X410 look and the 13 on the N320 look of 117.5-137.5 MHz all have sidebands that do not mirror each other: unmodulated lines, many of them 34.2 kHz or 500 kHz apart, and a few that wander. In 962-1213 MHz the open boxes are
  5 to 330 MHz wide in most cases and hold no DME pairs in number; what they are I did not look into, as the brief has it. The two boxes at 1090 MHz hold neither Mode S nor Mode A / C.

**Mode S on the recordings.** `mode_s_adsb_1090` was run on all four recordings that hold 1090 MHz, over their whole second: 26 to 43 places look like a preamble, none has a valid data block, nothing verifies. The strongest half-microsecond in any of them is
10.3 to 10.9 dB over the median, which is what noise reaches in eight million samples: there is no 1090 MHz signal for it to decode. The handful of boxes at 1090 MHz is not Mode S.

**Added time** in file mode, whole runs on the device engine, once, against the stored 17V runs of another day (a rough figure): 654-1146 MHz 24.4 s against 22.2 and 39.4 against 38.8; 954-1446 MHz 18.9 against 17.8 and 24.9 against 21.1; 4-496 MHz 51.5 against 51.2 and 66.9 against 69.6; the three
looks outside the bands no more than before. So 1 to 4 s where 960-1215 MHz is in the look. The channel search alone took 5.6 s and 4.1 s.

## 4. Negative sets

- **Complete sets on NumPy** (`tests/test_negative_sets.py`, `tests/test_verifier_bounds.py`, `-m "slow or not slow"`, run in seven parts): 3,034 passed, 1 skipped. Every target against noise, every other waveform's frames and the hard sources, the new ones on both sides.
  This was before 20A was merged, which touches no stage. 863 of these cases have a new id or `uat_978` in them; the 79 with VDL2 and the 123 with DME were repeated after the last change to each: all passed.
- **On the device engine**: the 863 cases with a new id or `uat_978` in them: 863 passed. The other 2,172 were not run there: they touch no line this branch changed, and on NumPy they pass.
- **Audit** (`tools/audit_false_positives.py`'s own trials at 10 and 30 dB, and four to six pieces of every other waveform at 25 dB), NumPy: `air_band_voice` 35 of 1,468, all on "AM" (declared); `ssr_mode_ac_reply_1090` 0 of 900; `dme` 0 of 1,504 (before its last two conditions; the three sources these are
  about again after them: 0 of 240 and 0 of 180); `acars_vhf` 0 of 1,498; `vdl2_136975` 0 of 1,150; `uat_978_ground_uplink` 2 of 1,150, both frames of `uat_978` that hold uplinks (declared); `ssr_interrogation_1030` 5 of 1,150, all 802.11b, fixed since (0 of 100 on the six nearest sources, and in the sets above).
- 1 pair added to `HARD_LIMITS`: air-band voice on "AM". 49 cases are now in the fast suite (`HARD_FAST`, `FAMILY_FAST`).

What the family and the hard sources found in my own first forms, all fixed: voice took keyed SAME tones on AM for syllables; DME took a clock that sweeps every 36 us and a pulse train of 36 us for pairs; the 1030 MHz verifier found Mode S interrogations in 802.11b
frames (5 of 5) until it asked for silence around the pulses. No fault turned up in a waveform that was there before.

## 5. The pipeline and the suites

| | device engine / GPU | NumPy |
|---|---|---|
| fast suite, all files | 2,966 passed | 2,593 passed, 373 skipped |
| parity of the new stages, device against NumPy (`test_stages_gpu.py`, `test_grouped_ladder.py`, `test_narrowband_rows.py`, `test_stage_rows.py`, the scene, the new `test_wf_*`) | 254 passed, before the last changes to DME and VDL2; the DME part again on the final code: 39 passed | - |
| `test_real_captures.py`, `test_wideband_looks.py` (nine captures, four derived looks, the older pinned checks) | `batch-cupy-device`: 22 passed, the 100 MSps capture among them | `batch-numpy`: 18 passed, 4 skipped (no GPU) |
| synthetic set, 219 captures | `batch-cupy-device`: 1 passed (it failed once: one pair more in 1,438 on the device than on the host; hence the rounding) | not run as a test (memory); the pins of the 42 captures in the two bands come from the legacy engine on NumPy |
| live loop (`tests/test_live_*.py`, `test_emitters.py`, `test_images.py`) | 174 passed | 171 passed, 3 skipped |
| `tests/test_argus_*.py` | 72 passed | 56 passed, 16 skipped |

**Synthetic scene** (`tools/wave3d_scene.py`; `tests/test_wave3d_scene.py` keeps two small ones at 50 MSps): three looks at 17 to 24 dB, 25 emitters, NumPy. 24 reach what they can at their own channel, nothing verifies as anything else. The one missing (voice at 121.9 MHz) has no box: the scene's truth writer dropped it at a column's edge, and file mode does not look where nothing was detected. One ACARS track keeps the voice record's
best guess, because its box is centred on the next channel; the box with the message in it is confirmed ACARS.

**Synthetic set**: `nacw synth` makes 219 captures now, the 204 as before and 15 from the new transmitters. None is labelled wrong; ACARS, 1030 MHz and UAT uplinks (3 each) and two of three VDL2 captures are confirmed, the third VDL2 (12 dB) and Mode A / C (3) verified. The older DME and
1030 MHz recipes go from candidate to verified. The older ACARS, VDL2 and voice recipes send no real frames (or no syllables) and stay candidates, rightly.

**A transmitter that could not be repeated, found in review and fixed.** The Mode A / C transmitter walked through its pulses as a set of strings and drew each pulse's place and level on the way. Python orders such a set anew in every process, so a second run
of `nacw synth` made other samples, and the review's fresh set missed the pins of the three Mode A / C captures. The pulses are taken in order of their place now; the three captures are remade and only their rows pinned anew (labels and levels as before). `tests/test_synth_reproducible.py`
compares every transmitter and every recipe between two processes with different hash seeds: no other has the fault. Figures of this report made with the old transmitter (sections 2 and 4) were not repeated, except the negative cases with it.

**Changes to shared code** (please review the first as one of its own):
- `nacw/pipeline/emitters.py`: `_pulsed`, a search over the fixed channels of DME, secondary radar and UAT in every box, however short, over the whole recording. `mode_s_adsb_1090` and `uat_978` are searched this way too. The three air-band waveforms join `PEAKS`, on the 25 kHz raster.
- `nacw/core/dsp/uat.py`: the front end and sync search of `uat_978`, moved out of its stage-2 file unchanged so that both UAT ids use them.
- `nacw/synth/waveforms/_base.py`: the synthetic speech, moved from the weather-radio transmitter.
- `nacw/pipeline/live_emitters.py` (three table rows) and `nacw/integrations/argus/follow.py` (two colour classes): files of package 19L and of the plug-in.
- `docs/ANNOTATIONS.md`: what the seven put into a labelled file. `nacw/core/annotation.py` needed nothing.
- `tools/audit_false_positives.py`: symbol rates and periods of the new ids; `tools/wave3c_scene.py`: a name argument.

## 6. Catalogue

No constant I used turned out wrong. Read in a second source for this package: ACARS keying, sync and check (acarsdec), VDL2 word, header code, scrambler, block layout, frame check (dumpvdl2), uplink parity (pyModeS; my encoder and its decoder agree on all addresses tried), UAT words and
blocks (dump978). Still open: which part of VDL2's raised cosine is the transmitter's (both ways are read: the root filter is tried when the flat one fails); ARINC 618 itself; TACAN's reference groups; the 1350 pairs a second of a DME identification rest on the AIM's "1350 Hz tone".

## 7. What got worse

- Every candidate in the two bands runs one to three more verifiers, and every wide look that reaches 960-1215 MHz the channel search (section 3).
- The three older UAT captures of the synthetic set show 0.965 instead of 0.99: the label now comes from the uplinks' own boxes.
- An existing `NACW_SYNTH_DIR` needs the 15 new captures: `nacw synth --out <dir> --more-only --draws 3 --dur 1.0 --snr 10 30 --seed 1`.

## 8. Not finished

- Counts in this report that were made before the last edit of a verifier say so. That edit (`8858084`) only rounds a printed count and ends DME's bound at 10^-300.
- Nothing but DME interrogations is proven on air. No DME beacon, so no identification either.
- The live loop does not search the pulse channels (`_pulsed` is file mode only): there DME, radar and UAT are tried on the boxes stage 1 gives them. The air-band waveforms are searched for in the live loop, tested only with the waveforms registered.
- Boxes over DME pairs keep their label. One pair in a box is worth 10^-1.7; the find stands in `lut_emitters.csv` and in the annotations' list of emitters.
- Overlapping Mode A / C replies are not taken apart. ACARS corrects no errors. Offset carriers of one air-band channel are taken as the two strongest lines, not named as a site.
- The demodulators of the new ids decode row by row on the host; their verifiers are batched.

## 9. Capture plan

50 MSps or more, the band of interest 5 MHz or more from the tuned frequency and inside the inner nine tenths of the look, the strongest carrier not clipping. Repeat what passes once with another tuning.

| waveform | where (US allocations) | look | how long | a pass |
|---|---|---|---|---|
| `air_band_voice` | 118-137 MHz; continuous weather and information broadcasts are the easy ones | 61.44 MSps at 150 MHz (13 to 32 MHz below centre), VHF antenna outdoors | 5 looks of 2 s for the continuous ones; 20 min of the live loop for the rest | verified on a 25 kHz channel in two looks; a second look at another tuning gives the same channel and carrier offset. Then listen to one, once, to be sure |
| `acars_vhf` | 129.125, 130.025, 130.45, 131.125, 131.55, 131.725 MHz | the same look | 10 looks of 2 s, or 10 min of the live loop | one block with the right check confirms |
| `vdl2_136975` | 136.65-136.975 MHz | the same look | the same | one frame confirms. Bursts that verify at 20 dB and never confirm would point at the transmit filter |
| `dme` (aircraft) | 1025-1150 MHz | 61.44 MSps at 1060 MHz, then at 1115 MHz | 10 looks of 2 s | verified 12 us pairs on a whole megahertz; more pairs than here with an antenna that sees the sky |
| `dme` (beacon) | 962-1024 and 1151-1213 MHz | 61.44 MSps at 1000 MHz | one look of 2 s for the pairs; one of 40 s at 10 MSps around the channel for the letters | 700 pairs a second and more; the letters of a published facility |
| `ssr_mode_ac_reply_1090`, `mode_s_adsb_1090` | 1090 MHz | 50 MSps at 1075 MHz | 10 looks of 2 s: a radar's beam passes every 4.8 to 12 s | Mode S confirms; Mode A / C verified with runs of equal replies 2 to 5 ms apart |
| `ssr_interrogation_1030` | 1030 MHz | 50 MSps at 1045 MHz | the same; needs line of sight to a radar or an aircraft near by | an all-call confirms |
| `uat_978_ground_uplink` | 978 MHz | 50 MSps at 990 MHz | 5 looks of 2 s: a station sends every second in its slots | one frame confirms; the same site id and slots in every look |

What would count against us: DME pairs whose carriers do not lie on whole megahertz, or that move with the tuning; a voice label on a carrier nobody can hear speech on.
