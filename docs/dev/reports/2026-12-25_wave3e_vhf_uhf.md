# Wave 3E: land-mobile, amateur and marine signals in VHF and UHF

Branch `wave3e-vhf-uhf`, from `main` `79a480e` (still `main` at hand-back). Not pushed. 2026-12-25. Pins that changed: `tests/data/wave3e_changes.md`. Scratch: `<scratchpad>/w3e/`.

**All seven waveforms of the list are built. One of them, P25 phase 1 from simulcast sites (CQPSK, "LSM"), is on the stored recordings, and it corrects labels we had wrong:** every P25 carrier of 851-869 MHz that we
called "C4FM" is CQPSK. That is 26 channels in five recordings. It also decodes three weak carriers that no earlier detector found, but file mode does not look for carriers that weak, so no box
that was open has a name now. The other six are proven on their own test transmitters and negative sets only; the voice detector also recognises the one real FM voice the
recordings hold, a weather station.

| id | highest level by design | reached | on a recording |
|---|---|---|---|
| `p25_phase1_lsm` | confirmed (network id's BCH code, CRC-16, Reed-Solomon) | yes | **yes, 29 channels** |
| `lmr_analog_nbfm` (CTCSS, DCS) | verified: speech carries no check | yes | no land-mobile voice; the weather station at 162.400 MHz as a check |
| `aprs_ax25_1200` | confirmed (CRC-16) | yes | no |
| `mdc1200` | confirmed (CRC-16) | yes | no |
| `ais` | confirmed (CRC-16) | yes | no |
| `ysf_c4fm` | confirmed (CRC-16) | yes | no |
| `dstar` | confirmed (CRC-16) | yes | no |
| `vhf_dsc_ch70`, `fleetsync`, `p25_phase2_tdma_inbound` | - | not built | - |

![Before and after](../../figures/wave3e_vhf_uhf.jpg)

*Top: 851.2-853.8 MHz of a stored N320 look with its boxes, and what each carrier was called before and after. Middle: 148-174 MHz of a stored X410 look, where nothing changed. Bottom: the power through the
frame syncs of one C4FM carrier and of the 13 CQPSK carriers of the first panel.*

## 1. What each one tests and reads

| | verifier: what is tested | bound | demodulator: proves | reads |
|---|---|---|---|---|
| `p25_phase1_lsm` | the 48-bit frame sync in the phase steps of 4800 sym/s; which modulation's waveform explains the syncs better; that it explains a quarter of their energy at least | that of `p25_phase1`: windows x 10 phases x 2 signs at the shares of outer and negative steps measured (10^-9.1 a window), spacings on the microslot grid | as `p25_phase1` | NAC, WACN, system, RFSS, site, channels, algorithm and key id |
| `lmr_analog_nbfm` | an FM carrier of constant envelope whose audio is voiced: 50 ms frames that repeat 75 to 330 times a second, at several pitches, sliding from one to the next | binomial tail of the voiced frames at 0.02 each (below 0.001 measured on audio that does not repeat), never below 10^-8 | nothing | CTCSS tone or DCS code, seconds keyed, deviation |
| `aprs_ax25_1200` | a flag and an AX.25 address field in 1200 / 2200 Hz tones: 12 characters of a call sign's alphabet, 2 wrong at most | 2^-8 x 1/2 x tail of 12 characters at 37 / 256: 10^-12.3 to 10^-8.9 a bit place | frame check, joint with flag and address | frames, class of report, hops |
| `mdc1200` | the 40-bit sync word, with or without its 24 bits of preamble, in 1200 / 1800 Hz fast FSK | V(40, e) / 2^40 or V(64, e) / 2^64 a sample; repeated blocks count once | CRC-16 behind the K = 7 code | kind of operation |
| `ais` | training and flag in 9600 bit/s GMSK, and a second flag where the message type ends | V(31, e) / 2^31 x lengths / 256 a sample | frame check | message types, class of station |
| `ysf_c4fm` | the 40-bit frame sync every 100 ms, 4-level FSK, wide or narrow | V(40, e) / 2^40 a sample, the next ones on its grid | CRC-16 of the frame information | frame, call and data type, deviation, route |
| `dstar` | the frame sync behind its bit sync, or the 24-bit pattern every 420 ms | V(39, e) / 2^39, V(24, e) / 2^24, on one grid | CRC-16 of the radio header, at the start or from its copy in the slow data | repeater or direct, data or voice, emergency, kinds of slow data |

What one event is worth, plainly:
- **An AX.25 frame**: check 16 bits (less log2 of the bit phases tried), flag and address field 31 to 42, less 13 for the places of a second: about 44 bits. One frame confirms. Any AX.25 at 1200 baud verifies; the label
  says APRS only when a frame has the form of an APRS report.
- **An MDC1200 burst**: about 65 bits when clean. One confirms.
- **An AIS burst**: about 39 bits. One confirms. A burst without a second flag at a length of its type counts nothing.
- **A DCS code**: 9 bits, however often it repeats: 104 codes, two polarities and 23 places are 4,784 of 2^23 words, less 2 bits for the timing. **A CTCSS tone**: 2 bits. Neither proves anything; both are reported as parameters of the channel.
- **A D-STAR pattern** alone never verifies. A transmission joined in its middle confirms only when a whole superframe carries a copy of the header.

**Why LSM is an id of its own.** I measured first what `p25_phase1` did with such a signal: `main` verified 1, 15, 17 and 18 of 20 records of the test transmitter at 3, 6, 10 and 20 dB and confirmed 0, 10, 17 and 17 (now: 20 of 20
confirmed at each), and on the recordings, at 16 dB and more, it confirmed all of them. Every one was called "C4FM". The two now share one engine (`nacw/core/p25/`: sync search, bounds, frame decoding) behind two detectors, and exclude each other: the frame sync is a known waveform in either modulation, and the one that explains
more of its energy decides.

No call sign, station identity, position, unit or talk-group number, text or audio is returned by any of the seven; the tests hold them to it. `p25_phase1` is older and still returns unit and group numbers.

## 2. Sensitivity and speed

SNR is the power of the transmitter's bursts over the noise in the reference bandwidth named, the noise white over the whole input. Each level is one ci16 recording with 40 trials side by side, 50 kHz apart, tuned 0.17 to 0.32 of the rate away, cut by the
pipeline's channelizer, stages on NumPy. "90 %" is the first level at which at least 36 of 40 did. Steps of 1 dB unless a range is given.

| waveform | reference | verified 90 %, 50 MSps | 491.52 MSps | confirmed 90 %, 50 MSps | 491.52 MSps |
|---|---|---|---|---|---|
| `p25_phase1_lsm` | 12.5 kHz | 3 dB (36) | 3 dB (39) | 4 dB (38) | 3 dB (38) |
| `p25_phase1`, for comparison | 12.5 kHz | 6 dB (40; 5 dB 31) | 6 dB (39; 5 dB 35) | 6 dB (40) | 6 dB (38) |
| `lmr_analog_nbfm` | 12.5 kHz | 8 dB (37; 6 dB 34) | 8 dB (38; 6 dB 29) | by design never | |
| `aprs_ax25_1200` | 12.5 kHz | 7 dB (36) | 8 dB (40) | 10 dB (38) | 10 dB (38) |
| `mdc1200` | 12.5 kHz | 5 dB (40) | 5 dB (40) | 5 dB (40) | 5 dB (40) |
| `ais` | 25 kHz | 5 dB (37) | 6 dB (39) | 8 dB (37) | 8 dB (36) |
| `ysf_c4fm` | 12.5 kHz | 5 dB (39) | 5 dB (40) | 5 dB (37) | 5 dB (40) |
| `dstar` | 6.25 kHz | 8 dB (37) | 8 dB (37) | 14 dB (40; 12 dB 35) | 14 dB (39; 12 dB 35) |

- The input rate makes no difference beyond the scatter of 40 trials.
- `mdc1200` finds nothing at 3 dB: the search for keyed carriers asks for 4 dB over the noise of 16 kHz.
- `dstar` confirms late because a transmission joined in its middle has only the header's copy in the slow data, 480 bits without error correction. With the header at the start it is as good as its sync.
- The two P25 waveforms and the voice detector were changed after this table was made (sections 3 and 6): on the test transmitter the counts at 12.5 kHz did not move (40 records a level, -1 to 30 dB for LSM, 6 to 10 dB for voice, APRS and MDC1200).
- LSM was tested with one to three sites up to 40 us apart, and with two sites 40, 60 and 80 us apart at 3, 6 and 10 dB: at least 7 of 8 decode at 20 dB. There is no equaliser.

**Time per emission**, device engine, 20 emissions in one call at 48 or 50 kSps, 20 dB, warm, best of five; the GPU was mine, the CPU was not:

| | stage 2 (ms) | stage 3 (ms) | record (s) |
|---|---|---|---|
| `p25_phase1` | 0.68 | 0.72 | 0.47 |
| `p25_phase1_lsm` | 0.86 | 0.81 | 0.47 |
| `lmr_analog_nbfm` | 1.22 | 0.41 | 1.20 |
| `aprs_ax25_1200` | 0.87 | 0.01 | 1.20 |
| `mdc1200` | 0.30 | 0.04 | 0.90 |
| `ais` | 1.42 | 0.02 | 0.40 |
| `ysf_c4fm` | 0.27 | 0.26 | 0.33 |
| `dstar` | 0.39 | 0.09 | 0.81 |

Both stages of all seven take a whole batch in one call. Flags, bit stuffing, octets and CRC of AX.25 and AIS, and every Viterbi decoder, run on the device. **What stays on the host at bit level**: Golay words and CRC of System Fusion (most of its
0.26 ms, half of the emission's time), CRC and slow data of D-STAR (at most 0.09 of 0.48 ms), CRC of MDC1200 (at most 0.04 of 0.34 ms), and for LSM the words `p25_phase1` always decoded there (most of 0.81 of 1.67 ms). I did not profile inside the stages: these are upper limits, the whole of stage 3.

## 3. The stored recordings

Twelve whole looks in file mode, device engine, final code, against `<scratchpad>/p17v/lfin`: the X410 looks of 4-496, 354-846 and 654-1146 MHz in both detector runs, four N320 looks that hold 851-869 MHz, and outside the bands FM 69-119 MHz and
2387-2487 MHz. 13,060 boxes. **No verified or confirmed label was lost, no level changed.** 682 boxes differ:

| boxes | change | why |
|---|---|---|
| 654 | confirmed `p25_phase1` -> confirmed `p25_phase1_lsm` (43 of them say so in the label; the others carry the record's bare label, and the waveform column says it) | the modulation read right |
| 1 | best guess "~.../P25 phase 1 C4FM" -> "~.../P25 phase 1 LSM" | its track's label |
| 26 | open box, `how` none -> contains (the P25 carrier at 769 MHz) | wave 3C, not mine |
| 1 | one box at 2472 MHz reads `~receiver_image` | phase 18I, not mine |

The third N320 look of the brief's kind (856.5-906.5 MHz) has no boxes in its first detector run; I used the second (`sweep_b`, 865 boxes): nothing changed.

**The gain: the right modulation on every P25 carrier of 851-869 MHz.** Cut directly from five recordings (four N320 looks of two days and one X410 look, 25 to 491.52 MSps), the frame syncs of 54 sightings on 26 channels:

| | sightings | share of the syncs' energy that C4FM's waveform explains | that CQPSK's explains | power between symbols / at symbols |
|---|---|---|---|---|
| 851-869 MHz | 54 | 0.67 to 0.72 | 0.91 to 0.98 | 0.05 to 0.10 |
| 464.55 and 769.22 MHz | 5 | 0.90 to 0.98 | 0.79 to 0.85 | 0.96 to 0.99 |

Why it is real:
- The two groups do not touch in any of the three figures, and both kinds stand in one X410 recording at the same time: it is not the receiver.
- 20 of the 26 channels appear in two to five recordings, always as CQPSK. All lie within 450 Hz of the 12.5 kHz raster.
- Each decodes: network ids pass their BCH code, and the control channel its CRC-16.
- What I cannot show is that several sites send at once. The signals are free of echoes (the symbols' phases stand at 0.99 of perfect coherence). "LSM" says which modulation, not how many transmitters.

One carrier, 855.2375 MHz at 16 dB on the X410, goes from verified to confirmed in the derived look of the tests; there the new detector reads 16 syncs where the old one read 10.

**What the open boxes are.** Of the open and best-guess boxes in my bands **none** is named now that was not named before:

| look | band | open, before = after | best guess | confirmed |
|---|---|---|---|---|
| N320 850-900 MHz | 851-869 | 362 | 999 | 91 |
| N320 814-876 MHz | 851-869 | 127 | 1,286 | 389 |
| N320 814-876 MHz, the later sweep | 851-869 | 126 | 499 | 130 |
| X410 654-1146 MHz (`x410` / `x410_rt`) | 851-869 | 10 / 26 | 0 / 0 | 0 / 33 |
| X410 4-496 MHz (`x410_rt`) | 138-144 | 13 | 0 | 0 |
| | 144-148 | 2 | 1 | 0 |
| | 148-174 | 151 | 45 | 0 |
| | 450-496 | 190 | 59 | 0 |

  (Boxes by their centre, so the counts differ by a few from the brief's.) The "best guess" boxes of 851-869 MHz are clock interference and spur combs, not `LMR_800MHz_trunked`: 1,286 of 1,286 on the look I opened. I searched every narrow peak of 16 recordings for all the land-mobile waveforms, box or
  no box, and then every channel of the raster (below): beyond the P25 carriers and a few DMR repeaters there is nothing in them that any of ours can find. In 851-869 MHz the peaks left are lines 1 MHz apart and a few steady ones about 855.5 MHz; in 443-446 MHz lines 67.5 kHz apart.
  What the rest of the open boxes are I did not look into, as the brief has it.

**Control.** The seven verifiers on every 12.5 kHz channel, box or no box, over the whole second:

| recording | band | channels | results below 10^-3 |
|---|---|---|---|
| X410 4-496 MHz | 150.8-174 MHz | 1,857 | voice on 162.400 MHz, the weather station, 5 of 15 frames voiced (10^-5.1), and on its two neighbour channels (point 2 below; fixed since) |
| X410 4-496 MHz | 450-490 MHz | 3,201 | none |
| X410 354-846 MHz | 450-512 MHz | 4,961 | none |
| N320 149.5-174.5 MHz | 150.8-173.9 MHz | 1,849 | none |
| N320 143.5-148.5 MHz | 144-148 MHz, 5 kHz apart | 801 | none |
| N320 814-876 MHz | 851-869 MHz | 1,441 | LSM on 43: the 13 known carriers, each heard on its neighbours too, **and three new ones** |

So 14,110 channels times seven verifiers gave no result that is not explained. (The first row ran before the change of point 2, which only refuses more.)

**Three carriers nobody had found.** At 856.7125, 857.1875 and 859.7125 MHz, 42 dB below the strongest carrier of the band and too weak for the spectrum's peak search:
- in the N320 look of 814-876 MHz all three confirm (33, 86 and 60 bits), with **one network code, another than that of the 13 strong carriers**, and their frames do not start when those of any strong carrier do: no product of them;
- 857.1875 MHz confirms in a second recording (847.5-872.5 MHz) with the same code; 859.7125 MHz verifies in that one and in a third (856.5-906.5 MHz), at 10^-9.3 and 10^-28.8;
- `p25_phase1`, of `main` and of this branch, finds none of them in any of four recordings. This is what the differential detector is for.

**File mode does not name them**: it looks for narrow carriers at peaks that stand 8 dB out of the spectrum, and these do not. A search of the raster inside covered columns would find them; I left the channel search as it is.

**What the recordings taught me, and the bounds I changed after seeing them:**
1. *LSM verified on a clock line.* At 444.065 MHz two "frame syncs" with 3 and 4 wrong bits gave 10^-5.1. The pipeline did not report it, because that band's record does not list the waveform. The sync's waveform explained 0.11 and 0.13 of their energy, and
   on the 54 real sightings 0.91 and more. New condition: at least 0.25. Genuine syncs of the test transmitter have 0.28 and more at 0 dB. The form of the bound is unchanged; the condition is not in the number. After: nothing on that recording, all P25 carriers kept.
2. *Voice verified beside its own channel.* The weather station verified, rightly, and so did the channels 12.5 kHz to either side of it. A carrier more than 7 kHz from the centre is no longer this channel's, and a weather channel's carrier is refused.

**Time.** My first version made the 491.52 MSps look of 4-496 MHz 33 s slower (94 and 96 s against 61 and 63 on `main`). The verifiers were not the cause: every waveform cut each narrow channel anew from a 6 MHz piece, 0.24 s a cut, although seven of
them ask for the same band. The cut is now kept for the next waveform at the same centre. Every cell of that look's three tables stayed equal. Whole runs in seconds, N320 814-876 MHz and X410 4-496 MHz (`x410_rt`):

| | `main` `79a480e` | first version | with shared cuts |
|---|---|---|---|
| N320, 61.44 MSps | 8, 7 | 7, 7 | 7 |
| X410, 491.52 MSps | 61, 63 | 94, 96 | 51, 50 |

The first two columns alternated under the quiet slot. The third is two single runs later, on a shared machine: **I did not repeat the paired comparison on the final code**, because the GPU went to the review. The look of 654-1146 MHz took 40 s and that of 354-846 MHz 58 s in the
same round (`x410_rt`).

## 4. Negative sets

- **Complete sets on NumPy** (`tests/test_negative_sets.py`, `tests/test_verifier_bounds.py`, `-m "slow or not slow"`), in three parts: every pair of waveforms with a new id on either side 673 passed; the new ones against the hard sources and noise 160 passed;
  the pairs of older waveforms and everything else 3,034 passed, 1 skipped. The first two parts ran on the final code (`03d228c`). The third began before the last code changes, none of which touches an older waveform. After `03d228c` only the channel search changed, which these sets do not use.
- **On the device engine**, `03d228c`: 1,212 passed in three parts (278, 396, 538). These are the cases with a new id, or with P25 or ATSC, whose code moved or changed. The other pairs of older waveforms were not run there.
- Before that, 6 trials a pair of my own on NumPy, stopped when I had what I needed; they found the faults below.
- 54 cases are new in the fast suite (`HARD_FAST`, `FAMILY_FAST`), the seeds that failed among them.

What they found, all fixed:
- **AIS took voiced speech for its training sequence** (7 of 60 records of FM voice): the training is a tone of 2400 Hz. A burst now counts only when it ends at a length its message type has. After: 0 of 1,040 trials on ten waveforms and eight hard sources.
- **The voice detector took FLEX for speech** (2 of 6): its idles jump between two repetition rates. A voice slides from one pitch to the next; three such slides are asked for now. After: 0 of 240 other FLEX records. Cost: 3 of 119 synthetic transmissions.
- **One fault in a waveform that was there before.** ATSC's demodulator on its own passed Reed-Solomon words that are constant but for a few bytes, in 7 of 8 records of AIS bursts. It refuses them now. Its verifier never verified them, so the pipeline did not show it.

Nothing was added to `HARD_LIMITS`. Two pairs are declared as the same signal instead (`overlaps`): FM voice and a weather station, and an MDC1200 burst inside FM voice with either. Only the channel tells the first two apart.

## 5. The pipeline and the suites

All on `05dcf2f`, the last commit that changes code; the commits after it hold this report and nothing else.

| | device engine / GPU | NumPy |
|---|---|---|
| fast suite, all files | 3,198 passed | 2,789 passed, 409 skipped |
| `test_real_captures.py`, `test_wideband_looks.py` | `batch-cupy-device`: 13 passed, the 100 MSps capture among them | `batch-numpy`: 12 passed, 1 skipped |
| synthetic set, 240 captures | `batch-cupy-device`: 1 passed | not run as a test (memory); the pins of the captures in my bands come from the legacy engine on NumPy |
| live loop (`tests/test_live_*.py`, `test_emitters.py`, `test_images.py`) | 168 passed; the 6 slow ones not run | in the fast suite |
| `tests/test_argus_*.py`, slow ones included | 72 passed | in the fast suite |

**Synthetic scene** (`tools/wave3e_scene.py`): three looks of 61.44 MSps, 27 emitters at 16 to 24 dB among the older ones, NumPy. 25 reach what they can at their own channel and nothing verifies as anything else. The two missing, both voice, have no box: the scene's truth writer dropped them at a column's edge,
as in wave 3D, and the verifier finds both when asked. An MDC1200 burst inside a voice transmission shows as its own event with its own times, and the channel is listed as both.

**Synthetic set**: 240 captures now, the 219 as before (the 30 of waves 3C and 3D made again here, equal byte for byte) and 21 new. No label is wrong; 18 of the 21 are confirmed, two of the three voice captures verified, the third (12 dB) stays a candidate.

**Changes outside the new files** (please look at the first two as changes of their own):
- `nacw/core/p25/`: the engine of `p25_phase1`, moved out of its stage files, so most of that diff is a move. New in it: the two waveforms of the sync, `min_fit`, and the search the demodulator makes on its own is now the verifier's.
- `nacw/pipeline/emitters.py`: cuts and narrow pieces shared between waveforms (section 3), which every wide look goes through; six ids in `PEAKS`; `RIDERS`: MDC1200 is searched on every narrow peak and what it is found on is searched on. File mode only.
- `nacw/pipeline/boxes.py`: analogue voice names its variant in the label without a check (`names_variant`); the record's label alone would not say what was found.
- `nacw/pipeline/live_emitters.py` (three table rows), `scheduler.py` (three ids in the sweep list), `nacw/integrations/argus/follow.py` (five colour classes): files of package 19L and of the plug-in.
- `nacw/core/dsp/dqpsk.py`: the differential detector, moved from phase 2's verifier.
- `nacw/stage3_demod/waveforms/atsc_tv.py`: one condition (section 4).
- Records: `waveforms:` lists of `lmr_vhf_high`, `lmr_uhf_450`, `lmr_800_trunked`, `public_safety_700`, `murs_151`, `frs_gmrs`, `amateur_2m`, `amateur_70cm`, `ais`. No matched field was touched.
- `tests/data/wideband_truth.csv`, `wideband_ceiling.csv`: the 24 and 80 P25 entries of 851-869 MHz renamed; bounds and bits there are still the old stages'.

## 6. Catalogue

No constant I used turned out wrong. Settled from a second source and taken off the `unverified` lists: MDC1200's CRC (mdc-encode-decode), D-STAR's code generators (MMDVM). My D-STAR interleaver and scrambler equal MMDVM's tables in all 660 places.
**One thing differs from what the record says**: the spectrum of three real CQPSK carriers is wider than the standard's raised cosine of roll-off 0.2, near one of roll-off 1. The test transmitter sends both. Still open: Gaussian BT of D-STAR (0.35 and 0.5 are both sent and read), deviations of MDC1200 and APRS, the slots of AIS beyond their grid.

## 7. What got worse

- `p25_phase1` no longer takes CQPSK signals, so anything that asks for that id alone (a script, a saved list) finds nothing in 851-869 MHz.
- Every candidate of the land-mobile records runs two to four more verifiers (section 3 for what that costs).
- An existing `NACW_SYNTH_DIR` needs the 21 new captures: `nacw synth --out <dir> --more-only --draws 3 --dur 1.0 --snr 10 30 --seed 1`.
- At 1 dB one C4FM record in twenty is called CQPSK.

## 8. Not finished

- The three weak LSM carriers of section 3 are not found by the pipeline, only by a search of every channel.
- Nothing but LSM is proven on air as what it is meant for.
- `vhf_dsc_ch70`, `fleetsync`, `p25_phase2_tdma_inbound`: not started.
- Voice on marine and amateur channels is not tried: the records of those bands do not list the land-mobile id, and the catalogue has ids of its own for them. A voice inverted for privacy is speech to the verifier or not, untested.
- FX.25, System Fusion's data channel, D-STAR's fast data and MDC-600 are not read. Bit errors in AX.25 and AIS frames are not corrected.
- `row_bytes_factor` was set from 20 rows with one or two transmissions each; a cut full of short ones holds more.
- The live loop was tested with the waveforms registered, not on a live stream that holds one, and does not search for MDC1200 by channel.

## 9. Capture plan

50 MSps or more, the band of interest 5 MHz or more from the tuned frequency and inside the inner nine tenths of the look, the strongest carrier not clipping. Repeat what passes once with another tuning.

| waveform | where (US allocations) | look | how long | a pass |
|---|---|---|---|---|
| `p25_phase1_lsm` | 769-775 and 851-869 MHz | 61.44 MSps at 842 MHz (9 to 27 MHz above centre) | control channels are always on: 2 looks of 2 s | confirmed as LSM on a 12.5 kHz channel, with the same network code in both. Of interest: a place between two sites, where echoes would show |
| `lmr_analog_nbfm` | 151-162, 451-470 MHz | 50 MSps at 170 MHz; 61.44 MSps at 478 MHz | push-to-talk: 30 min of the live loop in business hours | verified on a channel with one tone or code in every transmission. Then listen to one, once, to be sure |
| `mdc1200` | the same channels | the same | the same | one burst confirms, at the start or end of a transmission that verifies as voice |
| `aprs_ax25_1200` | 144.39 MHz | 50 MSps at 160 MHz (15.6 MHz below centre) | 10 min of the live loop, or 20 looks of 2 s | one frame confirms; the same packet again a second later from a digipeater |
| `ais` | 161.975 and 162.025 MHz | 50 MSps at 180 MHz (18 MHz below centre) | a coast or a navigable river: 10 looks of 2 s | one burst confirms; bursts on both channels, starting on the 26.67 ms grid |
| `ysf_c4fm`, `dstar` | 144-148 and 440-450 MHz | 50 MSps at 160 MHz; 61.44 MSps at 465 MHz | repeaters key now and then: 1 h of the live loop in the evening | one frame confirms System Fusion; D-STAR from the start of a transmission, or 0.85 s inside it |

What would count against us: a P25 carrier whose two shares lie close together; a voice label on a channel where nobody can hear speech; System Fusion or D-STAR carriers 15 dB above the noise that verify and never confirm.
