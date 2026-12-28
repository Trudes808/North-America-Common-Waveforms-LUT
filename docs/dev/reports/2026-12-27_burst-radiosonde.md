# Radiosondes at 400.15 to 406 MHz: Vaisala RS41 and Graw DFM (2026-12-27)

Two new ids on the record `radiosonde_403`. NumPy only: the device runs are owed (last section).

| id | verified by | confirmed by | verifies / confirms down to (transmitter, 10 kHz) | on received signals |
|---|---|---|---|---|
| `radiosonde_rs41` | 64 known bits: the header, or a stretch of the filler that ends a plain frame | CRC-16 of the frame's blocks, two blocks | 3 dB / 6 dB (one of 40 missed) | 33 of 33 frames in 32 s; 60 of 61 in 60 s (the 61st is cut off by the end) |
| `radiosonde_dfm` | 16-bit sync in Manchester code, and codewords or three syncs | Hamming (8, 4) on all 33 codewords of one frame | 3 dB / 3 dB (one of 40 missed) | 267 of 267 whole frames in 60 s |

The received signals are two public recordings of an RS41 and one of a DFM-09 (below). They were read in memory and nothing but the counts here was kept.

## Sources

| Constant | From |
|---|---|
| RS41: 400.15-406 MHz, GFSK, 4800 bit/s, deviation 4.8 kHz peak to peak, EN 302 054 | Vaisala RS41-SG / RS41-SGP data sheets. Read as a search summary of them: the file did not open today |
| RS41: header, whitening (64 octets), 48 parity octets, frame type, 320 / 518 octets, blocks with length and CRC-16 | RS41_Decoding (description), sondedump (MIT, found independently), rs1729/RS (GPL, cross-check through the catalogue only) |
| RS41: RS(255, 231), 0x11D, first root 0, two codewords interleaved; CRC-16 0x1021 from 0xFFFF | sondedump and rs1729/RS. A recording bears it out: 31 whole frames, both codewords without an error |
| RS41: 320 alternating bits before the header | RS41_Decoding only, and seen on the recording (alternation 1.00 from 320 bits before the header on, 0.26 before that) |
| RS41: block kinds 0x82, 0x83 of newer firmware | rs1729/RS only (**one source**), not seen |
| DFM: GFSK, below 12 kHz, 20 kHz steps | Graw DFM-17 data sheet |
| DFM: 2500 chips/s, Manchester, sync 0x45CF, 280 bits, interleaving 7 and 13, Hamming (8, 4) | sondedump and rs1729/RS; their parity checks are written differently and span the same code (a test holds that) |
| DFM: deviation | **not published**; 0.8 to 4.5 kHz is accepted, the transmitter uses 2.4 kHz |

No code or table was copied out of a GPL project. The whitening table was checked against itself: from octet 24 on every octet is the XOR of those 10, 12, 14 and 16 before it.

## The bounds

`radiosonde_rs41`: V(64, e) / 2^64, at most 6 bits wrong, 7 tiers charged; N = samples (8 a bit) x 4 words x 2 polarities; Poisson form over frames. One clean header in 1.75 s: 10^-12.7. The alternating bits and
the cadence count nothing. Integrity: 16 bits for each block, less log2 C(blocks tried, passed), less 1 where Reed-Solomon was a second try. Sync, parity and the fact that the code corrected are not counted. One
block of five in two tries is 12.7 bits, two are 27.7: two confirm.

`radiosonde_dfm`: the weaker of two. Random chips: V(32, e) / 2^32 (at most 3 wrong) x V(n, f) / 2^n for f equal pairs. Another Manchester sender, whose pairs are opposite for free: V(16, e) / 2^16 x the chance of
the codewords. Integrity: 4 bits for each different value among the 33 codewords, 0 and 15 not counted, less the corrected bits: 7 to 13 values a frame on the received DFM-09.

What a constant gives:

| Content | RS41 | DFM |
|---|---|---|
| zeros or any constant for a whole frame, no sync | nothing found | nothing found |
| the right header, zeros behind it | verified, 0 bits (a codeword of one value is refused) | one frame: not verified; five: verified by five syncs, 0 bits |
| the right header, every block constant with a right CRC | verified, 0 bits (constant blocks are not counted) | - |
| alternating bits | nothing (a tone) | all are codewords: 0 bits (at most two values) |

## What a look reaches

Transmitter at 15 dB, looks at a random moment of a sonde that is on the air:

| Look | RS41 verified | RS41 confirmed | DFM verified | DFM confirmed |
|---|---|---|---|---|
| 20 ms | 10 of 400 | 0 | 0 of 400 | 0 |
| 25 ms | 17 of 400 | 0 | 0 of 400 | 0 |
| 30 ms | 19 of 400 | 0 | 0 of 400 | 0 |
| 0.25 s | 29 of 60 | 6 of 60 | 6 of 60 | 6 of 60 |
| 0.5 s | 54 of 60 | 31 of 60 | 60 of 60 | 60 of 60 |
| 1.0 s | 60 of 60 | 58 of 60 | 60 of 60 | 60 of 60 |
| 1.5 s | 60 of 60 | 60 of 60 | (transmitter shorter) | |

A stored look of 20 to 30 ms therefore names an RS41 once in 20 to 40 looks and a DFM never. An RS41 is keyed 600 ms of every second; the DFM without a break.

## Measurements

Of 40 cases each (SNR in 10 kHz), verified / confirmed:

| dB | 8 | 7 | 6 | 5 | 4 | 3 | 2 | 1 | 0 |
|---|---|---|---|---|---|---|---|---|---|
| `radiosonde_rs41` | 40 / 40 | 40 / 40 | 40 / 39 | 40 / 16 | 40 / 0 | 40 / 0 | 37 / 0 | 28 / 0 | 11 / 0 |
| `radiosonde_dfm` | 40 / 40 | 40 / 40 | 40 / 40 | 40 / 40 | 40 / 40 | 39 / 39 | 8 / 8 | 0 / 0 | 0 / 0 |

- Noise added to the received signals: 12 s of the RS41 keep all their 12 confirmed frames at 6 dB, 8 at 5 dB, none at 4 dB, and verify down to 0 dB; 10 s of the DFM-09 keep 44 frames of 44 at 5 dB, 32 at 3 dB, 9 at 2 dB.
  The transmitter is no kinder than the air.
- Noise alone, 350 s (RS41) and 175 s (DFM): no hit.
- The complete negative sets of the two ids on NumPy (`-m slow tests/test_negative_sets.py tests/test_detection_curves.py -k radiosonde`, every other waveform and every hard source, both directions): 260 passed. The
  DFM verifier's last change came during that run; its cases as a target (74) were repeated on the final code and pass.
- Other received sondes of the same public set (60 s each of iMet-4, iMet-54, LMS-6, M10, M20, MRZ, MTS-01): no verification by either. The MRZ, Manchester at another rate, gave three chance DFM syncs, bound 1.
- Time on NumPy, the machine under heavy load from other work: RS41 46 ms to verify and 39 ms to demodulate a second of signal, DFM 3 and 0.4 ms.
- Received RS41: 99 % of the power in 7.7 kHz; extent stated 8.5 kHz. The transmitter's (BT 0.5) is 8.0 kHz.
- File mode, 8 MSps, two sondes and a DMR carrier off the centre: both confirmed, from a box on each and from boxes 200 kHz wide (the channel search). An RS41 boxed only while keyed is confirmed too.

A choice made after seeing results: the DFM verifier first allowed a tenth of the pairs to be equal and filtered 10 kHz wide (threshold 4 dB); on the transmitter's cases a fifth and 9 kHz gave 3 dB. This was before any
recording was opened; the bound's form did not change, and noise and random Manchester stay at none.

## What rests on what

- On the test transmitter alone: RS41 frames of 518 octets, Reed-Solomon correction (the recordings have no errors until noise is added; then it corrects), mirrored bands, the DFM-17 (the recording is a DFM-09: the same
  frame according to both sources).
- `radiosonde_403` is a tier C record: stage 1 alone never writes its label. A sonde is named when stage 2 or 3 finds it. The record says `continuous`; an RS41 is on for 600 ms of a second. Its fields are pinned, so
  this is noted and not changed.

## Capture plan (receive only)

Two flights a day are published (about 23:00 and 11:00 UTC, two hours each). A discone or a 403 MHz antenna with a clear view; centre 395 or 412 MHz at 50 MSps or more (the sondes then lie 6 to 17 MHz off the centre), 2 s of
every minute through one flight window. Expected: every sonde above about 6 dB confirmed from any one capture. No step operates or follows anything. Nothing below 400.15 MHz is to be analysed: cut the band first.

## Owed

- Device engine: see the hand-back's commands; `row_bytes_factor` (24 and 16) is an estimate until measured there.
- Whole fast suite; the complete negative sets on the device; `synth_more` captures for the record (they change the pinned synthetic set).
- The stored looks over this band (491 MSps).
- Generated documents (`US_WAVEFORM_MAP.md`, `UNVERIFIED.md`): the catalogue records changed, `tools/dev/build_catalog_tables.py` was not run, because ten branches change its input today.
- The other sondes of the band: iMet-4 and iMet-54, M10 / M20. Public recordings of each exist, so each can be proven at once.

Recordings: `https://www.sigidwiki.com/wiki/File:RS41.zip` (75 kHz IQ); `https://rfhead.net/sondes/sonde_samples.tar.gz` (96 kHz IQ, `rs41_96k_float.bin`, `dfm09_96k_float.bin` and the others named above).
