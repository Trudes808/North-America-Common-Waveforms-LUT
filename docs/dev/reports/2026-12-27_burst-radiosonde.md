# Radiosondes at 400.15 to 406 MHz: Vaisala RS41, Graw DFM, InterMet iMet-4, Lockheed Martin LMS-6 (2026-12-27)

Four new ids on the record `radiosonde_403`. NumPy only: the device runs are owed (last section).

| id | verified by | confirmed by | verifies / confirms down to (transmitter, 10 kHz) | on received signals |
|---|---|---|---|---|
| `radiosonde_rs41` | 64 known bits: the header, or a stretch of the filler that ends a plain frame | CRC-16 of the frame's blocks, two blocks | 3 dB / 6 dB (one of 40 missed) | 33 of 33 frames in 32 s; 60 of 61 in 60 s (the 61st is cut off by the end) |
| `radiosonde_dfm` | 16-bit sync in Manchester code, and codewords or three syncs | Hamming (8, 4) on all 33 codewords of one frame | 3 dB / 3 dB (one of 40 missed) | 267 of 267 whole frames in 60 s |
| `radiosonde_imet4` | packets of known kind and length in Bell 202 characters, two of them | CRC-16 of two packets | 6 dB (38 of 40) / 10 dB (36 of 40), in 12.5 kHz | 119 of 119 packets in 60 s |
| `radiosonde_lms6` | the coded CCSDS marker, 64 bits | one Reed-Solomon (255, 223) codeword behind Viterbi decoding | 2 dB (38 of 40) / 3 dB (39 of 40), in 12 kHz | 68 of 68 whole blocks in 60 s |

The first two were built and reported first; the other two have a section each at the end, and the last section (owed) holds for all four.
The received signals are public recordings: two of an RS41, one of each other sonde (below). They were read in memory and nothing but the counts here was kept.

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
- File mode, 8 MSps, all four sondes and a DMR carrier off the centre: each confirmed and named, from a box on each and from boxes 220 kHz wide (the channel search). An RS41 boxed only while keyed is confirmed too.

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

## InterMet iMet-4

The Bell 202 sonde of universities and field campaigns; the iMet-1-RS before it sends the same packets. (The iMet-54 is another air interface and is not built.)

| Constant | From |
|---|---|
| packets: 0x01, kind 1 to 5, lengths 14, 18, 3 + n + 2, 20, 30 octets, CRC polynomial 0x1021 | NOAA, iMet-1-RSB Radiosonde Protocol 1.11 (2009) |
| CRC start value 0x1D0F, high octet first; 1200 baud, 8N1, 1200 Hz for a 1 and 2200 Hz for a 0 | sondedump and rs1729 (through the catalogue); 119 of 119 received packets |
| 402 to 405 MHz in steps of 0.5 MHz, 1200 baud | InterMet data sheet, as a search summary. It says GFSK; the received sonde is audio tones on FM |
| deviation | not published; 3.2 kHz measured on the received sonde |

- **Bound**, the weaker of two. Random bits: 5 / 2^20 x V(n, f) / 2^n over the start and stop bits of the packet's length. Another sender of characters at 1200 baud: 5 / 2^16 at every place of a character, 15 / 2^16 for a packet
  right behind another. One packet does not verify; the pair the sonde sends each second does, 10^-5 or better.
- **Integrity**: 16 bits a packet, tried once, net of the choice. One packet is 16 bits and does not confirm; two are 32.
- **Constants**: a packet whose contents are a constant (or all but two octets of one) is refused although its CRC is right. Repeated packets full of 0x01 still verify, because a packet seems to begin at every octet; they
  count 0 bits.
- **Looks**: 20 to 30 ms and 0.25 s: nothing (of 200 and 40); 0.5 s: 7 of 40 verified and confirmed; 1.0 s: 29 of 40; 1.5 s: 40 of 40. A pair of packets takes 270 to 480 ms and there is one a second. Noise alone, 88 s: no hit. NumPy: 7 ms to verify and 2 ms to demodulate a second of signal, under load
- **Received** (60 s): a GPS packet and a PTUX packet right behind it every second, the carrier on throughout; 119 of 119 checks right, no framing bit wrong. With noise added to 10 s of it, all 19 packets pass at 8 dB, 13 at
  7 dB, 11 at 6 dB; it verifies down to 3 dB.
- **Transmitter**, of 40, verified / confirmed: 12 dB 40 / 39, 10 dB 40 / 36, 8 dB 40 / 31, 7 dB 40 / 21, 6 dB 38 / 6, 5 dB 32 / 0.
- The channel filter was narrowed from 8 to 5.5 kHz and the audio from 4.5 to 3.2 kHz after a comparison on both the recording and the transmitter (at 8 dB 36 of 39 received packets instead of 25). The bound did not change.
- Negative sets on NumPy, both directions, slow ones included, with the short lists: 170 passed, 4 skipped (device).

## Lockheed Martin LMS-6, 403 MHz

No longer in weather-service use by the catalogue's source; the record keeps it for stock and special users. The 1680 MHz model is another air interface and is not built.

| Constant | From |
|---|---|
| marker 0x1ACFFC1D; K = 7, rate 1/2, 171 / 133 with the second output inverted; Reed-Solomon (255, 223) over x^8 + x^7 + x^2 + x + 1 | CCSDS 131.0-B-5 |
| that this sonde uses them at 4800 coded bits a second | rs1729/RS, the README; the received sonde |
| an octet of zeros between blocks, octets least significant bit first, no whitening, a block every 4160 coded bits | measured: 22 of 22 blocks are codewords that way, none the other way round; the catalogue's 64-bit pattern is the coded marker behind zeros |
| 16 carriers, 400.250 to 405.875 MHz in steps of 375 kHz, 16K8F1D | RECESSIM wiki |
| the sonde's own frames: 24 54 00 00, 223 octets, CRC-16 from 0 | **one source** (rs1729 through the catalogue); 19 of 19 right on the recording. Counted, never used as evidence |

- **Bound**: V(64, e) / 2^64, at most 6 wrong, both polarities, tiers charged. A marker in a second: 10^-13.8. The marker and the codes are a standard: another FSK sender of CCSDS blocks at 4800 bit/s would verify. It
  would not confirm, because CCSDS sends octets the other way round (a test holds that).
- **Integrity**: 256 bits less the words within the corrected octets: 252 without an error, 41 with sixteen. One block confirms.
- **Constants**: every constant word is a codeword of this code, not only zeros. A block needs 32 different octets (87 to 117 in received ones); constant blocks verify by their markers and count 0 bits.
- **Looks** (15 dB), verified / confirmed: 20 / 25 / 30 ms: 3 / 6 / 9 of 200, none confirmed; 0.25 s 11 / 0 of 40; 0.5 s 27 / 0; 1.0 s 40 / 7; 1.5 s 40 / 29. A block is 863 ms and must lie whole in the record, so the live loop's
  longest window (1 s) confirms one time in six and verifies always.
- **Received** (60 s): 68 of 68 whole blocks, 58 frames in them, 4800.1 bit/s. With noise added to 10 s, 10 of 10 blocks at 4 dB, 9 of 10 at 3 dB. 99 % of its power lies in 18.3 kHz; the transmitter has 10 kHz (its shoulders are not modelled), which
  is why `tests/test_tighten.py` lists the id under `WIDER`.
- **Transmitter**, of 40, verified / confirmed: 4 dB 40 / 40, 3 dB 40 / 39, 2 dB 38 / 13, 1 dB 21 / 0, 0 dB 11 / 0. Noise alone, 88 s: no hit.
- NumPy: 8 ms to verify and 99 ms to demodulate a second of signal (Viterbi), under load.
- Negative sets on NumPy, both directions, slow ones included, with the short lists: 170 passed, 4 skipped (device).

Each of the four was run on 60 s of every recording of the public set that is not its own (iMet-4, iMet-54, LMS-6, M10, M20, MRZ, MTS-01, DFM-09, RS41): no verification.

## Owed

- Device engine: see the hand-back's commands; `row_bytes_factor` (24, 16, 20 and 16) is an estimate until measured there.
- Whole fast suite; the complete negative sets on the device; `synth_more` captures for the record (they change the pinned synthetic set).
- The stored looks over this band (491 MSps).
- Generated documents (`US_WAVEFORM_MAP.md`, `UNVERIFIED.md`): the catalogue records changed, `tools/dev/build_catalog_tables.py` was not run, because ten branches change its input today.
- The other sondes of the band: iMet-54, M10 / M20. Public recordings of each exist, so each can be proven at once.

Recordings: `https://www.sigidwiki.com/wiki/File:RS41.zip` (75 kHz IQ); `https://rfhead.net/sondes/sonde_samples.tar.gz` (96 kHz IQ, `rs41_96k_float.bin`, `dfm09_96k_float.bin`, `imet4_96k_float.bin`, `lms6-400_96k_float.bin` and the others named above).
