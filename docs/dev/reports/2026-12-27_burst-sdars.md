# Satellite radio, 2320-2345 MHz (`sirius_xm_terrestrial`, `sirius_xm`), 2026-12-27

Two ids, those of the catalogue. Both stop at **verified** by design: no public description of either format gives a decodable check. No bit is demodulated.
The numerology turned out to be public. It was written down from the documents first and then put to the one stored look that covers the band, where all three terrestrial signals are
on air: verified in every quarter second, bounds of 10^-98 to 10^-300. (The brief said no stored look covers the band; the sweep's 31.25 MSps look centred on 2332.5 MHz does.)

## Frequency plan

| centre MHz | width MHz | what | modulation | symbol | sources |
|---|---|---|---|---|---|
| 2322.293, 2330.207 | 4.51 | Sirius satellites | QPSK, root raised cosine 0.20 | 3.7584 Msym/s; 24 fixed symbols in every 1024 (3670.3 a second) | band: FCC DOC-288552A1 (4M50G7E, 2320.0-2324.5 and 2328.0-2332.5); rate, frame: [P] [O] [D]; roll-off: [D] **one source** |
| 2326.25 | 4.01 | Sirius repeaters | multicarrier, differential QPSK, 1002 carriers of 4.000 kHz | 250.0 us + guard 22.46 us; 1275 in 347.4 ms | block: FCC 10-82, 07-215; symbol time: [P] and, independently, [O]; guard: [P] **one source**, measured here |
| 2333.465, 2335.305, 2342.205, 2344.045 | 1.89 | XM satellites | QPSK, root raised cosine 0.15 | 1.64 Msym/s; 32 fixed symbols in every 3456 (205 in 432 ms) | rate, frame: [P] [D]; preamble rate measured on a satellite by [D]; roll-off: [D] **one source** |
| 2337.490, 2340.020 | 2.48 each | XM repeaters, ensembles A and B | multicarrier, differential QPSK, 637 carriers of 3.894 kHz | 256.82 us + guard 53.55 us; 23 symbols and 61.54 us of synchronisation in 7.2 ms | block 2336.225-2341.285: FCC 10-82; numerology: [P] **one source**, measured here |

[P] US 8,260,192 B2 = WO 2008/121413, text and figures 5-8, 10, 12. [O] US 9,036,720 B2. [D] arXiv 2609.09393, table I and section VI. The six XM centres: a published survey of
the FCC's orders (scivision.dev, "SDARS satellite radio indoor reception", after DA 01-699) and, for the satellites, a search engine's extract of the FCC filing SAT-AMD-20080129-00031; the filing
itself could not be opened (the site refuses automated fetches). 2344.045 is also in [D]. The two exact Sirius satellite centres: the library's, which agree with the FCC notice's bands to 43 kHz and
with an extract of a 2010 filing (2322.29, 2330.21).
The sources agree with one another: [O]'s 1275 x 2.878676471 symbols a second is [P]'s 2232 samples at 8,192,137.5 a second to 1 in 10^7, and 23 x 310.368 + 61.538 us = 7.2 ms.
Not found, and not used: the bits of any synchronisation word, the content of XM's synchronisation sequence, any check.

## What is built
- `nacw/core/sdars.py`: plan, numerologies, the two searches, what both verifiers share.
- Stage 1: `sirius_xm` names both waveforms (its frozen fields are untouched); a new record `sirius_xm_repeater` holds the repeaters' real centres, widths and numerology.
- Stage 2 `sirius_xm_terrestrial`: cyclic prefix at the channel's own numerology. `sirius_xm`: training sequence repeated a frame later, or the line at the symbol rate.
- Stage 3 of both: figures only (channel, system, carrier offset, SNR), `ok` never true, `ceiling = Level.VERIFIED`.
- Test transmitters of all four signals, from published numbers; what no source gives (words, bits) is drawn at random.
- Catalogue: rates, roll-off, numerology, centres and framing filled in; six entries leave the `unverified` lists. The library's old XM centres 2333.4725 and 2344.0275 MHz are 7.5 and 17.5 kHz off.

## The bound
For each symbol (frame) the correlation of the repeated part with its copy over the energies of both, r, and the mean of the same figure at 4 to 32 other places of that symbol, b.
P(|sum (r - b)|^2 / sum (|r|^2 + |b|^2) > e) = exp(-e), times every start of the grid (2232, 57416, 2048 or 6912 samples), times the channels tried when more than one verifies, times two where the cut lies
on no planned channel. The line: exp(-ratio to its surroundings) times twice the cells within 100 Hz; the better of the two tests of a satellite costs another factor of two.
Nothing under 10^-300 is stated. Two changes were made after the hard sources of the negative set failed it, not after a recording: the denominator holds |b|^2 (noise repeated
after exactly one frame left a tiny residue that all pointed one way) and the line needs a flat band (a comb of lines has lines in its envelope anywhere).

## Measurements
**The stored look** (31.25 MSps, centre 2332.5 MHz, 1.0 s), NumPy:

| signal | 0.25 s | 0.05 s | 0.02 s | SNR | carrier offset |
|---|---|---|---|---|---|
| Sirius repeaters, 2326.25 | 4 of 4, 10^-300 | 10 of 10, 10^-50 to 10^-66 | 10 of 10, 10^-16 to 10^-25 | -5 dB | -933 Hz |
| XM, 2337.49 | 4 of 4, 10^-262 to 10^-280 | 10 of 10, 10^-32 to 10^-41 | 5 of 10 | -6 dB | -908 Hz |
| XM, 2340.02 | 4 of 4, 10^-98 to 10^-170 | 10 of 10, 10^-9 to 10^-24 | 0 of 10 | -10 dB | -899 Hz |
| six satellite carriers | 0 of 4 each, no better than 10^-0.6 | | | not seen | |

The three offsets are one clock error of -0.39 ppm. Each channel at the other system's numerology: no better than chance. A strong unidentified emission near 2341 MHz (some 20 dB above the repeaters) lies over
the edge of the upper ensemble. Controls on stored looks without satellite radio: 2355 MHz LTE (12 cuts, lowest 10^-0.5), 2.4 GHz Wi-Fi channel 11 (30 cuts, lowest 10^-0.1).

**File mode** (`tools.wideband_looks one`, NumPy). The detector draws no box on signals this far below the noise, so `_sdars` in `nacw/pipeline/emitters.py` asks every channel of the plan that
lies whole in the capture, box or no box; each is paid for (9 here), and a find is drawn at its plan centre and published width, for the 0.25 s it was found in.

| stored look | | base `3106819` | head |
|---|---|---|---|
| 2332.5 MHz, 31.25 MSps | emitters verified / confirmed | 0 / 0 | 3 / 0: 2326.25 (10^-299), 2337.49 (10^-264), 2340.02 MHz (10^-97) |
| | boxes: candidate / open | 60 / 44 | 60 / 44, every row identical |
| | tracks | 4 candidate, 6 open | the same labels and levels (one track lists that it also tried the two new waveforms) |
| | whole run | 92.9 s | 112.7 s |
| 2355 MHz (none of the band), 12.5 MSps | emitters, boxes, tracks | 0 emitters, 58 boxes and 19 tracks open, 61.2 s | the same, 61.9 s |
| | the new search alone | | 0.00003 s |

The search takes 10.6 and 11.0 s alone (two runs, nine channels cut from 1 s at 31.25 MSps, NumPy on a loaded machine); both runs of a look ran side by side. An emitter names a box only as far as it
makes the power in it (`in_channel_share`, from the coherence): the strong emission near 2341 MHz stays open.
The live loop is not changed. It needs more than a few lines: entries for both ids in its tables of windows, costs, chances, widths and steps, a branch in `_emit_list`, and, the real work, a way to
ask a band in which no column is covered: its search lists channels under covered columns only.

**Test transmitter**, 0.25 s, SNR in the signal's own width, 20 trials a point:

| signal | all 20 of 20 down to | next steps | 90 % |
|---|---|---|---|
| Sirius repeaters | -16 dB | 18 at -17, 11 at -18 | -17 dB |
| XM repeaters | -16 dB | 18 at -17, 5 at -18 | -17 dB |
| Sirius satellites | -14 dB | 18 at -15, 8 at -16 | -15 dB |
| XM satellites | -10 dB | 14 at -12, 8 at -13, 2 at -14 | about -11 dB (not measured at -11) |

Time: 0.2 to 0.5 s a channel for 0.25 s of signal on NumPy on a heavily loaded machine (the satellites up to twice that).

## Tests
NumPy only. Own file 57; the hard sources at both levels and the noise seeds (3 + 25) for both ids 49; the enumerating tests (registry, library, tight boxes, negative fast cases, native rows,
round trip) for both ids. The final counts are in the hand-back. Not run: the fast suite, the slow pairs against every other waveform, anything on the device.

## What rests on what
- Both repeater numerologies: published and measured on air. One site, one second, one receiver.
- Both satellite formats: on the test transmitter alone. Others have measured the XM preamble's rate on a satellite; nothing here has been.
- The satellites' SNR figure reads up to 3 dB low above 10 dB (the symbols beside the word reach into its ends).

## What a recording would add (receive only)
- 100 MSps centred on 2300 or 2360 MHz, or 50 MSps centred on 2341.26 MHz (between two channels; 2316 to 2366 MHz), 1 s, so that all nine signals and the neighbouring
  services are in one look; one look downtown near a repeater (strong boxes: shows the label end to end, both ensembles in one box or in two), one with a view of the southern sky.
- For the satellites a left-hand circular antenna with a low-noise amplifier, 0.25 s or more: -14 dB (Sirius) and -10 dB (XM) in the carrier's width suffice.

## Next, in order
1. The device tests and the fast suite (hand-back).
2. The live counterpart of the fixed-channel search (above).
3. A capture as above; then the satellites' stage on air.
4. For the reviewer to decide, not changed: the pinned `channel_centers_hz` of `sirius_xm` has 2333.4725 and 2344.0275 MHz for the XM satellites, and 2338.75 MHz for their repeaters. The four sourced centres:

| centre MHz | pinned now | sources |
|---|---|---|
| 2333.465 | 2333.4725 | scivision.dev survey after FCC DA 01-699; search extract of FCC filing SAT-AMD-20080129-00031 |
| 2335.305 | none | the same two |
| 2342.205 | none | the same two |
| 2344.045 | 2344.0275 | the same two, and arXiv 2609.09393 (the carrier its authors recorded) |
