# Iridium downlink (`iridium`), 1616 to 1626.5 MHz

Branch `burst-iridium`, from `3106819`. 2026-12-27, NumPy engine only (no GPU). Everything below rests on the test transmitter: no recorded Iridium signal has been through this code.

**Built: verifier, demodulator and test transmitter for the satellites' bursts.** The catalogue's id `iridium` and its look-up record are used.

| kind of burst | how it is told | one burst alone | several bursts |
|---|---|---|---|
| ring alert (simplex) | three BCH(31,21) words with parity, 33 check bits | **confirmed** | confirmed |
| broadcast (duplex) | a 4-bit check and two such words, 26 check bits | **confirmed** | confirmed |
| traffic (duplex) | link control word, 16 check bits, one of two ways tried: 15 net | verified | confirmed from two different bursts on |
| paging (simplex) | its fixed 16-symbol opening | verified | verified, by design |
| time and location (simplex) | its fixed 48-symbol opening | verified | verified, by design |

**Returned:** bursts by kind, channel, carrier, symbol rate, level, burst length, satellite and beam numbers. **Never read:** pages behind a ring alert, assignments behind a broadcast, paging messages, traffic payload.
The link control word is checked and not returned. The ring alert also carries a place in the 63 bits its check covers; it is not returned.
Stage 2 hands stage 3 the first 48 symbols behind the word, which is what the checks need, and they are dropped after stage 3.

## The signature

- 25,000 symbols/s, root raised cosine 0.4. An unmodulated lead-in (64 symbols on simplex, 16 on duplex bursts), then the unique word 0x789 in BPSK on the lead-in's phase, then differential QPSK.
- One row is one channel of the raster (1616 MHz + 20.833 kHz + k x 41.667 kHz). It is searched over every carrier within half a channel, so neighbouring rows leave no gap.
- **A duplex channel number is known to one only.** Doppler is up to 37 kHz, nearly a channel. The ring alert's channel is certain, because its neighbours are guard channels.
- The energy a match is measured against is taken in the band of the carrier tried. A burst 30 dB stronger on the next channel does not hide a weaker one (tested at 10, 20 and 30 dB).

## The bound

A burst counts by the worse of two terms, in the Poisson form over the bursts with different symbols:

1. **Noise:** (1 - rho^2)^27 for the 28 known symbols, times samples times carrier lines searched (4.4 million in 0.4 s of one channel).
2. **Another system's burst with a carrier lead-in:** C(12, e) 3^e / 4^12 for a word with e symbols wrong (one at most), times four places a lead-in and one lead-in every 5 ms.

For a box over several channels both counts are summed over all channels. No polarity is free: the lead-in fixes it. One clean burst in 30 ms gives about 10^-5.8, in 1 s about 10^-4.3. One burst with a wrong symbol verifies only in a cut of up to about 50 ms.

**Zeros and constants.** Every code here is linear, so a word of zeros passes all of them, and a word of ones passes the BCH with its parity. Both are refused, and so is anything that repeats within four symbols
(all 340 such patterns are tested against the three checks). A burst whose symbols are the same as another's counts once.

## Changes made after seeing a result

| what was seen | what changed | what it cost |
|---|---|---|
| one hit (not verified) on random GFSK, word explaining 50 % of its symbols | the share asked for: 0.5 to 0.65 | none seen in the test at 4 dB and above |
| **a false verification on the library's own RFID reader** (two words with one error in 0.4 s, log10 Pfa -6.6), and hits in 4 of its first 12 seeds | the symbols behind the word must use all four phases; the word must fit as well as the lead-in's noise allows | none: the sensitivity table is the same to the burst |

The second one was an error in the bound's reasoning, not bad luck: a carrier keyed in two phases falls into the word by 2^-12, not 4^-12. After the change, 40 seeds of the RFID reader give no hit.

## Measurements

Single bursts at a random carrier, 40 a cell, SNR in 31.5 kHz, given as verified / confirmed:

| kind | 2 dB | 4 dB | 5 dB | 6 dB | 8 dB | 10 dB | 12 dB |
|---|---|---|---|---|---|---|---|
| ring alert | 8 / 0 | 30 / 2 | 36 / 6 | 39 / 17 | 40 / 38 | 40 / 40 | 40 / 40 |
| broadcast | 7 / 0 | 30 / 2 | 33 / 1 | 38 / 15 | 40 / 30 | 40 / 38 | 40 / 40 |
| traffic | 10 / - | 29 / - | 39 / - | 39 / - | 40 / - | 40 / - | 40 / - |
| paging | 8 / - | 32 / - | 35 / - | 39 / - | 40 / - | 40 / - | 40 / - |
| time and location | 14 / - | 31 / - | 38 / - | 39 / - | 40 / - | 40 / - | 40 / - |

- **Accuracy, 10 to 20 dB:** carrier within 60 Hz, start within 0.1 symbol, end within 3 symbols, symbol rate within 10 Hz of 25,000 over two or three bursts.
- **Time on NumPy, with other jobs on the machine:** 0.3 to 0.4 s for 1 s of one channel. The whole band (252 channels) would take about 90 s for each second of signal, so it needs the GPU.
- **Through the file pipeline:** a made scene of six channels at 10, 20 and 50 MSps, boxes drawn by the script around each burst (the detector itself was not run): ring alert, broadcast and both traffic channels confirmed, paging and time and location verified, at every rate.

**What it does not take, on the final code:** the frames of every other waveform of the library at 20 dB on its channel, three seeds each: no hit. The 18 hard sources of the audit, 20 trials each at 10 and 30 dB (720 in all):
no hit. **What does not take it:** every other verifier and demodulator on a channel holding all five kinds, two seeds each: none. `ais`, `vdl2_136975` and `uat_978` are in the permanent tests, both ways.

## Several channels under one box

The look-up asks for 25 to 50 kHz, so a merged box is never a candidate. Its channels are now searched as other waveforms' are: in file mode with the bursts on fixed channels (`emitters.PULSED`, where the 900 MHz hopper and
the RFID reader are), in the live loop as a raster under the columns that boxes cover (`emitters.RASTER`, where the weather channels are). Searching on spectral peaks, as for `ais` and `vdl2_136975`, was tried first and
dropped: in file mode it found 2 of 9 channels, because a burst of 8 ms in 90 ms hardly shows in an averaged spectrum.

Made scene: nine busy channels with Doppler up to 36 kHz, 15 dB, the recording centred on 1624 MHz, two boxes of 0.43 and 0.96 MHz.

| | channels searched | found | level | drawn |
|---|---|---|---|---|
| file mode, 10 and 50 MSps, 0.36 s | 33 | 9 of 9, no other | 7 confirmed; paging and time and location verified | within 0.1 kHz of the carrier |
| live loop, 10 MSps, 1.08 s | 30, in 57 looks | 9 of 9, no other | 7 confirmed, 2 verified | at the channel, up to 19 kHz from the carrier |
| live loop, 50 MSps, 0.72 s | 33, in 62 looks | 9 of 9, no other | 5 confirmed, 4 verified | the same |

- **The live entry sits at the channel, not at the carrier.** The older splitting of wide boxes also makes entries at the channel, and the two must agree or one carrier gets two entries. In the live runs above some of
  the nine were found by that splitting.
- **The boxes themselves are not named by this in file mode.** Nine carriers of 31.5 kHz fill too little of them for the existing rule; they stay `signal`, and the emitters are listed.
- **The cost is bounded** by the channels whose centre lies in a box, 252 at most. On NumPy, file mode took 5 to 8 s for the scene. A box over the whole band would take about 90 s for each second of signal.
- **The bound pays for every channel searched**, in the live loop also for every look. One clean ring alert in a box of 1 MHz (24 channels) gives 10^-3.4 in a recording of 0.36 s and 10^-2.9 in 1 s: **not verified.**
  Two different ones confirm. A box of its own needs only one.
- **Live, a channel is searched only where boxes cover its columns a fifth of the time.** Rarer bursts need a box of their own.
- A carrier within 0.5 kHz of the border between two channels is found from both sides. File mode keeps one; the live loop could make two entries.

## Sources

| constant | source |
|---|---|
| frame 90 ms, bursts 8.28 and 20.32 ms, channels and their use, 25 ksym/s, roll-off 0.4, 31.5 kHz, BPSK as a case of QPSK, 414 bits a traffic burst | ICAO technical manual for Iridium AMS(R)S, draft 1.1 (2006), 2.3.1 to 2.4.1 and 2.6 |
| 64 symbols of lead-in and 0x789 in BPSK on ring alerts | arXiv 2603.29766, III-A; gr-iridium agrees |
| ring alert: three interleaved words, BCH(31,21), x^10+x^7+x^5+x^4+x^2+x+1 | arXiv 2402.05042, II-B; iridium-toolkit agrees |
| words read backwards by symbols, 32nd bit is parity | 31C3 talk "Iridium Pager Hacking" (2014), for the paging channel; iridium-toolkit agrees and has it for the ring alert |
| **one source (gr-iridium, iridium-toolkit):** 16 symbols of duplex lead-in, bits of a phase change, order of the ring alert's fields, the broadcast's codes, the link control word's codes and order, the openings of paging and time and location bursts | used as descriptions; no code or table copied |

If a one-source constant is wrong, that kind of burst is not confirmed or not named. It cannot make another signal pass.

## What recorded data would prove it

Ring alerts and time and location bursts are on air all the time under open sky. One minute from an outdoor antenna is enough.

- **Receive only:** centre 1615.0 MHz at 50 MSps (the band then lies 1 to 11.5 MHz above the centre), antenna for 1.6 GHz with a view of the sky, a low-noise amplifier if there is one, 60 s; the same again at centre
  1635.0 MHz, so that nothing of the receiver's own centre is taken for a signal. A small patch antenna gives weak bursts; the test needs about 5 dB in 31.5 kHz.
- **It is proved when** ring alerts confirm at 1626.27 MHz within Doppler, the same satellite number returns with a carrier that falls steadily, and broadcasts confirm below 1626 MHz.

## Owed

1. Device engine: `NACW_BACKEND=cupy python -m pytest tests/test_stages_gpu.py tests/test_stage_rows.py tests/test_wf_iridium.py -k "iridium or native"`.
2. The whole fast suite; the slow negative sets and detection curves with `-m slow -k iridium`.
3. The stored look at 491 MSps that covers the band.
4. Merged boxes on the device engine, and a time for a box over the whole band there.
5. Not built: the terminals' uplink bursts (another lead-in and word), the newer wideband carriers (another word), bursts whose content is an idle pattern without quarter turns.
