# 802.11 OFDM at 10 MHz channel spacing: `dsrc_80211p` (5.9 GHz) and `public_safety_4940` (4.9 GHz)

Base `3106819`. CPU only; no GPU, no radio, no recording. Everything below rests on the test transmitter.

## What is built
- One engine, `nacw/core/wifi/half_clock.py`, and two ids on it, each with record, test transmitter, verifier and demodulator. The clock is passed as `wifi_ofdm_5mhz` (branch
  `wave3j-uas`) passes it: the band is cut 10 MHz wide, handed to the shared Wi-Fi front end with twice its sample rate, and the events are put back. No existing file of
  `nacw/core/wifi/` is changed.
- Both ids reach **confirmed** by the frame check sequence. They report width, rates, lengths and counts. No header is parsed, and no address, position or body is read or returned.
- The 5 MHz spacing is `wifi_ofdm_5mhz`'s and is not searched here. Neither are the 20 MHz spacing at 4.9 GHz and the 1 MHz channels there.

## Sources
- IEEE 802.11-2020 clause 17: the PHY at 10 MHz channel spacing, as the catalogue record has it. The standard's text was not opened in this package.
- Channels 172-184 (5860-5920 MHz): ns-3 `wifi-phy-operating-channel.cc`, and Wikipedia's list of WLAN channels.
- 47 CFR 90.1213 (eCFR 2026-12-17), read: 5 MHz channels 6-13 at 4947.5-4982.5 MHz, 1 MHz channels at both ends, aggregation up to 50 MHz.
- FCC 24-123 (89 FR 100838), from the catalogue: DSRC stations cease by 2026-12-13. What is left to see is test tracks, testbeds and units not yet taken down.
- Unverified: that equipment deployed at 4.9 GHz follows clause 17.

## The bound
For k frames, each with 9 L-SIG bits and 9 SERVICE bits:
- all frames: the larger of (N_lsig 2^-18)^k / k! (noise, or anything not of this clock) and (N_low 2^-9)^k / k! over the frames at the lowest rate (a later format at half clock);
- the k' frames at other rates alone: (N_lsig 2^-18)^k' / k'!, because every later format sends the lowest RATE code in its L-SIG;
- the better of the two, doubled.

This differs from `wifi_ofdm_80211ag` and `wifi_ofdm_5mhz`, which need two frames always: here one frame at 4.5 Mbit/s or more verifies alone (10^-5.1), and one at 3 Mbit/s does not.
It was fixed before any negative was run. Confirmed needs 24 bits net; one frame gives 32. Frames of all zeros and of all ones verify by their signalling and do not confirm (tested).

## Measurements (NumPy, a loaded machine)
Sensitivity: SNR over the occupied 8.3 MHz while the frame is on, 300 octets a frame, 40 trials a point, 20 MSps, 1 dB steps. The level at which at least 90 % pass:

| Look | verified | confirmed |
|---|---|---|
| 1 frame at 6 Mbit/s | 6 dB | 9 dB |
| 10 frames at 6 Mbit/s | 4 dB | 7 dB |
| 10 frames at 3 Mbit/s | 5 dB | 5 dB |

Time per second of signal, one channel, one run each: verify 3.6 s at 20 MSps and 10.7 s at 100 MSps (the cut included), demodulate 0.9 s and 2.5 s.

### Neighbours, and how near they come
Four tests stand between a plateau of the short training field and a counted frame: (1) the lag-64 correlation before synchronisation, 0.7 needed; (2) the same at the timing found, 0.7; (3) the
share of the channel's energy within 16 taps ("compact"), 0.7; (4) L-SIG and SERVICE, 18 bits. Own frames give, at 5 / 7 / 10 / 15 / 25 dB (100 frames each), a median of 0.77 / 0.84 / 0.91 / 0.97 / 1.00
on (2), and 0.84 at least on (3).

20 MHz Wi-Fi taken as 10 MHz, on the channel and 2.5 and 5 MHz off it, 60 cases per format and SNR range over the two ids; nothing reached test (2), so (3) and (4) never ran:

| Format | plateaus, 5-15 dB | largest on (1), 5-15 dB | plateaus, 20-30 dB | largest on (1), 20-30 dB |
|---|---|---|---|---|
| 802.11a/g | 2902 | 0.53 | 3731 | 0.57 |
| n | 2145 | 0.46 | 2874 | 0.50 |
| ac | 2446 | 0.43 | 3264 | 0.45 |
| ax | 2198 | 0.57 | 2864 | 0.58 |
| be | 2226 | 0.43 | 2904 | 0.50 |

A separate run at 5-15 dB with 60 cases a format for each id (600 in all): none verified, none confirmed.

**A correction.** The first version of this report gave 0.93 for a 20 MHz frame searched at 10 MHz. That came from the measuring script, which skipped the 10 MHz cut of the pipeline and
brought the samples down by a transform with a square edge. The places above 0.7 looked at lie in the gaps just before a frame, where the ringing of that edge would lie (not proved). On
the same 90 signals through the pipeline's cut no such place appears. A signal that did arrive that way got no further: 0.43 at most on the lesser of (2) and (3).

LTE and NR taken as 10 MHz: carriers of 10 and 20 MHz from the library's own grids and modulators (`tests/_half_clock_foreign.py`), 5-30 dB, on the channel and 2.5 and 5 MHz off it, 20 cases
for each id and width, 320 in all; none verified, none confirmed, no L-SIG decoded:

| Source (80 cases) | plateaus | past (1) | largest on (2) | largest on (3) |
|---|---|---|---|---|
| LTE uplink | 455 | 222 | 0.85 | 0.53 |
| NR uplink | 216 | 178 | 0.96 | 0.47 |
| LTE downlink | 0 | 0 | - | - |
| NR downlink | 3 | 0 | - | - |

So the repetition tests do **not** keep the uplinks out; the compact channel does, with 0.53 against 0.7 at the nearest, and behind it stand the 18 bits of (4), which no foreign signal reached.

10 MHz frames (either id) taken as something else:

| Target | cases | verified | nearest |
|---|---|---|---|
| 802.11a/g, n, ac, ax, be at 5-15 dB | 200 | 0 | no plateau of the short training field |
| LTE downlink, boxes of 9 and 18 MHz, 5-30 dB | 80 | 0 | log10 bound 0.0 (-4 verifies) |
| LTE uplink, the same | 80 | 0 | 0.0 |
| NR uplink, the same | 80 | 0 | -0.1 |
| NR downlink, the same | 80 | 0 | -2.0 on one block, which never verifies; one strong block at most |

The nearest cases of both tables are permanent fast tests (`tests/test_wf_dsrc_80211p.py`).

### Why one frame above the lowest rate may verify alone
The single-frame term is 2^-18 for each L-SIG decoded, doubled: 10^-5.1 for one, and 10^-4 is passed only while at most 13 are decoded in the search. A structured signal must first be decoded
as an L-SIG at all, and of the signals above none was: 0 of 600 cases of 20 MHz Wi-Fi, 0 of 320 of LTE and NR, and 0 of 600 frames of 5 MHz spacing (3-15 dB). The one family that does get there is
a later format at half clock, whose L-SIG is genuine; it always states the lowest rate, so it can enter this term only if its RATE is misread. Of 2400 such PPDUs (n, ac, ax, be, 3-15 dB)
1820 had their L-SIG decoded, one was classed as non-HT, at the lowest rate, and none at another; none passed SERVICE. Zero in 1820 puts a misread RATE below 1.6 x 10^-3 a PPDU (95 %), and
the 9 SERVICE bits behind it bring that below 3.2 x 10^-6, no worse than the 2^-18 = 3.8 x 10^-6 the term charges. Two things are assumed and not measured: that the SERVICE bits
of a misread PPDU fall like coins, and that every later format keeps to the lowest RATE code (the standard's rule; a proprietary format need not). `wifi_ofdm_80211ag` does not use the argument and counts only the 9 SERVICE bits.

File mode on two synthetic looks of 61.44 MSps, 0.25 s: 802.11a/g at 5865 MHz with DSRC at 5890 and 5910 MHz, and 4.9 GHz frames at 4950 and 4975 MHz. Every emission had confirmed boxes under
its own name on its own channel, and no box had another's name.

The slow negative tests of the two ids (noise, every other waveform in both directions, the hard sources) on the final code: 258 of 258 passed. The two ids on each other's frames are
declared (`also_valid_as` of both transmitters) and not among them: the PHY is the same, and only the carrier, about 900 MHz apart, tells the two apart.

## What would prove it: a receive-only capture
No stored look below 100 MSps covers 5.9 GHz. Wanted, with an antenna and a front end good to 6 GHz, near a test track or an instrumented corridor that still runs 802.11p:
- 5877 MHz at 100 MSps (all seven channels, none at the centre), or 5903 MHz at 50 MSps (channels 178-184);
- 4963 MHz at 100 MSps (the whole band), or at 62.5 MSps;
- five looks of 1 s each, at two gains. A vehicle is expected to send about ten messages a second (the catalogue's figure, unverified), so one second holds several frames of each.

Nobody is asked to drive, transmit or operate anything. Only counts, rates, lengths and widths are kept.

## Owed
- The device tests, and the whole fast suite.
- `lte_v2x_sidelink` against both ids, both directions (another branch).
- The NR uplink's and LTE uplink's stage 3 was not run on its own in the last table for every row (it cannot confirm by design).
- `wifi_ofdm_5mhz` against both ids, both directions. Only one direction ran here: frames of 5 MHz spacing from this package's transmitter are not taken.
- `public_safety_4940.yaml` naming `wifi_ofdm_5mhz` once both are merged. That id's `centres()` offers only its 2.4 GHz channels below 5 GHz, so it needs the 4.9 GHz centres (4942.5 + 5 k MHz).
- The generated tables (`US_WAVEFORM_MAP.md`, `UNVERIFIED.md`), not rebuilt here.
