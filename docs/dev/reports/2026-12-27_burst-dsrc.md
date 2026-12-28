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

Neighbours, 25 dB, on the channel and 2.5 and 5 MHz off it, 30 cases a pair, each case repeated to at least 20 ms:

| Direction | verified or confirmed | L-SIG decoded |
|---|---|---|
| 802.11a/g, n, ac, ax, be at 20 MHz taken as 10 MHz (either id) | 0 of 300 | 0, of about 15 500 short-training plateaus |
| 10 MHz (either id) taken as 802.11a/g, n, ac, ax, be | 0 of 300 | 0; no plateau at all |
| LTE uplink and downlink, NR uplink and downlink taken as 10 MHz (2 cases a pair) | 0 of 16 | 0 |
| 10 MHz taken as LTE uplink, NR uplink, LTE downlink | 0 of 36 | not applicable |

The margin, on 802.11a/g frames: the first long-training test needs a lag-64 correlation of 0.7. A frame of the right clock gives 1.00. A 20 MHz frame searched at 10 MHz gives 0.36 in the
median of 799 plateaus, but up to 0.93, so that test alone does not separate them; the timing and channel tests behind it do. A 10 MHz frame searched at 20 MHz gives no plateau at all. A
5 MHz frame searched at 10 MHz gives at most 0.47.

File mode on two synthetic looks of 61.44 MSps, 0.25 s: 802.11a/g at 5865 MHz with DSRC at 5890 and 5910 MHz, and 4.9 GHz frames at 4950 and 4975 MHz. Every emission had confirmed boxes under
its own name on its own channel, and no box had another's name.

The slow negative tests of the two ids (noise, every other waveform in both directions, the hard sources): 258 of 260 passed. The two that
failed were each id on the other's frames, moved to its own channel: the PHY is the same and only the carrier, 900 MHz apart, tells them apart. The pair is now declared
(`also_valid_as` of both transmitters), which takes those two cases out of the set.

## What would prove it: a receive-only capture
No stored look below 100 MSps covers 5.9 GHz. Wanted, with an antenna and a front end good to 6 GHz, near a test track or an instrumented corridor that still runs 802.11p:
- 5877 MHz at 100 MSps (all seven channels, none at the centre), or 5903 MHz at 50 MSps (channels 178-184);
- 4963 MHz at 100 MSps (the whole band), or at 62.5 MSps;
- five looks of 1 s each, at two gains. A vehicle is expected to send about ten messages a second (the catalogue's figure, unverified), so one second holds several frames of each.

Nobody is asked to drive, transmit or operate anything. Only counts, rates, lengths and widths are kept.

## Owed
- The device tests, and the whole fast suite.
- `lte_v2x_sidelink` against both ids, both directions (another branch).
- `wifi_ofdm_5mhz` against both ids, both directions. Only one direction ran here: frames of 5 MHz spacing from this package's transmitter are not taken.
- `public_safety_4940.yaml` naming `wifi_ofdm_5mhz` once both are merged. That id's `centres()` offers only its 2.4 GHz channels below 5 GHz, so it needs the 4.9 GHz centres (4942.5 + 5 k MHz).
- The generated tables (`US_WAVEFORM_MAP.md`, `UNVERIFIED.md`), not rebuilt here.
