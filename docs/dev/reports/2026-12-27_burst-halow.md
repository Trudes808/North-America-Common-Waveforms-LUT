# Wi-Fi HaLow (IEEE 802.11ah), `wifi_halow_80211ah`

Branch `burst-halow`, from `3106819`. Not pushed. 2026-12-27. NumPy engine only: the GPU was down.

**HaLow is verified and confirmed, on the test transmitter at 1, 2 and 4 MHz and on one published recording at 2 MHz.** In 16 s of that recording 1,026 PPDUs were found and 1,012 frames passed their
check sequence. The four stored 900 MHz looks: see section 5.

| | highest level by design | on air | on the test transmitter |
|---|---|---|---|
| 2 MHz, short and long preamble | confirmed (FCS, 32 bits) | confirmed (published recording, 866 MHz) | confirmed, MCS 0 to 8 |
| 1 MHz | confirmed (FCS) | not seen | confirmed, MCS 0 to 10 |
| 4 MHz | confirmed (FCS) | not seen | confirmed, MCS 0 to 9 |
| 8 and 16 MHz | verified (width read from SIG) | not seen | no test signal |

## 1. What is built

- `nacw/core/wifi/s1g.py`: front end and DATA decoding. The S1G PHY is 802.11ac at a tenth of the clock, so the STF search, LTF timing and HT-SIG chain of `nacw/core/wifi/ppdu.py` are called at 2 MSps, unchanged. New: SIG-A of the
  long format, the 1 MHz format (searched on both halves of the 2 MHz cut), SIG tables, travelling pilots, 40 MHz-type tones for 4 MHz, tracking of phase and timing drift.
- `nacw/core/wifi/s1g_tx.py`, `nacw/synth/waveforms/wifi_halow_80211ah.py`: the test transmitter. It shares the tone tables with the receiver, not the chain.
- Stage 1: a record of its own, `wifi_halow`, tier C. Stage 1 never names a box from it, so no label changes unless PPDUs verify. Boxes narrower than 0.7 MHz are not searched.
- Stage 2: every 2 MHz channel of the US raster that the box reaches into. A 4 MHz PPDU seen on both of its halves counts once.
- Stage 3: one stream, BCC, one user. A 4 MHz PPDU is decoded from a cut of its own channel. **Not decoded:** LDPC, STBC, two or more streams, multi-user, 8 and 16 MHz.
- What leaves: formats, widths, MCS, lengths, counts, frame types, the Protected bit. The partial identifier in SIG is not read into any field; no address or name is parsed.

## 2. The bound

The weaker of two, over k PPDUs with different SIG fields among N SIG fields decoded:

- **Random bits:** (N p)^k / k!, p = the code words that pass, each with the ball of the errors found, over all words of the 96 (144) coded bits, and never less than the CRC-4, tail and fixed bits alone (2^-12). Measured on 160,000 random words:
  CRC-4 and tail hold in 2^-10.02 (2 MHz) and 2^-10.01 (1 MHz) of them, 2^-10 expected.
- **Another OFDM sender of the same clock and code:** p = 2^-(10 + fixed bits) times the share of LENGTH values that end where the power falls.

So one PPDU verifies when its power falls where SIG says and its LENGTH is telling. One cut short does not, nor one NDP, nor one 4 MHz PPDU at a high MCS whose single symbol many lengths fit. A CRC-4 never confirms.
Stage 3 counts one event a PPDU in the library's joint form: 32 bits net of the MPDUs and lengths tried in it, plus the SIG's chance net of the SIG fields decoded. With the plain form a lone frame on a channel with more than 256 tries fell under
24 bits (seen on the synthetic look: half of the 4 MHz boxes).

An all-zero SIG fails its CRC-4, an all-one SIG its tail. Constant payloads (0x00, 0xFF, 0x4E) confirm nothing.

## 3. Measurements on the test transmitter

SNR is the burst's power over the noise in 2 MHz, whatever the width. 20 cases a point, MCS 0 to 4 (and 10 at 1 MHz) at random, carrier up to 15 kHz off, 8 MSps input.

| cases of 20 verified / confirmed | 2 dB | 4 dB | 6 dB | 8 dB | 10 dB | 15 dB | 20 dB |
|---|---|---|---|---|---|---|---|
| 1 MHz, six PPDUs | 20 / 20 | 20 / 20 | 20 / 20 | 20 / 20 | 20 / 20 | 20 / 20 | 20 / 20 |
| 2 MHz, six PPDUs | 1 / 0 | 20 / 13 | 20 / 19 | 20 / 20 | 20 / 20 | 20 / 20 | 20 / 20 |
| 4 MHz, six PPDUs | 0 / 0 | 0 / 0 | 6 / 2 | 20 / 18 | 20 / 20 | 20 / 20 | 20 / 20 |
| 1 MHz, one PPDU | | 20 / 12 | 20 / 16 | 20 / 19 | 20 / 20 | 20 / 20 | 20 / 20 |
| 2 MHz, one PPDU | | 12 / 3 | 19 / 8 | 20 / 12 | 20 / 14 | 20 / 20 | 20 / 20 |
| 4 MHz, one PPDU | | 0 / 0 | 1 / 0 | 14 / 5 | 17 / 14 | 17 / 17 | 17 / 17 |

At 0 dB 12 of 20 cases at 1 MHz verify and 10 confirm; none at 2 or 4 MHz. The floor is the test that LTF1 repeats (0.7, about 3.7 dB), as in the other Wi-Fi ids.

**Time on NumPy, on a loaded machine:** 1.7 s per second of noise and per 2 MHz channel for the search. On the recording (2 of its channel's transmitters, 65 PPDUs a second) the search took 2.6 to 3.3 s and the decoding 0.6 to 0.9 s
per second of signal.

**Neighbours, three cases each at 25 dB:** `lora_us915`, `wisun_sun_fsk_900`, `landis_gyr_gridstream_900`, `itron_ert`, `zwave_908`, `ism900_fhss_beacon_a`, `uhf_rfid_gen2_reader_900`, `lte_downlink`, `nbiot`, and 802.11a/g, n, ac, ax, be and b at
a tenth of their clock. None is taken for HaLow, and none of them takes HaLow (for Wi-Fi: HaLow at ten times its clock).

**Against every waveform and hard source of the library** (`tests/test_negative_sets.py`, the slow cases of this id, 128): none is taken for HaLow at 20 dB, and HaLow is taken for none of them. Run before stage 2 got its batched rows,
which the host engine does not use.

## 4. A published recording

The description of 802.11ah at destevez.net comes with a published recording of a baby monitor (866 MHz, 3.84 MSps, 2024-12). The first 16 s were read, in pieces of 1 s; only counts were kept.

| | |
|---|---|
| SIG fields decoded / PPDUs kept | 1,027 / 1,026 (587 short, 439 long) |
| power falls where SIG says | 1,025 |
| PSDUs decoded / with a frame that passes | 1,014 / 966 |
| frames that pass their FCS | 1,012 of 1,984 checks |
| PSDUs passing at MCS 0 to 5 | 776 of 776 |
| MCS 6 / MCS 7 | 64 of 83 / 126 of 155 |
| level in every second | verified (log10 of the bound -73 to -146) and confirmed |

- **What this settles:** SIG and SIG-A tables, CRC-4, the long format, travelling and fixed pilots with their polarity, the 8-bit SERVICE field, tail at the end, A-MPDUs. The short guard interval passed on one PPDU.
- **LENGTH is rounded up to 4 octets by these radios.** Three shorter ends are therefore tried, and counted: hence more checks than frames.
- The failures at MCS 6 and 7: the author reports the same failures and retransmissions of those frames, so the transmitter is the likely cause.
- In pieces of 20 ms of the first second: 18 of 50 hold a PPDU, 17 of those are verified and confirmed.
- The band is the European one; the PHY is the same. The recording is not in the repository and no test needs it.

## 5. The four stored 900 MHz looks

**No label changed, and none is HaLow.** Each look was run whole in file mode on this branch (host stages, batch measurement) and compared with the reviewer's run of the base commit `3106819` under the same settings.

| look | boxes | boxes that differ | tight boxes that differ | HaLow labels |
|---|---|---|---|---|
| OTA 914-926 MHz, 12.5 MSps | 1,056 | 0 | 0 of 1,058 | 0 |
| sweep 913.75-926.25 MHz, 12.5 MSps | 426 | 0 | 0 of 433 | 0 |
| OTA 900-930 MHz, 30.72 MSps | 2,111 | 0 | 0 of 2,114 | 0 |
| sweep 899.64-930.36 MHz, 30.72 MSps | 1,920 | 0 | 0 of 1,944 | 0 |

Every column of the box tables is equal; the region tables differ in one column, a run time.

Few boxes of these looks are wide enough to be asked, so the verifier was also run on every whole 2 MHz channel: 38 channel cuts, 3,094 STF-like plateaus, one SIG field decoded, no PPDU.

**The whole path on a synthetic look** (50 MSps, four HaLow networks at 14 to 17 dB beside LoRa and SUN FSK): all four are named, on their channels and at their widths. 515 of 594 HaLow boxes are confirmed. The other 79 stay
the track's estimate: NDPs, and frames whose check failed at that SNR. A smaller look of this kind is a test.

## 6. What rests on the test transmitter alone

- The 1 MHz format as a whole. Its last two SIG flags (B24 travelling pilots, B25 NDP) are taken in the order the published standard has at 2 MHz; the draft has them the other way round. If that is wrong, 1 MHz PPDUs with travelling pilots are
  read as NDPs and not decoded; those without either flag are unaffected.
- The 4 MHz tones, pilots and interleaver; NDPs; MCS 8 and 9.

**What would prove it:** a receive-only capture near HaLow devices, 902 to 928 MHz: centre 911.3 MHz (off every channel), 50 MSps or more where the radio allows, else 30.72 MSps at 913.3 MHz; 10 s; the gain at which the noise floor is 10 dB above the
converter's. Nobody operates a device for it.

**Known limit:** a narrow burst that lies in time and band wholly under a HaLow PPDU can take the PPDU's label (seen with a Z-Wave transmitter placed inside a 4 MHz HaLow channel: 8 of its 10 boxes). The rule that attributes events to boxes is
shared by all wide waveforms and was not touched.

**A fault found outside this package:** the DATA pilots of 802.11n frames. Section 9.

## 7. Sources

- IEEE P802.11ah/D0.1, IEEE 802.11-13/0500r0 (public), clause 24.3 (23.3 of IEEE 802.11-2020): formats 24.3.2, STF and LTF 24.3.8.2.1.3 and 24.3.8.3.2 to .3, SIG tables 24-11, 24-14, 24-19, CRC-4 24.3.8.2.1.5 (its example is a test), DATA 24.3.9.
- TGah specification framework, IEEE 802.11-11/1137r15: the same 1 MHz sequences.
- "Decoding IEEE 802.11ah", destevez.net, 2025: the SIG flags as published in 802.11ah-2016; its notebook (CC BY 4.0) was read as a cross-check of the travelling pilots, no code was copied.
- US channels: IEEE 802.11-2020 annex E by the RIPE 89 HaLow slides and Linux `net/wireless/util.c`.
- The published standard itself was not opened: it is not free.

## 8. Owed

- The device tests, the whole fast suite on both engines, the negative sets on the device, the live list, the synthetic set (no scene was added, so no draw changes).
- `docs/catalog/UNVERIFIED.md` and `docs/US_WAVEFORM_MAP.md` regenerated from the corrected catalogue record.
- LDPC (HaLow chips offer it), 8 MHz DATA, 1 MHz duplicates, a native batch for stage 3 (stage 2 has one).

## 9. The DATA pilots of 802.11n (HT), a fix in the shared Wi-Fi engine

**Our receiver and our test transmitter held the four pilot values still; the standard turns them by one place a symbol. Corrected in both, in a commit of its own. On received one-stream 802.11n frames the frame check passed in
0 of 845 before and in 39 of 845 after.**

**What the standard says.** In DATA symbol n, pilot j of an HT frame of one stream has the base value at place (n + j) mod 4 of (1, 1, 1, -1), times p(n+3). Read in the public HT PHY proposal the clause comes from (IEEE 802.11-05/1102r4,
"Pilot Subcarriers": "symbol number modulo 4", "the pilot patterns are cyclically rotated over symbols") and, for VHT, in the public draft of its clause (IEEE 802.11-10/1361r3, "Pilot subcarriers", which takes the one-stream row of the HT table).
The formulas themselves are pictures in both files and were not readable; the direction of the turn is as the published notes on 802.11ah give it for the same clause, and the received frames fit it (below). The clauses of the
published standard, 19.3.11.10 and 21.3.10.10, were not opened.

**Tests after the change:** the Wi-Fi ids' own files 160 passed, 34 skipped (device, recordings); the slow negative cases with `wifi_ht_80211n` or `wifi_vht_80211ac` on either side 254 passed.

**What the code did.** `psdu.py` and `tx.py` used (1, 1, 1, -1) in every symbol. In three symbols of four, two pilots of the four then have the wrong sign and cancel the other two, so the phase correction is random. The round-trip tests passed because both
sides did it.

**Measured on received frames** (counts only; phase agreement before any tracking, 1 = all four pilots in phase):

| frames | data | held still | turned |
|---|---|---|---|
| 802.11n, one stream | `DroneDetect_V2`, 16 frames | agreement 0.48 | 0.996 |
| 802.11n, two space-time streams (STBC) | `DroneDetect_V2`, 107 frames | misfit 0.79 to 0.99 of the pilots' power | 0.14 to 0.50; the better fit in 97 frames |
| VHT, one stream | `T-PRIME`, 12 files, 364 frames | agreement 0.34 to 0.40 | 0.94 to 0.985 |
| **frame check, 802.11n, one stream, BCC** | `DroneDetect_V2`, the 28 files that hold such frames, of 40 read, Wi-Fi beside the aircraft | **0 of 845 frames** | **39 of 845 frames, 65 MPDUs** |

Most of the 845 frames are sent at MCS 4 to 7; where the SNR was looked at (16 frames) it was 8 to 14 dB, too little for those rates. That is the likely reason why no more than 39 pass.

**`T-PRIME` does not test it, and two other reasons explain why the library reads almost none of its files:**

| 12 files each | kept at the documented 31.25 MSps | kept at 19.53125 MSps | SIG fields that decode there, frame by frame |
|---|---|---|---|
| `802.11n` | 0 | 13 | 372 of 372 |
| `802.11ax` | 0 | 356 | 355 of 356 |

- **The sample rate is not the documented one.** The useful symbol of the files is 62.5 samples (250 for 802.11ax), so on the 20 MHz Wi-Fi clock they are at 19.53125 MSps. At 31.25 MSps nothing is found in any file.
- **The files named 802.11n hold no HT frame.** Every one that decodes is VHT (802.11ac): MCS 3, BCC, short guard. Their payload passes no frame check, with the pilots either way.
- **Frames that follow each other without a gap are dropped.** `ppdu.front_end` takes the length from L-SIG, which a short-guard frame rounds up to 4 us; the next frame starts 3.5 us before that and is taken for part of the one before, and so on
  down the file: 13 of 372 are kept. Not changed here.
- In the folder `RM_573C_1` the four files looked at (two n, two ax) hold nothing the front end finds at five rates from 19.53 to 40 MSps.
- The library does not decode the DATA field of VHT or HE frames, so no frame check can pass on them.

The stored looks below 100 MSps with 2.4 or 5 GHz Wi-Fi in them hold no HT frame: 1,164 non-HT, 13 VHT and 2 HE frames in 23 channel cuts.

**Lines changed:** `nacw/core/seq/wifi.py` `pilots` (a keyword `rotate`, off by default), `nacw/core/wifi/psdu.py` one call (`rotate=kind == "ht"`), `nacw/core/wifi/tx.py` `_pilots` (a keyword `turn`), its call for HT DATA and its call for the random VHT DATA
symbols. SIG fields and non-HT DATA are as before. One test holds each side to the clause by itself.

**Pinned files that may move, none re-pinned:** `tests/data/real_regions_ladder.csv`, five rows of the 100 MSps 2.4 GHz look that name HT; not run (100 MSps is over today's limit). The rows of the 5 GHz channel 36 look should not: it holds no HT frame.
The synthetic scenes use another generator (`nacw/synth/scenes.py`), so their pins cannot move.
