# Z-Wave Long Range (`zwave_lr_912`), 2026-12-27

New id for the two United States channels, 912 and 920 MHz. All three stages exist. It reaches **confirmed on its test transmitter**; it has **not been seen on air**, and its spreading code, preamble and delimiter rest on **one source**. Everything here was run on NumPy; the device runs are owed (last section).

## What differs from IEEE 802.15.4 at 2.4 GHz

The package was described as the 802.15.4 modulation moved to 900 MHz. The scheme is (half-sine O-QPSK, 4 bits a symbol, 32 chips a symbol, turns by 4 chips, odd chips inverted for symbols 8-15); the constants are not:

| | 802.15.4, 2.4 GHz | Z-Wave Long Range | source of the second column |
|---|---|---|---|
| chip rate | 2 Mchip/s | 800 kchip/s (100 kbit/s) | A: bit rate 100000, code length 32, 4 bits a symbol |
| symbol 0, first chip in bit 0 | `0x744AC39B` | `0xC8DD7892` | A only |
| preamble | 8 zero symbols | 80 before a frame, 16 before a beam | A only |
| delimiter | symbols 7, 10 (`0xA7`) | symbols 14, 5 (`0x5E`, low nibble first; A writes 122 with the first bit on air on top) | A only |
| length | PHY header octet, up to 127 | octet 7 of the MAC frame, counts all of it, 14 to 192 | A (after 8 header octets, check included), B |
| check | CRC-16 reflected, start 0 | CRC-16 `0x1021` from `0x1D0F`, high octet first, as Z-Wave at 100 kbit/s | A; the same polynomial and start value in ITU-T G.9959 8.1.3.9 |

A: Silicon Labs Gecko SDK 4.2, `platform/radio/efr32_multiphy_configurator/pyradioconfig/unit_tests/fixed_phy_xml/target_sim/ocelot/PHY_ZWave_100kbps_912MHz_OQPSK.xml` and `..._beam.xml`. The same configuration format gives `0x744AC39B` for the maker's 802.15.4-type modes, which fixes the order of the chips; the delimiter 229 of its 2.4 GHz mode (0xA7 with the first bit on top) fixes the order of the delimiter's bits. B: zwave-js, `packages/core/src/protocol/MPDU.ts` (header fields, read as a description). Channels and class of emission: 47 CFR 15.247, Silicon Labs public documentation.

The Z-Wave Alliance's own PHY and MAC specification was **not** opened: its site answers automated requests with 403. IEEE 802.15.4-2020 and G.9959 were not re-opened either; their constants are the ones the library already carries. The order in which octets enter the CRC is read from A's settings, identical to those of the 100 kbit/s mode; it is an inference, not a statement of the specification.

## What is built

- **Stage 1**: the id is offered by the record `ism_900_generic` (20 kHz to 2 MHz, bursty). No new record and no new variant, so that no other row can be relabelled. The catalogue record is filled in and its `unverified` list shortened. Before stage 3 has spoken the look-up calls such a burst `~ISM_900MHz_device/SUN-FSK` (its nearest variant).
- **Engine**: waveform files may import only `nacw/core`, so the chip search of `ieee802154_oqpsk` moved to `nacw/core/dsp/oqpsk_dsss.py` with the PHY's constants as a parameter (`ChipPhy`); the old names stay in the old module. Verdicts, bounds, events and fields of `ieee802154_oqpsk` on 40 cases (0 to 25 dB) are identical before and after (one hash over all).
- **Stage 2**: 8 zero symbols + delimiter, 319 chips, at most 80 wrong and at most 20 of them in the delimiter's 64. Bound for k frames: (4 N p)^k / k!, p = V(319, 80) / 2^319, N = windows x 4 chip phases, the 4 = 2 polarities x 2 channels. The carrier is estimated, not searched. One frame: 10^-18.5 a window, about 10^-13 in 0.1 s. The preamble is followed back to its start, which tells a beam from a frame and gives the burst's extent. `extent`: 0.96 MHz, burst.
- **Stage 3**: the CRC-16. In the library's joint form one frame gives 16 + 61.5 - log2 N bits, about 59 in 0.1 s: **one frame confirms**. By the CRC alone (16 bits) it would not. All zeros state a length of 0 and are refused; none of the constant frames of 14 to 192 octets passes the CRC, and one would be refused anyway. Beams carry no check: verified, never confirmed.
- **Returned**: frames, beams, lengths, types, flags, number of networks, whether the payload is a security encapsulation. No home or node id, sequence number, power report or payload.

## Measurements

SNR in 1 MHz while the burst is on, test transmitter, 40 cases of 90 ms a level, 364 frames a level, 4 MSps:

| SNR (dB) | -4 | -3 | -2 | -1 | 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|---|---|---|---|
| verified, of 40 | 1 | 4 | 35 | 40 | 40 | 40 | 40 | 40 | 40 |
| confirmed, of 40 | 0 | 0 | 0 | 0 | 2 | 22 | 40 | 40 | 40 |
| frames that pass, of 364 | 0 | 0 | 0 | 0 | 2 | 32 | 121 | 249 | 331 |

- Below 0 dB the cases that verify are below `min_snr_db` = 2 of the stages: the pipeline may not ask there.
- Time, both stages on NumPy: 1.0 to 2.3 s per second of signal, on a machine under heavy load from other work; no quiet figure was taken.
- One frame confirms at 4, 5, 12.5, 30.72 and 50 MSps input, 0 to 10 MHz off centre, with the frame's start and end within 60 us.
- A made recording (12.5 MSps, centre 2.3 MHz off the channel, 35 bursts, 18 dB, detector boxes given) through `nacw classify --attempt-decode`: 35 of 35 boxes confirmed as `ISM_900MHz_device/Z-Wave_LR`. With the channel busy 58 % of the time the same command, without the decode stages, left the track `signal`: the record asks for bursts.
- Neighbours, both directions, 2 seeds each at 25 dB: `zwave_908`, `lora_us915`, `wisun_sun_fsk_900`, `landis_gyr_gridstream_900`, `itron_ert`, `ism900_fhss_beacon_a`, `uhf_rfid_gen2_reader_900`, `ieee802154_oqpsk`: nothing taken. `ieee802154_oqpsk` slowed to 800 kchip/s: 0 of 6. A run of any one 802.15.4 symbol, at any turn, is at least 106 chips from this template (111 the other way); the threshold is 80.
- The slow negative cases that name this id (every hard source against it, it against every other waveform and the reverse, noise): 129 passed, no entry in `HARD_LIMITS` needed.

## Recorded data

The four stored 900 MHz looks and four further stored recordings below 100 MSps that hold a channel (7.0 s in all) were read with a script that cuts out 912 and 920 MHz only: 59 cuts of 0.23 s, **no preamble + delimiter in any**. So nothing is known about a real transmitter; the constants could still be wrong and this would look the same.

The four looks were run whole at `26b1097` (`--measure batch --stages host`, NumPy) against the reviewer's runs of the base commit `3106819`:

| look | boxes | boxes changed in any column | rows (tracks) | rows whose `decode_attempts` changed |
|---|---|---|---|---|
| OTA 914-926 MHz, 12.5 MSps | 1056 | 0 | 162 | 148 |
| sweep 913.75-926.25 MHz, 12.5 MSps | 426 | 0 | 29 | 18 |
| sweep 899.64-930.36 MHz, 30.72 MSps | 1920 | 0 | 36 | 7 |
| OTA 900-930 MHz, 30.72 MSps | 2111 | 0 | 84 | 33 |

No box and no tight box differs in anything. In all 206 changed rows (and in the text of `evidence` / `alternatives` of 14 of them) the only change is that `zwave_lr_912` is listed as tried and not verified; apart from that and the measuring time the rows are equal. `ieee802154_oqpsk` is not asked about in this band, so these looks say nothing about its moved search: for that there are the 40 bit-identical cases above, its own tests, and no recorded data.

## What would prove it, and how to capture it

A hub and one device of the Long Range kind within range, at any site where they are in use. Receive only: centre 915.7 MHz or 907.3 MHz (912 and 920 MHz both off centre), 50 MSps or more, several recordings of 2 to 10 s spread over an hour, since such devices send seldom. If bursts about 1 MHz wide stand on 912.0 or 920.0 MHz and this id stays silent, test the constants marked "A only" first: the delimiter's order, then the code.

## Owed

- Device runs (GPU down): `NACW_TEST_GPU=1 python -m pytest -q tests/test_narrowband_rows.py tests/test_stage_rows.py tests/test_grouped_ladder.py -k "zwave_lr or 802154 or native"`, then `NACW_BACKEND=cupy python -m pytest -q tests/test_wf_zwave_lr_912.py tests/test_wf_ieee802154_oqpsk.py tests/test_negative_sets.py -k "zwave_lr or 802154"`. The device path of stage 2 (`search_rows`) runs through the moved kernels and has not been executed since the move. Stage 3 reads its chips row by row, not in one kernel.
- The whole fast suite; a stored 2.4 GHz look with 802.15.4 against the base commit; the synthetic set with this id in `synth_more` of `ism_900_generic`, and the pins of `decodable` / `decode_attempts`.
- A stage-1 variant (800 kHz chip-rate line, 0.8 to 1.4 MHz wide) in place of the `SUN-FSK` guess.
