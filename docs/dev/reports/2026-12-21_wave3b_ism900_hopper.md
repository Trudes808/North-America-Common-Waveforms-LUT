## Wave 3B report: the 9.6 kBd FSK hopper in ISM 900 (branch `wave3b-ism900-hopper`, worktree `/home/sat3737/Documents/NACW-LUT-wave3b-ism900-hopper`, head `179d6a2` on main `47d67a9`, not pushed)

### What it is, and how sure
**I could not identify the hopper, so I built no waveform for it.** The brief says not to build under a guessed id, so nothing was registered with the stages. Instead I measured its full signature and decoded it, including a working integrity check.

**What it is:**
- **One emitter.** It sends a short 2-FSK beacon in every 31.250 ms slot.
- **Hop set:** a fixed 53-channel set at 361.816 kHz spacing, 905.58–924.40 MHz.
- **Payload:** each packet carries only a 16-bit slot down-count and a CRC-16 over it.
- **Bit stuffing:** the transmitter inserts the complement bit after 8 identical bits.
- **Same everywhere:** the same sync word, CRC preset, grid and hop order appear in all five ISM looks. They span 3 dates (2026-11-03, -10, -16) and 2 receivers (N320 and X410).

**Certainty of each part:**
- **Structure:** certain.
- **CRC:** 120 of 130 packets pass, across all 5 looks.
- **Name:** unknown. No catalog record or public source matched.

**Verified or confirmed in the pipeline:** nothing changed. No rows were re-pinned.

**Checked outside the pipeline** with the new survey tool:

| Look | Check holds |
|---|---|
| OTA 900–930 | 29 of 30 |
| OTA narrow | 32 of 33 |
| Sweep wide | 30 of 31 |
| Sweep narrow | 16 of 17 |
| X410 cut | 13 of 19 |

Every failing packet has a correlation quality q ≤ 0.86, i.e. ordinary bit errors.

**Figures:**
- The ISM 900 stage panel is unchanged, so I did not regenerate it.
- New figure `docs/figures/ism900_fsk_hopper.jpg` (I opened it). It shows:
  - every hopper packet boxed on the two OTA looks, solid where the CRC holds and dashed where it fails;
  - the LoRa packet;
  - one hop order across all 5 looks: 48 positions seen, 66 repeats, 0 conflicts;
  - the field falling 32.00 per second in every look;
  - one packet's discriminator trace with its fields marked.
- It contains no identities.

### Measurements
- **Timing**
  - Slot: 31.250 ms. The field falls −32.00 per second in every look (−32.001, −31.999, −31.999, −31.989, −32.015), with fit residual ≤ 0.025 slot.
  - Packet start sits 0–0.8 ms from the slot grid.
  - Packet length is about 12.0 ms (11.94–12.05 ms on isolated strong packets), so duty is about 38 %.
- **Channels**
  - f_k = 900.156 MHz + k × 361.816 kHz, k = 15..67. Per-look fitted spacing is 361.804–361.829 kHz with 0.1–1 kHz rms residual. The X410 sits 1.1 kHz higher.
  - 48 channels were seen with the CRC holding, plus k=17 seen once with the CRC failing.
  - k = 24, 28, 31, 35 were never seen. Their hop positions fell outside the 1 s wide looks, and the narrow looks cannot see them.
- **Hop order**
  - A fixed 53-position cycle: 1.656 s.
  - It runs continuously and is independent of the field.
- **Modulation**
  - 2-FSK, unshaped: transitions finish in under 0.05 symbol with a 120 kHz filter.
  - Symbol rate: 9595.8 ± 0.3 Bd (45 packets).
  - Deviation about ±20 kHz:
    - ±19.6 kHz from tone peaks (biased by the preamble's 4.8 kHz line spacing);
    - ±20.0 kHz mean, 20.5 kHz median from the discriminator at symbol centres (85 packets).
  - Modulation index about 4.2.
  - An averaged spectrum also showed a wide pedestal: −20 dB width 322 kHz at 3.8 kHz resolution, with the between-packet floor subtracted. I did not settle whether it is real or a measurement effect.
- **Frame, on air**
  1. About 0.95 ms of unmodulated carrier.
  2. Preamble: 32 bits of 1010….
  3. Sync: `1111101101110010101101011101110` (31 bits). Byte-aligned with the field, it is `0x7DB95AEE` after a `0x55` preamble; as sliced it is `0xFB72B5DD`.
  4. Field: 16 bits.
  5. CRC: 16 bits.
  6. Zero tail.
  - The complement bit after 8 identical bits is applied through the field, CRC and tail. 18 packets (for example every field 0xFFxx) pass only after de-stuffing.
- **The check**
  - CRC-16 using the reflected-0x8005 (0xA001) table, as in CRC-16/ARC and Modbus.
  - Computed over the field's two bytes in on-air order (MSB first), sent big-endian, preset 0x9942, no final XOR.
  - Bit-level proof: flipping the field's last bit changes the check by 0xC0C1 (table entry 1); flipping the bit before changes it by 0xC181 (table entry 2).
  - The preset is equivalent to an unsent 2-byte prefix (Modbus init 0xFFFF with prefix 0x05A3, or ARC with 0xFA5C). The data cannot say which, because only the field varies.
  - The X410 look, 2 weeks later on another receiver, independently solves to 0x9942 on 13 of 13 checked packets.
  - The preset may be a per-system value rather than a protocol constant.
- **Field**
  - Field = 0xFFFF − (slot number within the cycle). Observed range 0xF9AC–0xFF07.
  - OTA pair: hop order and field agree on 780 slots between the two looks. The metadata clocks say 811.9, about 1 s off.
  - Sweep pair: hop order gives 772 slots (wall clock 771.3), and the field rose by 1148. That means one reset of 1920 slots, so the cycle is 60.000 s. If the timestamps were 1.6 s off, 1867 or 1973 slots would also fit.
- **Emitters:** one per look — one packet per slot, one field sequence, one hop order.
- **Strength:** packet peaks are 12–26 dB above the per-bin median in a 15 kHz STFT.

**Hardware hint (not an identification):**
- 9595.87 Bd is exactly the 9.6 kBd setting of a TI CC1100/CC1101/CC110L/CC1110/CC430 on a 26 MHz crystal (DRATE_E 8, M 131).
- 361.816 kHz is exactly CHANSPC_E 3, M 200 on the same chip.
- The deviation is near DEVIATN 20.63 kHz.
- A 32 MHz Semtech SX123x can make the same spacing (5928 steps) and 9595.2 Bd, which is 1.7 σ from the measurement.
- A 30 MHz Si443x cannot (360/370 kHz steps; 9597.8 or 9600 Bd).
- The framing (unrepeated 32-bit sync, stuffing, software CRC) is not the CC11xx packet handler's.

### Identification
- **Catalog records that fail:**

| Record | Why it does not fit |
|---|---|
| Gridstream | no 8N1 framing, sync differs, grid 100/300 kHz |
| Itron ERT | OOK |
| Wi-SUN | 50 kbps+, 200/400 kHz grid |
| Sidewalk FSK | 50 kbps |
| SiK | 2DD4 sync, 250 kHz grid, no 9.6 rate |
| Z-Wave | fixed channel, Manchester |
| XBee 900HP | 400 kHz grid, 10 kbps |
| XBee XSC | 25 frequencies |
| Elster | 400 kHz grid, 35.7 kchip/s |
| Davis | 19.2 kbps, 2.5 s period |
| LaCrosse / consumer 915 sensors | not hopping |

- **Web searches**, protocol parameters only, 11 queries. Nothing matched:
  - the sync word in 5 byte and bit orders;
  - "361.8 kHz" spacing;
  - 31.25 ms dwell;
  - stuffing after eight identical bits;
  - CC1101 + 9.6 kbps FHSS beacon;
  - wireless clock systems. The 60 s cycle suggests a minute-framed sync beacon, but the vendor sources found exclude the ones checked: Sapling and Safran WiSync are 915–928 MHz, a US patent (US7522688) uses 51 channels in 915–928, and Pyramid uses 128 channels.
- **Signature for a later record:**
  - 2-FSK, 9595.9 Bd, ±20 kHz.
  - 53 channels at 361.816 kHz, 905.58–924.40 MHz.
  - One packet per 31.25 ms slot, 12 ms per packet.
  - Preamble + 31-bit sync above, stuffing after 8 identical bits, 16-bit field, CRC-16 as described.

### Verifier bound, check, detection, GPU, negative sets
- **Not built:** no verifier, demodulator, test transmitter, GPU audit, negative-set run or re-pin.
- **Suggested form for a future record:** the joint form. The packet's CRC-16 is worth 16 bits and earns its sync term (63-bit preamble+sync). There is no FEC.
- **Prototype detection** (the survey tool's tone-correlator demodulator), synthetic packets, 40 per point, SNR in 120 kHz:

| SNR | Pattern found | Check holds |
|---|---|---|
| −6 dB | 9/40 | 2/40 |
| −4 dB | 39/40 | 7/40 |
| −2 dB | 40/40 | 28/40 |
| 0 dB to 12 dB | 40/40 | 40/40 |

So about 90 % of packets pass the check at 0 dB. Noise alone gave no checked packet in the tool's own test.

### Item 4: the next strongest thing in ISM 900
Bursts not explained by the hopper or LoRa are all weak, and none has a two-level discriminator; I probed the strongest of each:
- 915.50 MHz: 41 ms, about 10 kHz wide, 5 dB.
- 919.58 MHz: about 30 ms cluster, 12 dB peak.
- 923.96 MHz: 0.56 ms CW-like pulses, 17–19 dB peak, roughly 66–267 ms apart.
- 926.06 MHz and 916.39 MHz: 3–5 dB.

None sits on the 500 kHz RFID raster, and none shows a structure a verifier could test. **I found nothing in ISM 900 worth a stage 2 beyond LoRa and this hopper.**

### Tests run
- `tests/test_survey_fsk_hopper.py`: 6 passed. Covers the stuffing rule, the check differences, a synthetic round trip at 20 and 10 dB, and noise.
- Fast suite on NumPy with 4 BLAS threads: 1713 passed, 108 skipped, 1 failed. The failure is the known thread-dependent `tests/dsp/test_channelizer.py::test_extract_matches_legacy_numpy[cf32_le]` (relative error 1.15e-5 against 1e-5, the same one the wave 3A report noted). It passes with default threads.
- No GPU runs.

### Commits
- `ed13cf7`: `tools/survey_fsk_hopper.py` and `tests/test_survey_fsk_hopper.py`.
- `179d6a2`: `tools/plot_fsk_hopper.py` and `docs/figures/ism900_fsk_hopper.jpg`.
- Main has no new commits, so no merge was needed.

### For the shared code later
- `crc16_a001(data, preset)`: the reflected table with a preset. `nacw/core/fec/crc.py` has no ARC/Modbus form.
- Run-length `stuff` / `destuff`.
- Both are in `tools/survey_fsk_hopper.py` and should move to `nacw/core/fec/crc.py` and `nacw/core/bits.py` when a record is written.

### Not finished
- The protocol's name.
- The 4 never-seen channels and 5 hop positions.
- The 60 s cycle relies on metadata timestamps with about 1 s error.
- The spectral pedestal.
- The stage-1 record, verifier, demodulator and transmitter, which wait for an id.

### Where things are
Scratch scripts and runs are in `/tmp/claude-1072903897/s/319337503655/scratchpad/w3b/`; per-look survey JSON is in `/tmp/claude-1072903897/s/319337503655/scratchpad/w3b/runs/tool/`.
