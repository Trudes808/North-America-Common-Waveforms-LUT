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
  - Computed over the field's two bytes in on-air order (MSB first), sent big-endian, from a fixed preset, no final XOR (the value is withheld since round 2: it may be a system identity).
  - Bit-level proof: flipping the field's last bit changes the check by 0xC0C1 (table entry 1); flipping the bit before changes it by 0xC181 (table entry 2).
  - The preset is equivalent to an unsent 2-byte prefix (a Modbus or ARC register over two bytes that are not sent). The data cannot say which, because only the field varies.
  - The X410 look, 2 weeks later on another receiver, independently solves to the same preset on 13 of 13 checked packets.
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

## Round 2: the beacon as a waveform, `ism900_fhss_beacon_a` (branch `wave3b-ism900-hopper`, main `70de0ef` merged)

The coordinator changed the instruction: build it under an id that claims nothing. It is registered as
`ism900_fhss_beacon_a`; the label is `ISM_900MHz_device/FHSS_FSK_beacon_A`. The protocol is still unnamed. If a name turns
up, only the id's docstrings and the variant text change.

### ISM 900 looks before and after (file mode, NumPy, M12-S masks / preprocessed sweep; final code on main 70de0ef)
| look | tracks confirmed | boxes confirmed | notes |
|---|---|---|---|
| OTA 900-930 MHz (pinned, legacy) | 1 -> 4 (LoRa + 3 beacon) | 1 -> 5 (LoRa + 4 beacon, identity-linked) | the beacon is "in band" on 33 tracks; only 8 of the 30 packets in the record have any detector box |
| OTA 914-926 MHz (2 s) | 0 -> 3 | 0 -> 7 | channels 38-42 lie in no tile this look holds whole (below) |
| sweep 899.6-930.4 MHz | 0 -> 1 | 0 -> 13 (+24 boxes "contain" a packet: wide boxes the packet covers < 0.3 of) | |
| sweep 913.8-926.3 MHz | 0 -> 8 | 0 -> 15 | 1 box takes the beacon as track estimate; channels 38-42 as above |
| X410 902-928 MHz part of the 654-1146 MHz look (0.137 s analysed) | 0 -> 0 | 0 -> 0 | its 6 ISM tracks get no stage-1 candidate, so no waveform is tried |

Nothing reaches only "verified" on its own in any look: a single packet, or packets on one or two channels, no longer
verify by themselves (below). The packets are confirmed per box, through the identity the whole band confirms.

**Why so few boxes.** The detector (M12-S) boxes most of the ISM band as 0.1-2 ms fragments of the 1 MHz spur comb. On
the pinned OTA look, 22 of the 30 beacon packets the survey lists have no box at all, so they cannot be labelled whatever the stages find.
The whole-band search finds all 31 (30 complete bodies on one preset). The stages are not the limit here; the detector is.

**Figures (regenerated, opened):**
- `docs/figures/stages_file_stress.jpg`, ISM 900 panel:
  - 5 confirmed boxes (4 beacon, 1 LoRa) and 4 confirmed tracks;
  - the "in band only" lane marks the beacon across 900-928 MHz;
  - the 76 "~...FHSS_FSK_beacon_A" estimate boxes at 910.0 MHz are the defect below.
  - The other panels come from the runs main's figure was made from.
- New `docs/figures/stages_file_ism900_sweep.jpg`: both sweep looks.
  - Wide look: 13 confirmed boxes, plus dashed "contains" boxes.
  - Narrow look: 15 confirmed boxes across 8 tracks.
- No identities in either.

### A defect, not pinned
Track 24 of the OTA look is a spur-comb track at 910.0 MHz with 77 boxes.
- One of those boxes holds a hop packet (channel 27, 909.925 MHz), and that box is correctly confirmed.
- The file pipeline then retargets the whole row to the beacon ("boxes: 1 of 1 own-evidence boxes carry it").
- As a result, the other 76 spur boxes take `~ISM_900MHz_device/FHSS_FSK_beacon_A` as their track estimate.

This is the retarget and estimate rule in `nacw/pipeline/` (cascade retarget, boxes estimate), not something the
waveform can tell apart. A rule that wants the own-evidence boxes to be a real share of the track's boxes would avoid it.
Track 24 keeps its pinned row, and the box summary keeps those 76 boxes under `~spur_comb_1MHz`. So
`tests/test_real_captures.py` (ISM 900, all engines) fails on exactly this until the rule is settled. The diff it
prints is the track-24 row and two box-summary lines.

A second defect of the same kind was fixed inside the waveform.
- An always-on track owns every event that overlaps its band, and lends its level to all its boxes.
- On the sweep look, a 270 kHz always-on line between hop channels 25 and 26 owned the packets at its two edges. It was
  verified, and so were its 102 boxes.
- The fix: a set of packets now verifies on its own only when it lies on at least 3 grid channels (`MIN_CHANNELS`), as a
  hopper does. Requiring the hop only narrows what verifies, so the bound stays a bound.
- The general rule (an always-on track owning an event at its band edge) is `nacw/pipeline/attribution.py`'s.

### Stage 1: why no record of its own
The coordinator asked for a record with the hop grid as its raster. `tests/test_library.py` freezes the library:
- the entry set must equal `tests/data/library_corrected.json`;
- the difference from f60ea81 must be "nothing added";
- only `waveforms:` lists may grow.

So the waveform is reached through `ism_900_generic`'s `waveforms:` list. Every `ISM_900MHz_device` candidate track tries
it. The search is cached per source, so it runs once per capture. The label comes from the demodulator's variant.

Adding the record means re-pinning the library files and changing that test: a decision for whoever owns the library.
Without it, wide boxes are not split along the hop grid. The record text is ready:

```yaml
id: ism900_fhss_beacon_a
label: ISM_900MHz_device          # the variant FHSS_FSK_beacon_A comes from the demodulator
name: Unidentified 9.6 kBd FHSS 2-FSK beacon (protocol not named; measured 2026-11-03..16, N320 and X410)
service: unlicensed
tier: B
parent: ism_900_generic
freq_ranges_hz: [[905.4e6, 924.6e6]]
band_exclusive: false
raster: {spacing_hz: 361816.40625, offset_hz: 900.156e6}      # k = 15..67
bandwidth_hz: {min: 40.0e3, nominal: 120.0e3, max: 360.0e3}  # M12-S boxes on its packets: 90-360 kHz
temporal: bursty
burst_s: {min: 1.0e-3, max: 13.0e-3}                         # 12 ms packets, often boxed in fragments
iq_signature: any
descriptor: {modulation: [fsk], envelope: constant, symbol_rate_hz: [{value: 9595.87, tol: 0.01}],
             deviation_hz: {peak_min: 15.0e3, peak_max: 25.0e3}, timing: {burst_s: {min: 1.0e-3, max: 13.0e-3}}}
requires: [raster, bandwidth]
waveforms: [ism900_fhss_beacon_a]
notes: "Unidentified. Excluded: Gridstream (UART framing, 100/300 kHz grid), Itron ERT (OOK), Wi-SUN (50 kbps+), Sidewalk FSK (50 kbps), SiK (2DD4 sync, 250 kHz grid), Z-Wave (fixed channels, Manchester), XBee 900HP (400 kHz grid, 10 kbps), XBee XSC (25 channels), Elster (400 kHz grid), Davis (19.2 kbps), wireless clock systems found (915-928 MHz only)."
```

### Stage 2 (`nacw/stage2_verify/waveforms/ism900_fhss_beacon_a.py`, core in `nacw/core/fhss_beacon.py`)
**Carriers are grid tiles (the batched contract of phase 8P).**
- Every box of the band gets the same carrier candidates (`centres`): the tiles of 14 adjacent grid channels whose
  5.4 MHz cut lies wholly inside the source. There are four tiles: k = 15-28, 29-42, 43-56 and 57-67.
- The base carrier loop runs with `all_channels`. It tries every tile and merges the tiles that verify
  (`Verifier.merge_channels`: their events, the sum of their searches), so the whole band's packets back every box.
  There is no `verify()` of my own.
- A narrow look loses the channels of a tile it does not hold whole (channels 38-42 in the 914-926 MHz looks).
- `verify_rows` / `demod_rows` are native (`rows_native`, `max_rows` 16, `row_bytes_factor` 24): every channel of every
  row goes into one channel batch, with cuts of one length sharing a search.
- Each row's result equals `verify_iq` / `demod_iq` on that row alone, and its `search` is that row's own (tested).
- A memo keyed by recording, window and tile answers the same tile asked for by another box. The GPU audit turns it off.

**The search of one tile.**
- The cut is split into channel rows by one FFT and one batched IFFT at 240 kHz.
- A per-sample soft symbol comes from the two tone powers over one symbol.
- The 63-bit preamble + sync is correlated at 9595.87 Bd. The best position per pattern-length block becomes a
  candidate.
- For each candidate: its 63 hard pattern errors; 40 body bits de-stuffed into field and check; the implied preset.
- Everything runs on the arrays' device. One `nonzero` and one transfer of the kept candidates go to the host at the end.

**Bound.**
- Every sample of every channel row is a window. N is summed over the tiles merged: about 1.26e7 on a 1 s, 53-channel look.
- A packet's term is p = sum_{i<=e} C(63, i) 2^-63, with its own error count e (at most 8).
- k packets combine in the Poisson form, and only when they lie on at least 3 grid channels.

| case | log10 Pfa |
|---|---|
| one packet alone, e = 0 | -11.9 (not credited alone) |
| one packet alone, e = 8 | -2.2 |
| three packets with e = 0 on three channels | -36.4 |
| the OTA look (31 packets on 31 channels, 26 / 2 / 3 with 0 / 1 / 2 errors) | -388 |

**Identity-linked (`bound_linked`).** A packet whose implied preset is one of n_known presets confirmed elsewhere is worth
p n_known 2^-16 per window.

### Stage 3 and the check (`nacw/stage3_demod/waveforms/ism900_fhss_beacon_a.py`)
**The preset is recovered, not assumed.** A packet implies exactly one preset, because preset -> register is a bijection
(checked over all 65536 values; `core.fhss_beacon.implied_preset`). A system with another preset therefore confirms: the
test transmitter draws a random preset per case. The preset found is reported in `fields["system_preset"]` and is never
in the evidence text, the pinned rows or the figures.

**Own packets: the LE link form.** k distinct packets implying one preset, among the n complete packets of the whole
search, are worth 16 (k - 1) - log2 C(n, k) bits.
- There is no sync term. Under a genuine sync around random bodies the sync is no evidence, and this figure needs none.
- One packet is worth 0 bits.
- Two of 30 are worth 7.2 bits; three are 20.0; four are 33.2.
- On air:
  - OTA 900-930: 30 of 31 packets agree, 30 x 16 - 16 - log2 C(31, 30) = 459 bits.
  - Narrow OTA: 33 of 35 packets agree.
  - Sweep: 30 of 31 and 16 of 17.
- An identity is confirmed (`confirmed_identities`) when its figure reaches 24 bits.

**Linked packets: the joint form, with the 16-bit floor of the base.**
- A packet whose preset is known is a located packet with a 16-bit check tried against n_known presets.
- With n_known = 1, c - log2 m = 16 reaches the floor, and the packet is worth 16 - log2 p - log2 C(N, k).
- One packet with 0 pattern errors, N = 1.26e7: 16 + 63.0 - 23.6 = 55.4 bits. The pipeline takes 1 bit for the choice,
  so the confirmed boxes show 54.4.
- With 4 errors: 16 + 43.7 - 23.6 = 36.1.
- With n_known = 2 the floor is missed, and the packet counts 16 - log2(tried) bits.
- `tests/test_wf_ism900_fhss_beacon_a.py::test_one_linked_packet_the_arithmetic` holds these numbers.

**The slot count** falls by exactly 32.00 per second in every look. It is reported as a measurement (`field_change_per_s`)
and not counted as evidence: a bound for it would need the cycle reset modelled.

**Fields.** Packets; complete bodies; channels seen; systems; packets and channels of the system; the slot-count slope.
- Payload `none` (a slot count only).
- Encryption: nothing to read.
- Variant `FHSS_FSK_beacon_A`.

### Tests and results
**Registry-driven tests, all for this id** (`-m "slow or not slow" -k ism900_fhss_beacon_a`, final code): 124 passed.
- Negative sets: 66 pairs both ways, plus noise over many seeds: zero false verifications, zero false confirmations.
- Box-level negatives: 46 pairs plus noise: no box verifies or confirms.
- Round trip: 4 SNRs.
- Handoff and description tests.

**`tests/test_wf_ism900_fhss_beacon_a.py`:**
- The CRC against the transmitter's independent bit-serial CRC.
- The measured table differences.
- The preset bijection and recovery.
- `destuff_rows` against the string form.
- Another preset confirms (4 seeds).
- Genuine preamble + sync around random bodies: 40 seeds. No result confirms, no identity is confirmed, no one-packet
  box reaches 24 bits, and any chance agreement stays below 24.
- The linked and agreement arithmetic.
- `verify_rows` / `demod_rows` over cuts of two lengths equal each cut alone, with and without handoffs.
- NumPy against CuPy (gpu).
- The four N320 looks (data, slow): one preset in every look, the slot count at -32.00/s.

`tests/test_box_negative.py`: the identity-linked set now names this id. `tests/test_stage_rows.py`: the native set names it
(verifier and demodulator); its row-independence test runs it on NumPy and CuPy.

**Detection curve** (20 trials per point, SNR in 120 kHz, 9 packets per case):

| SNR (dB) | -5 | 0 | 5 to 30 |
|---|---|---|---|
| verified | 1.0 | 1.0 | 1.0 |
| confirmed | 0.05 | 1.0 | 1.0 |

So 90 % verified at -5 dB (the lowest tested) and 90 % confirmed at 0 dB.

**Speed** (load about 250, others' suites running):
- The four tiles of the OTA 1 s look (7.68 MSps cuts) take 5.98 s on NumPy and 0.23 s on CuPy, with identical results
  (26x).
- A file-mode run of the OTA look (legacy engine, NumPy) takes 63-75 s, against 69 s on main for the narrow look. That
  is within noise: one search per tile and recording.

### Re-pinned (on main 441fcf3's files, legacy engine; commit `c4f7e4c`; they hold on main 70de0ef under all four engines)
- **OTA ISM 900: 35 rows.**
  - 30 rows: `decode_attempts` (the beacon tried) and `in_band` (`ism900_fhss_beacon_a:confirmed`).
  - Tracks 42 and 47: candidate -> confirmed `ISM_900MHz_device/FHSS_FSK_beacon_A`, with integrity bits 54.4, payload,
    encryption, verified_by and box columns.
  - Track 40: one box confirmed.
  - Tracks 22 and 65: `box_contains` / box labels.
- **Box summary:**
  - +4 confirmed identity-linked;
  - +2 contains;
  - `~ISM_900MHz_device` estimates 33 -> 30;
  - spur always-on 1166 -> 1165;
  - spur estimates 774 -> 773;
  - unlabelled 107 -> 106.
- **Track 24 is not pinned** (the defect above).
- **Synthetic:** 6 rows of `lut_synth_regions_ladder.csv`, `decode_attempts` only. These are the ISM generic, LoRa 01/02
  and Z-Wave cases, whose ISM tracks now try the beacon. Labels are unchanged; no score row changes.

### GPU readiness (`tools/audit_gpu_stages.py`, memo off; GPU free at the time, the machine loaded)
**`synth`** (9 test-transmitter cases, with the stages on host and on device arrays):

| measure | value |
|---|---|
| exceptions | 0 |
| differing results | 0 |
| largest abs dlog10 Pfa | 0 |
| device-to-host copies per call | 2 (0.6 kB): the `nonzero` and the packed table, `core/fhss_beacon.py` 289 / 293 |
| host-to-device copies per call | 7 (constant tables) |
| kernel launches per call | 914 (the 63-tap correlation and the 40-bit de-stuffing loop) |
| synchronisations per call | 5 |
| host vs device | 0.909 vs 0.051 s per signal-s (17.8x) |

The demodulator makes no copy and no launch: it decodes the handoff.

**Tolerance study** (57 cases: 8 seeds x 7 SNRs from -12 dB relative to 20 dB absolute, plus noise, results only): 0
flips, 0 differing results, largest abs dlog10 Pfa 0.

**Real captures on the device engines.** `tests/test_real_captures.py` (ISM 900) under `batch-cupy` and
`batch-cupy-device`:
- 0 stage fallbacks;
- every row equal to the pins except track 24 (the defect), as under `legacy` and `batch-numpy`.

`tests/test_stage_rows.py` and `tests/test_row_independence.py` pass on CuPy. My GPU tests pass: 34 selected.

### For the shared code later
- `crc16_a001`, `crc16_a001_words` and `implied_preset` belong in `nacw/core/fec/crc.py`.
- `stuff`, `destuff` and `destuff_rows` belong in `nacw/core/bits.py`.
- `channel_rows` (one FFT, every channel of a grid as a row) belongs in `nacw/core/dsp/`.

All are in `nacw/core/fhss_beacon.py` for now. Phase 8S's `gf2.crc_ragged` should be able to compute crc(field, 0):
poly 0x8005, refin and refout, init 0, a 16-bit message. I have not tried it. The preset recovery (the inverse table
`ZINV`) is not among its forms and stays mine.

### Not finished
- The protocol's name.
- A stage-1 record of its own, with the raster for the splitter (blocked by the frozen library, above).
- The retarget defect (track 24), which is in the pipeline.
- The X410 look gets no beacon label: its ISM tracks never reach a stage-1 candidate.
- The detector boxes only 8 of the 30 packets on the pinned look.
- The slot count as a bounded second check.
- Suites at the end: see the last section.

### Suites at the end (final code, main 70de0ef merged)
- Fast suite, NumPy, GPU tests off: 1844 passed, 173 skipped, 1 xfailed, 0 failed.
- `tests/test_real_captures.py`, ISM 900, under `legacy`, `batch-numpy`, `batch-cupy` and `batch-cupy-device`: each
  fails on track 24 only (the defect above, 16 column differences). There are no stage fallbacks on the device engines.
  The other eight captures were not run by me.
- Registry-driven tests for this id: 124 passed. The genuine-sync negative with 40 seeds: passed.
- Real ISM looks (data, slow): 1 passed.
- GPU tests touching the beacon and the batched contract: 34 passed.
- The synthetic set was run on the 8 ISM / LoRa / Z-Wave captures only (legacy). Its 6 re-pinned rows were not re-run
  under the other engines.

### Commits of round 2
| commit | what |
|---|---|
| `f2094c6` | the waveform |
| `c4f7e4c` | re-pin |
| `16541dc` | figures before the merge |
| `948e437` | merge of main 70de0ef |
| `f833fd9` | the batched contract: tiles, base carrier loop, `rows_native` |
| `03864a0` | figures on the merged tree |
| this commit | report |


## Round 3: the track share rule, the beacon's own record, a clean hand-in (main `70de0ef`)

### The track share: no gap in the data; minimum 0.05
**What was measured.** Every track labelled at verified or above was tabulated, using the current code (legacy runs of
the nine stress captures, and the sweep looks from earlier runs). For each: the share of the track's airtime x bandwidth
held by the boxes that carry the label's waveform from their own (or identity-linked) evidence, over ALL the track's
boxes. Always-on tracks own their band and are left out. Single-box tracks are 1.0 by construction.

Multi-box tracks, nine stress captures plus sweep looks:

| share of the track's area | 0.001-0.01 | 0.01-0.03 | 0.03-0.05 | 0.05-0.1 | 0.1-0.2 | 0.2-0.3 | 0.3-0.5 | 0.5-0.7 | 0.7-0.9 | 0.9-1 |
|---|---|---|---|---|---|---|---|---|---|---|
| label from its boxes (165 tracks) | 2 | 4 | 8 | 25 | 34 | 23 | 34 | 22 | 6 | 7 |
| label from the ladder (87 tracks) | 0 | 2 | 3 | 1 | 12 | 5 | 15 | 9 | 18 | 22 |

**There is no gap.** The shares run continuously from 0.007 upward. The case that prompted the rule (OTA ISM 900 track
24: 1 of 77 boxes, 0.022 of its area) sits among 2.4 GHz tracks, each relabelled from one confirmed box:
- the narrow look's tracks 196 (0.007), 118 (0.010), 157 (0.022) and 335 (0.033);
- the 100 MSps look's track 190 (0.039).

Every way of drawing the line therefore cuts through 2.4 GHz cases too. I chose **MIN_TRACK_SHARE = 0.05** (a
twentieth of the track):
- below it, every case is one confirmed box (two in one case, 2 of 29) in a track of 3 to 77 boxes;
- the largest relative step in the low tail lies just above 0.033;
- the next values from 0.039 to 0.048 are the same kind of case.

Stress captures only, the rows each candidate minimum would change:

| minimum | label from its boxes | label from the ladder |
|---|---|---|
| 0.02 | 2 | 2 |
| 0.03 | 4 | 2 |
| 0.05 | 12 | 3 |
| 0.10 | 34 | 3 |

The tracks below 0.1, stress captures:

| source | capture | track | waveform | level | boxes | share |
|---|---|---|---|---|---|---|
| boxes | ism2g4 2419-2431 | 196 | bluetooth_le | confirmed | 1/36 | 0.0072 |
| boxes | ism2g4 2419-2431 | 118 | bluetooth_le_data | confirmed | 1/21 | 0.0104 |
| ladder | ism2g4 2419-2431 | 365 | bluetooth_classic | verified | 1/8 | 0.0182 |
| ladder | ism2g4 2387-2487 | 47 | bluetooth_le_data | confirmed | 1/37 | 0.0198 |
| boxes | ism2g4 2419-2431 | 157 | bluetooth_classic | confirmed | 1/8 | 0.0216 |
| boxes | ism900 900-930 | 24 | ism900_fhss_beacon_a | confirmed | 1/77 | 0.0217 |
| boxes | ism2g4 2419-2431 | 335 | bluetooth_classic | confirmed | 1/7 | 0.0333 |
| boxes | ism2g4 2387-2487 | 190 | bluetooth_classic | confirmed | 1/14 | 0.0385 |
| ladder | ism2g4 2387-2487 | 155 | bluetooth_classic | verified | 1/15 | 0.0404 |
| boxes | ism2g4 2387-2487 | 107 | wifi_ofdm_80211ag | confirmed | 1/6 | 0.0420 |
| boxes | ism2g4 2387-2487 | 192 | bluetooth_classic | confirmed | 1/5 | 0.0434 |
| boxes | ism2g4 2419-2431 | 321 | bluetooth_le_data | confirmed | 1/3 | 0.0469 |
| boxes | ism2g4 2419-2431 | 114 | bluetooth_classic | confirmed | 2/29 | 0.0471 |
| boxes | wifi5g ch36 | 120 | wifi_ofdm_80211ag | confirmed | 1/3 | 0.0471 |
| boxes | ism2g4 2419-2431 | 329 | bluetooth_le_data | confirmed | 1/6 | 0.0482 |
| boxes | (22 more) | | | | | 0.052-0.097 |

The constant is one line in `nacw/pipeline/boxes.py`. The table above says what a different value would change.

**The rule as built** (`nacw/pipeline/boxes.py`, `cascade.py`, `attribution.py`):
- **The boxes.** `from_boxes` reports `track_share` (the waveform's own-evidence boxes over all the track's boxes, by area).
  `add_box_labels` lets a track follow its boxes only from MIN_TRACK_SHARE up. Below it, the track keeps what the
  ladder and stage 1 gave it, and the confirmed boxes keep their own labels.
  - `box_minority` lists the waveform with its boxes.
  - `label_share` says "<waveform> below the track share: k/n boxes, s of the track's area (< 0.05)".
  - Boxes without evidence keep the estimate of the track's own label, never the minority's.
  - A level rise of the track's own waveform still follows the boxes at any share: the label does not change.
- **The ladder, consistent with it.** In `apply_ladder`, a waveform at verified or above whose own events lie in less
  than MIN_TRACK_SHARE of the track's area (`Support.area_share`: the core boxes holding its events, unpadded, over all
  of them) does not settle a non-always-on track. Its level stays in `decode_attempts`. The existing ranking (box
  count share, MAJORITY 0.5) is unchanged above the minimum.
- **Always-on tracks** are unchanged, by both rules.

**A general form of the always-on guard (proposal, not built).** An always-on track owns every event that overlaps its
band. In file mode, an event from a waveform whose record marks it as a hopper could instead count as the always-on
track's contents, never its label, when the event is narrower than the track and lies at its band edge. It would need
a "hopper" flag on records, so I did not build it. The waveform's own guard (a set of packets verifies alone only on 3
or more grid channels) stays.

### Rows the rule and the record changed (legacy engine; generated list: `tests/data/box_rows_changes_wave3b_round3.md`)
| capture | category | rows |
|---|---|---|
| ism2g4 2419-2431 (narrow) | track share: boxes below 0.05, the track keeps its own label | 7 (tracks 114, 118, 157, 196, 321, 329, 335: Bluetooth confirmed -> `signal`, stage 1 had no label) |
| ism2g4 2419-2431 (narrow) | track share: the ladder no longer settles the track | 1 (track 365, `~Bluetooth_BR_EDR` verified -> `signal`) |
| ism2g4 2387-2487 (100 MSps) | track share: boxes below 0.05 | 3 |
| ism2g4 2387-2487 (100 MSps) | track share: the ladder no longer settles the track | 2 |
| wifi5g ch36 | track share: boxes below 0.05 | 1 |
| ism900 900-930 | the beacon's record: which tracks stage 1 sends to it (attempts, ties, in-band notes) | 24 |
| ism900 900-930 | box columns only (track 24: its hop box is a minority, the spur-comb track keeps `~spur_comb_1MHz`) | 1 |
| ism900 900-930 | texts (LoRa track 30) | 1 |
| synthetic set | the beacon's record (`decode_attempts`) | 3 |

The 2.4 GHz captures, in detail:
- They hold 149 tracks labelled from their boxes, 100 of them from a single confirmed box.
- 10 of the 149 drop to their own (stage-1) label: 7 in the narrow look, 3 in the 100 MSps look. Each has its
  confirmed boxes under 0.05 of its area. Nine of the ten rest on a single confirmed box; one on 2 of 29 boxes.
- The other 90 single-box cases keep their box label: their box holds 0.05 or more of the track.
- The ladder no longer settles 3 tracks.
- **Tracks confirmed:** 121 -> 117 and 77 -> 70; Wi-Fi 5 GHz 13 -> 12.
- **Boxes confirmed or verified:** unchanged in every capture.
- **Boxes holding no evidence of their own:** they now keep the estimate of the track's own label.

The box summary changed accordingly. Of the five other captures, none changed.

### The record (`nacw/stage1_lut/waveforms/ism900_fhss_beacon_a.yaml`) and the library tests
**The record.**
- Label `ISM_900MHz_device/FHSS_FSK_beacon_A`; parent `ism_900_generic`; `new: true` (library only).
- The hop grid as raster: 361816.40625 Hz from 900.156 MHz. Band 905.40-924.58 MHz. 9595.87 Bd 2-FSK at +-15-25 kHz.
- Requires raster and bandwidth.
- `notes` state that the protocol is unidentified, the measured signature, the dates and receivers, and the excluded
  candidates with why.
- `ism_900_generic`'s list is back to its frozen `[itron_ert]`.
- The demodulator no longer adds a variant: the record's label names the beacon.

**`tests/test_library.py`.**
- The frozen records are compared field by field exactly as before.
- Records added since must be listed in `ADDED_SINCE_FREEZE`, the audit trail; one is listed.
- Four new tests:
  1. every record is frozen or listed;
  2. listed records are library-only and name registered waveforms with all three stages;
  3. the beacon's record matches its waveform's grid, band edges and rate;
  4. the generic record no longer carries the beacon.
- The counts follow the list: 77 entries, 22 new.
- 12 tests pass.

### ISM 900 looks before (round 2: the generic record carried the beacon) and after the record
| look | tracks confirmed | boxes confirmed | what the record changes |
|---|---|---|---|
| OTA 900-930 MHz | 4 -> 3 | 5 -> 5 (4 beacon + LoRa) | the spur-comb track (24) is no longer relabelled. 4 hop tracks get a stage-1 tie with the generic record (`~ISM_900MHz_device...\|ISM_900MHz_device/FHSS_FSK_beacon_A`, 9 boxes) |
| OTA 914-926 MHz | 3 -> 3 | 7 -> 7 | 40 boxes of tie tracks name the beacon at stage 1 |
| sweep 899.6-930.4 MHz | 1 -> 1 | 13 -> 13 | 10 boxes of tie tracks |
| sweep 913.8-926.3 MHz | 8 -> 8 | 15 -> 15 | 1 tie track |
| X410 | 0 -> 0 | 0 -> 0 | its ISM tracks still reach no stage-1 candidate |

- **Confirmed labels:** the record changes none. The confirmations come from the whole band's identity, whichever
  record sent a track to the waveform.
- **Stage 1:** it now names the beacon on narrow hop tracks. It does so as a tie with the generic record wherever the
  generic's variants (RFID reader, ERT meter) have more verified descriptor support.
- **Channels 38-42** are still lost in the two 914-926 MHz looks. The tiles are the verifier's, and the record does not
  change them; tile 29-42 does not fit in a 12.5 MHz look. An edge tile clipped to the source would recover them. Not
  built.

**Confirmed packets with and without a detector box** (the starting data of the later package):

| look | packets found | confirmed (on the system's preset) | with a detector box | without | a beacon-confirmed box over it |
|---|---|---|---|---|---|
| OTA 900-930 MHz | 30 | 29 | 8 | 21 | 4 |
| OTA 914-926 MHz | 28 | 28 | 7 | 21 | 5 |
| sweep 899.6-930.4 MHz | 31 | 30 | 27 | 3 | 9 (the others sit in wide boxes they cover < 0.3 of: "contains") |
| sweep 913.8-926.3 MHz | 16 | 15 | 15 | 0 | 14 |

**Figures (regenerated, opened).**
- `docs/figures/stages_file_stress.jpg`: all nine panels from this round's legacy runs.
  - ISM 900: 5 confirmed boxes, 3 confirmed tracks, the beacon "in band" on 18 tracks, 9 tie boxes (purple). The spur
    comb keeps its label.
  - The 2.4 GHz panels: 70 and 117 tracks confirmed, the boxes unchanged.
- `docs/figures/stages_file_ism900_sweep.jpg`: the two sweep looks.

### Hand-in: suites (once, on the tree with main `9bdc131` merged; load 400-500 from other agents)
| suite | result |
|---|---|
| fast suite, NumPy, GPU tests off | 1876 passed, 188 skipped, 0 failed |
| live tests (`tests/test_live_*`, slow and data included) | 48 passed |
| real captures, all nine (100 MSps included), `legacy` and `batch-numpy` | 18 passed |
| real captures, all nine, `batch-cupy` and `batch-cupy-device` | 18 passed |
| synthetic set, 189 captures, `legacy` and `batch-numpy` | 2 passed |
| synthetic set, `batch-cupy` and `batch-cupy-device` | 2 passed |
| negative sets and box-level negatives, full (`-m "slow or not slow"`) | 1723 passed, 1 skipped |
| beacon tests, round trip, the real looks | 28 passed |
| GPU tests: beacon, `test_stage_rows`, `test_row_independence`, `test_stages_gpu` (filtered) | 59 passed, 6 xfailed |

So the ISM 900 real-capture test passes under the four engines, and so do the other eight captures. The Bluetooth and
cellular rows of main `9bdc131` match except for the rows the track rule changes on purpose.

Main then moved to `a1c7d07` (broadcast). It is merged too (`ed4d09b`). The only conflict was the native lists of
`tests/test_stage_rows.py`, which keep the beacon. On that tree:
- fast suite: 1880 passed, 201 skipped, 0 failed;
- the FM, HDTV, ISM 900 and 2.4 GHz narrow captures under `legacy` and `batch-numpy`: 8 passed;
- the same under the two CuPy engines: see the last line of this section.

The long suites were not repeated.

### Commits of round 3
| commit | what |
|---|---|
| `240d2b2` | the record, the library tests, and the track-share rule (provisional 0.05) |
| `a136cf9` | `tools/evaluate_box_rows.py` categories |
| `68c86ad` | re-pin of the stress captures, with the changes file |
| `01d84eb` | figures |
| `2d1d910` | re-pin of the synthetic set |
| `63271cc` | report draft |
| `755984e` | merge of main `9bdc131` |
| `ed4d09b` | merge of main `a1c7d07` |
| this commit | report |
