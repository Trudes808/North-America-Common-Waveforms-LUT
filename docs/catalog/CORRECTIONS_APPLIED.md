# Corrections applied to the waveform library

2026-12-19. The work list was [`CORRECTIONS_TO_LIBRARY.md`](CORRECTIONS_TO_LIBRARY.md) (107 corrections to 58 entries,
generated from the research records of this folder); this file says what became of each one and what it did to the
classifier. The corrections are numbered **C001-C107 in the order of that file** (top to bottom, entry by entry); that
file itself is left as generated.

The corrected library is `nacw/stage1_lut/waveforms/*.yaml`. Every changed value carries a comment naming the
correction and its source, and the old value; text corrections are in the entry's `source`. The exact difference from
the library of f60ea81 (137 changed leaves in 54 entries on 2026-12-19; C108, listed after C010, was added on 2026-12-23) is pinned in `tests/data/library_corrections_applied.json`,
each with the corrections responsible, and `tests/test_library.py` fails on any change that is not listed there.

## 1. Rules followed

- Each correction was checked against the full research record behind it (`docs/catalog/0*.yaml`, read with a script:
  the records whose `existing_entry` names the library entry, their `lut`, `channel`, `bands_mhz` and `unverified`
  lists). A correction whose record lists the corrected field under `unverified` was skipped.
- Widening a measured range (bands, widths, rates, timing, deviation, chirp sets) to what the standard or the rule
  allows was applied. Nothing that the assessment ([`../ASSESSMENT.md`](../ASSESSMENT.md) section 4) names as
  protecting against false labels was loosened: the weak / strong field split, `requires`, `requires_descriptors`,
  `requires_fields`, tiers and catch-all handling are unchanged everywhere. Some corrections tighten instead
  (`band_exclusive: false` for `vor_ils_nav` and `uat_978`, the 1390 MHz edge of `l_band_radar`, the 7.3 MHz edge of
  `shortwave_broadcast_hf`, the dropped 2.5 ms period of `cell_2500_tdd`), and one was skipped because it would have
  extended a band-exclusive label into a shared band (C008).
- The corrected library was evaluated (section 4) before it was pinned. Two corrections made the classifier worse in
  that first evaluation and were then applied only in part: C046 (DME over 1030 MHz) and the band-plan half of C027
  (LoRa burst floor).
- New entries, new variants for new waveforms and new decoders are later work and were not added; band extensions and
  descriptor additions to existing entries were applied.
- What is off the air is marked, not deleted: the NOAA APT variant of `vhf_satellite_137` carries
  `status: off_air, off_air_since: 2025-08-19`. `nacw.core.library` (the only Python changed) now leaves any entry or
  variant so marked out of what stage 1 matches (`skip_off_air`; tested in `tests/test_library.py`), and the synthetic
  set no longer generates it.
- Tier C entries (informational, never labelled) were corrected where sourced; those changes cannot change a label.

## 2. Outcome per class

| Class (as listed) | Corrections | Applied | Applied as text only | Skipped |
|---|---|---|---|---|
| 1 rejects real signals | 51 | 41, and C046 in part | 3 (C020, C026, C044) | 6 (C008, C018, C025, C030, C033, C072) |
| 2 mislabels or merges | 16 | 8 | 5 | 3 (C070, C091, C094) |
| 3 coverage to add | 7 | 1 (C054) | 1 (C081) | 5 (C002, C045, C051, C085, C088) |
| 4 text, citation, synthesis, note | 33 | 4 | 23 | 6 (C028, C068, C073, C074, C104, C107) |
| **all** | **107** | **54 + 1 in part** | **32** | **20** |

"Applied as text only" means the entry's `source`, `name` or `notes` was corrected but no matched value changed (for
the three class-1 items, because no matched value needed to change, or could not safely: see their rows).

### Why the 20 were skipped

| Reason | Corrections |
|---|---|
| The record lists the field as unverified | C025, C030, C070, C072, C073, C074, C091, C094, C104 |
| Would extend a band-exclusive label into a shared band | C008 (1695-1710 MHz: Metop / Meteor direct broadcast) |
| Would loosen a field the matcher relies on, or cannot be expressed in stage 1 | C018 (LE Coded / Channel Sounding), C033 (P6 pulse class) |
| New entries, new waveforms as variants, or new decoders (later work) | C002, C045, C051, C085, C088 |
| Concerns the research files, not the library | C028, C107 |
| Not a trivial synthesis change | C068 |

## 3. Each correction

| # | Entry | Class | Field (as listed) | Outcome | What was done, or why not |
|---|---|---|---|---|---|
| C001 | `gps_l1` | 1 rejects | manifest bandwidth_hz.max | applied | bandwidth_hz.max 20.5e6 -> 30.69e6 (tier C: never labelled). |
| C002 | `gps_l1` | 3 adds | source (scope) | **skipped** | Asks for new entries (gps_l1c, glonass_fdma, galileo_e1_os, beidou_b1, sbas_l1): new waveforms are later work. |
| C003 | `gps_l1` | 4 text | source (received level) | applied (text) | Received levels in `source`. |
| C004 | `cbrs_3550` | 1 rejects | source (deployment patterns) | applied | `source`: CBRS Alliance configurations 1 / 2 (5 ms); period_s reordered (5 ms first). 2.5 ms kept: the record lists the NR n48 pattern as unverified. |
| C005 | `cell_2500_tdd` | 1 rejects | source / descriptor.timing.period_s | applied | period_s: the 2.5 ms 'sub-period' removed (DDDSUUDDDD has none); `source` corrected. A tightening. |
| C006 | `cell_700_dl` | 1 rejects | common_ota_waveforms_manifest_usa.yaml freq_ranges_hz | applied | freq_ranges_hz adds 717-728 MHz (band 29 SDL) and 757-758 MHz (band 103). |
| C007 | `cell_aws_dl` | 1 rejects | freq_ranges_hz (coverage gap) | applied | freq_ranges_hz adds 1995-2020 MHz (band 70 / n70 DL), which no entry covered. |
| C008 | `cell_aws_ul` | 1 rejects | freq_ranges_hz | **skipped** | 1695-1710 MHz is shared with polar-orbiter direct broadcast (Metop-B AHRPT 1701.3 MHz, Meteor HRPT 1700 MHz: record 02 '1.7 GHz polar-orbiter direct broadcast'), and cell_aws_ul is band-exclusive with requires_descriptors 0: adding the range would label a Metop pass `cellular_uplink_AWS` on band evidence alone. Needs a non-exclusive entry (later work). |
| C009 | `cell_cband_tdd` | 1 rejects | source / descriptor.timing.period_s | applied | period_s reordered (5 ms DDDSUUDDDD first, 2.5 ms kept as the alternative); `source` deployment text. The synth recipe stays DDDSU, so the synthetic set still exercises the alternative. |
| C010 | `cell_cband_tdd` | 4 text | source (rule citation) | applied (text) | Rule citation: subpart Q (3.45 GHz) and O (3.7 GHz). |
| C108 | `cell_cband_tdd` | - | freq_ranges_hz, name, source, synth.ranges_hz | applied (phase 14N, 2026-12-23) | Not of the research list: a decision of the owner. 3450-3550 MHz is shared with federal radars and leaves this record, which keeps 3700-3980 MHz; the new record `pulses_3450` names a burst there `pulses_3.45GHz_cellular_or_radar` ("unknown pulses, potentially cellular or radar"), names no waveforms and is never more than a best guess. Phase 14P (the owner's decision, 2026-12-23) adds the record `cell_3450_tdd`: the standard NR block search and decode run there again, and a carrier whose block verifies or decodes is `cellular_TDD_3.45GHz`. |
| C011 | `ssr_adsb_1090` | 1 rejects | manifest channel_tolerance_hz / library source 'SSR replies at 1090 +-1 MHz' | applied | freq_ranges_hz 1088-1092 -> 1087-1093 MHz, channel_tolerance_hz 1.2e6 -> 3.0e6 (Mode A/C replies +-3 MHz). |
| C012 | `ssr_adsb_1090` | 4 text | source text | applied (text) | Squitter rates in `source`. |
| C013 | `lmr_800_trunked` | 1 rejects | manifest variant modulation (fsk vs psk) (`lmr_800_trunked / public_safety_700 (variant p25)`) | applied | P25 variant modulation [fsk] -> [fsk, psk] in lmr_800_trunked and public_safety_700; lmr_800_trunked entry modulation adds psk (LSM simulcast measures as psk; the 4800 sym/s rate identifies it). |
| C014 | `lmr_vhf_high` | 1 rejects | descriptor mod_index (`lmr_vhf_high / lmr_uhf_450 / lmr_800_trunked (variant nxdn)`) | applied | NXDN variant mod_index [0.875] -> [0.875, 1.0] in lmr_vhf_high and lmr_uhf_450 (lmr_800_trunked's NXDN variant has no mod_index to correct). |
| C015 | `wifi_5g` | 1 rejects | common_ota_waveforms_manifest_usa.yaml freq_ranges_hz / channel_centers_hz | applied | freq_ranges_hz adds U-NII-4 5850-5895 MHz; 7 channel centres (20 / 40 / 80 / 160 MHz). |
| C016 | `wifi_5g` | 4 text | source (channel formula) | applied (text) | Channel formula in `source`. |
| C017 | `bluetooth_le` | 1 rejects | descriptor.deviation_hz | applied | deviation_hz 200-320 kHz -> 185-550 kHz (weak field; LE 2M deviates +-500 kHz). |
| C018 | `bluetooth_le` | 1 rejects | variants / hop | **skipped** | Not a stage-1 rejection: LE Coded is 1 Msym/s GFSK on the same channels and is already labelled `Bluetooth_LE/1M`; a Coded variant cannot be told from 1M by any stage-1 field and would make every 1M packet variant-ambiguous (the 80 us coded preamble is a stage-2 signature). Channel Sounding's 1 MHz raster would turn every 1 MHz-raster 2.4 GHz GFSK emitter (nRF24 / ESB) into a BLE candidate under a required raster; CS is Bluetooth 6.0 (2024) and rare. |
| C019 | `air_band_voice` | 1 rejects | modulation note (manifest) | applied | raster spacing 25 kHz -> 25/3 kHz (the 25 kHz ATC grid is a subset; 8.33 kHz enroute assignments and offset carriers); `modulation` note and `source`. |
| C020 | `wifi_6e` | 1 rejects | ofdm descriptor | applied (text) | Text only: the descriptor already matches EHT 320 MHz (same 78.125 kHz SCS and guard intervals; bandwidth set 300-325 MHz present). The correction's 'was: HE only' is wrong. |
| C021 | `wifi_6e` | 4 text | source (6 GHz rules) | applied (text) | 6 GHz device classes, channel 2, PSC rule in `source`. |
| C022 | `iridium` | 1 rejects | burst_s (`iridium (manifest)`) | applied | burst_s 6-10 ms -> 4-21 ms (simplex ring alert / pager); the descriptor's burst range gets the same 4 ms lower bound (was 7 ms). |
| C023 | `iridium` | 1 rejects | raster.offset_hz (`iridium (manifest)`) | applied | raster offset 1616.0 -> 1616.020833 MHz. |
| C024 | `iridium` | 4 text | source text (`iridium (library)`) | applied (text) | Simplex channel frequencies in `source`. |
| C025 | `sirius_xm` | 1 rejects | channel_centers_hz (manifest) | **skipped** | The record lists 'exact centre frequency of every satellite carrier' as unverified, so there is no sourced replacement; deleting the four satellite centres would make stage 1 reject every satellite carrier (`requires: channels`). |
| C026 | `sirius_xm` | 1 rejects | synth.symbol_rate_hz | applied (text) | Text only: the synth recipe has one symbol rate for all six channel centres; 3.7584 Msym/s (4.5 MHz) at the XM centre 2344.0275 MHz would cross the 2345 MHz band edge. Matching is unaffected (no symbol rate in the descriptor). |
| C027 | `lora_us915` | 1 rejects | library descriptor.chirp / timing.burst_s (lut_library_usa.yaml) | applied | Descriptor: chirp set adds 250 kHz SF7-12 and 500 kHz SF5-6, burst range 20-400 ms -> 3 ms-2.1 s. The band-plan burst_s keeps its 20 ms floor: lowered to 3 ms (first evaluation) it raised LoRa's band score on two short, unverified bursts of the real ism900 capture enough to turn their `ISM_900MHz_device` labels ambiguous; a verified chirp carries a short burst through the strong-field path anyway. Requirements unchanged. |
| C028 | `lora_us915` | 4 text | notes (d) (06_subghz_ism_devices.yaml) | **skipped** | Concerns the research file's notes (06_subghz_ism_devices.yaml), not the library. |
| C029 | `atsc3_tv` | 1 rejects | descriptor.ofdm.cp_s | applied | ofdm.cp_s: GI1-GI12 (27.78-703.70 us). |
| C030 | `atsc3_tv` | 1 rejects | timing.period_s (frame length) | **skipped** | The record lists 'frame length range 50-5000 ms and typical US frame lengths' as unverified; the correction itself says the upper bound is not confirmed. |
| C031 | `radiosonde_403` | 1 rejects | name / source / descriptor | applied | Name / source; symbol_rate_hz adds 2500 (DFM-17); variants rs41 / dfm (tier C: never labelled). DFM deviation and frame cadence are unverified in the record and were not added. |
| C032 | `radiosonde_403` | 2 mislabels | freq_ranges_hz lower edge | applied | freq_ranges_hz lower edge 400.0 -> 400.15 MHz (tier C). |
| C033 | `ssr_interrogation_1030` | 1 rejects | descriptor.timing.pulse_s | **skipped** | The tested quantity is the median pulse width: P6 always follows P1 / P2 (0.8 us), so the median stays 0.8 us and pulse_s 0.6-1.0 us already covers P1-P5 (0.8 +- 0.1 us). Widening the single range to 30 us would admit the 3.5 us DME pulses on 1031-1035 MHz that C046 makes visible; a separate P6 pulse class needs a list-of-ranges pulse test (code, later). |
| C034 | `ssr_interrogation_1030` | 4 text | source text | applied (text) | Mode S P1-P2 / P6 timing in `source` (the descriptor's 2.0 us PRI was already right). |
| C035 | `l_band_radar` | 1 rejects | descriptor.timing.duty.max | applied | duty.max 0.1 -> 0.5 (weak field). |
| C036 | `l_band_radar` | 1 rejects | descriptor.timing.period_s | applied | period_s 8-15 s -> 10-12 s (en-route) and 4-5 s (tactical). |
| C037 | `l_band_radar` | 1 rejects | descriptor.timing.pri_s | applied | pri_s 2.0-4.0 ms -> 1.34-5.0 ms. |
| C038 | `l_band_radar` | 1 rejects | descriptor.timing.pulse_s.max (and manifest burst_s.max 200e-6) | applied | pulse_s.max 160 us -> 410 us; band-plan burst_s.max 200 us -> 410 us (and the descriptor burst range derived from it). |
| C039 | `l_band_radar` | 2 mislabels | manifest freq_ranges_hz (US) | applied | freq_ranges_hz 1215-1400 -> 1215-1390 MHz (1395-1400 MHz is WMTS). A tightening. |
| C040 | `l_band_radar` | 4 text | source text | applied (text) | Radar classes and chirps in `source`. |
| C041 | `s_band_radar` | 1 rejects | descriptor.timing.duty.max | applied | duty.max 0.05 -> 0.0934 (weak field). |
| C042 | `s_band_radar` | 1 rejects | descriptor.timing.pulse_s.max | applied | pulse_s.max 5 us -> 89 us (ASR-11 long pulse). |
| C043 | `s_band_radar` | 4 text | source text (ASR-11 long pulse) | applied (text) | ASR-11 long pulse in `source`. |
| C044 | `amateur_2m` | 1 rejects | name / bandwidth_hz / descriptor.envelope / variants | applied (text) | Text only (name, band plan in `source`). SSB (2.4-2.8 kHz) is already accepted (bandwidth min 2 kHz, modulation lists ssb, the envelope is not tested), so the correction's 'rejects all of these' holds only for CW and the narrow digital modes; admitting those needs a bandwidth floor of a few Hz on a band-exclusive entry with requires_descriptors 0, which would label any receiver spur or birdie in 144-148 MHz `Amateur_2m`. Needs the weak-signal modes as an entry with a strong field (later work). |
| C045 | `amateur_2m` | 3 adds | decode | **skipped** | Decoders (APRS / AX.25, D-STAR, YSF, M17) do not exist yet: stage-3 work. |
| C046 | `dme_tacan` | 1 rejects | manifest freq_ranges_hz | applied in part | The DME channels named are added (replies 1031-1035 and 1085-1087 MHz, interrogations 1094-1096 MHz): ranges 962-1024, 1030.5-1087.5, 1093.5-1213 MHz. Not the single 962-1213 MHz range asked for: with it (first evaluation) two synthetic SSR interrogations at 1030 MHz verified DME's pulse_pair and pri fields through interval harmonics and became ambiguous (exact -> signal); the correction's premise that SSR is told apart 'by modulation' does not hold in this matcher, so +-0.5 MHz around 1030 MHz and 1087.5-1093.5 MHz stay out. |
| C047 | `dme_tacan` | 2 mislabels | manifest raster / coverage note | applied | uat_978 band_exclusive true -> false (requires_descriptors stays 1, set explicitly); note on dme_tacan. A tightening. |
| C048 | `dme_tacan` | 4 text | synth.pairs_per_s | applied | synth pairs_per_s [100, 2700] -> [100, 3600] (TACAN; the record's unverified item is the DME beacon rate, which the range still covers). |
| C049 | `wwv_time_signal` | 1 rejects | freq_ranges_hz (manifest) / source | applied | freq_ranges_hz / channel_centers_hz add 25 MHz (WWV). |
| C050 | `amateur_70cm` | 1 rejects | bandwidth_hz / variants | applied | bandwidth min 2 kHz -> 6 Hz, modulation adds ssb / cw, weak_signal variant. amateur_70cm is not band-exclusive (requires_descriptors 1), so a narrow line still needs a strong verified field. |
| C051 | `amateur_70cm` | 3 adds | decode | **skipped** | Decoders (D-STAR, YSF, M17) do not exist yet: stage-3 work. |
| C052 | `amateur_70cm` | 4 text | source | applied (text) | ARRL band plan in `source`. |
| C053 | `drone_link_ofdm` | 1 rejects | bandwidth_hz | applied | bandwidth min 8 MHz -> 1.4 MHz (tier C). |
| C054 | `drone_link_ofdm` | 3 adds | descriptor.ofdm | applied | descriptor ofdm {15 kHz, 4.69 / 5.21 us} and the 600 ms DroneID period (tier C); Zadoff-Chu roots in `source` (stage 2). |
| C055 | `shortwave_broadcast_hf` | 1 rejects | freq_ranges_hz | applied | freq_ranges_hz: 7.2-7.45 -> 7.3-7.4 MHz; adds 18.9-19.02 and 25.67-26.1 MHz. |
| C056 | `shortwave_broadcast_hf` | 2 mislabels | freq_ranges_hz / band_exclusive | applied | Same edit as C055: the range starts at 7.3 MHz, so the amateur 7.2-7.3 MHz phone band is no longer claimed by a band-exclusive entry. |
| C057 | `radio_altimeter_4200` | 1 rejects | bandwidth_hz.min | applied | bandwidth min 20 MHz -> 5 MHz (tier C). |
| C058 | `radio_altimeter_4200` | 1 rejects | descriptor.envelope | applied | Variants fmcw / pulsed (pulse 30-225 ns, PRI 40-167 us) (tier C). |
| C059 | `radio_altimeter_4200` | 1 rejects | descriptor.timing.period_s | applied | period_s 5-25 ms -> 0.21-84 ms (tier C). |
| C060 | `radio_altimeter_4200` | 4 text | source | applied (text) | ITU-R M.2059 types in `source`. |
| C061 | `ais` | 1 rejects | descriptor.timing.burst_s.min | applied | descriptor burst_s.min 20 ms -> 16 ms (message 27). |
| C062 | `ais` | 1 rejects | freq_ranges_hz / channel_centers_hz (manifest) | applied | freq_ranges_hz and channel_centers_hz add 156.775 / 156.825 MHz (AIS 3 / 4). |
| C063 | `ais` | 4 text | source | applied (text) | ITU-R M.1371-6 in `source`. |
| C064 | `ais` | 4 text | source (one message = 256 bits = 26.67 ms) | applied (text) | Slot vs RF burst in `source`. |
| C065 | `vhf_satellite_137` | 1 rejects | bandwidth_hz / LRPT occupied width | applied | bandwidth max 80 kHz -> 150 kHz (LRPT). |
| C066 | `vhf_satellite_137` | 1 rejects | variants\[lrpt\].descriptor.symbol_rate_hz | applied | LRPT variant symbol rate adds 80 ksym/s. |
| C067 | `vhf_satellite_137` | 2 mislabels | variants\[apt\] and source / name (NOAA APT 137.1 / 137.62 / 137.9125 MHz) | applied | APT variant marked `status: off_air, off_air_since: 2025-08-19` (kept as the record, never matched: core.library.skip_off_air); name / source. |
| C068 | `vhf_satellite_137` | 4 text | synth.burst_s (`vhf_satellite_137 (variant orbcomm)`) | **skipped** | Not trivial: turning the Orbcomm recipe continuous means a different recipe kind (psk_continuous has no differential option). |
| C069 | `inmarsat_l_band` | 1 rejects | descriptor.symbol_rate_hz | applied | symbol_rate_hz: Aero 600 / 4200 / 5250, BGAN 8.4-168 kBd added, 10.5e3 (a bit rate) removed (tier C). |
| C070 | `inmarsat_l_band` | 2 mislabels | bandwidth_hz | **skipped** | The Aero record lists 'channel bandwidth_khz values' as unverified (the 5 kHz nominal rests on them) (tier C). |
| C071 | `inmarsat_l_band` | 4 text | source text | applied (text) | BGAN physical layer in `source`. |
| C072 | `tdwr_5600` | 1 rejects | descriptor.timing.pri_s | **skipped** | The record lists the PRI set as inferred ('that the KDB Table 5a list equals the TDWR PRI set', unverified) (tier C). |
| C073 | `tdwr_5600` | 4 text | source text pulse width | **skipped** | The record lists the pulse width as unverified (tier C, text). |
| C074 | `tdwr_5600` | 4 text | synth.scan_s | **skipped** | The record lists 'rotation rate at sites other than San Juan' as unverified; a 20 s scan would also leave most 1 s synthetic captures empty. |
| C075 | `vdl2_136975` | 1 rejects | burst_s.max | applied | burst_s.max 0.3 s -> 4.16 s (band plan and descriptor). |
| C076 | `vdl2_136975` | 2 mislabels | bandwidth_hz.nominal | applied | bandwidth nominal 19 kHz -> 16.8 kHz. |
| C077 | `wireless_mic_uhf` | 1 rejects | deviation_hz.peak_max | applied | deviation peak_max 60 kHz -> 75 kHz (tier C). |
| C078 | `wireless_mic_uhf` | 1 rejects | freq_ranges_hz | applied | freq_ranges_hz after the 600 MHz auction, plus VHF TV, 169-172, 1435-1525 MHz (tier C). |
| C079 | `cb_radio_27mhz` | 1 rejects | descriptor modulation (add fm) | applied | modulation [am, ssb] -> [am, ssb, fm]. |
| C080 | `dect_6_0` | 1 rejects | descriptor.deviation_hz | applied | deviation 230-350 kHz -> 202-403 kHz (weak field). |
| C081 | `dect_6_0` | 3 adds | source (US carriers) | applied (text) | Carrier numbering and the RFP / PP sync words in `source`: the stage-1 descriptor has no sync field (stage 2's job). |
| C082 | `zwave_908` | 1 rejects | descriptor.symbol_rate_hz (R1) | applied | R1 symbol rate 9600 -> 19200 (Manchester chips on air). |
| C083 | `cell_850_dl` | 2 mislabels | notes (manifest/library) | applied | `notes` on the 894-896 MHz air-ground band. |
| C084 | `vor_ils_nav` | 2 mislabels | band_exclusive (manifest) | applied | band_exclusive true -> false, so requires_descriptors defaults to 1 (a verified tone set); note on GBAS. A tightening. |
| C085 | `vor_ils_nav` | 3 adds | coverage of the ILS system | **skipped** | Asks for new entries (ils_glideslope, marker_beacon_75): later work. |
| C086 | `ism_900_generic` | 2 mislabels | source (Wi-SUN) | applied (text) | Wi-SUN mode 1b in `source` (the wisun_fsk variant already lists h 1.0). |
| C087 | `ism_900_generic` | 2 mislabels | variants.rfid_reader / source (EPC Gen2) | applied (text) | EPC Gen2 reader command rates in `source` (the rfid_reader variant has no rate). |
| C088 | `ism_900_generic` | 3 adds | variants | **skipped** | New waveforms as variants (Ecowitt / Fine Offset, La Crosse View, Govee, Davis): later work; the Fine Offset rate is unverified in its record. |
| C089 | `ism_2g4_proprietary_gfsk` | 2 mislabels | bandwidth_hz.nominal | applied (text) | Text only: the correction gives per-mode widths, not a new nominal value (tier C). |
| C090 | `ism_2g4_proprietary_gfsk` | 2 mislabels | name / scope | applied (text) | Name: game controllers removed (tier C). |
| C091 | `microwave_oven` | 2 mislabels | descriptor.timing.period_s (120 Hz option) | **skipped** | The record lists 'existing entry's 120 Hz period option' as unverified (tier C). |
| C092 | `microwave_oven` | 4 text | freq_ranges / source | applied (text) | Part 18 rules in `source`. |
| C093 | `ism_remotes_300_400` | 2 mislabels | source | applied (text) | Honeywell 5800 OOK format in `source` (tier C; the descriptor already lists pulse). |
| C094 | `laa_5g` | 2 mislabels | prevalence | **skipped** | The record lists 'US LAA still on air in late 2026' as unverified; the correction itself is marked unverified. |
| C095 | `cell_1900_dl` | 4 text | notes | applied | `notes` on Starlink direct-to-cell in 1990-1995 MHz. |
| C096 | `fm_broadcast` | 4 text | source | applied (text) | NRSC-5-E in `source`. |
| C097 | `atsc_tv_uhf` | 4 text | source (RRC roll-off 0.0575) | applied (text) | Roll-off convention in `source`. |
| C098 | `am_broadcast` | 4 text | source (HD AM sidebands) | applied (text) | HD AM sideband layout in `source`. |
| C099 | `frs_gmrs` | 4 text | source text (GMRS bandwidth) | applied (text) | GMRS authorised bandwidth in `source`. |
| C100 | `uat_978` | 4 text | synth.burst_bits / source text | applied | synth burst_bits 4416 -> 4452; `source`. |
| C101 | `acars_vhf` | 4 text | source / emission | applied | channel_centers_hz adds 131.450 MHz (an 87.173 DLT channel missing from the list); emission designator in `source`. Classed text-only in the list, but its should-be adds a channel. |
| C102 | `paging_929` | 4 text | source (ITU-R M.584 annex) | applied (text) | ITU-R M.584-2 annexes in `source`. |
| C103 | `ism_433` | 4 text | source | applied (text) | 47 CFR 15.231 / 15.240 in `source`. |
| C104 | `analog_video_fpv` | 4 text | source (regulation) | **skipped** | The record lists 'Part 15.249 vs Part 97 split' as unverified, which is the whole correction. |
| C105 | `wmts_608` | 4 text | source (rule citation) | applied (text) | WMTS subpart in `source`. |
| C106 | `cellular` | 4 text | comment (`cellular section header (lut_library_usa.yaml lines 635-636)`) | applied (text) | LTE / NR comment of `_index.yaml` (a comment: no loaded value changes). |
| C107 | `regulatory_notes.part15_249` | 4 text | list of 15.249 users (`regulatory_notes.part15_249 (this file, 06_subghz_ism_devices.yaml)`) | **skipped** | Concerns the research file's regulatory_notes, not the library. |

## 4. Before and after

All runs on the CPU, decoders on (`--attempt-decode`): the final corrected library (waveform files as of commit
`770b4b2`) against the library of f60ea81 (the parent of this work, `ebd0f8a`; its outputs are the `*_f60ea81`
baselines, and its sweep run was made fresh from `ebd0f8a`).

### 4.1 Synthetic captures

The synthetic captures are generated from each entry's own descriptor and recipe, and one random stream runs through
all entries, so the corrected library generates a partly different set: 11 of the 63 entries draw the same captures
(the six broadcast entries before `wwv_time_signal`, and `cb_radio_27mhz`, `vor_ils_nav`, `acars_vhf`,
`ssr_adsb_1090`, `ssr_interrogation_1030`), the other 52 draw new ones. Both sets were therefore classified with both
libraries:

| | Synthetic set (189 one-second captures, seed 1, SNR 10-30 dB) | exact | parent | signal | wrong | no emission | decoded |
|---|---|---|---|---|---|---|---|
| A | f60ea81 captures, f60ea81 library (pinned `*_f60ea81`) | 166 | 3 | 20 | **0** | 0 | 47 |
| B | f60ea81 captures, corrected library | 166 | 3 | 20 | **0** | 0 | 47 |
| C | corrected captures, f60ea81 library | 158 | 2 | 27 | **1** | 1 | 35 |
| D | corrected captures, corrected library (pinned `*_corrected`) | 163 | 2 | 23 | **0** | 1 | 38 |

| Entry | A | B | C | D |
|---|---|---|---|---|
| `ais` | 2 / 1 / 0 / 0 | 2 / 1 / 0 / 0 | 1 / 0 / 1 / 1 | 3 / 0 / 0 / 0 |
| `cell_700_dl` | 3 / 0 / 0 / 0 | 3 / 0 / 0 / 0 | 2 / 0 / 1 / 0 | 3 / 0 / 0 / 0 |
| `cell_aws_dl` | 3 / 0 / 0 / 0 | 3 / 0 / 0 / 0 | 1 / 0 / 2 / 0 | 3 / 0 / 0 / 0 |
| `frs_gmrs` | 0 / 2 / 1 / 0 | 0 / 2 / 1 / 0 | 0 / 1 / 2 / 0 | 0 / 1 / 2 / 0 |
| `lora_us915` | 3 / 0 / 0 / 0 | 3 / 0 / 0 / 0 | 2 / 0 / 0 / 0 (+1 empty) | 2 / 0 / 0 / 0 (+1 empty) |
| `s_band_radar` | 2 / 0 / 1 / 0 | 2 / 0 / 1 / 0 | 0 / 0 / 3 / 0 | 0 / 0 / 3 / 0 |
| `zwave_908` | 3 / 0 / 0 / 0 | 3 / 0 / 0 / 0 | 2 / 1 / 0 / 0 | 2 / 1 / 0 / 0 |

(56 other entries: the same counts in all four runs)

- **B vs A** (same captures): no label changed. Four confidences moved: three `vor_ils_nav` captures 0.995 -> 0.984
  (C084: no longer band-exclusive; the 30 / 9960 Hz tones are verified) and one `iridium` capture 0.915 -> 0.995 (C022:
  its 20 ms simplex bursts are inside the burst range now).
- **D vs C** (same captures): five captures better, none worse. The one wrong label of the old library on the new set
  (an AIS burst on channel 75, 156.775 MHz, labelled `~Narrowband_VHF_150-174`) is `~AIS` (C062), as is a second AIS
  capture on channel 75 that was `signal`; an LTE carrier at 723.1 MHz (band 29 SDL, C006) and two at 2005-2009 MHz
  (band 70, C007) were `signal` and are `~cellular_downlink_*/LTE`, with their LTE cell identity decoded (+3 decodes).
  Two `iridium` confidences rose (C022) and the three `vor_ils_nav` fell as in B.
- **D vs A**: the drop from 166 to 163 exact is the new draws, not the library: on the same captures (C) the old
  library does worse still. `s_band_radar` (no beam illumination verified in the new draws), `frs_gmrs` and
  `zwave_908` score the same under both libraries; the LMR, paging and ISM 900 recipes drew analogue voice, FLEX and
  SUN-FSK where the f60ea81 set drew C4FM / DMR, POCSAG and ERT, hence fewer decodes in C and D (the two FLEX 1600
  captures, at 21 and 25 dB, decode under neither library). One LoRa capture holds no emission (the recipe drew no
  burst inside its 1 s; `n_bursts` 0) and scores "none" under both.
- The single-process run (as `tests/test_lut_synthetic.py` runs it) and a five-process run of D agree cell for cell.

### 4.2 Real captures: the nine N320 stress captures (M12-S masks)

`nacw classify <OTA>/<capture> --masks M12S --no-write --attempt-decode`; span consistency from
`tools/evaluate_on_captures.py`: **0 labels inconsistent with the capture span, before and after** (1932 tracks, all
measured).

| Capture | tracks | labelled | with a verified field | decoded | label changes |
|---|---|---|---|---|---|
| `n320_adsb_dme_1078-1102MHz_c1090M_r24p576M_g60_ch1` | 267 | 0 -> 0 | 0 -> 0 | 0 -> 0 |  |
| `n320_cell700_downlink_726-758MHz_c742M_r31p25M_g40_ch1` | 42 | 3 -> 3 | 3 -> 3 | 1 -> 1 |  |
| `n320_cell850_uplink_825-835MHz_narrow_c830M_r10p24M_g60_ch1` | 484 | 112 -> 112 | 87 -> 87 | 0 -> 0 |  |
| `n320_fm_broadcast_88-108MHz_c98M_r24p576M_g40_ch1` | 82 | 13 -> 13 | 13 -> 13 | 2 -> 2 |  |
| `n320_hdtv_uhf_499-531MHz_c515M_r31p25M_g55_ch1` | 95 | 1 -> 1 | 1 -> 1 | 0 -> 0 |  |
| `n320_ism2g4_2387-2487MHz_full_c2437M_r100M_g50_ch0` | 269 | 76 -> 77 | 76 -> 77 | 6 -> 6 | 1 |
| `n320_ism2g4_2419-2431MHz_narrow_c2425M_r12p5M_g50_ch0` | 381 | 8 -> 8 | 8 -> 8 | 2 -> 2 |  |
| `n320_ism900_900-930MHz_c915M_r30p72M_g60_ch1` | 84 | 70 -> 70 | 4 -> 4 | 0 -> 0 |  |
| `n320_wifi5g_5170-5190MHz_ch36_c5180M_r20M_g60_ch0` | 228 | 1 -> 1 | 1 -> 1 | 0 -> 0 |  |
| **all** | 1932 | 284 -> 285 | 193 -> 194 | 11 -> 11 | 1 |

### 4.3 Real captures: the November sweep

`nacw classify lut_sweep_2026-11-10_preprocessed_m12s --data-root lut_sweep_2026-11-10 --no-write --attempt-decode`
(one process per look; the detector output of 12 of the 46 looks holds no region). Span consistency: **0 labels
inconsistent with the capture span, before and after** (1084 tracks, all measured). Looks without a track are left out.

| Capture | tracks | labelled | with a verified field | decoded | label changes |
|---|---|---|---|---|---|
| `n320_air_band_voice_117.5-137.5MHz_c127p5M_r20M_g60_ch1` | 11 | 0 -> 0 | 0 -> 0 | 0 -> 0 |  |
| `n320_atsc_tv_uhf_480-580MHz_c530M_r100M_g40_ch1` | 9 | 1 -> 1 | 1 -> 1 | 0 -> 0 |  |
| `n320_atsc_tv_uhf_lower_499.375-530.625MHz_c515M_r31p25M_g55_ch1` | 21 | 7 -> 7 | 7 -> 7 | 0 -> 0 |  |
| `n320_cbrs_3550_3525-3725MHz_c3625M_r200M_g60_ch0` | 51 | 3 -> 3 | 3 -> 3 | 0 -> 0 |  |
| `n320_cell_700_ul_697-717MHz_c707M_r20M_g60_ch1` | 27 | 20 -> 20 | 20 -> 20 | 0 -> 0 |  |
| `n320_cell_850_ul_824-849MHz_c836p5M_r25M_g60_ch1` | 63 | 50 -> 50 | 34 -> 34 | 0 -> 0 |  |
| `n320_cell_850_ul_narrow_824.88-835.12MHz_c830M_r10p24M_g60_ch1` | 25 | 23 -> 23 | 13 -> 13 | 0 -> 0 |  |
| `n320_cell_850_ul_wide_ul_dl_814.28-875.72MHz_c845M_r61p44M_g50_ch1` | 49 | 24 -> 26 | 24 -> 26 | 0 -> 0 | 2 |
| `n320_cell_cband_tdd_3400-3600MHz_c3500M_r200M_g60_ch0` | 61 | 0 -> 0 | 0 -> 0 | 0 -> 0 |  |
| `n320_cell_cband_tdd_3700-3900MHz_c3800M_r200M_g60_ch0` | 6 | 3 -> 3 | 3 -> 3 | 0 -> 0 |  |
| `n320_cell_cband_tdd_3800-4000MHz_c3900M_r200M_g60_ch0` | 2 | 0 -> 0 | 0 -> 0 | 0 -> 0 |  |
| `n320_fm_broadcast_73-123MHz_c98M_r50M_g40_ch1` | 27 | 9 -> 9 | 9 -> 9 | 3 -> 3 |  |
| `n320_fm_broadcast_85.712-110.288MHz_c98M_r24p576M_g40_ch1` | 20 | 11 -> 11 | 10 -> 10 | 3 -> 3 |  |
| `n320_fm_broadcast_upper_half_98-108MHz_c103M_r10M_g55_ch1` | 18 | 4 -> 4 | 4 -> 4 | 0 -> 0 |  |
| `n320_ism_900_generic_899.64-930.36MHz_c915M_r30p72M_g60_ch1` | 36 | 33 -> 33 | 3 -> 3 | 0 -> 0 |  |
| `n320_ism_900_generic_narrow_913.75-926.25MHz_c920M_r12p5M_g60_ch1` | 29 | 22 -> 22 | 4 -> 4 | 0 -> 0 |  |
| `n320_l_band_radar_1337.5-1362.5MHz_c1350M_r25M_g50_ch1` | 1 | 0 -> 0 | 0 -> 0 | 0 -> 0 |  |
| `n320_lmr_800_trunked_847.5-872.5MHz_c860M_r25M_g45_ch1` | 31 | 16 -> 16 | 1 -> 1 | 0 -> 0 |  |
| `n320_lmr_uhf_450_447.5-472.5MHz_c460M_r25M_g45_ch1` | 9 | 2 -> 2 | 2 -> 2 | 2 -> 2 |  |
| `n320_lmr_vhf_high_149.5-174.5MHz_c162M_r25M_g45_ch1` | 5 | 0 -> 0 | 0 -> 0 | 0 -> 0 |  |
| `n320_noaa_weather_radio_159.99-164.99MHz_c162p49M_r5M_g60_ch1` | 11 | 1 -> 1 | 1 -> 1 | 0 -> 0 |  |
| `n320_paging_929_927.8-932.8MHz_c930p3M_r5M_g60_ch1` | 7 | 7 -> 7 | 2 -> 2 | 2 -> 2 |  |
| `n320_sirius_xm_2316.88-2348.12MHz_c2332p5M_r31p25M_g60_ch0` | 10 | 0 -> 0 | 0 -> 0 | 0 -> 0 |  |
| `n320_ssr_adsb_1090_1078.71-1103.29MHz_c1091M_r24p576M_g60_ch1` | 8 | 0 -> 0 | 0 -> 0 | 0 -> 0 |  |
| `n320_wifi_2g4_2387-2487MHz_c2437M_r100M_g50_ch0` | 118 | 44 -> 42 | 44 -> 42 | 3 -> 3 | 2 |
| `n320_wifi_2g4_between_ch3_ch5_2418.75-2431.25MHz_c2425M_r12p5M_g50_ch0` | 17 | 11 -> 11 | 11 -> 11 | 3 -> 3 |  |
| `n320_wifi_2g4_ch11_2452-2472MHz_c2462M_r20M_g50_ch0` | 38 | 8 -> 8 | 8 -> 8 | 0 -> 0 |  |
| `n320_wifi_2g4_ch1_2392-2432MHz_c2412M_r40M_g50_ch0` | 59 | 15 -> 15 | 15 -> 15 | 3 -> 3 |  |
| `n320_wifi_2g4_oddrate_2411.28-2472.72MHz_c2442M_r61p44M_g35_ch0` | 85 | 23 -> 23 | 23 -> 23 | 1 -> 1 |  |
| `n320_wifi_2g4_wide_2350-2550MHz_c2450M_r200M_g50_ch0` | 157 | 51 -> 52 | 51 -> 52 | 6 -> 6 | 1 |
| `n320_wifi_5g_5150-5250MHz_c5200M_r100M_g60_ch0` | 31 | 0 -> 0 | 0 -> 0 | 0 -> 0 |  |
| `n320_wifi_5g_ch36_5170-5190MHz_c5180M_r20M_g60_ch0` | 4 | 0 -> 0 | 0 -> 0 | 0 -> 0 |  |
| `n320_wifi_5g_unii2e_5400-5600MHz_c5500M_r200M_g55_ch0` | 22 | 4 -> 4 | 4 -> 4 | 0 -> 0 |  |
| `n320_wifi_5g_unii3_5743.75-5806.25MHz_c5775M_r62p5M_g60_ch0` | 16 | 3 -> 3 | 3 -> 3 | 0 -> 0 |  |
| **all** | 1084 | 395 -> 396 | 300 -> 301 | 26 -> 26 | 5 |

### 4.4 Every real-capture label that changed, and why

Nine stress captures (`tests/data/real_regions_f60ea81.csv` -> `real_regions_corrected.csv`, 1932 tracks): one label
changed; every other row is identical in label, entry, variant, confidence, verified and contradicting fields, SDW and
decode, except two confidence values.

| Capture, track | MHz | f60ea81 | corrected | Correction and evidence |
|---|---|---|---|---|
| `n320_ism2g4_2387-2487MHz_full` t182 | 2457.50 | signal | `~Bluetooth_LE` (0.845) | C017: the measured deviation (493 kHz) and 2 Msym/s (y^2 line spacing 2.000 MHz = 2 h Rs, h 0.5) are LE 2M; the old 320 kHz ceiling contradicted it. Off the 2 MHz raster by 829 kHz (a box merged with a neighbour), carried by the strong fields. |
| same capture, t125 / t171 (labels unchanged) | 2442.03 / 2453.89 | `~Bluetooth_LE` 0.963 / 0.813 | 0.981 / 0.853 | C017: the deviation contradiction (634 / 508 kHz against a 320 kHz ceiling) is gone. |

Sweep `lut_sweep_2026-11-10_preprocessed_m12s` with `--data-root lut_sweep_2026-11-10` (46 looks, 1084 tracks; 12
looks hold no detector region): five labels changed.

| Look, track | MHz | before | after | Correction and evidence |
|---|---|---|---|---|
| `cell_850_ul_wide_ul_dl_814.28-875.72MHz` t30 | 851.84 | signal (LMR_800 0.63) | `~LMR_800MHz_trunked/P25` (0.99) | C013: measured class psk (0.7), which contradicted [fm, fsk]; the P25 variant is verified by a 4.797 kHz line in \|y\|^2 (32 dB), the P25 LSM simulcast signature on an 851 MHz site channel. |
| same look, t32 | 852.17 | signal (LMR_800 0.63) | `~LMR_800MHz_trunked/P25` (0.99) | C013, the same (4.797 kHz line, 31 dB). |
| `wifi_2g4_2387-2487MHz` t114 | 2477.97 | `~Bluetooth_BR_EDR` (0.963) | signal (ambiguous BR/EDR 0.96 vs BLE 0.96) | C017: 1 Msym/s GFSK on 2478 MHz (a channel of both); the measured deviation, 519 kHz, contradicts BR/EDR (120-200 kHz) and used to contradict BLE too; within the LE range now, the two tie and the ambiguity rule refuses. The old label already carried a deviation contradiction. |
| same look, t32 | 2417.57 | `~Bluetooth_BR_EDR` (0.851) | signal (ambiguous BR/EDR 0.85 vs BLE 0.85) | C017, the same (470 kHz deviation, class fm, 3.6 MHz occupied: not BR/EDR-like; the old label had modulation and deviation contradictions). |
| `wifi_2g4_wide_2350-2550MHz` t11 | 2408.17 | signal (ambiguous BLE 0.94 vs BR/EDR 0.88) | `~Bluetooth_LE` (0.963) | C017: 490 kHz deviation and a 2.000 MHz y^2 line spacing (LE 2M). |

Seven other BLE labels in the sweep keep their label and gain 0.03 confidence for the same reason (C017: a measured
deviation above the old 320 kHz ceiling, now verified).

No other correction changed a label on real data. In particular the first-evaluation versions of C046 (DME over
1030 / 1090 MHz) and of C027 (LoRa band-plan burst floor) changed four labels (two synthetic SSR interrogations to
signal, two real `ISM_900MHz_device` labels to signal through ambiguity with LoRa) and were revised (section 1); the
final versions change none.

### 4.5 Band-only look-up (`nacw lookup`, no IQ descriptors)

`tests/test_look_up_synthetic.py` (150 positives and 150 single-violation negatives per labelable entry, seed 1):

| | recall | mislabel | negatives labelled as the entry | unusual emitters labelled |
|---|---|---|---|---|
| f60ea81 library (`lookup_f60ea81.json`) | 0.716 | 0.004 (33) | 0.147 | 0 of 600 |
| corrected library (`lookup_corrected.json`) | 0.698 | 0.003 (24) | 0.139 | 1 of 600 |

One random stream runs through every entry in that test, so a corrected range of one entry changes the draws of all
later entries. Run with a generator seeded per entry (300 positives each, the same draws for both libraries) the
corrections alone move recall from 0.720 to 0.704 and mislabels from 0.0036 to 0.0033; the entries that move are:

| Entry | recall | mislabel | Cause |
|---|---|---|---|
| `vor_ils_nav` | 0.94 -> 0.32 | 0 -> 0.003 | C084: no longer band-exclusive (GBAS VDB shares the band), so a narrow box at coarse resolution scores 0.92 x 0.85 below the tier-B threshold without the tone evidence only the classifier measures. Intended. |
| `iridium` | 0.94 -> 0.85 | 0 | C022: the test draws bursts up to the new 21 ms maximum at random in every 21 ms detector frame, which reads as continuous; real 20.3 ms simplex bursts recur in 90 ms frames. A test-generator artefact. |
| `wifi_5g` | 0.55 -> 0.48 | 0 | C015: the test draws channel widths up to 160 MHz at random for centres in the 45 MHz U-NII-4 range. A test-generator artefact. |
| `cell_aws_dl` | 0.91 -> 0.87 | 0 -> 0.003 | C007: widths up to 45 MHz drawn in the 25 MHz band 70 range. A test-generator artefact. |
| `ais` | 0.30 -> 0.30 | 0.027 -> 0.003 | C062: positives drawn on channels 75 / 76 are now inside the AIS ranges. |
| `dme_tacan` | 0.94 -> 0.95 | 0 | C046. |

The one unusual emitter labelled is a narrow hopper with 0.2-0.5 ms bursts in the 1.3 GHz radar band, which the
band-only look-up can no longer tell from an L-band radar's 409.6 us chirped pulse (C038); the classifier needs a
verified pulse, PRI or period field for that non-exclusive entry. The test pins it (1 of 150 for that emitter, 0 for
the other three).

## 5. Where the corrections list was itself wrong

| # | What the list says | What is the case |
|---|---|---|
| C046 | One DME range 962-1213 MHz; SSR at 1030 / 1090 MHz is told apart "by modulation, not by a frequency gap" | Not in this matcher: synthetic Mode A/C/S interrogation sequences at 1030 MHz verify DME's `pulse_pair` and `pri` fields through interval harmonics (24 us = 2 x 12 us, 36 us) and became ambiguous with DME (exact -> signal on two captures). Applied in part (the named DME channels only). |
| C008 | Add 1695-1710 MHz to `cell_aws_ul` | Incomplete: the band carries Metop-B AHRPT (1701.3 MHz) and Meteor HRPT (1700 MHz) direct broadcast, documented in this catalog's own 1.7 GHz polar-orbiter record; adding it to a band-exclusive entry would label those passes as handset uplinks. |
| C020 | `wifi_6e` OFDM descriptor is "HE only", rejects EHT 320 MHz | The descriptor already matches EHT: same 78.125 kHz spacing and guard intervals, and `bandwidth_sets_hz` already has 300-325 MHz; the name and source already said 802.11be. Text only. |
| C018 | LE Coded is rejected | LE Coded is 1 Msym/s GFSK on the BLE channels and is labelled `Bluetooth_LE/1M` today; only the variant name is wrong, and no stage-1 field separates it from 1M. |
| C044 | `amateur_2m`'s 2 kHz minimum and constant envelope "reject all of these" (weak-signal modes) | SSB (2.4-2.8 kHz) is accepted: 2 kHz is below its width, `ssb` is in the modulation list, and the envelope is not a tested field. Only CW and the narrow digital modes are rejected. |
| C025 | Keep only the two repeater centres of `sirius_xm` (a "rejects" fix) | The remedy would itself reject: with `requires: channels`, deleting the four (unconfirmed) satellite centres rejects every satellite carrier. |
| C005, C004, C009 | TDD periods "reject real signals" | No rejection was possible: both 2.5 and 5 ms were listed and a measured 5 ms period matched either. C005 (drop 2.5 ms on band 41) is a precision fix (class 2); C004 / C009 only reorder. |
| C033 | The 0.6-1.0 us `pulse_s` rejects P6 | The field tests the median pulse width; P6 always follows P1 / P2 (0.8 us), so the median stays 0.8 us. |
| C026 | The synth symbol rate rejects real signals | A synthesis recipe never rejects anything: the descriptor has no symbol rate. |
| C101 | Text only | Its should-be adds a channel (131.450 MHz) that the channel list lacked: a class-1 change. |
| C027 | Add the Meshtastic / ExpressLRS chirp sets and bursts | Right for the descriptor; lowering the band-plan burst floor too (as first applied) made two real `ISM_900MHz_device` labels ambiguous, so that part was not kept. |

## 6. What was not done or not run

- Corrections that need new entries, new waveforms as variants, or new decoders (C002, C045, C051, C085, C088) and the
  1695-1710 MHz uplink (C008) are later work; so is a list-of-ranges pulse test (C033) and per-centre synthesis rates
  (C026).
- Only the CPU was used. The X410 491.52 MSps looks and the `lut_sweep_2026-11-10_b` folder were not run (not asked).
- The sweep run is documented here but not pinned in a test (it takes ten minutes with four processes; the data test
  `test_data_root_finds_the_recordings` still covers the `--data-root` path on one of its looks).
- The f60ea81 synthetic generation classified with the corrected library is documented, not pinned: regenerating it
  needs the f60ea81 library (`nacw synth --library` on the files of commit `ebd0f8a`).
