# The research catalog

The sourced record of truth behind the US waveform map. Every table in
[`../US_WAVEFORM_MAP.md`](../US_WAVEFORM_MAP.md), [`../US_BAND_MAP.md`](../US_BAND_MAP.md),
[`../US_SITE_PROFILES.md`](../US_SITE_PROFILES.md) and section 1 of [`../PLAN.md`](../PLAN.md) is generated from the
YAML files in this folder; edit the YAML (with a source), never the generated documents.

**Scope: the United States.** Canada and Mexico are future work (PLAN.md section 10). Their keys (`ca`, `mx`) are
kept in every record and hold `future`, except for the few values a researcher had already confirmed before the
scope changed on 2026-12-19 (about twenty regulation citations and a handful of band and prevalence values).

## The files

| File | What it holds | Size |
|---|---|---|
| [`00_allocation_backbone.yaml`](00_allocation_backbone.yaml) | The US Table of Frequency Allocations from 0.5 MHz to 7250 MHz, one row per segment: federal / non-federal services, rule parts, what actually transmits there, typical activity, the site types where it is received, platform. Plus `recent_changes` (auctions, sunsets, re-farming in 2025-2026), `passive_or_quiet` segments, `unverified_global` caveats and `sources`. | 310 band rows, 18 recent changes, 13 quiet segments, 34 sources |
| [`01_broadcast.yaml`](01_broadcast.yaml) | Broadcast, time and standard frequency, satellite radio, broadcast auxiliary (AM / FM / HD Radio, ATSC 1.0 / 3.0, WWV, shortwave, SiriusXM, wireless microphones, STL / ENG / RPU, cable leakage, C-band feeds). | 28 records |
| [`02_aero_marine_radar_sat.yaml`](02_aero_marine_radar_sat.yaml) | Aviation, maritime, radionavigation, radar, GNSS and observable satellite links (Mode S / ADS-B, UAT, DME / TACAN, VOR / ILS, ACARS / VDL2, AIS / DSC, every radar class, all GNSS, Iridium, Inmarsat, Globalstar, GOES, Meteor, radiosondes, range telemetry). | 102 records |
| [`03_lmr_paging_amateur.yaml`](03_lmr_paging_amateur.yaml) | Land mobile, public safety, paging, personal radio, amateur, railroad and utility narrowband data (P25, DMR, NXDN, trunking control channels, analog FM and its signalling, POCSAG / FLEX, FRS / GMRS / MURS / CB, amateur voice and data modes, AAR rail, EOT / HOT, PTC, MAS, SCADA). Also `cross_references` and `errata_this_file`. | 74 records |
| [`04_cellular.yaml`](04_cellular.yaml) | Cellular and licensed broadband, one record per air interface (LTE and NR downlink / uplink, NB-IoT, LTE-M, CBRS, LAA, C-V2X, direct-to-cell, boosters, fixed microwave, legacy GSM / UMTS / CDMA / WiMAX), plus `band_plan`: every US cellular band segment with operators, channel bandwidths, EARFCN / NR-ARFCN and sync raster. | 25 records, 31 band-plan rows |
| [`05_wifi_bt_154_drones.yaml`](05_wifi_bt_154_drones.yaml) | Wi-Fi (802.11b to be, AWDL, NAN, HaLow), Bluetooth BR/EDR and LE, 802.15.4, DECT and UPCS, UWB, drones (Remote ID, DJI DroneID / OcuSync, FPV, RC links), proprietary 2.4 / 5 GHz links, microwave ovens. Also `common_layers` (Wi-Fi MAC, Zigbee / Thread stack) and `cross_references`. | 48 records |
| [`06_subghz_ism_devices.yaml`](06_subghz_ism_devices.yaml) | Sub-GHz unlicensed and low-power devices: Part 15.231 remotes and sensors, 902-928 MHz ISM, utility metering (ERT, Wi-SUN, Gridstream, R900 …), LPWAN (LoRa, Sidewalk, Sigfox), RFID and toll tags, security and home-automation systems, 13.56 MHz. Also `regulatory_notes` and `covered_by_other_families`. | 75 records |
| [`08_us_site_profiles.yaml`](08_us_site_profiles.yaml) | What each of the 16 US site types should expect (`sites`, 625 ranked emitters with likelihood, level, activity and transmitter), 39 `extra_site_types`, 10 `special_us_situations` (Alaska, border, territories, …), 43 `non_terrestrial` signals, 20 `unintentional_emitters`, 30 `family_gap_flags`, and 18 waveform records for emitters between the families (leakage, Part 18, military HF / VHF, ocean radars …). | 16 sites, 18 records |

There is no family 07. The proprietary 2.4 / 5 GHz part of family 05 was researched separately and merged into
`05_wifi_bt_154_drones.yaml` before it was copied here.

Derived files, written by the two scripts in `tools/dev/` (do not edit by hand except where noted):

| File | What | Written by |
|---|---|---|
| [`priorities.yaml`](priorities.yaml) | The build wave (PLAN.md section 5) of every waveform id, the off-the-air list, the duplicates the map folds and the waves moved by hand. **The three curated sections are edited by hand**; `waves` is re-derived. | `build_catalog_tables.py --derive-priorities` |
| [`COVERAGE.md`](COVERAGE.md) | Duplicates, holes (emitters with no record), records no site lists, disagreements between files. | `check_catalog_coverage.py` |
| [`CORRECTIONS_TO_LIBRARY.md`](CORRECTIONS_TO_LIBRARY.md) | Every correction the researchers found for `lut_library_usa.yaml` and the manifest, ordered by effect. Not applied. | `check_catalog_coverage.py` |
| [`UNVERIFIED.md`](UNVERIFIED.md) | Every fact the researchers could not confirm, ordered by what is built on it. | `check_catalog_coverage.py` |

```bash
.venv/bin/python tools/dev/build_catalog_tables.py --derive-priorities   # after editing priorities.yaml or a record
.venv/bin/python tools/dev/build_catalog_tables.py                        # the map, band map, site profiles, PLAN section 1
.venv/bin/python tools/dev/check_catalog_coverage.py                      # COVERAGE, CORRECTIONS_TO_LIBRARY, UNVERIFIED
.venv/bin/python tools/dev/build_catalog_tables.py --check                # tables well formed, no repr in any cell
```

## The record schema, in brief

Each family file holds `waveforms:`, a list with one record per **air interface** (a receiver chain): a technology
whose receivers differ is split (P25 phase 1 C4FM and phase 2 TDMA), one whose receiver is shared is one record with
`variants`.

```yaml
- id: p25_phase1_c4fm              # snake case; reuses the id of lut_library_usa.yaml where it matches
  name: "APCO Project 25 Phase 1 FDMA, C4FM"
  existing_entry: ...              # the library entry that covers it today, or null
  standards: [...]                 # documents the values come from
  regulation: {us: "47 CFR 90...", ca: future, mx: future}
  bands_mhz: {us: [[lo, hi], ...], ca: future, mx: future}
  channel: {raster_khz, bandwidth_khz: [...], notes}
  prevalence: {us: common | occasional | rare | sunset, ca, mx, note}
  us_sites: [outdoor_urban, roadside, ...]          # the 16 site types where a US sensor plausibly receives it
  platform: ground_fixed | ground_mobile | aircraft | ship | satellite | balloon (or a list)
  rx_level: strong | moderate | weak | below_noise  # typical level at those sites
  us_activity: "continuous 24/7"
  lut:     {modulation, symbol_rate_hz, bit_rate_bps, deviation_hz, mod_index, ofdm: {scs_hz, cp_us, fft_size, n_used,
            symbol_us}, spreading: {chip_rate_hz, code, sf}, pulse: {...}, timing: {burst_ms, duty, frame_ms, slot_ms,
            superframe_ms, hop}, spectral_marks, emission_designator}      # stage 1: the look-up record
  verify:  {sync: [{name, value_hex, bits, as_symbols, position, period_ms}], matched_filter, known_structure,
            measurable}                                                     # stage 2: the signature
  demod:   {chain, integrity, open_fields, encryption, min_snr_db, min_capture_ms, complexity}   # stage 3
  references_impl: [...]           # open implementations consulted (file level where possible)
  sources: [{url, supports}]       # every number traces to one of these
  unverified: [...]                # fields the researcher could not confirm from an opened source
  notes: ""
```

Each family file ends with `out_of_scope` (above 7.2 GHz, below 0.5 MHz, far below the noise, or not on the air in
the US: one line each, with the reason), `corrections_to_existing` (what `lut_library_usa.yaml` or the manifest gets
wrong: id, field, was, should be, source) and `gaps` (what the researcher looked for and could not find). The shapes
vary a little between files (a rate may be a number, a list, a dict per mode, or a sentence); the generators tolerate
that, and `build_catalog_tables.py --check` reports what a record lacks.

The site vocabulary (exactly these strings): `indoor_home`, `indoor_office`, `indoor_industrial`, `indoor_medical`,
`outdoor_urban`, `outdoor_suburban`, `outdoor_rural`, `roadside`, `airport`, `coastal_port`, `at_sea`, `rail`,
`military_range`, `event_venue`, `tower_site`, `sky_view`.

## How the records were produced

On 2026-12-19, by parallel research agents, one per family, working from a common brief. The rules they followed:

- Every numeric value comes from a source the agent opened in that session: the regulation (eCFR 47 CFR, FCC and
  NTIA documents), the standard (3GPP, IEEE, ETSI, ITU-R, ATSC, NRSC, TIA, RTCA, Bluetooth SIG …) or, where the
  standard is paywalled, a well-known open implementation (rtl_433, gr-ieee802-11, srsRAN, dump1090, OP25,
  SDRTrunk, multimon-ng, Direwolf, SatDump …) or a reputable technical reference, cited by URL and, for code, by file.
- A value the agent could not confirm from an opened source is still given as its best value, and the field is
  listed under the record's `unverified`. A constant that could not be found (a sync word, a polynomial) is `null`,
  never invented.
- Sunset or regional technologies are included only if still on the air somewhere in the US in late 2026, with their
  `prevalence` marked; network sunsets, decommissionings and band changes were checked rather than assumed.
- Several families report that the shared web-search budget ran out part-way; they then reached sources by direct
  fetch of known pages, and say in `gaps` which facts rest on search summaries. [`UNVERIFIED.md`](UNVERIFIED.md)
  lists all of it.

The files are copied here unchanged from the research output, with one exception: the two `errata_this_file`
entries of `03_lmr_paging_amateur.yaml` (fixes the researcher found for its own file) were simple text corrections
and have been applied to this copy: `nxdn.notes` (AAR digital channels sit on the 7.5 kHz grid; Florida East Coast
went NXDN in 2023) and `industrial_remote_control.regulation.us` (the eight 90.35(c)(59) channel pairs). Each edited
string ends with `[erratum applied to this copy, see errata_this_file]`, and the `errata_this_file` list is kept.
