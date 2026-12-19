# Catalog integration: US waveform map, coverage, corrections

_Final report of the implementing agent (Claude Opus 5.5), kept verbatim. Paths under `/tmp/.../scratchpad` were session scratch and no longer exist._

All six parts are done and committed on `main` in three commits: `1032178` (catalog), `05dde30` (generator and generated docs), `2c282bd` (coverage, corrections, unverified). Nothing was pushed. Only `docs/` and `tools/dev/` changed. Both `--check` runs pass, and I rendered every generated document with markdown-it: every table row has the same number of cells as its header, and no cell contains a Python repr.

## What was generated
| Document | Rows |
|---|---|
| `docs/US_WAVEFORM_MAP.md` (453 KiB) | 343 waveform rows in 7 family tables; site matrix 343 × 16; cellular band plan 31; non-terrestrial 43; non-communication emitters 20; off the air 6 (greyed); out of reach 130 (deduplicated) |
| `docs/US_BAND_MAP.md` | 310 segments, 18 recent changes, 13 quiet segments, 34 sources |
| `docs/US_SITE_PROFILES.md` | 16 sites / 625 ranked entries, 39 sub-types, 10 special US situations, 30 flags to the families |
| `docs/PLAN.md` section 1 (summary only) | family table 7, site table 16, wave table 6, the first 30 to build (all of waves 1 and 2), links to the three documents |
| `docs/catalog/priorities.yaml` | a wave for each of the 365 distinct ids, 6 off the air, 21 folded duplicates, 33 moved by hand |
| `docs/catalog/COVERAGE.md` | 22 folded pairs; 112 band-row holes; 119 records no site profile lists; 0 bands without a record; 17 disagreements |
| `docs/catalog/CORRECTIONS_TO_LIBRARY.md` | 107 corrections across 58 entries: 51 reject real signals, 16 mislabel, 7 add coverage, 33 text only |
| `docs/catalog/UNVERIFIED.md` | 132 constants, 517 stage-1 parameters, 619 deployment facts, 159 estimates, plus stubs and gaps |

The eight YAML files and `README.md` are in `docs/catalog/`. The two errata in file 03 were plain text substitutions, so I applied them to the copy, marked them, and said so in the README.

## Totals (the map shows 343 of 370 records: 21 folded as duplicates, 6 off the air)
- **By family:** Broadcast 26, Aero/marine/radar/GNSS/satellite 99, Land mobile/paging/amateur/rail 69, Cellular 20, Wi-Fi/Bluetooth/802.15.4/DECT/drones 47, Sub-GHz 73, Between the families 9.
- **By wave:** 0: 6, 1: 12, 2: 18, 3: 76, 4: 149, 5: 46, 6: 42.
- **Have column:** "D" is on exactly the 12 wave-1 ids. "L" is set when `existing_entry` contains a real `lut_library_usa.yaml` id.
- **Hand moves (33):** mostly to match PLAN §5 names, e.g. ATSC 3.0 2→4, CBRS 2→4, Mode A/C 2→3, LoRa 2→3, SAME / HD Radio FM / EHT 3→2, drone, rail, VOR/ILS and wireless-mic records →4, Cospas-Sarsat and satellite uplinks →5. Also AWDL and Wi-Fi Direct →2, federal P25 →3, range telemetry 3→4.
- **Off the air (wave 0):** GSM, UMTS, DSRC, OpenSky, LMS-6 radiosonde, Omnipod Eros.

## Top 15 holes from COVERAGE.md
Only the first three come from the site profiles. The rest are from band rows, and band-row matching is noisier; COVERAGE.md says so.
1. Public-safety ERCES / BDA in-building boosters
2. Other 902-928 MHz devices (catch-all)
3. Anterix 900 MHz private LTE — `lte_dl` bands lack 896-901 / 935-940
4. Federal RDT&E / PENAIDS telemetry, 2320-2345 MHz
5. Air Force UAS video downlinks, 5250-5350 MHz
6. BDA / DAS rebroadcast, 854-862 MHz
7. Pulsed-Doppler miss-distance sensors, 2417-2450 MHz
8. USCG RFID container tracking, 2.45 GHz
9. Private / educational LTE on EBS
10. DoD radars, 3450-3550 MHz
11. Globalstar feeder uplinks, 5150-5250 MHz
12. Part 15 5 GHz cordless / audio / drone links
13. USCG radionavigation aids, 5470-5600 MHz
14. FSS uplinks, 5850-5895 MHz
15. FSS uplinks, 6525-6700 MHz

## Constants on which two files disagree (recorded in COVERAGE.md, not resolved)
- **Ionosonde** (08 vs 02): symbol rate 30303 vs 15000 Hz; bandwidth 30 vs 20 kHz.
- **2G ALE** (08 vs 03): bandwidth 3 vs 2 kHz.
- **DECT pro audio** (05 vs 01): bandwidth 1190 vs 1728 kHz. This is probably occupied bandwidth versus channel spacing.
- **Retail 8.2 MHz anti-theft gates** (08 vs 06): bandwidth 2100 / 2800 / 450 / 750 vs 1600 kHz.
- **Prevalence** differs for 10 duplicate pairs, e.g. MAS 900, ALE, Part 15 FM transmitters, IoT-NTN and ATG.

No sync word disagrees across files. The cable-TV 64-QAM sync differs only in notation (`75 2C 0D 6C` as 7-bit symbols equals `EAB06EC`).

## PLAN.md edits outside the markers
- §3.3: site profiles now point to `US_SITE_PROFILES.md` and the map's site matrix, instead of "section 1".
- §5 intro: now points to the Wave column of the map and to `priorities.yaml`.
- §5 waves: PTC 220, WMTS and licence-free industrial FHSS moved from wave 4 to wave 6, together with the SiriusXM terrestrial repeaters. The records have no published sync word or integrity check for any of them. Wave 5 now says "SDARS satellite carriers".
- §7 idea 13: the index is now the map.

## What looked wrong or malformed in the research files
- **Extra file:** `05_fragment_proprietary.yaml` (15 records) is in the research folder. All 15 ids are already merged into file 05, so I did not copy it.
- **Duplicates:** five ids appear in two files (`microwave_oven`, `superdarn_hf_radar`, `sincgars_vhf_fh`, `level_probing_radar_6ghz`, `part15_fm_microtransmitter`). Another 16 pairs describe the same waveform under different ids. All are folded in the map.
- **Wrong shape:**
  - `eas_same_afsk` gives `bands_mhz.us` as a sentence instead of ranges.
  - `existing_entry` is free text in many records rather than an id.
  - The FLEX `value_hex` is a 330-character description, and the ATSC PN511 value has prose appended.
- **Missing content:**
  - 10 records have no modulation and 103 have no sync entry.
  - 154 records have no real integrity check. Many of these are legitimately analog or radar; others say "unknown", "not published", or "as <other id>".
- **Corrections outside the lists:** the microwave-oven 60 vs 120 Hz correction appears only in file 08's gaps and notes. Corrections for NXDN, CB, P25 LSM and others appear only in record notes. I added all of them to `CORRECTIONS_TO_LIBRARY.md`.
- **Left as found:** file 06's `regulatory_notes` keeps its superseded EnOcean text on purpose (its correction #97 says so).

## Key files
- `/home/sat3737/Documents/North-America-Common-Waveforms-LUT/docs/US_WAVEFORM_MAP.md`
- `/home/sat3737/Documents/North-America-Common-Waveforms-LUT/docs/catalog/priorities.yaml`
- `/home/sat3737/Documents/North-America-Common-Waveforms-LUT/docs/catalog/COVERAGE.md`
- `/home/sat3737/Documents/North-America-Common-Waveforms-LUT/tools/dev/build_catalog_tables.py`
- `/home/sat3737/Documents/North-America-Common-Waveforms-LUT/tools/dev/check_catalog_coverage.py`
