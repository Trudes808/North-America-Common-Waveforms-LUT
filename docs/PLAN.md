# Plan: identify, verify and demodulate every common US waveform, GPU native, inside ARGUS

2026-12-19; states brought up to the tree on 2026-12-28. Companion documents: [`WAVEFORM_STATUS.md`](WAVEFORM_STATUS.md) (which stages
exist for each waveform and how far it can go, generated from the code), [`ASSESSMENT.md`](ASSESSMENT.md) (where the code stood on 2026-12-19),
[`catalog/`](catalog/) (the sourced research records behind the tables here).

## 0. Scope

**In scope now: the United States.** Every waveform a wideband antenna on an SDR (1 MHz to 7.2 GHz, up to
400 MHz instantaneous bandwidth, 5 to 491.52 MSps) can expect at a US site: indoors, outdoors, on the
coast and at sea, near airports, rail, military and test ranges, event venues and tower sites, plus
everything that arrives from space.

**Paused: Canada and Mexico, and anything below 20 MHz** (section 10). The repository keeps its name; the library
gains a `region` key so the other two countries are an addition, not a rewrite.

For each waveform the library holds three things, and a waveform is the same id in every stage folder:

| Stage | Folder | What it is | Runs on |
|---|---|---|---|
| 1. Look-up | `nacw/stage1_lut/` | The ELINT-style record: where it lives, how wide, how it is modulated, its rates and timing. A blind measurement of each detection is matched against every record to produce **candidates**. | every detection |
| 2. Signature verification | `nacw/stage2_verify/` | What only that waveform has: its sync word or preamble, pilot structure, exact symbol or chip rate, slot and turnaround timing, deviation or constellation. Correlation and matched filtering against templates built from the standard. Produces **verified** candidates with a false-alarm bound, and hands its measurements on. | the top few candidates |
| 3. Demodulation | `nacw/stage3_demod/` | The receiver. Recovers the bits, decodes everything that is open, reads the protocol's encryption indicator, and ends in an integrity check. A pass **confirms** the waveform. | verified candidates |

### The second stage is called signature verification

**Signature verification** ("verify" in code; name confirmed by the owner on 2026-12-19). It answers one question: does this emission carry the
signature of the candidate waveform? It is what a receiver calls acquisition (find the preamble, estimate
carrier offset and timing) plus what technical ELINT calls parametric verification (measure the fine
parameters and compare them with the emitter record). "Verify" also names the evidence level it grants,
which keeps the three stages and the three levels aligned: candidate, verified, confirmed.
Alternatives considered: acquisition (accurate, but says nothing about the timing and rate measurements),
fingerprinting (already means identifying one specific transmitter), deep look (says nothing).

### Evidence levels

| Level | Reached by | Label written | Confidence |
|---|---|---|---|
| detected | the detector | `signal` | - |
| candidate | stage 1 | `~FM_broadcast` | the matcher's score, capped below the verified range |
| candidate, tied | stage 1 | `~Bluetooth_BR_EDR\|Bluetooth_LE` | the best alternative's score, same cap; each alternative keeps its own |
| verified | stage 2 | `~FM_broadcast` | from the false-alarm bound of the signature test, at most 0.99 |
| **confirmed** | stage 3, integrity check passed | `FM_broadcast` (no tilde) | **1.0** |

**Ties are named, not dropped.** When stage 1 cannot separate two or three records (same band, same
measured descriptor, no verified field that favours one), the emission is labelled with all of them,
`~A|B`, instead of falling back to `signal`. Stage 2 then runs the verifiers of every alternative and
stage 3 the demodulator of whichever verifies. A confirmed alternative takes the label alone; so does
the only alternative to verify. When two verify and neither confirms, the tie narrows to those two and
moves up to verified. A failed verification removes nothing (verifiers miss at low SNR), so a tie
nobody can break stays `~A|B`, which is still more than `signal` says. A tie among more than three
records stays `signal`. The row keeps the tie set (`alternatives`) and what broke it (`resolved_by`).

**"Verified" is a statement against more than noise (phase 17V).** The bound of a verifier is a probability under noise; clocks, line combs,
chirps, analogue FM and random FSK are not noise. Eight verifiers therefore also test what the standard puts in the signal and those do not: data
between the reference symbols (`nr_ul`), the cyclic prefix (`lte_ul`), a pilot as 47 CFR 73 has it (`fm_broadcast`), inner symbols around a sync
(`dmr`, `p25_phase1`), an access address a link may have (`bluetooth_le_data`), blocks that do not merely repeat (`hd_radio_fm`), whitened symbols
(`lora_us915`). Where nothing in the signal can tell (`noaa_weather_radio`: any FM voice on a weather channel), the evidence says so. The negative
tests hold every verifier against those sources, and a crash or a signal too short to test is a failure there
(`docs/dev/reports/2026-12-24_phase17v_verifier_bounds.md`).

Two rules keep "confirmed" honest. A decode confirms only when the checks that passed are strong enough
net of the search that found them: every demodulator reports `integrity_bits` (a CRC-24 is 24; two frames
with a CRC-16 are 32; minus log2 of the number of ways that many passes could fall among the candidates
tried, so two CRC-16 passes among 1000 alignments count 13, not 32), and confirmation needs at least 24. A result
that rests on a sync word alone, or on a repeated identity without a check (today's LTE cell identity,
DMR and UAT), is verified, not confirmed, until its check is implemented. Since phase 6B a check that passed on a
packet the verifier located counts together with that packet's sync term (the joint form,
`nacw/stage3_demod/base.py`: sum of check bits minus log2 of the hypotheses at that position minus log2 of the sync's
per-window probability, net of log2 C(windows, packets)); a sync word with no passing check still confirms nothing,
and the sync term is credited only to a packet whose own checks reach 16 bits net of their alignments
(`JOINT_MIN_CHECK_BITS`: a transmitter can send its genuine sync around content that is no packet); a weaker packet
counts its checks alone, as before. One BLE advertising PDU is worth about 34 bits that way, one 802.15.4 frame about
56, one DF17 about 44; a FLEX frame information word alone (15 bits) no longer confirms.

Every stage-3 result also states what it learned about the payload: `clear`, `encrypted` (only when the
protocol's own clear-text indicator says so, with the algorithm or key id it named), `encrypted_inferred`
(framing decodes, payload has no structure, the protocol has no indicator), `scrambled` (conditional
access), `proprietary` (open framing, unpublished payload), `none` (radar, beacons) or `not_attempted`.

<!-- BEGIN:GENERATED_US_MAP -->
## 1. The US waveform map

_Generated by `tools/dev/build_catalog_tables.py` from the sourced research records in [`catalog/`](catalog/) (2026-12-19). This section is the summary; the full tables are in three generated documents:_

- **[`US_WAVEFORM_MAP.md`](US_WAVEFORM_MAP.md)**: all 348 waveforms, one row each with the stage-1 look-up record, the stage-2 signature (sync words in full), the stage-3 proof, open fields and encryption indicator, plus the site matrix, the cellular band plan, everything non-terrestrial, the non-communication emitters, what is off the air and what is out of reach.
- **[`US_BAND_MAP.md`](US_BAND_MAP.md)**: the US allocation table from 0.5 MHz to 7.25 GHz in 310 segments: services, federal / non-federal, rule parts, what transmits.
- **[`US_SITE_PROFILES.md`](US_SITE_PROFILES.md)**: what each of the 16 site types should expect, 625 ranked entries.
- Cross-checks: [`catalog/COVERAGE.md`](catalog/COVERAGE.md) (duplicates, holes, disagreements between files), [`catalog/CORRECTIONS_TO_LIBRARY.md`](catalog/CORRECTIONS_TO_LIBRARY.md) (what the research says the present library gets wrong), [`catalog/UNVERIFIED.md`](catalog/UNVERIFIED.md) (what still needs a source).

**Totals.** 348 waveforms to build or name, 6 off the air, 43 non-terrestrial signals, 20 non-communication emitters. By build wave (section 5): wave 1 (exists today, becomes three-stage) **12**, wave 2 (everywhere, every day) **18**, wave 3 (outdoor and roadside) **77**, wave 4 (site specific) **152**, wave 5 (from the sky) **46**, wave 6 (named, not decoded) **43**.

### By family

| Family | Waveforms | Common | Most common | Table |
|---|---|---|---|---|
| Broadcast | 26 | 17 | FM broadcast, analog, ATSC 1.0 digital television, AM broadcast, analog, NOAA Weather Radio All Hazards, SiriusXM satellite downlinks, ATSC 3.0 / NextGen TV | [map](US_WAVEFORM_MAP.md#01-broadcast-time-signals-satellite-radio-broadcast-auxiliary) |
| Aero / marine / radar / GNSS / satellite | 99 | 59 | GPS L1 C/A, Mode S replies and squitters…, Galileo E1 Open Service, Galileo E5, GLONASS FDMA open signals…, GPS L1C | [map](US_WAVEFORM_MAP.md#02-aviation-maritime-radionavigation-radar-gnss-and-satellites) |
| Land mobile, paging, amateur, rail | 69 | 36 | APCO Project 25 Phase 1 FDMA…, CTCSS sub-audible tone squelch, Analog narrowband FM voice…, DMR, DCS / CDCSS digital coded…, FRS / GMRS | [map](US_WAVEFORM_MAP.md#03-land-mobile-public-safety-paging-personal-radio-amateur-rail-and-utility-data) |
| Cellular and licensed broadband | 20 | 9 | LTE, LTE uplink, 5G NR FR1 downlink, CBRS 3550-3700 MHz, 5G NR FR1 uplink, LTE-M | [map](US_WAVEFORM_MAP.md#04-cellular-and-licensed-broadband) |
| Wi-Fi, Bluetooth, 802.15.4, DECT, drones | 52 | 29 | Wi-Fi non-HT OFDM, Wi-Fi 6 / 6E 802.11ax HE, Wi-Fi 4 / 802.11n HT, Bluetooth Low Energy, Wi-Fi 802.11b DSSS / HR-DSSS, Wi-Fi 5 / 802.11ac VHT | [map](US_WAVEFORM_MAP.md#05-wi-fi-bluetooth-802154-dect-drones-proprietary-24--5--6-ghz) |
| Sub-GHz ISM, metering, LPWAN, RFID | 73 | 34 | LoRa CSS, UHF RFID interrogator…, Meshtastic LoRa mesh, 13.56 MHz HF RFID / NFC, Vehicle remote keyless entry…, Tire-pressure monitoring… | [map](US_WAVEFORM_MAP.md#06-sub-ghz-unlicensed-devices-metering-lpwan-rfid) |
| Between the families | 9 | 3 | Cable-TV / DOCSIS plant and…, Powerline networking, MoCA in-home coax networking, MIL-STD-188-110 serial-tone…, Motus wildlife tags, VDSL2 and G.fast telephone-li… | [map](US_WAVEFORM_MAP.md#08-between-the-families-leakage-industrial-military-hf--vhf-and-site-specific-emitters) |

### By site

| Site | Always there | Expected emitters | Waveforms listing it | Profile |
|---|---|---|---|---|
| home | Wi-Fi 2.4 GHz; Wi-Fi 5 GHz U-NII-1..4; Bluetooth LE; Switch-mode power-supply / LED-driver…; Digital-device leakage: PC / TV… (+4) | 51 | 148 | [profile](US_SITE_PROFILES.md#home-indoor_home) |
| office / retail | Wi-Fi 5 GHz U-NII-1..4; Wi-Fi 2.4 GHz; Bluetooth LE; Digital-device leakage: PC / TV…; Switch-mode power-supply / LED-driver… (+3) | 37 | 103 | [profile](US_SITE_PROFILES.md#office--retail-indoor_office) |
| industrial | Wi-Fi 5 GHz U-NII-1..4; Wi-Fi 2.4 GHz; Variable-frequency drives / motor…; Switch-mode power-supply / LED-driver…; LTE / 5G NR downlink, low band (+1) | 33 | 74 | [profile](US_SITE_PROFILES.md#industrial-indoor_industrial) |
| medical | Wi-Fi 5 GHz U-NII-1..4; Wi-Fi 2.4 GHz; Bluetooth LE; In-building DAS / small cells…; LTE / NR handset and IoT (+2) | 31 | 53 | [profile](US_SITE_PROFILES.md#medical-indoor_medical) |
| urban | LTE / 5G NR downlink, low band; LTE / 5G NR downlink, mid band; 5G NR / LTE TDD 2.5 GHz; 5G NR n77; LTE / NR handset and IoT (+10) | 69 | 222 | [profile](US_SITE_PROFILES.md#urban-outdoor_urban) |
| suburban | LTE / 5G NR downlink, low band; LTE / 5G NR downlink, mid band; 5G NR / LTE TDD 2.5 GHz; 5G NR n77; LTE / NR handset and IoT (+9) | 56 | 272 | [profile](US_SITE_PROFILES.md#suburban-outdoor_suburban) |
| rural | FM broadcast; Mode S / ADS-B 1090ES squitters and…; GNSS: GPS L1 / L2 / L5, GLONASS…; AM broadcast; HF shortwave broadcast (+2) | 49 | 217 | [profile](US_SITE_PROFILES.md#rural-outdoor_rural) |
| roadside | TPMS tyre sensors 315 / 433.92 MHz; LTE / NR handset and IoT; LTE / 5G NR downlink, low band; LTE / 5G NR downlink, mid band; Vehicle ignition / EV traction-inverter… (+4) | 36 | 161 | [profile](US_SITE_PROFILES.md#roadside-roadside) |
| airport | Mode S / ADS-B 1090ES squitters and…; SSR / Mode S / TCAS interrogations…; Aeronautical VHF AM voice; VOR, ILS localizer; DME / TACAN beacons and airborne… (+12) | 40 | 108 | [profile](US_SITE_PROFILES.md#airport-airport) |
| coast / port | AIS Class A / B, AtoN, base stations; Marine VHF FM voice; VHF DSC channel 70; LTE / 5G NR downlink, low band; LTE / NR handset and IoT (+4) | 37 | 156 | [profile](US_SITE_PROFILES.md#coast--port-coastal_port) |
| at sea | Marine S-band radars 2.9-3.1 GHz; AIS Class A / B, AtoN, base stations; Marine VHF FM voice; VHF DSC channel 70; GNSS: GPS L1 / L2 / L5, GLONASS… (+2) | 32 | 104 | [profile](US_SITE_PROFILES.md#at-sea-at_sea) |
| rail | Railroad AAR VHF voice and EOT / HOT…; LTE / 5G NR downlink, low band; LTE / NR handset and IoT; GNSS: GPS L1 / L2 / L5, GLONASS…; FM broadcast | 32 | 68 | [profile](US_SITE_PROFILES.md#rail-rail) |
| military / range | Military UHF air-ground AM voice and…; DME / TACAN beacons and airborne…; Mode S / ADS-B 1090ES squitters and…; SSR / Mode S / TCAS interrogations…; LTE / 5G NR downlink, low band (+1) | 40 | 88 | [profile](US_SITE_PROFILES.md#military--range-military_range) |
| event venue | Wireless microphones / in-ear monitors…; LTE / NR handset and IoT; In-building DAS / small cells…; Wi-Fi 5 GHz U-NII-1..4; Wi-Fi 2.4 GHz (+4) | 31 | 98 | [profile](US_SITE_PROFILES.md#event-venue-event_venue) |
| tower site | FM broadcast; Digital TV: ATSC 1.0 8-VSB and ATSC…; LTE / 5G NR downlink, low band; LTE / 5G NR downlink, mid band; Fixed point-to-point microwave (+3) | 30 | 139 | [profile](US_SITE_PROFILES.md#tower-site-tower_site) |
| sky view | GNSS: GPS L1 / L2 / L5, GLONASS…; Mode S / ADS-B 1090ES squitters and…; Mobile-satellite downlinks; SiriusXM SDARS | 21 | 57 | [profile](US_SITE_PROFILES.md#sky-view-sky_view) |

### By build wave

| Wave | Meaning | Waveforms | Examples, most common first |
|---|---|---|---|
| 1 | exists today, becomes three-stage | 12 | FM broadcast, analog, LTE, Mode S replies and…, APCO Project 25 Phase 1…, Bluetooth Low Energy, DMR, UAT 978 MHz ADS-B messages, FLEX paging, POCSAG paging, DECT 6.0 … |
| 2 | everywhere, every day | 18 | LTE uplink, 5G NR FR1 downlink, ATSC 1.0 digital…, Wi-Fi non-HT OFDM, 5G NR FR1 uplink, Wi-Fi 6 / 6E 802.11ax HE, Wi-Fi 4 / 802.11n HT, Wi-Fi 802.11b DSSS…, Wi-Fi 5 / 802.11ac VHT, NOAA Weather Radio All… … |
| 3 | outdoor and roadside | 77 | VHF aeronautical AM voice, CTCSS sub-audible tone…, Analog narrowband FM…, AM broadcast, analog, ATCRBS / SSR Mode A and…, DCS / CDCSS digital…, FRS / GMRS, LoRa CSS, ATSC 3.0 / NextGen TV, Federal government land… … |
| 4 | site specific | 152 | CBRS 3550-3700 MHz, VHF omnidirectional range, L-band long-range…, NEXRAD WSR-88D S-band…, Drone broadcast Remote ID, Airport surveillance…, DJI DroneID broadcast…, Over-the-horizon…, 13.56 MHz HF RFID / NFC, WSPR … |
| 5 | from the sky | 46 | GPS L1 C/A, Galileo E1 Open Service, Galileo E5, GLONASS FDMA open…, GPS L1C, GPS L2C, GPS L5, GPS military signals, SBAS L1, Iridium L-band TDMA/FDMA … |
| 6 | named, not decoded | 43 | Cellular signal boosters…, SiriusXM terrestrial…, Microwave ovens, Motorola DTR / DLR…, PTC 220 MHz Interoperable…, ANT / ANT+, Cable-TV / DOCSIS plant…, Sensus, Cambium ePMP, Industrial radio remote… … |

### Waves 1 and 2: the first 30 to build

Signature: the sync words or preambles stage 2 correlates against. Proof: the check that lets stage 3 confirm. Row numbers point into the map.

| # | Waveform | Wave | US bands (MHz) | Signature to verify | Proof of decode |
|---|---|---|---|---|---|
| 13 | **FM broadcast, analog** `fm_broadcast` | 1 | 87.9-107.9 | RDS offset word A (block 1): `0FC` (10 bits); RDS offset word B (block 2): `198` (10 bits); RDS offset word C (block 3…: `168` (10 bits) | RDS block checkword: 10-bit CRC with g(x) = 0x5B9 plus offset word; valid when syndrome… |
| 196 | **LTE** `lte_dl` | 1 | 617-652, 717-728, 729-756, +9 more | PSS (primary sync signal): d_u(n) = exp(-j\*pi\*u\*n\*(n+1)/63) for n = 0..30… (full in catalog); SSS (secondary sync signal) (62 bits): Interleaved pair of length-31 m-sequences: d(2n)… (full in catalog) | MIB: CRC-16 gCRC16(D) = D^16+D^12+D^5+1 (0x1021) over the 24-bit MIB, parity XOR-masked… |
| 77 | **Mode S replies and squitters at…** `ssr_adsb_1090` | 1 | 1089-1091 | Mode S reply preamble: `0xA140` (16 bits) | CRC-24, G(x) = 1 + x^3 + x^10 + x^12 + x^13 + ... + x^24 (CAD10-IV 3.1.2.3.3.1.2) =… |
| 155 | **APCO Project 25 Phase 1 FDMA, C4FM** `p25_phase1_c4fm` | 1 | 138-174, 380-399.9, 406.1-420, +7 more | Frame sync (FS): `5575F5FF77FF` (48 bits) | NID: BCH(63,16,23) + 1 parity bit, g(x) = 6331 1413 6723 5453 (octal), corrects 11 bit… |
| 230 | **Bluetooth Low Energy** `bluetooth_le` | 1 | 2400-2483.5 | Preamble LE 1M: **AA or 55** (8 bits); Preamble LE 2M: **AAAA or 5555** (16 bits); Advertising Access Address: `8E89BED6` (32 bits) | CRC-24: x^24 + x^10 + x^9 + x^6 + x^4 + x^3 + x + 1 (0x00065B), sent MSB first, CRCInit… |
| 156 | **DMR** `dmr` | 1 | 144-148, 150.8-174, 420-512, +4 more | BS sourced voice: `755FD7DF75F7` (48 bits); BS sourced data: `DFF57D75DF5D` (48 bits); MS sourced voice: `7F7D5DD57DFD` (48 bits) | slot type: Golay(20,8,7), g(x)=x^11+x^10+x^6+x^5+x^4+x^2+1 (6165 octal) |
| 72 | **UAT 978 MHz ADS-B messages** `uat_978_adsb` | 1 | 977.5-978.5 | UAT downlink (ADS-B) sync: `0xEACDDA4E2` (36 bits) | Reed-Solomon over GF(256), field polynomial 0x187 (x^8+x^7+x^2+x+1), first consecutive… |
| 173 | **FLEX paging** `paging_flex` | 1 | 152-152.84, 157.74-158.7, 454-455, +2 more | Sync 1: bit sync 1 + A…: **A word = &lt;mode code 16 bits> + A6C6; B = AAAA; then the inverted mode code (the 16 bits after that, before the FIW, are treated as dotting by multimon). Mode codes: 870C = 1600 bps 2-level, B068 = 1600 sym/s 4-level (3200 bps), 7B18 = 3200 bps 2-level, DEA0 = 3200 sym/s 4-level (6400 bps), 4C7C = 3200 sym/s 4-level (alternate)** (112 bits); frame information word (FIW) (32 bits): 2-level 1600 bps, BCH(31,21)+parity codeword | BCH(31,21) + even parity per 32-bit codeword (same code as POCSAG, generator 0x769; FLEX… |
| 148 | **POCSAG paging** `paging_pocsag` | 1 | 35.2-35.66, 43.2-43.66, 152-152.84, +7 more | preamble: **AAAA... (alternating 1010)** (576 bits); synchronisation codeword: `7CD215D8` (32 bits); idle codeword: `7A89C197` (32 bits) | BCH(31,21), generator x^10+x^9+x^8+x^6+x^5+x^3+1 (0x769), plus an even parity bit over… |
| 220 | **DECT 6.0** `dect_6_0` | 1 | 1920-1930 | S-field RFP (base): `AAAAE98A` (32 bits); S-field PP (handset): `55551675` (32 bits) | A-field R-CRC-16: g(x) = x^16 + x^10 + x^8 + x^7 + x^3 + 1 (0x0589), init 0x0000, result… |
| 238 | **IEEE 802.15.4 2.4 GHz O-QPSK PHY** `ieee802154_oqpsk_2g4` | 1 | 2400-2483.5 | Preamble: `00000000` (32 bits); SFD: `A7` (8 bits) | FCS CRC-16 ITU-T: x^16 + x^12 + x^5 + 1, init 0x0000, LSB-first (reflected, as in… |
| 304 | **Itron ERT** `itron_ert_900` | 1 | 902-928 | SCM frame sync: `1F2A60` (21 bits); SCM+ frame sync: `16A3` (16 bits); IDM / NetIDM preamble + sync: `555516A3` (32 bits) | SCM: BCH(255,239) shortened, generator polynomial 0x6F63, computed over the 80 bits… |
| 200 | **LTE uplink** `lte_ul` | 2 | 663-698, 699-716, 777-798, +8 more | PUSCH DM-RS: One SC-FDMA symbol per slot, l = 3 (normal CP; l… (full in catalog); PUCCH DM-RS: same ZC base sequences (length 12), cyclic shift… (full in catalog) | PUSCH: transport block CRC-24A / code block CRC-24B + turbo code (only if the grant is… |
| 199 | **5G NR FR1 downlink** `nr_fr1_dl` | 2 | 617-652, 717-728, 729-746, +6 more | NR PSS (127 bits): d_PSS(n) = 1 - 2x(m), m = (n + 43\*N_ID2) mod 127… (full in catalog); NR SSS (127 bits): d_SSS(n) = \[1 - 2x0((n+m0) mod 127)\]\[1… (full in catalog) | BCH: CRC-24C gCRC24C(D) = D^24+D^23+D^21+D^20+D^17+D^15+D^13+D^12+D^8+D^4+D^2+D+1… |
| 9 | **ATSC 1.0 digital television** `atsc_tv` | 2 | 54-72, 76-88, 174-216, +1 more | Data segment sync: **9 (binary 1001)** (4 bits); Field sync PN511: **017FCAAE66889E1D 7D353B3A458F2147 CF514C31043F0540 CFEEA966377B4A4E 717434FB15BCDAED 96DC92E397A3584D F12BC6508C1EFD6A C991DC2D06C0901C (511 bits MSB first, one zero pad bit appended)** (511 bits); VSB mode ID: `0A5F5A` (24 bits) | RS(207,187) over GF(256), field polynomial 0x11D, 20 parity bytes (corrects 10 byte… |
| 253 | **Wi-Fi non-HT OFDM** `wifi_ofdm_80211ag` | 2 | 2400-2483.5, 5150-5350, 5470-5895 | L-STF: frequency domain S(k) = sqrt(13/6) x (1+j) x c_k… (full in catalog); L-LTF (53 bits): L(-26..26) = 1,1,-1,-1,1,1,-1,1,-1,1,1,1,1,1,1… (full in catalog) | L-SIG even parity (1 bit) + RATE in valid set + tail zeros |
| 201 | **5G NR FR1 uplink** `nr_ul` | 2 | 663-698, 699-716, 788-798, +5 more | PUSCH DM-RS (CP-OFDM): QPSK Gold sequence (TS 38.211 5.2.1) with c_init… (full in catalog); PUSCH DM-RS (DFT-s-OFDM): low-PAPR type-1 ZC-based sequences (same… (full in catalog) | PUSCH: CRC-24A/CRC-16 TB + LDPC (needs grant) |
| 250 | **Wi-Fi 6 / 6E 802.11ax HE** `wifi_he_80211ax` | 2 | 2400-2483.5, 5150-5350, 5470-5895, +1 more | RL-SIG (24 bits): exact repetition of the L-SIG BPSK symbol (same… (full in catalog); L-SIG LENGTH mod 3 (12 bits): LENGTH = ceil((TXTIME - SignalExtension - 20)… (full in catalog) | HE-SIG-A CRC-4 (the 4 MSBs c7..c4 of the HT-SIG CRC-8 computed over HE-SIG-A1 B0-B25 +… |
| 251 | **Wi-Fi 4 / 802.11n HT** `wifi_ht_80211n` | 2 | 2400-2483.5, 5150-5350, 5470-5895 | Legacy preamble: L-STF / L-LTF / L-SIG as in wifi_ofdm_80211ag… (full in catalog); HT-SIG1 + HT-SIG2 (48 bits): two QBPSK symbols (data on the imaginary axis) | HT-SIG CRC-8 (x^8+x^2+x+1, preset ones, complemented) |
| 247 | **Wi-Fi 802.11b DSSS / HR-DSSS** `wifi_80211b_dsss` | 2 | 2400-2483.5 | Barker-11 spreading code (11 bits): +1 -1 +1 +1 -1 +1 +1 +1 -1 -1 -1; Long-preamble SYNC (128 bits): 128 scrambled '1' bits (DBPSK); Long-preamble SFD: `F3A0` (16 bits) | PLCP header CRC-16: x^16 + x^12 + x^5 + 1 (0x1021), register preset to all ones… |
| 260 | **Wi-Fi 5 / 802.11ac VHT** `wifi_vht_80211ac` | 2 | 5150-5350, 5470-5895 | VHT-SIG-A1 / A2 (48 bits): symbol 1 BPSK, symbol 2 QBPSK (immediately after… (full in catalog) | VHT-SIG-A CRC-8 (as HT-SIG) |
| 16 | **NOAA Weather Radio All Hazards** `noaa_weather_radio` | 2 | 162.3875-162.5625 | SAME preamble: **AB x 16** (128 bits) | voice: none; SAME: triple repetition (2-of-3) and field grammar |
| 255 | **BLE beacon and item-tracker…** `ble_beacons_trackers` | 2 | 2402, 2426, 2480 | Advertising AA: `8E89BED6` (32 bits) | CRC-24 (init 0x555555) |
| 229 | **Bluetooth BR/EDR** `bluetooth_classic` | 2 | 2400-2483.5 | Channel / device access code (72 bits): 4-bit preamble (1010 or 0101, chosen to… (full in catalog); Sync word construction (64 bits): from 24-bit LAP + 6-bit Barker (001101 if LAP… (full in catalog); GIAC (inquiry): `9E8B33` (24 bits) | sync word BCH(64,30) syndrome (up to \~5 bit errors tolerated in libbtbb) |
| 197 | **LTE-M** `lte_m` | 2 | 617-652, 729-756, 869-894, +2 more | host LTE PSS/SSS/PBCH: identical to lte_dl; with BL/CE support the PBCH… (full in catalog) | as LTE: MIB CRC-16, PDSCH CRC-24A + turbo, DCI 6-0A/6-1A etc. with CRC-16 RNTI-scrambled |
| 26 | **EAS / SAME header and…** `eas_same_afsk` | 2 | rides on the audio of am_broadcast, fm_broadcast, atsc_tv audio services, sirius_xm… | Preamble: **AB x 16** (128 bits); Header start: **5A435A43 ('ZCZC')** (32 bits); End of message: **4E4E4E4E ('NNNN')** (32 bits) | no CRC: integrity is the triple transmission (bitwise 2-of-3 majority) plus the fixed… |
| 14 | **HD Radio FM** `hd_radio_fm` | 2 | 87.9-107.9 | L1 system-control sync… (11 bits): 32-bit system control data sequence per L1 block… (full in catalog) | system-control parity bits and the 11 sync bits on every reference subcarrier (22-fold… |
| 258 | **Apple Wireless Direct Link** `wifi_awdl_apple` | 2 | 2437, 5220, 5745 | Legacy OFDM preamble: as wifi_ofdm_80211ag | MAC FCS CRC-32 |
| 248 | **Wi-Fi Direct** `wifi_direct_nan` | 2 | 2400-2483.5, 5150-5895 | Legacy preamble: as wifi_ofdm_80211ag / wifi_80211b_dsss | MAC FCS CRC-32 |
| 249 | **Wi-Fi 7 / 802.11be EHT** `wifi_eht_80211be` | 2 | 2400-2483.5, 5150-5350, 5470-5895, +1 more | RL-SIG + LENGTH mod 3 = 0 (24 bits): L-SIG repeated; L-SIG RATE 6 Mbps; LENGTH a… (full in catalog); U-SIG (52 bits): 2 BPSK symbols (QBPSK 2nd symbol signals… (full in catalog) | U-SIG CRC-4 |

<!-- END:GENERATED_US_MAP -->

## 2. One waveform, four files

```
nacw/stage1_lut/waveforms/<id>.yaml     the record: bands, raster, widths, modulation, rates, timing, marks, sources
nacw/stage2_verify/waveforms/<id>.py    VERIFIER: templates and the signature test
nacw/stage3_demod/waveforms/<id>.py     DEMODULATOR: the receive chain, integrity check, open fields, encryption indicator
nacw/synth/waveforms/<id>.py            reference transmitter: valid frames at any SNR, offset and rate, for the tests
```

A stage file imports only `nacw.core` and the same waveform's earlier stage (the demodulator reuses the
verifier's sync constants). That is what makes one waveform liftable: its four files plus `core/`. A test
enforces the import rule, and `tools/export_waveform.py <id>` will write a waveform and the parts of
`core` it uses into a standalone folder.

How deep stage 3 goes is stated per waveform, in four steps:

| Depth | Means | Example |
|---|---|---|
| D1 physical | symbols and bits recovered and framed | DMR 4-FSK symbols aligned to the slot |
| D2 link | header FEC and integrity check pass: **confirmed** | slot type Golay, CSBK CRC |
| D3 content | open fields decoded | colour code, talkgroup, source id, site id |
| D4 payload state | payload read, or its protection named | "AES-256, key id 0x12" from the PI header |

**Definition of done for a waveform**

1. Record: every number has a source; the record parses and passes the library check.
2. Verifier: a false-alarm bound, measured on noise and on the other waveforms of its band (zero false
   verifications over the negative set), and a detection curve against SNR on synthetic frames.
3. Demodulator: round trip on synthetic frames at four SNRs with random carrier and timing offsets;
   `integrity_bits`, open fields and payload state reported; zero false passes over the negative set.
4. Golden vectors from the standard or from an independent implementation, where either exists.
5. Seen on a real capture, or listed in the "not yet seen on air" table with the reason.
6. Runs on NumPy and on CuPy with the same results; batch throughput recorded in the benchmark table.
7. Its verifier states the extent of an emission it can vouch for (`extent = Extent(...)`, `nacw/core/extent.py`): start and stop, occupied width, each with its source, or that it cannot
   (phase 21T). `tests/test_tighten.py` holds it against the frames of its own test transmitter.

Most waveforms are thin. They sit on a few shared engines, built once in `nacw/core/dsp`:

| Engine | Shared chain | Waveforms that ride on it |
|---|---|---|
| FSK burst | discriminator, matched filter, sync correlation, slicer, whitening, CRC | BLE, Bluetooth BR, DECT, 802.15.4g, Z-Wave, AIS, UAT, POCSAG, FLEX, TPMS, weather sensors, security sensors, radiosondes |
| 4-level FSK voice / trunking | symbol slicer on 4800 or 2400 sym/s, 48-bit class sync, Golay / BCH / trellis | P25 phase 1, DMR, NXDN, System Fusion, D-STAR (GMSK), M17 |
| OFDM | cyclic-prefix timing, FFT, pilots and equaliser, QAM demap, convolutional / turbo / LDPC / polar | Wi-Fi a/g/n/ac/ax/be, LTE, NR, HD Radio, ATSC 3.0, DJI DroneID, ENG links, DOCSIS leakage |
| DSSS / CDMA | code correlation, despreading, tracking | 802.11b, 802.15.4 O-QPSK, GPS and other GNSS, Globalstar, CDMA pilots |
| Single-carrier PSK / QAM / VSB | RRC matched filter, timing and carrier recovery, unique-word correlation | ATSC 1.0, VDL Mode 2, P25 phase 2, TETRA, Iridium, Inmarsat, Meteor LRPT, GOES HRIT, SDARS, microwave links |
| Pulse | pulse detection, time-of-arrival deinterleaving, pulse-position decode | Mode S / ADS-B, Mode A/C, DME / TACAN, every radar (PRI, pulse width, scan) |
| Analog and tone signalling | AM / FM demodulation, tone and subcarrier detection, AFSK modem | FM stereo / RDS, NOAA SAME, APRS, ACARS, VOR / ILS, CTCSS / DCS, MDC-1200, EAS |
| Chirp | dechirp, FFT peak tracking | LoRa (all users), FMCW altimeters, CODAR |
| On-off keying | envelope slicer, pulse-width and Manchester decode, repeated-frame vote | remotes, key fobs, ERT meters, RFID readers, garage doors |

## 3. Architecture

### 3.1 Data flow

```
                        ARGUS (live)                                       files (offline)
   detector mask -> signal_snipper -> SnippetBatchMessage         wideband .sigmf-data + detector boxes
                     IQ on the GPU, one snippet per detection                     |
                                  |                                               |
                     SnippetSource (zero copy)                         CaptureSource (GPU channelizer)
                                  \_______________________  _______________________/
                                                          \/
                                                  Emission (IQSource + box + window)
                                                          |
                 tracker: joins emissions of one emitter across frames; remembers what it already knows
                                                          |
   stage 1   batch SDW measurement -> match against the library (bands table + waveform records) -> candidates
                                                          |            every emission; cheap; batched by length
   stage 2   per candidate waveform: resample to its canonical rate -> template correlation, structure tests
                                                          |            top candidates only; batched per waveform
   stage 3   demodulate -> FEC / integrity -> open fields, payload state
                                                          |            verified candidates only; inside a time budget
                                         Classification (label, level, confidence, fields, payload)
                                                          |
                 ARGUS: labels into the snippet annotations (sink) + class markers (dashboard)
                 offline: SigMF annotations (`nacw:` namespace, docs/ANNOTATIONS.md), emitter report, CSV
```

### 3.2 Contracts (in the repository today)

`nacw/core/types.py`: `Emission`, `IQSource`, `Candidate`, `VerifyResult`, `DemodResult`,
`Classification`, `Level`, `Payload`. `nacw/core/backend.py`: one code path for NumPy and CuPy
(`xp_of(array)`), and `from_device_pointer()` which wraps an ARGUS snippet's device buffer without a copy.
`nacw/stage2_verify/base.py` and `nacw/stage3_demod/base.py`: the two classes a waveform file subclasses.
`nacw/core/registry.py`: finds a waveform's stage objects by id.

### 3.3 The library becomes two tables

Today one entry is a waveform in a band context (`cell_700_dl`), and LTE's numerology is repeated in
eleven of them. Target:

- **Bands table** (`stage1_lut/bands_us.yaml`), from the FCC allocation table: for each segment the
  services, the rule parts, the coarse label a band-only match may give (`cellular_downlink_700`), which
  waveforms are expected there and at which site types. This is the prior.
- **Waveform records** (`stage1_lut/waveforms/<id>.yaml`): one per air interface, with its descriptor and
  the list of band segments and channel rasters where it is deployed.

Stage 1 scores a detection against the waveforms the bands table expects at that frequency, plus the
waveforms that can be anywhere (spurs, jammers, unintentional emitters). The migration is its own step
(phase 2) guarded by the regression suite, because the present matcher's zero-wrong-label result was hard
won and its rules must carry over one by one.

**Site profiles.** A sensor is told what kind of place it is in (`--site coastal_port`, or a list). The
profile reweights the prior: AIS is expected at a port and suspicious in Kansas. Profiles come from
[`US_SITE_PROFILES.md`](US_SITE_PROFILES.md) and the site matrix of [`US_WAVEFORM_MAP.md`](US_WAVEFORM_MAP.md) and
never forbid a waveform; they only move the prior.

### 3.4 GPU design rules

Measured on the GB10 on 2026-12-19 (CuPy 14.3, batch of 256 emissions of 65 536 complex samples, which is
34 ms of a fully occupied 491.52 MSps band):

| Primitive | GPU | CPU today |
|---|---|---|
| FFT of the batch | 2.9 ms | 132 ms |
| PSD (64 segments of 1024) | 4.2 ms | 477 ms |
| FM discriminator | 4.2 ms | - |
| Envelope and burst edges | 6.0 ms | (45 % of the 0.53 s per track) |
| Correlation, 64 emissions against 16 templates at full length | 28 ms | - |
| Syndromes of 1 000 000 candidate frames against 24 parity checks | 7.9 ms | - |

Those are bare primitives. The complete stage-1 measurement, built from the batched DSP core
(`nacw/core/dsp`, phase 1A, measured the same day on the same batch), costs about half a second: burst
detection at four time scales takes about 54 ms each and the symbol-rate spectra about 116 ms. That is a
couple of hundred times faster than the per-track code and still some fifteen times slower than a fully
occupied 491.52 MSps band arrives. Stage 1 therefore does not run on every sample of every frame: live
use rests on rules 6 and 7 below (a time budget, and measuring emitters once rather than every snippet),
on the snippets being decimated to their own bandwidth, and on sharing work between the burst scales,
which is a target of phase 1. Full-length correlation is the other expensive operation, which is why
stage 2 runs on few candidates at canonical rates.

1. **Everything is a batch.** A primitive takes `(emissions, samples)`. Emissions are bucketed by length
   (powers of two) and resampled once to the candidate waveform's canonical rate (BLE at 4 samples per
   symbol, LTE at 1.92 MSps, DMR at 48 kHz), so shapes are fixed and FFT plans and templates are reused.
2. **No host round trips in stages 1 and 2.** Stage 3 moves only packed bits to the host, and only for
   protocol parsing.
3. **Shared intermediates.** The discriminator output, the envelope and the PSD of an emission are computed
   once and reused by every verifier that asks (`Emission.cache`).
4. **Checks as linear algebra.** A CRC or BCH syndrome is a matrix product over GF(2): a million candidate
   frames are checked in one multiply. Sync search is one FFT correlation against a template bank.
5. **Custom CUDA only where arrays do not reach**: burst run-length encoding, Viterbi, later LDPC, polar
   and turbo decoding (NVIDIA's Sionna and Aerial decoders are candidates to reuse for LTE and NR SIB1).
6. **A time budget, not a cap.** Each frame has a budget; work is ordered by candidate score over cost;
   what does not fit is deferred or dropped and counted.
7. **Classify emitters, not snippets.** The tracker remembers a confirmed emitter. A broadcast station or
   a cell is decoded once and then only re-checked cheaply; the GPU goes to what is new.
8. **The same code on NumPy.** Tests and people without a GPU run the identical files.

### 3.5 Plugging into ARGUS

ARGUS's contract (Holohub `usrp_wideband_signal_detection`, README section 9): a classifier is an operator
with `spec.input<SnippetBatchMessage>("in")` wired to the snipper's `snippets_out`, configured from a
`signal_classifier` block. Each snippet carries its IQ on the device.

| Tier | How | Copy of the IQ | When |
|---|---|---|---|
| T0 offline / daemon | `nacw classify <preprocessed dir>` or a daemon that follows the sink's output folder (how the demo's classifier runs today) | disk, then one host-to-device transfer | works after phase 1 |
| T1 in-graph | a small C++ operator in Holohub, `SnippetClassifierBridgeOp`, holds the snippet buffers alive, hands their device pointers to `nacw.integrations.argus.classify_batch()` through an embedded interpreter, and emits the labels to the sink and the dashboard. Asynchronous: the graph never waits on a decode. | none | phase 4 |
| T2 native kernels | the few hot loops that profiling singles out become CUDA kernels behind the same Python functions | none | when measured |

Additions ARGUS needs, all small: an output message carrying label, level, confidence, payload state and
decoded fields per snippet; a way for the classifier to ask the snipper's ring buffer for a longer or
wider cut of one track (RDS, FLEX and an LTE MIB need tens of milliseconds to a second of one emitter);
a per-frame noise-floor estimate alongside the snippets.

### 3.6 Two operating modes: live labels channels, a file labels detections

**Live: label channels, not packets.** Inside ARGUS the classifier does not try to decode every detection.
It collects candidates from the whole band and works through them, keeping a **channel ledger**: for
every spot in frequency, the stack of waveforms found there, each with the parameters it was found with
and the level it reached. Work goes only to what the ledger cannot yet explain.

1. Every detection is first compared with the ledger at its frequency (all boxes of a frame against all footprints in one array
   comparison). If a settled entry there has the
   same parameter set (centre, bandwidth, modulation class, symbol rate, deviation, burst length), the
   detection is counted against that entry and no stage-2 or stage-3 work is spent on it.
2. A detection the ledger does not explain becomes, or joins, a pending entry in the backlog. A pending
   entry is held once per channel and parameter set, however many detections arrive for it.
3. The backlog is worked inside the time budget, ordered by how much of the band a success would label
   per second of GPU time. An always-on FM station or LTE cell is decoded once, marked, and left alone.
4. An entry that fails is retried with back-off (more signal, better SNR) and then parked as an unknown
   with its measured parameters.
5. Once the backlog is clear, new work appears only when a detection has a different parameter set from
   everything the ledger holds at that spot, or when the receiver tunes to a band the ledger has not seen.
   In a band like 2.4 GHz ISM the stack keeps growing: Bluetooth LE, BR/EDR, Wi-Fi, 802.15.4 and other
   IoT waveforms, each on every channel they are seen on.

**The channels under a box are searched, not the box** (`nacw/pipeline/live_emitters.py`, phase 11L). At 50 MSps and above the
detector merges stations, trunked channels and whole cellular bands into boxes no record fits. In every tuned band whose records
hold always-on or narrow waveforms (FM, TV, weather radio, P25, DMR, paging, LTE, NR) the live loop therefore asks the question file mode
asks (`emitters.py`), as work it orders and pays for:

1. *Cover.* Every frame adds its boxes to a count per detector column; a column is covered when boxes hold it for a fifth of the last two
   seconds.
2. *Scan* (3 to 45 ms). The averaged spectrum comes from the chunk spectra the searches read anyway. It lists the channels under covered
   columns: raster channels, narrow peaks, NR windows, and the LTE raster ordered by the carrier's empty DC sub-carrier, which puts
   nearly every carrier among the first dozen of several hundred points. A new scan follows when new columns are covered or new boxes wait.
3. *Search.* One waveform on all its due channels in one batched call, on windows that grow until the channel confirms. **What is
   paid for is where the classifier chose to look.** A channel listed from the cover or the spectrum, one under a merged box, and
   every LTE and NR carrier pays for every channel listed so far, times the looks taken, in the bound and the integrity bits
   (`emitters._judge`). A channel the detector named, by a box of its own whose geometry admits the waveform, narrower than 1.5 channel
   steps and centred within half a step of the channel, is judged alone, as the ladder judges any box. The entry's attempts
   say which it was ("named by its own box", or "channel inside boxes, N tried"). A weak FM station beside a strong one is dropped only when it
   carries that station's programme (`fm_programme.py`); file mode judges its finds the same way
   (`emitters._fm_own`, phase 19L).
4. *Explained from then on.* A find is a settled entry on its own channel, with the band it occupies. Boxes are explained at the gate
   as a piece of it, or as a merged box of whose power the emitters of one record hold at least half. Boxes that arrive before the search
   wait for it (`sighted`) and are not measured. When every channel under a box was looked at in vain, the box is only described, last.
5. *Newcomers.* Pieces are spot-checked as other boxes are (at most once a second per entry); every fiftieth merged box checks one of the
   emitters under it on its own channel. A narrow channel whose verifier misses twice is searched for the other narrow waveforms.

Work is ordered by expected labels per second, where a cell counts for the megahertz of covered band nothing explains yet: a few wide
carriers no longer wait behind many narrow searches.

**What every stage left open gets a last best guess** (`nacw/pipeline/live_guesses.py`, phase 15L), by the rules file mode ends with and by the same functions
(`artefacts.py`, `leftovers.py`): a steady line of the receiver or of a clock, a burst in a band licensed to one service or shared by two; and stage 1's guess
at a burst is withdrawn from boxes that hold only noise. The rules are asked of a ledger entry by two of its boxes (up to four when they do not agree), so an unknown is measured once and
then only seen again. "Steady" means in the average of what the look has shown so far: first after a quarter of a second, then again each time that time
has doubled, and a label the longer average does not bear is taken back. It is the last work but one (before the measurements that can only describe), never
more than a best guess, and the loop goes on deciding by what the stages said. Of snippets only whole-band ones (time-only mode) can be asked, and only
where the signal beside the box was delivered too.

**Wide detections nobody searches by channel are split in the background.** This is what remains of `subchannels.py`: boxes on for less
than a fifth of the time, bands with a raster record that is not in the list above (ISM), and snippets. A box wider than any candidate's channel, or one that
nothing matched, is cut into possible sub-channels at the lowest priority: first along the channel
rasters of the records in that band, then blind, by valleys in its spectrum and by its on and off times.
Each sub-channel becomes a detection of its own and goes through the same ledger. This is what lets the
P25 channels inside one merged 2.7 MHz box at 800 MHz be found. A box that already has a candidate is
split only when it is also several times wider than that candidate's channel.

**Waveforms that coexist are separate entries.** A record names the waveforms that are present together
with its main one (`coexist:`): an FM station's HD Radio sidebands and the SAME bursts in its audio,
LTE-M on an LTE cell, HT, Wi-Fi Direct and AWDL frames on a Wi-Fi channel. After the main waveform
settles, each of these is probed at low priority and becomes its own entry in the channel's stack, or is
remembered as tried and absent. Ones that are on air only now and then (`coexist_rare:`, SAME) are
probed again on a slow schedule. Alternatives (P25 or DMR on a land-mobile channel) are not probed this
way: the ladder already decides between them.

**Catching a newcomer on a known channel.** Every fiftieth explained detection of an entry is measured
anyway, and when it is strong enough the entry's own verifier runs on it. Two misses in a row open a new
entry. This is what separates a DMR or analog signal arriving on a channel that was P25, where the
stage-1 descriptor cannot. The sub-channels of a split box are checked the same way from the parent's
sightings (the detector keeps drawing the merged box, never them): every fiftieth sighting measures one
settled child's channel on it and, when the channel is on, runs the child's verifier. These checks take at
most a tenth of the budget; on a tight budget they wait.

**A licensed carrier owns its band.** A verified LTE, NR or ATSC carrier keeps its occupied band (an LTE
cell's from its MIB, else from the spectrum around it) beside the verifier's channel, and every detector box
inside that band is a piece of it, however narrow: explained without measurement, and unknown pieces seen
before it verified are folded into it. Unlicensed channels (Wi-Fi) do not own their band: Bluetooth and
802.15.4 share it.

**Free information first, one search per channel, measurement last** (`nacw/pipeline/intake.py`, phase 9L). On a dense
band most new box shapes bring nothing: of 362 in the first loops of 2.4 GHz at 100 MSps, 93 brought a channel the ledger did
not have, and all were measured at 20 ms each. A new detection is therefore taken in like this:

1. *Geometry.* The look-up is asked about the box alone (centre, width, duration against the records' bands, widths, rasters
   and burst lengths; no IQ, 60 us). It says which waveforms the box admits and on which channels.
2. *Is anything new here?* A box is a re-sighting, explained and counted at no further cost, when every packet waveform it
   admits has been searched for on its channels, a record that fits it as well as any (within the look-up's margin) is held
   there at verified or better, the other records that fit as well were searched for to the end, and it is no longer than the
   longest burst of its record. A box that admits no testable waveform is a fragment when it lies inside the nominal width of
   held packet channels (not of a Wi-Fi channel, which other emitters share).
3. *Sighted.* Otherwise a box whose waveforms are all packet waveforms on a raster (`LiveConfig.sweep_waveforms`: Bluetooth,
   802.15.4, P25, DMR, Wi-Fi) becomes a **sighted** entry: placed by geometry, not measured, level detected, label `signal`,
   shown as `pending (sighted)` with what it admits. It waits for a search of its channels.
4. *Channel search.* The verifier and demodulator of one waveform run on many channels in one batched call, each channel once
   for all the boxes waiting there, on windows that grow while boxes wait. A box that holds packets the search found is folded
   into that channel's entry; a box left with nothing to look for is a re-sighting (2) or goes to the measurement.
5. *Measurement last.* A box that names no waveform a stage could test, or whose channels were searched without success, can
   gain a descriptor and at best a candidate label from a measurement. Those are measured in bulk when nothing that may label
   a channel is due, and stay `unmeasured` in the ledger, with the reason, until then. Boxes of the other waveforms (FM, LTE, NR,
   TV: always on, few) are measured first as before.

Which waveforms a box waits for is a list (`nacw/pipeline/beside.py`, `WAITED`), because everything above hangs on what a box admits: when it is folded, what its entry counts, which boxes
ask for a channel again. **An id outside that list is, until it is verified on a channel the box can mean, as if no record named it**: every box asks for its channels, they are searched in a
queue of their own (`LiveConfig.beside_share` of the budget first, the rest when nothing else is due), nothing waits for them. An id more in the library then changes no name of another one.
The list gives each id's reason (`WAITS`); ids off it are searched the likely ones first (`LIKELY`). Work done late is done as of the frame it was due at (`nacw/pipeline/due.py`): what a loop finds does not depend on how far behind
it is, as long as the signal is held; an entry whose signal is gone says so and waits to be seen again.

A channel search also answers "what else is here": boxes the ledger already explains still say which waveforms they admit,
and one never searched for on that channel is queued, so stacks grow; one searched for without success is looked for again
every `resweep_after_s` (10 s) while such boxes keep coming. LE-data searches add up (`nacw/pipeline/accumulate.py`): each analyses
only the signal since the last one and is judged with everything found on the channel before, by the verifier's own bound; in spare
time a channel without a find is looked at again after 1 s, then less often. An 802.11b result belongs to the channel its beacons
name. First probes for coexisting waveforms are batched and compete with the searches. Work is ordered by what it is expected to label per second;
spot checks beyond 2 % of the budget wait while anything that may label a channel is due.

**What a search reads is a matter of the stream, not of the clock on the wall** (`Intake._sweep_window`). A search the loop gets to late reads the signal it was due on: the window
that ended at the first frame at which it could have been made, as long as those samples are held (`iq_horizon_s`). The budget decides how much is done by when; once the
backlog is worked, the names are those of a loop that kept up, whatever else was searched for in between (`tests/test_live_order.py`). A loop that stays behind for longer
than the horizon does read other signal. The searches of a band's stations and cells still read the newest signal.

**The accounts hold everything.** The gate and the choice of the next item are charged to the budget like any other work
(`seconds["gate"]`, `seconds["scheduling"]`). `intake_summary()` says how many detections were explained (by footprint, channel,
fragment, carrier), joined, queued (and for what), folded and measured.

**Stage 1 in the live loop is batched**: the entries measured in a step are measured together, each on its own
window (windows of one decimation and length share a batch on the GPU; one or two small windows run on the
host, where a batch costs less than the GPU's launches).

**File: label every detection.** On a recording there is no time budget. Every detection is taken through
the stages on its own bursts, and the ledger only shares work, it never skips a detection. Since phase 5F
`nacw classify` does this (what goes on after these steps, and `--quick`, which stops here: "Every possibility" below): each stage searches a channel of the recording once and lists what it found as
events in time and frequency, and a track is labelled only from the events inside its own detector regions
(`nacw/pipeline/attribution.py`); what its band holds elsewhere is reported next to it (`in_band`), and a track
that is on for most of the recording owns its whole band. `--quick --band-evidence` restores the old behaviour.
Since phase 6B every detector box has a label and a level of its own (`nacw/pipeline/boxes.py`, `lut_boxes.csv`, and
each region's SigMF annotation): the events inside that box, from any search of the recording, bounded with the whole
search's penalty; Bluetooth BR/EDR and LE data re-score a lone packet against the piconets and links confirmed elsewhere
in the recording (identity-linked); a box of an always-on track takes the track's label and level; a box of a bursty
track without evidence of its own takes the track's label as a candidate estimate (`--no-box-estimates`: `signal`).
Since phase 20A each annotation says `unknown`, `soft` or `hard` and where the label comes from ([`ANNOTATIONS.md`](ANNOTATIONS.md)), the emitters found
under a box have regions of their own, and the labels go to a folder of their own; the input is changed only with `--in-place`.
A waveform labels a box only when its own events there cover at least 0.3 of the box's width (round 3); narrower
verified or confirmed events are the box's contents (`contains`: a 2 MHz parent box over P25 channels reads "contains
P25", not P25), and a box holding nothing but contents is reported as such (`how = contains`, drawn dashed).
The track row gains its box counts, and a bursty track's label follows its boxes: the waveform whose labelled boxes
hold most of the airtime x bandwidth, at the best level they reach (`label_share`: boxes carrying it, boxes carrying
anything, its share of the area; the other waveforms in `box_minority`, contents in `box_contains`); always-on tracks
keep the ladder's label. In file mode the Wi-Fi searches decode every frame inside the detector's boxes (the PSDU cap
applies to the others), and `--split-wide` sub-channel results label the boxes of their parent track.

**File mode searches the channels inside a box (phase 10W).** At 50 MSps and above the detector merges neighbours: two FM
stations, a dozen P25 channels or a whole cellular band become one box that fits no record. After the ladder,
`nacw/pipeline/emitters.py` takes every channel the boxes cover for at least a fifth of the time and that no track settled,
and runs the waveforms of that band on the channel itself: raster channels (FM, TV, weather radio), narrow spectral peaks
(P25, DMR, paging), and the LTE and NR carrier searches. How many channels a box holds is decided by the spectrum, not by a
limit per box; the number tried is paid for in every bound and every count of integrity bits. An always-on box takes the
record's label at the level its emitters reach when they hold at least half of its power; unlabelled slices of a verified station or carrier
become candidate estimates, last of all rules. `lut_emitters.csv` lists each emitter, `nacw:emitters` lists them on every
annotation; `--no-emitters` turns the search off. A merged track wider than any emitter (110 MHz) no longer absorbs the boxes
inside it. The live loop asks the same question in its own way (`live_emitters.py`, above).

**File mode goes through the whole recording (phase 11A).** One pass analyses the first 64 Mi samples: 0.137 s of a second at
491.52 MSps. `nacw/pipeline/windows.py` cuts the rest into windows of whole detector frames, one in memory at a time; each is a short
recording of its own for stages 1 to 3, and what they find goes back to the recording's time and into the one result pool the boxes are
labelled from. K windows are K searches: every bound gains log10 K and every count of integrity bits loses log2 K, the first window
included. A recording that fits one pass is untouched; `--quick --first-part-only` restores the old behaviour.

**A box can be no transmission at all (phases 11A, 12G).** Of the open detections of the wide looks, 72 % lie on steady unmodulated lines.
`nacw/pipeline/artefacts.py` finds them in the averaged spectrum and keeps two things apart. *The receiver's own* (`how = receiver artefact`): the
leakage of its oscillator at the tuned frequency and the phase-noise skirt about it (`receiver_dc_spur`), and the lines it shows with nothing on its
port (`receiver_clock_line`), known only from a profile of that radio. *Clock interference* (`how = clock interference`): a clock heard through the
port or made in the receiver, source unknown, recognised by its own properties: harmonics of one clock, lines every 31 to 35 kHz (a
spread-spectrum clock), a comb of about 1 MHz (`clock_interference`, `receiver_spur_comb`). The clocks heard on the bench where the wide looks were recorded are listed in
`clock_interference.yaml` as a description of that site, used for its radios only. A box such a line explains, which no stage verified, takes the label as a
best guess and never more. A stage-1 guess at something that comes in bursts of 0.2 ms
or more is withdrawn from a box with nothing of its own in it.

**A receiver's profile (phase 12G).** `tools/receiver_profile.py build` makes one from short looks at many tunings with nothing connected: which lines stay
when the radio is retuned, which are products of its oscillator with its converter's clock, which keep a fixed distance from the oscillator. It is
kept per serial number outside the library (`~/.config/nacw/receivers`, `$NACW_RECEIVER_PROFILES`) and found by the serial in a recording's metadata,
or given with `--receiver-profile`.

**A burst in a band licensed to one service (phase 11A)** that no stage and no rule labelled is a best guess at that service
(`nacw/pipeline/leftovers.py`), with the cyclic prefix as its evidence where the box is long enough to show one.

**A confirmed box means that what is in it was confirmed, at that frequency (phase 17A).** Two ways it did not are closed. *An inherited level.* A box
of an always-on track takes the level and the waveform of the carrier that lies in it (`emitters.keep_inside`, `carriers_of`), not of the best one of
the track; of two carriers it spans it takes the better one, and `also` names the other's waveform. NR carriers end at the guard between them, found where
the power changes least from frame to frame (`_nr_apart`), because a TDD carrier's averaged power shows no edge. *The receiver's image.* A strong emission is
received a second time, 37 dB weaker and with its spectrum reversed, at the frequency mirrored about the tuned one, and decodes there. `nacw/pipeline/images.py` asks
the recording about every find, whatever its waveform: is its power the mirrored copy of what lies at the mirrored place at that instant? Such finds count for
nothing, and a box they fill is a best guess at `receiver_image` (`how = receiver artefact`) that names the emission. The two ends of a complex band are one
frequency: one find is kept, and its evidence names both. The live loop asks the same of every result that would open or raise an entry (`live_images.py`).
Phase 18I: the question is also put to ARGUS's frequency-mode snippets, from the two cut-outs at the mirrored places (`integrations/argus/mirror.py`, the same number and
thresholds), for results and for every box that has a much stronger one at its mirrored place; where nothing was delivered there the result stands and says so. And a packet that a search
decodes without counting it (LE data with an access address no link may have: `VerifyResult.places`) still names a place to ask about.

**A narrow carrier inside a wide box is listed, not made its label (wave 3C).** A slice of an always-on track keeps the track's label when all that it holds besides is
land-mobile or paging carriers (`emitters.PEAKS`), each over less than a tenth of its width: a P25 control channel at 769.2 MHz in a merged box over 734 to 783 MHz stands in
`contains`, and the box stays the LTE downlink's.

**Pulses are looked for on their channels, not where a box is on (wave 3D).** A DME interrogation is two pulses of 3.5 us, thirty times a second: no column is ever covered by it, and at
491.52 MSps the box over it is as wide as whatever shares its frame. File mode therefore searches the fixed channels of DME, secondary radar and UAT (`emitters.PULSED`) wherever any box, however
short, reaches them, over the whole recording, and pays for every channel searched. What it finds stands in `lut_emitters.csv` and in `nacw:emitters` of the boxes over it; a box takes a label
from it only by its own events. The live loop does not search this way yet: there a pulse waveform is tried on the boxes stage 1 gives it.

**What a ledger label is worth.** The entry ("this channel holds this waveform") carries the level that
was proven, up to confirmed. A detection that inherits its label from an entry is written as an estimate
(`~label`, with the entry it came from); only a detection that itself passed a demodulator is written
bare at 1.0. For packets the entry's level says that such packets were decoded on the channel at some time: on the recorded looks file mode finds them in 45 to 49 % of the
boxes that are told so, and another waveform in 6 to 7 % (the audit of phase 19L). So every box says what its label rests on (`nacw/pipeline/live_basis.py`, the plug-in's `basis`): its own samples (`decoded_here`), a packet a search
found in it (`packet_here`), a carrier that is always on (`emitter_piece`), or only the channel (`channel_entry`).

**What names a box (phase 19N, `nacw/pipeline/live_names.py`).** Not the entry it happened to join on its way through the queues, but a rule asked of the box and of what is held at verified or better now, again whenever an entry in its band changes
and as long as the loop holds the samples of its time: the packets found in it; else the emitter whose band holds most of it, or those of one record that hold half of its power; else every packet channel that is held there and that the box fits by place, width and
length. Two entries that explain it equally both name it (`A|B`). Below verified a box says what its own entry says. So a name does not depend on which of two entries came first, nor by itself on what was looked for and not found. (Which channel is searched when still can, where several waveforms share channels: on one of six looks a few Bluetooth entries at their limits come and go with the 802.15.4 search; report of phase 19N, 1.4.)
**A region that holds a station is not that station**: entries of one record name a box only when their bands cover half of its width (`emitters.NAME_SHARE`, `cover_share`; a narrow channel counts as 400 kHz or one detector column, the width it may be
drawn at). The same share holds in file mode for what emitters say of boxes (`emitters.fills`, `not_filled`). Otherwise the box is what its own samples make it, and lists what is held in it (`contains`).

**Tight boxes (phase 21T, `nacw/pipeline/tighten.py`, `live_tight.py`).** A detector box is where a mask found energy: it ends on the detector's cells, joins neighbours and takes in skirts. Where what was found
in a box is clearly smaller than the box, the output has the emission's own start, stop and band edges, one box per emission, and what is left as open `signal` where it holds energy. Labels and levels are decided
before and do not change; `lut_boxes.csv` stays the detector's. File mode writes this by default (`--no-tighten`, `--tighten-level`), the live labels carry it as `children`. `--split-wide`, which cuts a wide box
where its spectrum has valleys, stays for what no waveform was found in ([`ANNOTATIONS.md`](ANNOTATIONS.md), "Tight boxes").

**Every possibility (phase 23E, `nacw/pipeline/thorough.py`; what `nacw classify` does since 2026-12-29, the owner's decision; until then the option `--thorough`, which is still accepted).** After the ladder and the emitter search the comb asks every built waveform on every channel an open box touches, each channel once over the whole recording. A
waveform's channels follow from what its verifier declares: its centre rule, its own channel plan (which counts wherever it holds the box, also where the band's record does not list the waveform: 802.11ax at 2.4 GHz), else the
pieces of the box that are as wide as it is. Cells and stations that send in bursts are asked on the box's own time and count only when the same channel is empty beside the box. Every box lists what was asked and refused
([`ANNOTATIONS.md`](ANNOTATIONS.md), "What was asked"). W waveforms on c channels of a box are paid for as W x c looks.
The bands this mode keeps out of are a table of their own (`nacw/pipeline/limits.py`), read before an ask is planned, whatever a record or a verifier says: nothing in 225-400 and 1215-1400 MHz, nothing beyond quick mode's search for the 5G block in
3450-3550 MHz, and in 960-1215 MHz only DME pairs, the 1030 / 1090 MHz formats and UAT. An id that cannot reach verified by design (ExpressLRS) is not asked. State on the tree of 99 ids:
[`dev/reports/2026-12-28_thorough_on_integration.md`](dev/reports/2026-12-28_thorough_on_integration.md); as the default: [`dev/reports/2026-12-29_thorough_is_the_default.md`](dev/reports/2026-12-29_thorough_is_the_default.md).
**`--quick`** is what the command did before: the ladder's four tries a box, the emitter search, at most 600 tracks measured and 400 decoded, nothing said of what was asked. The large pinned tables of the tests, the benchmarks and the floors of the truth run are of quick mode.

**The floor of the gap noise does not depend on the order of work (phase 19M).** The noise that fills what no snippet covers has its floor fixed per frame on arrival, so another waveform's search cannot move it. Boxes parked at a best guess
go to the entry of that record when it verifies in their band later, as if it had come first (`scheduler._take_parked`, `live_emitters._emit_resolve`). That a label
still depended on what else the library holds where several waveforms share channels had another cause, the way of a box through the queues; phase 19N's rule removed most of it (above).

**What an entry's evidence must be (phase 19L).** A waveform without channels of its own (uplinks, narrow channels) counts for an entry only by what was found inside its boxes, as in file mode; a box that begins past a carrier's edge is
no piece of it, whatever the slack. **An NR carrier whose block does not stand out by itself** is searched for in the live loop as in file mode, by averaging the block over a second of stream (`nacw/pipeline/live_average.py`): on 3700-3980 and
2496-2690 MHz only, in stretches of 32 MHz and slices of at most eight raster positions, competing by the band no carrier explains yet, else before descriptions only, all positions paid for, verified and never confirmed. On ARGUS's
snippets it is done where a block was delivered whole for a quarter of the second. What a neighbour that reached over the new carrier had been given is given to it, labels already written included.

## 4. Phases

| Phase | Content | Proof | State |
|---|---|---|---|
| 0. Own repository | Split with history; package skeleton and contracts; legacy code moved into the stage layout, one file per waveform; pytest suite pinned to the November numbers; data-root fix | every baseline reproduced bit for bit | done |
| 1. GPU core | Backend-neutral DSP primitives; batched channelizer; stage 1 measurement ported and batched; benchmark harness; confidence ladder switched on | same labels as phase 0 on all captures; 50x on stage 1 | done; stages 2 and 3 run on device arrays too (phases 8 and 13) |
| 2. Three real stages for what exists | The twelve decoders split into verifier + demodulator on the engines; integrity bits and payload state; LTE MIB, DMR slot type, UAT Reed-Solomon so they can confirm; library migrated to one record per file | round trips, negative sets, real captures (RDS, BLE, LTE, P25, DMR, FLEX decodes still found) | done |
| 3. Build-out | The US map, in priority order, engine by engine (section 5) | definition of done per waveform | 99 waveform ids have all three stages ([`WAVEFORM_STATUS.md`](WAVEFORM_STATUS.md)); proof on the air is owed for many of them (section 5) |
| 4. ARGUS in-graph | Bridge operator, tracker with emitter memory, time budget, output message, dashboard class markers | live on the X410 at 491.52 MSps without lowering the detector's packet rate | the live loop and the plug-in run on recordings and on snippets; the C++ operator is not compiled, and nothing has run live in the graph ([`ARGUS_BRIDGE.md`](ARGUS_BRIDGE.md)) |
| 5. Truth and scale | Truth-by-decode datasets, false-positive audits on long recordings, per-site evaluations (indoor, rooftop, coast) | precision measured against decoded truth, not band plausibility | an audit of false positives (phase 16F), the drone recordings of wave 3J, and the truth run: nine open data sets as standing test sets, scored against their own labels ([report](dev/reports/2026-12-28_truth_run_on_integration.md)); what it found wrong is being repaired |

## 5. Build order

Priority = how often a US sensor meets the waveform (across site types) x how much of it is open x how
much of its chain already exists. The Wave column of [`US_WAVEFORM_MAP.md`](US_WAVEFORM_MAP.md) applies this
(one wave per id in [`catalog/priorities.yaml`](catalog/priorities.yaml): by rule, then reviewed by hand); the waves:

1. **What exists, made three-stage** (phase 2): ADS-B / Mode S, FM + RDS, BLE advertising, LTE downlink,
   POCSAG, FLEX, ERT, P25 phase 1, DMR, DECT, 802.15.4, UAT.
2. **Everywhere, every day**: Wi-Fi (802.11b beacons, OFDM L-SIG and MAC header, HT / VHT / HE / EHT
   recognition from the preamble), NR SSB and MIB, LTE MIB and SIB1, LTE / NR uplink structure, Bluetooth
   BR/EDR access code, BLE data channels and 2M / coded, ATSC 1.0 field sync and PSIP, HD Radio, NOAA
   weather radio and SAME.
3. **Outdoor and roadside**: AIS, ACARS, VDL Mode 2, Mode A/C, DME / TACAN, APRS, NXDN, P25 phase 2 and
   trunking control channels, analog FM with CTCSS / DCS, TPMS, LoRa, Z-Wave, Wi-SUN / smart-meter mesh,
   RFID readers, toll tags, C-V2X.
4. **Site specific**: marine DSC and voice, radars by PRI and pulse width (NEXRAD, ASR, ARSR, TDWR, marine
   S-band), VOR / ILS, AeroMACS, rail (EOT / HOT, ATCS), wireless microphones, ENG links,
   CBRS specifics, drone links and Remote ID, DJI DroneID.
5. **From the sky**: GPS and other GNSS by despreading acquisition, Iridium, Globalstar, Inmarsat, Orbcomm,
   Meteor LRPT, GOES HRIT, SDARS satellite carriers, Cospas-Sarsat beacons, direct-to-cell, the ISS and
   amateur satellites.
6. **Named, not decoded**: unintentional emitters (switching-supply combs, cable leakage, microwave ovens,
   RF lighting), jammers and boosters, proprietary links whose framing is unpublished (the research found no
   published sync word or integrity check for rail PTC 220 ITCR, WMTS, licence-free industrial FHSS radios or the
   SiriusXM terrestrial repeaters, so these are named here rather than decoded). A good name for these removes most of what is
   left as `signal`.

### Built, wave by wave

"On the air" names what a report states; "transmitter only" means its own test transmitter and the negative sets, no received signal. What each id can reach by design and what is pinned of it:
[`WAVEFORM_STATUS.md`](WAVEFORM_STATUS.md). Reports are in [`dev/reports/`](dev/reports/).

| When | Ids | On the air | Report |
|---|---|---|---|
| Wave 1 (12) | `mode_s_adsb_1090`, `uat_978`, `fm_broadcast`, `bluetooth_le`, `lte_downlink`, `pocsag`, `flex`, `itron_ert`, `p25_phase1`, `dmr`, `dect`, `ieee802154_oqpsk` | not seen by 2026-12-19: UAT, DECT, POCSAG, 802.15.4, ERT, ADS-B; the others in the report | `2026-12-19_phase2a_three_stages.md` |
| Wave 2 (19) | `wifi_ofdm_80211ag`, `wifi_80211b_dsss`, `wifi_ht_80211n`, `wifi_vht_80211ac`, `wifi_he_80211ax`, `wifi_eht_80211be`, `wifi_awdl_apple`, `wifi_direct_nan`, `bluetooth_classic`, `bluetooth_le_data`, `ble_beacons_trackers`, `nr_fr1_dl`, `nr_ul`, `lte_ul`, `lte_m`, `atsc_tv`, `hd_radio_fm`, `noaa_weather_radio`, `eas_same_afsk` | see the reports | `2026-12-19_wave2a_wifi.md` to `wave2d_bluetooth.md` |
| Waves 3A, 3B (3) | `lora_us915`, `nbiot`, `ism900_fhss_beacon_a` | all three | `2026-12-21_wave3a_on_air.md`, `2026-12-21_wave3b_ism900_hopper.md` |
| Wave 3C (4) | `nxdn`, `p25_phase2_tdma_outbound`, `zwave_908`, `wisun_sun_fsk_900` | transmitter only | `2026-12-24_wave3c_lmr_ism900.md` |
| Wave 3D (7) | `dme`; `air_band_voice`, `acars_vhf`, `vdl2_136975`, `ssr_mode_ac_reply_1090`, `ssr_interrogation_1030`, `uat_978_ground_uplink` | `dme`: aircraft interrogations in stored recordings; the others transmitter only | `2026-12-24_wave3d_aviation.md` |
| Wave 3E (7) | `p25_phase1_lsm`; `lmr_analog_nbfm`, `aprs_ax25_1200`, `mdc1200`, `ais`, `ysf_c4fm`, `dstar` | `p25_phase1_lsm`: every P25 carrier of 851-869 MHz in the stored recordings; the others transmitter only | `2026-12-25_wave3e_vhf_uhf.md` |
| Wave 3F (1) | `atsc3_tv` | two stations confirmed | `2026-12-25_wave3f_atsc3.md` |
| Wave 3G (2) | `landis_gyr_gridstream_900`, `uhf_rfid_gen2_reader_900` | Gridstream verified in two stored recordings, not confirmed; the reader transmitter only | `2026-12-25_wave3g_ism900.md` |
| Wave 3H (3) | `nordic_esb_2g4_gfsk`, `bluetooth_le_ext_adv`, `microwave_oven` | three ShockBurst links confirmed; extended advertising at 1 Msym/s (2 Msym/s and LE Coded transmitter only); the oven transmitter only | `2026-12-26_wave3h_ism2g4.md` |
| Wave 3J (13) | `dji_droneid_ocusync`, `wifi_ofdm_5mhz`, `drone_wifi_link`, `dji_ocusync_link`, `dji_ocusync_uplink`, `dji_lightbridge_link`, `dji_lightbridge_uplink`; `remote_id_astm_f3411`, `remote_id_wifi`, `wfb_broadcast_video`, `expresslrs_2g4`, `expresslrs_900`, `analog_video_fpv` | the first three confirmed and the next four verified (their coding is not public) in the labelled recordings of DroneDetect V2; the last six transmitter only | `2026-12-26_wave3j_uas_links.md` |
| Burst of 2026-12-27 (28): aviation, sea, sondes | `vor`, `ils_localizer`; `vhf_dsc_ch70`; `radiosonde_rs41`, `radiosonde_dfm`, `radiosonde_imet4`, `radiosonde_lms6` | the four sondes on public recordings; the others transmitter only | `2026-12-27_burst-vor-ils.md`, `-dsc-vhf`, `-radiosonde` |
| ... satellites | `gps_l1_ca`; `glonass_l1of`, `galileo_e1_os`; `iridium`; `meteor_m_lrpt`; `sirius_xm`, `sirius_xm_terrestrial` | GPS confirmed on two public recordings, none of our own; the repeaters of satellite radio verified in a stored recording, its satellites not seen; the others transmitter only | `-gps-l1`, `-gnss-more`, `-iridium`, `-meteor-lrpt`, `-sdars` |
| ... land mobile, amateur, microphones | `motorola_type2_control`, `edacs_control`; `packet_9600_g3ruh`; `wireless_mic_uhf`, `iem_ifb_fm_stereo`; squelch tones and codes inside `lmr_analog_nbfm` | 9600 bit/s packets confirmed on a public recording; the others transmitter only | `-trunking`, `-ax25-9600`, `-wireless-mic`, `-ctcss-dcs` |
| ... unlicensed below 1 GHz | `neptune_r900`, `itron_idm`; `zwave_lr_912`; `wifi_halow_80211ah`; `sensor_telemetry_433` | R900 confirmed on five public recordings, HaLow on one; the others transmitter only | `-r900`, `-zwave-lr`, `-halow`, `-ism433` |
| ... 4.9 to 5.9 GHz | `cv2x_pc5`; `dsrc_80211p`, `public_safety_4940`; `lte_laa_b46` | transmitter only | `-cv2x`, `-dsrc`, `-lte-laa` |

**The packages of 2026-12-28** add no id; they join and repair what the burst built:

| Package | What it did | Report |
|---|---|---|
| Integration | wave 3J and the 19 branches of the burst merged on wave 3H; pins joined | `2026-12-28_integration.md` |
| Fixes | equal copies of a frame count once; a late live loop reads the signal it was due on; the repairs of an evidence audit: ExpressLRS stops at a best guess, a plain-sum sensor format at verified | `2026-12-28_fixes_on_integration.md` |
| Receiver's products | a clipped or mixed copy of a strong message is no second emitter | `2026-12-28_receiver_products.md` |
| Bounds on dependent samples | ten verifiers no longer count a signal that comes back as independent evidence | `2026-12-28_bounds_on_dependent_samples.md` |
| Live loop on 99 ids | an id that is not on the air takes nothing from the others (it is searched beside the boxes, in a queue of its own); work done late is done as of the frame it was due at; which ids a box waits for is a stated table | `2026-12-28_live_loop_many_ids.md` |
| Review on the device | the first device runs of all of the above: five device-only faults repaired (one of them a false name), an FM repair, pins of the synthetic set and the recorded captures made again from runs | the reviewer's section of `2026-12-28_integration.md` |

### Owed

From the "owed" and "not done" sections of the reports; the report has the detail and the commands.

- **Device runs.** The device results of this tree (fast suite, negative sets, synthetic set, recorded captures, live list, 27 stored looks) are in the reviewer's section of `2026-12-28_integration.md`. Still owed on the device: memory per
  call (`row_bytes_factor` is an estimate in most new ids), what the satellite-navigation searches cost per look, and the looks the single reports ask for.
- **Proof on the air** for every "transmitter only" above, and an own recording for the ids seen only in public ones (GPS, sondes, R900, HaLow, 9600 bit/s packets). Capture plans, receive only, are in the reports. Stored recordings at 200 and 491 MSps over
  137, 156, 403, 435, 470-608, 1575 and 1620 MHz have not been run with the new ids.
- **Live loop.** A product of the receiver can still open a second entry (the receiver's products are used in file mode only); channels of ISM-band messages (Gridstream, R900) are named only where a box lies on them; an id that the
  band's own search looks for still stands on the list its boxes wait for; a loop that stays behind for longer than the buffer holds searches other signal than one that keeps up; in an overloaded loop the bookkeeping (the gate, naming
  the boxes, choosing work) takes more time than the stages. Nothing was run on the air since 2026-12-26: the antenna is away.
- **Known defects and limits.** `hd_radio_fm` verifies on its own OFDM with another word on the reference subcarriers (expected failure in `tests/test_degenerate_words.py`); the printed bound of `lte_downlink` is too good for noise that repeats every 5 ms; pairs no
  measurement tells apart are `HARD_LIMITS` in `tests/test_negative_sets.py`; whether equal copies raise the figure of 38 older ids was not looked at.
- **Records.** `public_safety_4940` does not name `wifi_ofdm_5mhz` (that id does not search the 4.9 GHz centres); 935-940 MHz has no record, so no trunking control channel is looked for there; the satellite centres of `sirius_xm` differ from the sourced ones;
  the record of `sensor_telemetry_433` is still called `ISM_433MHz_remote`; at 900 MHz the guess `~ExpressLRS` beside a verified LoRa label is not said.
- **Not built within what is built**, by report: the 80 ksym/s mode of LRPT; Iridium uplinks and wideband carriers; SBAS messages; LDPC and 8 MHz of HaLow; 10 MHz LAA carriers on their raster; two-copy sensor formats; other sondes (iMet-54, M10 / M20);
  EDACS at 4800 bit/s; OcuSync downlinks other than 20 MHz; LE Coded connections; ANT.
- **Repaired after the truth run (2026-12-29)**: LTE that is on for 20 ms now and then is searched in the track's own bursts and labels them; Bluetooth BR/EDR no longer confirms on a header with bit errors; equal copies of a frame count once in four more 900 MHz ids; no LTE-LAA guess where the measured prefix is another format's; LoRa is asked off the LoRaWAN raster; a keyed signal on the tuned frequency is not called the receiver's leakage; a label says what was shown (`shown_as`: 802.11 on a 5 MHz channel reads as Wi-Fi, a verified 802.11ax signature keeps its name). The RFID reader "verified on meter bursts" was right: readers are on the air in those recordings. Reports: [`dev/reports/2026-12-29_truth_repairs_evidence.md`](dev/reports/2026-12-29_truth_repairs_evidence.md), [`dev/reports/2026-12-29_truth_repairs_guesses.md`](dev/reports/2026-12-29_truth_repairs_guesses.md).
- **Still open from the truth run**: best guesses a box takes from its track or its band (1,213 wrong `~WiFi_5GHz` on a composed scene); 802.11n, ac and ax at 2.4 GHz are not proposed by the look-up (whether the comb of `--thorough` finds them is still to be measured); Bluetooth LE data named `~Bluetooth_BR_EDR`; with a detector's boxes LoRa is found in 1 of 8 recordings of a field set where the true boxes give 8 of 8.
- **Not in this tree**: Orbcomm (`burst-orbcomm`).

## 6. How it is tested

- **Pinned baselines.** The November results are assertions: measurement 17 / 17 at 20 dB, decoders 46 / 48,
  comb pass 61 / 61, synthetic end to end 166 exact and 0 wrong of 189, and row-for-row equality on nine
  real stress captures.
- **Negative sets, per waveform.** Every verifier and demodulator is run against noise, against every other
  waveform's synthetic frames, and against real captures of bands where it cannot be. Any pass is a bug.
- **SNR curves.** Detection probability of each verifier and decode rate of each demodulator from -5 to
  30 dB, recorded, so "minimum SNR" in the tables is measured.
- **Golden vectors** from the standards and from independent implementations.
- **Truth by decode.** A confirmed decode is ground truth for stage 1 and stage 2 on the same emission:
  real captures score the earlier stages without hand labels.
- **The truth run (phase 22T).** `tools/truth_run.py` runs file mode over labelled recordings made by others (a composed 200 MHz scene, LTE, Wi-Fi, LoRa, a 900 MHz field set) and scores
  it: how often hard and soft labels are right, how many known waveforms are found, how many signals without an id stay unnamed, how the stated bounds and confidences hold, how the boxes
  fit. What each class should get is written down before the runs (`docs/dev/truth_expectations.md`, `tools/truth_expect.py`). To repeat it after a package: `tools/truth_run_all.sh <work
  folder>` (quick mode, what the floors are of; `--mode default` runs the command as it is, beside it), then `python -m tools.truth_run score --work <work> --out <out>` and `tables --out <out>`; figures with `tools/truth_figures.py`. The sets are instruments: nothing is tuned on them.
  Since 2026-12-28 it is a standing test: `tools/truth_score.py compare` holds a run against `tests/data/truth_floor.csv`, `tests/test_truth_sets.py` runs a small part (`-m data`), and DroneDetect V2, RFChallenge and WiSig are in it
  (`docs/dev/reports/2026-12-28_truth_run_on_integration.md`).
- **Both backends.** Each test runs on NumPy; GPU tests assert the same results on CuPy.
- **Benchmarks.** Samples per second per stage and per waveform on the GB10, as a regression gate.

## 7. Ideas beyond the request

Ranked by what they add.

1. **An emitter memory** (now the live operating model, section 3.6). Classify emitters once and remember them (frequency, identity, last seen). Most
   of the band-time is the same broadcast stations and cells; this frees the GPU for what is new, and
   turns the output into a list of emitters with a "new since yesterday" view.
2. **Identities checked against public records.** Decoded call signs, cell identities and network codes,
   aircraft addresses, vessel MMSIs, system ids can be looked up: FCC ULS and LMS (who is licensed on this
   frequency near this location), the FAA registry, MMSI country codes. With the sensor's position the
   license database becomes a site-specific prior: the stations that should be there.
3. **"Should not be here" as a result.** A verified waveform outside its allocation (a GPS jammer, LTE in
   the wrong block, an oscillating booster, a pirate FM station) is more interesting than a correct label.
   Report it as an anomaly instead of leaving it as `signal`.
4. **Unknowns that cluster.** Detections that match nothing are grouped by their descriptor vector. A
   cluster that keeps returning is a waveform the library lacks, with its parameters already measured.
5. **Feedback to the detector.** A decode knows the true extent of what it decoded (an LTE MIB states the
   carrier bandwidth, a BLE header the packet length). Corrected boxes are better training labels for the
   detector and for the ARGUS dataset.
6. **Tasking the snipper.** Let the classifier ask for a longer or wider cut of a track. Without it,
   anything that needs more than one frame of one emitter cannot confirm in live mode.
7. **Confirmed decodes as training labels.** Every confirmed emission is a free, certain label for the
   encoder work in PANOPTES: real signals, real channels, no hand annotation.
8. **Identify, do not intercept.** Keep what proves the waveform (the check passed, the message type, the
   network and station identifiers) and by default do not store message content or personal identifiers:
   pager text, device addresses and the like are redacted or hashed unless a flag says otherwise. US law
   limits the interception and disclosure of some of these contents (18 U.S.C. 2511, 47 U.S.C. 605);
   never attempt decryption. Worth settling before the pager and cellular decoders grow.
9. **Receiver artefacts as first-class entries.** Images from IQ imbalance (the same signal mirrored about
   the centre), ADC spurs, intermodulation of the two strongest emitters, and a terminated-input reference
   capture per radio and gain to map the spur comb.
10. **Pairs and groups.** Uplink and downlink at the band's duplex spacing, a packet and its ACK, the three
    BLE advertising channels, a hop set: evidence that no single detection holds.
11. **Below the noise.** Coherent integration across repeats (LTE and NR synchronisation signals over many
    frames, GPS codes over many periods) finds what the detector cannot draw a box around. A scheduled
    blind search of the bands table, independent of the detector.
12. **Both X410 channels.** With two antennas the phase difference separates two emitters on one frequency
    and gives a bearing per emitter.
13. **A datasheet per waveform**, generated from the record and the stage classes: parameters, sources,
    tests passed, measured minimum SNR, GPU cost. The map in [`US_WAVEFORM_MAP.md`](US_WAVEFORM_MAP.md) is the
    index of these.
14. **A SigMF extension** (`nacw`) with a schema, so labels, levels and decoded fields are readable by
    other tools. *Done for labels and levels in phase 20A: [`ANNOTATIONS.md`](ANNOTATIONS.md),
    `nacw check-annotations`; what a demodulator read still sits in `argus:decode` without a schema.*

## 8. Decisions taken, and ones that are yours

Confirmed by the owner (2026-12-19):

- The second stage is called signature verification.
- US only; Canada and Mexico are paused (section 10).
- Nothing is built below 20 MHz (2026-12-26): no test is possible there (section 10).
- The repository lives at `github.com/Trudes808/North-America-Common-Waveforms-LUT`.
- Bulk work (implementation, research, generated documents) goes to Opus or smaller models; Fable is kept
  for the reviews that matter.
- Build order: the 18 everyday waveforms (wave 2) first, later waves as time allows.
- An ambiguous look-up is labelled with its alternatives (`A or B`), and the later stages break the tie
  when one of them verifies or demodulates (section 0, evidence levels).
- Everything runs on fast GPU pathways (2026-12-21): stages 2 and 3 move off the CPU onto GPU arrays, batched per
  waveform, as stage 1 already is. The NumPy path stays as the exact reference; the GPU path is compared with it
  under a stated tolerance (labels, levels, counts and integrity bits equal apart from a named list of threshold
  flips; the false-alarm bound within about 0.1 in log10).
- Live operation labels channels, not packets: an emitter is detected, decoded once and remembered, and
  further work is spent only on a detection with a new parameter set in that band or on a newly tuned
  band, so a band ends up with a stack of classifications. Wide detections are split into sub-channels
  as a background option. A file mode that labels every detection comes later (section 3.6).

Taken (say so if you want them otherwise):

- Package name `nacw`; stage folders `stage1_lut`, `stage2_verify`, `stage3_demod`, plus `synth`.
- CuPy as the GPU backend, behind one backend module, with NumPy as the reference. PyTorch stays possible
  for learned components; the DSP does not depend on it.
- The sweep collector moved here with the manifest it is driven by; ARGUS-RFAI-Dataset keeps only the
  N320 stress-matrix scripts.
- Confirmation needs at least 24 integrity bits net of the search.
- In live mode a detection labelled from the ledger is written as an estimate that names its entry; only a
  detection that itself passed a demodulator is written at 1.0 (section 3.6).

Yours:

- A licence (ARGUS-RFAI-Dataset has none; Holohub is Apache-2.0).
- Idea 8, the default for storing decoded content. The fields and waveforms concerned are listed in
  `docs/dev/reports/2026-12-24_phase20a_annotation_output.md`.
- When to merge the removal of the classifier into ARGUS-RFAI-Dataset (`1340c5c` on
  `lut_classification_experiment_sage_dev`, local, not pushed).

## 9. Not planned

What is paused is in section 10. Decryption of anything. Decoding of user traffic on cellular or Wi-Fi beyond the broadcast and header
fields that identify the network. Anything above 7.2 GHz.

## 10. Paused, not planned

**Below 20 MHz** (the owner, 2026-12-26): no test is possible there even with the proper antenna, so nothing is built. The look-up records that exist (AM broadcast, shortwave, time signals) stay as they are;
rows of the waveform map below 20 MHz keep their wave numbers and are not worked on.

**Canada and Mexico.** Paused since 2026-12-19. What would differ, so the design leaves room for it: band plans (Mexico's 700 MHz APT
plan, the 2.5 GHz and 3.3 to 3.6 GHz bands, Canadian 3.5 / 3.8 GHz and 600 MHz blocks), legacy air
interfaces still on the air (GSM and UMTS), public-safety systems (TETRA and TETRAPOL in Mexico), channel
plans for broadcast, and the licence-exempt rules. The bands table is per region (`bands_us.yaml`); the
waveform records are shared. Whatever the researchers had already confirmed for the two countries is kept
in `docs/catalog/` under `ca` and `mx`.
