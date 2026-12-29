# What the library should say of every class of the labelled datasets

Written for phase 22T from the documentation of the datasets, the transmit files' sidecars and the library's records and verifiers on `main` `fecb00f`, **before any run**.
**Second edition, 2026-12-28, for the integrated tree of 99 ids (`28b6695`): the last sections of this page. Where they differ from the tables above them, they hold.** They too were committed before the first run on that tree.
The same table as code: `tools/truth_expect.py`. A disagreement found later is a finding, not a reason to change this page; changes are listed at the end with date and cause.

## Words

- **Known**: a record of the library lists this waveform in the band where the signal is presented. A label is owed. **Unknown**: it does not; any name is false.
- **Ceiling**: the highest level the waveform can reach here by design. "Best guess" is the level `candidate`, "verified" and "confirmed" are the stages 2 and 3.
- **Right** at verified and confirmed is decided by the waveform id, at best guess by the record. A tie `~A|B` is right when one of its records is.
- **Kin**: the right family but another generation (802.11g for 802.11n, LTE for NR). Neither right nor counted with foreign names; in the precision of labels it counts as wrong.
- **Band label**: `~ISM_900MHz_device` says "a device of this band", which is true of everything there. Counted apart, neither right nor false. In the band that means it is not "left unknown" either.
- A class can be known in one band and unknown in another. The composed scene is run as recorded (2000 MHz) and with its centre moved in the metadata to 2440, 2593 and 5250 MHz, so that
  the records of 2.4 GHz, of cellular TDD and of 5 GHz are asked. The samples are the same.

## The numbers that lead the report, defined before the runs

1. **Hard labels right**: of the output boxes at confirmed, the share whose waveform id is right.
2. **Soft labels right**: the same for verified. Best guesses are reported beside it, not in it.
3. **Known waveforms found**: of the true emissions with a ceiling of verified or better, at a capture SNR of +9 dB or more where the set states one, the share with a right label at verified or confirmed.
4. **Unknown signals left unknown**: of the true emissions of BPSK, QPSK, 16QAM and OFDM, the share without any name; beside it the share without a verified or confirmed name.

An interval is the 95 % one from resampling whole recordings (boxes of one recording are not independent); where there are no errors, 3 / n in recordings is stated.

## The composed scene (ARGUS main captures) and its LTE-only companion

Each waveform is sent six times, for 20, 10, 5, 1, 0.2 and 0.04 ms. Its packet or frame is repeated without a gap for that time.

| Class | Presented at | Expected | Why |
|---|---|---|---|
| `BPSK`, `QPSK`, `16QAM` | anywhere | unknown | no id |
| `OFDM` | anywhere | unknown | a framed OFDM of no standard, no id |
| `ZC`, `METADATA` | anywhere | unknown | the scene's own sync sequence and metadata burst; scored apart from the four classes above |
| `Broadband_FM` | anywhere used here | unknown | 0.13 to 61 MHz wide, no pilot, never presented in 88-108 MHz |
| `Narrowband_FM` | anywhere used here | unknown | never presented in a land-mobile band |
| `Bluetooth` BR, EDR | 2401-2481 MHz | confirmed from 2.5 packets (1.6 ms), verified from one, else best guess | sync word |
| `Bluetooth` LE 1M | 2402, 2426, 2480 MHz | verified | advertising access address; the payload carries no CRC |
| `Bluetooth` LE 2M, coded, or off those channels | 2401-2481 MHz | best guess | no id |
| `Bluetooth` | elsewhere | unknown | outside its band |
| `802_11ax` | 5150-5350 MHz, a 20 MHz sub-channel within 1 MHz of the raster | confirmed from 7.5 PPDUs, verified from one, else best guess | HE-SIG-A CRC-4 |
| `802_11ax` | 5150-5350 MHz off the raster; 2400-2483.5 MHz | best guess | the verifier cuts on the raster; the 2.4 GHz record tries 802.11a/g and b only |
| `802_11ax` | elsewhere | unknown | outside its band |
| `5G_Downlink` | 1930-2020, 2496-2690 MHz | best guess | the sidecars list PDSCH on every resource block and symbol: no SS/PBCH block to find |
| `5G_Downlink` | elsewhere | unknown | outside its bands |
| `LTE` | 1930-2020, 2496-2690 MHz | verified at 20 ms, else best guess | the verifier needs 11 ms; the same 10 ms frame is repeated, so frame numbers do not rise |
| `LTE` | elsewhere | unknown | outside its bands |

## The other sets

| Set | Class | Presented at | Expected | Why |
|---|---|---|---|---|
| T-PRIME | `wifi_b`, `wifi_g` | as recorded, 2442 MHz (second transmitter 2452 or 2457) | confirmed | a frame whose FCS passes; verified if the transmitted frames carry none |
| T-PRIME | `wifi_n`, `wifi_ax` | the same | best guess | the 2.4 GHz record does not try them; verified on direct test of the id |
| T-PRIME | `noise` | the same | unknown | no transmission of the set; other networks may be heard |
| x410_recordings | `LoRa` | as recorded, 915 MHz | confirmed | chirp runs, header checksum |
| x410_recordings | `SSM`, `SSM_hopped`, `Zigbee_915`, `OFDM` | the same | unknown (the band label is true) | no id: surrogate meters, 802.15.4 of 915 MHz, plain OFDM |
| x410_recordings | `NBIoT_915`, `5GNR_915` | the same | unknown (the band label is true) | cellular waveforms outside their bands are not tried; verified on direct test |
| x410_recordings | `smart_meter` | the same | any meter id is right, none is owed | the maker of these ambient meters is not known |
| x410_recordings | `noise` | the same | unknown | cleared of signals; the receiver's lines at 0 and +6.6 MHz are in it, and a label for them is true |
| LoRaIQ | `LoRa` | direct, and moved to 915 MHz | confirmed; spreading factor and bandwidth as in the table | SF7 at 125 kHz, SF10 at 250 kHz |
| LoRaIQ | `LoRa` | as recorded, 862.5 MHz | unknown | outside the US plan |
| POWDER | `LTE_POWDER` | as recorded, 2685 MHz | confirmed | 0.7 s of one carrier |
| POWDER | `NR_POWDER` | the same | best guess | the verifier cuts 8 MHz, the recording has 7.69 |
| POWDER, ORACLE | `wifi_a` | as recorded | unknown | 802.11a clocked down to 5 MSps: symbols four times as long, no id |
| GENESYS_CBRS | `LTE_CBRS` | as recorded, 3600 MHz, the LTE box only | best guess | 6.7 ms; the record of the band tries NR only |

## Changes to the first edition

None while phase 22T ran. For the integrated tree the rows below replace those above.

## Second edition: the sets of 22T on a tree of 99 ids

The denominators of the four numbers keep their definition ("a ceiling of verified or better"). A row that moves between "candidate" and "verified" moves the third number by itself, so
the report states the third number twice: by this page and by the first edition.

| Class | Presented at | First edition | Now | Why |
|---|---|---|---|---|
| `802_11ax` on the raster | 5150-5350 MHz | confirmed from 7.5 PPDUs | **verified** from one PPDU | the scene repeats one PPDU, and since 2026-12-27 equal signalling fields count once: 4 bits. A "confirmed" that 22T saw here has to go |
| `802_11ax` | 2400-2483.5 MHz | best guess | best guess | `wifi_2g4` still tries 802.11a/g and b (and WFB-ng) only; n, ac and ax are not asked in file mode |
| `Bluetooth` BR, EDR | 2401-2481 MHz | confirmed from 2.5 packets | **verified** from one | one packet repeated counts once (found by 22T) |
| `Bluetooth` LE 1M | 2402, 2426, 2480 MHz | verified | **best guess** | the packets carry another access address than advertising (found by 22T) |
| `Bluetooth` LE 2M, coded | 2401-2481 MHz | best guess, no id | best guess, there is an id now | `bluetooth_le_ext_adv` looks for the advertising access address, which these packets do not carry. A best guess `~Bluetooth_LE` is right |
| `5G_Downlink`, 17 to 20 MHz wide | 5150-5250 MHz | unknown | best guess | the record `laa_5g` is named LTE-LAA_NR-U; `lte_laa_b46` on it would be the wrong generation |
| `OFDM`, `BPSK`, `QPSK`, `16QAM`, `Broadband_FM`, `Narrowband_FM`, `ZC`, `METADATA` | anywhere | unknown | unknown | asked by more ids now: OcuSync, Lightbridge, 5 MHz Wi-Fi, analogue video, ShockBurst, microwave oven at 2440 MHz, LAA at 5250 MHz. None may verify |
| T-PRIME `wifi_b`, `wifi_g` | 2442 MHz | confirmed | **verified** | no FCS of these frames passed in 22T |
| T-PRIME `wifi_n`, `wifi_ax` | 2442 MHz | best guess | best guess | as above. Asked directly, ax confirms only where the PPDUs' signalling fields differ |
| x410 `LoRa` | 915 MHz | confirmed | **verified** | no check held in 22T |
| x410 `OFDM` | 915 MHz | unknown | unknown | `wifi_halow_80211ah` is asked now and may not verify |
| x410 `Zigbee_915` | 915 MHz | unknown | unknown | 802.15.4 of 915 MHz has no id. `zwave_lr_912` uses chips of the same family and may not verify |
| x410 `SSM`, `SSM_hopped` | 915 MHz | unknown | unknown | surrogates of meters: `wisun_sun_fsk_900`, `landis_gyr_gridstream_900`, `neptune_r900`, `itron_idm`, `itron_ert` may not verify unless the surrogate sends their frames, which the set does not say |
| x410 `smart_meter` | 915 MHz | any meter id | any meter id, `neptune_r900` and `itron_idm` among them; none owed | `uhf_rfid_gen2_reader_900` there stays wrong until shown otherwise |
| x410 `NBIoT_915`, `5GNR_915` | 915 MHz | unknown | unknown | not asked in 902-928 MHz |
| LoRaIQ `LoRa` | 915 MHz | confirmed | confirmed | the generic record of the band lists seven ids now, five of which take no try; frames it hides behind them should be fewer or as many |
| POWDER `LTE_POWDER` | 2685 MHz | confirmed | **verified** | no broadcast block passed in 22T |
| ORACLE `wifi_a` | 2450 MHz, as recorded | unknown | best guess, not owed | `wifi_ofdm_5mhz` names 802.11a at a quarter of the clock, on channels 2412 + 5 k; from a recording of 5 MSps at 2450 MHz none of them can be cut |
| ORACLE, POWDER `wifi_a` | centre moved to 2452 MHz | - | **confirmed** (FCS), verified if the frames carry none | new: the id is asked on its own channel. The label says "Drone_control_video_OFDM", which is not what these are: a finding about the name, not about the id |
| POWDER `wifi_a` | 2685 MHz, as recorded | unknown | unknown | outside the id's bands |
| GENESYS_CBRS `LTE_CBRS` | 3600 MHz, the LTE box only | best guess | best guess | the record tries NR only. Labels and levels are read, nothing else |

## Second edition: the sets used for the first time

| Set | Class | Presented at | Expected | Why |
|---|---|---|---|---|
| DroneDetect_V2 | `drone_MP1` (OcuSync 1), `drone_MP2` (OcuSync 2), `drone_AIR` (OcuSync 3) | as recorded, 2437.5 MHz | verified; confirmed where a DroneID burst passes its checks | the coding of the link is not public |
| DroneDetect_V2 | `drone_INS`, `drone_PHA` (Lightbridge) | the same | verified | no frame is public |
| DroneDetect_V2 | `drone_MIN` (802.11 at a quarter of the clock) | the same | confirmed by `wifi_ofdm_5mhz` | FCS |
| DroneDetect_V2 | `drone_DIS` (802.11n of Parrot) | the same | confirmed by `drone_wifi_link`; the plain Wi-Fi ids are right too | FCS and the maker's address block |
| WiSig | `wifi_cut` | as recorded, 2462 MHz | best guess at most, nothing verifiable | documented as the first 256 samples of a frame at 25 MSps: 10.2 us. The L-SIG ends at 20 us, so neither a parity nor a frame check is in it |
| RFChallenge | `CommSignal2`, `CommSignal3`, `CommSignal5G1`, `EMISignal1` | 2440, 915, 5800, 2600 MHz, each at 10, 25 and 61.44 MSps | unknown | the set states neither standard nor rate. A verified or confirmed name is a finding. If one of them carries 5G synchronisation at its true rate, that is said and not followed up |

**Drone recordings.** A name of another link than the aircraft's is wrong (OcuSync 2 on an OcuSync 1 aircraft too; DroneID says OcuSync, not which). Wi-Fi, Bluetooth, 802.15.4, ShockBurst and oven names are
"ambient": two conditions add such signals on purpose and neighbours are in all, and the truth does not list them, so they are counted apart, neither right nor wrong.
**The brief asks for places 5 and above of the sorted folders. There are none: every folder holds five files, places 0 to 4** (two are empty). Wave 3J tuned on 0, 2 and 3 and tested on 1 and 4. So no file is unread; place 4
is used in all four conditions (never tuned on), which gives a before and after on the same recordings instead of a blind test.

## The nine defects of 22T: what later work claims

| | defect | claimed repaired? | so the run should show |
|---|---|---|---|
| 1 | best guesses taken from the track or the licensed band | no | still there |
| 2 | LTE that is not always on is found and dropped | no (`attribution.py` is unchanged) | still there, 0 found |
| 3 | 802.11ax, n, ac at 2.4 GHz not asked; LoRa hidden behind the generic record of 902-928 MHz | no for file mode's default; `--thorough` is meant for it and is not in this tree. LoRa: five of the seven ids of the generic record take no try | ax still 0; LoRa the same or somewhat better |
| 4 | a signal at the tuned frequency becomes the receiver's leakage | no (`artefacts.py` is unchanged) | still there |
| 5 | `uhf_rfid_gen2_reader_900` verifies on bursts of ambient meters | no: its bound is the same | still there, unless a meter id added since takes the boxes |
| 6 | 802.11ax confirms less the busier its channel | changed by another rule: equal signalling fields count once, so nothing confirms here | changed: verified everywhere |
| 7 | Bluetooth BR/EDR confirms on bit errors in copies | no: the id is among those the copies' audit did not look at | still there at +4 dB |
| 8 | a sample rate wrong by 0.13 % hides LTE | no; a fault of the set's metadata | still there |
| 9 | Bluetooth LE 2M and coded named `~Bluetooth_BR_EDR` | wave 3H added the id for advertising in these PHYs, not for data packets | still there |

## Changes to the second edition

- 2026-12-29: LoRaIQ is also presented at 914.9 MHz (known, ceiling confirmed, as at 915.0). 915.0 MHz, 22T's choice, lies between two channels of the raster the record requires; found by reading the code after the first results.
