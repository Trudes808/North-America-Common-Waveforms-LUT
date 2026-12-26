# What the library should say of every class of the labelled datasets

Written for phase 22T from the documentation of the datasets, the transmit files' sidecars and the library's records and verifiers on `main` `fecb00f`, **before any run**.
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

## Changes

None.
