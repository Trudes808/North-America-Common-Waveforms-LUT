# Pins changed by wave 3G

Every changed pin, by file. All made with the legacy engine on NumPy. No label and no level of a row that was there changed.

## Real captures

`real_regions_ladder.csv`: 33 rows of `n320_ism900_900-930MHz_c915M_r30p72M_g60_ch1`, one class: the row lists two more waveforms as tried and not verified (`decode_attempts`; in tracks 35 and 48 also the text of `alternatives`). `real_boxes_summary.csv` and the wide-look pins: not touched.

## Synthetic captures: 6 new

From the two test transmitters (`synth_more` of the record `ism_900_generic`). The set holds 249 captures; the 54 older `synth_more` captures come out of the same run bit for bit as before.

| capture | label | level | decoded |
|---|---|---|---|
| `synth_ism_900_generic+landis_gyr_gridstream_900_00_c935.385M_r30.72M_snr12` | ISM_900MHz_device/Gridstream | confirmed | landis_gyr_gridstream_900 |
| `synth_ism_900_generic+landis_gyr_gridstream_900_01_c905.545M_r12.5M_snr23` | ISM_900MHz_device/Gridstream | confirmed | landis_gyr_gridstream_900 |
| `synth_ism_900_generic+landis_gyr_gridstream_900_02_c921.430M_r12.5M_snr23` | ISM_900MHz_device/Gridstream | confirmed | landis_gyr_gridstream_900 |
| `synth_ism_900_generic+uhf_rfid_gen2_reader_900_00_c921.366M_r30.72M_snr19` | ISM_900MHz_device/RFID_reader | confirmed | uhf_rfid_gen2_reader_900 |
| `synth_ism_900_generic+uhf_rfid_gen2_reader_900_01_c914.495M_r12.5M_snr11` | signal | detected | - |
| `synth_ism_900_generic+uhf_rfid_gen2_reader_900_02_c920.621M_r30.72M_snr28` | ISM_900MHz_device/RFID_reader | confirmed | uhf_rfid_gen2_reader_900 |

The Gen2 capture at 11 dB is below what the reader needs (15 to 17 dB) and stays open: stage 1 asks for bursts, and a reader's carrier is always on.

## Synthetic captures that were there

Only the lists of what the record offers (`decodable`) and what was tried (`decode_attempts`) changed:

| capture | columns |
|---|---|
| `synth_ism_900_generic+wisun_sun_fsk_900_00_c920.683M_r30.72M_snr27` | decodable |
| `synth_ism_900_generic+wisun_sun_fsk_900_01_c896.365M_r30.72M_snr14` | decodable |
| `synth_ism_900_generic+wisun_sun_fsk_900_02_c918.844M_r30.72M_snr24` | decodable |
| `synth_ism_900_generic_00_c909.000M_r30.72M_snr16` | decodable |
| `synth_ism_900_generic_01_c899.372M_r12.5M_snr23` | decodable |
| `synth_ism_900_generic_02_c916.932M_r12.5M_snr16` | decode_attempts, decodable |
| `synth_lora_us915_01_c914.185M_r20M_snr26` | decode_attempts |
| `synth_lora_us915_02_c922.823M_r10M_snr16` | decode_attempts |
| `synth_zwave_908+zwave_908_00_c922.989M_r31.25M_snr13` | decode_attempts |
| `synth_zwave_908_00_c925.619M_r50M_snr20` | decode_attempts |
| `synth_zwave_908_01_c919.357M_r31.25M_snr18` | decode_attempts |
| `synth_zwave_908_02_c911.545M_r10M_snr26` | decode_attempts |
