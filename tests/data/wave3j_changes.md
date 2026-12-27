# Pins changed by wave 3J

Every changed pin, by file. All made with the legacy engine on NumPy. **No label and no level of a row that was there changed.**

## Real captures

`real_regions_ladder.csv`, 296 rows of four of the nine captures; the other five are unchanged. **No label, level, confidence or stage-1 column changed**, and `real_boxes_summary.csv` holds for all nine. Two classes:

| capture | rows with more waveforms tried and not verified (`decode_attempts`) | rows with more coexisting waveforms at candidate (`coexist`) |
|---|---|---|
| `n320_ism2g4_2387-2487MHz_full_c2437M_r100M_g50_ch0` | 221 | 19 |
| `n320_ism2g4_2419-2431MHz_narrow_c2425M_r12p5M_g50_ch0` | 63 | 3 |
| `n320_wifi5g_5170-5190MHz_ch36_c5180M_r20M_g60_ch0` | 2 | 1 |
| `n320_ism900_900-930MHz_c915M_r30p72M_g60_ch1` | - | 1 |

Nothing that was tried before is missing: the waveforms of this wave take none of the ladder's tries (`extra_try`).

## Synthetic captures: 39 new

From thirteen test transmitters (`synth_more` of the records `drone_link_ofdm`, `wifi_2g4`, `wifi_5g`, `bluetooth_le`, `lora_us915`, `analog_video_fpv`, `expresslrs_2g4`). The set holds 288 captures; the 60 older `synth_more` captures come out of the same run bit for bit as before.

| capture | label | level | decoded |
|---|---|---|---|
| `synth_analog_video_fpv+analog_video_fpv_00_c5891.519M_r25M_snr17` | ~Analog_FM_video/PAL | verified | - |
| `synth_analog_video_fpv+analog_video_fpv_01_c2443.325M_r50M_snr23` | ~Analog_FM_video/NTSC | verified | - |
| `synth_analog_video_fpv+analog_video_fpv_02_c2476.504M_r31.25M_snr19` | ~Analog_FM_video/NTSC | verified | - |
| `synth_bluetooth_le+remote_id_astm_f3411_00_c2405.601M_r12.5M_snr23` | Bluetooth_LE/1M | confirmed | bluetooth_le |
| `synth_bluetooth_le+remote_id_astm_f3411_01_c2481.172M_r10M_snr16` | Bluetooth_LE/1M | confirmed | bluetooth_le |
| `synth_bluetooth_le+remote_id_astm_f3411_02_c2472.920M_r25M_snr24` | ~Bluetooth_LE | verified | - |
| `synth_drone_link_ofdm+dji_droneid_ocusync_00_c5761.266M_r50M_snr28` | Drone_control_video_OFDM/DJI_DroneID | confirmed | dji_droneid_ocusync |
| `synth_drone_link_ofdm+dji_droneid_ocusync_01_c2462.527M_r20M_snr11` | Drone_control_video_OFDM/DJI_DroneID | confirmed | dji_droneid_ocusync |
| `synth_drone_link_ofdm+dji_droneid_ocusync_02_c2443.000M_r61.44M_snr17` | Drone_control_video_OFDM/DJI_DroneID | confirmed | dji_droneid_ocusync |
| `synth_drone_link_ofdm+dji_lightbridge_link_00_c2447.538M_r12.5M_snr27` | signal | detected | - |
| `synth_drone_link_ofdm+dji_lightbridge_link_01_c2447.131M_r31.25M_snr17` | signal | detected | - |
| `synth_drone_link_ofdm+dji_lightbridge_link_02_c2475.503M_r31.25M_snr29` | signal | detected | - |
| `synth_drone_link_ofdm+dji_lightbridge_uplink_00_c5748.965M_r5M_snr24` | ~Drone_control_video_OFDM/DJI_Lightbridge_2_uplink | verified | - |
| `synth_drone_link_ofdm+dji_lightbridge_uplink_01_c2434.205M_r25M_snr21` | ~Drone_control_video_OFDM/DJI_Lightbridge_2_uplink | verified | - |
| `synth_drone_link_ofdm+dji_lightbridge_uplink_02_c2442.286M_r50M_snr26` | ~Drone_control_video_OFDM/DJI_Lightbridge_2_uplink | verified | - |
| `synth_drone_link_ofdm+dji_ocusync_link_00_c2443.781M_r61.44M_snr25` | ~Drone_control_video_OFDM/DJI_OcuSync_3_downlink | verified | - |
| `synth_drone_link_ofdm+dji_ocusync_link_01_c5724.409M_r61.44M_snr25` | ~Drone_control_video_OFDM/DJI_OcuSync_1_downlink | verified | - |
| `synth_drone_link_ofdm+dji_ocusync_link_02_c5835.816M_r31.25M_snr18` | ~Drone_control_video_OFDM/DJI_OcuSync_1_downlink | verified | - |
| `synth_drone_link_ofdm+dji_ocusync_uplink_00_c5837.719M_r31.25M_snr29` | ~Drone_control_video_OFDM/DJI_OcuSync_1_uplink | verified | - |
| `synth_drone_link_ofdm+dji_ocusync_uplink_01_c5822.812M_r50M_snr28` | ~Drone_control_video_OFDM/DJI_OcuSync_3_uplink | verified | - |
| `synth_drone_link_ofdm+dji_ocusync_uplink_02_c5807.887M_r5M_snr18` | ~Drone_control_video_OFDM/DJI_OcuSync_3_uplink | verified | - |
| `synth_drone_link_ofdm+wifi_ofdm_5mhz_00_c2437.928M_r12.5M_snr21` | Drone_control_video_OFDM/DJI_5MHz | confirmed | wifi_ofdm_5mhz |
| `synth_drone_link_ofdm+wifi_ofdm_5mhz_01_c2411.229M_r10M_snr18` | Drone_control_video_OFDM/5MHz | confirmed | wifi_ofdm_5mhz |
| `synth_drone_link_ofdm+wifi_ofdm_5mhz_02_c2444.568M_r50M_snr20` | Drone_control_video_OFDM/5MHz | confirmed | wifi_ofdm_5mhz |
| `synth_expresslrs_2g4+expresslrs_2g4_00_c2442.572M_r20M_snr23` | ~ExpressLRS_2.4GHz/ExpressLRS_50Hz | verified | - |
| `synth_expresslrs_2g4+expresslrs_2g4_01_c2411.636M_r10M_snr16` | ~ExpressLRS_2.4GHz/ExpressLRS_333Hz | verified | - |
| `synth_expresslrs_2g4+expresslrs_2g4_02_c2435.492M_r50M_snr29` | ~ExpressLRS_2.4GHz/ExpressLRS_100Hz | verified | - |
| `synth_lora_us915+expresslrs_900_00_c915.257M_r25M_snr24` | ~LoRa_US915 | candidate | - |
| `synth_lora_us915+expresslrs_900_01_c929.839M_r10M_snr29` | ~LoRa_US915 | candidate | - |
| `synth_lora_us915+expresslrs_900_02_c924.577M_r10M_snr26` | ~LoRa_US915 | verified | - |
| `synth_wifi_2g4+drone_wifi_link_00_c2455.242M_r40M_snr27` | WiFi_2.4GHz/OFDM | confirmed | wifi_ofdm_80211ag |
| `synth_wifi_2g4+drone_wifi_link_01_c2466.800M_r61.44M_snr11` | WiFi_2.4GHz/OFDM | confirmed | wifi_ofdm_80211ag |
| `synth_wifi_2g4+drone_wifi_link_02_c2451.580M_r61.44M_snr23` | WiFi_2.4GHz/OFDM | confirmed | wifi_ofdm_80211ag |
| `synth_wifi_2g4+remote_id_wifi_00_c2453.880M_r61.44M_snr26` | WiFi_2.4GHz/OFDM | confirmed | wifi_ofdm_80211ag |
| `synth_wifi_2g4+remote_id_wifi_01_c2420.672M_r40M_snr26` | WiFi_2.4GHz/OFDM | confirmed | wifi_ofdm_80211ag |
| `synth_wifi_2g4+remote_id_wifi_02_c2436.100M_r61.44M_snr23` | WiFi_2.4GHz/OFDM | confirmed | wifi_ofdm_80211ag |
| `synth_wifi_5g+wfb_broadcast_video_00_c5203.780M_r61.44M_snr18` | WiFi_5GHz/WFB-ng | confirmed | wfb_broadcast_video |
| `synth_wifi_5g+wfb_broadcast_video_01_c5216.100M_r61.44M_snr25` | WiFi_5GHz/WFB-ng | confirmed | wfb_broadcast_video |
| `synth_wifi_5g+wfb_broadcast_video_02_c5777.920M_r61.44M_snr22` | WiFi_5GHz/WFB-ng | confirmed | wfb_broadcast_video |

Three things to know: the Lightbridge downlink is verified in its captures, but its preambles fill less than a twentieth of the track, so the track keeps `signal` and only the emitter list and the boxes name it. `expresslrs_900` packets are LoRa and are named so; the ExpressLRS rate stands among the coexisting waveforms at most.
`remote_id_astm_f3411`, `remote_id_wifi` and `drone_wifi_link` never take the label of the Bluetooth or Wi-Fi they ride on.

## Synthetic captures that were there

Only what was tried changed (`decode_attempts`), or what is listed beside the label (`coexist`, at candidate):

| capture | columns |
|---|---|
| `synth_bluetooth_classic_00_c2486.446M_r25M_snr30` | decode_attempts |
| `synth_bluetooth_classic_01_c2468.188M_r50M_snr27` | decode_attempts |
| `synth_bluetooth_classic_02_c2470.392M_r12.5M_snr17` | decode_attempts |
| `synth_bluetooth_le_00_c2405.398M_r20M_snr15` | coexist |
| `synth_bluetooth_le_01_c2481.138M_r5M_snr23` | coexist |
| `synth_bluetooth_le_02_c2398.399M_r31.25M_snr18` | coexist |
| `synth_laa_5g_00_c5207.520M_r50M_snr30` | decode_attempts |
| `synth_laa_5g_01_c5247.560M_r61.44M_snr27` | decode_attempts |
| `synth_laa_5g_02_c5168.400M_r61.44M_snr12` | decode_attempts |
| `synth_lora_us915_01_c914.185M_r20M_snr26` | coexist |
| `synth_lora_us915_02_c922.823M_r10M_snr16` | coexist |
| `synth_microwave_oven_00_c2450.417M_r31.25M_snr19` | decode_attempts |
| `synth_microwave_oven_01_c2442.373M_r50M_snr22` | decode_attempts |
| `synth_microwave_oven_02_c2448.594M_r50M_snr15` | decode_attempts |
| `synth_wifi_2g4_00_c2425.240M_r61.44M_snr29` | decode_attempts |
| `synth_wifi_2g4_01_c2413.240M_r61.44M_snr13` | decode_attempts |
| `synth_wifi_2g4_02_c2439.578M_r40M_snr29` | decode_attempts |
| `synth_wifi_5g_00_c5810.460M_r61.44M_snr16` | decode_attempts |
| `synth_wifi_5g_01_c5215.020M_r61.44M_snr10` | decode_attempts |
| `synth_wifi_5g_02_c5665.620M_r61.44M_snr29` | decode_attempts |

`tests/test_images.py`: the live loop is played six times instead of twice in one case. An entry is called a receiver image once every waveform of its band was tried on it, and this wave added seven at 2.4 GHz.
