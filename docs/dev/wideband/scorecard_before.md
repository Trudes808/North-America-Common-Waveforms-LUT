## Always-on emitters: waveform x rate

Cell: emitters with a box / at best guess or better / verified or better / confirmed, of those expected [reached when the stages are handed the band: verified / confirmed].

| waveform | 50 MSps | 61.44 MSps | 100 MSps | 200 MSps | 491.52 MSps |
|---|---|---|---|---|---|
| atsc_tv | 5 / 4 / 4 / 0 of 5 [4 / 0] |  | 8 / 6 / 6 / 0 of 8 [7 / 0] |  | 7 / 0 / 0 / 0 of 7 [7 / 0] |
| fm_broadcast | 30 / 17 / 13 / 3 of 38 [28 / 7] |  |  |  | 14 / 0 / 0 / 0 of 14 [14 / 0] |
| hd_radio_fm | 10 / 6 / 4 / 1 of 10 [8 / 5] |  |  |  | 2 / 0 / 0 / 0 of 2 [2 / 0] |
| lte_downlink | 10 / 8 / 2 / 2 of 10 [10 / 7] | 6 / 6 / 1 / 1 of 6 [6 / 4] |  | 2 / 0 / 0 / 0 of 2 [2 / 0] | 16 / 0 / 0 / 0 of 16 [16 / 10] |
| nbiot | 2 / 0 / 0 / 0 of 2 [1 / 1] | 2 / 0 / 0 / 0 of 2 [2 / 2] |  |  | 4 / 0 / 0 / 0 of 4 [4 / 0] |
| nr_fr1_dl | 2 / 2 / 2 / 2 of 2 [2 / 2] | 2 / 2 / 1 / 1 of 2 [2 / 2] | 2 / 2 / 2 / 2 of 2 [2 / 2] | 6 / 4 / 2 / 2 of 6 [5 / 5] | 9 / 0 / 0 / 0 of 9 [8 / 7] |
| p25_phase1 | 9 / 2 / 2 / 2 of 9 [9 / 9] | 23 / 4 / 2 / 2 of 23 [23 / 23] |  |  | 9 / 0 / 0 / 0 of 9 [9 / 7] |

## Bursty services: boxes in the service's band

Cell: boxes labelled with one of its waveforms at guess / verified / confirmed, of the boxes in its band.

| service | band centre MHz | 61.44 | 100 | 200 | 491.52 |
|---|---|---|---|---|---|
| lte_ul, nr_ul | 707.5 |  |  |  | 0 / 0 / 0 of 46 |
| lte_ul, nr_ul | 836.5 | 670 / 45 / 0 of 1151 |  |  | 0 / 0 / 0 of 46 |
| ism900_fhss_beacon_a, lora_us915 | 915 |  |  |  | 0 / 0 / 0 of 46 |
| flex, pocsag | 930.5 |  |  |  | 0 / 0 / 0 of 46 |
| wifi_ofdm_80211ag, wifi_ht_80211n, wifi_vht_80211ac, wifi_he_80211ax, wifi_eht_80211be, wifi_80211b_dsss, wifi_direct_nan, wifi_awdl_apple | 2437 |  | 175 / 55 / 202 of 2978 | 206 / 15 / 135 of 2246 | 0 / 0 / 0 of 925 |
| bluetooth_le, bluetooth_le_data, bluetooth_classic, ble_beacons_trackers | 2441 |  | 1374 / 46 / 1304 of 3704 | 1468 / 26 / 667 of 2916 | 0 / 0 / 0 of 1168 |
| wifi_ofdm_80211ag, wifi_ht_80211n, wifi_vht_80211ac, wifi_he_80211ax, wifi_eht_80211be, wifi_80211b_dsss, wifi_direct_nan, wifi_awdl_apple | 5210 |  |  |  | 465 / 1 / 61 of 889 |
| wifi_ofdm_80211ag, wifi_ht_80211n, wifi_vht_80211ac, wifi_he_80211ax, wifi_eht_80211be, wifi_80211b_dsss, wifi_direct_nan, wifi_awdl_apple | 5540 |  |  | 216 / 3 / 62 of 471 |  |

## Look by look

| look | rate | s analysed | tracks | tracks unlabelled | parts | boxes: open / guess / verified / confirmed | emitters confirmed / verified / guess / open / nothing | labels not in the truth table (verified+ / guess) | run s |
|---|---|---|---|---|---|---|---|---|---|
| OTA/n320_cell1900_pcs_downlink_1929-1991MHz_c1960M_r61p44M_g55_ch0 | 61.44 | 1.00 | 9 | 8 | 0 | 40 / 0 / 0 / 532 | 1 / 0 / 3 / 1 / 0 | 0 / 0 | 8 |
| OTA/n320_cell2100_aws_downlink_2107-2157MHz_c2132M_r50M_g55_ch0 | 50 | 1.00 | 142 | 139 | 0 | 1469 / 16 / 0 / 1 | 0 / 0 / 2 / 3 / 0 | 0 / 0 | 18 |
| OTA/n320_cell850_downlink_850-900MHz_offcentre_c875M_r50M_g55_ch1 | 50 | 0.50 | 45 | 42 | 0 | 744 / 1 / 0 / 870 | 3 / 0 / 1 / 7 / 0 | 0 / 0 | 6 |
| OTA/n320_cell850_uplink_814-876MHz_wide_c845M_r61p44M_g45_ch1 | 61.44 | 0.50 | 175 | 166 | 0 | 2221 / 261 / 1 / 10 | 0 / 0 / 1 / 9 / 0 | 0 / 0 | 10 |
| OTA/n320_fm_broadcast_69-119MHz_wide_c94M_r50M_g40_ch1 | 50 | 0.50 | 137 | 128 | 0 | 1030 / 61 / 624 / 0 | 0 / 6 / 4 / 10 / 4 | 0 / 1 | 6 |
| OTA/n320_hdtv_uhf_480-580MHz_scan_c530M_r100M_g40_ch1 | 100 | 0.50 | 19 | 18 | 0 | 77 / 0 / 16 / 0 | 0 / 3 / 0 / 1 / 0 | 0 / 0 | 6 |
| OTA/n320_ism2g4_2350-2550MHz_wide_c2450M_r200M_g50_ch0 | 200 | 0.34 | 328 | 175 | 0 | 1082 / 1118 / 21 / 563 | 1 / 0 / 0 / 1 / 0 | 0 / 9 | 44 |
| OTA/n320_ism2g4_2387-2487MHz_full_c2437M_r100M_g50_ch0 | 100 | 0.50 | 269 | 120 | 0 | 269 / 726 / 74 / 900 | 0 / 0 / 0 / 0 / 0 | 0 / 0 | 32 |
| OTA/n320_ism2g4_2411-2473MHz_c2442M_r61p44M_g50_ch0 | 61.44 | 1.00 | 255 | 165 | 0 | 608 / 597 / 15 / 1180 | 0 / 0 / 0 / 0 / 0 | 0 / 1 | 37 |
| OTA/n320_wifi5g_5150-5250MHz_unii1_c5200M_r100M_g45_ch0 | 100 | 0.50 | 141 | 131 | 0 | 233 / 120 / 2 / 46 | 0 / 0 / 0 / 0 / 0 | 0 / 0 | 10 |
| OTA/n320_wifi5g_5400-5600MHz_unii2e_c5500M_r200M_g60_ch0 | 200 | 0.34 | 68 | 63 | 0 | 275 / 55 / 2 / 17 | 0 / 0 / 0 / 0 / 0 | 1 / 0 | 73 |
| OTA/n320_wifi5g_5744-5806MHz_unii3_c5775M_r62p5M_g60_ch0 | 62.5 | 1.00 | 118 | 115 | 0 | 313 / 11 / 0 / 11 | 0 / 0 / 0 / 0 / 0 | 0 / 0 | 212 |
| sweep/n320_atsc_tv_uhf_480-580MHz_c530M_r100M_g40_ch1 | 100 | 0.67 | 9 | 8 | 0 | 116 / 0 / 38 / 0 | 0 / 3 / 0 / 1 / 0 | 0 / 0 | 49 |
| sweep/n320_atsc_tv_vhf_high_170-220MHz_c195M_r50M_g40_ch1 (superseded) | 50 | 1.00 | 0 | 0 | 0 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 / 1 | 0 / 0 | 0 |
| sweep/n320_cbrs_3550_3525-3725MHz_c3625M_r200M_g60_ch0 | 200 | 0.34 | 51 | 48 | 0 | 768 / 40 / 0 / 0 | 0 / 0 / 1 / 0 / 0 | 0 / 1 | 236 |
| sweep/n320_cell_1900_dl_1929.28-1990.72MHz_c1960M_r61p44M_g40_ch0 (superseded) | 61.44 | 1.00 | 0 | 0 | 0 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 / 5 | 0 / 0 | 0 |
| sweep/n320_cell_2500_tdd_2495-2595MHz_c2545M_r100M_g60_ch0 (superseded) | 100 | 0.67 | 0 | 0 | 0 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 / 1 | 0 / 0 | 0 |
| sweep/n320_cell_2500_tdd_2590-2690MHz_c2640M_r100M_g60_ch0 (superseded) | 100 | 0.67 | 0 | 0 | 0 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 / 1 | 0 / 0 | 0 |
| sweep/n320_cell_850_dl_856.5-906.5MHz_c881p5M_r50M_g55_ch1 (superseded) | 50 | 1.00 | 0 | 0 | 0 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 / 2 | 0 / 0 | 0 |
| sweep/n320_cell_850_ul_wide_ul_dl_814.28-875.72MHz_c845M_r61p44M_g50_ch1 | 61.44 | 1.00 | 49 | 22 | 0 | 734 / 574 / 44 / 26 | 2 / 0 / 1 / 10 / 0 | 0 / 0 | 111 |
| sweep/n320_cell_aws_dl_2107-2157MHz_c2132M_r50M_g55_ch0 (superseded) | 50 | 1.00 | 0 | 0 | 0 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 / 5 | 0 / 0 | 0 |
| sweep/n320_cell_cband_tdd_3400-3600MHz_c3500M_r200M_g60_ch0 | 200 | 0.34 | 61 | 61 | 0 | 625 / 0 / 0 / 0 | 0 / 0 / 0 / 0 / 0 | 0 / 0 | 233 |
| sweep/n320_cell_cband_tdd_3700-3900MHz_c3800M_r200M_g60_ch0 | 200 | 0.34 | 6 | 3 | 0 | 4 / 5 / 0 / 244 | 1 / 0 / 1 / 0 / 0 | 0 / 2 | 118 |
| sweep/n320_cell_cband_tdd_3800-4000MHz_c3900M_r200M_g60_ch0 | 200 | 0.34 | 2 | 2 | 0 | 267 / 0 / 0 / 0 | 0 / 0 / 0 / 1 / 0 | 0 / 0 | 40 |
| sweep/n320_fm_broadcast_73-123MHz_c98M_r50M_g40_ch1 | 50 | 1.00 | 27 | 18 | 0 | 327 / 5 / 246 / 63 | 4 / 7 / 2 / 7 / 4 | 0 / 0 | 84 |
| sweep/n320_wifi_2g4_2387-2487MHz_c2437M_r100M_g50_ch0 | 100 | 0.67 | 118 | 38 | 0 | 372 / 823 / 27 / 606 | 0 / 0 / 0 / 0 / 0 | 0 / 0 | 884 |
| sweep/n320_wifi_2g4_oddrate_2411.28-2472.72MHz_c2442M_r61p44M_g35_ch0 | 61.44 | 1.00 | 85 | 37 | 0 | 257 / 368 / 23 / 352 | 0 / 0 / 0 / 0 / 0 | 0 / 0 | 756 |
| sweep/n320_wifi_2g4_wide_2350-2550MHz_c2450M_r200M_g50_ch0 | 200 | 0.34 | 157 | 83 | 0 | 998 / 926 / 20 / 247 | 0 / 0 / 0 / 2 / 0 | 0 / 8 | 825 |
| sweep/n320_wifi_5g_5150-5250MHz_c5200M_r100M_g60_ch0 | 100 | 0.67 | 31 | 28 | 0 | 109 / 2 / 0 / 6 | 0 / 0 / 0 / 0 / 0 | 0 / 0 | 178 |
| sweep/n320_wifi_5g_unii2e_5400-5600MHz_c5500M_r200M_g55_ch0 | 200 | 0.34 | 22 | 17 | 0 | 140 / 163 / 1 / 48 | 0 / 0 / 0 / 0 / 0 | 0 / 0 | 143 |
| sweep/n320_wifi_5g_unii3_5743.75-5806.25MHz_c5775M_r62p5M_g60_ch0 | 62.5 | 1.00 | 16 | 12 | 0 | 112 / 60 / 0 / 45 | 0 / 0 / 0 / 0 / 0 | 0 / 0 | 130 |
| sweep_b/n320_atsc3_tv_505-555MHz_c530M_r50M_g50_ch1 | 50 | 1.00 | 18 | 17 | 0 | 110 / 0 / 31 / 0 | 0 / 3 / 0 / 1 / 0 | 0 / 0 | 207 |
| sweep_b/n320_atsc_tv_vhf_high_170-220MHz_c195M_r50M_g40_ch1 | 50 | 1.00 | 1 | 0 | 0 | 0 / 0 / 56 / 0 | 0 / 1 / 0 / 0 / 0 | 0 / 0 | 136 |
| sweep_b/n320_cell_1900_dl_1929.28-1990.72MHz_c1960M_r61p44M_g40_ch0 | 61.44 | 1.00 | 4 | 2 | 0 | 4 / 0 / 92 / 39 | 1 / 0 / 3 / 1 / 0 | 0 / 0 | 119 |
| sweep_b/n320_cell_2500_tdd_2495-2595MHz_c2545M_r100M_g60_ch0 | 100 | 0.67 | 1 | 0 | 0 | 0 / 0 / 0 / 57 | 1 / 0 / 0 / 0 / 0 | 0 / 0 | 80 |
| sweep_b/n320_cell_2500_tdd_2590-2690MHz_c2640M_r100M_g60_ch0 | 100 | 0.67 | 1 | 0 | 0 | 0 / 0 / 0 / 46 | 1 / 0 / 0 / 0 / 0 | 0 / 0 | 92 |
| sweep_b/n320_cell_850_dl_856.5-906.5MHz_c881p5M_r50M_g55_ch1 | 50 | 1.00 | 34 | 24 | 0 | 640 / 183 / 0 / 42 | 1 / 0 / 1 / 0 / 0 | 0 / 9 | 125 |
| sweep_b/n320_cell_aws_dl_2107-2157MHz_c2132M_r50M_g55_ch0 | 50 | 1.00 | 40 | 34 | 0 | 123 / 35 / 0 / 17 | 2 / 0 / 2 / 1 / 0 | 0 / 0 | 316 |
| sweep_b/n320_tdwr_5600_5600-5650MHz_c5625M_r50M_g60_ch0 | 50 | 1.00 | 3 | 2 | 0 | 8 / 0 / 0 / 50 | 0 / 0 / 0 / 0 / 0 | 1 / 0 | 57 |
| x410/x410_atsc_tv_uhf_354.24-845.76MHz_c600M_r491p52M_g40_ch0 | 491.52 | 0.14 | 1 | 1 | 0 | 230 / 0 / 0 / 0 | 0 / 0 / 0 / 12 / 0 | 0 / 0 | 78 |
| x410/x410_atsc_tv_vhf_high_4.24-495.76MHz_c250M_r491p52M_g40_ch0 | 491.52 | 0.14 | 1 | 1 | 0 | 46 / 0 / 0 / 0 | 0 / 0 / 0 / 17 / 0 | 0 / 0 | 54 |
| x410/x410_cbrs_3550_3404.24-3895.76MHz_c3650M_r491p52M_g50_ch0 | 491.52 | 0.14 | 25 | 25 | 0 | 2089 / 0 / 0 / 0 | 0 / 0 / 0 / 2 / 0 | 0 / 0 | 195 |
| x410/x410_cell_1900_dl_1704.24-2195.76MHz_c1950M_r491p52M_g50_ch0 | 491.52 | 0.14 | 23 | 22 | 0 | 2274 / 404 / 0 / 0 | 0 / 0 / 0 / 10 / 0 | 0 / 1 | 160 |
| x410/x410_cell_2500_tdd_2404.24-2895.76MHz_c2650M_r491p52M_g50_ch0 | 491.52 | 0.14 | 8 | 8 | 0 | 2370 / 0 / 0 / 0 | 0 / 0 / 0 / 2 / 0 | 0 / 0 | 60 |
| x410/x410_cell_700_dl_654.24-1145.76MHz_c900M_r491p52M_g40_ch0 | 491.52 | 0.14 | 1 | 1 | 0 | 60 / 0 / 0 / 0 | 0 / 0 / 0 / 15 / 0 | 0 / 0 | 65 |
| x410/x410_cell_aws_ul_1254.24-1745.76MHz_c1500M_r491p52M_g50_ch0 | 491.52 | 0.14 | 38 | 38 | 0 | 5671 / 0 / 0 / 0 | 0 / 0 / 0 / 0 / 0 | 0 / 0 | 105 |
| x410/x410_dme_tacan_954.24-1445.76MHz_c1200M_r491p52M_g50_ch0 | 491.52 | 0.14 | 7 | 7 | 0 | 1072 / 0 / 0 / 0 | 0 / 0 / 0 / 0 / 0 | 0 / 0 | 69 |
| x410/x410_wifi_2g4_2204.24-2695.76MHz_c2450M_r491p52M_g50_ch0 | 491.52 | 0.14 | 11 | 11 | 0 | 2164 / 0 / 0 / 0 | 0 / 0 / 0 / 3 / 0 | 0 / 0 | 80 |
| x410/x410_wifi_5g_5054.24-5545.76MHz_c5300M_r491p52M_g50_ch0 | 491.52 | 0.14 | 35 | 29 | 0 | 1583 / 578 / 1 / 63 | 0 / 0 / 0 / 0 / 0 | 2 / 0 | 107 |
