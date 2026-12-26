# Pins changed by wave 3H

Every changed pin, by file. All made with the legacy engine on NumPy.

## Real captures

`real_regions_ladder.csv`, two captures:

| capture | rows | what changed |
|---|---|---|
| `n320_ism2g4_2419-2431MHz_narrow_c2425M_r12p5M_g50_ch0` | 29 of 381 | the lists of what was tried: `decode_attempts` names `nordic_esb_2g4_gfsk` (28 rows), `coexist` names `bluetooth_le_ext_adv` (3 rows). No label, level or box count |
| `n320_ism2g4_2387-2487MHz_full_c2437M_r100M_g50_ch0` | 148 of 269 | the same lists in all of them (also `microwave_oven`); `in_band` or `box_contains` names a confirmed `nordic_esb_2g4_gfsk` or `bluetooth_le_ext_adv` in 5; **one label**: track 47 at 2417 MHz, `~Bluetooth_LE` (candidate) -> `ISM_2.4GHz_GFSK_device/ESB` (confirmed); box counts in tracks 47, 20 and one more |

`real_boxes_summary.csv`, the 100 MSps capture: `ISM_2.4GHz_GFSK_device/ESB` confirmed 0 -> 28, best guess 0 -> 7; `Bluetooth_LE/ext adv 1M` confirmed 0 -> 1; best guesses `~Bluetooth_LE` 38 -> 4, `~Bluetooth_BR_EDR/EDR` 210 -> 209,
`~WiFi_2.4GHz/DSSS` 7 -> 6. No verified or confirmed count went down.

## Synthetic captures: 9 new

From the three test transmitters (`synth_more`). The set holds 258 captures; the 60 older `synth_more` captures come out of the same run byte for byte as before.

| capture | label | level | decoded |
|---|---|---|---|
| `synth_ism_2g4_proprietary_gfsk+nordic_esb_2g4_gfsk_00_c2421.062M_r20M_snr20` | ISM_2.4GHz_GFSK_device/ESB | confirmed | nordic_esb_2g4_gfsk |
| `synth_ism_2g4_proprietary_gfsk+nordic_esb_2g4_gfsk_01_c2461.199M_r20M_snr19` | ISM_2.4GHz_GFSK_device/ShockBurst | confirmed | nordic_esb_2g4_gfsk |
| `synth_ism_2g4_proprietary_gfsk+nordic_esb_2g4_gfsk_02_c2422.379M_r50M_snr26` | ISM_2.4GHz_GFSK_device/ESB | confirmed | nordic_esb_2g4_gfsk |
| `synth_bluetooth_le+bluetooth_le_ext_adv_00_c2454.453M_r50M_snr10` | Bluetooth_LE/ext adv Coded S=8 | confirmed | bluetooth_le_ext_adv |
| `synth_bluetooth_le+bluetooth_le_ext_adv_01_c2446.180M_r61.44M_snr24` | Bluetooth_LE/2M | confirmed | bluetooth_le_data |
| `synth_bluetooth_le+bluetooth_le_ext_adv_02_c2433.640M_r61.44M_snr18` | Bluetooth_LE/ext adv 2M | confirmed | bluetooth_le_ext_adv |
| `synth_microwave_oven+microwave_oven_00_c2444.518M_r12.5M_snr20` | signal | detected | - |
| `synth_microwave_oven+microwave_oven_01_c2459.418M_r31.25M_snr29` | ~Microwave_oven | verified | - |
| `synth_microwave_oven+microwave_oven_02_c2474.035M_r31.25M_snr17` | ~Microwave_oven | verified | - |

The oven's capture at 12.5 MSps cannot hold the 24 MHz its verifier looks at. The second extended-advertising capture is confirmed by `bluetooth_le_data` first, which counts many packets of one address; both ids find it.

## Synthetic captures that were there

| capture | change |
|---|---|
| `synth_microwave_oven_00`, `_01`, `_02` | `signal` -> `~Microwave_oven`, **verified**. They come from the library's own recipe (`kind: magnetron`), which is older than the verifier and by another hand |
| `synth_bluetooth_classic_00`, `_01`, `_02`, `synth_wifi_2g4_00`, `_02` | `decode_attempts` only |
| `synth_bluetooth_le_00`, `_01`, `_02` | `coexist` only |
