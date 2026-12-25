# Wave 3D: pinned rows that changed

Compared with the wave-3C head `b09b6d1`, regenerated with the legacy engine on NumPy for every capture whose span touches 118-137 or 960-1215 MHz (27 of the 204 and the pinned 1090 MHz recording); the others
cannot be reached by the new records and are held by the end-to-end tests. **No row lost a label or a level.** 15 synthetic captures are new. The box summary of the recordings (`real_boxes_summary.csv`), `wideband_looks/expected.csv`,
the pre-ladder baselines and the live replays did not move.

## `real_regions_ladder.csv`: `n320_adsb_dme_1078-1102MHz_c1090M_r24p576M_g60_ch1`

`dme_tacan` and `ssr_adsb_1090` name waveforms now that they did not name before, so they are tried. Labels, levels and boxes are as they were.

| column | before | after | tracks |
|---|---|---|---|
| `decode_attempts` | (empty) | dme:candidate | 43: 0, 10, 11, 15, 19, 20, 24, 27, 31, 36, 43, 45, 51, 53, 55, 58, 59, 60, 63, 182, 183, 187, 189, 191, 194, 202, 206, 207, 209, 213, 216, 218, 220, 225, 228, 234, 235, 236, 238, 241, 249, 256, 266 |
| `decode_attempts` | mode_s_adsb_1090:candidate | mode_s_adsb_1090:candidate;ssr_mode_ac_reply_1090:candidate | 7: 69, 117, 119, 126, 132, 140, 163 |
| `in_band` | (empty) | dme:verified | 8: 218, 225, 228, 234, 235, 236, 238, 241 |

`in_band` = the DME pulse pairs at 1096 MHz (report, section 3), found in the band of these tracks and outside their boxes: they are not labelled by them.

## `lut_synth_regions_ladder.csv`, `lut_synthetic_rows_ladder.csv`

### Rows of captures that were there

| capture | column | before | after |
|---|---|---|---|
| `synth_acars_vhf_00_c149.110M_r61.44M_snr24` | `decode_attempts` | (empty) | acars_vhf:candidate;air_band_voice:candidate |
| `synth_acars_vhf_01_c124.550M_r50M_snr21` | `decode_attempts` | (empty) | acars_vhf:candidate;air_band_voice:candidate |
| `synth_acars_vhf_02_c142.829M_r50M_snr24` | `decode_attempts` | (empty) | acars_vhf:candidate;air_band_voice:candidate |
| `synth_air_band_voice_00_c130.368M_r20M_snr30` | `decode_attempts` | (empty) | air_band_voice:candidate |
| `synth_air_band_voice_00_c130.368M_r20M_snr30` | `in_band` | (empty) | air_band_voice:verified |
| `synth_air_band_voice_01_c137.109M_r20M_snr11` | `decode_attempts` | (empty) | air_band_voice:candidate |
| `synth_air_band_voice_02_c134.123M_r20M_snr17` | `decode_attempts` | (empty) | air_band_voice:candidate |
| `synth_dme_tacan_00_c1082.816M_r50M_snr23` | `estimate` | ~DME_TACAN | ~DME_TACAN/interrogator |
| `synth_dme_tacan_00_c1082.816M_r50M_snr23` | `variant` | (empty) | interrogator |
| `synth_dme_tacan_00_c1082.816M_r50M_snr23` | `confidence` | 0.95 | 0.99 |
| `synth_dme_tacan_00_c1082.816M_r50M_snr23` | `level` | candidate | verified |
| `synth_dme_tacan_00_c1082.816M_r50M_snr23` | `integrity_bits` | (empty) | 0.0 |
| `synth_dme_tacan_00_c1082.816M_r50M_snr23` | `payload` | not_attempted | none |
| `synth_dme_tacan_00_c1082.816M_r50M_snr23` | `encryption` | (empty) | none: the waveform carries no message |
| `synth_dme_tacan_00_c1082.816M_r50M_snr23` | `verified_by` | (empty) | dme: 2730 pairs 12.0 us apart (32 by chance), pulses 3.5 us, carrier +0 kHz from 1071 MHz, interrogator (X cha |
| `synth_dme_tacan_00_c1082.816M_r50M_snr23` | `decode_attempts` | (empty) | dme:verified |
| `synth_dme_tacan_00_c1082.816M_r50M_snr23` | `box_labels` | candidate:~DME_TACAN:2980 | candidate:~DME_TACAN/interrogator:2980 |
| `synth_dme_tacan_01_c1185.062M_r50M_snr18` | `estimate` | ~DME_TACAN | ~DME_TACAN/beacon |
| `synth_dme_tacan_01_c1185.062M_r50M_snr18` | `variant` | (empty) | beacon |
| `synth_dme_tacan_01_c1185.062M_r50M_snr18` | `confidence` | 0.95 | 0.99 |
| `synth_dme_tacan_01_c1185.062M_r50M_snr18` | `level` | candidate | verified |
| `synth_dme_tacan_01_c1185.062M_r50M_snr18` | `integrity_bits` | (empty) | 0.0 |
| `synth_dme_tacan_01_c1185.062M_r50M_snr18` | `payload` | not_attempted | none |
| `synth_dme_tacan_01_c1185.062M_r50M_snr18` | `encryption` | (empty) | none: the waveform carries no message |
| `synth_dme_tacan_01_c1185.062M_r50M_snr18` | `verified_by` | (empty) | dme: 1440 pairs 12.0 us apart (8.2 by chance), pulses 3.5 us, carrier +0 kHz from 1171 MHz, ground beacon (X c |
| `synth_dme_tacan_01_c1185.062M_r50M_snr18` | `decode_attempts` | (empty) | dme:verified |
| `synth_dme_tacan_01_c1185.062M_r50M_snr18` | `box_labels` | candidate:~DME_TACAN:1503 | candidate:~DME_TACAN/beacon:1503 |
| `synth_dme_tacan_02_c965.504M_r20M_snr13` | `estimate` | ~DME_TACAN | ~DME_TACAN/beacon |
| `synth_dme_tacan_02_c965.504M_r20M_snr13` | `variant` | (empty) | beacon |
| `synth_dme_tacan_02_c965.504M_r20M_snr13` | `confidence` | 0.95 | 0.99 |
| `synth_dme_tacan_02_c965.504M_r20M_snr13` | `level` | candidate | verified |
| `synth_dme_tacan_02_c965.504M_r20M_snr13` | `integrity_bits` | (empty) | 0.0 |
| `synth_dme_tacan_02_c965.504M_r20M_snr13` | `payload` | not_attempted | none |
| `synth_dme_tacan_02_c965.504M_r20M_snr13` | `encryption` | (empty) | none: the waveform carries no message |
| `synth_dme_tacan_02_c965.504M_r20M_snr13` | `verified_by` | (empty) | dme: 811 pairs 11.99 us apart (2.8 by chance), pulses 3.5 us, carrier -0 kHz from 964 MHz, ground beacon (X ch |
| `synth_dme_tacan_02_c965.504M_r20M_snr13` | `decode_attempts` | (empty) | dme:verified |
| `synth_dme_tacan_02_c965.504M_r20M_snr13` | `box_labels` | candidate:~DME_TACAN:837 | candidate:~DME_TACAN/beacon:837 |
| `synth_ssr_adsb_1090_00_c1091.464M_r24.576M_snr12` | `decode_attempts` | mode_s_adsb_1090:confirmed | mode_s_adsb_1090:confirmed;ssr_mode_ac_reply_1090:candidate |
| `synth_ssr_adsb_1090_01_c1082.584M_r24.576M_snr28` | `decode_attempts` | mode_s_adsb_1090:confirmed | mode_s_adsb_1090:confirmed;ssr_mode_ac_reply_1090:candidate |
| `synth_ssr_adsb_1090_02_c1095.112M_r24.576M_snr13` | `decode_attempts` | mode_s_adsb_1090:confirmed | mode_s_adsb_1090:confirmed;ssr_mode_ac_reply_1090:candidate |
| `synth_ssr_interrogation_1030_00_c1032.952M_r24.576M_snr20` | `confidence` | 0.95 | 0.99 |
| `synth_ssr_interrogation_1030_00_c1032.952M_r24.576M_snr20` | `level` | candidate | verified |
| `synth_ssr_interrogation_1030_00_c1032.952M_r24.576M_snr20` | `integrity_bits` | (empty) | 0.0 |
| `synth_ssr_interrogation_1030_00_c1032.952M_r24.576M_snr20` | `payload` | not_attempted | clear |
| `synth_ssr_interrogation_1030_00_c1032.952M_r24.576M_snr20` | `encryption` | (empty) | none in the civil formats |
| `synth_ssr_interrogation_1030_00_c1032.952M_r24.576M_snr20` | `verified_by` | (empty) | ssr_interrogation_1030: own regions: 110 of 396 interrogations found, log10 Pfa -154.4; whole band: 197 Mode A |
| `synth_ssr_interrogation_1030_00_c1032.952M_r24.576M_snr20` | `decode_attempts` | (empty) | ssr_interrogation_1030:verified |
| `synth_ssr_interrogation_1030_01_c1023.160M_r24.576M_snr19` | `confidence` | 0.95 | 0.99 |
| `synth_ssr_interrogation_1030_01_c1023.160M_r24.576M_snr19` | `level` | candidate | verified |
| `synth_ssr_interrogation_1030_01_c1023.160M_r24.576M_snr19` | `integrity_bits` | (empty) | 0.0 |
| `synth_ssr_interrogation_1030_01_c1023.160M_r24.576M_snr19` | `payload` | not_attempted | clear |
| `synth_ssr_interrogation_1030_01_c1023.160M_r24.576M_snr19` | `encryption` | (empty) | none in the civil formats |
| `synth_ssr_interrogation_1030_01_c1023.160M_r24.576M_snr19` | `verified_by` | (empty) | ssr_interrogation_1030: own regions: 83 of 354 interrogations found, log10 Pfa -110.5; whole band: 178 Mode A, |
| `synth_ssr_interrogation_1030_01_c1023.160M_r24.576M_snr19` | `decode_attempts` | (empty) | ssr_interrogation_1030:verified |
| `synth_ssr_interrogation_1030_02_c1037.632M_r24.576M_snr18` | `confidence` | 0.95 | 0.99 |
| `synth_ssr_interrogation_1030_02_c1037.632M_r24.576M_snr18` | `level` | candidate | verified |
| `synth_ssr_interrogation_1030_02_c1037.632M_r24.576M_snr18` | `integrity_bits` | (empty) | 0.0 |
| `synth_ssr_interrogation_1030_02_c1037.632M_r24.576M_snr18` | `payload` | not_attempted | clear |
| `synth_ssr_interrogation_1030_02_c1037.632M_r24.576M_snr18` | `encryption` | (empty) | none in the civil formats |
| `synth_ssr_interrogation_1030_02_c1037.632M_r24.576M_snr18` | `verified_by` | (empty) | ssr_interrogation_1030: own regions: 20 of 59 interrogations found, log10 Pfa -28.5; whole band: 27 Mode A, 32 |
| `synth_ssr_interrogation_1030_02_c1037.632M_r24.576M_snr18` | `decode_attempts` | (empty) | ssr_interrogation_1030:verified |
| `synth_uat_978_00_c979.338M_r10M_snr15` | `confidence` | 0.99 | 0.965 |
| `synth_uat_978_00_c979.338M_r10M_snr15` | `integrity_bits` | 0.0 | (empty) |
| `synth_uat_978_00_c979.338M_r10M_snr15` | `verified_by` | uat_978: 25 framed syncs (basic x9, long x11, uplink x5) of 25 UAT sync hits, bit rate 104 | uat_978_ground_uplink: boxes: 5 of 5 own-evidence boxes carry it (1.00 of their area), best verified: 1 own sy |
| `synth_uat_978_00_c979.338M_r10M_snr15` | `decode_attempts` | uat_978:verified | uat_978:verified;uat_978_ground_uplink:verified;dme:candidate |
| `synth_uat_978_00_c979.338M_r10M_snr15` | `boxes_verified` | 0 | 5 |
| `synth_uat_978_00_c979.338M_r10M_snr15` | `boxes_candidate` | 25 | 20 |
| `synth_uat_978_00_c979.338M_r10M_snr15` | `box_labels` | candidate:~UAT_ADS-B_978:25 | candidate:~UAT_ADS-B_978:20;verified:~UAT_ADS-B_978:5 |
| `synth_uat_978_00_c979.338M_r10M_snr15` | `label_source` | (empty) | boxes |
| `synth_uat_978_00_c979.338M_r10M_snr15` | `label_share` | (empty) | 5/5 boxes, 1.00 of the area |
| `synth_uat_978_01_c979.553M_r10M_snr22` | `confidence` | 0.99 | 0.965 |
| `synth_uat_978_01_c979.553M_r10M_snr22` | `integrity_bits` | 0.0 | (empty) |
| `synth_uat_978_01_c979.553M_r10M_snr22` | `verified_by` | uat_978: 30 framed syncs (adsb x1, basic x15, long x8, uplink x7) of 31 UAT sync hits, bit | uat_978_ground_uplink: boxes: 7 of 7 own-evidence boxes carry it (1.00 of their area), best verified: 1 own sy |
| `synth_uat_978_01_c979.553M_r10M_snr22` | `decode_attempts` | uat_978:verified | uat_978:verified;uat_978_ground_uplink:verified;dme:candidate |
| `synth_uat_978_01_c979.553M_r10M_snr22` | `boxes_verified` | 0 | 7 |
| `synth_uat_978_01_c979.553M_r10M_snr22` | `boxes_candidate` | 31 | 24 |
| `synth_uat_978_01_c979.553M_r10M_snr22` | `box_labels` | candidate:~UAT_ADS-B_978:31 | candidate:~UAT_ADS-B_978:24;verified:~UAT_ADS-B_978:7 |
| `synth_uat_978_01_c979.553M_r10M_snr22` | `label_source` | (empty) | boxes |
| `synth_uat_978_01_c979.553M_r10M_snr22` | `label_share` | (empty) | 7/7 boxes, 1.00 of the area |
| `synth_uat_978_02_c974.973M_r10M_snr12` | `confidence` | 0.99 | 0.965 |
| `synth_uat_978_02_c974.973M_r10M_snr12` | `integrity_bits` | 0.0 | (empty) |
| `synth_uat_978_02_c974.973M_r10M_snr12` | `verified_by` | uat_978: 37 framed syncs (basic x11, long x10, uplink x17) of 38 UAT sync hits, bit rate 1 | uat_978_ground_uplink: boxes: 17 of 17 own-evidence boxes carry it (1.00 of their area), best verified: 1 own  |
| `synth_uat_978_02_c974.973M_r10M_snr12` | `decode_attempts` | uat_978:verified | uat_978:verified;uat_978_ground_uplink:verified;dme:candidate |
| `synth_uat_978_02_c974.973M_r10M_snr12` | `boxes_verified` | 0 | 17 |
| `synth_uat_978_02_c974.973M_r10M_snr12` | `boxes_candidate` | 38 | 21 |
| `synth_uat_978_02_c974.973M_r10M_snr12` | `box_labels` | candidate:~UAT_ADS-B_978:38 | candidate:~UAT_ADS-B_978:21;verified:~UAT_ADS-B_978:17 |
| `synth_uat_978_02_c974.973M_r10M_snr12` | `label_source` | (empty) | boxes |
| `synth_uat_978_02_c974.973M_r10M_snr12` | `label_share` | (empty) | 17/17 boxes, 1.00 of the area |
| `synth_vdl2_136975_00_c136.392M_r1M_snr13` | `decode_attempts` | (empty) | vdl2_136975:candidate;air_band_voice:candidate |
| `synth_vdl2_136975_01_c136.809M_r1M_snr11` | `decode_attempts` | (empty) | vdl2_136975:candidate;air_band_voice:candidate |
| `synth_vdl2_136975_02_c137.135M_r1M_snr16` | `decode_attempts` | (empty) | vdl2_136975:candidate;air_band_voice:candidate |

Classes: DME (3) and 1030 MHz (3) go from candidate to verified. UAT (3): the uplinks among the frames verify each in its own box now, and the track takes its text and its confidence (0.99 -> 0.965) from the best of
these boxes instead of from the whole band. ACARS, VDL2 (3 each) and air-band voice (3): tried and rightly not verified: these older recipes send keyed noise without the protocols' frames, and "voice" without syllables (one
transmission has them and is listed in `in_band`). Mode S (3): one more waveform tried.

### New captures (`synth_more`)

The three `ssr_mode_ac_reply_1090` captures were made and pinned again after the review: their transmitter gave other samples in every process (`tests/test_synth_reproducible.py` holds it now). Labels, levels and tries below are the
same; what moved is `verified_by` (1,628, 1,482 and 1,805 pulses instead of 1,627, 1,481 and 1,807), the centroid in `evidence` and some `sdw_*` columns. No other row changed.

| capture | label | level | tried |
|---|---|---|---|
| `synth_acars_vhf+acars_vhf_00_c133.965M_r12.5M_snr10` | ACARS | confirmed | acars_vhf:confirmed |
| `synth_acars_vhf+acars_vhf_01_c134.148M_r20M_snr30` | ACARS | confirmed | acars_vhf:confirmed |
| `synth_acars_vhf+acars_vhf_02_c133.620M_r20M_snr25` | ACARS | confirmed | acars_vhf:confirmed |
| `synth_ssr_adsb_1090+ssr_mode_ac_reply_1090_00_c1092.856M_r24.576M_snr13` | ~ADS-B_Mode-S_1090/ModeAC | verified | mode_s_adsb_1090:candidate;ssr_mode_ac_reply_1090:verified |
| `synth_ssr_adsb_1090+ssr_mode_ac_reply_1090_01_c1082.104M_r24.576M_snr10` | ~ADS-B_Mode-S_1090 | verified | mode_s_adsb_1090:candidate;ssr_mode_ac_reply_1090:verified |
| `synth_ssr_adsb_1090+ssr_mode_ac_reply_1090_02_c1083.208M_r24.576M_snr26` | ~ADS-B_Mode-S_1090/ModeAC | verified | mode_s_adsb_1090:candidate;ssr_mode_ac_reply_1090:verified |
| `synth_ssr_interrogation_1030+ssr_interrogation_1030_00_c1036.936M_r24.576M_snr26` | SSR_interrogation_1030 | confirmed | ssr_interrogation_1030:confirmed |
| `synth_ssr_interrogation_1030+ssr_interrogation_1030_01_c1025.560M_r24.576M_snr20` | SSR_interrogation_1030 | confirmed | ssr_interrogation_1030:confirmed |
| `synth_ssr_interrogation_1030+ssr_interrogation_1030_02_c1032.088M_r24.576M_snr19` | SSR_interrogation_1030 | confirmed | ssr_interrogation_1030:confirmed |
| `synth_uat_978+uat_978_ground_uplink_00_c974.992M_r10M_snr26` | UAT_ADS-B_978/uplink | confirmed | uat_978:confirmed |
| `synth_uat_978+uat_978_ground_uplink_01_c976.691M_r10M_snr10` | UAT_ADS-B_978/uplink | confirmed | uat_978:confirmed |
| `synth_uat_978+uat_978_ground_uplink_02_c974.582M_r10M_snr21` | UAT_ADS-B_978/uplink | confirmed | uat_978:confirmed |
| `synth_vdl2_136975+vdl2_136975_00_c137.016M_r1M_snr23` | VDL_Mode2 | confirmed | vdl2_136975:confirmed |
| `synth_vdl2_136975+vdl2_136975_01_c137.048M_r1M_snr24` | VDL_Mode2 | confirmed | vdl2_136975:confirmed |
| `synth_vdl2_136975+vdl2_136975_02_c136.632M_r1M_snr12` | ~VDL_Mode2 | verified | vdl2_136975:verified;air_band_voice:candidate |
