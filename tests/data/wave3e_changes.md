# Pins changed by wave 3E

Every changed pin, by file. No label, level or confidence of an existing row changed.

## Real captures

`real_regions_ladder.csv`, `real_boxes_summary.csv`: nothing changed.

`wideband_looks/expected.csv` (legacy engine on NumPy), look `pin_p25_phase1`: the nine P25 carriers of 851-869 MHz are named `p25_phase1_lsm` instead of `p25_phase1`; the one at 855.237 MHz goes from verified to
confirmed, the others keep their level (852.688 MHz stays open). `wideband_truth.csv` (24 rows) and `wideband_ceiling.csv` (80 rows): the waveform name of the P25 carriers of 851-869 MHz, nothing else; the bounds
and bits in the ceiling are still those the earlier stages gave.

## Synthetic captures: 21 new

From the test transmitters (`synth_more`), legacy engine on NumPy.

| capture | label | level | tried |
|---|---|---|---|
| `synth_ais+ais_00_c158.497M_r12.5M_snr14` | AIS | confirmed | ais:confirmed |
| `synth_ais+ais_01_c153.562M_r10M_snr25` | AIS | confirmed | ais:confirmed |
| `synth_ais+ais_02_c139.915M_r61.44M_snr25` | AIS | confirmed | p25_phase1:candidate;p25_phase1_lsm:candidate;dmr:candidate;nxdn:candidate;lmr_analog_nbfm:candidate;mdc1200:candidate;ais:confirmed |
| `synth_amateur_2m+aprs_ax25_1200_00_c144.971M_r5M_snr16` | Amateur_2m/APRS | confirmed | p25_phase1:candidate;dmr:candidate;aprs_ax25_1200:confirmed |
| `synth_amateur_2m+aprs_ax25_1200_01_c145.093M_r5M_snr11` | Amateur_2m/APRS | confirmed | p25_phase1:candidate;dmr:candidate;aprs_ax25_1200:confirmed |
| `synth_amateur_2m+aprs_ax25_1200_02_c145.435M_r5M_snr11` | Amateur_2m/APRS | confirmed | p25_phase1:candidate;dmr:candidate;aprs_ax25_1200:confirmed |
| `synth_amateur_2m+dstar_00_c148.146M_r5M_snr11` | Amateur_2m/D-STAR | confirmed | p25_phase1:candidate;dmr:candidate;aprs_ax25_1200:candidate;ysf_c4fm:candidate;dstar:confirmed |
| `synth_amateur_2m+dstar_01_c146.487M_r5M_snr18` | Amateur_2m/D-STAR | confirmed | p25_phase1:candidate;dmr:candidate;aprs_ax25_1200:candidate;ysf_c4fm:candidate;dstar:confirmed |
| `synth_amateur_2m+dstar_02_c146.566M_r5M_snr19` | Amateur_2m/D-STAR | confirmed | p25_phase1:candidate;dmr:candidate;aprs_ax25_1200:candidate;ysf_c4fm:candidate;dstar:confirmed |
| `synth_amateur_70cm+ysf_c4fm_00_c444.545M_r12.5M_snr20` | Amateur_70cm/System Fusion | confirmed | p25_phase1:candidate;dmr:candidate;ysf_c4fm:confirmed |
| `synth_amateur_70cm+ysf_c4fm_01_c451.685M_r12.5M_snr23` | Amateur_70cm/System Fusion | confirmed | p25_phase1:candidate;dmr:candidate;ysf_c4fm:confirmed |
| `synth_amateur_70cm+ysf_c4fm_02_c430.347M_r12.5M_snr28` | Amateur_70cm/System Fusion | confirmed | p25_phase1:candidate;dmr:candidate;ysf_c4fm:confirmed |
| `synth_lmr_800_trunked+p25_phase1_lsm_00_c861.148M_r25M_snr12` | LMR_800MHz_trunked/P25 phase 1 LSM | confirmed | p25_phase1:candidate;p25_phase1_lsm:confirmed |
| `synth_lmr_800_trunked+p25_phase1_lsm_01_c853.064M_r25M_snr28` | LMR_800MHz_trunked/P25 phase 1 LSM control channel | confirmed | p25_phase1:candidate;p25_phase1_lsm:confirmed |
| `synth_lmr_800_trunked+p25_phase1_lsm_02_c861.069M_r25M_snr21` | LMR_800MHz_trunked/P25 phase 1 LSM | confirmed | p25_phase1:candidate;p25_phase1_lsm:confirmed |
| `synth_lmr_vhf_high+lmr_analog_nbfm_00_c154.263M_r25M_snr23` | ~Narrowband_VHF_150-174/analog_FM | verified | p25_phase1:candidate;p25_phase1_lsm:candidate;dmr:candidate;nxdn:candidate;lmr_analog_nbfm:verified;mdc1200:candidate |
| `synth_lmr_vhf_high+lmr_analog_nbfm_01_c174.658M_r25M_snr18` | ~Narrowband_VHF_150-174/analog_FM | verified | p25_phase1:candidate;p25_phase1_lsm:candidate;dmr:candidate;nxdn:candidate;lmr_analog_nbfm:verified;mdc1200:candidate |
| `synth_lmr_vhf_high+lmr_analog_nbfm_02_c158.816M_r25M_snr12` | ~Narrowband_VHF_150-174 | candidate | p25_phase1:candidate;p25_phase1_lsm:candidate;dmr:candidate;nxdn:candidate;lmr_analog_nbfm:candidate;mdc1200:candidate |
| `synth_lmr_vhf_high+mdc1200_00_c164.761M_r25M_snr19` | Narrowband_VHF_150-174/MDC1200 | confirmed | p25_phase1:candidate;p25_phase1_lsm:candidate;dmr:candidate;nxdn:candidate;lmr_analog_nbfm:verified;mdc1200:confirmed |
| `synth_lmr_vhf_high+mdc1200_01_c155.150M_r25M_snr29` | Narrowband_VHF_150-174/MDC1200 | confirmed | p25_phase1:candidate;p25_phase1_lsm:candidate;dmr:candidate;nxdn:candidate;lmr_analog_nbfm:verified;mdc1200:confirmed |
| `synth_lmr_vhf_high+mdc1200_02_c162.195M_r25M_snr19` | Narrowband_VHF_150-174/MDC1200 | confirmed | p25_phase1:candidate;p25_phase1_lsm:candidate;dmr:candidate;nxdn:candidate;lmr_analog_nbfm:verified;mdc1200:confirmed |

## Synthetic captures: 41 existing rows

In `lut_synth_regions_ladder.csv`; `lut_synthetic_rows_ladder.csv` repeats the lists of what was tried and gains the ids in its `decodable` column. They list more attempts, and nothing else:

| capture, track | column | before | after |
|---|---|---|---|
| `synth_ais_00_c160.271M_r20M_snr22`, 0 | `decode_attempts` | p25_phase1:candidate;dmr:candidate;nxdn:candidate | ais:candidate;p25_phase1:candidate;p25_phase1_lsm:candidate;dmr:candidate;nxdn:candidate;lmr_analog_nbfm:candidate;mdc1200:candidate |
| `synth_ais_01_c166.916M_r20M_snr30`, 0 | `decode_attempts` | p25_phase1:candidate;dmr:candidate;nxdn:candidate | ais:candidate;p25_phase1:candidate;p25_phase1_lsm:candidate;dmr:candidate;nxdn:candidate;lmr_analog_nbfm:candidate;mdc1200:candidate |
| `synth_ais_02_c152.966M_r50M_snr17`, 0 | `decode_attempts` | (empty) | ais:candidate |
| `synth_amateur_2m_00_c147.010M_r5M_snr28`, 0 | `decode_attempts` | p25_phase1:candidate;dmr:candidate | p25_phase1:candidate;dmr:candidate;aprs_ax25_1200:candidate;ysf_c4fm:candidate;dstar:candidate |
| `synth_amateur_2m_01_c145.680M_r5M_snr13`, 0 | `decode_attempts` | p25_phase1:candidate;dmr:candidate | p25_phase1:candidate;dmr:candidate;aprs_ax25_1200:candidate;ysf_c4fm:candidate;dstar:candidate |
| `synth_amateur_2m_02_c146.263M_r5M_snr24`, 0 | `decode_attempts` | p25_phase1:candidate;dmr:candidate | p25_phase1:candidate;dmr:candidate;aprs_ax25_1200:candidate;ysf_c4fm:candidate;dstar:candidate |
| `synth_amateur_70cm_00_c422.434M_r12.5M_snr30`, 0 | `decode_attempts` | p25_phase1:candidate;dmr:candidate | p25_phase1:candidate;dmr:candidate;ysf_c4fm:candidate;dstar:candidate |
| `synth_amateur_70cm_01_c444.532M_r12.5M_snr16`, 0 | `decode_attempts` | p25_phase1:candidate;dmr:candidate | p25_phase1:candidate;dmr:candidate;ysf_c4fm:candidate;dstar:candidate |
| `synth_amateur_70cm_02_c425.551M_r12.5M_snr11`, 0 | `decode_attempts` | p25_phase1:candidate;dmr:candidate | p25_phase1:candidate;dmr:candidate;ysf_c4fm:candidate;dstar:candidate |
| `synth_frs_gmrs_00_c452.544M_r50M_snr22`, 0 | `decode_attempts` | p25_phase1:candidate;dmr:candidate;nxdn:candidate | lmr_analog_nbfm:candidate;mdc1200:candidate;p25_phase1:candidate;p25_phase1_lsm:candidate;dmr:candidate;nxdn:candidate |
| `synth_frs_gmrs_00_c452.544M_r50M_snr22`, 0 | `alternatives` | [{"entry":"frs_gmrs","label":"FRS_GMRS","confidence":0.95,"eligible":false,"verified":"deviation","contradictions":"","stage2":"no verifier"},{"entry":"lmr_uhf_450","label":"Narrowband_UHF_450-470","confidence":0.839,"eligible":true,"verified":"deviation","contradictions":"","stage2":"p25_phase1 not | [{"entry":"frs_gmrs","label":"FRS_GMRS","confidence":0.95,"eligible":false,"verified":"deviation","contradictions":"","stage2":"lmr_analog_nbfm not verified, mdc1200 not verified"},{"entry":"lmr_uhf_450","label":"Narrowband_UHF_450-470","confidence":0.839,"eligible":true,"verified":"deviation","cont |
| `synth_frs_gmrs_01_c459.673M_r50M_snr11`, 0 | `decode_attempts` | p25_phase1:candidate;dmr:candidate;nxdn:candidate | p25_phase1:candidate;p25_phase1_lsm:candidate;dmr:candidate;nxdn:candidate;lmr_analog_nbfm:candidate;mdc1200:candidate |
| `synth_frs_gmrs_02_c460.241M_r20M_snr22`, 0 | `decode_attempts` | p25_phase1:candidate;dmr:candidate;nxdn:candidate | lmr_analog_nbfm:candidate;mdc1200:candidate;p25_phase1:candidate;p25_phase1_lsm:candidate;dmr:candidate;nxdn:candidate |
| `synth_frs_gmrs_02_c460.241M_r20M_snr22`, 0 | `alternatives` | [{"entry":"frs_gmrs","label":"FRS_GMRS","confidence":0.95,"eligible":false,"verified":"deviation","contradictions":"","stage2":"no verifier"},{"entry":"lmr_uhf_450","label":"Narrowband_UHF_450-470","confidence":0.839,"eligible":true,"verified":"deviation","contradictions":"","stage2":"p25_phase1 not | [{"entry":"frs_gmrs","label":"FRS_GMRS","confidence":0.95,"eligible":false,"verified":"deviation","contradictions":"","stage2":"lmr_analog_nbfm not verified, mdc1200 not verified"},{"entry":"lmr_uhf_450","label":"Narrowband_UHF_450-470","confidence":0.839,"eligible":true,"verified":"deviation","cont |
| `synth_ism_433_00_c432.676M_r5M_snr13`, 0 | `decode_attempts` | p25_phase1:candidate;dmr:candidate | p25_phase1:candidate;dmr:candidate;ysf_c4fm:candidate;dstar:candidate |
| `synth_ism_433_01_c434.866M_r5M_snr29`, 0 | `decode_attempts` | p25_phase1:candidate;dmr:candidate | p25_phase1:candidate;dmr:candidate;ysf_c4fm:candidate;dstar:candidate |
| `synth_lmr_800_trunked+nxdn_00_c854.846M_r25M_snr20`, 0 | `decode_attempts` | p25_phase1:candidate;p25_phase2_tdma_outbound:candidate;dmr:candidate;nxdn:confirmed | p25_phase1:candidate;p25_phase1_lsm:candidate;p25_phase2_tdma_outbound:candidate;dmr:candidate;nxdn:confirmed |
| `synth_lmr_800_trunked+nxdn_00_c854.846M_r25M_snr20`, 0 | `coexist` | (empty) | [{"level":"candidate","waveform":"mdc1200"}] |
| `synth_lmr_800_trunked+nxdn_01_c860.056M_r25M_snr16`, 0 | `decode_attempts` | p25_phase1:candidate;p25_phase2_tdma_outbound:candidate;dmr:candidate;nxdn:confirmed | p25_phase1:candidate;p25_phase1_lsm:candidate;p25_phase2_tdma_outbound:candidate;dmr:candidate;nxdn:confirmed |
| `synth_lmr_800_trunked+nxdn_01_c860.056M_r25M_snr16`, 0 | `coexist` | (empty) | [{"level":"candidate","waveform":"mdc1200"}] |
| `synth_lmr_800_trunked+nxdn_02_c872.653M_r25M_snr16`, 0 | `decode_attempts` | p25_phase1:candidate;p25_phase2_tdma_outbound:candidate;dmr:candidate;nxdn:confirmed | p25_phase1:candidate;p25_phase1_lsm:candidate;p25_phase2_tdma_outbound:candidate;dmr:candidate;nxdn:confirmed |
| `synth_lmr_800_trunked+nxdn_02_c872.653M_r25M_snr16`, 0 | `coexist` | (empty) | [{"level":"candidate","waveform":"mdc1200"}] |
| `synth_lmr_800_trunked_00_c825.587M_r25M_snr24`, 0 | `decode_attempts` | p25_phase1:candidate;p25_phase2_tdma_outbound:candidate;dmr:candidate;nxdn:candidate | p25_phase1:candidate;p25_phase1_lsm:candidate;p25_phase2_tdma_outbound:candidate;dmr:candidate;nxdn:candidate;lmr_analog_nbfm:candidate;mdc1200:candidate |
| `synth_lmr_800_trunked_01_c858.641M_r25M_snr28`, 0 | `decode_attempts` | p25_phase1:candidate;p25_phase2_tdma_outbound:candidate;dmr:verified;nxdn:candidate | p25_phase1:candidate;p25_phase1_lsm:candidate;p25_phase2_tdma_outbound:candidate;dmr:verified;nxdn:candidate;lmr_analog_nbfm:candidate;mdc1200:candidate |
| `synth_lmr_800_trunked_01_c858.641M_r25M_snr28`, 0 | `coexist` | (empty) | [{"level":"candidate","waveform":"mdc1200"}] |
| `synth_lmr_800_trunked_02_c864.177M_r25M_snr30`, 0 | `decode_attempts` | p25_phase1:candidate;p25_phase2_tdma_outbound:candidate;dmr:candidate;nxdn:candidate | p25_phase1:candidate;p25_phase1_lsm:candidate;p25_phase2_tdma_outbound:candidate;dmr:candidate;nxdn:candidate;lmr_analog_nbfm:candidate;mdc1200:candidate |
| `synth_lmr_uhf_450+nxdn_00_c473.418M_r25M_snr21`, 0 | `decode_attempts` | p25_phase1:candidate;dmr:candidate;nxdn:confirmed | p25_phase1:candidate;p25_phase1_lsm:candidate;dmr:candidate;nxdn:confirmed |
| `synth_lmr_uhf_450+nxdn_00_c473.418M_r25M_snr21`, 0 | `coexist` | (empty) | [{"level":"candidate","waveform":"mdc1200"}] |
| `synth_lmr_uhf_450+nxdn_01_c461.592M_r25M_snr26`, 0 | `decode_attempts` | p25_phase1:candidate;dmr:candidate;nxdn:confirmed | p25_phase1:candidate;p25_phase1_lsm:candidate;dmr:candidate;nxdn:confirmed |
| `synth_lmr_uhf_450+nxdn_01_c461.592M_r25M_snr26`, 0 | `coexist` | (empty) | [{"level":"candidate","waveform":"mdc1200"}] |
| `synth_lmr_uhf_450+nxdn_02_c459.880M_r25M_snr24`, 0 | `decode_attempts` | p25_phase1:candidate;dmr:candidate;nxdn:confirmed | p25_phase1:candidate;p25_phase1_lsm:candidate;dmr:candidate;nxdn:confirmed |
| `synth_lmr_uhf_450+nxdn_02_c459.880M_r25M_snr24`, 0 | `coexist` | (empty) | [{"level":"candidate","waveform":"mdc1200"}] |
| `synth_lmr_uhf_450_00_c452.961M_r25M_snr27`, 0 | `decode_attempts` | p25_phase1:candidate;dmr:candidate;nxdn:candidate | p25_phase1:candidate;p25_phase1_lsm:candidate;dmr:candidate;nxdn:candidate;lmr_analog_nbfm:candidate;mdc1200:candidate |
| `synth_lmr_uhf_450_01_c453.481M_r25M_snr11`, 0 | `decode_attempts` | p25_phase1:candidate;dmr:candidate;nxdn:candidate | p25_phase1:candidate;p25_phase1_lsm:candidate;dmr:candidate;nxdn:candidate;lmr_analog_nbfm:candidate;mdc1200:candidate |
| `synth_lmr_uhf_450_02_c468.566M_r25M_snr15`, 0 | `decode_attempts` | p25_phase1:candidate;dmr:verified;nxdn:candidate | p25_phase1:candidate;p25_phase1_lsm:candidate;dmr:verified;nxdn:candidate;lmr_analog_nbfm:candidate;mdc1200:candidate |
| `synth_lmr_uhf_450_02_c468.566M_r25M_snr15`, 0 | `coexist` | (empty) | [{"level":"candidate","waveform":"mdc1200"}] |
| `synth_lmr_vhf_high_00_c174.627M_r25M_snr17`, 0 | `decode_attempts` | p25_phase1:candidate;dmr:candidate;nxdn:candidate | p25_phase1:candidate;p25_phase1_lsm:candidate;dmr:candidate;nxdn:candidate;lmr_analog_nbfm:candidate;mdc1200:candidate |
| `synth_lmr_vhf_high_01_c154.418M_r25M_snr16`, 0 | `decode_attempts` | p25_phase1:candidate;dmr:candidate;nxdn:candidate | p25_phase1:candidate;p25_phase1_lsm:candidate;dmr:candidate;nxdn:candidate;lmr_analog_nbfm:candidate;mdc1200:candidate |
| `synth_lmr_vhf_high_02_c164.886M_r25M_snr22`, 0 | `decode_attempts` | p25_phase1:candidate;dmr:candidate;nxdn:candidate | p25_phase1:candidate;p25_phase1_lsm:candidate;dmr:candidate;nxdn:candidate;lmr_analog_nbfm:candidate;mdc1200:candidate |
| `synth_marine_vhf_00_c155.941M_r5M_snr18`, 0 | `decode_attempts` | p25_phase1:candidate;dmr:candidate;nxdn:candidate | p25_phase1:candidate;p25_phase1_lsm:candidate;dmr:candidate;nxdn:candidate;lmr_analog_nbfm:candidate;mdc1200:candidate |
| `synth_marine_vhf_01_c169.870M_r61.44M_snr21`, 0 | `decode_attempts` | p25_phase1:candidate;dmr:candidate;nxdn:candidate | p25_phase1:candidate;p25_phase1_lsm:candidate;dmr:candidate;nxdn:candidate;lmr_analog_nbfm:candidate;mdc1200:candidate |
| `synth_marine_vhf_02_c158.355M_r25M_snr16`, 0 | `decode_attempts` | p25_phase1:candidate;dmr:candidate;nxdn:candidate | p25_phase1:candidate;p25_phase1_lsm:candidate;dmr:candidate;nxdn:candidate;lmr_analog_nbfm:candidate;mdc1200:candidate |
| `synth_murs_151_00_c152.207M_r10M_snr24`, 0 | `decode_attempts` | p25_phase1:candidate;dmr:candidate;nxdn:candidate | p25_phase1:candidate;p25_phase1_lsm:candidate;dmr:candidate;nxdn:candidate;lmr_analog_nbfm:candidate;mdc1200:candidate |
| `synth_murs_151_00_c152.207M_r10M_snr24`, 0 | `alternatives` | [{"entry":"lmr_vhf_high","label":"Narrowband_VHF_150-174/analog_FM","confidence":0.95,"eligible":true,"verified":"modulation;deviation","contradictions":"","stage2":"p25_phase1 not verified, dmr not verified, nxdn not verified"},{"entry":"murs_151","label":"MURS","confidence":0.95,"eligible":false," | [{"entry":"lmr_vhf_high","label":"Narrowband_VHF_150-174/analog_FM","confidence":0.95,"eligible":true,"verified":"modulation;deviation","contradictions":"","stage2":"p25_phase1 not verified, p25_phase1_lsm not verified, dmr not verified, nxdn not verified, lmr_analog_nbfm not verified, mdc1200 not v |
| `synth_murs_151_01_c160.586M_r20M_snr21`, 0 | `decode_attempts` | p25_phase1:candidate;dmr:candidate;nxdn:candidate | p25_phase1:candidate;p25_phase1_lsm:candidate;dmr:candidate;nxdn:candidate;lmr_analog_nbfm:candidate;mdc1200:candidate |
| `synth_murs_151_01_c160.586M_r20M_snr21`, 0 | `alternatives` | [{"entry":"lmr_vhf_high","label":"Narrowband_VHF_150-174","confidence":0.839,"eligible":true,"verified":"deviation","contradictions":"","stage2":"p25_phase1 not verified, dmr not verified, nxdn not verified"},{"entry":"murs_151","label":"MURS","confidence":0.839,"eligible":false,"verified":"deviatio | [{"entry":"lmr_vhf_high","label":"Narrowband_VHF_150-174","confidence":0.839,"eligible":true,"verified":"deviation","contradictions":"","stage2":"p25_phase1 not verified, p25_phase1_lsm not verified, dmr not verified, nxdn not verified, lmr_analog_nbfm not verified, mdc1200 not verified"},{"entry":" |
| `synth_murs_151_02_c146.726M_r31.25M_snr25`, 0 | `decode_attempts` | p25_phase1:candidate;dmr:candidate;nxdn:candidate | p25_phase1:candidate;p25_phase1_lsm:candidate;dmr:candidate;nxdn:candidate;lmr_analog_nbfm:candidate;mdc1200:candidate |
| `synth_murs_151_02_c146.726M_r31.25M_snr25`, 0 | `alternatives` | [{"entry":"lmr_vhf_high","label":"Narrowband_VHF_150-174/analog_FM","confidence":0.95,"eligible":true,"verified":"modulation;deviation","contradictions":"","stage2":"p25_phase1 not verified, dmr not verified, nxdn not verified"},{"entry":"murs_151","label":"MURS","confidence":0.95,"eligible":false," | [{"entry":"lmr_vhf_high","label":"Narrowband_VHF_150-174/analog_FM","confidence":0.95,"eligible":true,"verified":"modulation;deviation","contradictions":"","stage2":"p25_phase1 not verified, p25_phase1_lsm not verified, dmr not verified, nxdn not verified, lmr_analog_nbfm not verified, mdc1200 not v |
| `synth_noaa_weather_radio_00_c160.897M_r5M_snr28`, 0 | `decode_attempts` | noaa_weather_radio:verified;eas_same_afsk:candidate;p25_phase1:candidate;dmr:candidate | noaa_weather_radio:verified;eas_same_afsk:candidate;p25_phase1:candidate;p25_phase1_lsm:candidate;dmr:candidate |
| `synth_noaa_weather_radio_01_c161.041M_r5M_snr17`, 0 | `decode_attempts` | noaa_weather_radio:verified;eas_same_afsk:candidate;p25_phase1:candidate;dmr:candidate | noaa_weather_radio:verified;eas_same_afsk:candidate;p25_phase1:candidate;p25_phase1_lsm:candidate;dmr:candidate |
| `synth_noaa_weather_radio_02_c160.867M_r5M_snr14`, 0 | `decode_attempts` | noaa_weather_radio:verified;eas_same_afsk:candidate;p25_phase1:candidate;dmr:candidate | noaa_weather_radio:verified;eas_same_afsk:candidate;p25_phase1:candidate;p25_phase1_lsm:candidate;dmr:candidate |
| `synth_public_safety_700+p25_phase2_tdma_outbound_00_c771.290M_r10M_snr26`, 0 | `decode_attempts` | p25_phase1:candidate;p25_phase2_tdma_outbound:confirmed | p25_phase1:candidate;p25_phase1_lsm:candidate;p25_phase2_tdma_outbound:confirmed |
| `synth_public_safety_700+p25_phase2_tdma_outbound_01_c770.336M_r10M_snr13`, 0 | `decode_attempts` | p25_phase1:candidate;p25_phase2_tdma_outbound:confirmed | p25_phase1:candidate;p25_phase1_lsm:candidate;p25_phase2_tdma_outbound:confirmed |
| `synth_public_safety_700+p25_phase2_tdma_outbound_02_c772.727M_r10M_snr26`, 0 | `decode_attempts` | p25_phase1:candidate;p25_phase2_tdma_outbound:confirmed | p25_phase1:candidate;p25_phase1_lsm:candidate;p25_phase2_tdma_outbound:confirmed |
