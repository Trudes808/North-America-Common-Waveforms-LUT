# Wave 3C: pinned rows that changed

Compared with `main` `676d209`, regenerated with the legacy engine on NumPy. **No row lost a level or a label; three synthetic rows gained one** (candidate -> confirmed); 15 synthetic captures are new.
`wideband_looks/expected.csv`, `real_boxes_summary.csv`, `lut_synth_regions_corrected.csv` (the pre-ladder baseline: it does not know the new captures and is compared on the 189 it holds) and the live replays did not move.

## `real_regions_ladder.csv`: 33 rows, class "one more waveform tried, not verified"

All on `n320_ism900_900-930MHz_c915M_r30p72M_g60_ch1`. `ism_900_generic` lists `wisun_sun_fsk_900` after `itron_ert`, so `decode_attempts` reads `wisun_sun_fsk_900:candidate` after `itron_ert:candidate`; nothing else in it moved.

Tracks: 10, 12, 14, 18, 20, 21, 23, 27, 28, 29, 33, 34, 35, 36, 39, 42, 43, 47, 48, 50, 53, 56, 57, 59, 60, 61, 64, 65, 68, 72, 73, 76, 77.

Tracks 35 and 48 also in `alternatives`: the tie's stage-2 text says that `wisun_sun_fsk_900` did not verify either.

## `lut_synth_regions_ladder.csv`

### Three rows gained a level: `public_safety_700` has verifiers now

The record had no `waveforms`; it lists `p25_phase1` and `p25_phase2_tdma_outbound` now. These three captures are P25 phase 1 from the test transmitter, and confirm as that.

| capture | column | before | after |
|---|---|---|---|
| `synth_public_safety_700_00_c805.988M_r10M_snr17` | `estimate` | ~P25_700MHz_public_safety | P25_700MHz_public_safety/P25 phase 1 C4FM |
| `synth_public_safety_700_00_c805.988M_r10M_snr17` | `variant` | (empty) | P25 phase 1 C4FM |
| `synth_public_safety_700_00_c805.988M_r10M_snr17` | `confidence` | 0.95 | 1.0 |
| `synth_public_safety_700_00_c805.988M_r10M_snr17` | `decoded` | (empty) | p25_phase1 |
| `synth_public_safety_700_00_c805.988M_r10M_snr17` | `level` | candidate | confirmed |
| `synth_public_safety_700_00_c805.988M_r10M_snr17` | `integrity_bits` | (empty) | 273.0 |
| `synth_public_safety_700_00_c805.988M_r10M_snr17` | `payload` | not_attempted | unknown |
| `synth_public_safety_700_00_c805.988M_r10M_snr17` | `encryption` | (empty) | not read (no HDU / LDU2 encryption sync, link control or TSBK decoded) |
| `synth_public_safety_700_00_c805.988M_r10M_snr17` | `verified_by` | (empty) | p25_phase1: 5 frame syncs 5575F5FF77FF (<= 4/48 errors) in 47770 windows x 2 polarities, deviation 1717 / 544  ... |
| `synth_public_safety_700_00_c805.988M_r10M_snr17` | `decode_attempts` | (empty) | p25_phase1:confirmed |
| `synth_public_safety_700_00_c805.988M_r10M_snr17` | `decode_summary` | (empty) | 5 frame syncs, 5 NIDs pass BCH(63,16): NAC 387 (HDU x1, LDU1 x2, LDU2 x2) |
| `synth_public_safety_700_00_c805.988M_r10M_snr17` | `boxes_confirmed` | 0 | 1 |
| `synth_public_safety_700_00_c805.988M_r10M_snr17` | `boxes_candidate` | 1 | 0 |
| `synth_public_safety_700_00_c805.988M_r10M_snr17` | `box_labels` | candidate:~P25_700MHz_public_safety:1 | confirmed:P25_700MHz_public_safety/P25 phase 1 C4FM:1 |
| `synth_public_safety_700_01_c803.581M_r10M_snr24` | `estimate` | ~P25_700MHz_public_safety/P25_Phase1 | P25_700MHz_public_safety/P25 phase 1 C4FM |
| `synth_public_safety_700_01_c803.581M_r10M_snr24` | `variant` | P25_Phase1 | P25 phase 1 C4FM |
| `synth_public_safety_700_01_c803.581M_r10M_snr24` | `confidence` | 0.95 | 1.0 |
| `synth_public_safety_700_01_c803.581M_r10M_snr24` | `decoded` | (empty) | p25_phase1 |
| `synth_public_safety_700_01_c803.581M_r10M_snr24` | `level` | candidate | confirmed |
| `synth_public_safety_700_01_c803.581M_r10M_snr24` | `integrity_bits` | (empty) | 273.3 |
| `synth_public_safety_700_01_c803.581M_r10M_snr24` | `payload` | not_attempted | unknown |
| `synth_public_safety_700_01_c803.581M_r10M_snr24` | `encryption` | (empty) | not read (no HDU / LDU2 encryption sync, link control or TSBK decoded) |
| `synth_public_safety_700_01_c803.581M_r10M_snr24` | `verified_by` | (empty) | p25_phase1: 5 frame syncs 5575F5FF77FF (<= 4/48 errors) in 47770 windows x 2 polarities, deviation 1696 / 553  ... |
| `synth_public_safety_700_01_c803.581M_r10M_snr24` | `decode_attempts` | (empty) | p25_phase1:confirmed |
| `synth_public_safety_700_01_c803.581M_r10M_snr24` | `decode_summary` | (empty) | 5 frame syncs, 5 NIDs pass BCH(63,16): NAC 5DA (HDU x1, LDU1 x2, LDU2 x2) |
| `synth_public_safety_700_01_c803.581M_r10M_snr24` | `boxes_confirmed` | 0 | 1 |
| `synth_public_safety_700_01_c803.581M_r10M_snr24` | `boxes_candidate` | 1 | 0 |
| `synth_public_safety_700_01_c803.581M_r10M_snr24` | `box_labels` | candidate:~P25_700MHz_public_safety/P25_Phase1:1 | confirmed:P25_700MHz_public_safety/P25 phase 1 C4FM:1 |
| `synth_public_safety_700_02_c769.489M_r10M_snr28` | `estimate` | ~P25_700MHz_public_safety/P25_Phase1 | P25_700MHz_public_safety/P25 phase 1 C4FM |
| `synth_public_safety_700_02_c769.489M_r10M_snr28` | `variant` | P25_Phase1 | P25 phase 1 C4FM |
| `synth_public_safety_700_02_c769.489M_r10M_snr28` | `confidence` | 0.95 | 1.0 |
| `synth_public_safety_700_02_c769.489M_r10M_snr28` | `decoded` | (empty) | p25_phase1 |
| `synth_public_safety_700_02_c769.489M_r10M_snr28` | `level` | candidate | confirmed |
| `synth_public_safety_700_02_c769.489M_r10M_snr28` | `integrity_bits` | (empty) | 170.3 |
| `synth_public_safety_700_02_c769.489M_r10M_snr28` | `payload` | not_attempted | unknown |
| `synth_public_safety_700_02_c769.489M_r10M_snr28` | `encryption` | (empty) | not read (no HDU / LDU2 encryption sync, link control or TSBK decoded) |
| `synth_public_safety_700_02_c769.489M_r10M_snr28` | `verified_by` | (empty) | p25_phase1: 3 frame syncs 5575F5FF77FF (<= 4/48 errors) in 26260 windows x 2 polarities, deviation 1695 / 549  ... |
| `synth_public_safety_700_02_c769.489M_r10M_snr28` | `decode_attempts` | (empty) | p25_phase1:confirmed |
| `synth_public_safety_700_02_c769.489M_r10M_snr28` | `decode_summary` | (empty) | 3 frame syncs, 3 NIDs pass BCH(63,16): NAC 8F0 (HDU x1, LDU1 x1, LDU2 x1) |
| `synth_public_safety_700_02_c769.489M_r10M_snr28` | `boxes_confirmed` | 0 | 1 |
| `synth_public_safety_700_02_c769.489M_r10M_snr28` | `boxes_candidate` | 1 | 0 |
| `synth_public_safety_700_02_c769.489M_r10M_snr28` | `box_labels` | candidate:~P25_700MHz_public_safety/P25_Phase1:1 | confirmed:P25_700MHz_public_safety/P25 phase 1 C4FM:1 |

### One or two more waveforms tried, none verified

26 rows, `decode_attempts`; where a tie is listed, `alternatives` names the attempt too.

| capture | track | new attempts | columns |
|---|---|---|---|
| `synth_ais_00_c160.271M_r20M_snr22` | 0 | nxdn:candidate | `decode_attempts` |
| `synth_ais_01_c166.916M_r20M_snr30` | 0 | nxdn:candidate | `decode_attempts` |
| `synth_frs_gmrs_00_c452.544M_r50M_snr22` | 0 | nxdn:candidate | `decode_attempts`, `alternatives` |
| `synth_frs_gmrs_01_c459.673M_r50M_snr11` | 0 | nxdn:candidate | `decode_attempts` |
| `synth_frs_gmrs_02_c460.241M_r20M_snr22` | 0 | nxdn:candidate | `decode_attempts`, `alternatives` |
| `synth_ism_900_generic_02_c916.932M_r12.5M_snr16` | 0 | wisun_sun_fsk_900:candidate | `decode_attempts` |
| `synth_lmr_800_trunked_00_c825.587M_r25M_snr24` | 0 | p25_phase2_tdma_outbound:candidate, nxdn:candidate | `decode_attempts` |
| `synth_lmr_800_trunked_01_c858.641M_r25M_snr28` | 0 | p25_phase2_tdma_outbound:candidate, nxdn:candidate | `decode_attempts` |
| `synth_lmr_800_trunked_02_c864.177M_r25M_snr30` | 0 | p25_phase2_tdma_outbound:candidate, nxdn:candidate | `decode_attempts` |
| `synth_lmr_uhf_450_00_c452.961M_r25M_snr27` | 0 | nxdn:candidate | `decode_attempts` |
| `synth_lmr_uhf_450_01_c453.481M_r25M_snr11` | 0 | nxdn:candidate | `decode_attempts` |
| `synth_lmr_uhf_450_02_c468.566M_r25M_snr15` | 0 | nxdn:candidate | `decode_attempts` |
| `synth_lmr_vhf_high_00_c174.627M_r25M_snr17` | 0 | nxdn:candidate | `decode_attempts` |
| `synth_lmr_vhf_high_01_c154.418M_r25M_snr16` | 0 | nxdn:candidate | `decode_attempts` |
| `synth_lmr_vhf_high_02_c164.886M_r25M_snr22` | 0 | nxdn:candidate | `decode_attempts` |
| `synth_lora_us915_01_c914.185M_r20M_snr26` | 0 | wisun_sun_fsk_900:candidate | `decode_attempts` |
| `synth_lora_us915_02_c922.823M_r10M_snr16` | 0 | wisun_sun_fsk_900:candidate | `decode_attempts` |
| `synth_marine_vhf_00_c155.941M_r5M_snr18` | 0 | nxdn:candidate | `decode_attempts` |
| `synth_marine_vhf_01_c169.870M_r61.44M_snr21` | 0 | nxdn:candidate | `decode_attempts` |
| `synth_marine_vhf_02_c158.355M_r25M_snr16` | 0 | nxdn:candidate | `decode_attempts` |
| `synth_murs_151_00_c152.207M_r10M_snr24` | 0 | nxdn:candidate | `decode_attempts`, `alternatives` |
| `synth_murs_151_01_c160.586M_r20M_snr21` | 0 | nxdn:candidate | `decode_attempts`, `alternatives` |
| `synth_murs_151_02_c146.726M_r31.25M_snr25` | 0 | nxdn:candidate | `decode_attempts`, `alternatives` |
| `synth_zwave_908_00_c925.619M_r50M_snr20` | 0 | wisun_sun_fsk_900:candidate, zwave_908:candidate | `decode_attempts` |
| `synth_zwave_908_01_c919.357M_r31.25M_snr18` | 0 | zwave_908:candidate, wisun_sun_fsk_900:candidate | `decode_attempts` |
| `synth_zwave_908_02_c911.545M_r10M_snr26` | 0 | zwave_908:candidate, wisun_sun_fsk_900:candidate | `decode_attempts` |

### 15 new captures (`nacw synth`, `synth_more`)

Made after the 189 others with random numbers of their own, so none of the 189 changed.

| capture | label | level | attempts |
|---|---|---|---|
| `synth_ism_900_generic+wisun_sun_fsk_900_00_c920.683M_r30.72M_snr27` | ISM_900MHz_device/SUN-FSK | confirmed | itron_ert:candidate;wisun_sun_fsk_900:confirmed |
| `synth_ism_900_generic+wisun_sun_fsk_900_01_c896.365M_r30.72M_snr14` | ISM_900MHz_device/SUN-FSK | confirmed | itron_ert:candidate;wisun_sun_fsk_900:confirmed |
| `synth_ism_900_generic+wisun_sun_fsk_900_02_c918.844M_r30.72M_snr24` | ISM_900MHz_device/SUN-FSK | confirmed | itron_ert:candidate;wisun_sun_fsk_900:confirmed |
| `synth_lmr_800_trunked+nxdn_00_c854.846M_r25M_snr20` | LMR_800MHz_trunked/NXDN 9600 | confirmed | p25_phase1:candidate;p25_phase2_tdma_outbound:candidate;dmr:candidate;nxdn:confirmed |
| `synth_lmr_800_trunked+nxdn_01_c860.056M_r25M_snr16` | LMR_800MHz_trunked/NXDN 4800 | confirmed | p25_phase1:candidate;p25_phase2_tdma_outbound:candidate;dmr:candidate;nxdn:confirmed |
| `synth_lmr_800_trunked+nxdn_02_c872.653M_r25M_snr16` | LMR_800MHz_trunked/NXDN 9600 | confirmed | p25_phase1:candidate;p25_phase2_tdma_outbound:candidate;dmr:candidate;nxdn:confirmed |
| `synth_lmr_uhf_450+nxdn_00_c473.418M_r25M_snr21` | Narrowband_UHF_450-470/NXDN 9600 | confirmed | p25_phase1:candidate;dmr:candidate;nxdn:confirmed |
| `synth_lmr_uhf_450+nxdn_01_c461.592M_r25M_snr26` | Narrowband_UHF_450-470/NXDN 9600 | confirmed | p25_phase1:candidate;dmr:candidate;nxdn:confirmed |
| `synth_lmr_uhf_450+nxdn_02_c459.880M_r25M_snr24` | Narrowband_UHF_450-470/NXDN 9600 | confirmed | p25_phase1:candidate;dmr:candidate;nxdn:confirmed |
| `synth_public_safety_700+p25_phase2_tdma_outbound_00_c771.290M_r10M_snr26` | P25_700MHz_public_safety/P25_Phase2 | confirmed | p25_phase1:candidate;p25_phase2_tdma_outbound:confirmed |
| `synth_public_safety_700+p25_phase2_tdma_outbound_01_c770.336M_r10M_snr13` | P25_700MHz_public_safety/P25_Phase2 | confirmed | p25_phase1:candidate;p25_phase2_tdma_outbound:confirmed |
| `synth_public_safety_700+p25_phase2_tdma_outbound_02_c772.727M_r10M_snr26` | P25_700MHz_public_safety/P25_Phase2 | confirmed | p25_phase1:candidate;p25_phase2_tdma_outbound:confirmed |
| `synth_zwave_908+zwave_908_00_c922.989M_r31.25M_snr13` | Z-Wave_908/100 kbit/s | confirmed | itron_ert:candidate;wisun_sun_fsk_900:candidate;zwave_908:confirmed |
| `synth_zwave_908+zwave_908_01_c916.376M_r5M_snr21` | Z-Wave_908/100 kbit/s | confirmed | zwave_908:confirmed |
| `synth_zwave_908+zwave_908_02_c912.387M_r20M_snr23` | Z-Wave_908/100 kbit/s | confirmed | zwave_908:confirmed |

## `lut_synthetic_rows_ladder.csv`

The same captures' score rows: 15 new (all `exact`), 31 changed (`decode_attempts`, `decodable`, and for the three P25 captures the label, level and decode columns; status `exact` before and after).
Cells of columns no test compares (`decode_summary`, `evidence`) that were already out of date on ADS-B, 802.15.4 and POCSAG rows were left alone.
