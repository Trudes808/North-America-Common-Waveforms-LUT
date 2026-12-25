# Pins changed by wave 3F

Every changed pin, by file.

## Real captures

`real_regions_ladder.csv`: nothing changed (the ATSC and the LTE capture classified anew, legacy engine on NumPy: equal in every cell). `wideband_looks/expected.csv`, `wideband_truth.csv`, `wideband_ceiling.csv`: not touched.

## Synthetic captures: 3 new

From the test transmitter (`synth_more` of the record `atsc3_tv`), legacy engine on NumPy. The set holds 243 captures.

| capture | label | level | tried |
|---|---|---|---|
| `synth_atsc3_tv+atsc3_tv_00_c557.396M_r50M_snr29` | ATSC3_TV | confirmed | atsc3_tv:confirmed |
| `synth_atsc3_tv+atsc3_tv_01_c575.793M_r50M_snr26` | ATSC3_TV | confirmed | atsc3_tv:confirmed |
| `synth_atsc3_tv+atsc3_tv_02_c602.369M_r50M_snr29` | ATSC3_TV | confirmed | atsc3_tv:confirmed |

## Synthetic captures that were there: 12 rows

**Level** of three captures of the older plain OFDM recipe of the record `atsc3_tv` (843.75 Hz carriers, 222.2 us guard interval: 8K with GI6): candidate before, verified now, by the OFDM body. Label unchanged.

| capture | before | after |
|---|---|---|
| `synth_atsc3_tv_00_c490.500M_r50M_snr29` | candidate, 0.95 | verified, 0.99: atsc3_tv: no bootstrap in the cut; OFDM body: cyclic prefix of 8K symbols with GI6_1536 (coherence 0.906 over 4 x 70 symbols at 6.912 MSps), log10 Pfa |
| `synth_atsc3_tv_01_c193.783M_r50M_snr29` | candidate, 0.95 | verified, 0.99: atsc3_tv: no bootstrap in the cut; OFDM body: cyclic prefix of 8K symbols with GI6_1536 (coherence 0.606 over 4 x 70 symbols at 6.912 MSps), log10 Pfa |
| `synth_atsc3_tv_02_c50.846M_r50M_snr29` | candidate, 0.95 | verified, 0.99: atsc3_tv: no bootstrap in the cut; OFDM body: cyclic prefix of 8K symbols with GI6_1536 (coherence 0.612 over 4 x 70 symbols at 6.912 MSps), log10 Pfa |

**Waveforms tried** (`decode_attempts`), nothing else, on nine captures of ATSC 1.0:

| capture | before | after |
|---|---|---|
| `synth_atsc_tv_uhf_00_c490.160M_r61.44M_snr11` | atsc_tv:candidate | atsc_tv:candidate;atsc3_tv:candidate |
| `synth_atsc_tv_uhf_01_c552.355M_r31.25M_snr24` | atsc_tv:candidate | atsc_tv:candidate;atsc3_tv:candidate |
| `synth_atsc_tv_uhf_02_c613.820M_r61.44M_snr29` | atsc_tv:candidate | atsc_tv:candidate;atsc3_tv:candidate |
| `synth_atsc_tv_vhf_high_00_c184.447M_r50M_snr26` | atsc_tv:candidate | atsc_tv:candidate;atsc3_tv:candidate |
| `synth_atsc_tv_vhf_high_01_c226.184M_r50M_snr25` | atsc_tv:candidate | atsc_tv:candidate;atsc3_tv:candidate |
| `synth_atsc_tv_vhf_high_02_c183.477M_r50M_snr27` | atsc_tv:candidate | atsc_tv:candidate;atsc3_tv:candidate |
| `synth_atsc_tv_vhf_low_00_c45.711M_r40M_snr27` | atsc_tv:candidate | atsc_tv:candidate;atsc3_tv:candidate |
| `synth_atsc_tv_vhf_low_01_c71.109M_r40M_snr10` | atsc_tv:candidate | atsc_tv:candidate;atsc3_tv:candidate |
| `synth_atsc_tv_vhf_low_02_c98.594M_r40M_snr19` | atsc_tv:candidate | atsc_tv:candidate;atsc3_tv:candidate |
