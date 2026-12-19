# Phase 2A: three stages for the twelve waveforms and the evidence ladder (agent report, 2026-12-19)

Final report of the agent that did the work, as delivered.

## Phase 2A final report: three stages for the twelve waveforms, and the evidence ladder

All twelve waveforms now have a verifier, a demodulator that uses the verifier's handoff, and a test transmitter. The evidence ladder is on in the pipeline. No verifier passed falsely, no demodulator passed falsely and nothing was confirmed falsely on the negative sets. On real captures every decode found before is still found and is now confirmed. There are two exceptions. The 2026-11 "853.54 MHz" P25 row could not be reproduced by the old decoder or the new one. 2D2F (KLBJ) at 93.7 MHz is only verified, by its pilot, in the stress capture (as before, no RDS group decodes there); it is confirmed in the sweep capture. The stage-1 columns are unchanged against the corrected-library runs.

Worktree `/home/sat3737/Documents/NACW-LUT-phase2a`, branch `phase2a-three-stages`, HEAD **2471798**. Nothing was pushed or installed. I wrote nothing under /srv/shared and nothing of mine is still running.

**Baselines commit:** the `_ladder` baselines were produced on **db3d4c5**, which is this branch with main **0eaf5f4** (phase 2B, merge 6efca35) merged in. I then merged main **a538ee9** (wave-2 engines fa0ebc0, additions only, no file names collide) and re-ran the fast suite on the result.

### Commits (`ebd0f8a..HEAD`, first parent)
| commit | content |
|---|---|
| 595d4e0 | Framework: shared coders `core/fec/{golay,hamming,rs,viterbi,bptc}.py`, the FSK front end `core/dsp/fsk.py`, the stage-2 and stage-3 base classes, the ladder rules (`pipeline/confidence.py`), the test harness, BLE as the reference waveform |
| a15d459 | Test transmitters: the SNR is now taken from the clean bursts (bug described below) |
| 0d7e1fa, 32a82ea, 2a5511d, de5da42, 9335e1b, 69e7521 | LTE; DMR; P25; UAT + Mode S; POCSAG + FLEX + 802.15.4; FM + ERT + DECT |
| a074777 | The ladder in the cascade and CLI, SigMF `nacw:*` keys, `write_labels` manifest fix, `decode_ladder.json` |
| 9a752d5 | BLE preamble fix, found on real data |
| feeeb67 | End-to-end tests against the stage-1 columns and the `_ladder` files; `tools/evaluate_ladder_changes.py` |
| db3d4c5 | Merge of main 0eaf5f4 (phase 2B) |
| 130b258 | `_ladder` baselines pinned on the corrected library; `tests/data/ladder_changes.md` |
| 2471798 | Merge of main a538ee9 |

Six opus sub-agents did the per-waveform work on disjoint files. I re-ran all their tests myself and fixed what I found (below).

### Tests I ran
| set | commit | result |
|---|---|---|
| Fast set (`pytest -q`) | 2471798 | 921 passed (577 on 130b258, before the wave-2 engine tests arrived) |
| Negative sets: 25 noise seeds per waveform + all 132 cross pairs at 20 dB; GPU parity; slow on-air DMR / LTE / P25 tests | 130b258 | 159 passed |
| `test_lut_synthetic` (189 corrected captures, `NACW_SYNTH_DIR` = phase2b `synth_new`) | 130b258 | 1 passed (20 min) |
| `test_real_captures`, all 9 captures incl. 100 MSps (`NACW_SLOW_REAL=1`), plus the sweep `--data-root` test | 130b258 | 10 passed |
| Measurement at 30 / 12 dB | before the merge | passed |
| Regeneration of the 189 f60ea81 scenes | — | all 568 files byte-identical to the phase-0 generation, so the legacy encoders are untouched |

What the fast set contains:
- Round trip at 10/15/20/30 dB for every waveform.
- A check that the demodulator does not search again after the verifier, and that it also works standalone.
- 3 noise seeds plus one foreign source per waveform.
- Ladder unit tests, including a CRC-16 found among 5000 alignments not confirming and two CRC-16 frames among 1000 giving 13.1 bits.
- Coder golden vectors (MMDVMHost Golay2087 table; ETSI RS(12,9) generator; RS roots by direct evaluation; BPTC layout).
- The 12 `test_wf_*` files.
- Pipeline end to end, AST import rules for stage 2, stage 3 and synth, and `decode_ladder`.

### Per waveform
Columns: what the verifier tests and its false-alarm bound; what the demodulator proves; depth; encryption indicator; minimum SNR for 90 % verified / 90 % confirmed (20 trials per point).

| waveform | verifier: signature and bound | demodulator proves | depth | encryption | 90 % V / C |
|---|---|---|---|---|---|
| **bluetooth_le** | Preamble + access address 0x8E89BED6, 40 bits with ≤2 errors; two preamble forms (the standard one and the old encoder's complement); deviation 120–420 kHz. Bound (2·N·821/2^40)^k/k! | CRC-24 per PDU, 24 bits, net of log2 C(tried, ok) | D4 | none (legacy advertising) | 5 / 15 dB |
| **dect** | S-field 32 bits ≤2 errors, but only the 16-bit word is counted; deviation 100–450 kHz. Bound (2N·ball/2^16)^k/k! × (4/480)^m for slot-grid hits | A-field R-CRC 16 bits each; two needed | D3 | not read (no per-burst flag) | 15 / 15 dB |
| **dmr** | Nine 48-bit syncs ≤5 errors, 30 ms grid, P25 veto, deviation 1100–2900 Hz. Bound (9Np)^k/k! or on-grid, p = V(48,5)/2^48; ≥2 syncs | Golay(20,8) slot type 12 bits; TACT 3; CRC-CCITT 16 per CSBK / data / PI / MBC header; RS(12,9) 24 per LC; net of corrections and attempts | D4 synthetic; D2 on air (CSBK only, payload not read) | PI-header ALGID / KID, or the LC privacy bit; otherwise "not read" | 5 / 5 dB |
| **flex** | Sync 1, 64 bits ≤6 errors × 5 modes × 2 polarities. Bound (10N·p(64,6))^k/k! | FIW BCH + parity + checksum (15 bits); block-0 words 11 bits each, uncorrected, constant words excluded | D3 | no indicator: payload `unknown`, content not kept | 0 / 5 dB |
| **fm_broadcast** | 19 kHz pilot: bins × e^−ratio, floored at 1e-12 (measured 0.005 against a bound of 0.0094); plus RDS offset-word chains, N·s(m)·2^−10m | RDS: 40 bits per group, net; two groups needed | D4 | none (RDS is clear) | 0 / 15 dB |
| **ieee802154_oqpsk** | 319-chip preamble + SFD, ≤80 chip errors. Bound (2N·10^−19.1)^k/k! | FCS 16 bits per frame, net; two frames needed | D4 | Security Enabled bit + auxiliary-header level, read | 0 / 5 dB |
| **itron_ert** | SCM 21-bit / SCM+ 24-bit sync ≤2 errors, both polarities, Manchester ≥75 %. Union bound ×3 | SCM BCH 0x6F63 / SCM+ CRC-16, 16 bits per packet; two needed | D4 | none | 10 / 10 dB |
| **lte_downlink** | PSS fold over ≤16 half-frames (3 roots × 3 CFO templates, CFAR); Erlang tail on the K−1 smallest terms × (15·9·9600) hypotheses; SSS z ≥ 6 required but not counted | MIB CRC-16 under 3 masks × 4 segments; ≥2 consistent frames; 16·n_ok − log2(12·C(F,n)·cells·carriers), e.g. 10/10 frames = 156 bits | D4 (D1 if only PCI) | none at PHY, MIB is broadcast | −5 / 0 dB |
| **mode_s_adsb_1090** | Preamble + PPM validity: q = P(Bin(n, ½) ≥ n − bad) = 10^−10.2 / 10^−19.9. Bound (N·q)^k/k! | CRC-24: 24 bits clean, 17 after a 1-bit fix or for DF11 | D4 | none | 10 / 10 dB |
| **p25_phase1** | Frame sync ≤4 of 48 bits (sign + magnitude), 10 phases × 2 polarities, p = 10^−9.1, × microslot-grid coincidences (7/360)^m | NID BCH: 48 − log2 V(64, e); TSBK / PDU-header CRC-16 16 each; RS(36,20) HDU up to 96; RS(24,16) LDU2 up to 48; RS(24,12) LDU1 / TDULC up to 72 | D4 | ALGID / KID from HDU or LDU2; else LC P bit; else TSBK protected flag; else "not read" | 5 / 5 dB |
| **pocsag** | Sync codeword ≤2 errors, plus preamble and the next batch's sync at 544 bits; one sync alone gives about −0.7 (not verified) | 11 bits per uncorrected BCH codeword, constant words excluded; ok needs ≥2 codewords and ≥16 bits | D3 | no indicator: `unknown`, content not kept | 5 / 5 dB |
| **uat_978** | Both 36-bit syncs ≤3 errors × 2 polarities × 4 phases; bit rate within 0.4 %; deviation 150–480 kHz. Path A: ≥2 consistent syncs. Path B: one framed sync at a burst start with a UAT-length burst. Bound (4N·7807/2^36)^k/k! or (4N_f·667/2^36)^k/k!, + log10 2 | RS(48,34) / RS(30,18) / 6×RS(92,72) via `rs.decode_bits` (96 / 112 / 960 bits clean, about 29 at the correction limit); the frame must lie inside its burst | D4 | none | 5 / 10 dB |

Full curves (P(verified) / P(confirmed) at −5 to 30 dB) are in `/tmp/claude-1072903897/s/319337503655/scratchpad/phase2a/detection_curves.md` (also `tests/results/`, which is git-ignored).

### Negative sets
- Zero false verifications, zero demodulator passes and zero confirmations, for both the verifier and the standalone demodulator:
  - noise, 25 seeds per waveform;
  - every other waveform's frames at 20 dB on the target's channel (132 pairs).
- The agents also measured 200 noise records plus 55 foreign records per waveform; every bound sat above the measured rate.

**A false confirmation the negative sets did not catch, now fixed.** The UAT demodulator confirmed the scenes' sync-plus-random-payload frames, with 748 bits.
- How it happened: the inverted-uplink hypothesis read 4416 bits into the zero-filled gap outside the burst, and the all-zero word is a valid RS codeword.
- Fix: a frame must now lie inside its burst, and constant payloads are refused.
- I added the same constant-word guard to P25's NID and RS words.
- `test_decode_synthetic` now asserts that signature-only scene frames never confirm.

### Ladder change summary (`tests/data/ladder_changes.md`, against the `_corrected` pre-ladder runs)
**Real captures, 1932 rows.**
- 97 rows: confidence capped at 0.95.
- 8 BLE decoded → **confirmed**.
- 2 RDS decoded → confirmed (variant analog → stereo).
- 1 LTE decoded → confirmed (PCI 208).
- 1 LTE newly confirmed (PCI 319, 4 ports).
- 5 LTE newly verified (PCI 255).
- 26 FM newly verified. These are boxes stage 1 had left as `signal` (station fragments, HD sidebands) that took their channel's pilot verification.
- Stage-1 columns: 0 differences.

**Synthetic, 188 tracks of the corrected generation.**
- 99 rows capped.
- 18 confirmed: BLE 3, DECT 3, FM 3, 802.15.4 3, Mode S 3, ERT 2, POCSAG 1.
- 17 dropped from "decoded" to **verified**: LTE 12, UAT 3, DMR 2. Their scene frames are identity or sync only.
- 3 LTE dropped from decoded to candidate (cause under "Not finished").
- Scores unchanged: 163 exact / 2 parent / 23 signal / 1 none / 0 wrong.
- Stage-1 columns: 0 differences.

**Decode round trip (48 cases).**
- BLE, DECT, ERT, Mode S, POCSAG, P25 and 802.15.4 confirm at all four SNRs. P25 at 10 dB failed before and now confirms.
- FM confirms from 15 dB; at 10 dB it is verified by its pilot.
- DMR, UAT, LTE and FLEX are verified only. Their scene frames carry no check, and the FLEX scenes use the old FIW convention.

**Real decodes found before.**
- RDS: in the stress capture 9995 and 114F are confirmed; 2D2F (KLBJ) at 93.7 MHz is verified by its pilot only (no RDS group decodes there, as before). In the sweep capture KLBJ, KAMX and KKMJ are confirmed.
- BLE: confirmed.
- LTE: 208 and 319 confirmed in the pipeline. The agent also confirmed 476, 403, 245 and 340 with `nacw decode`. PCI 488's capture was not found.
- Sweep UHF: DMR at 463.93 MHz (colour code 1, 6 CSBKs) confirmed; P25 NAC 910 control channel (WACN DEE00, system 911) confirmed.
- FLEX 929.616 and 931.062 MHz confirmed.
- P25 NAC 137 (800 MHz): confirmed per channel with `nacw decode`, including ALGID 0x84 and 0x80 calls. In the pipeline these channels sit in one 2.7 MHz merged box that no entry matches, so no stage is tried; the pre-ladder code would not have tried them either.

### Fixes I made while integrating
1. **SNR bug in the test transmitters.** The SNR was taken after the fractional delay, which inflated bursty cases by 1/duty (12–19 dB). After the fix, BLE and DECT confirm from 15 dB, not 10.
2. **BLE preamble.** The old encoder sends the complement of the standard preamble, and my verifier had copied it, so it found 0 packets on air. With both forms it verifies 1248 packets.
3. The UAT and P25 guards above.
4. The legacy defects in phase 0 section 5, each with a test:
   - DMR and UAT sync-only results returned as full passes;
   - `lte_candidates` using max where min was meant;
   - the RDS decoder overwriting the achieved resample rate;
   - ERT meter type looked up by id only (now by kind and id);
   - `write_labels` missing the nested `<root>/<cap>/<cap>/manifest.csv`.

**Counting change.** `integrity_bits` now subtracts log2 C(n_tried, n_ok) rather than log2 n_tried. This is stricter than the PLAN text ("two CRC-16 are 32 minus log2 tries"). `docs/` was off-limits, so the PLAN wording needs updating.

### Your two questions
- **Candidate list:** `apply_ladder(t, s, best, matches, …)` already takes the full list of stage-1 candidates, and `best` may be None. I changed nothing.
- **A track stage 1 left as `signal`, for example as ambiguous:** verifiers are still tried. The candidates are every match with confidence ≥ 0.2 (runners-up rule), plus any entry whose waveform has a fixed / set / raster channel the box sits on (fixed-channel rule), up to 4 waveforms. A VERIFIED or CONFIRMED result settles that entry; this is how the 26 FM boxes above got their labels.

### Not finished, and why
- **LTE period:** the verifier folds at exactly 5 ms. Three synthetic LTE scenes lose their identity because the scenes' resampling (denominator limited to 64) shifts their period by up to 0.5 %; real cells hold 5 ms to 0.05 ppm. A period search would fix it.
- **No channel scan inside wide merged LMR boxes** (the P25 800 MHz case).
- **FM fixed-channel rule:** it labels station fragments and HD sidebands. A check that the box overlaps the station's occupied band would refine this.
- **UAT path B (judgement call):** one framed sync verifies when burst length, bit rate and deviation are all consistent. A lone sync never verifies (tested), but you may want ≥2 syncs strictly.
- **Not seen on air** (no transmitter in range): UAT, DECT, POCSAG, 802.15.4, ERT. ADS-B is below the floor at the bench.
- **Decoding not done:**
  - DMR: EMB / embedded LC, short LC, vendor CSBKs (Cap+ 0x3E seen on air).
  - P25: PDU data blocks, other LC opcodes, IMBE.
  - FLEX: long-address capcodes; sync-2 sourced for 1600/2 only.
  - UAT: FIS-B application data.
  - Mode S: DF0/4/5/16/20/21 address parity.
  - Zigbee NWK security; DECT encryption control and X-CRC; LTE extended CP and SIB1 (TDD tested on synthetic only); ERT IDM; RDS ODA.
- **GPU:** verifiers run on CuPy (parity tests pass). No stage-2/3 throughput benchmark was recorded.

### Catalog constants that proved wrong or needed a second source
- **P25:** the 64th NID bit is the DUID parity bit, not an overall parity bit. The catalog is wrong, and the legacy decoder rejected HDU / TSDU / TDULC NIDs on air because of it.
- **FLEX:** the FIW and data are the complement of the sync bits, sent LSB first (the legacy reading was wrong). The last 16 bits of Sync 1 are ~A6C6 on air, which resolves an unverified item.
- **ERT SCM+:** the CRC is sent inverted (residue 0x1D0F), not XORed with 0x1D0F. The SCM check spans bits 16–95.
- **BLE:** the unverified preamble rule is that the preamble's last bit differs from the access address's first bit (verified on air).
- **DMR:** the slot type is the (24,12,8) code shortened, so the minimum distance is 8, not 7. Sync `period_ms` values are per slot.
- **LTE:** TBCC taps 133/171/165 confirmed by srsRAN and on air.
- **UAT:** deviation ±312.5 kHz is consistent but measured at 220–350 kHz after filtering. Address qualifier 6 differs between the two dump978 forks.
- **Minimum SNRs:** the catalog's `min_snr_db` values are higher than measured, e.g. P25 and DMR catalog 9 dB, measured 5 dB.
