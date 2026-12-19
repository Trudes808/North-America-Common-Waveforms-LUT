# Phase 3E: wave-2 receiver engines and sequence generators (agent report, 2026-12-19)

Final report of the agent that did the work, as delivered.

## Phase 3e report: shared receiver engines and reference-sequence generators

All the engines are built and committed (8 commits) on `phase3e-wave2-engines` in `/home/sat3737/Documents/NACW-LUT-phase3e`. Nothing is pushed and no existing file was edited. The whole quick suite passes: **589 passed, 13 deselected** (245 before, 344 new). The 3GPP polar reliability table did not need a provisional stand-in: the real one is in and checked entry by entry against srsRAN.

**One process problem, already resolved.** The Agent calls blocked my own thread until the agents finished. So `nacw/core/seq` was written after the OFDM and DSSS/VSB agents had finished. They built their engines on the API contract and tested against stand-ins. I then wrote `seq` to that contract and ran their chain tests against it: all 31 pass with no changes on their side.

### Commits (oldest first)
- `6250111` `nacw/core/seq` (lfsr, zc, gold, lte, nr, wifi, atsc), plus `tests/engines/conftest.py` and `test_seq.py`
- `f555fd8` `fec/polar.py`
- `85f2ccf` `fec/convcode.py`
- `da019bb` `dsp/qam.py`, `dsp/afsk.py`
- `31cc98d` `dsp/ofdm_rx.py`
- `2652ab1` `dsp/dsss.py`, `dsp/vsb.py`
- `f460c10` `nacw/core/wifi/` (`lsig`, `sig`, `detect`, `dsss_plcp`, `mac`, `ies`, `_fields`)
- `1441ffe` `tools/bench_engines.py`

### Tests (`tests/engines`)
| Run | Result |
|---|---|
| With the GPU | 344 passed (316 NumPy + 28 GPU, each GPU test asserting CuPy == NumPy), 2.7 s |
| `NACW_TEST_GPU=0` | 316 passed, 28 skipped |

Per file (NumPy + GPU):

| File | NumPy | GPU |
|---|---|---|
| seq | 38 | 1 |
| polar | 45 | 3 |
| convcode + wifi | 90 | 5 |
| qam | 84 | 11 |
| afsk | 12 | 1 |
| ofdm_rx unit | 22 | 1 |
| ofdm_rx chains | 8 | 3 |
| dsss + vsb | 17 | 3 |

### Benchmark (`python tools/bench_engines.py`, GB10)
Another worktree's job held 7.5 GB of the GPU during the run. Our pool peaked under 0.9 GB, and nothing of mine is left running.

| Engine | Frame | B | NumPy ms | CuPy ms | Speed-up |
|---|---|---|---|---|---|
| Wi-Fi OFDM chain | 20-symbol PPDU | 64 / 256 | 8.5 / 24.5 | 3.9 / 3.8 | 2.2x / 6.5x |
| LTE subframe chain | 1.92 MSps | 64 / 256 | 26.8 / 109 | 5.9 / 12.2 | 4.6x / 9.0x |
| NR SSB chain | 7.68 MSps | 64 / 256 | 51.8 / 176 | 10.7 / 21.8 | 4.9x / 8.1x |
| 802.11b `rx_80211b` | 1 ms @ 22 MSps | 64 / 256 | 56 / 234 | 9.8 / 12.5 | 5.8x / 19x |
| VSB front end | 2.1 ms @ 12.5 MSps | 64 / 256 | 164 / 768 | 18.4 / 44.7 | 8.9x / 17x |
| AFSK (SAME) | 0.5 s @ 24 kHz | 64 / 256 | 34 / 137 | 3.7 / 16.2 | 9.3x / 8.4x |
| 64-QAM soft demap | 4096 symbols | 64 / 256 | 4.9 / 38 | 0.7 / 4.5 | 7.1x / 8.5x |
| PBCH polar SCL-8 | 864 LLRs | 64 / 256 | 6.0 / 19.2 | 17.9 / 18.0 | 0.3x / 1.1x |
| BCC encode + 64-QAM 3/4 LLR | 1500 octets | 64 / 256 | 2.2 / 10.4 | 0.27 / 0.97 | 8.3x / 11x |
| CRS generation | 40 symbols, 100 RB | 64 / 256 | 4.0 / 10.1 | 7.1 / 8.7 | 0.6x / 1.2x |

Polar and CRS generation are bound by kernel launches on the GPU: the polar decoder costs about 18 ms whatever the batch size, so it only wins at large batches. The small Wi-Fi field parsers cost about 0.3–1 ms on CuPy against under 0.3 ms on NumPy. Parse SIG bits wherever they already are.

### Constants taken from the catalog, and how each was checked

**Checked by a property test or a second source:**
- **LTE PSS** (roots 25 / 29 / 34, the two-part formula): equals ZC-63 with the middle element removed; has the CAZAC properties; 34 is the conjugate of 29; srsRAN `pss.c` uses the same roots.
- **LTE SSS:** equals a transcription of srsRAN `gen_sss.c` for 10 PCIs, both subframes. All 168 (m0, m1) pairs are distinct and all 1008 sequences are distinct.
- **LTE CRS** (c_init, v, k): equals a transcription of srsRAN `refsignal_dl.c`. The m' = m + 110 − N_RB offset is not in the catalog; it comes from srsRAN (`MAX_PRB` = 110).
- **Gold c(n)** (polynomials, Nc = 1600): same definition as srsRAN `sequence.c`. The batched GF(2) implementation equals a direct loop.
- **NR PSS and SSS:** equal transcriptions of srsRAN `pss_nr.c` / `sss_nr.c`. The x, x0, x1 sequences are m-sequences, and the three PSS shifts have periodic cross-correlation −1.
- **NR PBCH DM-RS** (c_init, i_SSB', mapping order): equals a transcription of srsRAN `dmrs_pbch.c`.
- **Wi-Fi L-STF and L-LTF:** the first 17 time samples match IEEE 802.11 Annex I to 3 decimals, and the 16 / 64-sample periodicity holds.
- **Wi-Fi pilot polarity:** three-way agreement between the catalog list, the scrambler started from all ones, and the published 17.3.5.5 sequence. This also verifies the x^7 + x^4 + 1 scrambler.
- **Barker-11:** sidelobes ≤ 1.
- **ATSC PN511 and PN63:** the stated generator reproduces the catalog hex / bits exactly (the preload is the register written last-output-first), and both are m-sequences.
- **Polar tables** (reliability Q 1024, P(i), CRC interleaver 164, G(j)): checked against srsRAN; Sionna's 5G polar reference vectors reproduce bit for bit; the partial-order and distributed-CRC properties hold.
- **CRC-24C:** catalog, confirmed by Sionna.
- **LTE TBCC 133 / 171 / 165** (catalog marks it unverified): equals the srsRAN `convcoder.c` encoder.
- **Rate-matching permutation:** equals srsRAN `rm_conv`.
- **802.11 coding:** BCC, puncturing 2/3, 3/4, 5/6, non-HT interleaver and 20 MHz HT interleaver equal gr-ieee802-11 and cloud9477.
- **802.11 signalling fields:** L-SIG RATE codes and the HT-SIG / VHT-SIG-A layout and CRC-8 equal cloud9477.
- **802.11b PLCP** CRC-16 and SFD 0xF3A0: equal `wifi_dsss_rx.m`.
- **Catalog unverified items now resolved from Linux `ieee80211.h`:** Privacy bit b4; RSN CCMP-128 = 4, PSK = 2, SAE = 8, OWE = 18; P2P OUI type 9. cloud9477 also resolves "Group ID 0 / 63 means SU". Worth updating the catalog's UNVERIFIED list.
- **QAM, pi/2-BPSK, QBPSK and DPSK tables** (none are in the catalog): checked against gr-ieee802-11, cloud9477, srsRAN / srsRAN_Project and the Bluetooth Core 6.0 HTML.
- **NR CP formula:** at 15 kHz it reproduces LTE's 2048 / 144 / 160, a cross-check of both.
- **VSB RRC:** a property test confirms the filter pair is ISI-free. This checks the construction, not the 0.1152 value.

**Copied only (no independent check):**
- ATSC: field-sync layout (mode-word position, 92 reserved + 12 precode), symbol-rate formula, roll-off 0.1152, pilot-offset formula.
- LTE: FFT size per bandwidth (an implementation choice), MIB CRC masks, PCFICH CFI codewords.
- LTE CRS ports 2/3 v-rule: from srsRAN only.
- Wi-Fi: SIFS / slot per bandwidth and the 10 / 5 MHz clocked variants.
- HE-SIG-A and U-SIG field layouts: round-trip tests only.
- 802.11b short SFD 0x05CF: verified only by being the time-reverse of the long SFD.
- 802.11b DQPSK table: confirmed only through its use in CCK; no public 2 Mbit/s Barker implementation found.
- `NR_PBCH_J_OF_ABAR`: from srsRAN only.
- SAME / Bell 202 parameters: used as given.

### Left out, and why
- **Polar reliability table:** not left out (see above).
- **Polar:** parity-check bits (n_PC = 3) are not implemented. DCI CRC with RNTI masking is only a hook, untested against a vector. For puncturing with E < 3N/4 I followed OAI / Sionna; srsRAN freezes one extra index there, and there is no test vector for that branch.
- **HE-SIG-A and U-SIG CRC-4 checks:** no second source; the parsers return the CRC bits raw with `crc_checked=False`.
- **HT / VHT interleaver:** 40 / 80 / 160 MHz and 3 or more streams need explicit parameters (unverified values).
- **Other unverified fields:** HE MU A2 bits beyond TXOP / number of LTFs; AWDL TLVs; VHT-SIG-B; A-MPDU delimiters.
- **802.11b:** preamble scrambler seeds (unverified; not needed by the self-synchronising descrambler) and CCK 5.5 / 11 Mbit/s.
- **VSB:** equaliser, trellis and RS decoding.
- **AFSK:** handles one burst per row; no HDLC and no 2-of-3 SAME vote.
- **QAM:** no 1024- or 4096-QAM.
- **Wi-Fi format detector:** QBPSK-then-BPSK returns UNKNOWN (the catalog and MathWorks rules disagree; the HT-SIG CRC settles it). It also returns three ambiguous classes: `HE_SU_OR_TB`, `HE_MU_OR_ER_SU`, `EHT_OR_UHR`.

### API notes for the waveform-file authors
Arrays are `(..., N)` on NumPy or CuPy; bits are uint8 0/1 in transmission order; LLR = log P(0)/P(1), so positive means 0.

- **`seq`:** `from nacw.core.seq import lte, nr, wifi, atsc, gold, zc, lfsr`; pass `xp=cupy` (or an array) to get device arrays, which are cached and must not be modified in place. Identities can be arrays, giving a leading batch axis.
  - `lte.pss / sss / sss_all / crs(pci, ns, l, n_rb, port) -> (values, k)`, `k_to_bin`, `place`, `numerology(n_rb)`
  - `nr.pss / sss / sss_all / pbch_dmrs(pci, i_bar)`, `pbch_dmrs_positions / pbch_data_positions(pci) -> (l, k)`, `ssb_grid`, `ssb_bin`, `numerology(scs, fs)`
  - `wifi.lstf_time / lltf_time / lltf_freq / pilots(n, first) / scrambler_sequence(seed, n) / descramble_ofdm(bits) -> (bits, state) / barker11 / (de)scramble_selfsync`
  - `atsc.pn511 / pn63 / field_sync_segment(field) -> (levels, known)`
  - `gold.gold_c(c_init, n, offset)`, `gold.qpsk`
- **`dsp/ofdm_rx`:** all CP lengths, bins and templates are arguments.
  - `cp_sync`; `repeat_sync` (Schmidl-Cox); `lag_cfo`; `fine_sync(x, templates (T, L), shifts=…)` for joint timing and integer CFO, giving `per_hyp` and `second` as verification margins
  - `extract_symbols(x, start, n_sym, nfft, cp, cfo_hz, fs, backoff, used_bins) -> (grid, valid)`
  - `channel_from_training`; `channel_from_pilots`; `equalize(..., "zf" | "mmse") -> (x, nvar)`, where `nvar` feeds `qam.demap_soft`
  - `track_common_phase`; `reference_quality` / `match_sequences` / `pilot_coherence` for stage-2 statistics
  - `tests/engines/test_ofdm_rx_chains.py` (`wifi_rx`, `lte_rx`, `nr_rx`) are working end-to-end recipes.
- **`dsp/qam`:**
  - `map_bits / demap_soft / demap_hard(y, scheme, order="ieee80211" | "3gpp", noise_var)`
  - `map_pi2_bpsk / demap_pi2_bpsk(i0)`
  - `qbpsk_metric(y, sc)`: positive means QBPSK
  - `diff_detect`, `dpsk_hard / dpsk_soft(z, table)` with tables `80211b_dbpsk`, `80211b_dqpsk`, `bt_edr_pi4dqpsk`, `bt_edr_8dpsk`
- **`dsp/dsss`:** `code_template` + `despread(x, template)` returns a `DsssTrack` (symbols, times, chip_rate_ppm, pmr, snr_db). `rx_80211b(x, fs)` takes one PPDU per row with CFO under 250 kHz and returns SFD, preamble type, header + `crc_ok`, payload bits / LLR, CFO and SNR. Payload bits go to `wifi.mac` for the FCS.
- **`dsp/vsb`:** `vsb_front_end(x, fs, f_center)` gives `pilot_offset_hz`, `comb_z`, `pn511_corr`, `field_parity`, `pn511_psr_db`, the echo profile and segment-aligned `symbols`. Use `fe.fs2`, not an exact 2·fsym. Needs ≥ 0.4 ms for segment timing and a full field (24.2 ms) to be sure of a field sync.
- **`dsp/afsk`:** `afsk_demod(audio, fs, mark, space, baud, track=True)` returns `AfskBits` (soft, bits, count, baud, eye). The caller makes the discriminator / envelope audio and cuts one burst per row. `find_preamble` and `bytes_lsb_first` handle SAME framing.
- **`fec/polar`:**
  - `encode_pbch(a32)` takes the payload already G-interleaved and 7.1.2-scrambled.
  - `decode_pbch(llr864, L=8) -> (bits, ok, metric)` expects LLRs with the 38.211 scrambling already removed; descramble the output, then call `pbch_payload_deinterleave(…, abar_order=True)`.
  - The general forms `polar_encode` / `polar_decode` accept a `check=` hook for DCI.
- **`fec/convcode`:**
  - `bcc_encode`; `puncture` / `depuncture`; `wifi_(de)interleave`; `ht_(de)interleave`; `wifi_coded_llr`
  - SIG chains: `encode_lsig_bits` / `lsig_coded_llr` (24 → 48 bits). HT-SIG and VHT-SIG-A use `encode_sig2_bits` / `sig2_coded_llr`, with 48 bits coded as one BCC block over 2 symbols (not two independent halves, as my brief to that agent had said; the agent caught this).
  - LTE: `lte_tbcc_encode`, `lte_conv_rate_match` / `dematch`, `lte_pbch_encode` / `lte_pbch_dematch` (1920 → 120).
  - No Viterbi here: that belongs to the other agent's `viterbi.py`.
- **`wifi`:**
  - `lsig_pack / lsig_parse`, `ppdu_duration_us`
  - `htsig_* / vhtsiga_* / hesiga_*_parse / usig_parse`, `crc8_sig_ok`
  - `detect_format(rate, length, parity_ok, rlsig, q1, q2, …)` returns codes; names are in `FORMAT_NAMES`
  - `dsss_plcp.plcp_header_pack / parse`
  - `mac.parse_frame(bytes) -> ParsedFrame` (status, header, kind incl. awdl / nan / p2p, security PN / key id); `crc32_ieee` / `fcs_ok_batch`
  - `ies.parse_elements`. Nothing raises on malformed frames.

### Other findings
- `resample.fft_resample` at awkward lengths falls back to Bluestein and is about 3x slower (for example 46672 = 16·2917); choose 7-smooth lengths.
- Scratch, including the downloaded reference sources and the cross-check scripts: `/tmp/claude-1072903897/s/319337503655/scratchpad/phase3e/`.
