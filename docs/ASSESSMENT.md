# Assessment: status and architecture of the LUT classifier

2026-12-19, at the point where the classifier left ARGUS-RFAI-Dataset (commit `b9ca17c`, branch
`lut_classification_experiment`) and became this repository. Everything below was read from the code or
measured on the GB10 box that day; nothing is carried over from the November notes without a rerun.

## 1. Verdict

The classifier works and its accuracy claims reproduce. It is a careful first version of stage 1, a
partial stage 3, and no stage 2. It is not yet a library, it does not use the GPU, and it cannot be
plugged into ARGUS: it runs offline, after the detector, on files.

| Goal | Where it stands |
|---|---|
| ELINT-style look-up that proposes candidates | **Done and tested** for 76 library entries. Zero wrong labels on the synthetic set; zero band-inconsistent labels on 6292 real tracks. |
| Second stage that verifies a candidate's signature | **Does not exist as a stage.** Sync-word searches live inside the decoders, so nothing is reported when a sync is found and the decode then fails, and nothing is shared with the look-up. |
| Demodulator per waveform | **12 protocols** (ADS-B, RDS, BLE advertising, LTE cell identity, POCSAG, FLEX, ERT, P25, DMR, DECT, 802.15.4, UAT) serving 20 of the 76 entries. No Wi-Fi, NR, Bluetooth BR/EDR, AIS, ACARS, ATSC, LoRa, NXDN, Z-Wave. |
| Certain when a decode passes | A pass sets confidence 0.97 (0.86 for a sync-only result) and the label keeps its `~`. There is no notion of how strong the passed check was. |
| Reports encrypted payloads | **Not at all.** No decoder reads an encryption indicator. |
| GPU native | **None.** NumPy / SciPy on one core, one track at a time. |
| ARGUS plug-in | **None.** ARGUS hands classifiers a `SnippetBatchMessage` with the IQ on the GPU; this code reads `.sigmf-data` files and detector output folders from disk. |
| One folder per stage, one file per waveform | Nine flat scripts; the twelve decoders and their encoders share one 1939-line file; the library is two YAML files merged at load. |

## 2. What is in the repository

All Python, 9.9k lines, written 2026-11-09 to 2026-11-17 (three commits, history kept).

| File (as extracted) | Lines | Role |
|---|---|---|
| `common_ota_waveforms_manifest_usa.yaml` | 1075 | 55 entries: bands, rasters, box widths, temporal class, tiers, sweep looks |
| `lut_library_usa.yaml` | 1177 | Descriptor layer over the manifest plus 21 new entries: modulation, rates, OFDM numerology, timing, tones, hop, variants, synth recipes, sources |
| `manifest_io.py` | 291 | Loads and merges the two YAML files; also holds the ARGUS detector's frame geometry and USRP rate snapping |
| `common_waveforms_look_up.py` | 1167 | v1: regions to tracks, PSD features, band / width / raster / temporal score, decision, the spur-comb pass, three input readers, label writer, CLI |
| `measure_descriptors.py` | 927 | The signal descriptor word (SDW): band extraction, envelopes at four time scales, periodicities, OFDM cyclic-prefix correlation, symbol-rate lines, modulation class, FM / AM tones, HD sidebands, band-level hop and ACK statistics |
| `lut_classify.py` | 956 | v2: fifteen descriptor field tests, confidence combination, decision rules, variant choice, decode orchestration, second label writer, CLI |
| `decode_waveforms.py` | 1939 | Twelve decoders, their frame encoders (for the synthetic scenes), CRC / BCH helpers, the carrier-candidate rules and the `attempt()` entry point |
| `synth_modulators.py`, `synth_lut_scenes.py` | 395 + 743 | Modulators and 30 scene recipes that generate a capture per entry from its own descriptor |
| `collect_common_waveforms.py` | 598 | USRP sweep collector driven by the manifest |
| `plot_look_up_overlays.py` | 441 | Waterfall figures with boxes and labels |
| `tests/*` | 1.5k | Seven test and evaluation scripts, two shell drivers |

Left in ARGUS-RFAI-Dataset: `n320_stress_matrix/` (the record of how the published stress captures were made).

## 3. Does it still work? Baseline rerun, 2026-12-19

Fresh venv (Python 3.12, NumPy 2.5, SciPy 1.18), unchanged code.

| Test | November notes | Today |
|---|---|---|
| `test_measure_synthetic.py --snr 20` | 17 / 17 | **17 / 17** (35 s) |
| `test_decode_synthetic.py` | 46 / 48 | **46 / 48** (4 s; RDS and P25 fail at 10 dB, as before) |
| `test_comb_pass.py` | 61 / 61 | **61 / 61** |
| `test_look_up_synthetic.py` | recall 0.716, mislabel 0.004 | **0.716, 0.004** |
| `test_lut_synthetic.py --draws 3 --attempt-decode` | 166 exact / 3 parent / 20 signal / 0 wrong; 47 of 57 decoded | **166 / 3 / 20 / 0; 47 of 57 decoded** (24 min 47 s for 189 one-second captures) |

Two things about the real-capture results do **not** carry over to this machine without a fix:

1. **The detector output points at a folder that no longer exists.** `preprocess_summary.json` in every
   `*_preprocessed_*` folder records `dataset_dir: /home/<detector host account>/Datasets/...` (the account of the
   old machine). `regions_from_preprocessed` finds no recording there, sets `data_path = None`, and the
   run silently degrades to band-only scoring: no descriptor measurement, no decode, no error. The
   recordings are at `/srv/shared/Datasets/ARGUS/OOD_captures/`. There is no option to say so.
2. **Batch b's recordings were merged into batch a's folder** in the restore (`lut_sweep_2026-11-10_b/`
   is empty; its 13 looks sit in `lut_sweep_2026-11-10/`). Harmless once the reader searches a data root.

The mask-array path (`--masks M12S` on the N320 stress set) is unaffected and runs today.

## 4. Architecture as found

```
detector output on disk                              capture on disk (.sigmf-data, wideband)
(snippet annotations | SigMF | mask arrays)                    |
        |                                                      |
        v                                                      v
  regions -> tracks (v1) --------------------------> CaptureIQ.extract()   overlap-save FFT, per track, twice
        |                                                      |
        |                                          measure_track()  SDW: ~15 measurements, NumPy, serial
        v                                                      |
  score_entry() x 76 entries (v1: band, width, raster, temporal, PSD shape)
        |                                                      |
        +-----------------> descriptor_score()  15 field tests, verified / contradicting / unmeasured
                                   |
                            decide_v2()   thresholds, required fields, margins, tie rules, variants
                                   |
                            comb_pass()   cross-track receiver-spur detection, then decide again
                                   |
                (--attempt-decode) apply_decode() -> decode_waveforms.attempt() -> one of 12 decoders
                                   |
              lut_regions.csv, sdw_<capture>.json, labels written into the snippet annotations
```

What is sound and should be kept:

- **The evidence model.** Every descriptor field is verified, contradicting or unmeasured; unmeasured is
  neutral; contradictions are scaled by SNR. This is what holds false labels at zero and it maps directly
  onto a three-stage cascade.
- **The weak / strong field split.** Modulation class, deviation, duty, burst length and a carrier line
  can never carry a label in a shared band on their own. Found the hard way (an OOK remote labelled
  amateur) and cheap to keep.
- **Decoders end in a check that noise cannot pass**, and every decoder has an encoder, so each one is
  tested by round trip.
- **The library is data with sources.** Every number names the standard it came from.
- **The cross-track comb pass** and the capture-edge / whole-band guards: receiver artefacts and detector
  fills are named or refused before a band label can claim them.

What gets in the way of the goal:

1. **No stage boundary between verification and decoding.** `decode_p25` finds the 48-bit frame sync,
   then tries the NID; if the BCH fails the sync finding is lost. A found sync word at the right spacing
   is strong evidence on its own and is exactly what the second stage should report.
2. **The unit of work is a track in a file, not an emission in memory.** `measure_track` and every decoder
   take a `CaptureIQ` (a memory-mapped file) and call `extract()` themselves. ARGUS delivers the opposite:
   short per-detection snippets already cut, filtered and decimated, on the device.
3. **Serial and CPU-bound by construction.** Per-track Python loops, per-burst Python loops inside them,
   `np.median` called a million times, SciPy Welch per measurement (section 5).
4. **Stage-3 identity is split across three places**: the `REGISTRY` dict, `DECODER_FN` lambdas and the
   `decode:` lists in the YAML. Adding a decoder means editing all three inside a 1939-line file.
5. **The library is keyed by band context, not by waveform.** `cell_700_dl` is "whatever is in the 700 MHz
   downlink"; LTE and NR are variants of it, and the LTE numerology is repeated in eleven entries.
   Verifiers and demodulators belong to an air interface (LTE downlink, P25 phase 1), which today has no
   name of its own.
6. **Duplicated plumbing.** v1 and v2 each have `run_capture`, `write_labels`, `_gauss`, a CLI. Modules
   find each other with `sys.path.insert`; nothing is importable from outside the folder.
7. **ARGUS's detector geometry is baked into `manifest_io`** (frame length, FFT size per rate, 1024
   columns). It belongs in the ARGUS adapter.
8. **Caps that hide work.** 600 tracks measured and 400 decoded per capture, 64 M samples analysed per
   track (0.26 s of a 245.76 MSps capture). Reasonable for a CPU experiment; they are throughput limits,
   and should be stated as budgets.
9. **The tests are scripts that print.** No assertion-based suite, no CI, no negative tests per decoder
   (a decoder is never shown another waveform or noise to count false passes).

Correctness notes from reading the code (none changes a reported number; each matters once a decode means
"certain"):

- **LTE "decode" is a repeated PSS/SSS identity with no CRC.** It is reported as a full pass. Under a rule
  that a pass is certain, it should count as verified until the MIB passes its CRC-16.
- **DMR and UAT are sync-only and are not reliably marked `weak`.** DMR with three or more syncs (or two at
  a 30 / 60 ms spacing) and UAT with two or more come back as full passes: confidence 0.97, and the decode
  search stops there, with no integrity check behind either. They need a real one (DMR slot type Golay +
  CACH, UAT Reed-Solomon) before they can confirm anything. (Found in the phase 0 review; an earlier
  version of this note said they were correctly marked.)
- **A CRC-16 pass is searched over many alignments.** With thousands of candidate positions per track, a
  single 16-bit pass is not proof. ERT's SCM already requires the BCH and a plausible id; the others
  should count check bits net of the number of alignments tried.

## 5. Where the time goes

One N320 stress capture (`fm_broadcast_69-119MHz_wide`, 1 s at 50 MSps, M12-S masks, 137 tracks,
decoders on), CPU, with another job running: **73.9 s, 0.53 s per track.** Seventy times slower than the
signal arrives.

| Part | Share | Why | What it becomes on the GPU |
|---|---|---|---|
| `detect_bursts` (envelope, thresholds, burst edges; four scales) | 45 % | Python loop over bursts, a median per burst | One smoothing pass plus edge detection on the whole batch; per-burst statistics by segment reduction |
| Welch PSDs | 23 % | `scipy.signal.welch` called 8 times per track | One batched FFT per bucket of emissions |
| OFDM cyclic-prefix correlation | 13 % | FFT autocorrelation per track | Batched FFT |
| Symbol-rate lines (abs², y², y⁴, frequency transitions) | 12 % | Four long FFTs per track | Batched FFT |
| Band extraction | 6 % | Overlap-save FFT per track, twice | A channelizer shared by all tracks of a capture; free in ARGUS (the snipper already did it) |
| Matching, decisions, comb pass | 1 % | Dictionaries and floats | Stays on the CPU |
| Decoders | under 1 % here | No decodable signal in this look | Batched correlation and demodulation per waveform |

Every heavy part is FFTs, filters and reductions over arrays: the work the GPU is for. Nothing in stage 1
needs an algorithm change to move, only batching (emissions bucketed by length) and the removal of the
per-burst loops. CuPy 14.3 runs on this box (CUDA 13, aarch64): FFT, `cupyx.scipy.signal` and raw CUDA
kernels were checked.

## 6. What ARGUS expects of a classifier

From `Holohub-Signal-Detection/applications/usrp_wideband_signal_detection` (README section 9,
`signal_snip_types.hpp`, `main.cpp`):

- The snipper emits a `SnippetBatchMessage` on `snippets_out`, one batch per detector frame and channel.
  Each `SignalSnippet` holds its IQ **on the device** (`device_iq`, interleaved float32, pooled and
  reference counted), `n_iq`, `sample_rate_hz`, `center_freq_hz`, `orig_sample_start` / `orig_sample_count`
  at `orig_sample_rate_hz`, and annotations with absolute `freq_lower_hz` / `freq_upper_hz` and a `label`
  (`waveform_detection` until someone classifies it).
- In `frequency` mode (the configured one) each snippet is one detection already shifted to 0 Hz, low-passed
  to its width and decimated to that width plus 25 %.
- A classifier is an operator with `spec.input<SnippetBatchMessage>("in")`, added next to the file sink with
  `add_flow(snipper, classifier, {{"snippets_out", "in"}})`, configured from a `signal_classifier` block.
  None exists yet; the demo classifies out of process, from the snippets the sink writes to disk.

What that means for this code:

| ARGUS gives | The classifier needs | Gap |
|---|---|---|
| Device pointer + length per snippet | An array | CuPy wraps a device pointer without a copy; the stages must accept device arrays |
| One snippet per detection per frame (21 ms frames) | Up to a second of one emitter for RDS, FLEX, beacons, a 40 ms LTE MIB | A tracker that joins snippets of one emitter by `orig_sample_start`, and decoders that accept evidence in pieces |
| The band the detector drew, plus 25 % | Sometimes more (a box narrower than the signal) or a different centre (a merged box over three carriers) | Sub-band extraction inside a snippet when the box covers it; "not enough span" as a normal answer when it does not |
| No noise reference outside the box | A noise floor for SNR and thresholds | Take the floor from time gaps, the detector, or a per-frame noise estimate |
| No view of the other detections in the frame | Hop statistics, ACK pairs, the comb pass | Band-level state kept by the classifier across the batch and across frames |
| A `label` string per annotation | Label, level, confidence, decoded fields, payload state | An output message for the sink and the dashboard, beyond the label string |

## 7. Coverage

- 76 library entries: 25 tier A, 38 tier B, 13 tier C (informational, never labelled).
- 63 have a synthetic recipe.
- 20 have a decoder behind them (12 protocols).
- 0 have a separate verifier.
- Real captures on this machine: 61 N320 sweep looks (1 s each, 5 to 200 MSps), the 30-capture N320 stress
  set with masks from nine detector models, eleven 400 MHz-wide X410 looks at 491.52 MSps with detector
  output in two geometries.

The waveform table in `PLAN.md` sets these against everything that is on the air in North America.
