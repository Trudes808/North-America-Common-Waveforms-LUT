# North-America-Common-Waveforms-LUT

Identify the common wireless waveforms in a wideband capture, then prove it.

The aim, in the owner's words: a classifier used "either on live or already captured data in a fast manner to provide some confidence about what waveforms are seen in the scenes".
A region that matches known parameters is likely that waveform; one that demodulates, at least partially, is confirmed. That goes into the signal detection annotation as a soft or a hard label.
It is "done in a traditional dsp fashion rather than a ML approach so that we can also leave unknown signals detected as unknown signal", and it is GPU-optimised from 10 MSps to wideband rates.

A detector (ARGUS, or any tool that draws boxes on a spectrogram) says *there is a signal here*. This
library says what it is, in three stages of rising cost and rising certainty:

| Stage | Folder | Question | Result |
|---|---|---|---|
| 1. Look-up | [`nacw/stage1_lut/`](nacw/stage1_lut/) | Which known waveforms have these parameters in this band? | candidates |
| 2. Signature verification | [`nacw/stage2_verify/`](nacw/stage2_verify/) | Does it carry that waveform's sync word, pilots, rates and timing? | verified |
| 3. Demodulation | [`nacw/stage3_demod/`](nacw/stage3_demod/) | Does it decode, and does the integrity check pass? | **confirmed** (at least 24 bits jointly from the structure stage 2 located and a check of demodulated bits, net of everything tried, of which the check alone gives at least 12 (in most waveforms 16 or more)), with the open fields and the state of the payload (clear, encrypted, proprietary) |

So a region has one of four levels: **detected** (the detector's box, `signal`), **candidate** (a best guess, `~name`), **verified** (`~name`) and **confirmed** (`name`, the hard label).

**99 waveform ids** have all three stages and a test transmitter. [`docs/WAVEFORM_STATUS.md`](docs/WAVEFORM_STATUS.md) lists them, generated from the code: what each stage
tests, the highest level each id can reach and why, what is pinned of it, and every label.

Stage 1 is an ELINT-style library match: a signal descriptor word is measured from the IQ of each
detection (band, width, modulation class, symbol rate, OFDM numerology, burst and frame timing, tones)
and scored against records taken from the open standards. Stages 2 and 3 are per waveform. A waveform is
one id used as a file name in every stage folder, so the code for a single waveform is easy to find and to
lift out:

```
nacw/stage1_lut/waveforms/<id>.yaml     the record
nacw/stage2_verify/waveforms/<id>.py    its signature
nacw/stage3_demod/waveforms/<id>.py     its receiver
nacw/synth/waveforms/<id>.py            a reference transmitter for the tests
```

The same code runs on NumPy and, through CuPy, on the GPU, including directly on device memory handed
over by ARGUS's signal snipper.

**Scope today: the United States**, every site type (indoor, outdoor, coastal, airports, rail, ranges,
venues, tower sites) and everything that arrives from space. Canada and Mexico, and anything below 20 MHz, are paused.

## Two modes

- **File** (`nacw classify`): every detection of a recording is taken through the stages, without a time budget, and every waveform the library knows
  that a box could be is asked before the box is left open; each box, and each emitter found under one, gets a label of its own in the SigMF metadata.
  `--quick` stops at the first answers.
- **Live** (`nacw live` replays recordings through the same loop; behind ARGUS: [`docs/ARGUS_BRIDGE.md`](docs/ARGUS_BRIDGE.md)): channels are labelled, not packets. A ledger
  keeps what was found on each channel, and work inside a time budget goes to what it cannot explain yet.

## Where things are

| | |
|---|---|
| [`docs/WAVEFORM_STATUS.md`](docs/WAVEFORM_STATUS.md) | Status of every waveform and the list of labels (`python -m tools.waveform_status` writes it) |
| [`docs/PLAN.md`](docs/PLAN.md) | The plan, architecture, phases, what was built when, what is owed |
| [`docs/US_WAVEFORM_MAP.md`](docs/US_WAVEFORM_MAP.md) | Every waveform to expect at a US site; the ones built are marked |
| [`docs/ANNOTATIONS.md`](docs/ANNOTATIONS.md) | What is written into SigMF metadata: every field, the schema, examples |
| [`docs/ASSESSMENT.md`](docs/ASSESSMENT.md) | State of the code when it left ARGUS-RFAI-Dataset (2026-12-19) |
| [`docs/catalog/`](docs/catalog/) | Sourced research records behind the waveform map |
| [`docs/history/`](docs/history/) | The November 2026 experiment notes and the original README |
| `nacw/core/` | Contracts (`types.py`), NumPy / CuPy backend, shared DSP and FEC, capture and SigMF readers |
| `nacw/pipeline/` | The cascade and the confidence rules |
| `nacw/integrations/argus/` | The ARGUS adapter |
| `tools/` | Sweep collector, figures, evaluations |

## Setup

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev]"            # CPU
uv pip install --python .venv/bin/python -e ".[dev,gpu]"        # + CuPy for CUDA 13 (cupy-cuda12x on CUDA 12)
```

## Tests

```bash
.venv/bin/python -m pytest -q                                                       # the fast set (more than an hour on one CPU core)
NACW_BACKEND=numpy NACW_TEST_GPU=0 .venv/bin/python -m pytest -q                    # the same without the GPU
.venv/bin/python -m pytest -q -m "slow or data"                                     # synthetic captures end to end, negative sets, recordings
```

Tests on recordings look for them under `NACW_DATA` and are skipped where there are none.

## Quick start: label one recording

The recording needs detections: annotations with frequency edges in its `.sigmf-meta`, or a detector's mask arrays (`--masks <model>`). This library has
no detector of its own.

```bash
.venv/bin/nacw classify my_look.sigmf-meta --report-dir out                     # every detection, every possibility; out/run.json says what was asked
ls out/annotated/                                                               # my_look.sigmf-meta: the labels, one annotation per detection or emission
.venv/bin/nacw check-annotations out/annotated                                  # keeps to the schema? how many unknown, soft, hard?
```

How long: sixteen recordings of 0.5 to 1 s at 12.5 to 200 MSps take 8 minutes on a GPU, 6 with `--quick`; on a CPU alone a crowded band takes many minutes a second of recording.
`--quick --attempt-decode` stops at the first answers (the waveforms the look-up proposes for each box, and the search for stations, cells and channels), and
`--time-budget 300` asks nothing further once 300 s have gone into a recording and lists what was left.

The input is not changed. Put `out/annotated/my_look.sigmf-meta` beside the samples under the recording's name to open both in a SigMF viewer, or use `--in-place`
to have the labels written into the input. In each annotation `core:label` is the name, `nacw:label_type` says `unknown`, `soft` or `hard`, `nacw:basis` where the label comes
from, and `nacw:source` tells the detector's boxes from the regions the tool added. All fields: [`docs/ANNOTATIONS.md`](docs/ANNOTATIONS.md).
A detector box that is clearly too wide for what was decoded in it gives way to one box per emission, with the emission's own start, stop and band edges (`--no-tighten` keeps the detector's).

`classify` writes into a dataset only with `--in-place`; `nacw lookup` still does so unless `--no-write` is given.

## Origin

Split on 2026-12-19, with history, from `DataCollectionScripts/` of
[ARGUS-RFAI-Dataset](https://github.com/Trudes808/ARGUS-RFAI-Dataset) (last commit there that contains this
code: `b9ca17c`). The detector it is built to follow is in
[Holohub-Signal-Detection](https://github.com/Trudes808/Holohub-Signal-Detection).
