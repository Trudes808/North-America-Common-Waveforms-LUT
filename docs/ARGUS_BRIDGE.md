# The classifier behind ARGUS

ARGUS is the Holohub application `usrp_wideband_signal_detection`: detector mask, signal snipper, file sink. This page says how the live loop of this
repository runs on what ARGUS hands a classifier, how to run each tier, what comes out, and what a change on the ARGUS side would buy.
Measurements: `docs/dev/reports/2026-12-23_phase4a_argus_plugin.md`.

## What ARGUS hands over

`SnippetBatchMessage`: for every detection of a frame a `SignalSnippet`, whose samples lie on the GPU, with its own rate and centre, its place in the full-rate stream,
and annotations (the detection's band edges; the label is the detector's and is never read as a classification). Two modes:

- **frequency** (the live configurations): one snippet per detection, moved to 0 Hz, low-passed and decimated to about 1.25 times the box.
- **time_only**: the whole band at the full rate while anything is on, with one annotation per detection.

There is no wide recording behind it. The loop needs one, because it searches channels, not boxes. `integrations/argus/stream.py` puts the snippets back at
their place in time and frequency and presents the result as a recording; the loop itself is unchanged.

- Frames of one emitter join in phase, so a search may use as many frames as are held (`--hold-s`).
- What was not delivered is **noise at the measured floor, never zeros**: decoders find perfect frames in zeros.
- What a neighbour folds into a snippet is left out (below).
- The times of the boxes in a time-only snippet are measured again (`on_times.py`): the message drops them.

## Tier 0: beside ARGUS, on the sink's files

How the demo runs its classifier today. Nothing in ARGUS changes.

```
nacw argus-follow <sigmf_file_sink.output_dir> --out <folder> --center-hz 2.437e9 \
     [--warm-up-rate 100e6] [--metrics-out <decode_metrics_json>] [--ledger-in <folder>/ledger.json]
```

`--center-hz` is the tuned centre: a frequency-mode snippet does not carry it. Without it a centre is guessed that holds every box. `--oversample-percent`,
`--margin-hz` and `--fir-taps` repeat the `signal_snipper:` settings when they are not the defaults (with `USRP_SNIP_ADDITIVE_GUARD_HZ=10e6`:
`--margin-hz 10e6 --oversample-percent 0`).

| File in `--out` | What it is |
|---|---|
| `ledger.json`, `ledger.csv` | what is on each channel; replaced as a whole when it changed |
| `labels.jsonl` | one line per label when it is given, another whenever it changes; the last line for a (file, annotation) holds |
| `labels/<file>.sigmf-meta` | the sink's annotations as SigMF with the label in `core:label` and the rest in `nacw:*`, for a labelling tool; the sink's own files are never written. The fields are file mode's: [`ANNOTATIONS.md`](ANNOTATIONS.md) |
| `state.json` | how far the folder was read: `--ledger-in` goes on from there |
| `summary.json` | counts and latencies |

`--metrics-out` writes the file the dashboard polls (`rt_metrics.json`), in its format: up to 16 markers, one per channel seen last, green when the channel is confirmed. The
dashboard has colours for its own classes only; `--marker v1` or `v2` writes those class names instead of the label.

`tools/argus_replay_sink.py` makes a recorded sink folder appear again with symbolic links, at the pace of the radio or faster; `tools/evaluate_argus_follow.py` measures with it.

## Tier 1: inside the graph

Python side, for any caller that holds device buffers:

```python
from nacw.integrations import argus
argus.configure(center_hz=2437e6, budget_fraction=0.3)   # once
r = argus.classify_batch(batch)                          # never waits: what the ledger can say now
argus.updates()                                          # labels given earlier that have changed since
argus.shutdown("ledger.json")
```

- `batch`: a `SnippetBatchMessage` (`messages.py`), an object with the same attributes, or a dict. `device_iq` is anything with `__cuda_array_interface__`, or a bare device pointer with `n_iq`.
- **Buffers.** Nothing is copied. The caller leaves the samples alone until they are free: when the snippet's `owner` object has been let go of, which is also when `on_release(ref)` is called.
  That is after `hold_s`, or sooner when `hold_bytes` are held, always after the device work that reads them has finished.
- **Behind.** When more than `max_queue` batches wait, a batch is refused (`accepted` False) and its buffers are free at once.
- **Compressed snippets** (`sc16`, `bfp8`, `bfp12`) are decoded on the device. Any other codec raises `UnsupportedCodec` with its name.

C++ side: branch `live_demo_sage_dev` of the Holohub clone, in the application's folder.

| File | State |
|---|---|
| `snippet_classifier_core.{hpp,cpp}`: embedded interpreter, queue, buffers in capsules | **compiled and run** without Holoscan, on snippets cut by ARGUS's own `signal_snip_core.cu` (`snippet_classifier_core_test.cu`) |
| `snippet_classifier_bridge.{hpp,cpp}`: `SnippetClassifierBridgeOp` | **not compiled**: no Holoscan SDK on this machine outside the container, which needs `sudo` |
| `main.cpp`, `CMakeLists.txt`, `config_signal_classifier_block.yaml` | **not compiled, not run**; off unless `pipeline.enable_signal_classifier` is set |

In the container the operator needs an environment with `nacw`, NumPy, SciPy and `cupy-cuda13x`, named by `signal_classifier.python_executable`, of the Python version the application links.

## What the classifier says

One record per detection (`loop.SnippetLabel`; the same fields in `labels.jsonl` and in `SnippetClassification` in C++):

| Field | Meaning |
|---|---|
| `label` | `~name`: an estimate, inherited from the channel's ledger entry; `~A\|B`: two entries explain the box equally (`waveform`, `entry`: the first of them; `level`: the lower of the two); a bare name: these very samples were decoded; `signal`: open |
| `level` | how far the evidence of the **entry** went: `open detection`, `best guess` (stage 1), `verified` (a signature found), `confirmed` (demodulated, a check passed). Not a claim about this box: read `basis` with it |
| `basis` | what the label rests on for **this box**, a word of `nacw/core/annotation.py` (`BASES`; [`ANNOTATIONS.md`](ANNOTATIONS.md)). At `verified` or `confirmed`: `decoded_here` (these samples were decoded), `packet_here` (a search of the channel found one of the entry's packets in it), `emitter_piece` (a station or cell that is on all the time, and the box lies in its band), `channel_entry` (such signals were found on this channel at another time; of this box nothing is known). Below: `channel_entry` for an estimate, `rule_receiver_image` for an image, `none` for an open box. As ground truth take `decoded_here`, `packet_here` and `emitter_piece` only; phase 19L measured how often file mode agrees |
| `confidence`, `payload`, `waveform`, `entry` | the entry's confidence and payload state (`clear`, `encrypted`, ...), the waveform id, the ledger entry |
| `identity` | codes of infrastructure only (cell, station, network, colour code: `loop.LABEL_IDENTITY`). No names, no private networks, no device addresses, no content |
| `evidence` | only for a box that is the receiver's image of another emission: of which frequency, and how many dB weaker (below) |
| `also` | other waveforms held on the same channel |
| `contains` | what is held at verified or better inside the box's band and does not fill it: `[{waveform, level, events}]`, `events` being the number of stations, carriers or channels. A 144 MHz box over one television station is `signal` and contains `atsc_tv` once (phase 19N) |
| `children` | what lies in the detection when it is clearly too wide for it, each with a place of its own: `[{label, level, waveform, entry, basis, t0_s, t1_s, f_lo_hz, f_hi_hz, stated}]` in stream seconds and absolute Hz (phase 21T; below). The detection is then open, as their parent |
| `final` | no work is pending for it. A label may still rise when its channel's entry does |

**In an annotation.** The follower's sidecars are written by the module file mode uses (`nacw/core/annotation.py`; `nacw check-annotations <--out folder>` checks them).
From a `SnippetLabel` it derives `nacw:label_type` (`signal`: unknown; `~name`: soft; a bare name: hard) and `nacw:own_evidence` (true for `decoded_here` and `packet_here`);
`nacw:basis` is its `basis`. An estimate stays soft when its channel's entry is confirmed: these samples were not decoded.
A C++ sink that writes the same annotation has to carry, besides `label`, `level`, `confidence`, `payload`, `waveform`, `entry`, `also`, `contains`, `final`, `evidence` and
`identity`, which `SnippetClassification` has: `nacw:basis` (which it does not have yet), `nacw:label_type`, `nacw:own_evidence` (derived as above), `nacw:source` (`detector`), `nacw:level` in the
schema's words (`detected`, `candidate`, ... for `open detection`, `best guess`, ...; the loop's own words go to `nacw:level_text`), and in the global object the `nacw` entry of
`core:extensions` and `nacw:run`. Neither side has the false-alarm bound or the integrity bits (`nacw:log10_pfa`, `nacw:integrity_bits`): `SnippetLabel` does not carry them.

`nacw classify` on a snippet folder no longer writes into it by default (phase 20A): the labels go to `<report folder>/annotated/`, one file for the
recording; `--in-place` labels the snippets and `manifest.csv` as before.

**Tight boxes** (`nacw/pipeline/live_tight.py`; the rule and the words of [`ANNOTATIONS.md`](ANNOTATIONS.md)). When what is known to lie in a detection is clearly smaller than it, the label has `children`:

- packets a search of the channel found in it, and those its own decode gave: their own start and stop and their own band (`stated`: `time`, `band`);
- what it is named for, or `contains`, from a held channel: the band only; the time is the detection's. A child with `basis` `channel_entry` is as much, or as little, as such a label is.
- In time-only mode the message has no times of the detections, so only the band is tightened. The width of an NR carrier is not stated in either mode (a spectrum put together from cut-outs ends where the cut-outs do), nor
  that of an LTE carrier whose MIB was not read.
- `configure(tighten=False)` or `nacw argus-follow --no-tighten` turns it off; `--tighten-level verified` draws verified entries too. `label`, `level`, `basis` and the rest are what they are without it: whoever ignores `children` sees
  the labels of before.

A sidecar writes the detection as an open parent and a `tightened` annotation for every child, behind all detections of the file, placed in the snippet's samples.

What the C++ side would have to carry: `SnippetClassification` needs a vector of `{label, level, waveform, entry, basis, t0_s, t1_s, f_lo_hz, f_hi_hz, stated}`. A sink that writes full-rate places needs
`sample_start = round((t0_s - snippet t0_s) * rate) + orig_sample_start`; one that re-cuts snippets to a child can ask the snipper's ring for that place (item 7 below). Drawing a child instead of its parent on the dashboard
needs nothing else. None of this is in the Holohub branch yet.

Labels come twice: at once, with what the ledger knows, and again whenever that changes.

**The receiver's image.** A strong emission is received a second time, 35 to 38 dB weaker on the radio measured, at the frequency mirrored about the tuned one, and decodes there. Before
a result opens or raises an entry, the loop compares the samples with what was delivered at the mirrored frequency at that time (`integrations/argus/mirror.py`; both cut-outs' mixing
frequency, first sample and low-pass are undone). A mirrored copy 20 dB weaker or more counts for nothing. In frequency mode every box with a much stronger one at the mirrored
place is asked too: an image gets the best guess `~receiver_image` whatever is known of its channel, without `entry`, `waveform` or `identity`, at the first `work` after the batch, or later when the loop is behind: at most a quarter of its time goes there (`classify_batch` and
`updates` hand it over like any other change). When nothing was delivered at the mirrored frequency the result stands, the entry's `verified_by` says that the question could not be asked, and
`wanted_cuts` lists the cut that would answer it. **The tuned centre must be right for this**: without `center_hz` a guessed centre mirrors to the wrong place, and no image is found.

## What snippets lose, and what ARGUS could change

For the maintainer to decide; nothing here is needed for the tiers above. In order of what it would buy:

1. **A low-pass that fits the decimation.** `ddc_extract` uses `fir_num_taps` (129) at the full rate for every box. Its transition is about 2.5 % of the band wide: 1.3 MHz at 50 MSps, 12 MHz at
   491 MSps. A narrower box is not isolated: its neighbours and the noise beside it fold into the snippet and stay there. FM boxes at 50 MSps correlate at 0.79 to 0.95 with
   the band they were cut from. Two remedies: taps in proportion to the decimation (or two stages), or, with today's code, a wider cut: `USRP_SNIP_ADDITIVE_GUARD_HZ=10e6`, at the price of more bytes.
2. **The mixer's phase in double precision.** `mix_kernel` computes `omega * i` in float32. Late in a frame and far from the centre the product is coarse by a radian or more: at 491.52 MSps, 224 MHz off
   centre, a snippet correlates at 0.88 with the band where the exact phase gives 0.98. An accumulated or reduced phase costs nothing.
   **It also makes signals that are not there**: the rounding error is a sawtooth, and every strong signal in the band gets images 10 to 25 dB down, tens of MHz away. In a 316 MHz wide box an LTE uplink at 780 MHz
   appeared at 675, 679, 832 and 841 MHz, well enough to verify (phase 19L). The loop undoes the error for snippets at the full rate; in decimated ones the images are already folded in and stay. When ARGUS computes the
   phase in double precision, `SnipperConfig.mixer_float32` has to be set to False.
3. **The tuned centre in every snippet.** Frequency-mode snippets and their files do not say which band they come from.
4. **The start and end of each detection in time-only annotations.** Without them a 0.4 ms packet looks as long as the interval.
5. **A message for frames without a detection.** Now a quiet frame, a frame the detector skipped and a frame the sink dropped look the same.
6. **The noise floor per frame**, which the snipper can read off the spectrum it already has. Now it is estimated from the quiet edges of the longest snippets of the last 32 frames, once, when a frame arrives.
7. **A longer or wider cut on request.** `loop.wanted_cuts()` lists what the classifier would ask for: channel, centre, width to keep, duration, waveform and why (`CutRequest`). A request
   (`reason` "is it the receiver's image?": the mirrored band of an entry; these come last, because the detector saw nothing there)
   would be answered from the snipper's ring, which must then hold as long as asked: 0.25 to 1 s for RDS, P25 system identities and LTE system information.
8. The sink writes metadata straight into its final name; writing to a temporary name and renaming would spare every reader the half-written file. After a restart it counts packs from 0 again and overwrites.
