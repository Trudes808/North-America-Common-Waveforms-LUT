# Phase 12G: receiver artefacts on the device, a receiver profile, deaf-port looks

Branch `phase12g-artefacts-device` from `main` `7ee6f6d`. Not pushed. 2026-12-22 to 23.
Code: `98a13c9`. Later commits change pins, the unused `alone` notes of `clock_interference.yaml` and this report only. Scratch: `/tmp/claude-1072903897/s/319337503655/scratchpad/p12g/`.

## In short

- **Artefact labels on the GPU: 13.4 s -> 1.5 s** on one second at 491.52 MSps (2,225 boxes). NumPy and CuPy give the same label, level, count and evidence
  text on all 108,760 boxes compared.
- **Two things that phase 11A called "the receiver" are now apart.** What a radio shows with nothing on its port is the receiver's
  (`~receiver_clock_line`, only from a profile of that radio; `~DC_spur_LO_leakage`). Any other clock line is `~clock_interference`, "source unknown".
  On 47 recorded looks (44,804 boxes; eight recordings counted twice, with other detector output), 19,059 boxes are clock interference and 66 the receiver's (189 with the N320's profile).
- **28 deaf-port looks, both radios, 50 to 250 MSps:** service labels on 191 of 4,063 boxes before, 14 after. Four of the 14 are real:
  Bluetooth LE at 2480 MHz, verified by its own stage. On the five looks taken after the last rule was written: 87 before, 6 after.
- **No port heard an external signal, so nothing here is validated on a live antenna.**
- Cost of the new rule: 210 of 463 uplink guesses of the pinned 830 MHz look are open now, 4 more on all the wide looks. Some may be weak phones (see "Doubts").

## 1. Device arrays

`nacw/core/dsp/box_spectra.py` (new) and `artefacts.Average` / `measure_boxes`. Boxes are grouped by transform length; the same code runs on NumPy, one piece
at a time.

**Rule of comparison.** Labels, levels, how, record, confidence, evidence text and counts: equal. Spectra: within 2e-6 of the row's
peak. Measured dB: 0.01 (last printed digit). Of 2,960 boxes compared field by field with `main`'s host code, one `snr_db` differed, by 0.01.
A box's result does not depend on its batch: bit-equal alone and among 40 (`tests/dsp/test_box_spectra.py`). That test caught one real fault while I
worked (a full-length piece got another window when alone).

**Time**, under the quiet slot, one process, GPU free, CPU 79 to 99 % idle, one run each, `main` and `98a13c9` in turn, `--measure batch --stages device`, 0 fallbacks:

| look | boxes | averaged spectrum | artefact labels, all | whole command |
|---|---|---|---|---|
| X410 5300 MHz, 491.52 MSps, 1 s | 2,225 | 1.61 -> 0.15 s | **13.4 -> 1.5 s** | 48.5 -> 31.6 s |
| X410 1500 MHz, 491.52 MSps, 1 s | 5,671 | 1.53 -> 0.14 s | **47.9 -> 5.3 s** | 90.1 -> 41.7 s |
| N320 875 MHz, 50 MSps, 0.5 s | 1,615 | 0.30 -> 0.04 s | **4.5 -> 0.7 s** | 11.3 -> 7.2 s |

An earlier pair of runs gave 41.7 s for `main` on the first look, so the whole-command times carry several seconds of scatter. What is left of the labels is mostly moving
samples to the device.

NumPy against `main`'s old host code on five looks (4,536 boxes): every field identical.

## 2. The receiver's own lines, and clocks heard through the port

| kind | how it is known | label | `how` |
|---|---|---|---|
| leakage and phase-noise skirt at the tuned frequency | the recording | `~DC_spur_LO_leakage` | receiver artefact |
| a line there with nothing on the port | **profile of that radio** | `~receiver_clock_line` | receiver artefact |
| harmonics of one clock; lines 30.8 to 35 kHz apart; the site's clocks | the recording; `site_clocks` | `~clock_interference` | clock interference |
| comb of about 1 MHz | the recording | `~spur_comb` | clock interference |

- Evidence of the last two ends "a clock heard through the port or in the receiver, source unknown". Figure legend: "a best guess at a clock's line, source unknown".
- New record `clock_interference.yaml`. The grids moved there as `site_clocks`: a description of this bench, used only for its radios and never for a
  radio with another serial. No line of any radio is in the library.
- **Without the site's list** the property rules alone explain 10,300 of the 19,059 boxes. That is what another site gets.
- New rule: harmonics of one clock inside one look (`fit_clocks`, 4 lines or more, 10 bits beyond chance). It found a 5.078 MHz clock in the 850 and 1960 MHz looks
  that no grid held. On the X410 VHF look it names spacings of 5.5 and 6.0 MHz; those I do not trust, and they label no box.
- `~spur_comb` keeps its name and its record id `receiver_spur_comb`: the frozen-library tests pin both. The id says more than is known.

**The profile** (`nacw/pipeline/receiver_profile.py`, `tools/receiver_profile.py build | show | check`): found by the serial in the metadata in
`$NACW_RECEIVER_PROFILES` or `~/.config/nacw/receivers`, or given with `--receiver-profile`. I installed none in the home folder. Both bench radios' profiles are in
`docs/dev/wideband/receivers/`.

| | N320 (109 looks) | X310 (107 looks) |
|---|---|---|
| steady lines | 564 | 1,541 |
| fixed in frequency | 253 (75 places) | 1,029 (312 places) |
| products k LO + n 200 MHz | 127, up to 72 dB | 25, up to 34 dB |
| fixed distance from the oscillator | 51 (+-2.2198 MHz) | 304 (+-50, +-80 MHz) |
| leakage / sidebands | 19 / 49 | 71 / 0 |
| unexplained | 65 (12 %) | 112 (7 %) |
| clocks it found by itself | 12.5, 156.2485, 122.88 MHz | 10, 12, 62.5, 96, 100, 156.25 MHz |

What each names (steady lines, leakage left out), and how often a line moved at random is named:

| recordings | lines | profile | site clocks | both | random: profile | random: site |
|---|---|---|---|---|---|---|
| N320, antenna, November | 10,762 | 241 | 843 | 223 | 0.05 % | 1.19 % |
| N320, deaf, not used to build it | 48 | 25 | 19 | 15 | 0.00 % | 3.23 % |
| X310, deaf, not used to build it | 68 | 57 | 22 | 22 | 0.15 % | 2.35 % |

November's looks were tuned to round frequencies, where the products fall on the grids; at odd tunings only the profile names them.

**Which of 11A's sources are there with nothing on the port** (strongest line that belongs to no other source; 116 and 113 looks):

| source | N320 deaf | X310 deaf | with the antenna in November |
|---|---|---|---|
| 10 MHz harmonics | yes, 26 dB | yes, 39 dB | N320 23, X410 23 dB |
| 12.5 / 25/3 MHz trees | yes, 14 / 15 dB | on shared harmonics only | N320 28 / 32 dB |
| 122.88 MHz tree | yes (9 of 47 harmonics, shared) | 1 of 47 | N320 |
| 156.25 MHz Ethernet | **yes, 29 dB** | **yes, 34 dB** | N320 47, X410 43 dB |
| 148.5 MHz video | **yes, 22 dB** | **yes, 37 dB** | N320 23, X410 10 dB |
| 120 MHz oscillator | **no** (0 of 48) | **no** (0 of 48) | N320 28, X410 46 dB |
| 120.744 MHz oscillator | **no** | 3 of 48, 13 dB | N320 34, X410 32 dB |
| 25 MHz crystals (both) | **no** line of their own | 1 line, 8 dB | N320 38, X410 27 dB |
| comb of about 1 MHz | **no** (0 looks) | **no** | N320, 3 looks |
| spread clocks, 31 to 35 kHz | **no** (0 looks) | **no** | N320 10 looks, X410 7 |
| 30.72 MHz tree, 1200/127 MHz | - | - | X410: **untested, no X410 in reach** |

This agrees with the reviewer's 845 MHz look and narrows it: the bands of clock humps and the comb come in through the port; the Ethernet and video clocks
reach both radios without an antenna.

## 3. Deaf-port looks

`tools.live_look capture` is new: several tunings after one port scan; it waits while any `rx_samples_to_file` runs and writes the serial into the metadata.
`ports`: N320 and X310, all 8 combinations each, nothing.

28 looks of 0.5 s. Service labels are errors (but for the four Bluetooth boxes marked *). "Receiver" and "clock" are the two kinds of section 2. First: the looks the rules were
written on; second: the skirt rule was written on these; third: never seen by any rule but "quiet boxes only" (which made it 6 instead of 4).

| round | radio | MHz | MSps | boxes | service: main | now | receiver / clock / open, no profile | receiver / clock / open, with profile |
|---|---|---|---|---|---|---|---|---|
| first | N320 (reviewer's look) | 845.0 | 61.44 | 68 | 6 | 0 | 57 / 0 / 11 | 57 / 0 / 11 |
| first | N320 | 1958.3 | 200 | 49 | 0 | 0 | 27 / 0 / 22 | 27 / 0 / 22 |
| first | N320 | 921.4 | 100 | 76 | 29 | 0 | 47 / 0 / 29 | 47 / 0 / 29 |
| first | N320 | 913.7 | 50 | 62 | 10 | 0 | 52 / 0 / 10 | 52 / 0 / 10 |
| first | N320 | 853.9 | 61.44 | 80 | 0 | 0 | 55 / 0 / 25 | 55 / 0 / 25 |
| first | N320 | 462.1 | 50 | 77 | 0 | 0 | 51 / 0 / 26 | 51 / 0 / 26 |
| first | N320 | 2447.3 | 100 | 126 | 0 | 0 | 4 / 19 / 103 | 24 / 0 / 102 |
| first | N320 | 5203.9 | 125 | 500 | 0 | 0 | 2 / 460 / 38 | 462 / 0 / 38 |
| first | X310 | 1963.1 | 66.66 | 47 | 0 | 0 | 23 / 0 / 24 | 23 / 0 / 24 |
| first | X310 | 917.9 | 100 | 63 | 0 | 0 | 58 / 0 / 5 | 58 / 0 / 5 |
| first | X310 | 911.3 | 50 | 44 | 3 | 0 | 39 / 0 / 5 | 39 / 0 / 5 |
| first | X310 | 462.1 | 50 | 46 | 0 | 0 | 42 / 0 / 4 | 42 / 0 / 4 |
| first | X310 | 2447.3 | 100 | 375 | 4 | 4* | 93 / 178 / 100 | 335 / 0 / 36 |
| first | X310 | 5207.3 | 200 | 655 | 0 | 0 | 60 / 221 / 374 | 361 / 6 / 288 |
| second | N320 | 835.7 | 50 | 52 | 1 | 1 | 43 / 0 / 8 | 43 / 0 / 8 |
| second | N320 | 926.3 | 250 | 300 | 0 | 0 | 0 / 1 / 299 | 286 / 0 / 14 |
| second | N320 | 908.9 | 61.44 | 66 | 16 | 1 | 49 / 0 / 16 | 49 / 0 / 16 |
| second | N320 | 2466.1 | 62.5 | 81 | 0 | 0 | 4 / 0 / 77 | 4 / 0 / 77 |
| second | N320 | 5790.3 | 100 | 93 | 0 | 0 | 4 / 87 / 2 | 14 / 77 / 2 |
| second | X310 | 840.9 | 100 | 55 | 6 | 1 | 50 / 0 / 4 | 50 / 0 / 4 |
| second | X310 | 922.7 | 50 | 64 | 29 | 1 | 60 / 0 / 3 | 60 / 0 / 3 |
| second | X310 | 2421.9 | 66.66 | 585 | 0 | 0 | 1 / 304 / 280 | 386 / 0 / 199 |
| second | X310 | 5801.1 | 100 | 21 | 0 | 0 | 19 / 0 / 2 | 20 / 0 / 1 |
| third | N320 | 841.7 | 81.92 | 136 | 24 | 2 | 95 / 0 / 39 | 95 / 0 / 39 |
| third | N320 | 918.3 | 125 | 137 | 56 | 1 | 81 / 0 / 55 | 81 / 0 / 55 |
| third | X310 | 836.2 | 50 | 75 | 6 | 2 | 67 / 0 / 6 | 67 / 0 / 6 |
| third | X310 | 919.8 | 200 | 52 | 1 | 1 | 23 / 0 / 28 | 23 / 0 / 28 |
| third | X310 | 905.4 | 100 | 78 | 0 | 0 | 72 / 0 / 6 | 72 / 0 / 6 |
| **first** | | | | **2268** | **52** | **4** | 610 / 878 / 776 | 1633 / 6 / 625 |
| **second** | | | | **1317** | **52** | **4** | 230 / 392 / 691 | 912 / 77 / 324 |
| **third** | | | | **478** | **87** | **6** | 338 / 0 / 134 | 338 / 0 / 134 |
| **all** | | | | **4063** | **191** | **14** | 1178 / 1270 / 1601 | 2883 / 83 / 1083 |

What the rules are:
- **Nothing of its own in the box** (`is_noise`): no step in power (5 sigma) and no higher than the bands beside it in the average. A guess at bursts of 0.2 ms or more
  is withdrawn; the box is open again. 3 of 6,405 verified or confirmed boxes would meet the test (it is never applied to them).
- **The oscillator's phase-noise skirt** (X310, up to 18 dB): even on both sides, falling with distance, quiet, as strong at the mirror frequency.

Both first versions were wrong, and data caught it: the skirt rule took three pieces of Wi-Fi frames on channel 6 (now quiet boxes only), and the noise rule took
real radar and transponder pulses of the synthetic set (now not applied to short bursts).

Real weak devices: in the four ISM 900 recordings 139 of 651 guesses are withdrawn; none of their 40 verified or confirmed boxes meets the test. 126
of the 139 do not stand 3 sigma above the higher of their two neighbouring bands either.

## 4. The tuned frequency

An open box now needs what a labelled one needs. On the X410 2.4 GHz look the eight boxes are open again; over the 47 looks 22 boxes, nothing else.

## 5. Small things

- An identity found in one of K windows needs log2 K bits more before it helps other boxes (`confirmed_identities(..., owed=)`).
- The channelizer test sums in double precision: passes with `OPENBLAS_NUM_THREADS` unset, 1 and 2.

## 6. Where the rest of the time goes

One second at 491.52 MSps (X410, 5054 to 5546 MHz), profiled run of 35 s, commit `6ec17e8`; device time is booked where the host waits for it. **Stage 1 is the largest part: 24.4 s, not
the 6 s phase 11A gave** (that was the first window; the seven later ones cost 3 s each).

| s | where |
|---|---|
| 7.6 | stage 1, `core/dsp/spectral.py` `psd_welch` |
| 4.4 | stage 1, `core/dsp/ragged.py` `top_percentiles` |
| 4.2 | stage 1, `core/dsp/cyclo.py` `rate_spectra` |
| 3.9 | stage 2, `core/wifi/ofdm_verify.py` `verify_emissions` (2.3 of it `ppdu.py` `front_end`) |
| 3.4 | stage 1, `core/dsp/finst.py` `finst_features` |
| 3.4 | stage 1, `core/dsp/burst_scales.py` `detect_burst_scales` |
| 3.1 | `pipeline/artefacts.py` `label_open` (1.5 s on the final code) |
| 2.8 | `core/channelizer.py` `extract_many` (23,760 small kernel calls) |
| 2.6 | stage 1, `core/dsp/ofdm.py` `cp_autocorr` |
| 2.3 | stage 1, `core/dsp/envelope.py` `modulation_moments` |

Next: `stage1_lut/band_score.py` `iq_features`, 1.5 s, on the CPU (`core/capture.py` `psd_db`). Figures nest, so they do not add up. Of my files I fixed `label_open`; **I did not fix `extract_many` and `psd_db`**.

## Proof

Code `98a13c9` in every row; the suites with pins ran on `1c484ed` (pins only on top).

| run | result |
|---|---|
| fast suite, GPU on | 2,281 passed, 0 failed, 0 skipped |
| fast suite, NumPy only, `OPENBLAS_NUM_THREADS` unset | 2,012 passed, 269 skipped |
| nine captures and four derived looks, `batch-cupy-device` / `batch-numpy` / `legacy` | 13 / 13 / 13 passed |
| synthetic set (189 captures), `batch-cupy-device` (run on `98a13c9`) | passed, **no row changed** |
| `label_open` on NumPy and CuPy, 79 looks, with and without profiles | 108,760 boxes, 21,036 lines: 0 differences; 595 s against 70 s |

```
python -m pytest -q
NACW_TEST_GPU=0 NACW_BACKEND=numpy python -m pytest -q
NACW_SLOW_REAL=1 python -m pytest -q -m "data or slow or not slow" tests/test_real_captures.py tests/test_wideband_looks.py -k batch-cupy-device   # or legacy, batch-numpy
NACW_SYNTH_DIR=<scratch>/phase2b/synth_new python -m pytest -q -m "data or slow or not slow" tests/test_lut_synthetic.py -k batch-cupy-device
python -m tools.receiver_profile build ~/NACW-live/2026-12-22_survey_n320 --out <dir>
python -m tools.receiver_profile check docs/dev/wideband/receivers/3459703.json ~/NACW-live/2026-12-23_round2_n320
python -m nacw.cli classify ~/NACW-live/2026-12-23_round2_x310/<look> --masks M12S --no-write --attempt-decode --report-dir <dir> --receiver-profile docs/dev/wideband/receivers
```

**Pins** (commits `eb2bb65` and `1c484ed`, pins only; the second replaces the first). 93 rows of the nine captures against `main`, listed in `tests/data/phase12g_changes.md`:

| category | rows |
|---|---|
| label text only: `~receiver_clock_line` is `~clock_interference`, or its source text; same level and counts | 33 |
| noise: a stage-1 guess withdrawn, track open | 8 |
| noise: some boxes of a track lose its estimate, the track keeps it | 48 |
| centre rule: open boxes on the tuned frequency open again | 3 |
| the same, a track that also carries an uplink guess (830 MHz, track 230) | 1 |

No verified or confirmed box or track moved on any capture. No synthetic row was re-pinned.

## Worse, doubtful, unfinished

**Worse**
- 210 of 463 uplink guesses of the pinned 830 MHz look are open now (above).
- Many boxes on deaf ports that `main` called leakage are open or need the profile: the stricter centre rule leaves boxes on a weak leakage open.

**Doubts**
- The withdrawn uplink boxes lean to the positive (median step 2.1 sigma, against 1.2 on deaf ports). So do that look's 2,255 never-labelled boxes (2.35),
  so the detector's choice explains most of it, but a few weak phones may be among them.
- 10 wrong service labels in 4,063 deaf boxes remain: nine within 2 MHz of the tuned frequency, one 8 MHz away.
- The rules were written on the first 14 deaf looks (skirt: on 9 more). Only the last five looks are clean evidence, and "quiet boxes only" came after them.
- `site_clocks` is used for November's sweeps although they carry no serial: any other N320 whose recordings do not say their serial would get it too.
- A rate chosen by the tool selects the N320's master clock for that session (200, 245.76 or 250 MHz), as in every earlier look. Nothing was set permanently.

**Unfinished**
- No live campaign (no antenna). No X410 profile.
- `tools/unlabelled_account.py` follows the new names, but I did not regenerate `docs/dev/wideband/unlabelled_*.md`, nor the four older montages and the `phase11a_*` figures: their legends still say "the receiver".
- Not run: the `batch-cupy` (host stages) engine on the captures; the synthetic set on `legacy`, `batch-numpy` and `batch-cupy`; the full negative sets; the live loop's own suites beyond
  what the fast suite holds; whole classifier runs of all the wide looks on the final code (their box counts here are `label_open` replayed on `main`'s
  stage results, so the identity charge of section 5 is not in them; the three timed looks are whole runs).

**Requests to other packages**
- 12N, `leftovers.py`: the licensed-band guess can still fall on an oscillator's wobble.
- Owners of stage 1: `psd_welch`, `top_percentiles` and `rate_spectra` are half of a 491.52 MSps run.

**Files outside the brief's list**: `nacw/core/dsp/box_spectra.py`, `nacw/pipeline/receiver_profile.py`, `clock_interference.yaml` (new); one argument in `stage3_demod/base.py` and
three demodulators (`owed`); comments in `receiver_spur_comb.yaml`; `tools/{live_look,plot_spectrograms,wideband_scorecard,unlabelled_account,evaluate_box_rows,evaluate_ladder_changes,collect_common_waveforms}.py`; `tests/conftest.py`; `docs/PLAN.md` 3.6.
The stage-1 baseline check now skips tracks whose own evidence says the guess was withdrawn (`evaluate_ladder_changes.py`), as 11A's does for artefacts.

## Figures (opened)

`docs/figures/phase12g_{deaf_x310_922M_50M,deaf_x310_2447M_100M,deaf_n320_921M_100M,cell850ul_61M}_before_after.jpg`. "Before" is `main`'s labels drawn by the new tool, so its legend already has the new wording. They were
made at `6bb8b66`; the change after it touches no box in them.
- X310 at 922.7 MHz: 29 "ISM 900" ties on the skirt become 1; 60 of 64 boxes are the receiver's.
- X310 at 2447.3 MHz: 248 unlabelled boxes become 36; Bluetooth at 2480 MHz stays.
- N320 at 921.4 MHz: 29 ties become none.
- 845 MHz with the antenna: same boxes, now "clock interference, source unknown".

## Captures kept (`~/NACW-live/`, 21 GB)

`2026-12-22_survey_{n320,x310}` (the profiles are built from them), `2026-12-22_deaf_*`, `2026-12-23_held_*`, `2026-12-23_round2_*` (the table above). All are deaf looks of 1 s or
less. They can go once the review has re-run what it wants. No action was refused.

## Addendum from the review (2026-12-23)

**What the review ran**, all on `76e6f08` (the commits after it change this report and one line of `docs/PLAN.md`):

| run | result |
|---|---|
| fast suite, GPU on | 2,281 passed |
| fast suite, NumPy only | 2,012 passed, 269 skipped |
| nine captures and four derived looks, `legacy` / `batch-numpy` / `batch-cupy-device` | 13 / 13 / 13 passed |
| nine captures, `batch-cupy` with host stages (not run by the package) | 9 passed |
| synthetic set, `batch-numpy` (not run by the package) and the device engine | passed, passed |
| live-loop tests, CuPy (not run by the package) | 121 passed |

**Whole file-mode runs** (the package replayed its labelling step on stored stage results; these are complete runs, device stages, `main` `abe08b1`
against the branch):

- *Six looks with nothing on the port* (the five of the third round and the reviewer's at 845 MHz), 546 boxes: 93 carry a service's label on `main`, 6 on
  the branch (four `~cellular_uplink_850`, two `~ISM_900MHz_device`, all best guesses). The receiver's own: 233 before, 395 after. With and without the
  radio's profile the six looks come out the same: at 850 and 900 MHz the profile names no box that the rules do not.
- *Five recorded wide looks* (850 MHz downlink 50 MSps, 814-876 MHz 61.44 MSps, FM 50 MSps, 2.4 GHz 61.44 MSps, X410 2.4 GHz 491.52 MSps), 10,387 boxes:
  no box changed level to or from verified or confirmed, and no box labelled from its own events changed at all. 3,182 boxes read `~clock_interference`
  where they read `~receiver_clock_line`, 4 where they read `~spur_comb`; 11 boxes went from a best guess to open (one uplink guess on noise, ten at the
  tuned frequency, eight of them the X410's 0.1 ms boxes at 2450 MHz). The charge on identities changed nothing on these five.
- *The profile on eight N320 looks it was not built from*: it names 14 of 26 steady lines and none of the randomly moved ones; the site's list names 13
  and 4.4 % of the moved ones.

**Pins.** 93 track rows differ from `main`; in none does the level change to or from verified or confirmed (two such tracks differ only in the counts or
names of their best-guess boxes). `tests/data/live_replay_fm*.json` are untouched.

**Limits the review adds**

- "The receiver's own" means: there with nothing on the port, on this bench. A line that reaches the radio through its case or its cables from a machine
  beside it is in the profile too. A bare port is not deaf to everything either: the X310 heard Bluetooth at 2480 MHz with nothing connected.
- The skirt rule reads a quiet box on a spectrum that falls off evenly on both sides of the tuned frequency as the oscillator's. The edges of a steady
  signal centred exactly on the tuned frequency have that shape too. It is a best guess, only for boxes nothing verified; tuning off the signal's centre avoids it.
- The two profiles, the site's list and one test name the bench radios by serial number. The review merged the package locally and did not push it until
  the owner has said whether those may be published.
- Not run by the package or the review: every wide look whole on this code (the next package does it), and the full negative sets.
