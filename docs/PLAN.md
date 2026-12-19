# Plan: identify, verify and demodulate every common US waveform, GPU native, inside ARGUS

2026-12-19. Companion documents: [`ASSESSMENT.md`](ASSESSMENT.md) (where the code stands today),
[`catalog/`](catalog/) (the sourced research records behind the tables here).

## 0. Scope

**In scope now: the United States.** Every waveform a wideband antenna on an SDR (1 MHz to 7.2 GHz, up to
400 MHz instantaneous bandwidth, 5 to 491.52 MSps) can expect at a US site: indoors, outdoors, on the
coast and at sea, near airports, rail, military and test ranges, event venues and tower sites, plus
everything that arrives from space.

**Parked as future work: Canada and Mexico** (section 10). The repository keeps its name; the library
gains a `region` key so the other two countries are an addition, not a rewrite.

For each waveform the library holds three things, and a waveform is the same id in every stage folder:

| Stage | Folder | What it is | Runs on |
|---|---|---|---|
| 1. Look-up | `nacw/stage1_lut/` | The ELINT-style record: where it lives, how wide, how it is modulated, its rates and timing. A blind measurement of each detection is matched against every record to produce **candidates**. | every detection |
| 2. Signature verification | `nacw/stage2_verify/` | What only that waveform has: its sync word or preamble, pilot structure, exact symbol or chip rate, slot and turnaround timing, deviation or constellation. Correlation and matched filtering against templates built from the standard. Produces **verified** candidates with a false-alarm bound, and hands its measurements on. | the top few candidates |
| 3. Demodulation | `nacw/stage3_demod/` | The receiver. Recovers the bits, decodes everything that is open, reads the protocol's encryption indicator, and ends in an integrity check. A pass **confirms** the waveform. | verified candidates |

### The second stage is called signature verification

**Signature verification** ("verify" in code; name confirmed by Sage on 2026-12-19). It answers one question: does this emission carry the
signature of the candidate waveform? It is what a receiver calls acquisition (find the preamble, estimate
carrier offset and timing) plus what technical ELINT calls parametric verification (measure the fine
parameters and compare them with the emitter record). "Verify" also names the evidence level it grants,
which keeps the three stages and the three levels aligned: candidate, verified, confirmed.
Alternatives considered: acquisition (accurate, but says nothing about the timing and rate measurements),
fingerprinting (already means identifying one specific transmitter), deep look (says nothing).

### Evidence levels

| Level | Reached by | Label written | Confidence |
|---|---|---|---|
| detected | the detector | `signal` | - |
| candidate | stage 1 | `~FM_broadcast` | the matcher's score, capped below the verified range |
| verified | stage 2 | `~FM_broadcast` | from the false-alarm bound of the signature test, at most 0.99 |
| **confirmed** | stage 3, integrity check passed | `FM_broadcast` (no tilde) | **1.0** |

Two rules keep "confirmed" honest. A decode confirms only when the checks that passed are strong enough
net of the search that found them: every demodulator reports `integrity_bits` (a CRC-24 is 24; two frames
with a CRC-16 are 32; minus log2 of the alignments tried), and confirmation needs at least 24. A result
that rests on a sync word alone, or on a repeated identity without a check (today's LTE cell identity,
DMR and UAT), is verified, not confirmed, until its check is implemented.

Every stage-3 result also states what it learned about the payload: `clear`, `encrypted` (only when the
protocol's own clear-text indicator says so, with the algorithm or key id it named), `encrypted_inferred`
(framing decodes, payload has no structure, the protocol has no indicator), `scrambled` (conditional
access), `proprietary` (open framing, unpublished payload), `none` (radar, beacons) or `not_attempted`.

<!-- BEGIN:GENERATED_US_MAP -->
## 1. The US waveform map

_Generated from `docs/catalog/*.yaml` by `tools/dev/build_catalog_tables.py`; pending while the research completes._
<!-- END:GENERATED_US_MAP -->

## 2. One waveform, four files

```
nacw/stage1_lut/waveforms/<id>.yaml     the record: bands, raster, widths, modulation, rates, timing, marks, sources
nacw/stage2_verify/waveforms/<id>.py    VERIFIER: templates and the signature test
nacw/stage3_demod/waveforms/<id>.py     DEMODULATOR: the receive chain, integrity check, open fields, encryption indicator
nacw/synth/waveforms/<id>.py            reference transmitter: valid frames at any SNR, offset and rate, for the tests
```

A stage file imports only `nacw.core` and the same waveform's earlier stage (the demodulator reuses the
verifier's sync constants). That is what makes one waveform liftable: its four files plus `core/`. A test
enforces the import rule, and `tools/export_waveform.py <id>` will write a waveform and the parts of
`core` it uses into a standalone folder.

How deep stage 3 goes is stated per waveform, in four steps:

| Depth | Means | Example |
|---|---|---|
| D1 physical | symbols and bits recovered and framed | DMR 4-FSK symbols aligned to the slot |
| D2 link | header FEC and integrity check pass: **confirmed** | slot type Golay, CSBK CRC |
| D3 content | open fields decoded | colour code, talkgroup, source id, site id |
| D4 payload state | payload read, or its protection named | "AES-256, key id 0x12" from the PI header |

**Definition of done for a waveform**

1. Record: every number has a source; the record parses and passes the library check.
2. Verifier: a false-alarm bound, measured on noise and on the other waveforms of its band (zero false
   verifications over the negative set), and a detection curve against SNR on synthetic frames.
3. Demodulator: round trip on synthetic frames at four SNRs with random carrier and timing offsets;
   `integrity_bits`, open fields and payload state reported; zero false passes over the negative set.
4. Golden vectors from the standard or from an independent implementation, where either exists.
5. Seen on a real capture, or listed in the "not yet seen on air" table with the reason.
6. Runs on NumPy and on CuPy with the same results; batch throughput recorded in the benchmark table.

Most waveforms are thin. They sit on a few shared engines, built once in `nacw/core/dsp`:

| Engine | Shared chain | Waveforms that ride on it |
|---|---|---|
| FSK burst | discriminator, matched filter, sync correlation, slicer, whitening, CRC | BLE, Bluetooth BR, DECT, 802.15.4g, Z-Wave, AIS, UAT, POCSAG, FLEX, TPMS, weather sensors, security sensors, radiosondes |
| 4-level FSK voice / trunking | symbol slicer on 4800 or 2400 sym/s, 48-bit class sync, Golay / BCH / trellis | P25 phase 1, DMR, NXDN, System Fusion, D-STAR (GMSK), M17 |
| OFDM | cyclic-prefix timing, FFT, pilots and equaliser, QAM demap, convolutional / turbo / LDPC / polar | Wi-Fi a/g/n/ac/ax/be, LTE, NR, HD Radio, ATSC 3.0, DJI DroneID, ENG links, DOCSIS leakage |
| DSSS / CDMA | code correlation, despreading, tracking | 802.11b, 802.15.4 O-QPSK, GPS and other GNSS, Globalstar, CDMA pilots |
| Single-carrier PSK / QAM / VSB | RRC matched filter, timing and carrier recovery, unique-word correlation | ATSC 1.0, VDL Mode 2, P25 phase 2, TETRA, Iridium, Inmarsat, Meteor LRPT, GOES HRIT, SDARS, microwave links |
| Pulse | pulse detection, time-of-arrival deinterleaving, pulse-position decode | Mode S / ADS-B, Mode A/C, DME / TACAN, every radar (PRI, pulse width, scan) |
| Analog and tone signalling | AM / FM demodulation, tone and subcarrier detection, AFSK modem | FM stereo / RDS, NOAA SAME, APRS, ACARS, VOR / ILS, CTCSS / DCS, MDC-1200, EAS |
| Chirp | dechirp, FFT peak tracking | LoRa (all users), FMCW altimeters, CODAR |
| On-off keying | envelope slicer, pulse-width and Manchester decode, repeated-frame vote | remotes, key fobs, ERT meters, RFID readers, garage doors |

## 3. Architecture

### 3.1 Data flow

```
                        ARGUS (live)                                       files (offline)
   detector mask -> signal_snipper -> SnippetBatchMessage         wideband .sigmf-data + detector boxes
                     IQ on the GPU, one snippet per detection                     |
                                  |                                               |
                     SnippetSource (zero copy)                         CaptureSource (GPU channelizer)
                                  \_______________________  _______________________/
                                                          \/
                                                  Emission (IQSource + box + window)
                                                          |
                 tracker: joins emissions of one emitter across frames; remembers what it already knows
                                                          |
   stage 1   batch SDW measurement -> match against the library (bands table + waveform records) -> candidates
                                                          |            every emission; cheap; batched by length
   stage 2   per candidate waveform: resample to its canonical rate -> template correlation, structure tests
                                                          |            top candidates only; batched per waveform
   stage 3   demodulate -> FEC / integrity -> open fields, payload state
                                                          |            verified candidates only; inside a time budget
                                         Classification (label, level, confidence, fields, payload)
                                                          |
                 ARGUS: labels into the snippet annotations (sink) + class markers (dashboard)
                 offline: SigMF annotations (`nacw:` namespace), emitter report, CSV
```

### 3.2 Contracts (in the repository today)

`nacw/core/types.py`: `Emission`, `IQSource`, `Candidate`, `VerifyResult`, `DemodResult`,
`Classification`, `Level`, `Payload`. `nacw/core/backend.py`: one code path for NumPy and CuPy
(`xp_of(array)`), and `from_device_pointer()` which wraps an ARGUS snippet's device buffer without a copy.
`nacw/stage2_verify/base.py` and `nacw/stage3_demod/base.py`: the two classes a waveform file subclasses.
`nacw/core/registry.py`: finds a waveform's stage objects by id.

### 3.3 The library becomes two tables

Today one entry is a waveform in a band context (`cell_700_dl`), and LTE's numerology is repeated in
eleven of them. Target:

- **Bands table** (`stage1_lut/bands_us.yaml`), from the FCC allocation table: for each segment the
  services, the rule parts, the coarse label a band-only match may give (`cellular_downlink_700`), which
  waveforms are expected there and at which site types. This is the prior.
- **Waveform records** (`stage1_lut/waveforms/<id>.yaml`): one per air interface, with its descriptor and
  the list of band segments and channel rasters where it is deployed.

Stage 1 scores a detection against the waveforms the bands table expects at that frequency, plus the
waveforms that can be anywhere (spurs, jammers, unintentional emitters). The migration is its own step
(phase 2) guarded by the regression suite, because the present matcher's zero-wrong-label result was hard
won and its rules must carry over one by one.

**Site profiles.** A sensor is told what kind of place it is in (`--site coastal_port`, or a list). The
profile reweights the prior: AIS is expected at a port and suspicious in Kansas. Profiles come from the
site matrix in section 1 and never forbid a waveform; they only move the prior.

### 3.4 GPU design rules

Measured on the GB10 on 2026-12-19 (CuPy 14.3, batch of 256 emissions of 65 536 complex samples, which is
34 ms of a fully occupied 491.52 MSps band):

| Primitive | GPU | CPU today |
|---|---|---|
| FFT of the batch | 2.9 ms | 132 ms |
| PSD (64 segments of 1024) | 4.2 ms | 477 ms |
| FM discriminator | 4.2 ms | - |
| Envelope and burst edges | 6.0 ms | (45 % of the 0.53 s per track) |
| Correlation, 64 emissions against 16 templates at full length | 28 ms | - |
| Syndromes of 1 000 000 candidate frames against 24 parity checks | 7.9 ms | - |

So stage 1 fits inside real time for a fully occupied band when it has the GPU to itself, and full-length
correlation is the expensive operation, which is why stage 2 runs on few candidates at canonical rates.

1. **Everything is a batch.** A primitive takes `(emissions, samples)`. Emissions are bucketed by length
   (powers of two) and resampled once to the candidate waveform's canonical rate (BLE at 4 samples per
   symbol, LTE at 1.92 MSps, DMR at 48 kHz), so shapes are fixed and FFT plans and templates are reused.
2. **No host round trips in stages 1 and 2.** Stage 3 moves only packed bits to the host, and only for
   protocol parsing.
3. **Shared intermediates.** The discriminator output, the envelope and the PSD of an emission are computed
   once and reused by every verifier that asks (`Emission.cache`).
4. **Checks as linear algebra.** A CRC or BCH syndrome is a matrix product over GF(2): a million candidate
   frames are checked in one multiply. Sync search is one FFT correlation against a template bank.
5. **Custom CUDA only where arrays do not reach**: burst run-length encoding, Viterbi, later LDPC, polar
   and turbo decoding (NVIDIA's Sionna and Aerial decoders are candidates to reuse for LTE and NR SIB1).
6. **A time budget, not a cap.** Each frame has a budget; work is ordered by candidate score over cost;
   what does not fit is deferred or dropped and counted.
7. **Classify emitters, not snippets.** The tracker remembers a confirmed emitter. A broadcast station or
   a cell is decoded once and then only re-checked cheaply; the GPU goes to what is new.
8. **The same code on NumPy.** Tests and people without a GPU run the identical files.

### 3.5 Plugging into ARGUS

ARGUS's contract (Holohub `usrp_wideband_signal_detection`, README section 9): a classifier is an operator
with `spec.input<SnippetBatchMessage>("in")` wired to the snipper's `snippets_out`, configured from a
`signal_classifier` block. Each snippet carries its IQ on the device.

| Tier | How | Copy of the IQ | When |
|---|---|---|---|
| T0 offline / daemon | `nacw classify <preprocessed dir>` or a daemon that follows the sink's output folder (how the demo's classifier runs today) | disk, then one host-to-device transfer | works after phase 1 |
| T1 in-graph | a small C++ operator in Holohub, `SnippetClassifierBridgeOp`, holds the snippet buffers alive, hands their device pointers to `nacw.integrations.argus.classify_batch()` through an embedded interpreter, and emits the labels to the sink and the dashboard. Asynchronous: the graph never waits on a decode. | none | phase 4 |
| T2 native kernels | the few hot loops that profiling singles out become CUDA kernels behind the same Python functions | none | when measured |

Additions ARGUS needs, all small: an output message carrying label, level, confidence, payload state and
decoded fields per snippet; a way for the classifier to ask the snipper's ring buffer for a longer or
wider cut of one track (RDS, FLEX and an LTE MIB need tens of milliseconds to a second of one emitter);
a per-frame noise-floor estimate alongside the snippets.

## 4. Phases

| Phase | Content | Proof | State |
|---|---|---|---|
| 0. Own repository | Split with history; package skeleton and contracts; legacy code moved into the stage layout, one file per waveform; pytest suite pinned to the November numbers; data-root fix | every baseline reproduced bit for bit | **in progress** |
| 1. GPU core | Backend-neutral DSP primitives; batched channelizer; stage 1 measurement ported and batched; benchmark harness; confidence ladder switched on | same labels as phase 0 on all captures; 50x on stage 1 | next |
| 2. Three real stages for what exists | The twelve decoders split into verifier + demodulator on the engines; integrity bits and payload state; LTE MIB, DMR slot type, UAT Reed-Solomon so they can confirm; library migrated to bands table + waveform records | round trips, negative sets, real captures (RDS, BLE, LTE, P25, DMR, FLEX decodes still found) | |
| 3. Build-out | The US map, in priority order, engine by engine (section 5) | definition of done per waveform | |
| 4. ARGUS in-graph | Bridge operator, tracker with emitter memory, time budget, output message, dashboard class markers | live on the X410 at 491.52 MSps without lowering the detector's packet rate | |
| 5. Truth and scale | Truth-by-decode datasets, false-positive audits on long recordings, per-site evaluations (indoor, rooftop, coast) | precision measured against decoded truth, not band plausibility | |

## 5. Build order

Priority = how often a US sensor meets the waveform (across site types) x how much of it is open x how
much of its chain already exists. The priority column of the tables in section 1 applies this; the waves:

1. **What exists, made three-stage** (phase 2): ADS-B / Mode S, FM + RDS, BLE advertising, LTE downlink,
   POCSAG, FLEX, ERT, P25 phase 1, DMR, DECT, 802.15.4, UAT.
2. **Everywhere, every day**: Wi-Fi (802.11b beacons, OFDM L-SIG and MAC header, HT / VHT / HE / EHT
   recognition from the preamble), NR SSB and MIB, LTE MIB and SIB1, LTE / NR uplink structure, Bluetooth
   BR/EDR access code, BLE data channels and 2M / coded, ATSC 1.0 field sync and PSIP, HD Radio, NOAA
   weather radio and SAME.
3. **Outdoor and roadside**: AIS, ACARS, VDL Mode 2, Mode A/C, DME / TACAN, APRS, NXDN, P25 phase 2 and
   trunking control channels, analog FM with CTCSS / DCS, TPMS, LoRa, Z-Wave, Wi-SUN / smart-meter mesh,
   RFID readers, toll tags, C-V2X.
4. **Site specific**: marine DSC and voice, radars by PRI and pulse width (NEXRAD, ASR, ARSR, TDWR, marine
   S-band), VOR / ILS, AeroMACS, rail (EOT / HOT, ATCS, PTC), wireless microphones, ENG links, ATSC 3.0,
   WMTS, industrial FHSS, CBRS specifics, drone links and Remote ID, DJI DroneID.
5. **From the sky**: GPS and other GNSS by despreading acquisition, Iridium, Globalstar, Inmarsat, Orbcomm,
   Meteor LRPT, GOES HRIT, SDARS, Cospas-Sarsat beacons, direct-to-cell, the ISS and amateur satellites.
6. **Named, not decoded**: unintentional emitters (switching-supply combs, cable leakage, microwave ovens,
   RF lighting), jammers and boosters, proprietary links whose framing is unpublished. A good name for
   these removes most of what is left as `signal`.

## 6. How it is tested

- **Pinned baselines.** The November results are assertions: measurement 17 / 17 at 20 dB, decoders 46 / 48,
  comb pass 61 / 61, synthetic end to end 166 exact and 0 wrong of 189, and row-for-row equality on nine
  real stress captures.
- **Negative sets, per waveform.** Every verifier and demodulator is run against noise, against every other
  waveform's synthetic frames, and against real captures of bands where it cannot be. Any pass is a bug.
- **SNR curves.** Detection probability of each verifier and decode rate of each demodulator from -5 to
  30 dB, recorded, so "minimum SNR" in the tables is measured.
- **Golden vectors** from the standards and from independent implementations.
- **Truth by decode.** A confirmed decode is ground truth for stage 1 and stage 2 on the same emission:
  real captures score the earlier stages without hand labels.
- **Both backends.** Each test runs on NumPy; GPU tests assert the same results on CuPy.
- **Benchmarks.** Samples per second per stage and per waveform on the GB10, as a regression gate.

## 7. Ideas beyond the request

Ranked by what they add.

1. **An emitter memory.** Classify emitters once and remember them (frequency, identity, last seen). Most
   of the band-time is the same broadcast stations and cells; this frees the GPU for what is new, and
   turns the output into a list of emitters with a "new since yesterday" view.
2. **Identities checked against public records.** Decoded call signs, cell identities and network codes,
   aircraft addresses, vessel MMSIs, system ids can be looked up: FCC ULS and LMS (who is licensed on this
   frequency near this location), the FAA registry, MMSI country codes. With the sensor's position the
   license database becomes a site-specific prior: the stations that should be there.
3. **"Should not be here" as a result.** A verified waveform outside its allocation (a GPS jammer, LTE in
   the wrong block, an oscillating booster, a pirate FM station) is more interesting than a correct label.
   Report it as an anomaly instead of leaving it as `signal`.
4. **Unknowns that cluster.** Detections that match nothing are grouped by their descriptor vector. A
   cluster that keeps returning is a waveform the library lacks, with its parameters already measured.
5. **Feedback to the detector.** A decode knows the true extent of what it decoded (an LTE MIB states the
   carrier bandwidth, a BLE header the packet length). Corrected boxes are better training labels for the
   detector and for the ARGUS dataset.
6. **Tasking the snipper.** Let the classifier ask for a longer or wider cut of a track. Without it,
   anything that needs more than one frame of one emitter cannot confirm in live mode.
7. **Confirmed decodes as training labels.** Every confirmed emission is a free, certain label for the
   encoder work in PANOPTES: real signals, real channels, no hand annotation.
8. **Identify, do not intercept.** Keep what proves the waveform (the check passed, the message type, the
   network and station identifiers) and by default do not store message content or personal identifiers:
   pager text, device addresses and the like are redacted or hashed unless a flag says otherwise. US law
   limits the interception and disclosure of some of these contents (18 U.S.C. 2511, 47 U.S.C. 605);
   never attempt decryption. Worth settling before the pager and cellular decoders grow.
9. **Receiver artefacts as first-class entries.** Images from IQ imbalance (the same signal mirrored about
   the centre), ADC spurs, intermodulation of the two strongest emitters, and a terminated-input reference
   capture per radio and gain to map the spur comb.
10. **Pairs and groups.** Uplink and downlink at the band's duplex spacing, a packet and its ACK, the three
    BLE advertising channels, a hop set: evidence that no single detection holds.
11. **Below the noise.** Coherent integration across repeats (LTE and NR synchronisation signals over many
    frames, GPS codes over many periods) finds what the detector cannot draw a box around. A scheduled
    blind search of the bands table, independent of the detector.
12. **Both X410 channels.** With two antennas the phase difference separates two emitters on one frequency
    and gives a bearing per emitter.
13. **A datasheet per waveform**, generated from the record and the stage classes: parameters, sources,
    tests passed, measured minimum SNR, GPU cost. The table in section 1 is the index of these.
14. **A SigMF extension** (`nacw`) with a schema, so labels, levels and decoded fields are readable by
    other tools.

## 8. Decisions taken, and ones that are yours

Confirmed by Sage (2026-12-19):

- The second stage is called signature verification.
- US only for now; Canada and Mexico are future work (section 10).
- The repository lives at `github.com/Trudes808/North-America-Common-Waveforms-LUT`.
- Bulk work (implementation, research, generated documents) goes to Opus or smaller models; Fable is kept
  for the reviews that matter.

Taken (say so if you want them otherwise):

- Package name `nacw`; stage folders `stage1_lut`, `stage2_verify`, `stage3_demod`, plus `synth`.
- CuPy as the GPU backend, behind one backend module, with NumPy as the reference. PyTorch stays possible
  for learned components; the DSP does not depend on it.
- The sweep collector moved here with the manifest it is driven by; ARGUS-RFAI-Dataset keeps only the
  N320 stress-matrix scripts.
- Confirmation needs at least 24 integrity bits net of the search.

Yours:

- A licence (ARGUS-RFAI-Dataset has none; Holohub is Apache-2.0).
- Idea 8, the default for storing decoded content.
- When to merge the removal of the classifier into ARGUS-RFAI-Dataset (`1340c5c` on
  `lut_classification_experiment_sage_dev`, local, not pushed).

## 9. Not planned

Decryption of anything. Decoding of user traffic on cellular or Wi-Fi beyond the broadcast and header
fields that identify the network. Anything above 7.2 GHz.

## 10. Future work: Canada and Mexico

Parked on 2026-12-19. What will differ, so the design leaves room for it: band plans (Mexico's 700 MHz APT
plan, the 2.5 GHz and 3.3 to 3.6 GHz bands, Canadian 3.5 / 3.8 GHz and 600 MHz blocks), legacy air
interfaces still on the air (GSM and UMTS), public-safety systems (TETRA and TETRAPOL in Mexico), channel
plans for broadcast, and the licence-exempt rules. The bands table is per region (`bands_us.yaml`); the
waveform records are shared. Whatever the researchers had already confirmed for the two countries is kept
in `docs/catalog/` under `ca` and `mx`.
