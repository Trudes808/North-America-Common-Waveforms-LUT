# Phase 20A: the label in the detection annotation

Branch `phase20a-annotations` from `main` `676d209`. Not pushed. 2026-12-24. Scratch: `<scratchpad>/p20a/`. The page for users is [`docs/ANNOTATIONS.md`](../../ANNOTATIONS.md).

## What a reader of an annotation now gets

1. Every detection says `unknown`, `soft` or `hard` in one closed field, beside the unchanged label text and the finer level.
2. A second closed field, `nacw:basis`, says where the label comes from, and `nacw:own_evidence` whether anything decoded or matched in that very region carries it.
3. The false-alarm bound, the integrity bits and the payload state are fields where they exist, no longer only words in a text.
4. Emitters found under a wide box have regions of their own, marked `nacw:source: emitter_search`, and a reader who wants the detector's boxes only filters on that field.
5. The file is complete, sits in a folder of its own while the input stays as it was, has a published schema, and `nacw check-annotations` tests it.

![The labels of 0.12 s of an FM look, drawn from the written file](../../figures/phase20a_annotations.jpg)

`tools/plot_annotations.py` drew it from the annotation file and the samples alone: the FM look at 50 MSps, 86 to 110 MHz. Yellow is soft, red hard, grey unknown, blue dashes are the regions the
tool added. The red box over 94.4 to 96.1 MHz holds stations at 94.7 and 95.5 MHz; each has its own region.

## Proof

**No label, level or confidence changed.** The nine looks of the reviewer's reference, whole, on the device engine, with the labelled metadata written: 16,430 boxes, 0 differ in label, level, waveform or `how`; 0 differ in
any column the reference has (`lut_boxes.csv` 16,430 rows, `lut_regions.csv` 759, `lut_emitters.csv` 33). No pinned file was touched (`tests/data/phase20a_changes.md`).

**What was written for them:** nine files with 16,430 detector annotations, one per CSV row, each with its row's label, level, confidence, type and basis, and 33 added regions, one per emitter row. All nine pass
`nacw check-annotations`. Of 3,175 verified or confirmed boxes 2,840 carry a bound and 2,202 integrity bits. 334 confirmed boxes have bits and no bound (their check passed, the signature alone did not reach the
threshold), and one box labelled `emitters` has neither.

**In place, on real metadata** (a copy of the snippet metadata of the 2026-11-10 sweep in scratch, no samples, stage 1 by band only): 18,964 snippet files written and all pass; a second run left every file byte for byte
as it was; the default run on the same input gave 34 recording files, all pass, with the same counts (13,377 unknown, 5,587 soft).

**`--split-wide`** on the 25 MSps trunked-radio look (NumPy): 36 children and 12 emitters became regions, the file passes. One channel can be found by both searches and then has two regions, told apart by `nacw:source`.

**Suites**, all exit 0. The CPU runs started on `ede5f47`, the GPU runs on `e999b14`; no file under `nacw/`, `tools/` or test code differs between them and the head.

| Suite | GPU | NumPy |
|---|---|---|
| fast | 2,588 passed | 2,270 passed, 318 skipped |
| nine captures and four derived looks | 13 passed (`batch-cupy-device`) | 13 passed (`batch-numpy`) |
| `tests/test_argus_*.py` | 72 passed | 56 passed, 16 skipped |
| live-loop list | 201 passed | not run (asked for once) |

28 of the tests are new (`tests/test_annotations.py`). Not run: the synthetic set, `legacy`, `batch-cupy` with host stages, the complete negative sets; no stage was changed.

## Fields

Full text in `docs/ANNOTATIONS.md`. New: marked *.

| Where | Fields |
|---|---|
| every detection | `core:label`, `nacw:label_type`*, `nacw:level`, `nacw:confidence`, `nacw:basis`*, `nacw:own_evidence`*, `nacw:source`* |
| where it applies | `nacw:waveform`, `nacw:entry`, `nacw:log10_pfa`*, `nacw:integrity_bits` (until now the track's only, inside `nacw:track`), `nacw:payload`, `nacw:encryption`, `nacw:also`* (file mode), `nacw:contains`*, `nacw:evidence`* (file mode) |
| detail | `nacw:box` (with `box`*, the number in the track), `nacw:track`, `nacw:emitters`; `nacw:detections`* for a box made from masks or snippets |
| added regions | `nacw:emitter`* or `nacw:split`* |
| live sidecars | `nacw:level_text`, `nacw:final`, `nacw:identity` as before |
| global | `core:extensions` declares `nacw`*; `nacw:run`* |
| `lut_boxes.csv`, at the end | `label_type`*, `basis`*, `log10_pfa`*, `integrity_bits`* |

Choices made:

- **Hard means a bare name.** In file mode that is the same as confirmed. In the live loop an estimate `~name` can carry the level `confirmed` of its channel's ledger entry though these samples were not
  decoded; it is written soft, basis `channel_entry`. File mode writes a slice of a confirmed always-on station bare, hence hard, with basis `emission_slice` and `own_evidence` false. So the same
  station's slices are hard in a file and mostly soft live. This follows the labels as they are; changing it would change labels.
- **`identity_elsewhere` has `own_evidence` false.** The box holds frames of its own, but alone they would not carry the label.
- **The bound of a slice** is its track's, or, where the box takes its level from a carrier in it (17A), that carrier's: `emitters.carriers_of` is asked again after the labels are final
  (`cascade.box_figures`; no label reads the result). A box labelled `emitters` from verified up (30 of 60,960) has neither bound nor bits: the code that labels it keeps none.
- **All rows of `lut_emitters.csv`** become regions, those the ladder settled on a track (`found_by: track <n>`) included: a station's channel is a region whoever found it.
- **`nacw:payload` on more boxes than before.** It was written only where the box had its track's waveform; now also from the box's own decode. On these new places the encryption text stops before a key id or message
  indicator (P25, DMR).
- **The date** of `nacw:run` would make every second run differ. A file that would change in its date only is left alone.
- **`--in-place` with masks** writes one annotation per box into the recording's own metadata; the next masks run replaces them.
- **`--in-place` on a snippet folder** cannot hold the added regions (they belong to no snippet). A note says how many were left out.
- **Annotations are sorted** by `core:sample_start`, as SigMF asks, if the detector's were. The `annotation` column of `lut_boxes.csv` therefore counts without the added regions.
- **`nacw lookup`** writes the same fields and passes the check. It now removes the classifier's fields from an annotation it overwrites; before, they stayed beside a label they did not belong to.

## `how` to `basis`, over the 61 looks

Counted on the stored runs `<scratchpad>/p17v/lfin` (60,960 boxes; one box differs on today's code).

| `how` | level | `nacw:basis` | boxes |
|---|---|---|---|
| own events | confirmed | `decoded_here` | 4,757 |
| own events | verified | `matched_here` | 1,078 |
| identity-linked | confirmed / verified | `identity_elsewhere` | 1,898 / 24 |
| always-on track | confirmed / verified | `emission_slice` | 2,365 / 1,247 |
| always-on track | best guess | `track_estimate` | 103 |
| track estimate | best guess | `track_estimate` | 8,446 |
| emitters | confirmed / verified / best guess | `emitter_inside` | 29 / 1 / 74 |
| piece of an emitter | best guess | `emitter_piece` | 3,452 |
| licensed band; burst in a shared band | best guess | `rule_band_timing` | 350; 900 |
| clock interference | best guess | `rule_clock_line` | 22,902 |
| receiver artefact | best guess | `rule_receiver_line` / `rule_receiver_image` | 115 / 7 |
| none; contains | detected | `none` | 12,403; 809 |
| track label (`--band-evidence`) | any | `track_band` from verified up, else `track_estimate` | 0 |

By label type: unknown 13,212, soft 38,699, hard 9,049. Of the hard ones 4,786 have evidence of their own (4,757 decoded in the box, 29 through emitters with frames in it).
`parameter_match` occurs on split children and in the look-up, `channel_entry` in the live sidecars.

## Decoded content in annotations today

Nothing here was changed. Read from the code and from one run of every waveform's test transmitter; no recording was looked into.

**Where it sits.** `argus:decode.fields` holds the demodulator's complete `fields` and `argus:decode.evidence` its summary, on every annotation of a track with a decode. `nacw:track.verified_by` holds the verifier's or
demodulator's sentence, `nacw:track.coexist` the identity of coexisting waveforms, `argus:estimate_evidence` stage 1's text. The live sidecars have `nacw:identity` only (codes of infrastructure, no names).

| Waveform | Device addresses, names, unit or group ids, user content in `argus:decode` | In the summary too |
|---|---|---|
| Bluetooth LE advertising | `adv_addresses`, `names` | names: "names `<redacted>`" |
| Bluetooth LE data | access addresses of links (`links`), `crc_init` | access address |
| Bluetooth BR/EDR | `laps`, `uap`, `fhs` (LAP, UAP, NAP: a full device address; class of device) | no |
| BLE beacons and trackers | `static_ids` of beacons | no |
| Wi-Fi 802.11b, a/g, n, ac, ax, be | `ssids`, `bssids`, `rsn` keyed by BSSID, where MPDUs were read | SSIDs |
| Wi-Fi Direct / NAN, AWDL | `ssids` (may hold a printer's or person's name), `bssids` | no |
| 802.15.4 | `frames` with `src`, `dst`, `pan`; `pans` | PAN id |
| P25 | `link_control` with `source`, `tgid`; `hdu` with `tgid`, `mi`, `kid`; `mi`, `kid` | no |
| DMR | `lc` with source and destination ids; key id and message indicator | ids; key id and indicator also in `nacw:encryption` |
| FLEX, POCSAG | `capcodes`; `addresses` (RIC) | capcodes, RIC |
| Itron ERT | `packets` and `meters` with meter `id`, and `consumption` | meter ids |
| Mode S / ADS-B, UAT | `icao` / `addresses`, `callsigns`; UAT `positions` | call signs |
| DECT | `rfpi` (base station identity) | RFPI |
| P25 encryption text | key id in `nacw:encryption` (for an algorithm other than clear) | - |
| ISM FHSS beacon A | `system_preset` (the system's identity) | no |

Broadcast and infrastructure identities, by design: FM (`pi`, `callsign`, `ps`, and `radiotext_segments`, which is broadcast text), HD Radio (call sign, facility id, slogan), ATSC (TSID, channel names), LTE, NR,
NB-IoT, LTE-M (PCI, MIB fields), P25 `nac`, DMR colour code, SAME (complete header, sender). LoRa, NOAA voice, LTE and NR uplink: nothing of the kind.

None of the fields added by this package holds any of it: `nacw:evidence` is made of counts, waveform ids, frequencies and bounds. **The reach did change:** a run on masks used to write no annotation at all and
now writes `argus:decode` into `annotated/` by default, like the other inputs.

## What changed for callers

- `nacw classify` without an option used to edit the input; now it writes `<report folder>/annotated/<recording>.sigmf-meta`. A caller that wants the old behaviour adds `--in-place`.
- **No caller in `tools/` or `tests/` relied on the old default**: the five tools that run `classify` (`audit_gpu_stages`, `bench_ladder`, `live_look`, `wideband_looks`, `x410_491_lut_run.sh`) and the tests that do pass
  `--no-write` already. None was edited.
- With masks, labelled metadata is written where nothing was.
- New: `--out-dir`, `--in-place`, `--no-added-regions`, `nacw check-annotations`, `tools/plot_annotations.py`. `lut_summary.json` has `written_to` and `regions_added`.
- `--out-dir` is refused before any work when it would overwrite a metadata file the run reads, or the one beside the samples.
- `nacw lookup` still writes in place by default; the brief named `classify` only.

## Not done, and for the owner

1. **Decoded content** (PLAN section 8): should `argus:decode` be written in full by default, now that every run writes an annotated file? The table above is the basis. Until decided, treat an annotated file of real captures as
   holding addresses and names.
2. **`nacw lookup`** still edits its input by default. Change it as `classify` was?
3. **Hard for a slice without a decode of its own**, in file mode but not live (above). `nacw:own_evidence` tells the two apart; is that enough for the ground-truth use?
4. The live sidecars have no bound and no bits: `SnippetLabel` does not carry them. The C++ side is unchanged; `docs/ARGUS_BRIDGE.md` lists what it would have to carry.
5. Keys that read badly and were left: `nacw:entry` is a library record in file mode and a ledger entry live; `nacw:also` lists waveform ids in file mode and labels live; `argus:estimate_source` still names phase 6B;
   an HD Radio region is labelled `FM_broadcast/MP3`, where MP3 is the station's service mode.
6. `argus:decode` and the contents of `nacw:track` have no schema beyond their first keys.
