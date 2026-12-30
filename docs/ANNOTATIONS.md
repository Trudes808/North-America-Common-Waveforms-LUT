# The labelled annotation

What `nacw` writes into SigMF metadata: for every detection a soft label, a hard label, or the statement that it is unknown; where that label comes
from; the regions the tool adds for emitters it found inside a detector box; and, since phase 21T, boxes with an emission's own start, stop and band edges in the place of
detector boxes that are clearly too wide for it. Schema version 1.2.0 (1.1.0 had no tight boxes, 1.0.0 no `packet_here`); a file without them says 1.1.0.

- The definition in code: [`nacw/core/annotation.py`](../nacw/core/annotation.py). Every writer takes its fields from there.
- The machine-readable schema (JSON Schema): [`nacw/core/annotation_schema.json`](../nacw/core/annotation_schema.json), or `nacw check-annotations --schema`.
- The check: `nacw check-annotations <file or folder> ...`, exit 0 when everything keeps to the schema and to the rules below.

## Where it is written

| Command | Writes |
|---|---|
| `nacw classify <input>` | one complete `<recording>.sigmf-meta` per recording into `<report folder>/annotated/` (`--out-dir` names another folder). **The input is never changed.** The samples are not copied: the file has the recording's name, so it can be put beside the `.sigmf-data` as it is |
| `... --in-place` | into the input. Annotated SigMF: its annotations. Snippet folder: every snippet's annotations and the label column of `manifest.csv`; the added regions have no snippet and are left out, with a note. Masks: one annotation per box into the recording's own `.sigmf-meta` |
| `... --no-write` | reports only |
| `... --quick --attempt-decode` | the first answers only: no waveform beyond those the look-up proposes for a box and the emitter search (below). Without `--attempt-decode` the look-up alone |
| `... --time-budget 600` | no further question once 600 s have gone into a recording; what was left unasked is listed |
| `... --no-added-regions` | no regions for emitters and `--split-wide` children |
| `... --no-tighten` | the detector's boxes as they came, a file of schema 1.1.0 |
| `... --tighten-level verified` | a box also gives way to an emission that was verified, not only to a confirmed one (below) |
| `nacw lookup <input>` | in place, as before (`--no-write`: not) |
| `nacw argus-follow <folder>` | `labels/<file>.sigmf-meta`, beside the reports |

- **Input kinds.** An annotated recording keeps every annotation it has, those without frequency edges untouched. Masks and snippets are no annotations of
  the recording, so each box becomes one, marked `nacw:detections`; a later run on masks or snippets replaces the ones so marked.
- **A second run gives the same file.** Added regions are never read as detections and are replaced; labels found in the input are not read. When only the date
  would differ the file is left alone, so `date` in `nacw:run` is the first run that gave these labels.
- A file is replaced as a whole (temporary file, then rename). Annotations are ordered by `core:sample_start`, unless the detector's were not: then they keep
  their order and the added ones follow.
- **Tight boxes are the default** of the file in `annotated/`. `--in-place` keeps the detector's boxes, which are the input's own. `lut_boxes.csv` lists the detector's boxes and
  their labels either way; `lut_tight.csv` the boxes that go out.
- The `annotation` column of `lut_boxes.csv` counts the input's annotations without the added ones.

## Reading it

```python
import json
anns = json.load(open("annotated/<recording>.sigmf-meta"))["annotations"]
boxes = [a for a in anns if a.get("nacw:source") in ("detector", "tightened", "remainder")]      # every emission once, each as tight as it is known
hard  = [a for a in boxes if a["nacw:label_type"] == "hard"]
```

`nacw.core.annotation.detector_annotations(meta)` gives back what the detector drew, tight boxes undone.

**`nacw:confidence` is not a measured probability.** It orders labels within a level: a best guess has the matcher's score, or a fixed value for a rule (at
most 0.95); a verified label 0.95 to 0.99 from its false-alarm bound; a confirmed one 1.0. Nobody has measured how often a label with 0.8 is right.
`nacw:log10_pfa` is a bound: the logarithm of the probability that noise or another signal gives this evidence, with the search paid for.

## Labels

Every name a label can be made of, with the records, the waveform ids behind it and the best level it can reach, is listed in [`WAVEFORM_STATUS.md`](WAVEFORM_STATUS.md#labels), generated from the look-up
records. `NAME` below is such a name. It is the name of a **record** (a service, a band or a family: `cellular_downlink_700`, `ISM_900MHz_device`; a record can keep another text for one of its waveforms, field `shown_as`), not of a waveform id: the id is in `nacw:waveform` and `nacw:also`.

| `core:label` | Says |
|---|---|
| `signal` | nothing named: an unknown, with `nacw:contains` where something inside it is known |
| `~NAME` | an estimate, best guess or verified (`nacw:level` tells which) |
| `NAME` | confirmed |
| `~NAME/variant` or `NAME/variant` | the same, with a kind: from stage 1 one of the record's variants, from verified up what the demodulator read (a mode, a rate, a maker: `WiFi_2.4GHz/OFDM`, `LoRa_US915/62.5 kHz SF7`). A box verified by the signature of 802.11n, ac, ax or be names that format as well (`~WiFi_5GHz/HE_ax`): the signature is the format's own |
| `WiFi_OFDM_5MHz` | 802.11 OFDM on a 5 MHz channel, shown by its signature or by a frame. It is on the record of the drones' links because some drones use it; `Drone_control_video_OFDM/DJI_5MHz` is said only where a frame that passes carries the maker's address |
| `~A\|B`, `~A\|B\|C` | "A or B": stage 1 could not separate two or three records and no later stage has; more than three stay `signal`. In the live loop also the entries that explain a box equally well |
| band and family names alone | the last rules: a burst in a band licensed to one service takes that record's name (`~cellular_uplink_850`), one in a band two services share a name that says so (`~pulses_3.45GHz_cellular_or_radar`); basis `rule_band_timing` |
| `~DC_spur_LO_leakage`, `~receiver_clock_line`, `~receiver_image` | a product of the receiver: its oscillator (a line at the tuned frequency that is there all the time and holds a good part of the box: an emission tuned to is not renamed), a line of its own, the copy of a stronger emission |
| `~clock_interference`, `~spur_comb`, `~spur_comb_1MHz` | lines of a clock whose source is not known; a comb of them carries its spacing |

The receiver's and the clock's names are best guesses and never more, as is every record without a waveform. An id whose highest level is below confirmed never gives a bare name by itself.

## Fields of an annotation

Always there on a detection or added region: `core:sample_start`, `core:sample_count`, `core:freq_lower_edge`, `core:freq_upper_edge`, and the first six rows. A field
that is absent has nothing to say.

| Field | Meaning |
|---|---|
| `core:label` | `signal`: nothing named; `~name`: an estimate (`~A\|B`: a tie); `name`: confirmed ([Labels](#labels)) |
| `nacw:label_type` | `unknown`, `soft` (best guess or verified), `hard` (confirmed: a decode that passed its integrity check) |
| `nacw:level` | `detected`, `candidate`, `verified`, `confirmed` (at least 24 bits jointly from the structure stage 2 located and a check of demodulated bits, net of everything tried, of which the check alone gives at least 12 (in most waveforms 16 or more)) |
| `nacw:basis` | where the label comes from, one of the words below |
| `nacw:own_evidence` | true: something decoded or matched inside this region carries the label |
| `nacw:source` | `detector`: the box came in; `emitter_search`, `split`: added by the tool; `tightened`: an emission's own box, in the place of a detected one that was clearly too wide for it; `remainder`: what is left of such a box |
| `nacw:confidence` | see above; on every label |
| `nacw:waveform` | waveform id, from verified up |
| `nacw:entry` | record of the library. In the live sidecars: the ledger entry |
| `nacw:log10_pfa` | the bound, from verified up, where there is one |
| `nacw:integrity_bits` | check bits that passed, net of the search; 24 or more confirm |
| `nacw:payload` | state of the payload: `clear`, `encrypted`, `encrypted_inferred`, `scrambled`, `proprietary`, `none`, `unknown` (live also `not_attempted`). Never content |
| `nacw:encryption` | the protocol's indicator as read, or why it was not |
| `nacw:also` | other waveforms at verified or above in the region (live: labels) |
| `nacw:contains` | waveforms whose events, or whose stations and channels, lie in the region and do not fill it: `waveform`, `level`, `events` (live, and in file mode for emitters: how many stations or channels) |
| `nacw:evidence` | one line for a reader |
| `nacw:box` | `box` (number within the track), `how` (free text behind the basis), `own_events`, `evidence`, `also` with levels; unless `--quick` also `attempts` and `unasked` (below) |
| `nacw:track` | the row of the track (the boxes grouped by frequency): its number, label, level and evidence. Not the box's label |
| `nacw:emitters` | emitters whose channel overlaps the box: `waveform`, `label`, `level`, `f_lo`, `f_hi`. Each has a region of its own with the same edges |
| `nacw:emitter` | on an `emitter_search` region: `part` (row of `lut_emitters.csv`), `fc_hz`, `found_by`, `channels_tried` |
| `nacw:split` | on a `split` region: `part` (row of `lut_regions.csv`), `of_track` |
| `nacw:tight` | on a `tightened` or `remainder` region: `part` (row of `lut_tight.csv`), `of` (the detected boxes, by `track` and `box`), `stated` (per axis the emission states: what its extent rests on) or `over_floor_db`. On a detected box that stayed as the parent of tightened ones: `part` and `children` |
| `nacw:detected` | the detections such a region stands in the place of, as they came in (`index`, `annotation`). Empty where the detected box is still there |
| `nacw:detections` | `masks:<model>` or `snippets`: the box was no annotation of the recording |
| `nacw:alternatives` | the records of a tie (band-only look-up; `classify` has them in `nacw:track`) |
| `nacw:level_text`, `nacw:final`, `nacw:identity` | live sidecars only: the level in the loop's words, no work pending, codes of infrastructure |
| `argus:detector_label` | the label the annotation came in with |
| `argus:estimate_*`, `argus:sdw`, `argus:decode` | the track's stage-1 estimate, measured parameters and decode, as before |

`argus:decode` and `nacw:track` carry what a demodulator read, for some waveforms device addresses and names; see the phase 20A report before publishing a file.

What the aviation waveforms of wave 3D put there: counts, kinds and codes of ground infrastructure, never what names an aircraft or says something. (The other waveforms: the table in the phase 20A report. `mode_s_adsb_1090`
and `uat_978` are older and do carry addresses and call signs.)

| Waveform | In `argus:decode` | Never returned by the demodulator |
|---|---|---|
| `air_band_voice` | channel, carrier offset, seconds keyed, modulation | audio |
| `ssr_mode_ac_reply_1090` | numbers of replies, of equal ones in a row, of possible altitudes, of SPI | the codes (identity, altitude) |
| `ssr_interrogation_1030` | numbers by format, to everybody or addressed | the addressed aircraft |
| `dme` | sender, channel, spacing, pairs a second; the letters a ground beacon keys | - |
| `acars_vhf` | blocks by kind | registration, flight, label, text |
| `vdl2_136975` | frames by direction and type | addresses, contents |
| `uat_978_ground_uplink` | a station's slot, TIS-B site id, UTC coupling; information frames by type | the station's position, contents |

And of wave 3E:

| Waveform | In `argus:decode` | Never returned by the demodulator |
|---|---|---|
| `p25_phase1_lsm` | network code, WACN, system, RFSS and site, channels, algorithm and key id | unit and talk-group numbers (`p25_phase1` is older and does return them) |
| `lmr_analog_nbfm` | seconds keyed, deviation, what verified it, CTCSS tone, whether a DCS code is sent | audio, the number of the DCS code |
| `aprs_ax25_1200` | frames, reports by class, hops asked and used | call signs, positions, texts |
| `packet_9600_g3ruh` | frames, their kind (UI, I, S, U) and length | call signs, addresses, positions, content |
| `mdc1200` | bursts by kind of operation | the unit number |
| `vhf_dsc_ch70` (2026-12-27) | calls by kind of format specifier, lengths | identities of vessels and coast stations, positions, times, every other field |
| `ais` | messages by type, stations by class | the station's identity, position, contents |
| `ysf_c4fm` | frames by type, call mode, data type, deviation, route | call signs, the squelch code (a group number) |
| `dstar` | headers read, through a repeater or not, emergency, kinds of slow data | call signs, texts, positions |

And of wave 3F:

| Waveform | In `argus:decode` | Never returned by the demodulator |
|---|---|---|
| `atsc3_tv` | broadcast stream id, station clock, frame timing, transform, guard interval, pilots and coding of preamble, subframes and PLPs | anything a PLP carries: service list, programmes (no PLP is decoded) |

And of wave 3G:

| Waveform | In `argus:decode` | Never returned by the demodulator |
|---|---|---|
| `landis_gyr_gridstream_900` | bit rates, frame kinds and lengths, how many frames pass the check, how many networks, how many frames are marked encrypted | addresses, clocks, uptimes, payloads, the check's start value (it names the utility) |
| `uhf_rfid_gen2_reader_900` | command types and counts, Tari, backscatter link frequency, encoding, session, target, Q | Select masks, handles, acknowledged numbers, access data; tags are not read |
| `neptune_r900` | how many messages, how many pass the check, their length | the meter number, the reading, flags: every field of the message |
| `itron_idm` | packets, how many pass both checks, IDM or NetIDM, packet length | the endpoint number, readings, intervals, counters, flags |

And of wave 3H:

| Waveform | In `argus:decode` | Never returned by the demodulator |
|---|---|---|
| `nordic_esb_2g4_gfsk` | bit rates, length of the check, counts of frames, devices, acknowledgements and packet ids, lengths of payloads and addresses | addresses, payloads (they may be what somebody types), in any form |
| `bluetooth_le_ext_adv` | channel, PHYs and coding, kinds of PDU, which header fields are present, octets of advertising data, the numbers of the AD types | advertiser addresses, set identifiers, names, the data |
| `microwave_oven` | kind of supply, on-time, mains frequency, how far the carrier moves, its centre, on-periods | there is nothing else in it |

And of the VHF navigation aids (2026-12-27):

| Waveform | In `argus:decode` | Never returned by the demodulator |
|---|---|---|
| `vor` | channel, carrier offset, subcarrier frequency, deviation ratio and depth; the station's Morse letters from a cut of about 15 s | the phase between the two 30 Hz modulations (the receiver's bearing), speech |
| `ils_localizer` | channel, carrier offset, depth of the two tones together, one or two carriers; the Morse letters from a cut of about 16 s | the difference of the two depths (the receiver's side of the course), speech |

And of the burst of 2026-12-27 (LRPT):

| Waveform | In `argus:decode` | Never returned by the demodulator |
|---|---|---|
| `meteor_m_lrpt` | whole frames, those with right words, frames of zeros, modulation, symbol rate, the spacecraft number | the frames' content: no picture is decoded |
| `zwave_lr_912` | frame count, lengths and types, beams, how many networks, whether the payload is a security encapsulation | home and node ids, sequence numbers, noise and power reports, payloads |

And of the trunked control channels:

| Waveform | In `argus:decode` | Never returned by the demodulator |
|---|---|---|
| `motorola_type2_control` | bit rate, words sent, passed and distinct, the share that passes, words by kind (first of a pair, system status, system number, other), the system's number | talk groups, radio numbers, what a word grants |
| `edacs_control` | bit rate, messages passed and distinct, the share that passes | everything a message says |

And of the wireless microphones (burst of 2026-12-27):

| Waveform | In `argus:decode` | Never returned by the demodulator |
|---|---|---|
| `wireless_mic_uhf` | carrier offset, width, deviation, frequency and deviation of the supersonic tone | sound: it is not demodulated |
| `iem_ifb_fm_stereo` | carrier offset, width, deviation, offset and deviation of the 19 kHz pilot, how well the difference signal is locked to it | sound: it is not demodulated |

And of 2026-12-27:

| Waveform | In `argus:decode` | Never returned by the demodulator |
|---|---|---|
| `dsrc_80211p`, `public_safety_4940` | channel width, how many frames pass the check per rate, frame lengths (least, median, greatest) | addresses, any header field, any octet of a body (a vehicle's message holds its position) |

And of the burst of 2026-12-27:

| Waveform | In `argus:decode` | Never returned by the demodulator |
|---|---|---|
| `gps_l1_ca` | satellites (PRN), Doppler, C/N0, how many navigation words pass the parity, how many preambles | the words and every field of them (time, orbit, health); no position is computed |
| `glonass_l1of` | channel numbers, Doppler, C/N0, how many time marks, how many navigation strings pass the check | the strings and every field of them (time, orbit, health); no position is computed |
| `galileo_e1_os` | satellites (SVID), Doppler, C/N0, how many page parts, how many pages pass the CRC | the pages and every field of them (time, orbit, health, search and rescue, authentication); no position is computed |

And of wave 3J (links of small unmanned aircraft):

| Waveform | In `argus:decode` | Never returned by the demodulator |
|---|---|---|
| `dji_droneid_ocusync` | bursts, messages whose checks hold, their kinds, lengths and version, shortest interval, SNR | the serial number, every position (aircraft, home, pilot), the clock, state flags, the identifier; no digest of them either |
| `dji_ocusync_link`, `dji_ocusync_uplink` | generation (1, 2, 3), reference symbols or hops counted, time on | nothing is demodulated: the coding is not public |
| `dji_lightbridge_link`, `dji_lightbridge_uplink` | bursts or hops counted, width | the same |
| `drone_wifi_link` (Wi-Fi from an address block of a maker of drones, its cameras and accessories included), `wifi_ofdm_5mhz` | the maker (by the registered address prefix or the maker's element), frames by kind, whether data frames are protected | addresses, network names, any octet of a body |
| `remote_id_astm_f3411` (Bluetooth LE), `remote_id_wifi` | kinds of message counted, carrier, senders told apart in memory | the aircraft's identifier, any position, the operator, texts, addresses |
| `wfb_broadcast_video` | frames and links counted | the link's number, the contents |
| `expresslrs_2g4`, `expresslrs_900` (a best guess at most) | air rate, spreading factor, packets counted | the packets (their check needs the bind phrase) |
| `analog_video_fpv` | television system, lines and field pulses counted | no picture or sound is formed |

And of the radiosondes (2026-12-27):

| Waveform | In `argus:decode` | Never returned by the demodulator |
|---|---|---|
| `radiosonde_rs41` | frames, blocks by kind, octets corrected, frame length, bit rate, channel | the sonde's serial number, frame number, position, measurements, settings |
| `radiosonde_dfm` | frames, bits corrected, chip rate, channel | the sonde's serial number, position, time, measurements |
| `radiosonde_imet4` | packets by kind, bit rate, channel | the sonde's position, time, measurements, what an attached instrument says |
| `radiosonde_lms6` | blocks, frames, octets corrected, bit rate, channel | the sonde's number, position, time, measurements |

Of the ids of 2026-12-27 without a row here (`cv2x_pc5`, `iridium`, `lte_laa_b46`, `sensor_telemetry_433`, `sirius_xm`, `sirius_xm_terrestrial`, `wifi_halow_80211ah`) their reports in `docs/dev/reports/` say what is read.

## Tight boxes

A detector box ends on the detector's cells, joins what lies close together and takes in skirts. What was decoded in it is placed to the symbol. So:

- A box is **clearly too wide** for an emission in it when it reaches more than one detector cell beyond it on a side, and by more than a quarter of its duration or half of its bandwidth in all.
- Such a box gives way to **one `tightened` region per emission** found in it, at least one of which must be confirmed (`--tighten-level verified`: verified). A region has the emission's own start, stop
  and band edges where its waveform states them (`stated`) and the box's where it does not; the emission's label and level; no decode.
- **What is left** stays open (`signal`) as `remainder` strips where it holds energy above the noise floor, from the first to the last detector row that does. What is 20 dB or more below
  an emission beside it (13 dB within half its width) while that one is on is its skirt and no remainder. More than six strips, or strips that are most of the box: the detected box stays as an open parent and lists what was drawn inside it in `nacw:contains`.
- A box one of its emissions fits is not touched, nor one named by something that has no place in it. A guess or an inherited label tightens nothing.

What each waveform states, with its source, is `extent` in its file under `nacw/stage2_verify/waveforms/`:

| `stated` | time | band |
|---|---|---|
| `burst` | first to last sample of the packet, all of it, also where the box held a part | |
| `frames` | first to last frame found of a transmission, within the box | |
| `decoded` | | from the frame's own fields or rate |
| `standard` | | the occupied width of the standard about the measured carrier |
| `measured` | | the carrier's edges in the averaged spectrum |

`lut_tight.csv` has one row per region that goes out: `part`, `kind` (`box`, `tightened`, `remainder`, `parent`), place, label and level as in `lut_boxes.csv`, `axes`, `time_from`, `band_from`, `boxes`
(track/box of the detected boxes), `detected_*` (their extent), `children`, `over_floor_db`.

In the live sidecars the detected region always stays, open, as the parent; its `tightened` children follow all detections of the file.

An added emitter region spans the first to the last thing its search found; where a detector's track settled the emitter, that track's boxes; else the
time searched.

## `nacw:basis`

| Basis | The label rests on | `how` it comes from |
|---|---|---|
| `none` | nothing, or only contents that do not fill the region | `none`, `contains` |
| `decoded_here` | frames decoded inside this region | `own events`, confirmed |
| `matched_here` | the waveform's signature inside this region | `own events`, verified |
| `identity_elsewhere` | frames here carry an identity that is confirmed elsewhere in the recording | `identity-linked` |
| `emission_slice` | an always-on emission verified or confirmed over a span that contains this region | `always-on track`, from verified up; `slice of an emitter` (tightened) |
| `emitter_inside` | emitters found by the search under the box hold most of its power | `emitters` |
| `emitter_piece` | the region lies in the band of an always-on emitter | `piece of an emitter`; live: at least half of the region lies in the emitter's band |
| `channel_entry` | live: what the ledger knows of the channel. From verified up: such signals were found there at another time, of this region nothing is known | (live) |
| `packet_here` | live: a search of the channel found a packet of the ledger entry inside this region | (live) |
| `track_band` | evidence anywhere in the track's band (`--band-evidence` only) | `track label`, from verified up |
| `track_estimate` | the label of the region's track, as an estimate | `track estimate`; `always-on track`, `track label` as best guesses |
| `parameter_match` | the region's own measured parameters | (split children, `nacw lookup`) |
| `rule_band_timing` | a burst of fitting width and length in a licensed or shared band | `licensed band`, `burst in a shared band` |
| `rule_clock_line` | a line of a clock of unknown source | `clock interference` |
| `rule_receiver_line` | a line of the receiver | `receiver artefact` |
| `rule_receiver_image` | the receiver's mirror image of a stronger emission, or a product of one (clipping, mixing) on a frequency where nobody sends | `receiver artefact`, record `receiver_image` |

`nacw:own_evidence` is true for `decoded_here`, `matched_here`, `packet_here`, and for `emitter_inside` from verified up (such a box holds frames of the emitter).
`identity_elsewhere` is false: the box holds frames, but alone they would not carry the label.

## Rules

- `unknown`, level `detected`, basis `none` and label `signal` go together.
- `hard` is a bare name and always at level `confirmed`. `soft` is a `~name`.
- `soft` at level `confirmed` occurs in the live sidecars only (those with `nacw:level_text`), with basis `channel_entry`, `emitter_piece` or `packet_here`: the channel's entry was
  confirmed, these samples were not decoded.
- `packet_here` is an estimate of the live loop, soft, at `verified` or `confirmed`.
- A bound and integrity bits occur from `verified` up only.
- An added region always has a label, except a `remainder`, which never has one.
- `nacw:detected` is on `tightened` and `remainder` regions, and only there.

## The global object

`core:extensions` declares `{"name": "nacw", "version": "1.2.0", "optional": true}`; other entries stay. `nacw:run` holds `schema`, `tool`, `version`, `commit` (when run
from a checkout; `+`: with changes), `library` (`name`, `records`, `sha256`), `engine`, `options` (those that can change a label) and `date` (UTC). No path
is in it. Of a receiver profile it says only whether one was named.

## Examples

Made up; `argus:*` and `nacw:track` left out.

Unknown:

```json
{"core:sample_start": 1048576, "core:sample_count": 20480, "core:freq_lower_edge": 915200000.0, "core:freq_upper_edge": 915400000.0,
 "core:label": "signal", "nacw:label_type": "unknown", "nacw:level": "detected", "nacw:basis": "none", "nacw:own_evidence": false, "nacw:source": "detector",
 "nacw:box": {"box": 3, "how": "none", "own_events": 0}}
```

Soft, a best guess (one box of a track that fits a record):

```json
{"core:sample_start": 2097152, "core:sample_count": 40960, "core:freq_lower_edge": 2401500000.0, "core:freq_upper_edge": 2402500000.0,
 "core:label": "~Bluetooth_LE", "nacw:label_type": "soft", "nacw:level": "candidate", "nacw:confidence": 0.81, "nacw:basis": "track_estimate",
 "nacw:own_evidence": false, "nacw:source": "detector", "nacw:entry": "bluetooth_le", "nacw:evidence": "no own evidence; the track's label as an estimate",
 "nacw:box": {"box": 0, "how": "track estimate", "own_events": 0, "evidence": "no own evidence; the track's label as an estimate"}}
```

Soft, verified (a slice of a station whose pilot was found):

```json
{"core:sample_start": 0, "core:sample_count": 524288, "core:freq_lower_edge": 99900000.0, "core:freq_upper_edge": 100100000.0,
 "core:label": "~FM_broadcast", "nacw:label_type": "soft", "nacw:level": "verified", "nacw:confidence": 0.99, "nacw:basis": "emission_slice",
 "nacw:own_evidence": false, "nacw:source": "detector", "nacw:log10_pfa": -12.0, "nacw:waveform": "fm_broadcast", "nacw:entry": "fm_broadcast",
 "nacw:evidence": "slice of an always-on track (coverage 0.95)",
 "nacw:box": {"box": 0, "how": "always-on track", "own_events": 0, "evidence": "slice of an always-on track (coverage 0.95)"}}
```

Hard (frames in the box passed their checks):

```json
{"core:sample_start": 3000000, "core:sample_count": 60000, "core:freq_lower_edge": 2427000000.0, "core:freq_upper_edge": 2447000000.0,
 "core:label": "WiFi_2.4GHz/OFDM", "nacw:label_type": "hard", "nacw:level": "confirmed", "nacw:confidence": 1.0, "nacw:basis": "decoded_here",
 "nacw:own_evidence": true, "nacw:source": "detector", "nacw:log10_pfa": -19.1, "nacw:integrity_bits": 64.0, "nacw:waveform": "wifi_ofdm_80211ag",
 "nacw:entry": "wifi_2g4", "nacw:payload": "encrypted", "nacw:encryption": "Protected bit set on 2 of 2 MPDUs",
 "nacw:contains": [{"waveform": "bluetooth_classic", "level": "verified", "events": 1}], "nacw:evidence": "2 own PPDUs; confirmed: 64 integrity bits",
 "nacw:box": {"box": 41, "how": "own events", "own_events": 2, "evidence": "2 own PPDUs; confirmed: 64 integrity bits"}}
```

A tightened region (one packet out of a box four times as long):

```json
{"core:sample_start": 3004210, "core:sample_count": 37600, "core:freq_lower_edge": 2401475000.0, "core:freq_upper_edge": 2402525000.0,
 "core:label": "Bluetooth_LE/1M", "nacw:label_type": "hard", "nacw:level": "confirmed", "nacw:confidence": 1.0, "nacw:basis": "decoded_here",
 "nacw:own_evidence": true, "nacw:source": "tightened", "nacw:log10_pfa": -9.4, "nacw:integrity_bits": 34.0, "nacw:waveform": "bluetooth_le", "nacw:entry": "bluetooth_le",
 "nacw:tight": {"part": "T7", "of": [{"track": 0, "box": 12}], "stated": {"time": "burst", "band": "standard"}},
 "nacw:detected": [{"index": 12, "annotation": {"core:sample_start": 2985984, "core:sample_count": 153600, "core:freq_lower_edge": 2400878906.25,
  "core:freq_upper_edge": 2403320312.5, "core:label": "signal"}}]}
```

An added region (a station found under a box that covers several):

```json
{"core:sample_start": 0, "core:sample_count": 25000000, "core:freq_lower_edge": 100570000.0, "core:freq_upper_edge": 100830000.0,
 "core:label": "~FM_broadcast", "nacw:label_type": "soft", "nacw:level": "verified", "nacw:confidence": 0.989, "nacw:basis": "matched_here",
 "nacw:own_evidence": true, "nacw:source": "emitter_search", "nacw:log10_pfa": -11.7, "nacw:waveform": "fm_broadcast", "nacw:entry": "fm_broadcast",
 "nacw:evidence": "fm_broadcast signature found at 100.7000 MHz, 12 channels searched",
 "nacw:emitter": {"part": "E4", "fc_hz": 100700000.0, "found_by": "search", "channels_tried": 12}}
```

## What was asked

After the look-up, the waveforms it proposes and the search for stations, cells and channels, `nacw classify` asks every built waveform a box could be. A box that something confirmed fits is asked no further. Each box then says what was asked
(`nacw:box`: `attempts`, `unasked`; the same columns in `lut_boxes.csv`):

| in `attempts` | means |
|---|---|
| `confirmed`, `verified` | the box's own samples hold it at this level: it is the box's label, or is listed in `also` or `contains` |
| `refused` | searched for on every one of its channels the box touches, over the whole recording, and not found in the box (a DJI downlink, 9 to 18 MHz wide: in four pieces of 50 ms spread over it, and where one of them answers over the whole) |
| `absent` | no piece of the box is as wide as this waveform, so there was no channel to search |

`unasked` lists what was not asked, or not on every channel:

| in `unasked` | means |
|---|---|
| an id alone | a `--time-budget` cut it off |
| `<id>:band_limit` | a record or a verifier would put it here, but the mode keeps out of this band (`nacw/pipeline/limits.py`: 225-400, 1215-1400 and 3450-3550 MHz; in 960-1215 MHz only DME pairs, the 1030 / 1090 MHz formats and UAT are asked) |
| `<id>:best_guess_only` | no test of this waveform can reach verified (ExpressLRS, a wireless microphone's tone key), so its answer names nothing here, whatever it is |

A box that is `signal`, with no id alone and no `band_limit` in `unasked`, is nothing the library knows and can verify at that strength. A best guess is still a best guess in this mode: if its
waveform is `refused`, it was looked for and not found.

`run.json` beside the report files has, per recording, the channels asked by waveform, what was found, the seconds each took, what was left unasked and what the bands above kept from being asked (`band_limited`). A verified or confirmed find of this mode has paid for every
question asked of its box: all of them together add at most 1 in 10,000 to a box's chance of a false name.

**Quick mode.** `nacw classify --quick --attempt-decode` stops before that: it is what the command did until 2026-12-29. Its labels are sound in the same way (the same bounds and checks), there are fewer of them, and a box left open
means only that the first questions found nothing: `attempts` and `unasked` are not there, and there is no `run.json`. `nacw:run` says which it was: `options.mode` is `thorough` or `quick`, as is `mode` in `lut_summary.json` and `run.json`.
Files written before that date have no `mode`; they are quick unless their options hold `thorough: true`. Options of one mode are errors in the other: `--max-tracks`, `--max-decode-tracks`, `--band-evidence` and `--first-part-only` need `--quick`,
`--time-budget` does without it. `--attempt-decode` and `--thorough` may be given in the default and change nothing.
