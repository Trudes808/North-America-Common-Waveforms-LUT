# A receiver's product of a strong message is not a second emitter

2026-12-28, branch `integ-images-2026-12-28`, from `integ-2026-12-27` `a143c62`. NumPy engine only; the device has not run any of this (last section).
Scripts and raw results: `<scratchpad>/images/`. Brief: findings B1 and B2 of the evidence audit of 2026-12-28.

## What was wrong
One strong meter message, received by a front end that clips, was confirmed on one or two channels where nobody sends (right waveform, wrong frequency). `pipeline/images.py` asked
only the mirrored place. Second, of two close finds that are one emitter the better bound won, even against a higher level.

## The rule as built (`images.find_products`, one more question inside `find_images`)
A find is a product, and no emitter, when another find of the same waveform overlaps it in time a width or more away, both are one signal, and it is much weaker.

**One signal**, by one of two answers:
1. *The frame's bits*, for `neptune_r900`, `itron_idm`, `itron_ert` (`KEYED`), where both frames passed their check: equal keys and starts within 0.1 ms (measured: 36 us at most).
   Two frames that passed and differ are two messages, whatever else agrees. The key is `Event.group`, a hash in memory; `itron_ert` had none and got one in `decode_ert`.
2. *The recording*, for every other waveform, and where one of two meter frames did not pass: the product of the two bands' samples, one conjugated, is a line when one is the other
   on another carrier (`line_share`). Where clipping puts order m, the stronger one's phase times m is compared as well.

Why not content alone: `Event.group` is a frame's content in some waveforms only; elsewhere it is an address, a cell, a position in a list. A P25, LoRa or O-QPSK event carries
nothing to compare, and no waveform file was open to this package.

Share of the power in the line, measured (25 dB apart, both messages beginning together, 6 to 40 seeds):

| | one content | content of their own |
|---|---|---|
| R900, IDM, ERT | 0.69 to 0.99 | 0.53 at most |
| P25, DMR, FLEX, Wi-SUN, Gridstream, LoRa, Z-Wave | 0.66 to 0.99 (the least at 10 dB SNR) | 0.42 at most |
| 433 MHz sensors | 0.88 to 0.99 | 0.73 at most (1 of 40 above 0.7) |
| ACARS, RFID reader | 0.82 to 0.99 | up to 0.99 and 0.86: the carrier alone makes the line |

Threshold 0.7; 0.5 for a meter frame that failed its check, and only where the two began together. A message with more than 0.6 of its power in one line has no answer. The waveforms
that are always on (`emitters.ALWAYS`) are not asked: carriers of one site send the same reference signals on purpose.
Two cases of equal signals with different senders: LoRa preambles alone (the payload tells them apart, so the whole event is asked), and a POCSAG preamble or idle word.

**Much weaker: here the measurement disagrees with the brief's 20 dB.** On the audit's own cases the product at -3 f is **14 to 21 dB** down, not 20 or more:

| each arm clipped at (of the peak) | 0.9 | 0.75 | 0.6 | 0.4 | 0.2 |
|---|---|---|---|---|---|
| R900 at -3 f, dB down | 37.7 | 23.6 | 16.6 | 12.3 | 10.3 |
| R900 at 5 f | 39.1 | 29.7 | 35.9 | 23.3 | 16.1 |

A hard limiter gives 20 log10 |m| (9.5 dB at m = -3), and nothing gives less. So the margin is
- at the places where clipping puts the message itself, fc + m (f - fc), m = -3, 5, -7, 9, folded into the band: 8.5, 13.0, 15.9, 18.1 dB (a hard limiter's level less 1 dB);
- everywhere else, the mirrored place included, 20 dB as the brief has it.

With 20 dB everywhere, the audit's extra emitter at 911.081 MHz (14 to 15 dB down, confirmed at 50 and at 30 dB) would have stayed.

*A lower margin elsewhere was tried and taken back.* Mixing under hard clipping gives products 10 to 13 dB down, so 10 dB was tried. On the recorded 850 to 900 MHz look it took one frame of a real P25 channel (853.550 MHz, 11.5 dB below
851.587 MHz): the site sends the same 6.5 ms frame on three channels at one time, 4 to 11.5 dB apart. That is the case the 20 dB protect. No label had changed (the channel had other frames), but it was wrong. From the same look comes the
last condition: where the recording decides, at least half of the frames two channels send at one time must be one signal, because a product copies all of them (`IN_STEP`).

**What becomes of a product** is what becomes of an image: its events leave the pool, emitters and tracks; a box it fills is `~receiver_image`; the message's evidence names up to three
places with distance and dB. New for images too: an emitter that rests on copies in part is judged again on the rest (`Copies.settle_found`); before, it kept its whole level.

**B2**: `emitters._apart`: the higher level wins, the bound decides within a level.

## Measured

1. **The audit's cases.**

| | before | after |
|---|---|---|
| stages, three ids, 40 / 50 / 60 dB, 3 seeds: product at -3 f confirmed | 27 of 27 | 0 of 27 at verified or better |
| the same, mirror image | 27 of 27 | 0 of 27 (the old rule) |
| the message itself confirmed | 54 of 54 | 54 of 54 |
| file mode, centre 912.9 MHz, 50 dB | 911.475, 914.883, 916.062 MHz confirmed | 911.475 confirmed |
| the same, 30 dB | 911.475 | 911.475 |
| file mode, second centre, 50 dB | 911.475 and 911.081 confirmed, 912.261 verified | 911.475 confirmed |
| the same, 30 dB | 911.475 and 911.081 confirmed | 911.475 confirmed |

   "Before" at stage level is the stages alone; they still say so, and the pipeline takes it out.
2. **Controls**, 6 seeds, three meter ids: content of their own beginning together, 25 dB apart at -3 f and at 5 f, and 12 dB apart at -3 f; one frame at 0 dB, at -6 dB on the -3 f place, at -18 dB
   elsewhere: both labels confirmed in 108 of 108. The older cases of `tests/test_images.py` are unchanged and pass.
3. **Other ids**, 2 seeds. Places at verified or better, and how many of them the rule takes:

| | clipped alone, 0.6 and 0.3 of the peak | with two strong carriers, 0.6 | the same, 0.3 |
|---|---|---|---|
| Wi-SUN FSK | none | 4, 4 taken | 4, **0 taken** |
| P25 | none | 6, 6 taken | 6, 2 taken |
| Gridstream | none | 4, 4 taken | 4, **0 taken** |
| LoRa | none | 5, 5 taken | 6, 2 taken |
| O-QPSK (802.15.4) | **confirmed at -3 f, 4 of 4**, 20 to 25 dB down, all taken | 2, **0 taken** (2 a - f; share 0.54 to 0.56) | none |
| OFDM (802.11a/g), 802.11b | none | none | none |

   A clipped message alone is copied by on-off keying and by O-QPSK, whose quarter-turn phase steps survive the factor -3. At 0.3 the products that stay are 10 to 13 dB down (one LoRa place, 2 a - f, reaches verified only).
4. **Stored recordings**, file mode, host stages, before (`a143c62`) against after (`f0860f7`):

| look | boxes, changed | emitters, changed | tracks changed | products |
|---|---|---|---|---|
| 914-926 MHz, 12.5 MSps | 1056, 0 | 1, 0 | 0 of 162 | 0 |
| 913.75-926.25 MHz (sweep), 12.5 MSps | 426, 0 | 0, 0 | 0 of 29 | 0 |
| 900-930 MHz, 30.72 MSps | 2111, 0 | 0, 0 | 0 of 84 | 0 |
| 899.64-930.36 MHz (sweep), 30.72 MSps | 1920, 0 | 1, 0 | 0 of 36 | 0 |
| 850-900 MHz downlink, 50 MSps (added) | 1615, 0 | 10, 0 | 0 of 45 | 0 |
| 69-119 MHz, 50 MSps (added) | 1715, 0 | 16, 0 | 0 of 137 | 0 |

   The four looks of the 900 MHz sets hold no two finds of one waveform to ask about: they show that nothing is lost, not that a product on air is caught. No recorded product has been seen; the proof is the transmitters'.
   The question costs 0.7 s on the 850 MHz look (0.2 s before) and nothing on the others. The first look needs 8.4 GB, more than the 8 GB a process was allowed; the third needs 3.7 GB.
5. **Suites, NumPy**, at `f0860f7`: fast suite 4976 passed, 572 skipped (81 minutes, beside other runs); live list with data and slow marks 289 passed, 66 skipped (`tests/test_images.py` and `tests/test_emitters.py` are in both). No failure.

## What the rule does not catch
- A product whose message was not itself decoded, or was found as another waveform. There is nothing to compare it with.
- Products of mixing less than 20 dB down: a front end driven far into its limit by several carriers at once. 16 of 20 such places stayed (table above). Lowering the margin costs real channels.
- Products that overlap one another or a second product of the same message (O-QPSK above), and those under about 10 dB SNR where the recording must decide.
- Waveforms with a strong carrier (ACARS, voice on AM, RFID readers) and those that are always on.
- **The live loop.** The same function runs there, but a live search hands over one channel's finds, so there is nothing to compare. Missing: the finds of the last seconds kept with key and stream time, and a way back for
  an entry that a product opened before its message was searched for. A clipped R900, IDM or ERT message can still open a second live entry.

## Files
`nacw/pipeline/images.py` (the rule); `cascade.py` (two lines: `settle_found`, `note`); `emitters.py` (`_apart`); `live_images.py` (text only); `nacw/stage3_demod/waveforms/itron_ert.py` (the key of a packet that passed, in memory; no
bound or count reads it); `docs/ANNOTATIONS.md` (one row); `tests/test_images.py`, `tests/test_emitters.py`.

## Not run
The device engine: `<scratchpad>/images/gpu_owed.sh` runs the tests with the GPU ones and four looks, two of them at 100 MSps and more. No look with many Bluetooth packets was run with this rule: labels lost and
time spent asking there need a look before a merge.
