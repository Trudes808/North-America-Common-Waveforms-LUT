# Phase 15L: the last best guesses in the live loop and the plug-in

Branch `phase15l-live-guesses` from `main` `cb8f191`. Not pushed. 2026-12-23. Code: @CODE@.
Scratch: `/tmp/claude-1072903897/s/319337503655/scratchpad/p15l/`.

## In short

@SHORT@

## 1. What was built

`nacw/pipeline/live_guesses.py` (new, mixed into `LiveClassifier`). The rules themselves are file mode's: `label_open` was cut into `artefacts.question` (could a rule name this box,
is it worth measuring), `measure_boxes` and `artefacts.answer`; `label_licensed` into `leftovers.guess`, `prefix_sigmas` and `named`. File mode and the live loop call the
same functions; no threshold and no rule exists twice.

**An entry, not a box.** Up to four of an entry's boxes are measured, each once (then one more every 10 s). A line, or a burst in a licensed band, must explain at least half of them: the measure
`track_artefact` uses for a track. Stage 1's guess is withdrawn only when all of them are noise. The label goes to the entry with the rule's `how` and evidence text, at most a
best guess; earlier and later boxes of that shape carry it, the later ones for nothing.

**Which states are read and written.**

| entry | rules |
|---|---|
| parked, or settled on stage 1's word alone; no waveform; no sub-channel | asked |
| pending, and no stage has anything to test on it (it waits for a measurement that can only describe) | asked; the measurement still comes, then asked again |
| pending otherwise (waits for a search, an attempt, a longer window) | not asked |
| named by a verifier or demodulator, now or before | never touched |

A guess writes label, record, level, confidence, `how` and `evidence`; what the stages had left moves to `Entry.was`. **The loop goes on deciding by what the stages said** (`Entry.stage_level`): ranking at
the gate, folding into a carrier, splitting, spot checks and the novelty test treat a guessed unknown as the unknown it was. A detection with new parameters opens a new
entry through the spot check, as before; a stage's result replaces the guess.

**The average is what the look has shown so far** (`artefacts.Growing`, on the device).
- First after 0.25 s, then each time that time has doubled (0.5, 1, 2 s), at last every 4 s; older signal fades, 8 s are remembered.
- 0.25 s because 32 half-overlapping transforms of file mode's length (2^19) need that long at 50 MSps, and because it is the shortest recording file mode's rules were proven on.
- Each time 32 transforms are added, weighted by the time they stand for. With every new average all entries of the look are asked again from their stored measurements, without IQ; a
  label the longer average does not bear is taken back.
- Not the band scan's chunk spectra: they have no window, and a strong line's side lobes would be read as lines.

**Causal.** No sample past the time reached is read (tested by a spy on the reader). A box is measured when the signal just after it is there, as file mode needs it: milliseconds later.

**Order and cost.** Behind stage work, searches, probes and splits; before the measurements that can only describe, which cost ten times as much and need none of its results. All of it is charged,
in `seconds["guesses"]`. An item is one average or up to 128 boxes, sized by the credit at learned costs, and waits for the credit it needs. Device memory: 0.4 GB for a batch of box spectra, 128 MB for the cuts
of the prefix test, 8 MB per look for the average.

**The prefix test on the device** is one kernel for all bursts (`leftovers.prefix_sigmas`); every phase of every burst is a serial sum over its own samples. NumPy is `prefix_sigma`, unchanged.

## 2. Snippets

The stream fills what was not delivered with noise, so its spectra must not be read for this. `SnippetStream` now says what it holds of the whole band (`holds`, `held_runs`) and refuses to read
anything else (`read_rows` raises).

| rule | time-only snippets | frequency-mode snippets |
|---|---|---|
| 1, a line | yes, where whole-band snippets cover 75 % of the time; below that only a line on the tuned frequency that holds the box's power | no |
| 2, licensed band | yes, for a box whose snippet goes on before or after it | no |
| 3, noise | yes, where both conditions hold | no |

- **Why 75 %.** Snippets of a band that is quiet most of the time exist only while something is on: every burst on a clock's frequency would look like a steady line. A line 20 dB up that is off for a
  quarter of the time just fails file mode's own test of steadiness.
- **A step in power nobody saw** counts as a possible burst for a line, and as no burst for a licence.
- **Why nothing in frequency mode.** The snippet holds neither the band beside its box (the noise floor) nor the time around it (the step), and what folds in from 1.3 MHz around can be a line.
  A full-rate snippet of one box in the middle of the band is not taken for a whole-band one: it was low-passed.
- The message does not say which radio it is. `StreamLoop(receiver={"core:hw": ...})` does; without it the site's clocks and the radio's usable band are unknown and only the property rules work.
- Tests: for each mode a steady emission and bursts in a licensed band, cut out exactly. Nothing is labelled; with a reader that returns zeros instead, the same scene is labelled, so the test would see it.

@TABLES@

## 6. Item d: averaging the NR block in the live loop (not built)

- **IQ held.** The loop holds 5 s of the band (recording or ring buffer), so the 1 to 1.3 s `search_band` needs are there. Snippets: only time-only ones in a band that is on all the time.
- **Memory.** One second of a 100 MHz cut is about 1 GB and its transform as much again (the module's own figure: 1.6 GB for 1 s at 50 MSps), plus 0.6 GB for the position in work. Keeping the folds instead and adding to
  them as time passes would need, per raster position, three PSS x 17 clock offsets x 315 ms of periods at 3.84 MSps: about 250 MB. So: recompute on the held signal, not accumulate.
- **Cost.** About 40 ms a raster position (phase 14N), 1.44 MHz apart: 2.8 s for 100 MHz of the C-band, once. At 1x that is more than the band has to spare in its first seconds; in batches of
  4 to 8 positions (0.2 to 0.3 s, most of it the shared transform) it fits between other work.
- **Place in the order.** A second kind of NR `Spot` in `live_emitters.py`, listed when the ordinary windows of a covered stretch were looked at twice without a cell: class 1.2, behind first looks and attempts,
  before repeated probes and before descriptions; worth 1 + the MHz nothing explains, at a chance of some 0.1. Again only after `resweep_after_s`.
- **Bound.** `verify_band`'s bound plus every position listed so far, as `_emit_work` pays. Verified at most; it has no decode.
- What it would bring: on 3700-3900 MHz the open boxes of section 3 are whole-frame boxes of that carrier, which no last rule can name.

@END@
