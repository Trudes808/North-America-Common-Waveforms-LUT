# The live loop with ninety-nine ids: the repair on the integrated tree, late work, and who waits for whom

2026-12-28, branch `integ-live-2026-12-28`, from the integrated tree `a6bd5cd`. Scratch: `<scratchpad>/live2/`.
Code: `nacw/pipeline/beside.py`, `nacw/pipeline/due.py` (new), `intake.py`, `scheduler.py`, `live_emitters.py`, `live_average.py`, `live_names.py`, `live_guesses.py`. Tool: `tools/live_bands.py` (new).

## 1. The merge of `wave3h-ism2g4`

One file conflicted: `tests/test_live_order.py`, where both sides had added tests: both kept. By the rule and not by the side:

- `nordic_esb_2g4_gfsk` left `sweep_waveforms`. All ids the tree added are beside the boxes: 26 of them by their records. 14 more are looked for by the band's own search (`EMIT`), 4 on entries that settled (`coexist`).
- `Intake._sweep_window` of this tree reads the signal a search was due on; what asks for a channel beside the boxes is remembered by frame as well, so those searches follow the same rule.

Found on the way, and repaired:

- The loop could stop with an error: an entry found beside the boxes was sent back to the measurement by the band's search, and then folded into itself (433 MHz sensors).
- A search beside the boxes handed the stages a box 0.5 MHz wide. Verifiers that ask that a box cover their channel (both SiriusXM ids) skipped it. The box is now as wide as it takes for the verifier to name the channel.
- `coexist_rare:` ids are looked for beside the boxes too, as file mode does. Extended advertising had been found only beside an LE entry on the same channel.
- Radiosondes: a frame is 0.53 s long and comes once a second, and the longest window was 1.0 s: now 1.6 s. A scan that listed no channel is made again after 0.25 s and later; the RS41 was lost when the first scan came at the first 26 ms of its frame.
