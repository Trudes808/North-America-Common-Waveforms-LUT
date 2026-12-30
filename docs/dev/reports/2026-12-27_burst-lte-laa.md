# LTE licensed-assisted access at 5 GHz (band 46): `lte_laa_b46`

Burst of 2026-12-27, NumPy only (the GPU was down). **A 20 MHz LTE carrier on a Wi-Fi channel is now verified, burst by burst, and Wi-Fi on the same channel is not taken for it, nor it for Wi-Fi.** It stops at
verified by design. Everything here rests on the test transmitter: no recording of such a carrier is known to us.

## What the library did before
- `laa_5g` covered 5150-5250 and 5725-5850 MHz, with a 20 MHz raster from 5180 MHz that misses every channel from 5745 MHz on, and named no waveform: a candidate at most.
- `wifi_5g` covers 5150-5350 and 5470-5895 MHz and was the only record there with stages behind it.
- `lte_downlink` was not offered above 5150 MHz, and still is not. Its verifier folds the primary synchronisation signal over up to 16 half-frames and drops the largest term; its confirmation is the CRC of
  the broadcast block. A licensed-assisted carrier has no broadcast block (TS 36.211 6.6: "The PBCH is not transmitted for frame structure type 3"), and a short burst holds one synchronisation signal or none.
  Asked all the same, at 20 dB: it verifies a carrier with several bursts (20 of 20 looks of 45 ms) and one burst of 8 ms that holds two synchronisation signals 5 ms apart (20 of 20), not a burst of
  3 ms with one (0 of 20). It never confirms (3 looks). So listing it at 5 GHz would have named busy carriers, by their central 1.08 MHz and as one window, not burst by burst.

## What is built
- **Stage 1**: a new record `lte_laa_b46` for 5250-5350 and 5470-5925 MHz with the standard's own 20 MHz carriers (27 of the 32; TS 36.104 5.7.3 NOTE 3); it asks for the 15 kHz subcarriers. `laa_5g`,
  a frozen record, keeps its fields and now names the verifier. 5725-5850 MHz is in both. One gap: 5160 MHz is in `laa_5g`'s range.
- **Test transmitter**: bursts of 1 to 10 ms with gaps of 1 to 8 ms; whole or partial first and last subframes (TS 36.211 4.3); synchronisation signals only in subframes 0 and 5 with at least 12 symbols
  (6.11.1.2); a discovery signal of 12 symbols by itself, in any subframe, numbered as subframe 0 or 5 (6.10.1.1, 6.11A); 1 or 2 reference-signal ports; the carrier up to 200 kHz off the channel's centre.
- **Verifier** (`nacw/core/lte/laa.py`, `nacw/stage2_verify/waveforms/lte_laa_b46.py`): one PSS and SSS name a cell and a subframe; the cell reference signal of that identity over the 100 resource blocks of
  the same subframe proves it; then every subframe on that clock is tested, over the whole box, which gives the bursts, also those without a synchronisation signal. `lte_downlink`'s sequences and windows are imported; its
  files are not changed.
- **Stage 3** reads no check: `ceiling = Level.VERIFIED`. It returns the cell identity, the carrier's width and the count of bursts. The checks of the control channels are masked with a device's number:
  not looked for.

Sources: 3GPP TS 36.211 V19.3.0 (4.3, 6.6, 6.10.1, 6.11.1, 6.11.2, 6.11A), TS 36.104 V18.8.0 (Table 5.5-1A, 5.7.3 NOTE 3), TS 36.101 V19.6.0 (band 46), TS 37.213 V18.4.0 (4.1.1: occupancy of 2, 3, 8 or 10 ms),
TS 38.213 V18.5.0 (4.1), all read at the ETSI site. The periods of the discovery signal (40, 80, 160 ms) are the catalogue's; TS 36.331 was not opened for them.

## The bound
Neighbouring pilots are multiplied and compared with the ratios of the cell's known QPSK values: T = |sum w conj(rho)|^2 / sum |w|^2 over 796 products a subframe. For any received signal that does not hold
the sequence, P(T >= t) <= 48 exp(-0.854 t) (8 for one weighting of the four symbols, times the six of which the best is taken: as received, each at the same energy, each alone; a Hoeffding bound over the pseudo-random sequence, derived in `laa.py`). It makes no assumption on the signal, so Wi-Fi, lines and periodic signals are covered as noise
is. What is assumed is that the Gold sequence is as good as random against them. Counted: every place at 1.92 MSps x 5 raster offsets x 504 identities x 10 subframe numbers x channels tried, about
10^10 for 165 ms. PSS and SSS are extra conditions, not counted. The best single burst is judged; bursts are not multiplied together.

## Measurements (test transmitter, NumPy, 4 threads)
SNR is a burst's power over the noise in 18 MHz. 20 cases a cell, 45 ms each; no wrong identity in any.

| SNR (dB) | 0 | -3 | -4 | -5 | -6 |
|---|---|---|---|---|---|
| several bursts and a discovery signal (about 5) | 20 | 20 | 20 | 18 | 5 |
| one burst of 3 ms, one synchronisation signal | 20 | 18 | 16 | - | - |

Verified of 20; - : not run. 90 % is reached at -5 dB for a carrier with several bursts and at -3 dB for a single 3 ms burst. Bursts found: 105 of 105 down to -4 dB, 98 at -5 dB, 42 at -6 dB. One discovery signal
alone was verified in 20 of 20 at -4 dB by an earlier form of the day; the last code was not run on it. (That form had 20 and 7 at -5 and -6 dB: the six weightings cost a little there.)

Largest T on signals that are none (10 looks each, 25 dB; about 40 is needed to verify):

| source | verified | tests | largest T | log10 of its bound before counting the search |
|---|---|---|---|---|
| noise | 0 | 136 | 5.9 | -0.5 |
| Wi-Fi 802.11a/g | 0 | 54 | 4.4 | 0 |
| Wi-Fi 802.11n | 0 | 60 | 6.7 | -0.8 |
| Wi-Fi 802.11ac | 0 | 32 | 5.3 | -0.3 |
| Wi-Fi 802.11ax | 0 | 44 | 6.7 | -0.8 |
| Wi-Fi 802.11be | 0 | 54 | 6.9 | -0.9 |
| NR downlink | 0 | 200 | 6.9 | -0.9 |
| LTE uplink | 0 | 320 | 6.2 | -0.6 |
| ATSC 3.0 (earlier form of the day) | 0 | 452 | 6.0 | -1.3 |

The other way (3 looks each for Wi-Fi, 2 for the others): `wifi_ofdm_80211ag`, `wifi_ht_80211n`, `wifi_vht_80211ac`, `wifi_he_80211ax`, `nr_fr1_dl` and `lte_ul` do not verify the licensed-assisted carrier. A cell's
perfect PSS and SSS over another cell's reference signal does not verify. The 18 kinds of hard sources of the false-positive audit (lines, sweeps, repeated noise, FSK, PSK), 3 trials at 10 and at 30 dB: none verifies.

Time: about 1 s for 165 ms of signal at 30.72 MSps, extraction included (machine shared with other jobs).

End to end (file mode, 0.3 s at 61.44 MSps, looks centred off the channels, 22 +- 4 dB):

| look | licensed-assisted carrier (33 bursts) | beside it |
|---|---|---|
| 5512 MHz | 5500 MHz: 33 of 33 boxes verified | 802.11a/g at 5520 MHz: 208 confirmed, 91 candidates |
| 5189 MHz | 5180 MHz (`laa_5g`): 33 of 33 verified | 802.11ax at 5200 MHz: 10 verified, 205 candidates |
| 5757 MHz | 5765 MHz: 33 of 33 verified | 802.11ac at 5745 MHz: 180 verified or confirmed, 64 candidates |
| 5512 MHz, both on 5500 MHz | 174 boxes verified | see the next section |

No box of a Wi-Fi channel took the new label in the first three. A look of 0.3 s took 41 to 84 s to classify, with other jobs running; the
share of the new stage was not measured. A first form left 3 of 33 bursts a candidate in each of them: a last subframe of three symbols was drawn to its end, and the event no longer fitted the box.

## Two emissions over one another on one channel: what the shared box rules do
Scene: 0.3 s, licensed-assisted carrier (33 bursts, on for half the time) and 802.11a/g (299 packets) both at 5500 MHz, about equal power (21.9 and 23.1 dB), neither waiting for the other: harsher than
listen-before-talk. 332 detector boxes. No shared file was changed.

**The two boxes under no real burst.** Both hold a Wi-Fi packet just behind a burst.
- 195.55-195.75 ms, behind a burst that ended at 195.43 ms: **the verifier was wrong.** It drew the burst to 195.71 ms, because it told the symbols sent by their power and the packet began inside the last
  subframe. The same fault began a discovery signal 0.21 ms late (103.21 instead of 103.00 ms) and ended it 0.14 ms late. Now the edges come from the carrier's own structure: each reference symbol by its
  own pilots, the others by their cyclic prefix; and the four symbols are weighed so that a strong emission over some of them does not hide the rest. 30 of the 33 bursts are now within 50 us at both ends, two
  end 0.14 and 0.21 ms early where packets cover their last symbols, and one is two cells' bursts that touch, rightly two events. This box is no longer named.
- 103.90-104.10 ms, behind the discovery signal, now placed at 103.00-103.86 ms: **the pipeline's padding.** `boxes._one_box` pads every box by `PAD_ROWS` = 1 detector row (50 us). The gap is 43 us, so 7 us of
  the event lie in the padded box, and `boxes._piece_of` asks for any overlap in time greater than zero. The box is still named VERIFIED on the strength of those 7 us.

**The Wi-Fi boxes inside a burst.** With the corrected verifier 174 boxes carry the label: 25 that own a whole burst, and 149 that own a piece of one (136 of them wholly or mostly under a burst, 9 more that match a
packet exactly, 3 partly, 1 under none).
- *Rule.* `attribution.Support.owns` does not give the burst to such a box (it is not inside the box). `boxes._Cover.covered` then asks whether the burst lies inside the union of all boxes of the recording that
  overlap it in frequency. It does: its own box is one of them. So `_one_box` takes it as an event "the detector split", and `_piece_of` gives it to every box that overlaps it by any time at all. The rule is meant
  for a burst the detector cut into pieces; it does not ask whether one single box already holds the burst. In `_judge` the box's width is covered (`band_cover` = 1.0 in all 149), `restrict_verify` returns the
  burst's full bound, and the box is VERIFIED. No step asks how much of the box's time, or of the event, the two share (`PACKET_TIME_MIN` applies only to always-on tracks and boxes under half the event's width).
- *What Wi-Fi said there.* In 133 of the 149 no Wi-Fi event was the box's own: the packets, under a burst of equal power, were not found. In 16 there were Wi-Fi events, but they did not reach verified with the box's own
  events (`also` is empty in all 149). Where Wi-Fi did reach a level, it was CONFIRMED (112 boxes), and **the higher level wins**: in 39 of those the burst was the box's own too, and stands in `also`. The wider
  or longer emission is never preferred as such: the order in `_judge` is level, the track's waveform, ladder before coexisting, confidence, number of events.
- *Tight boxes (phase 21T).* All 149 go out unchanged, as VERIFIED licensed-assisted boxes. Because the box is named by split events, `tighten` passes `pieces_of`, and `lies_in` then accepts one row of overlap; `wide_for`
  finds the box not larger than the burst; so `replaced_by` returns nothing, and at the default level asked for (confirmed) a verified emission alone could not have replaced it anyway. The Wi-Fi packet becomes no child: it was
  never found, so there is no emission to draw, and nothing marks that the box is a piece much shorter than its emission. Where the packet was confirmed it does get a child of its own (19 children of 802.11a/g,
  2 of the carrier in boxes that held both).
- *Facts a later package could use.* All of these boxes have `split_events` > 0 while another single box holds the same event whole; and the overlap is small against the event. Either would tell them from
  true pieces. Not tried.

**The reverse, Wi-Fi 12 dB stronger.** No box gets the new label: 228 are confirmed as Wi-Fi, 104 candidates, and all 33 boxes of the carrier's own bursts are among the confirmed Wi-Fi ones. The verifier, asked
directly, does verify the carrier there (67 events for 33 bursts, 2 of them within 50 us at both ends: the packets cut the bursts into pieces). It is not asked: everything is one track, `wifi_ofdm_80211ag` confirms it, and
`cascade.ladder_steps` ends the ladder at a confirmed waveform with the majority of the boxes; `wifi_5g` does not list `lte_laa_b46` under `coexist:`. Adding it there would have it asked, at the cost of one search per
5 GHz Wi-Fi track. Not done: a shared record.

## NR-U (n46, n96): what `nr_fr1_dl` would need
No code. An NR-U cell can stand alone and then sends an SS/PBCH block with a MIB and its CRC-24, so confirmed is reachable, unlike here. The block is of the kind `nr_fr1_dl` reads (case C, 30 kHz; in n46 and n96
at the GSCN values of TS 38.101-1's list). What differs is TS 38.213 4.1 for shared spectrum. (1) The block may slide: 20 candidate places in a half-frame (n = 0..9), not 8, and which one is used
depends on when the channel was free. A verifier that asks for blocks at one place modulo the period, or averages over periods (`verify_band`), must allow this. (2) The candidate index is the DM-RS index
(3 low bits) plus 2 bits of the PBCH payload; frame timing read with L_max 8 would be wrong by multiples of 8 candidates. (3) `subCarrierSpacingCommon` and the low bit of the subcarrier offset carry the
co-location number Q (1, 2, 4, 8; Table 4.1-1), so both fields must be read differently there. (4) A period may be skipped, and `nr_fr1_dl` wants two blocks of a cell in its 0.1 s record. (5) Stage 1 has no 6 GHz
record that names it, and `laa_5g` does not either. No US network is known.

## What recorded data would prove it
A receive-only look at a place where an operator put licensed-assisted small cells (whether any is still on is not known). 5 GHz, channels 36 to 165, gain as for the Wi-Fi looks, 2 s each so that a discovery
signal (every 40, 80 or 160 ms) comes at least ten times:

| look | rate | centre | channels |
|---|---|---|---|
| 1 | 100 MSps | 5212 MHz | 36-48 |
| 2 | 100 MSps | 5292 MHz | 52-64 |
| 3 | 100 MSps | 5532 MHz | 100-112 |
| 4 | 100 MSps | 5612 MHz | 116-128 |
| 5 | 100 MSps | 5692 MHz | 132-144 |
| 6 | 100 MSps | 5772 MHz | 149-161 |
| 7 | 100 MSps | 5812 MHz | 157-165 |

At 50 MSps: centres 5192, 5232, 5272, 5312, 5512, 5552, 5592, 5632, 5672, 5712, 5757, 5797 and 5827 MHz, two channels each (the last one: 165). A find is checked by the same identity in every look and by its bursts lying on one
1 ms clock; the licensed anchor of the same site is a different carrier and need not share the identity.

## Limits and what is owed
- A look in which no subframe 0 or 5 and no discovery signal of the cell falls names no cell: single bursts then stay a candidate.
- Carrier offset: up to 17 kHz (3.4 parts in a million at 5.2 GHz) beside the raster steps. A free-running receiver may be worse.
- 10 MHz carriers are told by the width of their reference signal, but their raster (5730, 5830 MHz) is not searched.
- An ordinary LTE downlink on such a channel would verify too, and the reverse: only the band tells them apart.
- A box is read over its first 1 s (six segments of 165 ms).
- The hard sources and the table of largest T were run one step before the last code; what came after moves only the edges of bursts.
- Tests on NumPy: on the last code 71 passed (the id's own file, registry, and the lists over every id for this id); `lte_downlink`'s own file, library and alternatives passed before the
  last changes, which touch only this id's files. None of the array code has run on CuPy.
- Owed: device tests, the whole fast suite, the synthetic set (no recipe was added, so no capture changes; rows of `wifi_5g` captures could in principle tie with the new record), the live loop.
