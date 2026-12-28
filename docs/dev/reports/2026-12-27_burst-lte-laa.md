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
the sequence, P(T >= t) <= 8 exp(-0.854 t) (a Hoeffding bound over the pseudo-random sequence, derived in `laa.py`). It makes no assumption on the signal, so Wi-Fi, lines and periodic signals are covered as noise
is. What is assumed is that the Gold sequence is as good as random against them. Counted: every place at 1.92 MSps x 5 raster offsets x 504 identities x 10 subframe numbers x channels tried, about
10^10 for 165 ms. PSS and SSS are extra conditions, not counted. The best single burst is judged; bursts are not multiplied together.

## Measurements (test transmitter, NumPy, 4 threads)
SNR is a burst's power over the noise in 18 MHz. 20 cases a cell, 45 ms each; no wrong identity in any.

| SNR (dB) | 0 | -1 | -2 | -3 | -4 | -5 | -6 |
|---|---|---|---|---|---|---|---|
| several bursts and a discovery signal (about 5) | 20 | - | 20 | 20 | 20 | 20 | 7 |
| one burst of 3 ms, one synchronisation signal | 20 | 20 | 20 | 18 | 16 | - | - |
| one discovery signal alone, 0.86 ms | 20 | 20 | 20 | 20 | 20 | - | - |

Verified of 20; - : not run. 90 % is reached at -5 dB for a carrier with several bursts and at -3 dB for a single 3 ms burst; the discovery signal was not taken lower than -4 dB. Bursts found: all 105 of 105 down to
-4 dB; at -5 dB 108 for 105 (some are split), at -6 dB 48. (The rows of the last code are 0, -2, -3 and -4 dB of the single burst and -3 to -6 dB of the first; the others come from earlier forms of the day, which differ in where bursts
end and in what is done over 165 ms.)

Largest T on signals that are none (10 looks each, 25 dB; about 40 is needed to verify):

| source | verified | tests | largest T | log10 of its bound before counting the search |
|---|---|---|---|---|
| noise | 0 | 136 | 4.3 | -0.7 |
| Wi-Fi 802.11a/g | 0 | 54 | 3.9 | -0.6 |
| Wi-Fi 802.11n | 0 | 60 | 4.3 | -0.7 |
| Wi-Fi 802.11ac | 0 | 32 | 3.8 | -0.5 |
| Wi-Fi 802.11ax | 0 | 44 | 6.7 | -1.6 |
| Wi-Fi 802.11be | 0 | 54 | 6.9 | -1.7 |
| NR downlink | 0 | 200 | 4.6 | -0.8 |
| LTE uplink | 0 | 320 | 5.4 | -1.1 |
| ATSC 3.0 | 0 | 452 | 6.0 | -1.3 |

The other way (3 looks each for Wi-Fi, 2 for the others): `wifi_ofdm_80211ag`, `wifi_ht_80211n`, `wifi_vht_80211ac`, `wifi_he_80211ax`, `nr_fr1_dl` and `lte_ul` do not verify the licensed-assisted carrier. A cell's
perfect PSS and SSS over another cell's reference signal does not verify. The 18 kinds of hard sources of the false-positive audit (lines, sweeps, repeated noise, FSK, PSK), 3 trials at 10 and at 30 dB: none verifies.

Time: about 1 s for 165 ms of signal at 30.72 MSps, extraction included (machine shared with other jobs).

End to end (file mode, 0.3 s at 61.44 MSps, looks centred off the channels, 22 +- 4 dB):

| look | licensed-assisted carrier (33 bursts) | beside it |
|---|---|---|
| 5512 MHz | 5500 MHz: 33 of 33 boxes verified | 802.11a/g at 5520 MHz: 208 confirmed, 91 candidates |
| 5189 MHz | 5180 MHz (`laa_5g`): 33 of 33 verified | 802.11ax at 5200 MHz: 10 verified, 205 candidates |
| 5757 MHz | 5765 MHz: 33 of 33 verified | 802.11ac at 5745 MHz: 180 verified or confirmed, 64 candidates |
| 5512 MHz, both on 5500 MHz | 161 boxes verified | 112 confirmed as 802.11a/g, 59 candidates |

No box of a Wi-Fi channel took the new label in the first three. In the last the two transmit over one another, which listen-before-talk would mostly prevent: of the 161 boxes 156 lie for at least half their
time under one of the 33 bursts (most are the Wi-Fi packets drawn there: two emissions, one label), 2 under none; those 2 were not looked into. A look of 0.3 s took 41 to 84 s to classify, with other jobs
running; the share of the new stage was not measured. A first form left 3 of 33 bursts a
candidate in each of the first three looks: a last subframe of three symbols was drawn to its end, and the event no longer fitted the box.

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
- Tests on NumPy: 125 passed (the id's own file, `lte_downlink`'s own file, library, registry, alternatives, and the lists over every id for this id). None of the array code has run on CuPy.
- Owed: device tests, the whole fast suite, the synthetic set (no recipe was added, so no capture changes; rows of `wifi_5g` captures could in principle tie with the new record), the live loop.
