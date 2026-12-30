# Bounds that count samples as independent: the cause, the survey, the repairs (2026-12-28)

Branch `integ-ofdmnull-2026-12-28`, from `integ-2026-12-27` `0b31428`. NumPy engine only: nothing here ran on the device (owed: `<scratchpad>/ofdmnull/gpu_owed.sh`). Not pushed.

**In short.** A verifier that sums J correlations and says exp(-|sum|^2 / spread) assumes J independent ones. A signal that comes back (a keyed train, a frame sent without gaps, noise with a period,
a carrier stepped round a few frequencies) has as many as fit in one period. Ten ids said "verified" on such signals, with bounds down to 10^-300; one draw was *confirmed*. All ten are repaired;
none loses a verification on the recordings compared; on test transmitters `atsc3_tv` loses about 0.1 to 0.3 dB, the XM satellites of `sirius_xm` about 1 dB, the others nothing (section 4).

## 1. `atsc3_tv`

**Cause.** The body's two figures (the mean prefix product against its spread, and the direction of the sum over the symbols) are exponential with mean 1 only if the products of different samples and
the sums of different symbols are independent. For noise repeated every T they repeat with T: over a stretch of 80 symbols the same chance sums are added up again and again. Measured on the draws that
verified, at distances where ATSC 3.0 has nothing, the figures had means of 2.5 to 32 instead of 1. The up to four stretches of 0.1 s then multiplied the same chance once more.

**Repair** (`nacw/core/atsc3/body.py` `without_prefix`, shared parts in `nacw/core/dsp/elsewhere.py`). A figure that would verify is held against what the same samples give, on the same symbol grid with the
same guard interval and every start of the grid, where no prefix can be:

- *size*: at 64 other distances (40 to 2600 samples from Tu, clear of the distances at which pilots repeat) the usual mean of each figure; each figure is divided by it if it is above 1;
- *the own distance*: the same at Tu, at the starts more than a guard interval and 74 us from the one found. A frame period that divides Tu makes a signal repeat there and at no distance near it, but at every
  start (one keyed train did: mean 49 at Tu, 1 beside it);
- *tail*: if the largest of all those figures is above what an exponential gives, the figure is divided by the excess;
- *stretches*: stretches that rank the other distances alike hold the same signal, and K of them count as K / (1 + (K - 1) r).

Why this is right: the inflation is a property of the signal and of the grid the sums are taken on, not of the distance asked about, so it is the same at a distance that means nothing; and it is measured, not
modelled, so it holds for repetition of any period or shape. What it assumes: that after the division the tail falls as an exponential does. That was checked by count, not proved: 0 of 4,800 draws, the best 10^-0.7.
For noise and a station the divisor is 1.00 to 1.1 (up to 1.7 for a strong station with dense pilots, which has evidence to spare).

Both known cases are plain passes: `DEFECTS`, `MARGINAL` and `FOUND` no longer name the id.

## 2. The hard sources

`tools/audit_false_positives.py` `REPEATING`, part of `OTHER`, so `test_hard_sources` (slow) shows them to every id: `keyed train`, `frame without gaps`, `repeated band noise`, `stepped carrier`. Period 0.2 to
50 ms on a log scale, frames of random bits (on-off or two frequencies), widths and rates inside the id's own channel. The survey adds the older `periodic noise`, which in 60 % of its draws repeats at the id's
**own** period: that is where `cv2x_pc5` and `sirius_xm_terrestrial` failed most, and four fast draws a target had not shown it.

## 3. The survey

Every verifier whose bound rests on correlations over samples, symbols or tones, found by reading. `n / N`: verified of draws. "Returning": the four sources, 200 draws each at 10 and at 25 dB (more where stated). "Own period": `periodic noise`.
A bound at 10^-4 allows 0.16 in 1,600.

| id | statistic (where) | returning, before | own period, before | after (returning; own period) |
|---|---|---|---|---|
| `atsc3_tv` | cyclic prefix, `core/atsc3/body.py` | 38 / 1600, 10^-17 | 13 / 200, 10^-24 | 0 / 4800; 0 / 200 |
| `sirius_xm_terrestrial` | cyclic prefix, `core/sdars.py` `search` | 15 / 1600, 10^-22 | 29 / 200, 10^-300 | 0 / 4800; 0 / 200 |
| `sirius_xm` | training sequence, the same; or symbol-rate line | 10 / 1600, 10^-45 | 1 / 200, 10^-33 | 0 / 3200; 0 / 200 |
| `nr_ul` | reference comb alone (F test), `core/nr/uplink.py` | 5 / 1600, 10^-7.7 | 0 / 200 | 0 / 4800; 0 / 200 |
| `cv2x_pc5` | four reference symbols, `core/lte/sidelink.py` | 0 / 1600 | **51 / 200, 10^-102, one confirmed** | 0 / 1600; 0 / 200 |
| `noaa_weather_radio` | envelope pairs, its file | 37 / 1600 (floor 10^-5) | not run | 0 / 1600; 0 / 200 |
| `fm_broadcast` | 19 kHz pilot, its file | 0 / 1600 | 11 / 2944, 10^-12 | 0 / 3200; 0 / 6000 |
| `atsc_tv` | 511 signs a field, `core/dsp/vsb_eq.py` | 0 / 1600 (one field a piece) | noise at the field period: 3 / 12 in 0.2 s, 8 / 12 in 0.5 s | 0 / 1600; 0 / 24 and 0 / 24 |
| `nr_fr1_dl` | SS/PBCH blocks of one cell, its file | 0 / 1600 | 1 / 200, 10^-4.0 | 0 / 1600; 0 / 200 |
| `lora_us915` | dechirped windows of a run, `core/dsp/lora_search.py` | 2 / 1600, 10^-222 | 0 / 200 | 0 / 1600; 0 / 200 |
| `expresslrs_900` | the same search | 0 / 1600 | 0 / 200 | 0 / 1600; 0 / 200 |
| `lte_ul` | reference symbol pairs; prefix and F test since phase 17V | 0 / 1600 | 0 / 200 | not changed |
| `lte_laa_b46` | reference signal, Hoeffding for any signal | 0 / 1600 | 0 / 200 | not changed |
| `lte_downlink`, `lte_m`, `nbiot` | PSS fold, repetition, NPSS / NSSS | 0 / 1600 each | 0 / 200 each | not changed |
| `wifi_halow_80211ah`, `dsrc_80211p`, `public_safety_4940`, `wifi_ofdm_5mhz` | training fields as a gate, SIG bits | 0 / 1600 each | 0 / 200 each | not changed |
| `wifi_ofdm_80211ag`, `wifi_ht_80211n`, `wifi_vht_80211ac`, `wifi_he_80211ax`, `wifi_eht_80211be` | the same | 0 / 1600 each | 0 / 200 each | not changed |
| `dji_ocusync_link`, `dji_ocusync_uplink`, `dji_droneid_ocusync`, `dji_lightbridge_link` | one known symbol, best only | 0 / 1600 each | 0 / 200 each | not changed |
| `dji_lightbridge_uplink` | four cyclic prefixes, best hop only | 0 / 1600 | 0 / 200 | not changed |
| `hd_radio_fm` | 22 reference subcarriers | 0 / 1600 | 0 / 200 | not changed; `keyed 0x0F repeated` stays in `DEFECTS` |
| `iem_ifb_fm_stereo`, `vor`, `ils_localizer` | pilot; modulation templates | 0 / 1600 each | 0 / 200 each | not changed (`iem`: best 10^-3.95) |
| `iridium`, `vdl2_136975`, `ieee802154_oqpsk`, `zwave_lr_912`, `meteor_m_lrpt`, `analog_video_fpv` | known symbols, chips, parity, line pulses | 0 / 1600 each | 0 / 200 each | not changed |
| `air_band_voice`, `wifi_80211b_dsss` | side bands; SYNC and SFD | 0 / 1600 each | not run | not changed |

`gps_l1_ca`, `glonass_l1of`, `galileo_e1_os` measure what their blocks have in common already; at 5 s a draw they got the slow set's 24 draws of the new sources each and no more.
Every other id got those 24 as well: slow set `test_hard_sources` on the four new sources, 99 ids, 3 draws at 10 and 3 at 30 dB a source: 396 cases passed (on the tree before the last commit to `sirius_xm`).
Other formats and periods than the nominal ones, after the repair: XM's numerology of both satellite radio ids, 1,600 draws each: before 12 (repeaters) and 9 (satellites) verified, after 0 and 0. Noise repeated every 1, 3, 4, 5, 7 or 9 symbols: `nr_ul` 0 / 800, `cv2x_pc5` 0 / 800; every slot, symbol or
subframe: `lte_ul` 0 / 400.

## 4. The repairs, and what each costs

Test transmitters, the same trials before and after; SNR as each transmitter defines it.

| id | what was done | cost |
|---|---|---|
| `atsc3_tv` | section 1 | body alone, 30 stations a level, before / after. 0.4 s: 8K 8 / 7 at -18 dB, 30 / 30 at -16; 16K 11 / 10 at -16, 30 / 29 at -14; 32K 11 / 7 at -12. 0.1 s: 16K 7 / 5 at -14; 8K the same. About 0.1 dB, 0.3 dB for 32K. The bootstrap path is untouched |
| `sirius_xm_terrestrial`, `sirius_xm` | the same: 32 other distances, and the own one away from the grid found | repeaters: none (30, 28, 19 of 30 at -16, -17, -18 dB, both). Satellites: the line of the symbol rate alone does not verify any more, because any keyed sender's clock may put one there (1 of 1,850 keyed trains did, 10^-8); it is kept in the result (`log10_line`) and helps the training sequence by 10^-3 at most. Sirius the same or better (18 / 19 of 20 at -15 dB), XM about 1 dB (18 / 10 of 20 at -12, 19 / 16 at -11) |
| `nr_ul` | the comb's statistic is divided by the comb test's own mean in the symbols between the reference symbols (1 for data); and those symbols have to show a cyclic prefix, 10^-1.5 at least, which no part of the comb tests. With the first alone 4 of about 960 further draws still verified | none: 5, 43, 59 of 60 at 0, 2, 4 dB, both (1 of 20 at -2 dB before, 0 after) |
| `cv2x_pc5` | the data symbols are compared at the distances of the reference symbols: alike, the four count as one; a subframe whose data are a better one's is not counted | none: 21, 53, 59 of 60 at -6, -4, -2 dB, both |
| `noaa_weather_radio` | audio like itself after 0.2 to 0.4 s (0.6 or more; speech 0.02 to 0.5, the draws 0.77 to 1.00) is no station; the 1050 Hz tone is taken out first and may not have strong harmonics | none: 2, 42, 58 of 60 at 6, 7.5, 9 dB, both. A steady test tone other than 1050 Hz would not verify any more |
| `fm_broadcast` | the multiplex above RDS may not repeat (0.5 or more; 18 recorded stations 0.02 to 0.03). The pilot's harmonics and the two strongest lines there are taken out first (review of the same day: the first form refused stations with an idle 67 or 92 kHz subcarrier at 30 dB, 0 of 4; now they verify up to 55 dB). A comb of one or two lines above 62 kHz is not caught any more; one of three is from 20 dB with lines of 10 % each, not at 10 dB nor with lines of 2 %. Same counts before and after that change: 0 / 6000 at the own period, 0 / 3200 (0 / 1600 before) on the returning sources, and the 11 draws are still refused | none: 40 of 40 at 0 dB, both (the edge was not looked for) |
| `lora_us915` (and what shares its search: `expresslrs_900`, `expresslrs_2g4`) | the windows of a run are read again with the opposite chirp and with none: a run that keeps a quarter of its evidence follows no chirp (LoRa keeps up to a twentieth, the two draws 0.6 and 0.8) | none: 1, 4, 12 of 20 at -14, -11, -8 dB, both |
| `atsc_tv` | data of the fields compared: copies of one field count once (`HARD_LIMITS` no longer names it) | none: 3, 14, 30 of 30 at -12, -9, -6 dB, both |
| `nr_fr1_dl` | blocks with the same broadcast symbols count once (`HARD_LIMITS` no longer names it) | none: 15, 28, 29 of 30 at -8, -5, -2 dB, both |

**Levels.** The symbol-rate line of `sirius_xm` cannot carry "verified" and stays at candidate. The comb alone of `nr_ul` could not either, and has the prefix beside it now. In the others the evidence carries "verified" once it is counted right.

**Recordings**, before and after:

- ATSC 3.0 at 575 MHz (stored, weak), body alone: 13 cuts of 0.1, 0.2 and 0.4 s; verified in the same ones, the bound equal or up to 6 decades weaker (10^-24 to 10^-18 in the worst).
- Satellite radio repeaters, 31 MSps look: the same counts in 72 cuts at 0.25, 0.05 and 0.02 s on three channels.
- NR at 600 MHz: the same two of twelve boxes, the same bounds.
- C-V2X: the eight public instrument signals its tests know, all as expected, the one with retransmissions included.
- LoRa, 120 records spread over the public set LoRaIQ: 110 verify before and after, with the same bounds.
- File mode, `lut_regions.csv` and `lut_boxes.csv` cell by cell (run seconds left out): no difference on FM 88-108, 700 MHz downlink, 900 MHz ISM, 1090 MHz, television at 515 and 575 MHz, 5170-5190 MHz, 850 MHz uplink 824-849. On
  850 MHz uplink 825-835 two boxes of `nr_ul` keep "verified" with weaker bounds (10^-12.1 to 10^-7.7 and 10^-6.0; this look ran before the prefix condition was added; the two boxes asked again by themselves on the later code verify, 10^-8.9 and 10^-5.7). 1090 MHz and
  5170-5190 MHz were compared on that earlier tree too; none of the ten ids is asked there. The 700 MHz uplink could not be compared (memory).
- **Is a recorded `nr_ul` on its comb alone real?** That one, 2 resource blocks at 826.17 MHz: its symbols have the normal cyclic prefix of 15 kHz OFDM (coherence 0.71, 10^-3.8, nothing the comb test uses). It is an OFDM uplink, no keyed
  signal. An LTE uplink has the same prefix, so this does not say NR.

`tests/test_real_captures.py -k batch-numpy` does not pass on this tree, and did not before: the pinned cells lag the integrated tree. Seven of its captures ran here (the 100 MSps one left out by the brief's limit, 2.4 GHz narrow stopped at 9.9 GB): `cell700_downlink` and `adsb_dme` pass; `fm_broadcast`, `ism900`, `hdtv_uhf`, `wifi5g` fail on `decode_attempts` of ids added since (2, 35, 2 and 2 cells), and the outputs before and after this package are the same cell by cell. `cell850_uplink` passed before and **fails now on four cells of the two `nr_ul` rows above** (confidence and the bound in `verified_by`; label and level stand). Not pinned again: that look takes 9.5 GB, over this package's limit

## 5. Shared code

New: `nacw/core/dsp/elsewhere.py`. Changed: `core/dsp/lora_search.py`, `core/atsc3/body.py`, `core/sdars.py`, `core/lte/uplink_rx.py` (`contrast_many` returns a fourth value; its only caller is NR's), `core/nr/uplink.py`, `core/lte/sidelink.py`, `core/dsp/vsb_eq.py`. Nothing in `nacw/pipeline/`.
Time: the check runs only on a figure that would count: about 1 to 2 s a channel on one core for `atsc3_tv` and satellite radio, nothing elsewhere.

## 6. Not done, not known

- Nothing ran on the device. `<scratchpad>/ofdmnull/gpu_owed.sh`.
- Verifiers that count **words** (sync words, SIG fields, frames) multiply equal ones in places: a chance match in a frame that repeats comes back (`pocsag` is in `HARD_LIMITS`; the Wi-Fi ids' (N p)^k / k! has the form). No draw showed it for Wi-Fi; not of this kind, not changed.
- `lte_downlink`'s fold has the same defect as a number (one PSS match returns in every half-frame of noise that repeats every 5 ms); its SSS condition, z of 6 or more among 672, does not grow with repetition and holds. Not changed; the printed bound is wrong for such a signal.
- The LoRa demodulator raised an IndexError on the framed one of the two false packets (spreading factor 5, a front end of three columns). It is not reached that way any more; the error itself was not looked into.
- 100 MSps and larger looks and the synthetic set were not run, as the brief asks.
- **The memory limit of 8 GB was passed**, by the recorded captures (peaks of 9.9, 9.5 and 9.2 GB, on the tree before as well): stopped when seen, and those looks not repeated.

## 7. Suites

| what | result |
|---|---|
| fast suite, NumPy, in two parts at once, on `7960e00`: negative sets and degenerate words | 2,265 passed |
| the rest | 4,125 passed, 572 skipped (not run: device, data), **1 failed**: `test_wf_cv2x_pc5.py::test_nothing_said_on_the_air_leaves_the_stages`, a figure this package had added to an event's `stats`. Taken out in the next commit; every fast test that names `cv2x` then passed (66, 16 skipped). The whole suite was not run again after that one line |
| slow negative sets and degenerate words, every case that names one of the ten ids or `expresslrs_900`, as target or as source | 2,356 passed, none failed (in two halves; begun on `7960e00`) |
