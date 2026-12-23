# Phase 11A: every detected region of a wide look (file mode)

Branch `phase11a-wide-file` from `main` `7a60c59`. Not pushed. 2026-12-22.
Scratch: `/tmp/claude-1072903897/s/319337503655/scratchpad/p11a/` (`r11/` the final runs, `meas0/` and `meas1/` the measured boxes, before in `../p10w/final/`).

## In short

- **72 % of the open detections were never an emission of a service.** They are clock lines of the two radios and of the machines beside
  them. Phase 10W had read them as bursts past the analysed part.
- Boxes of the 44 recordings (47,614): **open 25,155 -> 7,474**. Best guess 12,726 -> 30,077, of which 19,278 say "the receiver", not a
  service. Verified 1,346 -> 1,832. **Confirmed 8,387 -> 8,231**, and that number hides two opposite moves:
  - 2,714 boxes rose to verified or confirmed, 2,674 of them after the old analysed part (Wi-Fi 5 GHz 1,331, Bluetooth LE 800,
    Bluetooth BR/EDR 363, Wi-Fi 2.4 GHz 168).
  - 2,375 boxes lost a verified or confirmed label they should not have had (faults older than this package, below), and 95 fell from
    confirmed to verified because eight windows are paid for.
- Known always-on emitters: unchanged, 167 of 178.
- The antennas: both radios hear nothing on any port, at the start (N320) and at the end (N320 and X310). No live look was possible.

## A. What the open detections are

`tools/unlabelled_account.py measure` reads the recording under every open box; `report` classes it. Full tables, per look and over
all: `docs/dev/wideband/unlabelled_before.md` (phase 10W's runs) and `unlabelled_after.md`. 44 recordings, each once.

| class | before | share | after | share |
|---|---|---|---|---|
| 1 piece of a known emitter no rule attributed | 117 | 0.5 % | 117 | 1.6 % |
| 2 known waveform, stage failed or not run | 3,118 | 12.4 % | 1,616 | 21.6 % |
| 3 real emission, no waveform in the library | 2 | 0.0 % | 2 | 0.0 % |
| 4 detector artefact | 1,772 | 7.0 % | 2,292 | 30.7 % |
| 5 receiver artefact | 18,064 | 71.8 % | 862 | 11.5 % |
| not identified | 2,082 | 8.3 % | 2,585 | 34.6 % |
| all open | 25,155 | | 7,474 | |

Top lines before, by boxes:

| boxes | class | what |
|---|---|---|
| 3,976 | 5 | harmonics of a 156.25 MHz Ethernet clock (1,113 of them folded at the X410's converter) |
| 2,380 | 5 | a 120 MHz oscillator |
| 2,198 | 5 | the X410's 30.72 MHz clock tree |
| about 2,150 | 5 | spread-spectrum clocks, lines every 31 to 34 kHz |
| 1,599 | 5 | a 148.5 MHz video clock |
| 1,533 | 5 | the N320's comb of about 1 MHz |
| 1,287 | 5 | a grid of 1200/127 MHz, X410 only |
| 1,087 | 5 | harmonics of the 10 MHz reference |
| about 1,080 | 2 | 2.4 GHz bursts of a Bluetooth or Zigbee size, half of them after the analysed part |
| 984 | 2 | bursts of a TDD NR carrier (3.45 to 3.55 GHz and C-band) |
| 982 | - | steady bands of unknown source |
| 961 | 4 | noise |

After, the largest groups are steady bands (1,200) and lines (678) of unknown source, noise (1,095), 2.4 GHz bursts whose packet did not
decode (622), merged boxes that list their contents (466) and skirts (459).

**How the receiver was recognised**
- The boxes lie on steady unmodulated lines in the averaged spectrum of the whole look, 7 to 72 dB over the noise. The same absolute
  frequencies appear in looks tuned elsewhere.
- Of the X410's lines of 15 dB and more, 82 % lie on the grids of `receiver_clock_line.yaml`; the same lines moved by a random 0.3 to
  3 MHz fall on them 1.0 % of the time. N320: 19 % against 1.7 % (its other strong lines are channels and combs).
- Sources: the X410's 30.72 MHz clock tree and a 1200/127 MHz grid; the N320's 12.5, 25/3 and 122.88 MHz trees; and, in both
  radios, Ethernet clocks (156.25 and 25 MHz), oscillators at 120 and 120.744 MHz, and a 148.5 MHz video clock. The last ones are
  the machines on the bench, not the radios.
- Humps of several MHz (858 to 868 MHz, 1.6 to 1.7 GHz, 5.39 to 5.40 GHz) are lines 31 to 34 kHz apart: spread-spectrum clocks.
- Bursts of 0.62 to 0.69 ms every 16.67 ms are the vertical blanking of a 60 Hz display.
- Past +-200 MHz the X410 folds: 44 Bluetooth LE advertising packets passed their CRC at 2893.52 MHz, which is 2402 MHz.

**Phase 10W's reading was wrong on two points.** The X410 boxes "after the analysed part" were not mostly bursts nobody had looked at, but
the receiver. And the open boxes of the 850 MHz uplink look lie at 850 and 854 to 868 MHz, on clock lines, not in the uplink.

**Class 3, the waveforms to build next: these looks name none.** Two boxes near 2486 MHz have the width of a Globalstar carrier and
nothing more; I would not build on them. Width and length alone do not name a service, so a radar is
claimed only for a train of pulses at a constant interval; 45 bursts of about 150 us near 1280 MHz have none and are "not identified".
What would add most labels is not a new waveform but a second signature for one the library has: NR TDD carriers whose SS/PBCH block is too
weak to verify (3.45 GHz service, CBRS). Its verifier would look for the PDSCH DM-RS or the PDCCH's, slot by slot, in the
bursts the detector already boxes.

## B. The whole recording

`nacw/pipeline/windows.py`, on by default, `--first-part-only` restores the old behaviour. The rest of a long recording is cut into
windows of whole detector frames with 4 ms of padding; each is a short recording of its own to stages 1 to 3, unchanged; events go back to the
recording's time and into the one result pool. K windows are paid for: log10 K on every bound, log2 K off every count of
integrity bits, the first window included. Not paid: an identity (a Bluetooth piconet) confirmed in one window helps boxes in others at
its single-window strength; that is at most 3 bits of 24.

| service | rate | guess / verified / confirmed before | after | boxes in the band |
|---|---|---|---|---|
| Bluetooth 2.4 GHz | 491.52 | 704 / 1 / 71 | 556 / 9 / 281 | 1,168 |
| Bluetooth 2.4 GHz | 200 | 1,468 / 26 / 667 | 1,054 / 56 / 1,248 | 2,916 |
| Wi-Fi 5150-5250 MHz | 491.52 | 465 / 1 / 61 | 25 / 231 / 271 | 889 |
| Wi-Fi 5735-5815 MHz | 491.52 | 179 / 0 / 31 | 27 / 0 / 182 | 271 |
| Wi-Fi 5490-5590 MHz | 200 | 216 / 3 / 62 | 97 / 30 / 158 | 471 |
| Wi-Fi 2.4 GHz | 491.52 | 79 / 1 / 18 | 57 / 3 / 54 | 925 |

**What one second of 491.52 MSps costs** (X410, 5054 to 5546 MHz, 2,225 boxes, 35 tracks, 8 windows; `--measure batch --stages device`, one process, code
`c577f28`, two CPU suites of mine running beside it):

| stage | time |
|---|---|
| stage 1 measurement | 6 s |
| stages 2 and 3, all 8 windows (3 to 4 s for each later one) | 28 s |
| box labels, with the artefact rules | 13.7 s |
| whole command | **49.3 s** |

Memory: 2.6 GB peak resident, 5.5 GB peak in CuPy's pool. By design it does not grow with the recording, as one window is in memory at a time;
I did not measure a longer one. The 2.4 GHz look
(0.77 s, 2,164 boxes, 6 windows) took 74 s and 3.3 GB on an earlier state of the code: decoding attempts set the time, not samples. On NumPy the
full-second looks took 300 to 980 s, one process each. The CuPy run gives the same number of boxes at every level as the NumPy run of this look.

## C. Known waveforms that fail on wide looks

| what 10W saw | cause | state |
|---|---|---|
| Wi-Fi 135 confirmed of 2,246 boxes at 200 MSps | the count is of all boxes in the band, most of them Bluetooth or clock lines. Of Wi-Fi-wide boxes most confirm at 62.5 to 100 MSps. The rest at 100 MSps are frames of 4 to 8 dB (median 6.6; the confirmed ones 26.7): no FCS passes, and one frame's L-SIG and format bits (18) cannot pay for the search | explained; B raises the 200 and 491 MSps looks. The verifier is unchanged: the cause is not its rate or centre |
| 700 / 850 MHz uplink bursts 40 % open | not uplinks: clock lines (A) | labelled by D |
| TV never confirms at 50 MSps or more | signal, not rate: equalised MER is 0.6 to 6.4 dB on every station of these looks, and the same stations give 2.6 to 4.0 dB at 31.25 MSps. 581 MHz has 19.6 dB in its 20 MSps look | settled, no fix |
| LTE without a MIB drawn too wide | its width came from the spectrum and ran into the next carrier | fixed: carriers do not overlap |
| a merged cellular box keeps the ladder's variant | | fixed: no variant when NR and LTE are both inside |
| TV on 183 MHz (1e-7.8) | a pilot of its own at 180.3094 MHz, 31 Hz from nominal, 16 dB over the noise; field syncs at another time than 177 MHz's (18.3 against 8.9 ms) | a real, weak station: the label stands |
| NR in 3.45 to 3.55 GHz, all open | real TDD bursts of a 60 MHz carrier; no SS/PBCH block verifies in 24 windows over the band | best guess by the licensed band, with the cyclic prefix as evidence |

**The licensed band** (`nacw/pipeline/leftovers.py`): an open box that holds a burst, inside a band licensed to one service that comes in
bursts, of a possible width and length, is a best guess at it (confidence 0.4, or 0.7 with a cyclic prefix). Never more.

## D. Receiver artefacts

`nacw/pipeline/artefacts.py`, `--no-artefacts` turns it off. New record `receiver_clock_line`; `receiver_spur_comb` and `receiver_dc_spur`
are now also given from the averaged spectrum. A box takes the label as a best guess when the line holds 0.4 of its average power and
nothing switches on, or of its power during the box. A stage-1 guess gives way, a verified label never does. The grids apply only to
recordings whose metadata name the radio. The brief's spurs (N320 99.54, 2455 and 2457.95 MHz; X310 multiples of 200 MHz) are in the
record, but had no box of their own on these looks, so they are untested on recordings.

**Three faults in existing labels, found while checking the figures and fixed:**
1. **An always-on track handed its label to every box in it** (the reviewer's finding 1, and phase 11L's look d009). `emitters.keep_inside`: an
   inherited label ends at the emitter's extent and at the record's band. In the wide looks **1,619 boxes** came down: 833 to a best guess, 786 to open. 850-900 MHz look: 983 confirmed -> 113. PCS downlink: 532 -> 196 (the gap at 1960 to 1970 MHz). d009: 3,090
   verified FM -> 463, all on a station, none outside 87.8 to 108 MHz (1,748 before).
2. **A steady line took the label of packets that crossed it.** Bluetooth or Wi-Fi packets, or a phone's uplink slots, verified a track that was "always
   on" only because of a clock line or a merged box, and its slices inherited it. **712 boxes** came down, 631 of them "confirmed Bluetooth" in
   the 2411-2473 MHz look. Such a track keeps the label only when boxes with packets of their own hold 0.3 of its area.
3. **A 21 MHz box was "confirmed P25"** because its one channel held half of its power. Emitters now have to fill 0.3 of a box (1 box).

The remaining 44 of the 2,375 are the flooded X410 VHF boxes the review of phase 10W had already fixed.

**Check of the rules against the labels they must not touch**: on six looks I measured all 2,397 verified and confirmed boxes. The artefact rules would
have taken 50, which they never may: 12 on a P25 channel that sits on a comb tooth, and 38 on a "verified uplink" at 824.989 MHz. The
second was fault 2, found that way.

### Changed pinned rows

130 rows of the nine captures, listed in `tests/data/phase11a_changes.md`, re-pinned against `main` in two commits of their own (`741227f`, and
`d0f2acd` for the 4 rows the centre-leakage fix moved).
- 39 tracks take the label of the receiver's line their boxes lie on (12 were a guess at an ISM 900 device).
- 84 rows change box counts only: open boxes become best guesses.
- 7 rows (FM 90.5, 92.5, 95.5 MHz and the TV track) lose inherited labels on 62 boxes off the emitter, and 6 FM guesses.
- No other verified or confirmed box moved. No synthetic row changed (188 rows, 189 captures).

### What got worse, or is doubtful

- Detector artefacts among the open boxes rose from 1,772 to 2,292: boxes that lost a wrong label are open now and show up here.
- Confirmed boxes fell by 156 net. 95 boxes went from confirmed to verified only because the longer search is paid for.
- A best guess can be wrong: a clock grid names a random line 1.0 % (X410) to 1.7 % (N320) of the time, and the grids are of this bench. The video
  clock's spread band is 0.09 % of the spectrum; a narrow steady emission inside it that nothing labels would be called a clock.
- 631 boxes of the 2411 MHz look were confirmed and are now 395 guesses and 236 open. Most are probably Bluetooth; none has evidence of its own.
- The wide-look numbers are of code `3e2c7d0` (two X410 looks: `047c0b6`), before the centre-leakage fix `c577f28`. That fix can only move open or
  guessed boxes at the tuned frequency; there are about 40 on these looks.
- The runs mix engines (NumPy and CuPy, 0 fallbacks), as the GPU was shared.
- LTE at 1947.5 MHz, without a MIB, is now drawn 1.1 MHz wide (its neighbour's 15 MHz carrier leaves no room).
- The licensed-band guess knows no waveform: a radar in 3.45 to 3.55 GHz would be written `~cellular_TDD_C-band`.

## E. Live antennas

`python -m tools.live_look ports`: the N320 at the start and at the end of the work, the X310 at the end only. All 8 port and band combinations of
each say "nothing". The N320 reported `claimed: false`; the X310's discovery gives no claimed field (`null`), and its check ran without an error. **No
live campaign, so nothing here is validated on a live antenna.**

One use was made of a deaf port: two receive-only captures of 0.5 s at 920.76 MHz, 83.3 MSps (N320, `--allow-deaf`, IQ deleted). A deaf port holds
only the receiver, so every label of a service on it is wrong. The first showed the centre-leakage rule failing: 4 of 157 boxes had the label and 152
read `~ISM_900MHz_device`, most at the tuned frequency. The leakage there is a line on a cusp of flicker noise, too weak to dominate a 1 ms box. After the
fix, on the second capture: 88 of 131 boxes are centre leakage, **40 still read "ISM 900 device"** (away from the centre, at 919.5 and 922 MHz among others) and 3 are
open. Stage 1 still guesses at a device on receiver noise in that band. The rule was adjusted on this second capture; it has not been tried on a third.

## Suites

The code is that of `c577f28` in every row; later commits change pins, figures and this report only.

| suite | result |
|---|---|
| fast suite, GPU on | **4 failed**, 2,254 passed; the 4 pass when run as below |
| nine captures and four derived wide looks: legacy, batch-numpy, batch-cupy-device | 13 passed each (pins of `d0f2acd`) |
| nine captures: batch-cupy | 9 passed |
| synthetic set, batch-cupy-device | 1 passed |
| synthetic set, legacy | 1 passed |
| live loop (replay, scenarios, scheduler, ledger, intake, sub-channels) | 103 passed |

The 4 failures are `tests/dsp/test_channelizer.py::test_extract_matches_legacy_{numpy,cupy}`, both data types, and `main` fails the two NumPy ones in the same way. The
samples agree; the test sums the energy of 3 million samples in single precision, and with `OPENBLAS_NUM_THREADS=1`, which my script sets, that
sum is off by 1.04e-4 (1e-6 in double precision). With the variable unset the file passes on both trees (13 of 13 here, with the GPU). The test should
sum in double precision; I left it alone.

**Not run**: the full negative sets; the synthetic set on batch-numpy and batch-cupy with the final code (batch-numpy on an earlier state: no row
changed); the 10W study on derived looks (only look d009 was); the older X410 `rt` masks on the final code; anything on a merge with phase 11L.

Against the rules of the machine: for short spells I had more than 4 CPU-heavy processes (up to 7, leftovers of a stop script, since fixed); one
early timing run used the GPU while another process was using it, and the legacy suite, which I took for a CPU job, held the GPU beside
others of mine.

## Figures (opened)

`docs/figures/phase11a_{cell850dl_50M,lmr800_61M,lband_491M,ism2g4_491M,cband_200M}_before_after.jpg`. Receiver artefacts are drawn dotted brown and
counted apart from the other guesses. The four older montages
(`stages_file_{stress,sweep,ism900_sweep,wave2}.jpg`) are regenerated on the final code. Under `--split-wide` a clock-line box that inherits the
label from its track is drawn and counted as an ordinary guess (179 boxes of the ISM 900 look); label and level are right, the colour is not.

## Open

1. File mode still drops a weak FM station within 400 kHz of one 8 dB stronger (`FM_SKIRT_HZ` / `FM_SKIRT_DB`): the reviewer shows 92.9, 93.3 and
   95.9 MHz are real stations. Taken out of this package; to follow once phase 11L's programme test is merged.
2. NR TDD carriers without a readable SS/PBCH block stay best guesses (class 2 above).
3. 2.4 GHz: 622 open bursts of a Bluetooth size whose packet did not decode. Not traced further.
4. 1,200 steady bands and 678 steady lines of unknown source, most in the N320's 850 MHz and FM looks (76.0018 and 70.0019 MHz among them).
5. The X410's folded emissions (367 boxes) are open; nothing labels them as the waveform they are, one rate away.
6. An identity confirmed in one window is not charged for the number of windows (B).

## For the later merge with phase 11L

`emitters._judge`, `narrow_peaks`, `FM_PEAK_DB`, `FM_SKIRT_*`, `MIN_ON` and the raster constants are unchanged. `explain(sp, emitters, lo, hi)` gained two
optional arguments, `step_hz=0.0, stations=False`; without them it behaves as before. `boxes.ResultPool.add` gained `looks=None`,
`attribution.Support` a field `looks=1`, `CaptureIQ` and `Channelizer.from_file` a `start=0`. A trial merge with `phase11l-live-wide` at `e26a6b4` shows no textual
conflict; I did not run the suites on it.

## Files outside the brief's list

`nacw/cli.py`, `nacw/core/channelizer.py`, `nacw/pipeline/{windows,artefacts,leftovers}.py` (new), the library record and its index, `tools/plot_spectrograms.py`,
`tools/evaluate_{box_rows,ladder_changes}.py`, `docs/PLAN.md` 3.6. No waveform stage file, threshold or live-loop file was changed.


## Addendum from the review (2026-12-22)

Written by the reviewer after the merge (`7ee6f6d`). The package's own text above is unchanged.

**What the review ran**, on the package's final tree `9541054`: fast suite with the GPU 2,258 passed; NumPy only 1,992 passed, 266 skipped; nine
captures and four derived looks 13 passed each on `legacy`, `batch-numpy` and `batch-cupy-device`, 9 passed on `batch-cupy`; synthetic set passed on
`batch-numpy` and on the device engine; live loop tests 121 passed. Five wide looks were run again through file mode and two of them compared box
by box with a run on the code before (850 MHz downlink look off centre at 50 MSps, FM look at 50 MSps): no label resting on a box's own evidence
changed, no `cellular_downlink_850` label is left below 869 MHz, no FM label lies outside 87.8 to 108 MHz. The 35 boxes at 854.83 to 854.91 MHz
that fell from confirmed LMR to `~spur_comb` had their label from a merged track whose evidence lies in the carrier at 855.2 MHz.

**The lines are real, and most of them are not the receiver's.** Two checks on the samples, with the reviewer's own scripts:

1. Stored recording `OTA/n320_cell850_uplink_814-876MHz_wide_c845M_r61p44M_g45_ch1` (antenna on), averaged spectrum with 469 Hz bins: 263 lines of
   8 dB or more in 856 to 869 MHz, neighbours 33.1 kHz apart (standard deviation 0.6 kHz), 14 % of them within 1 kHz of the band's 12.5 kHz
   channel raster (16 % by chance); in 851 to 856 MHz 73 % of the lines are on the raster. So the hump is a spread-spectrum clock, as section A says,
   and not channels.
2. The same radio, channel, port, tuning, rate and gain **with nothing on the port** (one receive-only look of 0.5 s on 2026-12-22,
   `~/NACW-live/2026-12-22_deafcheck_845_review`): in the whole 61 MHz one line of 10 dB or more is left, the leakage at the tuned frequency. With
   the antenna there were 215 in 856 to 869 MHz alone. The comb of 1.0034 MHz stands 7.0 dB over the local floor at its tooth positions with the
   antenna and 0.4 dB without. The noise floor is 5.5 to 15 dB lower without the antenna, so a line made inside the receiver would stand out
   more there, not less. Through file mode the deaf look has 68 boxes (57 at the tuned frequency, 6 `~cellular_uplink_850` by track estimate, which are
   errors, 5 open); the stored look has 2,493, of which 1,956 were labelled as receiver artefacts.

On this band of the N320, then, the spread-spectrum clock, "the N320's comb of about 1 MHz" and the Ethernet-crystal lines come in through the
antenna port, or belonged to a state of the bench in November that is gone. The likely source is clock radiation of equipment near the antenna.
They are still not a communications waveform, and a best guess that says so is right; but the labels `~receiver_clock_line` and `~spur_comb`, the
evidence texts and the figure legend ("a best guess at the receiver, no emission") name a source that is not established, and "no emission" is
wrong where the line is radiated by something. Only the leakage at the tuned frequency is shown to be the receiver's own. The X410's lines were
not tested: that radio is not on the bench now.

**Consequences, handed to phase 12G:** keep the receiver's own lines (there with nothing on the port; a per-receiver profile can hold them) apart
from clock interference that arrives through the port (recognised by its own properties, named as an unintentional emitter's clock line of unknown
source); the clock grids of `receiver_clock_line.yaml` describe this site, not the radios; repeat the deaf-port comparison at other tunings and on
the X310 for each source the account names.

**Other limits found in review:** for an open box, the rule at the tuned frequency accepts any box of up to eight detector columns around the
centre once the recording's average shows leakage there (eight boxes of 0.1 ms and 3.8 MHz at 2450 MHz on the X410 2.4 GHz look); the averaged
spectrum and the box measure of `artefacts.py` run on the CPU.
