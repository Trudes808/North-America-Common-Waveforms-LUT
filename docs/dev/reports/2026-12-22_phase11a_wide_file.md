# Phase 11A: every detected region of a wide look (file mode)

Branch `phase11a-wide-file` from `main` `7a60c59`. Not pushed. 2026-12-22.
Scratch: `/tmp/claude-1072903897/s/319337503655/scratchpad/p11a/` (@RUN@ the final runs, `meas0/` and `meas1/` the measured boxes, before in `../p10w/final/`).

## In short

@SHORT@

## A. What the open detections are

`tools/unlabelled_account.py measure` reads the recording under every open box; `report` classes it. Full tables, per look and over
all: `docs/dev/wideband/unlabelled_before.md` (phase 10W's runs) and `unlabelled_after.md`. 44 recordings, each once.

@ATABLE@

Top lines before, by boxes:

@ATOP@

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

**Class 3, the waveforms to build next: these looks name none.** @CLASS3@ Width and length alone do not name a service, so a radar is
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

@BTABLE@

@COST@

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
recordings whose metadata name the radio. The spurs of the brief: 99.54 MHz is on none of these looks' lines, 2455 MHz is a multiple of 2.5 MHz the grids do not
claim, and the X310's 200 MHz multiples have no recording here to test; @SPURS@.

**Three faults in existing labels, found while checking the figures and fixed:**
@FAULTS@

@REST@
