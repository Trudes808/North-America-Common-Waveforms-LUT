# GLONASS L1OF (`glonass_l1of`) and Galileo E1 open service (`galileo_e1_os`), burst of 2026-12-27

Branch `burst-gnss-more`, from `burst-gps-l1` at `13ae165`. NumPy only: the GPU was down. **On the test transmitters only: no recording was read.**

## 1. What is built

| Part | GLONASS L1OF | Galileo E1 |
|---|---|---|
| codes, tracking, check | `nacw/core/dsp/glonass_code.py` | `nacw/core/dsp/galileo_code.py`, codes in `nacw/core/galileo_e1.json` |
| verifier | 14 channels, one 511-chip code; verified at most | 36 pilot codes (E1-C); verified at most |
| demodulator | navigation strings, Hamming check, 8 bits each | I/NAV pages of E1-B, CRC-24 |
| test transmitter, look-up record | `glonass_l1of`, `glonass_l1` | `galileo_e1_os`, `galileo_e1` |

Both use the acquisition of `nacw/core/dsp/ca_code.py`, which takes a code family now (`Family`: spectra, samples and length of a code period, carrier); with none given it is what it was for GPS. Both are searched for
without a box (`emitters.BURIED`) when a look holds the whole band: 1597.55 to 1605.89 MHz, 1575.42 +- 2.075 MHz. A look that holds a part of the GLONASS band is not searched.
The live loop does not ask for them, as for GPS.

## 2. Sources

- GLONASS Interface Control Document, L1 / L2, edition 5.1 (2008): 3.3.1.1, 3.3.1.4, 3.3.1.6, 3.3.2.1, 3.3.2.2, 4.3.3, 4.7 with Table 4.13.
- Galileo OS SIS ICD, issue 2.2 (November 2025), from the publisher's site: Tables 2, 3, 10, 22, 26, 27, 38, Eq. 11, 12, 25, 26, 3.6.1, 4.1.4, 4.3.2, 5.1.9.4, Annex C.2, C.7, C.8, D.2.

Checks against the documents:

- GLONASS code: first chips 111111100 as printed; the receiver's register and the transmitter's recursion agree. Check: the receiver uses the printed bit lists of Table 4.13, the transmitter Hamming positions; every string agrees.
- Galileo primary codes: the document's own attachments C7_E1B.txt and C8_E1C.txt (issue 2.1 has no attachment). 50 + 50 codes of 1023 hexadecimal digits; each is balanced and its autocorrelation one chip off is exactly
  0, which one wrong chip would break. The document prints no test vector for these codes. Secondary code: the document writes out its 25 chips; equal.
- Galileo page coding: the worked example D.2 (120 bits to 240 symbols) is reproduced by the transmitter and undone by the receiver. CRC polynomial: (1 + X) P(X) multiplied out, 0x1864CFB.

**For the owner to decide:** the ICD is under copyright and its terms allow use of the codes in a product and their storage with the source named; `galileo_e1.json` carries the source, the notice and the link. Whether the table may stay in a repository that
is given away is not for this report.

## 3. Stage 2: search and bound

| | GLONASS | Galileo |
|---|---|---|
| coherent | 5 ms | 4 ms (one code period) |
| Doppler | +-10 kHz, 202 bins of 100 Hz | +-8 kHz, 130 bins of 125 Hz |
| looks | 0.1, 0.3 s | 40, 120 ms |
| cells of the first look / all | 5.8e6 / 1.2e7 | 7.7e7 / 1.5e8 |

Every cell of every look is paid for. The tail is that of `gps_l1_ca`. For GLONASS one code is searched at a time, so the spread that measures what the blocks have in common is taken without the nine code phases at the
strongest cell (`Family.alone`); otherwise a satellite would count as its own interference.

Not taken (tests, one trial each, best bound worse than 10^-3): noise, carriers at +40 dB and without noise, comb, noise repeated every 1, 5 and 10 ms (GLONASS) or 1, 4 and 10 ms (Galileo) at +10 dB, random data in the same modulation at +20 dB, a wide interferer; for GLONASS a keyed carrier.

**Margins between the systems** (worst pair, band-limited codes):

| | dB under the satellite's own peak |
|---|---|
| any of 32 GPS codes on any of 36 E1-C codes, 40 Doppler steps of 250 Hz | 25.8 |
| the same on E1-B codes | 26.3 |
| another satellite's E1-C / E1-B on an E1-C code | 24.2 / 23.3 |
| a Galileo pilot on a C/A code, 1 ms (a quarter of its code; the next quarter is another one) | 20.1 |
| GLONASS on another channel or Doppler, whole kHz away | 27.1 |

Tests, 40 to 100 ms: GPS alone at 76 dB-Hz a satellite gives no Galileo, Galileo alone at the same level gives no GPS, both together each their own satellites only. GPS moved onto a GLONASS carrier gives no GLONASS, GLONASS cut out for the GPS search gives no GPS.
Within a system a weaker entry is dropped 19 dB (Galileo) or 20 dB (GLONASS, only when the carriers are whole kHz apart, +-300 Hz) under a stronger one: a real satellite that far down is lost with it.

## 4. Stage 3: what confirms

- **GLONASS: 8 bits a string of 2 s, less log2(200) = 7.6 for the place, 1 for each further satellite and log2 of the satellites asked.** One satellite: 4 strings, 24.4 bits, 8 s, up to 10 s from any start. Five satellites with one string each: 26.0 bits;
  2 s, up to 4 s from any start. A string counts once whichever satellite sends it (the almanac is the same from all), so a short piece that falls on almanac strings may stay verified. Time mark (30 elements) and opposite halves are asked for and not counted.
- **Galileo: 24 bits a page of 2 s, less log2(500) = 9.0 for each satellite and the choice.** One page is 15 bits and does not confirm; two satellites with one page each 29; one satellite with two pages 39: 4 s, up to 6 s from any start.
- All-zero strings and pages satisfy their checks. Constant, alternating (strings) and nearly empty ones are refused, tested.
- Returned: channel or satellite numbers, Doppler, C/N0, counts. No string or page leaves the function, no field of one is read: no time, orbit, health or position; nothing of the Galileo search-and-rescue and authentication fields.

## 5. How much signal is needed, and time

One satellite in white noise, the verifier's own search with every cell paid for (`tools/gnss_sensitivity.py`). Few trials: an indication, not a curve. C/N0 of Galileo is data and pilot together; the pilot searched has 3 dB less, and 1 dB lies outside the band.

| | found / trials |
|---|---|
| GLONASS, 0.1 s | 31, 33, 35 and 37 dB-Hz: 6/6 each |
| GLONASS, 0.3 s | 28 and 30 dB-Hz: 4/4 each |
| Galileo, 40 ms | 36 dB-Hz: 1/6, 38: 3/6, 40 and 42: 6/6 |
| Galileo, 40 and 120 ms | 34 dB-Hz: 3/6 (higher levels not run) |
| Galileo, 4.1 s, pages whose CRC agrees | 36 and 40 dB-Hz: 2 of 2 each |

The level at which GLONASS begins to fail was not reached. The search for GLONASS went on to 1 s when nothing was found when these were run; no piece of the table is long enough to have used it. No satellite but the one sent was listed.
Single cases of the transmitters through both stages: six GLONASS satellites of 35 to 37 dB-Hz in 2.3 s, 6 of 6 strings, 32.8 net bits; four Galileo satellites of 32.5 to 34 dB-Hz (pilot) in 2.3 s, 3 of 3 pages, 34.1 net bits.
0 dB SNR in the band of the test transmitters is 69.2 dB-Hz (GLONASS) and 66.1 dB-Hz (Galileo) for one satellite.

Elapsed on NumPy with two threads on a loaded machine: GLONASS 0.1 s look 7 to 10 s, strings of six satellites in 2.3 s 14 s; Galileo 40 ms look 8 to 9 s, pages of four satellites 6 to 9 s. The 120 ms look costs three times the first.

## 6. What rests on the test transmitters alone

Everything. Not seen: a front end's clock drift, multipath, real levels, two GLONASS satellites on one channel, Galileo alert pages (not read: only nominal ones), a sampling clock off by ppm together with the raster.
**Stored recordings that hold the bands** (from the list of the GPS package, by centre and rate, **not opened here**): those of 0.1 s at 200 MSps, centres 1535.4, 1589.3 and 1643.1 MHz for both signals and 1481.6 MHz for Galileo alone,
and the one of 1 s at 491.52 MSps, centre 1500 MHz, for both. 0.1 s gives verified at best.

**Capture plan (receive only).** As for GPS, one capture for all three: outdoor antenna with a view of the sky and an L1 low-noise amplifier that passes 1573 to 1606 MHz; centre 1583 MHz, 50 MSps (1558 to 1608 MHz, every carrier off centre), 12 s, 16-bit; one more with a load in place of the antenna, which must find nothing.
Expected outdoors: 6 to 9 GLONASS channels and 6 to 10 Galileo satellites, confirmed.

## 7. Owed

1. Device tests (commands in the hand-back) and the time per look on the GPU. An empty look over 1575 MHz costs both Galileo looks on the host.
2. The fast suite, the complete negative sets, the synthetic set, the audit tools with the two new ids.
3. The recordings above, then a capture.
4. GLONASS in a look that holds a part of the band: the verifier already searches the channels it is given (`held`), `emitters._buried` asks for the whole band.
5. Galileo: blocks of one code period lose up to 4 dB where they straddle two; two periods of signal against one of code would bring that back for twice the work. The live loop, as for GPS.
