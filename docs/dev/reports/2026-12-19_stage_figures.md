I've extended `tools/plot_spectrograms.py`, added its tests and made the four figure sets. Each detector box is now coloured by how far its detection got, and every panel has stage lanes under the waterfall. One part is missing: the live LMR 800 replay crashes in the live scheduler, so the split P25 channels in live mode are not drawn.

The work is committed as `e526517` on `plots-stage-lanes` (not pushed). The 5 new tests pass, and the fast suite gives 1571 passed, 1015 deselected (6 min). I opened every final figure. All runs used the GPU engine with `--attempt-decode --no-write`, writing only to scratch.

**Files**
- Tool: `/home/sat3737/Documents/NACW-LUT-plots/tools/plot_spectrograms.py`
- Renderer: `/home/sat3737/Documents/NACW-LUT-plots/tools/plot_overlays.py`. I split it into shared parts that both tools use. Its own output and the old figure style are pixel-identical to before.
- Tests: `/home/sat3737/Documents/NACW-LUT-plots/tests/test_tools_plot_spectrograms.py`
- Figures:
  - `/home/sat3737/Documents/NACW-LUT-plots/docs/figures/stages_file_stress.jpg`
  - `/home/sat3737/Documents/NACW-LUT-plots/docs/figures/stages_file_sweep.jpg`
  - `/home/sat3737/Documents/NACW-LUT-plots/docs/figures/stages_file_wave2.jpg`
  - `/home/sat3737/Documents/NACW-LUT-plots/docs/figures/stages_live.jpg`
- Single-panel PNGs: `/tmp/claude-1072903897/s/319337503655/scratchpad/plots/final/A/`, `/tmp/claude-1072903897/s/319337503655/scratchpad/plots/final/B/`, `/tmp/claude-1072903897/s/319337503655/scratchpad/plots/final/C/`, `/tmp/claude-1072903897/s/319337503655/scratchpad/plots/final/D/`
- Reports, ledgers and run/render scripts: `/tmp/claude-1072903897/s/319337503655/scratchpad/plots/runs/` and `/tmp/claude-1072903897/s/319337503655/scratchpad/plots/` (`run_A.sh`, `run_BC.sh`, `run_BC2.sh`, `run_D.sh`, `render_ABC.sh`, `render_D.sh`)

**Options added**
- `--ledger <ledger.json | replay.json>`: live mode. `--report` is no longer required when this is given.
- `--colour-by {level,label}`: `level` is the default; `label` draws the old figure.
- `--span PATTERN=LO:HI`: draws only that window (MHz) of the capture, with a finer FFT.
- `--zoom PATTERN=LO:HI`: the same window, added as an extra panel after the full one.
- No frames-per-panel option: `--max-frames` already does it.

**Where I departed from the brief**
- **Label text:** written in black on a chip tinted in the level colour, because yellow text is unreadable on the light background.
- **Extra lane:** a "detected" lane above stage 1, so a frequency that stops before stage 1 is visible.
- **Colours:** every pair of the five stays at least 9 apart (OKLab ×100) under simulated colour blindness. Confirmed is vermilion with the thickest line; a tie is also dashed.
- **Sweep looks:** ATSC, NR and cell 700 had to come from `lut_sweep_2026-11-10_b_preprocessed_m12s`; the main sweep preprocessing has 0 regions on those looks.
- **NOAA panel:** uses an extra `--split-wide` run of the X410 VHF look, zoomed to 155–170 MHz. Without splitting nothing at 162.4 MHz gets a label. Its parent rows are identical to the default run's.
- **2.4 GHz live replay:** run at a 100× budget instead of 20×, as the earlier live-ledger replay did.

Tallies below are confirmed / verified / candidate or tie / unlabelled.

**A. Stress captures (tracks)**
- **FM 88–108** (2/10/1/69): stations verified, 2 confirmed stereo. HD Radio is confirmed on 1 station (verified on 3). 16 fragment boxes beside stations stay gray, with FM verified only "in band".
- **Cell 700 DL** (2/1/0/39): two 10 MHz LTE cells confirmed, the 5 MHz cell verified. LTE‑M is confirmed on 2 cells. The 39 gray boxes are fragments of the 5 MHz carrier.
- **ISM 900** (0/0/70/14): stage 1 only (spur comb, ISM devices, meters, RFID, LoRa). Nothing in this band can be verified.
- **ADS‑B/DME** (0/0/0/267): nothing labelled at all.
- **UHF TV 499–531** (0/1/0/94): ATSC verified on one wide track. It never reaches decoding (signal quality too low); everything else is gray.
- **5 GHz ch36** (1/0/0/227): the Wi‑Fi OFDM channel is confirmed and AWDL is confirmed alongside it. HE/VHT/HT are candidates only; 227 short bursts are unlabelled.
- **850 UL narrow** (0/2/110/372): NR uplink verified on 2 tracks, the rest candidate or gray. Nothing is confirmed.
- **2.4 GHz narrow** (11/9/1/360): Bluetooth Classic and BLE confirmed, but 360 bursts stay gray. Bluetooth Classic is confirmed only "in band" on 19 of them.
- **2.4 GHz 100 MSps** (48/29/44 incl. 6 ties/148): Bluetooth and Wi‑Fi DSSS/OFDM confirmed. 6 ties between Bluetooth Classic and BLE stay open, and Zigbee remains a candidate.

**B. Sweep looks (compare with `lut_spectrograms_real.jpg`)**
- **FM** (3/8/0/9): 3 stations confirmed stereo, 8 verified. HD Radio confirmed on 1 and verified on 2; 9 fragments gray.
- **Wi‑Fi ch1** (8/6/9/36): Wi‑Fi DSSS/OFDM and Bluetooth confirmed. Wide confirmed boxes saturate the lanes; Bluetooth Classic and Zigbee candidates remain.
- **Cell 700** (2/1/0/0): 2 LTE cells confirmed, 1 verified. LTE‑M confirmed on 2 cells.
- **LMR UHF 450** (2/0/0/7): DMR and a P25 control channel confirmed. The wide carriers at the band edges are unlabelled.
- **Paging 929** (2/0/5/0): FLEX confirmed twice; the 5 spur-comb tracks are candidates.
- **Cell 850 UL** (0/17/38/8): NR uplink verified on 17 tracks; nothing is confirmed.

**C. Looks where wave 2 confirms new waveforms**
- **ATSC 565–585** (1/0/0/1): the 581 MHz station confirmed.
- **NR 2.5 GHz** (1/0/0/0): the whole 100 MHz box confirmed as NR through its SS/PBCH blocks.
- **Wi‑Fi 5 GHz UNII‑2e, OTA 200 MSps** (2/0/2/64): HE confirmed at 5500 MHz and OFDM at 5560 MHz, with VHT confirmed alongside. 64 bursts are gray.
- **2.4 GHz 100 MSps:** same as in set A.
- **LMR 800, split** (parent tracks 0/0/16/15; sub-channels 13/0/23/20): 11 P25 channels, the P25 control channel and 1 DMR channel are confirmed, but only as split sub-channels. The parent boxes stay candidates.
- **NOAA, X410 VHF split, 155–170 MHz** (tracks 0/1/0/5, where the verified one is ATSC at the panel edge; sub-channels 0/0/18/2): NOAA weather radio reaches candidate on 5 sub-channels at 162.4/162.5 MHz but never verifies in the pipeline.

**D. Live ledger, 3 loops with splitting (entries)**
- **FM sweep** (8/12/1/11; 20 settled, 12 parked): HD Radio is stacked under its stations as coexisting entries (3 confirmed, 2 verified). Of 281 boxes shown, 208 are explained by a settled entry, 73 by a parked one, 0 new. Loop 3 is 100 % explained on arrival.
- **700 MHz DL** (4/2/0/58): LTE‑M is stacked on each LTE cell. 58 parked fragments, mostly over the 5 MHz carrier, make a 17-row stack. Of 172 boxes, 50 are explained by a settled entry, 118 by a parked one, 4 new.
- **2.4 GHz 100 MSps** (88/6/19/100): 1794 of 1969 boxes are explained by a settled entry and 4 are new. Loop 3 is 95 % explained on arrival.
- **Channel 6 zoom, 2425–2449 MHz** (24/1/10/37): the stack at 2437 MHz holds Wi‑Fi DSSS, Wi‑Fi OFDM, coexisting AWDL and Wi‑Fi Direct, plus Bluetooth Classic/BLE.

**What I could not draw**
- **LMR 800 live:** `tools/evaluate_live_replay.py` fails twice, the same way each time, after loop 0 with `RuntimeError: dictionary changed size during iteration` at `nacw/pipeline/scheduler.py:516`. `_backlog_items` calls `_drop_child` while looping over the ledger entries (that is, when a child hits its parent's work cap), and `_drop_child` deletes an entry. I did not patch it; this is the one item still open.
- **Wide confirmed boxes fill the lanes:** Wi‑Fi ch36, Wi‑Fi ch1 and the dense 2.4 GHz panels show nearly solid vermilion lanes. That is accurate (a confirmed track does cover that span) but it hides narrower tracks underneath.
