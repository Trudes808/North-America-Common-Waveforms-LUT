#!/bin/bash
# Every run of the truth run, in the order of its value, then the scores and the comparison with the pinned table. What the work folder holds already is skipped, so it can be started again at any time.
#   PY=<python of the environment> bash tools/truth_run_all.sh <work folder> [--cpu] [--mode default]
#   --mode default (or --thorough)                      `nacw classify` as it is, every possibility; without it --quick, what the pinned floors were measured with. Only the parts that run file mode differ:
#                                                       `direct` and `drone` ask the verifiers and are done once
#   PARTS="quick scene drone direct sens detector"      what to run; default: all of them, without the detector's when --cpu is given (the detector needs the device)
#   NACW_TRUTH_DATA                                     the folder of the data sets (default /srv/shared/Datasets)
# One job at a time; on the device every run waits for the GPU. Hours: docs/dev/reports/2026-12-28_truth_run_on_integration.md. Exit 1 when a share fell below its floor or a false name appeared.
W=$1; shift
PY=${PY:-python}; mkdir -p "$W/direct"; W=$(cd "$W" && pwd); D=${NACW_TRUTH_DATA:-/srv/shared/Datasets}; HERE=$(cd "$(dirname "$0")/.." && pwd)
case " $* " in *" --cpu "*) CPU=1;; *) CPU=;; esac
PARTS=${PARTS:-quick scene drone direct sens${CPU:+ }$([ -n "$CPU" ] || echo " detector")}
has() { case " $PARTS " in *" $1 "*) return 0;; esac; return 1; }
r() { "$PY" -W ignore -m tools.truth_run run "$@" --work "$W"; }
d() { o=$1; shift; [ -s "$W/direct/$o.done" ] && return; NACW_BACKEND=numpy CUDA_VISIBLE_DEVICES= "$PY" -W ignore -m tools.truth_run direct "$@" --out "$W/direct/$o.csv" > "$W/direct/$o.log" 2>&1 && date > "$W/direct/$o.done"; }
export NACW_TRUTH_WISIG="$W/wisig"
if [ ! -f "$W/wisig/index.json" ] && [ -d "$D/WiSig" ]; then mkdir -p "$W/wisig"; (cd "$W/wisig" && "$PY" -I "$HERE/tools/truth_wisig.py" "$D/WiSig" "$W/wisig" --files 3 --packets 40 > convert.log); fi
if has quick; then
  r oracle "$@"; r oracle --fc 2452e6 "$@"; r genesys "$@"; r tprime_clock "$@"; r loraiq --fc 914.9e6 "$@"; r loraiq --fc 915e6 "$@"; r loraiq "$@"; r wisig "$@"
  for fc in 2440e6 915e6 5800e6 2600e6; do r rfchallenge --fc $fc "$@"; done
  r x410 "$@"; r powder --fc 2452e6 "$@"; r powder "$@"
fi
if has scene; then
  for fc in 2593e6 2155e6 2000e6; do r scene_lte --fc $fc "$@"; done
  for s in p24 p14; do for fc in 5250e6 2440e6 2593e6 2000e6; do r scene --fc $fc --select $s "$@"; done; done
  r scene --fc 2593e6 --select p04 "$@"
fi
if has drone; then for c in CLEAN WIFI BLUE BOTH; do d drone_$c drone --select $c; done; fi
if has direct; then
  d wisig wisig; d tprime_clock tprime_clock; d powder powder; d oracle oracle; d loraiq loraiq; d x410 x410 --select NBIoT 5GNR; d scene_lte scene_lte; d scene scene --classes 802_11ax Bluetooth 5G_Downlink
  F="scene --select p54 p34 p14 --min-dur 0.0009"
  d foreign_narrow $F --at 2441e6 --ids bluetooth_classic bluetooth_le bluetooth_le_data bluetooth_le_ext_adv ieee802154_oqpsk nordic_esb_2g4_gfsk wifi_80211b_dsss lora_us915 fm_broadcast itron_ert dmr dji_ocusync_uplink dji_lightbridge_uplink --classes BPSK QPSK 16QAM OFDM
  d foreign_wifi $F --at 5180e6 --ids wifi_ofdm_80211ag wifi_he_80211ax wifi_vht_80211ac wifi_eht_80211be wifi_ht_80211n lte_laa_b46 --classes BPSK QPSK 16QAM OFDM 5G_Downlink
  d foreign_cell $F --at 2145e6 --ids lte_downlink nr_fr1_dl nr_ul lte_ul nbiot atsc_tv atsc3_tv --classes BPSK QPSK 16QAM OFDM 802_11ax Broadband_FM
  d foreign_drone $F --at 2452e6 --ids dji_ocusync_link dji_droneid_ocusync dji_lightbridge_link wifi_ofdm_5mhz analog_video_fpv microwave_oven --classes BPSK QPSK 16QAM OFDM 5G_Downlink Broadband_FM
fi
if has detector; then
  for c in CLEAN WIFI BLUE BOTH; do r drone --boxes detector --select $c "$@"; done
  r x410 --boxes detector "$@"; r tprime_clock --boxes detector "$@"; r scene_lte --boxes detector --fc 2593e6 "$@"
  for s in p24 p14 p44 p04; do for fc in 5250e6 2440e6 2593e6 2000e6; do r scene --boxes detector --fc $fc --select $s "$@"; done; done
fi
if has sens; then for s in p04 p44 p34 p09 m06 p54 m16; do for fc in 5250e6 2440e6 2593e6 2000e6; do r scene --fc $fc --select $s "$@"; done; done; fi
"$PY" -W ignore -m tools.truth_run score --work "$W" --out "$W/score" && "$PY" -W ignore -m tools.truth_run tables --out "$W/score" && "$PY" -W ignore -m tools.truth_score compare --out "$W/score" --direct "$W/direct"
