#!/bin/bash
# Every run of the truth run (phase 22T), in the order of its value; what the work folder holds already is skipped, so it can be started again at any time.
#   PY=<python of the environment> bash tools/truth_run_all.sh <work folder> [--cpu]
# On the device about 5 min per composed scene with true boxes and 7 to 14 min with the detector's; on NumPy about an hour each. One job at a time: every run waits for the GPU.
W=$1; shift
PY=${PY:-python}
r() { "$PY" -W ignore -m tools.truth_run run "$@" --work "$W"; }
for fc in 2000e6 2155e6 2593e6; do r scene_lte --fc $fc "$@"; done
for s in p24 p14 p04 p44 p34 m06 p09 p54 m16; do for fc in 5250e6 2593e6 2440e6 2000e6; do r scene --fc $fc --select $s "$@"; done; done
r x410 "$@"
r x410 --boxes detector "$@"
r tprime_clock "$@"
r tprime_clock --boxes detector "$@"
r tprime "$@"
r loraiq --fc 915e6 "$@"
r loraiq "$@"
r powder "$@"
r oracle "$@"
r genesys "$@"
r scene_lte --boxes detector --fc 2593e6 "$@"
for s in p24 p14 p44 p04; do for fc in 5250e6 2000e6 2440e6 2593e6; do r scene --boxes detector --fc $fc --select $s "$@"; done; done
