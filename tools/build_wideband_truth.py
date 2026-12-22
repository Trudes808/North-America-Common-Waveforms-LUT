"""Write tests/data/wideband_truth.csv and wideband_ceiling.csv from the emitter surveys (tools/survey_emitters.py).

    python -m tools.build_wideband_truth --survey survey_wide.json survey_narrow.json

An always-on emitter enters the table when the waveform's own stages found it with the band handed to them (no detector, no
stage 1): in at least two recordings, or in one with a bound of 1e-12 or better (stricter than the 1e-4 of the verifier,
because the survey tries every channel of a band). Hits on neighbouring raster points are one emitter at their mean. Two
exclusions, each a neighbour's signal and not an emitter: an FM channel within 400 kHz of a station (47 CFR 73.207 keeps
stations of one market 800 kHz apart: the pilot found there is the station's own, carried in its skirts) unless named in
FM_KEEP; and an LTE centre within 4 MHz of a cell whose bound is more than 40 decades better.

DIRECT adds four narrow channels that package 8F5/6 found by its own direct cuts, independently of this survey.
A trunked or paging channel (duty `traffic`) is on the air when the system uses it: it is expected in a look only where
the survey found it in that look. Bursty services come from the public allocation and from what the pinned narrow looks confirm (SERVICES).
`reference`: the best level reached on any look, narrow ones included; `reference_look`: where.
The file names no network and no device: frequencies, widths and physical cell ids only.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

from tools.wideband_scorecard import CEILING, RANK, SITES, TRUTH

WIDTH = {"fm_broadcast": 200e3, "hd_radio_fm": 400e3, "atsc_tv": 6e6, "noaa_weather_radio": 16e3, "p25_phase1": 12.5e3, "flex": 16e3,
         "mode_s_adsb_1090": 2.6e6, "uat_978": 1.3e6, "nbiot": 180e3, "nr_fr1_dl": 3.6e6}
JOIN = {"p25_phase1": 13e3, "flex": 13e3, "noaa_weather_radio": 26e3, "nbiot": 50e3, "nr_fr1_dl": 100e3}
FM_KEEP = {96.3e6: "its own peak in the spectrum of three recordings, 5 dB under 96.7"}
TRAFFIC = {"p25_phase1", "flex", "dmr"}            # channels of a trunked or paging system: on the air when it uses them
WIFI = ("wifi_ofdm_80211ag|wifi_ht_80211n|wifi_vht_80211ac|wifi_he_80211ax|wifi_eht_80211be|wifi_80211b_dsss|wifi_direct_nan|"
        "wifi_awdl_apple")
BT = "bluetooth_le|bluetooth_le_data|bluetooth_classic|ble_beacons_trackers"
SERVICES = [  # waveforms, band (MHz), sites, reference, basis
    (WIFI, 2401, 2473, "n320;x410", "confirmed", "pinned OTA ism2g4_2387-2487 and 2419-2431"),
    (BT, 2401, 2481, "n320;x410", "confirmed", "pinned OTA ism2g4_2387-2487 and 2419-2431"),
    (WIFI, 5170, 5250, "n320;x410", "confirmed", "pinned OTA wifi5g_5170-5190 (channel 36)"),
    (WIFI, 5490, 5590, "n320;x410", "confirmed", "sweep wifi_5g_unii2e, phase 6B report"),
    (WIFI, 5735, 5815, "n320;x410", "confirmed", "OTA wifi5g_5744-5806"),
    ("lte_ul|nr_ul", 824, 849, "n320;x410", "verified", "pinned OTA cell850_uplink_825-835 (stage 3 has no check without the grant)"),
    ("lte_ul|nr_ul", 699, 716, "n320;x410", "verified", "wave 2B report: 700 MHz uplink"),
    ("ism900_fhss_beacon_a|lora_us915", 902.5, 927.5, "n320;x410", "confirmed", "pinned OTA ism900_900-930"),
    ("flex|pocsag", 929, 932, "n320;x410", "confirmed", "sweep paging_929")]


DIRECT = {  # channels the narrowband package (8F5/6, 2026-12-22) confirmed by cutting them directly: (waveform, Hz): looks (level)
    ("dmr", 859.8875e6): {"sweep/n320_cell_850_dl_856.5-906.5MHz_c881p5M_r50M_g55_ch1": "confirmed",
                          "sweep/n320_cell_850_ul_wide_ul_dl_814.28-875.72MHz_c845M_r61p44M_g50_ch1": "confirmed"},
    ("dmr", 463.9125e6): {"x410/x410_atsc_tv_uhf_354.24-845.76MHz_c600M_r491p52M_g40_ch0": "confirmed"},
    ("p25_phase1", 464.55e6): {"x410/x410_atsc_tv_uhf_354.24-845.76MHz_c600M_r491p52M_g40_ch0": "confirmed"},
    ("flex", 929.6625e6): {"x410/x410_cell_700_dl_654.24-1145.76MHz_c900M_r491p52M_g40_ch0": "verified"}}


def pick(cells: list[dict], waveform: str) -> list[dict]:
    """One hit per emitter of one look: neighbours joined (mean centre of the run of raster hits, the best level)."""
    xs = sorted((c for c in cells if c["waveform"] == waveform), key=lambda c: c["fc_hz"])
    runs: list[list[dict]] = []
    for c in xs:
        p = runs[-1][-1] if runs else None
        # two P25 channels 25 kHz apart overlap in the survey (the receiver pulls in 12.5 kHz): one channel's hits decode alike
        alike = waveform != "p25_phase1" or p is None or abs(p["bits"] - c["bits"]) <= 0.02 * max(p["bits"], c["bits"])
        if p is not None and waveform in JOIN and c["fc_hz"] - p["fc_hz"] <= JOIN[waveform] and alike:
            runs[-1].append(c)
        else:
            runs.append([c])
    out = []
    for r in runs:
        b = max(r, key=lambda c: (RANK[c["level"]], c["bits"], -c["log10_pfa"]))
        out.append({**b, "fc_hz": sum(c["fc_hz"] for c in r) / len(r) if len(r) > 1 else b["fc_hz"]})
    return out


def width_of(c: dict) -> float:
    return 0.18e6 * int(c["rb"]) if c.get("rb") else 4.5e6 if c["waveform"] == "lte_downlink" else \
        240 * float(c["scs_hz"]) if c.get("scs_hz") else WIDTH[c["waveform"]]


def build(survey: dict) -> tuple[list[dict], list[dict]]:
    groups: list[dict] = []
    for look, cells in survey.items():
        if look.startswith("sweep_b/") and look.replace("sweep_b/", "sweep/") in survey:
            continue                                       # the same recording
        for w in sorted({c["waveform"] for c in cells}):
            for c in pick(cells, w):
                tol = 0.5 * JOIN.get(w, 100e3) + 1e3
                g = next((g for g in groups if g["waveform"] == w and abs(g["fc_hz"] - c["fc_hz"]) <= tol), None)
                if g is None:
                    groups.append(g := {"waveform": w, "fc_hz": c["fc_hz"], "hits": []})
                g["hits"].append((look, c))
    truth = []
    best = lambda g: min(c["log10_pfa"] for _, c in g["hits"])  # noqa: E731
    for g in groups:
        w, f = g["waveform"], g["fc_hz"]
        if len(g["hits"]) < 2 and best(g) > (-8 if w in TRAFFIC else -12):
            continue
        same = [o for o in groups if o["waveform"] == w and o is not g]
        if w == "fm_broadcast" and round(f) not in FM_KEEP and any(
                abs(o["fc_hz"] - f) <= 401e3 and (len(o["hits"]), -best(o)) > (len(g["hits"]), -best(g)) for o in same):
            continue
        if w == "lte_downlink" and any(abs(o["fc_hz"] - f) < 4e6 and best(o) < best(g) - 40 for o in same):
            continue
        ref = max(g["hits"], key=lambda h: (RANK[h[1]["level"]], h[1]["bits"], -h[1]["log10_pfa"]))
        truth.append({"waveform": w, "fc_hz": round(f, 1), "width_hz": max(width_of(c) for _, c in g["hits"]), "duty": "traffic" if w in TRAFFIC else "always",
                      "sites": ";".join(sorted({SITES[h[0].split("/")[0]] for h in g["hits"]})), "reference": ref[1]["level"],
                      "reference_look": ref[0], "found_in": len(g["hits"]),
                      "pci": ";".join(sorted({str(c["pci"]) for _, c in g["hits"] if c.get("pci") is not None})),
                      "basis": "survey: own stages on the band" + (f"; {FM_KEEP[round(f)]}" if w == "fm_broadcast" and round(f) in FM_KEEP else "")})
    for (w, f), looks in DIRECT.items():
        truth.append({"waveform": w, "fc_hz": f, "width_hz": 12.5e3 if w != "flex" else 16e3, "duty": "traffic",
                      "sites": ";".join(sorted({SITES[k.split("/")[0]] for k in looks})), "reference": max(looks.values(), key=RANK.get),
                      "reference_look": next(iter(looks)), "found_in": len(looks), "pci": "", "basis": "phase 8F5/6 report: cut directly"})
    for ws, lo, hi, sites, ref, basis in SERVICES:
        truth.append({"waveform": ws, "fc_hz": 0.5e6 * (lo + hi), "width_hz": 1e6 * (hi - lo), "duty": "bursty", "sites": sites, "reference": ref,
                      "reference_look": "", "found_in": "", "pci": "", "basis": basis})
    truth.sort(key=lambda e: (e["duty"], e["waveform"], e["fc_hz"]))
    ceiling = []
    for look, cells in survey.items():
        for e in (e for e in truth if e["duty"] != "bursty"):
            hits = [c for c in pick(cells, e["waveform"]) if abs(c["fc_hz"] - e["fc_hz"]) <= 0.5 * JOIN.get(e["waveform"], 100e3) + 1e3]
            if hits:
                b = max(hits, key=lambda c: (RANK[c["level"]], c["bits"]))
                for lk in {look, look.replace("sweep/", "sweep_b/") if look.startswith("sweep/") else look}:
                    ceiling.append({"look": lk, "waveform": e["waveform"], "fc_hz": e["fc_hz"], "level": b["level"], "log10_pfa": b["log10_pfa"],
                                    "bits": b["bits"]})
    for (w, f), looks in DIRECT.items():
        for look, lv in looks.items():
            for lk in {look, look.replace("sweep/", "sweep_b/") if "cell_850_dl" in look else look}:
                ceiling.append({"look": lk, "waveform": w, "fc_hz": f, "level": lv, "log10_pfa": "", "bits": ""})
    return truth, sorted(ceiling, key=lambda c: (c["look"], c["waveform"], c["fc_hz"]))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--survey", nargs="+", required=True)
    a = ap.parse_args(argv)
    survey: dict = {}
    for p in a.survey:
        survey.update(json.loads(Path(p).read_text()))
    truth, ceiling = build(survey)
    for path, rows in ((TRUTH, truth), (CEILING, ceiling)):
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
        print(len(rows), "rows ->", path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
