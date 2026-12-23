"""Which always-on emitters a recording holds, found without the detector: the provenance of the wideband truth table
(docs/wideband_truth.yaml), and the ceiling of every look (what the stages reach when somebody hands them the band).

    python -m tools.survey_emitters --out survey.json [--select <look id substr> ...] [--min-rate 0] [--wait-gpu 600]

Every waveform here is the repository's own verifier and demodulator with its own thresholds, given the band directly
instead of through a detector box and stage 1:

  * fixed channels: FM stations (87.9 + 0.2 n MHz) and the HD Radio on them, ATSC channels, NOAA weather radio, P25 on the
    12.5 kHz raster of 851-869 MHz, FLEX on that of 929-932 MHz, Mode S, UAT, the NB-IoT anchor above each LTE carrier;
  * LTE: the PSS / SSS verifier on every 100 kHz raster point of the US downlink bands inside the look, each verified
    centre (the best of its 500 kHz neighbourhood) handed to the MIB demodulator;
  * NR: the SSB verifier on 12 MHz windows every 4 MHz over the downlink and TDD bands, then the PBCH demodulator.

So an emitter listed here at a level `nacw classify` does not reach on the same look was lost by the detector's boxes,
by stage 1, or by how the pipeline uses a box; one missing here is not in the recording at a strength the stages need.
Kept: waveform, centre, level, bound, integrity bits, and for a cell its physical cell id and resource blocks. No call
sign, network or device identity is written.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from nacw.core import registry, stage_engine
from nacw.core.capture import CaptureIQ
from nacw.core.types import Emission, StageRow
from nacw.pipeline.confidence import ladder
from tools.wideband_looks import discover, wait_gpu

# US downlink bands (MHz) that may hold LTE, and the bands that may hold an NR SSB (TDD bands included)
LTE_BANDS = [(617, 652), (717, 768), (869, 894), (1930, 1995), (2110, 2200), (2350, 2360), (2496, 2690)]
NR_BANDS = LTE_BANDS + [(3550, 3980)]          # not 3450-3550 MHz: record pulses_3450 names no waveforms


def _inside(bands, lo, hi):
    return [(max(a * 1e6, lo), min(b * 1e6, hi)) for a, b in bands if min(b * 1e6, hi) - max(a * 1e6, lo) > 1.4e6]


def lte_carriers(cap: CaptureIQ, lo: float, hi: float, block: int = 48) -> list[dict]:
    ver, dem = registry.verifier("lte_downlink"), registry.demodulator("lte_downlink")
    from nacw.core.lte.rows import groups
    hits = []
    for a, b in _inside(LTE_BANDS, lo, hi):
        grid = np.arange(np.ceil((a + 0.6e6) / 1e5), np.floor((b - 0.6e6) / 1e5) + 1) * 1e5
        for i in range(0, len(grid), block):
            fcs = grid[i: i + block]
            cut = cap.channelizer().extract_many([(f, ver.bandwidth_hz, ver.oversample, 0.0, 0.105) for f in fcs])
            for g in groups([(len(y), fs) for y, fs, _ in cut]):
                fs = cut[g[0]][1]
                with stage_engine.stage_scope():
                    rs = ver.run_rows([cut[j][0] for j in g], fs, [StageRow(None, float(fcs[j]), 0.0, len(cut[j][0])) for j in g])
                hits += [(float(fcs[j]), r) for j, r in zip(g, rs) if r.verified]
    out = []
    for f, r in sorted(hits, key=lambda x: x[1].log10_pfa):
        if any(abs(f - c["fc_hz"]) < 5e5 for c in out):
            continue
        em = Emission(source=cap, f_lo=f - 0.54e6, f_hi=f + 0.54e6, t0=0.0, t1=min(1.0, cap.duration))
        with stage_engine.stage_scope():
            iq, fs, ts = em.extract_cached(f, ver.bandwidth_hz, ver.oversample)
            v = ver.verify_iq(iq, fs, f)
            v.handoff.update(fc_hz=f, fs_hz=fs)
            d = dem.demod(em, v) if v.verified else None
        lv, _, _ = ladder(0.0, v, d)
        out.append({"waveform": "lte_downlink", "fc_hz": f, "pci": v.measurements.get("pci"), "level": lv.name.lower(),
                    "log10_pfa": round(float(r.log10_pfa), 1), "rb": (d.fields.get("dl_bandwidth_rb") if d is not None and d.ok else None),
                    "bits": round(d.integrity_bits, 1) if d is not None else 0.0})
    return sorted(out, key=lambda c: c["fc_hz"])


def nr_carriers(cap: CaptureIQ, lo: float, hi: float) -> list[dict]:
    ver, dem = registry.verifier("nr_fr1_dl"), registry.demodulator("nr_fr1_dl")
    out: list[dict] = []
    for a, b in _inside(NR_BANDS, lo, hi):
        for f0 in np.arange(a, max(b - 6e6, a + 1), 4e6):
            em = Emission(source=cap, f_lo=f0, f_hi=min(f0 + 12e6, hi), t0=0.0, t1=min(1.0, cap.duration))
            with stage_engine.stage_scope():
                v = ver.verify(em)
                d = dem.demod(em, v) if v.verified else None
            if not v.verified:
                continue
            lv, _, _ = ladder(0.0, v, d)
            c = {"waveform": "nr_fr1_dl", "fc_hz": v.measurements["ssb_centre_hz"], "pci": v.measurements["pci"], "level": lv.name.lower(),
                 "log10_pfa": round(float(v.log10_pfa), 1), "scs_hz": v.measurements["scs_hz"], "bits": round(d.integrity_bits, 1) if d is not None else 0.0}
            old = next((x for x in out if abs(x["fc_hz"] - c["fc_hz"]) < 5e5 and x["pci"] == c["pci"]), None)
            if old is None:
                out.append(c)
            elif c["bits"] > old["bits"]:
                old.update(c)
    return sorted(out, key=lambda c: c["fc_hz"])


def grid(lo_mhz: float, step_mhz: float, n: int) -> list[float]:
    return [round((lo_mhz + step_mhz * k) * 1e6, 1) for k in range(n)]


# waveform -> (channel centres, the box width handed over)
CHANNELS = {"fm_broadcast": (grid(87.9, 0.2, 101), 200e3), "hd_radio_fm": (grid(87.9, 0.2, 101), 400e3),
            "atsc_tv": (grid(57, 6, 3) + grid(79, 6, 2) + grid(177, 6, 7) + grid(473, 6, 23), 5.6e6),
            "noaa_weather_radio": (grid(162.4, 0.025, 7), 16e3), "p25_phase1": (grid(851.0125, 0.0125, 1439), 12.5e3),
            "flex": (grid(929.0125, 0.0125, 239), 15e3), "mode_s_adsb_1090": ([1090e6], 2.6e6), "uat_978": ([978e6], 1.3e6)}


def fixed_channels(cap: CaptureIQ, lo: float, hi: float, only=None) -> list[dict]:
    """Every CHANNELS waveform on every one of its channels inside [lo, hi]. HD Radio is tried only where the analog
    station verified."""
    out, fm = [], set()
    for w, (centres, bw) in CHANNELS.items():
        if only and w not in only:
            continue
        ver, dem = registry.verifier(w), registry.demodulator(w)
        fcs = [f for f in centres if f - 0.5 * bw >= lo and f + 0.5 * bw <= hi and (w != "hd_radio_fm" or f in fm)]
        for i in range(0, len(fcs), 64):
            ems = [Emission(source=cap, f_lo=f - 0.5 * bw, f_hi=f + 0.5 * bw, t0=0.0, t1=None) for f in fcs[i: i + 64]]
            with stage_engine.stage_scope():
                for f, em, v in zip(fcs[i: i + 64], ems, ver.verify_many(ems)):
                    if not v.verified:
                        continue
                    d = dem.demod(em, v)
                    lv, _, _ = ladder(0.0, v, d)
                    if w == "fm_broadcast":
                        fm.add(f)
                    out.append({"waveform": w, "fc_hz": f, "level": lv.name.lower(), "log10_pfa": round(float(v.log10_pfa), 1),
                                "bits": round(d.integrity_bits, 1)})
    return out


def nbiot_anchors(cap: CaptureIQ, lte: list[dict]) -> list[dict]:
    ver, dem = registry.verifier("nbiot"), registry.demodulator("nbiot")
    out = []
    for c in lte:
        if c["waveform"] != "lte_downlink":
            continue
        em = Emission(source=cap, f_lo=c["fc_hz"] - 5.0e6, f_hi=c["fc_hz"] + 5.0e6, t0=0.0, t1=min(1.0, cap.duration))
        with stage_engine.stage_scope():
            v = ver.verify(em)
            d = dem.demod(em, v) if v.verified else None
        if v.verified:
            lv, _, _ = ladder(0.0, v, d)
            f = float((v.events[0].f_lo + v.events[0].f_hi) / 2) if v.events else float(v.handoff.get("fc_hz", c["fc_hz"]))
            out.append({"waveform": "nbiot", "fc_hz": round(f, 1), "level": lv.name.lower(), "log10_pfa": round(float(v.log10_pfa), 1),
                        "bits": round(d.integrity_bits, 1)})
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--select", nargs="*", default=None)
    ap.add_argument("--min-rate", type=float, default=0.0)
    ap.add_argument("--max-rate", type=float, default=float("inf"))
    ap.add_argument("--only", nargs="*", default=None, help="only these fixed-channel waveforms")
    ap.add_argument("--nr-only", action="store_true")
    ap.add_argument("--backend", default="cupy", choices=("cupy", "numpy"))
    ap.add_argument("--wait-gpu", type=float, default=0.0)
    a = ap.parse_args(argv)
    res = {}
    for x in discover(None, a.min_rate, a.max_rate):
        lo, hi = x.span
        # the outer 1 % of the band is the radio's roll-off (X410: 400 MHz of 491.52)
        use = 400e6 if abs(x.rate - 491.52e6) < 1 else 0.98 * x.rate
        lo, hi = x.fc - 0.5 * use, x.fc + 0.5 * use
        if a.select and not any(s in x.id for s in a.select):
            continue
        if a.wait_gpu:
            wait_gpu(a.wait_gpu)
        dtype = json.loads(next(Path(x.data_root).glob("*.sigmf-meta")).read_text())["global"]["core:datatype"]
        cap = CaptureIQ(Path(x.data_root) / f"{x.stem}.sigmf-data", dtype, x.rate, x.fc, backend=a.backend)
        with stage_engine.engine("device" if a.backend == "cupy" else "host"):
            cells = [] if a.only else (lte_carriers(cap, lo, hi) if not a.nr_only else []) + nr_carriers(cap, lo, hi)
            res[x.id] = cells if a.nr_only else fixed_channels(cap, lo, hi, a.only) + cells + nbiot_anchors(cap, cells)
        cap.free()
        print(x.id, flush=True)
        for c in res[x.id]:
            print(f"   {c['waveform']:13s} {c['fc_hz'] / 1e6:10.3f} MHz PCI {c.get('pci')} {c['level']} Pfa {c['log10_pfa']} {c.get('rb') or c.get('scs_hz')} {c['bits']} bits", flush=True)
        Path(a.out).write_text(json.dumps(res, indent=1, default=float))
    return 0


if __name__ == "__main__":
    sys.exit(main())
