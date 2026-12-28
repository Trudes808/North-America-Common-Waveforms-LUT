"""Civil GPS / SBAS satellites under one recording: cuts 2.7 MHz about 1575.42 MHz, runs both stages of gps_l1_ca on it, prints satellites, Doppler, C/N0 and counts of words.

    python tools/gps_l1_look.py <recording>.sigmf-meta [...]

Nothing else of the recording is analysed, nothing is written, and no navigation word or field is printed (none is returned)."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from nacw.core.capture import CaptureIQ
from nacw.core.library import load_library
from nacw.pipeline.emitters import BURIED, _buried


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("meta", nargs="+", type=Path)
    lib = load_library()
    for p in ap.parse_args().meta:
        m = json.loads(p.read_text())
        rate, fc = float(m["global"]["core:sample_rate"]), float(m["captures"][0]["core:frequency"])
        src = CaptureIQ(p.with_name(p.name.replace(".sigmf-meta", ".sigmf-data")), m["global"]["core:datatype"], rate, fc)
        t = time.time()
        got = _buried(src, lib)
        print(f"{rate / 1e6:g} MSps at {fc / 1e6:g} MHz, {src.n_total / rate:.3f} s: " + ("; ".join(f"{e.level.name.lower()}, {e.v.evidence}; {dict(e.v.measurements)}; {e.d.evidence}" for e in got)
              or f"nothing found at {BURIED['gps_l1_ca'][0] / 1e6:g} MHz") + f"  ({time.time() - t:.1f} s)", flush=True)


if __name__ == "__main__":
    main()
