"""SNR at which the links of small unmanned aircraft are verified and confirmed, on their test transmitters behind the pipeline's own channelizer (wave 3J).

    python -m tools.uas_sensitivity [--ids ...] [--rates 50 100 491.52] [--trials 20] [--out FILE]

A trial is one case of the waveform's transmitter (its duration, its random offsets) put into white noise over the whole input at a fifth of the rate off the middle, and handed to the two stages as a source of that rate.
SNR: the power of the signal while it is on over the noise in the transmitter's reference bandwidth (`bw_hz`). The level is lowered in steps of 1 dB from where nearly all trials pass to where fewer than half do;
the figure is the lowest level from which at least 90 % pass at it and at every level tried above.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time

import numpy as np

from nacw.core import registry
from nacw.core.backend import default_xp, to_host
from nacw.core.capture import SnippetSource
from nacw.core.dsp._util import fft_of
from nacw.core.stage_engine import engine, stage_scope
from nacw.core.types import Emission, Level
from nacw.pipeline.confidence import ladder
from nacw.synth.waveforms._base import on_power

IDS = ("dji_ocusync_link", "dji_ocusync_uplink", "dji_droneid_ocusync", "dji_lightbridge_link", "dji_lightbridge_uplink", "wifi_ofdm_5mhz", "drone_wifi_link", "remote_id_astm_f3411", "remote_id_wifi",
       "wfb_broadcast_video", "expresslrs_2g4", "expresslrs_900", "analog_video_fpv")


def trial(wid: str, rate: float, snr: float, seed: int, xp) -> Level:
    sy = registry.synth(wid)
    rng = np.random.default_rng([seed, int(rate / 1e4)])
    c = sy.case(rng, 200.0)                                               # no noise yet
    x = xp.asarray(c.iq)
    n = int(round(len(x) * rate / c.fs))
    F = fft_of(x)
    X = F.fft(x)
    m = min(len(x), n) // 2
    Y = xp.zeros(n, dtype=xp.complex64)
    k0 = int(round(0.2 * n))
    Y[(k0 + xp.arange(m)) % n] = X[:m]
    Y[(k0 - m + xp.arange(m)) % n] = X[len(x) - m:]
    y = F.ifft(Y) * (n / len(x))
    p = on_power(c.iq * (np.abs(c.iq) > 1e-3 * np.abs(c.iq).max()))
    r = xp.random.RandomState(seed + 7)
    s = math.sqrt(p / 10 ** (snr / 10) * rate / c.bw_hz / 2)
    y = y + (s * r.standard_normal(n) + 1j * s * r.standard_normal(n)).astype(xp.complex64)
    src = SnippetSource(to_host(y), rate, c.fc_hz - k0 / n * rate)
    em = Emission(source=src, f_lo=c.fc_hz - 0.5 * c.bw_hz, f_hi=c.fc_hz + 0.5 * c.bw_hz)
    v = registry.verifier(wid).verify(em)
    d = registry.demodulator(wid).demod(em, v) if v.verified else None
    return ladder(0.5, v, d)[0]


def curve(wid: str, rate: float, trials: int, start: float, xp) -> dict:
    got, snr = {}, start
    confirms = registry.synth(wid).confirm_expected
    while snr > -30:
        lv = [trial(wid, rate, snr, 1000 + k, xp) for k in range(trials)]
        got[snr] = (sum(x >= Level.VERIFIED for x in lv), sum(x >= Level.CONFIRMED for x in lv))
        if got[snr][0] < 0.5 * trials:
            break
        snr -= 1

    def at(i):
        best = None
        for s in sorted(got, reverse=True):
            if got[s][i] < 0.9 * trials:
                break
            best = s
        return best
    return {"id": wid, "rate": rate, "trials": trials, "verified_90": at(0), "confirmed_90": at(1) if confirms else None, "curve": {str(k): v for k, v in got.items()}}


START = {"dji_ocusync_link": -4, "dji_ocusync_uplink": 6, "dji_droneid_ocusync": 4, "dji_lightbridge_link": -2, "dji_lightbridge_uplink": 8, "wifi_ofdm_5mhz": 10, "drone_wifi_link": 10, "remote_id_astm_f3411": 16,
         "remote_id_wifi": 10, "wfb_broadcast_video": 18, "expresslrs_2g4": 2, "expresslrs_900": 2, "analog_video_fpv": 10}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ids", nargs="+", default=list(IDS))
    ap.add_argument("--rates", nargs="+", type=float, default=[50.0, 100.0, 491.52])
    ap.add_argument("--trials", type=int, default=20)
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    xp = default_xp()
    with engine("host" if xp is np else "device"), stage_scope():
        for w in a.ids:
            for r in a.rates:
                t0 = time.time()
                c = curve(w, r * 1e6, a.trials, START[w], xp)
                c["seconds"] = round(time.time() - t0, 1)
                print(json.dumps(c), flush=True)
                if a.out:
                    with open(a.out, "a") as f:
                        f.write(json.dumps(c) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
