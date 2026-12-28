"""Test transmitter of a microwave oven's leakage, from the published model (sources in the verifier): a carrier whose level and frequency follow the supply voltage while the magnetron oscillates, a
wide-band transient at both ends of the on-time, noise sidebands. Transformer supply: one on-time of 6 to 8 ms a cycle. Inverter supply: both halves of the cycle less 1 to 2 ms around the zeros, the
switching ripple of 30 to 60 kHz on level and frequency. The depth of the frequency's movement, the noise and the slow drift are assumptions: no recording of an oven was at hand."""
from __future__ import annotations

import numpy as np

from ._base import Synth


class MicrowaveOvenSynth(Synth):
    """SNR in 1.5 MHz, the width the carrier is looked for in."""

    waveform_id = "microwave_oven"
    fs = 30.72e6
    fc_hz = 2455e6
    bw_hz = 1.5e6
    duration_s = 0.15
    max_f_off_hz = 2e6
    max_t_off_s = 5e-3
    confirm_expected = False
    verify_min_snr_db = 15.0
    confirm_min_snr_db = 99.0
    supply: str | None = None
    mode: str | None = None            # as `supply` (a scene that asks for one oven over its whole length)

    def frames(self, rng):
        supply = self.supply or self.mode or str(rng.choice(["transformer", "inverter"]))
        n = int(self.duration_s * self.fs)
        t = np.arange(n) / self.fs
        hz = 60.0 + float(rng.uniform(-0.04, 0.04))
        v = np.sin(2 * np.pi * (hz * t + float(rng.random())))
        on_ms = float(rng.uniform(6.0, 7.8)) if supply == "transformer" else 1e3 / 120 - float(rng.uniform(1.0, 2.0))
        level = np.cos(np.pi * on_ms * 1e-3 * hz)                                   # the voltage at which it starts to oscillate
        u = v if supply == "transformer" else np.abs(v)
        on = u > level
        depth = float(rng.uniform(1.5e6, 6e6)) * float(rng.choice([-1, 1]))
        lag = 0.3 * np.cos(2 * np.pi * hz * t) if supply == "transformer" else 0.0          # the course up is not the course down
        f = depth * ((u - level) / max(1 - level, 1e-3) - 0.5 + lag) + 0.2e6 * np.sin(2 * np.pi * 0.7 * t + float(rng.random()) * 6)
        a = 0.6 + 0.4 * (u - level) / max(1 - level, 1e-3)
        if supply == "inverter":
            sw = float(rng.uniform(30e3, 60e3))
            r = np.sin(2 * np.pi * sw * t)
            f, a = f + 0.4e6 * r, a * (1 + 0.3 * r)
        ph = 2 * np.pi * np.cumsum(f) / self.fs + 0.02 * np.cumsum(rng.standard_normal(n))
        x = np.where(on, a, 0) * np.exp(1j * ph)
        for i in np.flatnonzero(np.diff(on.astype(np.int8))):                       # the transients: 50 us of noise over the band
            k = min(int(50e-6 * self.fs), n - i - 1)
            x[i: i + k] += (rng.standard_normal(k) + 1j * rng.standard_normal(k)) * 0.5
        return x.astype(np.complex64), {"supply": supply, "on_ms": on_ms, "mains_hz": hz, "kind": supply}

    def case(self, rng, snr_db, f_off_hz=None, t_off_s=None):
        """A delay of whole samples: a fraction of 33 ns means nothing here, and its transform over millions of samples takes seconds."""
        t = float(rng.uniform(0.0, self.max_t_off_s)) if t_off_s is None else float(t_off_s)
        return super().case(rng, snr_db, f_off_hz, int(t * self.fs) / self.fs)

    def check(self, truth, d):
        f = d.fields
        return bool(f.get("supply") == truth["supply"] and abs(f["on_ms"] - truth["on_ms"]) < 1.0 and abs(f["mains_hz"] - truth["mains_hz"]) < 0.25)


SYNTH = MicrowaveOvenSynth()
