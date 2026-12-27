"""Test transmitter of 802.11 OFDM in a 5 MHz channel: non-HT PPDUs (nacw.core.wifi.tx) whose samples are played at a quarter of the rate; half of the cases between addresses of a drone maker."""
from __future__ import annotations

from ...core.uas.tx import MAKERS, address, control_frame
from ...core.wifi import tx
from ._base import Synth


class NarrowOfdmSynth(Synth):
    waveform_id = "wifi_ofdm_5mhz"
    fs = 5e6
    fc_hz = 2437e6
    channels_hz = (2412e6, 2437e6, 2462e6)
    bw_hz = 5e6
    max_f_off_hz = 25e3
    max_t_off_s = 2e-3
    duration_s = 0.04
    verify_min_snr_db = 10.0
    confirm_min_snr_db = 10.0

    def frames(self, rng):
        maker = "DJI" if rng.random() < 0.5 else ""
        a, b = (address(rng, MAKERS[maker]) for _ in range(2)) if maker else (tx.random_mac(rng) for _ in range(2))
        seed = lambda: int(rng.integers(1, 128))                                             # noqa: E731
        ppdus = [tx.nonht_ppdu(tx.beacon(a, "TEST", 6, tsf_us=int(rng.integers(1, 1 << 40)), seq=1), 6, seed())]
        for i in range(3):
            ppdus += [tx.nonht_ppdu(tx.data_frame(a, b, int(rng.integers(40, 200)), rng, seq=i), int(rng.choice([6, 12, 24])), seed()), tx.nonht_ppdu(control_frame(13, a), 6, seed())]
        x, _ = tx.scene(ppdus, rng)
        return x, {"maker": maker, "n_ppdus": len(ppdus), "kind": maker or "other"}

    def check(self, truth, d):
        return bool(d.ok and list(d.fields.get("makers", {})) == ([truth["maker"]] if truth["maker"] else []) and 1 <= d.fields["frames_checked"] <= truth["n_ppdus"])


SYNTH = NarrowOfdmSynth()
