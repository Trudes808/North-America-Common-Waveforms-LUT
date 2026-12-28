"""Test transmitter of Wi-Fi HaLow (IEEE 802.11ah): S1G PPDUs of one made-up network on the channel at 915 MHz: 2 MHz (short and long preamble), 1 MHz on its lower half, or 4 MHz on the channel at 914 MHz
that holds it; single MPDUs, A-MPDUs and NDPs with random contents and valid checks (nacw.core.wifi.s1g_tx). SNR in 2 MHz whatever the width. In memory only."""
from __future__ import annotations

import numpy as np

from ...core.wifi import s1g, s1g_tx, tx
from ._base import Synth


def mpdu(n: int, rng, kind: int = 0x88, protected: bool = True) -> bytes:
    """A frame of n octets with its FCS: frame control as asked, everything else random."""
    f = bytes([kind, 0x40 if protected else 0]) + bytes(rng.integers(0, 256, n - 6, dtype=np.uint8).tolist())
    return f + tx.crc32(f)


class HalowSynth(Synth):
    waveform_id = "wifi_halow_80211ah"
    fs = 8e6
    fc_hz = 915e6
    bw_hz = 2e6
    max_f_off_hz = 15e3
    max_t_off_s = 1e-3
    duration_s = 0.03
    verify_min_snr_db = 10.0
    confirm_min_snr_db = 15.0
    mhz: int | None = None
    mode: str | None = None               # the same, "1", "2" or "4", as the scene builders set it
    mcs: tuple = (0, 1, 2, 3, 4)
    n_ppdus = 6

    def frames(self, rng):
        mhz = self.mhz or (int(self.mode) if self.mode else int(rng.choice([1, 2, 2, 4])))
        parts, kinds, okm = [np.zeros(int(0.3e-3 * self.fs), dtype=np.complex64)], [], 0
        for i in range(self.n_ppdus):
            fmt = s1g.ONE if mhz == 1 else str(rng.choice([s1g.SHORT, s1g.LONG]))
            mcs = int(rng.choice(self.mcs + ((10,) if mhz == 1 else ())))
            opts = dict(mcs=mcs, mhz=mhz, fmt=fmt, fs=self.fs, travelling=bool(rng.integers(2)), short_gi=bool(rng.integers(2)), seed=int(rng.integers(1, 128)), ident=int(rng.integers(512)))
            if i == self.n_ppdus - 1 and fmt != s1g.LONG and self.n_ppdus > 2 and mhz < 4:      # (an NDP does not say how wide it is)
                x = s1g_tx.ppdu(None, mhz=mhz, fmt=fmt, fs=self.fs, ndp=True, ident=opts["ident"])
                kinds.append((fmt, "ndp"))
            elif rng.integers(3) == 0:
                x = s1g_tx.ppdu(tx.ampdu([mpdu(int(rng.integers(30, 120)), rng) for _ in range(2)]), aggregation=True, **opts)
                kinds.append((fmt, mcs))
                okm += 2
            else:
                x = s1g_tx.ppdu(mpdu(int(rng.integers(30, 120)), rng), **opts)
                kinds.append((fmt, mcs))
                okm += 1
            off = {1: -0.5e6, 2: 0.0, 4: -1e6}[mhz]
            parts += [(float(rng.uniform(0.8, 1.0)) * x * np.exp(2j * np.pi * off / self.fs * np.arange(len(x)))).astype(np.complex64), np.zeros(int(rng.uniform(0.3e-3, 1.2e-3) * self.fs), dtype=np.complex64)]
        return np.concatenate(parts), {"kind": f"{mhz} MHz", "mhz": mhz, "ppdus": kinds, "mpdus": okm}

    def check(self, truth, d):
        return bool(d.ok and list(d.fields["bw_mhz"]) == [truth["mhz"]] and d.fields["mpdus_ok"] <= truth["mpdus"] and set(d.fields["formats"]) <= {f for f, _ in truth["ppdus"]}
                    and set(d.fields["mcs"]) <= {m for _, m in truth["ppdus"]})


SYNTH = HalowSynth()
