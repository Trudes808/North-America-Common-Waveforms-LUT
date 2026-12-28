"""Bluetooth LE extended advertising (Bluetooth 5): advertising packets on the secondary channels at 1 and 2 Msym/s, and LE Coded (long range, S = 8 and S = 2) on every channel. Signature: the preamble
of the PHY and the advertising access address 0x8E89BED6 behind it, in LE Coded through the code and the pattern mapper.

Stage-2 verifier (conventions in nacw/stage2_verify/base.py) on nacw/core/ble/ext_adv.py. An id of its own beside `bluetooth_le`, whose record and label it shares: that one searches the three primary
channels for packets at 1 Msym/s, among them the pointers (ADV_EXT_IND) to these; it would have to grow by 37 channels, two PHYs and a decoder that its thousands of legacy packets do not need.

False alarm: as bluetooth_le's, (N p)^k / k!; a packet's p is the chance of random bits within its PHY's pattern at the packet's own errors, times the numbers allowed: 40 bits (<= 2) at 1 Msym/s, 48 (<= 2) at 2 Msym/s, 336
symbols (<= 84) for LE Coded; and uncoded packets need a header of an allowed type whose length ends them with their burst, that chance too (ext_adv.header_log10_p). N the windows of all PHYs in the bursts.
One packet verifies. What the bound does not say: whether what follows the access address is a packet; stage 3's CRC-24 does.
Sources: Bluetooth Core Specification 6.0 Vol 6 Part B 2.1, 2.2, 2.3.4, 3.2, 3.3.
"""
from __future__ import annotations

import numpy as np

from ...core.backend import on_gpu
from ...core.ble import ext_adv as xa
from ...core.ble.le_phy import channel_index
from ...core.dsp import fsk_packets as pk
from ...core.dsp import fsk_rows as fr
from ...core.events import span_event
from ...core.extent import BURST, DECODED, Extent
from ..base import Verifier

WAVEFORM_ID = "bluetooth_le_ext_adv"
CHANNELS_HZ = tuple(2402e6 + 2e6 * k for k in range(40))


def search(st, channels):
    return xa.search(st, channels)


def packet_event(st, r: int, h: dict, fc: float, kind: str = "packet", **kw):
    a, b = max(st.start[r][h["burst"]], h["sample"]) / st.fs, st.end[r][h["burst"]] / st.fs
    return span_event(a, max(b, a + 40e-6), fc + st.carrier(r, h["mode"], h["burst"]), xa.WIDTH_HZ[h["phy"]], kind, log10_p=xa.term(h),
                      stats={"phy": h["phy"], **kw.pop("stats", {})}, **kw)


class BluetoothLeExtAdvVerifier(fr.DeviceRows, Verifier):
    """The advertising access address in the PHYs and on the channels of Bluetooth 5's extensions."""

    waveform_id = WAVEFORM_ID
    name = "Bluetooth LE extended advertising (1M, 2M, Coded)"
    bandwidth_hz = 3e6
    oversample = 1.6
    centre_rule = "raster:2e6:2402e6:1.1e6"
    min_snr_db = 0.0
    signature = "preamble and advertising access address 0x8E89BED6 on a secondary channel (LE 1M: 40 bits, LE 2M: 48, <= 2 wrong) or in LE Coded on any channel (336 symbols, <= 84 wrong)"
    false_alarm = "(N p)^k / k!, p of each packet's PHY, N the windows of all PHYs inside the bursts"
    sources = ("Bluetooth Core Specification 6.0 Vol 6 Part B 2.1, 2.2, 3.3",)
    extent = Extent(DECODED, 0.0, "the PHY of each packet: 1.0 MHz at LE 1M and LE Coded, 2.0 MHz at LE 2M (GFSK, BT 0.5, index 0.5: Bluetooth Core Specification, Vol 6 Part A 3.1)",
                    BURST, "from the measured rise of the burst to its measured end; an uncoded packet's length octet confirms the end")
    evidence_form = "events"
    row_bytes_factor = 14.0
    extra_try = True                   # it shares bluetooth_le's record: pipeline.cascade.uses_try

    def rows_on_device(self, X, nv, fs, rows):
        chs = [channel_index(round((row.fc - 2402e6) / 2e6) * 2e6 + 2402e6) for row in rows]
        st = pk.state(X, nv, fs, xa.PLAN)
        return [self._result(st, r, hs, rows[r].fc, chs[r]) for r, hs in enumerate(search(st, [37 if c is None else c for c in chs]))]

    def verify_iq(self, iq, fs, fc):
        if on_gpu(iq):
            return self.one_row(iq, fs, fc)
        ch = channel_index(round((fc - 2402e6) / 2e6) * 2e6 + 2402e6)
        st = pk.state([iq], [len(iq)], fs, xa.PLAN)
        return self._result(st, 0, search(st, [37 if ch is None else ch])[0], fc, ch)

    def _result(self, st, r, hits, fc, ch):
        size = {"n": max(xa.windows(st, r, ch is None or ch >= 37), 1)}
        events = [packet_event(st, r, h, fc) for h in hits]
        pfa = self.bound_events(events, size)
        phys = {p: k for p in ("1M", "2M", "Coded") if (k := sum(h["phy"] == p for h in hits))}
        meas = {"channel_index": ch, "packets": len(hits), "phys": phys, "windows": size["n"], "bursts": int(len(st.start[r]))}
        if hits:
            meas["carrier_offset_hz"] = round(float(np.median([st.carrier(r, h["mode"], h["burst"]) for h in hits])))
            ev = f"{len(hits)} packets with the advertising access address (" + ", ".join(f"LE {p} x{k}" for p, k in phys.items()) + f") on channel {ch}, {size['n']} windows, log10 Pfa {pfa:.1f}"
        else:
            ev = f"no advertising access address in {meas['bursts']} bursts"
        return self.result(pfa, score=float(len(hits)), evidence=ev, measurements=meas, handoff={"hits": hits, "_state": st, "_row_of": r, "windows": size["n"], "channel": 37 if ch is None else ch}, events=events, search=size)


VERIFIER = BluetoothLeExtAdvVerifier()
