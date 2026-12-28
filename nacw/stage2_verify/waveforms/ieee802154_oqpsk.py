"""IEEE 802.15.4 O-QPSK 2.4 GHz (Zigbee, Thread), signature: preamble (8 zero symbols) + SFD 0xA7 by chip-sequence
correlation, 2 Mchip/s.

Stage-2 verifier (conventions: nacw/stage2_verify/base.py; pattern: waveforms/bluetooth_le.py):

  front_end(iq, fs)   8 MSps, 1.5 MHz channel filter, bursts (4 us smoothing, >= 200 us, 4 us gaps bridged), carrier
                      centring (PSD centroid) (nacw.core.dsp.fsk.fsk_front_end), NumPy or CuPy
  diff_chips(y)       the MSK view of O-QPSK: sign of the phase advance over one chip period (4 samples), at the four
                      chip phases: (4, n_chips) 0/1 on the backend of y
  search(fe)          the 319 differential chips of preamble + SFD (10 symbols x 32 chips, minus the first chip, which
                      depends on what came before), at most 80 chip errors of which at most 20 in the 64 SFD chips,
                      every chip phase, both polarities, over the whole record; hits closer than the shortest
                      PPDU (704 chips) are one frame, and a hit inside the PPDU of a better one (its span from the
                      PHR length that follows the SFD) is dropped: a run of zero symbols inside a frame (short address
                      0x0000) or of any symbol s <= 7 (symbol 0 rotated by 4 s chips) mimics the preamble.
                      Returns (hits, windows searched).
  VERIFIER            Ieee802154Verifier: verified when the frames are too many for chance; its handoff carries the
                      hits, the front end and the windows searched (the stage-3 joint form's N).
  hit_events(fe, ..)  one core.types.Event per frame (phase 5F): its PPDU (preamble to the end the PHR length gives),
                      on its own carrier (front-end offset + the hit's residual), CHANNEL_HZ wide, term HIT_LOG10_P.

The chip table (symbol 0 = 11011001110000110101001000101110; symbols 1-7 = symbol 0 rotated right by 4 chips each;
8-15 = 0-7 with the odd chips inverted; even chips on I, odd on Q delayed by one chip, half-sine pulses) is the
standard's; the differential (MSK-view) table and the preamble + SFD template are derived by running the ideal
modulator `oqpsk_chips_waveform` (which therefore lives here). The derived table equals the CHIP_MAPPING of
gr-ieee802-15-4 lib/packet_sink.cc (commit a210b11) on the 30 chips it compares (tests/test_wf_ieee802154_oqpsk.py).

False alarm: P(>= k frames) <= (2 N p)^k / k!, p = ball(319, 80) / 2^319 = 10^-19.1, N = 319-chip windows of the
record x 4 chip phases, 2 polarities (log10_pattern_pfa(319, 80, N, k, 2)). One frame in a 30 ms record:
N ~ 2.4e5 -> log10 Pfa -13.4; one frame in 1 s: -11.9.
Measured: carrier offset (front end + the residual mean phase advance over the template chips), chip errors per
frame, the chip rate searched (2 Mchip/s, the template's).

Sources: IEEE 802.15.4-2020 clause 12 (O-QPSK PHY: chip table, SFD 0xA7, preamble of 8 zero symbols, 2 Mchip/s);
gr-ieee802-15-4 (a210b11) examples/ieee802_15_4_OQPSK_PHY.grc and lib/packet_sink.cc - the catalog record
ieee802154_oqpsk_2g4.
"""
from __future__ import annotations

import math

import numpy as np

from ...core.backend import on_gpu
from ...core.dsp import fsk_rows as fr
from ...core.dsp import oqpsk_dsss as dsss
from ...core.dsp.fsk import FskFront, fsk_front_end
from ...core.dsp.oqpsk_dsss import ChipPhy, diff_chips, diff_products, oqpsk_chips_waveform  # noqa: F401  (the engine, moved to core with wave zwave_lr_912; names kept)
from ...core.dsp.oqpsk_dsss import msk_chips as _zb_diff_chips
from ...core.events import span_event
from ...core.extent import BURST, STANDARD, Extent
from ..base import LOG10_2, Verifier, log10_pattern_p, log10_pattern_pfa

WAVEFORM_ID = "ieee802154_oqpsk"

ZB_CHIP_RATE = 2e6
ZB_FS = 8e6                        # 4 samples per chip
ZB_SPS = 4
ZB_C0 = "11011001110000110101001000101110"
ZB_PRE_SFD_SYMBOLS = (0,) * 8 + (7, 10)                   # preamble + SFD 0xA7 (low nibble first)
SYNC_MAX_ERR = 80
SFD_MAX_ERR = 20                   # ... of which at most 20 in the 64 SFD chips (a frame's own zero symbols are no SFD)
MIN_PPDU_CHIPS = 704               # the shortest PPDU (imm-ACK, 352 us): hits closer than this are one frame
CHANNEL_HZ = 2.0e6                 # a PPDU's energy: the 2 MHz channel around its carrier (an event's band)


def zigbee_chip_table() -> np.ndarray:
    """16 x 32 chips: symbols 1-7 = symbol 0 rotated right by 4 chips each; 8-15 = 0-7 with odd chips inverted."""
    c0 = np.array([int(ch) for ch in ZB_C0], dtype=np.uint8)
    rows = [np.roll(c0, 4 * s) for s in range(8)]
    odd = np.array([i % 2 for i in range(32)], dtype=np.uint8)
    rows += [r ^ odd for r in rows]
    return np.array(rows, dtype=np.uint8)


ZB_CHIPS = zigbee_chip_table()


def _zb_diff_table() -> np.ndarray:
    """The 16 symbols as the decoder sees them (differential chips), derived by running the ideal modulator."""
    rows = []
    for s in range(16):
        chips = np.concatenate([ZB_CHIPS[s], ZB_CHIPS[s], ZB_CHIPS[s]])
        x = oqpsk_chips_waveform(ZB_FS, chips)
        dc = _zb_diff_chips(x, ZB_SPS, 0)
        rows.append(dc[32: 64])                      # the middle repetition: steady state
    return np.array(rows, dtype=np.uint8)


def _sync_template() -> np.ndarray:
    """Differential chips 1 .. 319 of preamble + SFD (chip 0 depends on what precedes the frame)."""
    sy = list(ZB_PRE_SFD_SYMBOLS) + [0]
    x = oqpsk_chips_waveform(ZB_FS, ZB_CHIPS[np.array(sy)].ravel())
    return _zb_diff_chips(x, ZB_SPS, 0)[1: 32 * len(ZB_PRE_SFD_SYMBOLS)].astype(np.uint8)


ZB_DIFF_TABLE = _zb_diff_table()
SYNC_TEMPLATE = _sync_template()                  # 319 chips
SYNC_BANK = np.stack([SYNC_TEMPLATE, 1 - SYNC_TEMPLATE])
PHR_OFFSET = len(SYNC_TEMPLATE)                   # the PHR starts this many chips after a hit's first chip
# a hit's own false-alarm term: one 319-chip window within SYNC_MAX_ERR errors of one of the 2 polarities,
# 2 x V(319, 80) / 2^319; the Poisson form over k hits is log10_pattern_pfa(319, 80, N, k, 2)
HIT_LOG10_P = log10_pattern_p(len(SYNC_TEMPLATE), SYNC_MAX_ERR) + LOG10_2


ZB_PHY = ChipPhy(SYNC_BANK, ZB_DIFF_TABLE, ZB_CHIP_RATE, max_err=SYNC_MAX_ERR, sfd_err=SFD_MAX_ERR, min_chips=MIN_PPDU_CHIPS)


def zb_diff_table() -> np.ndarray:
    return ZB_DIFF_TABLE


def front_end(iq, fs: float) -> FskFront:
    """8 MSps, 1.5 MHz channel filter, bursts, centring (fsk_front_end without a post filter; `y` is used)."""
    return fsk_front_end(iq, fs, ZB_FS, pre_cut=1.5e6, smooth_s=4e-6, min_len_s=200e-6, gap_s=4e-6, post_cut=None, dc="none")


FRONT = dict(fs_out=ZB_FS, pre_cut=1.5e6, smooth_s=4e-6, min_len_s=200e-6, gap_s=4e-6, post_cut=None, dc="none")      # front_end's


def search(fe: FskFront) -> tuple[list[dict], int]:
    """Preamble + SFD hits (one per frame) with their chip errors and residual carrier offset. Returns (hits,
    windows searched per polarity)."""
    return dsss.search(fe, ZB_PHY)


def search_windows(fe: FskFront) -> int:
    """The windows `search` tests on this front end: 319-chip windows of the record x 4 chip phases (per polarity)."""
    return dsss.search_windows(fe, ZB_PHY)


def search_rows(b: "fr.FskRows") -> list[tuple[list[dict], int]]:
    """search of every row of a device front end (nacw/core/dsp/oqpsk_dsss.py)."""
    return dsss.search_rows(b, ZB_PHY)


def ppdu_span(fe: FskFront, sample: int, span_chips: int) -> tuple[float, float]:
    """(t0, t1) s of a frame from its hit: the template starts one chip into the preamble, the PPDU lasts span_chips
    (preamble + SFD + PHR + PSDU), clipped to the record."""
    a = max(int(sample) - ZB_SPS, 0)
    b = min(int(sample) - ZB_SPS + int(span_chips) * ZB_SPS, int(fe.n))
    return a / fe.fs, max(b, a + 1) / fe.fs


def hit_events(fe: FskFront, hits: list[dict], fc: float, kind: str = "PPDU", log10_p: float | None = None,
               bits: float = 0.0, spans: list[int] | None = None, identities: list[dict] | None = None) -> list:
    """One Event per frame (phase 5F): its PPDU (ppdu_span; `spans` in chips override the hits' PHR-length spans, e.g.
    the lengths of FCS-checked frames), on its own carrier (the cut's centre + the front end's offset + the hit's
    residual), CHANNEL_HZ wide."""
    out = []
    for j, h in enumerate(hits):
        t0, t1 = ppdu_span(fe, h["sample"], spans[j] if spans is not None else h.get("span_chips", MIN_PPDU_CHIPS))
        f = fc + fe.f_off + float(h.get("residual_hz", 0.0))
        out.append(span_event(t0, t1, f, CHANNEL_HZ, kind, log10_p=log10_p, bits=bits,
                              identity=dict(identities[j]) if identities is not None else {}))
    return out


class Ieee802154Verifier(fr.DeviceRows, Verifier):
    """IEEE 802.15.4 O-QPSK at 2.4 GHz: preamble + SFD by differential chip correlation."""

    waveform_id = WAVEFORM_ID
    name = "IEEE 802.15.4 O-QPSK 2.4 GHz (Zigbee / Thread)"
    bandwidth_hz = 2.5e6
    oversample = 2.0
    centre_rule = "raster:5e6:2405e6:1.6e6"
    min_snr_db = 4.0
    signature = ("preamble (8 x symbol 0) + SFD 0xA7 as 319 MSK-view differential chips at 2 Mchip/s (<= 80 chip errors), "
                 "every chip phase, both polarities")
    false_alarm = ("union bound P(>= k frames) <= (2 N p(319,80))^k / k!, N = 319-chip windows of the record x 4 "
                   "chip phases. Measured: 0 verified of 200 noise records (30 ms) and of 55 records of the 11 other "
                   "waveforms at 20 dB")
    sources = ("IEEE 802.15.4-2020 clause 12", "gr-ieee802-15-4 lib/packet_sink.cc (a210b11)")

    evidence_form = "events"            # one event per frame (its PPDU, its carrier), term HIT_LOG10_P
    extent = Extent(STANDARD, 2.4e6, "O-QPSK of 2 Mchip/s with half-sine pulses (IEEE 802.15.4-2020): 99 % of the power, 1.2 x the chip rate",
                    BURST, "preamble to the length its PHY header states")

    def bound_events(self, events, search):
        """(2 N p)^k / k! over these k frames, N the windows of the whole search: the base Poisson form over their
        equal terms HIT_LOG10_P, computed as log10_pattern_pfa(319, 80, N, k, 2) (the same figure to the last bit)."""
        if not events:
            return None
        return log10_pattern_pfa(len(SYNC_TEMPLATE), SYNC_MAX_ERR, max(search.get("n", 1), 1), len(events), n_patterns=2)

    row_bytes_factor = 4.0           # measured: device memory a call holds per byte of its rows

    def rows_on_device(self, X, nv, fs, rows):
        b = fr.front_end_rows(X, nv, fs, **FRONT)
        out = [self._result(b.row(i), *f, rows[i].fc) for i, f in enumerate(search_rows(b))]
        for i, r in enumerate(out):
            r.handoff.update(_batch=b, _row=i)
        return out

    def verify_iq(self, iq, fs, fc):
        if on_gpu(iq):
            return self.one_row(iq, fs, fc)
        fe = front_end(iq, fs)
        return self._result(fe, *search(fe), fc)

    def _result(self, fe, hits, n_win, fc):
        k = len(hits)
        meas = {"carrier_offset_hz": round(fe.f_off), "frames": k, "windows": n_win, "bursts": int(len(fe.start)),
                "chip_rate_hz": ZB_CHIP_RATE}
        events = hit_events(fe, hits, fc, log10_p=HIT_LOG10_P)
        size = {"n": max(n_win, 1)}
        if not k:
            return self.result(None, 0.0, f"no preamble + SFD in {len(fe.start)} bursts", meas,
                               {"hits": [], "_front_end": fe, "windows": max(n_win, 1)}, events=events, search=size)
        pfa = self.bound_events(events, size)          # (2 N p)^k / k! = log10_pattern_pfa(319, 80, N, k, 2)
        res = float(np.median([h["residual_hz"] for h in hits]))
        meas.update({"carrier_offset_hz": round(fe.f_off + res), "chip_errors": [h["n_err"] for h in hits[:12]],
                     "inverted": hits[0]["inverted"], "t_s": round(hits[0]["sample"] / fe.fs, 6)})
        med = int(np.median([h["n_err"] for h in hits]))
        ev = (f"{k} preamble + SFD 0xA7 (<= {SYNC_MAX_ERR} of 319 chip errors, median {med}) "
              f"in {n_win} windows x 2 polarities, log10 Pfa {pfa:.1f}")
        return self.result(pfa, score=float(k), evidence=ev, measurements=meas,
                           handoff={"hits": hits, "_front_end": fe, "windows": max(n_win, 1)}, events=events, search=size)


VERIFIER = Ieee802154Verifier()
