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
from dataclasses import dataclass

import numpy as np

from ...core.backend import on_gpu, to_host, xp_of
from ...core.dsp import fsk_rows as fr
from ...core.dsp.basic import resample
from ...core.dsp.fsk import FskFront, fsk_front_end, n_windows
from ...core.dsp.paging_fe import find_sync_bank, merge_bank_hits, whole_record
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


def oqpsk_chips_waveform(fs: float, chips01: np.ndarray, chip_rate: float = ZB_CHIP_RATE) -> np.ndarray:
    """O-QPSK half-sine: even chips on I, odd chips on Q delayed by one chip (IEEE 802.15.4-2006 6.5.2)."""
    sps_ = max(2, int(round(fs / chip_rate)))
    c = chips01.astype(np.float64) * 2 - 1
    i_ch, q_ch = c[0::2], c[1::2]
    n = len(i_ch)
    hs = np.sin(np.pi * np.arange(2 * sps_) / (2 * sps_))
    ui = np.zeros(n * 2 * sps_ + 2 * sps_)
    uq = np.zeros_like(ui)
    ui[: n * 2 * sps_: 2 * sps_] = i_ch
    uq[: len(q_ch) * 2 * sps_: 2 * sps_] = q_ch[: n]
    xi = np.convolve(ui, hs, mode="full")[: len(ui)]
    xq = np.convolve(uq, hs, mode="full")[: len(uq)]
    xq = np.roll(xq, sps_)
    x = (xi + 1j * xq).astype(np.complex64)
    x = x[: n * 2 * sps_ + sps_]
    return resample(x, chip_rate * sps_, fs)[0] if abs(chip_rate * sps_ - fs) > 1e-6 * fs else x


def _zb_diff_chips(y: np.ndarray, sps_: int, ph: int) -> np.ndarray:
    """MSK-view differential chips: sign of the phase advance over one chip period, at chip phase ph (host)."""
    a = y[ph + sps_:: sps_]
    b = y[ph: len(y) - sps_: sps_]
    n = min(len(a), len(b))
    return (np.angle(a[:n] * np.conj(b[:n])) > 0).astype(np.uint8)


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


@dataclass(frozen=True, eq=False)
class ChipPhy:
    """What `search` needs to know of one O-QPSK PHY of 32 chips a symbol, at 4 samples a chip (the default is this module's; zwave_lr_912 brings its own): the template of
    preamble + SFD in both polarities, the 16 symbols in the MSK view, and where the length stands after the SFD."""

    bank: np.ndarray                              # (2, 319)
    table: np.ndarray                             # (16, 32)
    chip_rate: float
    length_at: int = 0                            # the octet after the SFD that holds the length
    length_mask: int = 0x7F
    lengths: tuple = (5, 127)                     # a length outside is no frame's: the hit counts MIN_PPDU_CHIPS ((1, 0): the caller judges the length)
    head_symbols: int = 12                        # symbols of a frame that the length does not count, from the template's first (8 + 2 + 2)

    @property
    def tail(self) -> int:
        return 64 * (self.length_at + 1)


ZB_PHY = ChipPhy(SYNC_BANK, ZB_DIFF_TABLE, ZB_CHIP_RATE)


def zb_diff_table() -> np.ndarray:
    return ZB_DIFF_TABLE


def front_end(iq, fs: float) -> FskFront:
    """8 MSps, 1.5 MHz channel filter, bursts, centring (fsk_front_end without a post filter; `y` is used)."""
    return fsk_front_end(iq, fs, ZB_FS, pre_cut=1.5e6, smooth_s=4e-6, min_len_s=200e-6, gap_s=4e-6, post_cut=None, dc="none")


FRONT = dict(fs_out=ZB_FS, pre_cut=1.5e6, smooth_s=4e-6, min_len_s=200e-6, gap_s=4e-6, post_cut=None, dc="none")      # front_end's


def diff_products(y):
    """y[n + 4] conj(y[n]): the phase advance over one chip at every sample (backend of y)."""
    xp = xp_of(y)
    return y[ZB_SPS:] * xp.conj(y[:-ZB_SPS])


def diff_chips(y):
    """(4, n_chips) differential chips at the four chip phases: 1 where the phase advances over one chip."""
    z = diff_products(y)
    n = (int(z.shape[-1])) // ZB_SPS
    if n <= 0:
        return xp_of(y).zeros((ZB_SPS, 0), dtype=xp_of(y).uint8)
    return (z[: n * ZB_SPS].reshape(n, ZB_SPS).T.imag > 0).astype(xp_of(y).uint8)


def search_windows(fe: FskFront) -> int:
    """The windows `search` tests on this front end: 319-chip windows of the record x 4 chip phases (per polarity)."""
    st, en = whole_record(fe)
    return n_windows(st, en, ZB_SPS, ZB_SPS, len(SYNC_TEMPLATE))


def search(fe: FskFront, phy: ChipPhy = ZB_PHY) -> tuple[list[dict], int]:
    """Preamble + SFD hits (one per frame) with their chip errors and residual carrier offset. Returns (hits,
    windows searched per polarity)."""
    chips = diff_chips(fe.y)
    st, en = whole_record(fe)
    n_win = search_windows(fe)
    if chips.shape[-1] < len(SYNC_TEMPLATE):
        return [], n_win
    hits = find_sync_bank(chips, phy.bank, SYNC_MAX_ERR, ZB_SPS, st, en, 1, min_sep_sym=MIN_PPDU_CHIPS)
    if not hits:
        return [], n_win
    xp = xp_of(fe.y)
    z = diff_products(fe.y)
    n_t = len(SYNC_TEMPLATE)
    idx = xp.asarray(np.array([h["sample"] for h in hits], dtype=np.int64))[:, None] + xp.arange(n_t + phy.tail)[None, :] * ZB_SPS
    return _frames_of_hits(hits, to_host(xp.angle(z[xp.clip(idx, 0, z.shape[-1] - 1)]).astype(xp.float64)), phy), n_win


def search_rows(b: "fr.FskRows", phy: ChipPhy = ZB_PHY) -> list[tuple[list[dict], int]]:
    """search of every row of a device front end (fsk_rows.front_end_rows(X, nv, fs, **FRONT)): the MSK-view chips packed 32
    per word, the 319-chip template matched as 10 words per window, one hit table, one gather of the hits' phase advances.
    Each row's result is search's."""
    cp = xp_of(b.y)
    nc = np.maximum((b.n - ZB_SPS) // ZB_SPS, 0)
    S = max(int(nc.max()), 1)
    Wd = S // 32 + 2
    W = cp.empty((b.B * ZB_SPS, Wd), dtype=cp.uint32)
    fr._kernel("packdiff")(b.y, fr._i64(nc), b.N, ZB_SPS, Wd, W)
    b.memo["chips"] = (W, nc)
    tab = fr.match_many([fr._bank_spec([W], phy.bank, SYNC_MAX_ERR, ZB_SPS, nc, S)])[0]
    m = len(SYNC_TEMPLATE)
    hits = [merge_bank_hits(t.phase, t.pat, t.sym, t.err, m, ZB_SPS, 1, MIN_PPDU_CHIPS) for t in map(tab.of, range(b.B))]
    flat = [(i, h) for i, hs in enumerate(hits) for h in hs]
    n_win = [ZB_SPS * max(int(n) // ZB_SPS - m + 1, 0) for n in b.n]
    if not flat:
        return [([], n) for n in n_win]
    ang = cp.empty((len(flat), m + phy.tail), dtype=cp.float32)
    fr.kernel("zb_angle", "raw complex64 y, raw int64 t, int64 H, int64 L, int64 lag", "float32 a", """
        long long h = i / L, k = t[h] + (i - h * L) * lag;
        if (k > t[H + h]) k = t[H + h];
        const complex<float> u = y[k + lag], v = y[k];
        a = atan2f(u.imag() * v.real() - u.real() * v.imag(), u.real() * v.real() + u.imag() * v.imag());""")(
        b.y, fr._i64([i * b.N + h["sample"] for i, h in flat], [i * b.N + int(b.n[i]) - ZB_SPS - 1 for i, _ in flat]), len(flat), m + phy.tail, ZB_SPS, ang)
    ang = fr.fetch(ang)[0].astype(np.float64)
    out, j = [], 0
    for hs, n in zip(hits, n_win):
        out.append((_frames_of_hits(hs, ang[j: j + len(hs)], phy), n))
        j += len(hs)
    return out


def _frames_of_hits(hits: list[dict], ang: np.ndarray, phy: ChipPhy = ZB_PHY) -> list[dict]:
    """The frames among the hits of one record from their phase advances over the template and the PHR (hits, 319 + phy.tail) on
    the host: SFD errors, residual carrier and PPDU length of each; a hit inside a better one's PPDU dropped."""
    template = phy.bank[0]
    n_t = len(template)
    cand = []
    for h, a in zip(hits, ang):
        inv = h["pattern"] == 1
        sfd_err = int(np.count_nonzero(((a[n_t - 64: n_t] > 0) ^ inv) != template[-64:]))
        if sfd_err > SFD_MAX_ERR:
            continue
        want = (2.0 * template - 1.0) * (math.pi / 2) * (-1.0 if inv else 1.0)
        r = np.angle(np.exp(1j * (a[:n_t] - want)))
        phr = ((a[n_t + phy.tail - 64:] > 0) ^ inv).astype(np.uint8).reshape(2, 32)
        s0, s1 = (int(np.argmin((phy.table[:, 1:] != phr[k, 1:]).sum(axis=1))) for k in range(2))
        length = (s0 | (s1 << 4)) & phy.length_mask
        span = 32 * (phy.head_symbols + 2 * length) if phy.lengths[0] <= length <= phy.lengths[1] else MIN_PPDU_CHIPS
        h.update({"inverted": bool(inv), "chip": h["sym"], "sfd_err": sfd_err, "span_chips": span, "length": length,
                  "residual_hz": float(np.median(r) / (2 * math.pi) * phy.chip_rate)})
        cand.append(h)
    # a frame cannot start inside another: best hits first, drop the hits inside an accepted hit's PPDU (its PHR length)
    out: list[dict] = []
    for h in sorted(cand, key=lambda q: (q["n_err"], q["sample"])):
        if any(o["sample"] <= h["sample"] < o["sample"] + o["span_chips"] * ZB_SPS or
               h["sample"] <= o["sample"] < h["sample"] + h["span_chips"] * ZB_SPS for o in out):
            continue
        out.append(h)
    out.sort(key=lambda q: q["sample"])
    return out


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
