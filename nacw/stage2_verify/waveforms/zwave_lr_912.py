"""Z-Wave Long Range (United States, 912 and 920 MHz), signature: the end of the preamble (8 of its zero symbols) + the start-of-frame delimiter by chip-sequence correlation,
800 kchip/s.

The modulation is the O-QPSK of IEEE 802.15.4 (half-sine pulses, 4 bits a symbol, 32 chips a symbol, symbols 1-7 = symbol 0 turned by 4 chips each, 8-15 = 0-7 with the odd chips
inverted), and the search is that id's own (nacw/core/dsp/oqpsk_dsss.py, with a ChipPhy of its own). What differs, from the published radio configuration of the chip maker (below):

    chip rate       800 kchip/s (100 kbit/s x 32 chips / 4 bits), not 2 Mchip/s
    symbol 0        the chips of 0xC8DD7892, first chip in bit 0. NOT the sequence of 802.15.4 (0x744AC39B in the same notation), nor a rotation, an inversion or the MSK view of it
    preamble        80 zero symbols (320 bits) before a frame, 16 (64 bits) before a beam; 802.15.4 has 8
    delimiter       one octet, sent as symbols 14, 5 (0x5E low nibble first; the configuration writes 0x7A, first bit on air in its top bit); 802.15.4 sends 7, 10 (0xA7)
    header          no PHY header: the length is octet 7 of the MAC frame and counts all of it, check included
    check           CRC-16 0x1021 from 0x1D0F, that of Z-Wave at 100 kbit/s (stage 3)

Each of these rests on that one source, except the length's place and the rate, which a second one has. So nothing here is proven on air.

False alarm: P(>= k frames) <= (N p)^k / k!, p = 4 ball(319, 80) / 2^319 (2 polarities, 2 channels), N = 319-chip windows of the record x 4 chip phases. The carrier is not searched: one
estimate per record, the MSK view bears +-100 kHz.
"""
from __future__ import annotations

import math

import numpy as np

from ...core.backend import on_gpu, to_host, xp_of
from ...core.dsp import fsk_rows as fr
from ...core.dsp import oqpsk_dsss as dsss
from ...core.dsp.fsk import FskFront, fsk_front_end
from ...core.events import span_event
from ...core.extent import BURST, STANDARD, Extent
from ..base import Verifier, log10_pattern_p, log10_pattern_pfa

WAVEFORM_ID = "zwave_lr_912"

CHANNELS_HZ = (912.0e6, 920.0e6)
CHIP_RATE = 800e3
SPS = dsss.SPS
FS = SPS * CHIP_RATE
CODE = 0xC8DD7892                  # symbol 0, first chip in bit 0
SFD_SYMBOLS = (14, 5)              # 0x5E, low nibble first
PREAMBLE_SYMBOLS = 80              # before a frame
BEAM_PREAMBLE, BEAM_OCTETS = 16, 3 # a beam: no length, no check
LENGTH_AT = 7                      # octet of the MAC frame that holds its whole length
LENGTHS = (14, 192)                # 12 octets of header + 2 of check; the longest frame
MAX_ERR = 80                       # of the template's 319 chips
PATTERNS = 2 * len(CHANNELS_HZ)    # polarities x channels
OCCUPIED_HZ = 0.96e6               # 99 % of the power of half-sine O-QPSK: 1.2 x the chip rate


def chip_table() -> np.ndarray:
    """16 x 32 chips."""
    c0 = np.array([CODE >> i & 1 for i in range(32)], dtype=np.uint8)
    rows = [np.roll(c0, 4 * s) for s in range(8)]
    return np.array(rows + [r ^ (np.arange(32) & 1).astype(np.uint8) for r in rows], dtype=np.uint8)


CHIPS = chip_table()


def _msk_view(symbols) -> np.ndarray:
    """The differential chips of a symbol sequence, by the ideal modulator."""
    return dsss.msk_chips(dsss.oqpsk_chips_waveform(FS, CHIPS[np.array(symbols)].ravel(), CHIP_RATE), SPS, 0).astype(np.uint8)


TABLE = np.array([_msk_view([s, s, s])[32: 64] for s in range(16)], dtype=np.uint8)
TEMPLATE = _msk_view((0,) * 8 + SFD_SYMBOLS + (0,))[1: 320]
PHY = dsss.ChipPhy(np.stack([TEMPLATE, 1 - TEMPLATE]), TABLE, CHIP_RATE, length_at=LENGTH_AT, length_mask=0xFF, lengths=(1, 0), max_err=MAX_ERR)
HIT_LOG10_P = log10_pattern_p(len(TEMPLATE), MAX_ERR) + math.log10(PATTERNS)
FRONT = dict(fs_out=FS, pre_cut=0.6e6, smooth_s=10e-6, min_len_s=500e-6, gap_s=10e-6, post_cut=None, dc="none")


def front_end(iq, fs: float) -> FskFront:
    """3.2 MSps, 0.6 MHz channel filter, bursts, centring."""
    return fsk_front_end(iq, fs, **FRONT)


def settled(fe: FskFront, hits: list[dict]) -> list[dict]:
    """Sets each hit's `before`: how many more zero symbols precede the eight of the template, the split of the 72 before it that fits zero symbols on its right and noise on its left best.
    That tells a beam (16 zero symbols, three octets) from a frame (80, as long as its length octet says), and so how long each is (`span_chips`, from the template's first chip).
    Returns the hits without those inside a better one: at low SNR a stretch of the 80 zero symbols can pass for a frame of its own, which would count twice."""
    if not hits:
        return []
    xp = xp_of(fe.y)
    n, back = int(fe.y.shape[-1]), PREAMBLE_SYMBOLS - 8
    s = xp.asarray(np.array([h["sample"] for h in hits], dtype=np.int64))
    at = s[:, None, None] - 32 * SPS * xp.arange(1, back + 1)[None, :, None] + SPS * xp.arange(31)[None, None, :]
    z = fe.y[xp.clip(at + SPS, 0, n - 1)] * xp.conj(fe.y[xp.clip(at, 0, n - 1)])
    inv = xp.asarray(np.array([h["inverted"] for h in hits], dtype=bool))
    wrong = ((z.imag > 0) ^ inv[:, None, None]) != xp.asarray(TABLE[0, 1:].astype(bool))[None, None, :]
    err = to_host(xp.where(at[:, :, 0] < 0, 31, wrong.sum(axis=2)))
    score = np.concatenate([np.zeros((len(hits), 1)), np.cumsum(11.5 - err, axis=1)], axis=1)      # between the 7.75 a hit may have and the 15.5 of noise
    for h, k in zip(hits, np.argmax(score, axis=1)):
        h["before"] = int(k)
        h["beam"] = 8 + h["before"] <= BEAM_PREAMBLE + 4 and h["sample"] >= 32 * SPS * (h["before"] + 1)        # (a frame's preamble cut off by the start of the record is no beam's)
        octets = BEAM_OCTETS if h["beam"] else h["length"] if LENGTHS[0] <= h["length"] <= LENGTHS[1] else LENGTHS[0]
        h["span_chips"] = 32 * (10 + 2 * octets)
    out: list[dict] = []
    for h in sorted(hits, key=lambda q: (q["n_err"], q["sample"])):
        if not any(o["sample"] - 32 * SPS * o["before"] <= h["sample"] < o["sample"] + o["span_chips"] * SPS for o in out):
            out.append(h)
    return sorted(out, key=lambda q: q["sample"])


def search(fe: FskFront) -> tuple[list[dict], int]:
    """(hits, windows searched per polarity) of one record."""
    hits, n = dsss.search(fe, PHY)
    return settled(fe, hits), n


def hit_events(fe: FskFront, hits: list[dict], fc: float, kind: str = "frame", bits: float = 0.0, lengths: list[int] | None = None) -> list:
    """One event per frame: from the first symbol of its preamble to the end its length octet gives, on its own carrier."""
    out = []
    for j, h in enumerate(hits):
        a = int(h["sample"]) - SPS
        b = a + SPS * (32 * (10 + 2 * lengths[j]) if lengths is not None else h["span_chips"])
        a, b = max(a - 32 * SPS * h.get("before", 0), 0), min(b, int(fe.n))
        out.append(span_event(a / fe.fs, max(b, a + 1) / fe.fs, fc + fe.f_off + h["residual_hz"], OCCUPIED_HZ, kind, log10_p=HIT_LOG10_P, bits=bits))
    return out


class ZwaveLrVerifier(fr.DeviceRows, Verifier):
    """Z-Wave Long Range: preamble + delimiter by differential chip correlation."""

    waveform_id = WAVEFORM_ID
    name = "Z-Wave Long Range (912 / 920 MHz)"
    bandwidth_hz = 1.2e6
    oversample = 2.0
    centre_rule = "set:912.0e6,920.0e6:0.7e6"
    min_snr_db = 2.0
    signature = "8 zero symbols + delimiter (symbols 14, 5) of the Long Range chip sequence, 319 MSK-view chips at 800 kchip/s (<= 80 wrong, <= 20 of them in the delimiter), every chip phase"
    false_alarm = "union bound P(>= k frames) <= (4 N p(319, 80))^k / k!: N = 319-chip windows of the record x 4 chip phases, 2 polarities, 2 channels; the carrier is estimated, not searched"
    sources = ("Silicon Labs Gecko SDK 4.2, published radio configuration PHY_ZWave_100kbps_912MHz_OQPSK and its beam variant (rate, code, preamble, delimiter, CRC): the only source of the "
               "code, preamble and delimiter", "IEEE 802.15.4-2020 clause 12 (the O-QPSK scheme it shares)", "47 CFR 15.247")

    evidence_form = "events"
    extent = Extent(STANDARD, OCCUPIED_HZ, "O-QPSK of 800 kchip/s with half-sine pulses: 99 % of the power, 1.2 x the chip rate", BURST,
                    "the preamble as far back as it is found, to the length the frame states")
    row_bytes_factor = 4.0

    def bound_events(self, events, search):
        if not events:
            return None
        return log10_pattern_pfa(len(TEMPLATE), MAX_ERR, max(search.get("n", 1), 1), len(events), n_patterns=PATTERNS)

    def rows_on_device(self, X, nv, fs, rows):
        b = fr.front_end_rows(X, nv, fs, **FRONT)
        return [self._result(b.row(i), settled(b.row(i), hits), n, rows[i].fc) for i, (hits, n) in enumerate(dsss.search_rows(b, PHY))]

    def verify_iq(self, iq, fs, fc):
        if on_gpu(iq):
            return self.one_row(iq, fs, fc)
        fe = front_end(iq, fs)
        return self._result(fe, *search(fe), fc)

    def _result(self, fe, hits, n_win, fc):
        k, n = len(hits), max(int(n_win), 1)
        meas = {"carrier_offset_hz": round(fe.f_off), "frames": k, "windows": n_win, "bursts": int(len(fe.start)), "chip_rate_hz": CHIP_RATE}
        events, size = hit_events(fe, hits, fc), {"n": n}
        hand = {"hits": hits, "_front_end": fe, "windows": n}
        if not k:
            return self.result(None, 0.0, f"no preamble + delimiter in {len(fe.start)} bursts", meas, hand, events=events, search=size)
        pfa = self.bound_events(events, size)
        meas.update({"carrier_offset_hz": round(fe.f_off + float(np.median([h["residual_hz"] for h in hits]))), "chip_errors": [h["n_err"] for h in hits[:12]],
                     "inverted": hits[0]["inverted"], "beams": sum(h["beam"] for h in hits), "preamble_symbols": [8 + h["before"] for h in hits[:12]], "t_s": round(hits[0]["sample"] / fe.fs, 6)})
        ev = (f"{k} Z-Wave Long Range preamble + delimiter (<= {MAX_ERR} of 319 chips wrong, median {int(np.median([h['n_err'] for h in hits]))}) "
              f"in {n_win} windows x 2 polarities x 2 channels, log10 Pfa {pfa:.1f}")
        return self.result(pfa, score=float(k), evidence=ev, measurements=meas, handoff=hand, events=events, search=size)


VERIFIER = ZwaveLrVerifier()
