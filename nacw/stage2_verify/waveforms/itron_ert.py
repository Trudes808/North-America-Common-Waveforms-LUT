"""Itron ERT (SCM / SCM+), signature: OOK Manchester at 32.768 kchip/s, the SCM 21-bit preamble 0x1F2A60 or the SCM+
16-bit sync 0x16A3 + protocol id 0x1E.

Stage-2 verifier (conventions in nacw/stage2_verify/base.py, reference implementation bluetooth_le.py):

  front_end(iq, fs)   resample to 524288 Sa/s (16 samples per chip), 90 kHz channel filter, bursts (0.4 ms
                      smoothing, >= 2.5 ms, 1 ms gaps bridged), carrier centring, 60 kHz filter, envelope |y|
                      (nacw.core.dsp.fsk.fsk_front_end, NumPy or CuPy)
  search(fe)          per burst (long records cut in 60 ms pieces, 10 ms overlap): the chip rate measured on the
                      envelope (the line of the squared envelope derivative within +- 6 % of 32768 Hz: meters run a
                      few tenths of a percent off), chip integrals over fractional chip periods at 32 offsets per
                      bit, the offset with the widest Manchester eye (mean |chip0 - chip1| / mean (chip0 + chip1),
                      magnitudes only), bits = first chip above second (rtlamr's convention); then both syncs, both
                      polarities, at most 2 bit errors; per hit the Manchester validity (share of bits whose two chips
                      differ by more than 40 % of their sum) over the sync and the rest of the packet
  VERIFIER            ItronErtVerifier: verified when the Manchester-valid hits are too many for chance; its handoff
                      carries the hits, the rows' bits and the windows searched (n21 + n24: the stage-3 joint form's N)
  hit_events(fe, ..)  one core.types.Event per Manchester-valid hit (phase 5F): its packet (96 / 128 bits from the
                      sync at the measured chip rate), on its own carrier (front-end offset + the mean frequency of
                      the packet's samples), OCCUPIED_HZ wide; stats = its errors, so bound_events recomputes the
                      best-tier bound of any subset with the windows of the whole search

False alarm: hits are windows of the hard bits within e errors of the 21-bit SCM preamble or the 24-bit SCM+
sync + protocol id, either polarity. Under noise the chip offset is chosen on magnitudes, which are independent of
the bit signs, so the bits at the chosen offset are fair coins: lambda_e = 2 N21 ball(21, e) 2^-21 + 2 N24
ball(24, e) 2^-24 over the windows searched (overlapping pieces counted twice), P(>= k_e hits within e errors) <=
lambda_e^k / k! (union / Poisson bound), the best of e = 0, 1, 2 times 3 for that choice. The Manchester validity
(>= 0.75 of the bits) is required of every hit but NOT counted in the bound: it is what rejects constant-envelope
waveforms, whose chips are equal. Measured: 50 noise records (0.25 s) gave up to 4 raw sync hits (<= 2 errors) and
the other eleven waveforms' frames at 20 dB up to 15 (POCSAG), none of them Manchester-valid: no packet counted.
Sources: bemasher/rtlamr scm/scm.go and scmplus/scmplus.go (32768 chip/s, preamble "111110010101001100000",
SCM+ preamble "0001011010100011", 96 / 128-bit packets, protocol id 0x1E), rtlamr protocol/decode.go (Manchester
matched filter: first chip minus second chip, bit 1 when positive), merbanan/rtl_433 src/devices/scmplus.c (sync
0x16A31E, 30 us chips).
"""
from __future__ import annotations

import math

import numpy as np

from ...core.backend import on_gpu, to_host, xp_of
from ...core.dsp import fsk_rows as fr
from ...core.dsp.ert_rx import (  # noqa: F401  (stage 3, the transmitter and the tests read the receiver through this module)
    CLOCK_OFFSETS, ERT_CHIP_RATE, ERT_FS, EYE_BLOCK, FRONT, IDM_PROTOCOL_ID, IDM_SYNC, MANCHESTER_MIN, MANCHESTER_RATIO, MARGIN, MAX_ROWS, OCCUPIED_HZ,
    PIECES_PER_PASS, PIECE_HOP_S, PIECE_S, RATE_BAND, ROW_CHUNK, SCMPLUS_BITS, SCMPLUS_PREAMBLE, SCMPLUS_PROTOCOL_ID, SCMPLUS_SYNC, SCM_BITS,
    SCM_PREAMBLE, SCM_SYNC, SYNC_MAX_ERR, _bits_rows, _chip_rates_rows, _find_syncs, _hit, _one_per_packet, _rows, chip_rates, chip_soft, front_end,
    is_idm, packet_span, search, search_rows)
from ...core.dsp.fsk import FskFront
from ...core.events import span_event
from ...core.extent import BURST, STANDARD, Extent
from ..base import LOG10_2, Verifier, log10_pattern_p, log10_poisson_tail

WAVEFORM_ID = "itron_ert"

# a hit's own per-window term at the search's threshold (<= SYNC_MAX_ERR errors, 2 polarities): 2 ball(L, 2) / 2^L for
# the 21-bit SCM preamble (12.1 bits) and the 24-bit SCM+ sync + protocol id (14.8 bits); the stage-3 joint form's p
SYNC_LOG10_P = {"SCM": log10_pattern_p(21, SYNC_MAX_ERR) + LOG10_2, "SCM+": log10_pattern_p(24, SYNC_MAX_ERR) + LOG10_2}


def row_windows(bits_rows) -> int:
    """n21 + n24 of `search` from its rows' bits (info["_bits"]: each row holds its valid bits): the windows searched."""
    return int(sum(max(len(b) - 21 + 1, 0) + max(len(b) - 24 + 1, 0) for b in bits_rows))


def log10_pfa_hits(hits: list[dict], n21: int, n24: int) -> tuple[float, int]:
    """Best union / Poisson bound over the error tiers e = 0..SYNC_MAX_ERR (x (SYNC_MAX_ERR + 1) for the choice).
    Returns (log10 bound, the tier used)."""
    best, tier = 0.0, -1
    for e in range(SYNC_MAX_ERR + 1):
        k = sum(1 for h in hits if h["n_err"] <= e)
        if not k:
            continue
        lam = 2 * n21 * 10 ** log10_pattern_p(21, e) + 2 * n24 * 10 ** log10_pattern_p(24, e)
        pf = log10_poisson_tail(math.log10(max(lam, 1e-300)), k)
        if pf < best:
            best, tier = pf, e
    if tier < 0:
        return 0.0, -1
    return min(0.0, best + math.log10(SYNC_MAX_ERR + 1)), tier


def hit_events(fe: FskFront, hits: list[dict], fc: float, kind: str = "packet", bits: float = 0.0) -> list:
    """One Event per hit: its packet (packet_span), on its own carrier: the front end's offset + the mean frequency of
    the packet's samples (the phase of their lag-1 product: the carrier while the OOK is on), OCCUPIED_HZ wide;
    stats = kind, errors."""
    if not hits:
        return []
    xp = xp_of(fe.y)
    spans = [packet_span(fe, h) for h in hits]
    out = []
    for h, (a, b) in zip(hits, spans):
        if "_lag1" in h:                                 # read with the search of a device batch (search_rows)
            z = h["_lag1"]
        else:
            y = fe.y[a: b]
            z = complex(to_host((y[1:] * xp.conj(y[:-1])).sum())) if b - a > 1 else 0j
        f = float(fe.f_off) + (float(np.angle(z)) * fe.fs / (2 * math.pi) if z != 0 else 0.0)
        out.append(span_event(a / fe.fs, b / fe.fs, fc + f, OCCUPIED_HZ, kind, bits=bits,
                              stats={"kind": h["kind"], "n_err": int(h["n_err"])}))
    return out


class ItronErtVerifier(fr.DeviceRows, Verifier):
    """OOK Manchester 32.768 kchip/s with the SCM preamble or the SCM+ sync + protocol id."""

    waveform_id = WAVEFORM_ID
    name = "Itron ERT (SCM / SCM+)"
    bandwidth_hz = 150e3
    oversample = 2.0
    centre_rule = "box"
    min_snr_db = 0.0
    signature = ("OOK Manchester at 32.768 kchip/s (chip rate measured per burst): SCM preamble 0x1F2A60 (21 bits) or SCM+ "
                 "sync 0x16A3 + protocol id 0x1E (24 bits), <= 2 bit errors, both polarities, every chip offset; >= 75 % "
                 "Manchester-valid bits")
    false_alarm = ("union / Poisson bound: P(>= k hits within e errors) <= (2 N21 ball(21,e) 2^-21 + 2 N24 ball(24,e) 2^-24)^k / k!, "
                   "best e of 0-2 (x3); N = bit windows of the rows searched; Manchester validity required but not counted (raw sync "
                   "hits: <= 4 on 50 noise records, <= 15 on the other waveforms at 20 dB, none Manchester-valid)")
    sources = ("bemasher/rtlamr scm.go, scmplus.go, protocol/decode.go", "merbanan/rtl_433 scmplus.c, ert_scm.c")

    evidence_form = "events"            # one event per Manchester-valid packet (its 96 / 128 bits, its carrier)
    extent = Extent(STANDARD, 131e3, "on-off keyed 32.768 kchip/s Manchester: to the second nulls, 98 % of the power",
                    BURST, "preamble to the last bit of the message type")

    def bound_events(self, events, search):
        """log10_pfa_hits over these packets' sync errors with the windows of the whole search (search["n21"] / ["n24"])."""
        if not events:
            return None
        return log10_pfa_hits([dict(e.stats) for e in events], int(search.get("n21", 0)), int(search.get("n24", 0)))[0]

    row_bytes_factor = 5.0           # measured: device memory a call holds per byte of its rows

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

    def _result(self, fe, hits, info, fc):
        good = [h for h in hits if h["manchester"] >= MANCHESTER_MIN]
        events = hit_events(fe, good, fc)
        size = {"n21": int(info["n21"]), "n24": int(info["n24"])}
        _, tier = log10_pfa_hits(good, info["n21"], info["n24"])
        pfa = self.bound_events(events, size)          # = log10_pfa_hits(good, n21, n24)[0] (None without a packet)
        k = len(good)
        rates = [h["chip_rate_hz"] for h in good]
        cr = float(np.median(rates)) if rates else None
        kinds = {}
        for h in good:
            kinds[h["kind"]] = kinds.get(h["kind"], 0) + 1
        meas = {"carrier_offset_hz": round(fe.f_off), "packets": k, "sync_hits": len(hits), "kinds": kinds,
                "bursts": int(len(fe.start)), "rows": len(info["rows"]), "windows": info["n21"] + info["n24"],
                "chip_rate_hz": (round(cr, 1) if cr else None),
                "chip_rate_ppm": (round((cr / ERT_CHIP_RATE - 1) * 1e6) if cr else None),
                "manchester_valid": [h["manchester"] for h in good[:12]], "sync_errors": [h["n_err"] for h in good[:12]],
                "error_tier": tier}
        ev = (f"{k} ERT packets ({', '.join(f'{a} x{b}' for a, b in sorted(kinds.items()))}) with sync <= {tier} errors, "
              f"Manchester-valid, chip rate {meas['chip_rate_hz']} Hz, in {meas['windows']} windows, log10 Pfa {pfa:.1f}") if k \
            else f"no Manchester-valid SCM / SCM+ sync in {len(info['rows'])} bursts"
        return self.result(pfa if k else None, score=float(k), evidence=ev, measurements=meas,
                           handoff={"hits": good, "n_rows": len(info["rows"]), "_front_end": fe, "_bits": info["_bits"],
                                    "windows": max(info["n21"] + info["n24"], 1)},
                           events=events, search=size)


VERIFIER = ItronErtVerifier()
