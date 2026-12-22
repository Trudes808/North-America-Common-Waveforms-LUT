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

from ...core.backend import to_host, xp_of
from ...core.bits import int_to_bits
from ...core.dsp.correlate import hard_pattern_search
from ...core.dsp.fsk import FskFront, fsk_front_end
from ...core.events import span_event
from ..base import LOG10_2, Verifier, log10_pattern_p, log10_poisson_tail

WAVEFORM_ID = "itron_ert"

ERT_CHIP_RATE = 32768.0
ERT_FS = 524288.0                  # 16 samples per chip, 32 per bit
SCM_PREAMBLE = int("111110010101001100000", 2)                  # 0x1F2A60, 21 bits
SCMPLUS_PREAMBLE = 0x16A3
SCMPLUS_PROTOCOL_ID = 0x1E
SCM_BITS = 96
SCMPLUS_BITS = 128
SCM_SYNC = int_to_bits(SCM_PREAMBLE, 21)
SCMPLUS_SYNC = int_to_bits((SCMPLUS_PREAMBLE << 8) | SCMPLUS_PROTOCOL_ID, 24)
SYNC_MAX_ERR = 2
RATE_BAND = (0.94, 1.06)           # chip-rate search band around 32768 Hz
CLOCK_OFFSETS = 32                 # chip-integration offsets per bit (two chips)
MANCHESTER_RATIO = 0.4             # a bit's chips differ by more than this share of their sum
MANCHESTER_MIN = 0.75              # share of valid bits a hit needs
PIECE_S, PIECE_HOP_S = 0.06, 0.05  # long bursts / records are searched in 60 ms pieces (a packet <= 8 ms fits one)
MARGIN = 64                        # samples added before / after each burst
MAX_ROWS = 400
ROW_CHUNK = 32                     # rows processed together (bounds the (rows, 32 offsets, bits) arrays)
OCCUPIED_HZ = 2 * ERT_CHIP_RATE    # an event's band: the main lobe of 32.768 kchip/s Manchester OOK
# a hit's own per-window term at the search's threshold (<= SYNC_MAX_ERR errors, 2 polarities): 2 ball(L, 2) / 2^L for
# the 21-bit SCM preamble (12.1 bits) and the 24-bit SCM+ sync + protocol id (14.8 bits); the stage-3 joint form's p
SYNC_LOG10_P = {"SCM": log10_pattern_p(21, SYNC_MAX_ERR) + LOG10_2, "SCM+": log10_pattern_p(24, SYNC_MAX_ERR) + LOG10_2}


def front_end(iq, fs: float) -> FskFront:
    """524288 Sa/s, 90 kHz filter, bursts, centring, 60 kHz filter, envelope (`f` holds |y|)."""
    return fsk_front_end(iq, fs, ERT_FS, pre_cut=90e3, smooth_s=0.4e-3, min_len_s=2.5e-3, gap_s=1e-3, post_cut=60e3,
                         envelope=True)


def _rows(fe: FskFront) -> list[tuple[int, int]]:
    n = fe.n
    piece, hop = int(PIECE_S * ERT_FS), int(PIECE_HOP_S * ERT_FS)
    out = []
    for a, b in zip(fe.start.tolist(), fe.end.tolist()):
        a0, b0 = max(int(a) - MARGIN, 0), min(int(b) + MARGIN, n)
        if b0 - a0 <= piece:
            out.append((a0, b0))
            continue
        s = a0
        while True:
            out.append((s, min(s + piece, b0)))
            if s + piece >= b0:
                break
            s += hop
    min_len = int(64 * 2 * ERT_FS / ERT_CHIP_RATE)        # 64 bits
    return [r for r in out if r[1] - r[0] >= min_len][:MAX_ROWS]


def chip_rates(e, valid, fs: float):
    """Chip rate of every row of the envelope e (R, L) from the line of the squared derivative within RATE_BAND;
    (rate (R,) host, ratio (R,) host) where ratio = line power / median power of 10-60 kHz (rate = nominal when the
    line is not 10 x above it)."""
    xp = xp_of(e)
    g = xp.diff(e, axis=1) ** 2
    vg = valid[:, 1:] & valid[:, :-1]
    cnt = xp.maximum(vg.sum(axis=1, keepdims=True), 1)
    g = xp.where(vg, g - (xp.where(vg, g, 0).sum(axis=1, keepdims=True) / cnt), 0).astype(xp.float32)
    L = int(g.shape[1])
    nfft = 1 << int(math.ceil(math.log2(max(L, 1024) * 4)))
    G = xp.abs(xp.fft.rfft(g, nfft, axis=1)) ** 2
    df = fs / nfft
    k0, k1 = int(math.ceil(RATE_BAND[0] * ERT_CHIP_RATE / df)), int(math.floor(RATE_BAND[1] * ERT_CHIP_RATE / df))
    band = G[:, k0: k1 + 1]
    j = xp.argmax(band, axis=1)
    kk = j + k0
    pk = xp.take_along_axis(G, kk[:, None], axis=1)[:, 0]
    lo = xp.take_along_axis(G, (kk - 1)[:, None], axis=1)[:, 0]
    hi = xp.take_along_axis(G, (kk + 1)[:, None], axis=1)[:, 0]
    la, l0, lb = xp.log(lo + 1e-30), xp.log(pk + 1e-30), xp.log(hi + 1e-30)
    den = la - 2 * l0 + lb
    dk = xp.where(den != 0, 0.5 * (la - lb) / xp.where(den != 0, den, 1), 0)
    rate = (kk + dk) * df
    ref = xp.median(G[:, int(10e3 / df): int(60e3 / df)], axis=1)
    ratio = pk / xp.maximum(ref, 1e-30)
    rate = xp.where(ratio > 10, rate, ERT_CHIP_RATE)
    return to_host(rate).astype(np.float64), to_host(ratio).astype(np.float64)


def chip_soft(e, valid, spc):
    """Manchester soft bits of every row at CLOCK_OFFSETS offsets per bit: e (R, L) envelope, spc (R,) samples per
    chip (host). Returns v (R, K, nb) = chip0 - chip1, en (R, K, nb) = chip0 + chip1, ok (R, K, nb) inside the row."""
    xp = xp_of(e)
    R, L = e.shape
    c = xp.concatenate([xp.zeros((R, 1), dtype=xp.float64), xp.cumsum(xp.where(valid, e, 0), axis=1, dtype=xp.float64)], axis=1)
    lens = valid.sum(axis=1)
    s = xp.asarray(spc, dtype=xp.float64)[:, None, None]
    nb = int(L // (2 * float(np.min(spc)))) - 1
    k = xp.arange(CLOCK_OFFSETS, dtype=xp.float64)[None, :, None] * (2 * s / CLOCK_OFFSETS)
    t = k + xp.arange(2 * nb + 1, dtype=xp.float64)[None, None, :] * s           # chip edges (R, K, 2 nb + 1)
    i = xp.clip(xp.floor(t).astype(xp.int64), 0, L - 1)
    fr = xp.clip(t - i, 0.0, 1.0)
    flat_i = i.reshape(R, -1)
    c0 = xp.take_along_axis(c, flat_i, axis=1).reshape(t.shape)
    c1 = xp.take_along_axis(c, flat_i + 1, axis=1).reshape(t.shape)
    ct = c0 + fr * (c1 - c0)
    chips = (ct[..., 1:] - ct[..., :-1]).astype(xp.float32)
    v = chips[..., 0::2] - chips[..., 1::2]
    en = chips[..., 0::2] + chips[..., 1::2]
    ok = t[..., 2::2] <= lens[:, None, None]
    return v, en, ok


def search(fe: FskFront) -> tuple[list[dict], dict]:
    """SCM / SCM+ sync hits (one per packet, each with its Manchester-valid share) and the search bookkeeping.
    Returns (hits, info): info holds the window counts for the bound, the rows, the per-row chip rates and the host
    bits of every row."""
    f = fe.f
    xp = xp_of(f)
    rows = _rows(fe)
    info = {"rows": rows, "n21": 0, "n24": 0, "rates": np.zeros(0), "line_ratio": np.zeros(0), "_bits": [], "_valid": []}
    if not rows:
        return [], info
    a_all = np.array([r[0] for r in rows], dtype=np.int64)
    b_all = np.array([r[1] for r in rows], dtype=np.int64)
    hits: list[dict] = []
    rates_all, ratio_all, bits_rows, good_rows, nvalid_all = [], [], [], [], []
    for c0 in range(0, len(rows), ROW_CHUNK):
        a, b = a_all[c0: c0 + ROW_CHUNK], b_all[c0: c0 + ROW_CHUNK]
        L = int((b - a).max())
        ax, bx = xp.asarray(a), xp.asarray(b)
        idx = ax[:, None] + xp.arange(L)[None, :]
        valid = idx < bx[:, None]
        e = xp.where(valid, f[xp.minimum(idx, fe.n - 1)], 0).astype(xp.float32)
        rates, ratio = chip_rates(e, valid, fe.fs)
        spc = fe.fs / rates
        v, en, ok = chip_soft(e, valid, spc)
        nb = int(v.shape[2])
        eye = xp.where(ok, xp.abs(v), 0).sum(axis=2) / xp.maximum(xp.where(ok, en, 0).sum(axis=2), 1e-12)
        kbest = xp.argmax(eye, axis=1)
        vb = xp.take_along_axis(v, kbest[:, None, None], axis=1)[:, 0]
        eb = xp.take_along_axis(en, kbest[:, None, None], axis=1)[:, 0]
        okb = xp.take_along_axis(ok, kbest[:, None, None], axis=1)[:, 0]
        bits = (vb > 0).astype(xp.uint8)
        good = (xp.abs(vb) > MANCHESTER_RATIO * eb) & okb
        nvalid = to_host(okb.sum(axis=1)).astype(np.int64)
        koff = to_host(kbest).astype(np.int64)
        good_h, bits_h = to_host(good), to_host(bits).astype(np.uint8)
        for kind, pat, n_pkt in (("SCM", SCM_SYNC, SCM_BITS), ("SCM+", SCMPLUS_SYNC, SCMPLUS_BITS)):
            m = len(pat)
            if nb < m:
                continue
            bank = xp.asarray(np.stack([pat, 1 - pat]))
            hit, nerr = hard_pattern_search(bits, bank, max_err=SYNC_MAX_ERR)          # (R, 2, nb - m + 1)
            pos_ok = (xp.arange(nb - m + 1)[None, :] + m) <= xp.asarray(nvalid)[:, None]
            hit = hit & pos_ok[:, None, :]
            r_i, p_i, s_i = (to_host(x).astype(np.int64) for x in xp.nonzero(hit))
            if len(r_i) == 0:
                continue
            err = to_host(nerr[xp.asarray(r_i), xp.asarray(p_i), xp.asarray(s_i)]).astype(np.int64)
            for r, p, s, ne in zip(r_i, p_i, s_i, err):
                span = good_h[r, s: min(s + n_pkt, int(nvalid[r]))]
                frac = float(span.mean()) if len(span) else 0.0
                bit_samp = 2 * spc[r]
                sample = int(a[r] + round(int(koff[r]) * bit_samp / CLOCK_OFFSETS + s * bit_samp))
                hits.append({"kind": kind, "row": int(c0 + r), "bit": int(s), "inv": bool(p == 1), "n_err": int(ne),
                             "sample": sample, "chip_rate_hz": round(float(rates[r]), 1), "manchester": round(frac, 3)})
        rates_all.append(rates)
        ratio_all.append(ratio)
        nvalid_all.append(nvalid)
        for r in range(len(a)):
            bits_rows.append(bits_h[r, : nvalid[r]])
            good_rows.append(good_h[r, : nvalid[r]])
    nvalid = np.concatenate(nvalid_all)
    info.update({"n21": int(np.maximum(nvalid - 21 + 1, 0).sum()), "n24": int(np.maximum(nvalid - 24 + 1, 0).sum()),
                 "rates": np.concatenate(rates_all), "line_ratio": np.concatenate(ratio_all)})
    # one hit per packet: hits closer than one sync length (in samples) are the same packet; a Manchester-valid one
    # with the fewest errors is kept
    def rank(h):
        return (h["manchester"] < MANCHESTER_MIN, h["n_err"], -h["manchester"])
    hits.sort(key=lambda h: (h["sample"], h["n_err"]))
    merged: list[dict] = []
    for h in hits:
        if merged and abs(h["sample"] - merged[-1]["sample"]) < 21 * 32:
            if rank(h) < rank(merged[-1]):
                merged[-1] = h
            continue
        merged.append(h)
    info["_bits"] = bits_rows
    info["_valid"] = good_rows
    return merged, info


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


def packet_span(fe: FskFront, h: dict) -> tuple[int, int]:
    """[a, b) samples at fe.fs of hit h's packet: 96 (SCM) / 128 (SCM+) bits of two chips from its sync, clipped."""
    n_bits = SCM_BITS if h["kind"] == "SCM" else SCMPLUS_BITS
    a = min(max(int(h["sample"]), 0), int(fe.n))
    b = int(h["sample"]) + int(round(2 * n_bits * fe.fs / float(h.get("chip_rate_hz") or ERT_CHIP_RATE)))
    return a, max(min(b, int(fe.n)), a + 1)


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
        y = fe.y[a: b]
        z = complex(to_host((y[1:] * xp.conj(y[:-1])).sum())) if b - a > 1 else 0j
        f = float(fe.f_off) + (float(np.angle(z)) * fe.fs / (2 * math.pi) if z != 0 else 0.0)
        out.append(span_event(a / fe.fs, b / fe.fs, fc + f, OCCUPIED_HZ, kind, bits=bits,
                              stats={"kind": h["kind"], "n_err": int(h["n_err"])}))
    return out


class ItronErtVerifier(Verifier):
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

    def bound_events(self, events, search):
        """log10_pfa_hits over these packets' sync errors with the windows of the whole search (search["n21"] / ["n24"])."""
        if not events:
            return None
        return log10_pfa_hits([dict(e.stats) for e in events], int(search.get("n21", 0)), int(search.get("n24", 0)))[0]

    def verify_iq(self, iq, fs, fc):
        fe = front_end(iq, fs)
        hits, info = search(fe)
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
