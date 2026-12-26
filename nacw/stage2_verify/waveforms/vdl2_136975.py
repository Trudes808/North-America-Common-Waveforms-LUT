"""VDL Mode 2, signature: the 16-symbol unique word in differential 8-PSK at 10,500 symbols/s, and behind it a header whose code word and reserved bits are right.

Stage-2 verifier (conventions in nacw/stage2_verify/base.py); core/dsp/d8psk.py finds the word, core/fec/vdl2.py reads the header.
rho^2 is the share of the 16 symbols' energy that the word explains, at the best of 17 carrier offsets and at every sample. A hit's term is the larger of

    noise                       (1 - rho^2) ^ 15          (16 complex samples of white noise, exact)
    another 8-PSK of that rate  2 ^ -45                   (15 phase changes; also what any other random phases can do at best)

times 2^-5 for a header whose five check bits are right (2^-0.3 with one bit corrected: 26 of the 32 syndromes would do) and 2^-3 for its three reserved bits, times samples x offsets searched.
A hit counts only with a readable header and a length that the code allows; the word alone does not.
A carrier with sidebands (voice, ACARS) and frequency modulation have no 16 symbols whose phases follow the word.
Sources: ETSI EN 301 841-1 V1.3.1 (via the catalogue), szpajder/dumpvdl2 (demod.c, decode.c).
"""
from __future__ import annotations

import math

import numpy as np

from ...core.dsp import d8psk
from ...core.events import span_event
from ...core.extent import BURST, STANDARD, Extent
from ...core.fec import vdl2
from ..base import LOG10_2, Verifier

WAVEFORM_ID = "vdl2_136975"
RATE = 10500.0
REACH_HZ = 1200.0                   # 8 ppm of 137 MHz between the two ends, and the receiver's
RHO2_MIN = 0.72
CHANNEL_HZ = 16.8e3
LOG10_WORD = -45 * LOG10_2


def log10_hit(rho2: float, fixed: int) -> float:
    return max(15 * math.log10(max(1.0 - rho2, 1e-12)), LOG10_WORD) - 3 * LOG10_2 + (math.log10(26 / 32) if fixed else -5 * LOG10_2)


def search(X, fs: float) -> tuple:
    """(filtered rows, their rate, the places of the unique word, the carrier offset of each in radians a symbol) of X (B, N)."""
    y, fy = d8psk.symbols_front(X, fs, RATE, 0.52 * RATE, 0.3 * RATE)
    h = d8psk.find_word(y, vdl2.UNIQUE_WORD, fy, RATE, REACH_HZ, RHO2_MIN)
    return y, fy, h, d8psk.fine_turn(y, h, vdl2.UNIQUE_WORD, fy / RATE)


class Vdl2Verifier(Verifier):
    """VDL Mode 2 bursts: unique word and header."""

    waveform_id = WAVEFORM_ID
    name = "VDL Mode 2"
    bandwidth_hz = 25e3
    oversample = 2.0
    centre_rule = "raster:25e3:136.0e6:12.6e3"
    min_snr_db = 0.0
    min_duration_s = 0.01
    signature = "16-symbol unique word in D8PSK at 10,500 symbols/s, header with the right check and reserved bits"
    false_alarm = "larger of (1 - rho^2)^15 (noise) and 2^-45 (random phases), 8 bits of the header, over samples x 17 carrier offsets; Poisson form"
    sources = ("ETSI EN 301 841-1 V1.3.1 6.2", "szpajder/dumpvdl2 demod.c, decode.c")
    evidence_form = "events"
    extent = Extent(STANDARD, 14e3, "emission designator 14K0G1D (47 CFR 87.137)",
                    BURST, "training sequence to the length its header states; the ramp of 5 symbols is outside")
    occupied_hz = CHANNEL_HZ
    rows_native = True
    row_bytes_factor = 12.0

    def verify_rows(self, X, fs, rows):
        from ...core.ble.rows import by_length, stack_rows
        out = [None] * len(rows)
        for n, ids in by_length(rows, X).items():
            for i, r in zip(ids, self._many(stack_rows(X, ids, n), fs, [rows[i].fc for i in ids])):
                out[i] = r
        return out

    def verify_iq(self, iq, fs, fc):
        return self._many(iq[None, :], fs, [fc])[0]

    def _many(self, X, fs, fcs):
        y, fy, h, turn = search(X, fs)
        sps = fy / RATE
        per = [[] for _ in fcs]
        if len(h.row):
            n = 1 + math.ceil(vdl2.HEADER_BITS / 3)
            s = d8psk.samples(y, h.row, h.at + int(round(15 * sps)), n, sps)
            bits = change_bits(s, turn)[:, : vdl2.HEADER_BITS] ^ vdl2.scrambler(vdl2.HEADER_BITS)
            for k in range(len(h.row)):
                length, fixed = vdl2.header(bits[k])
                if length < 64 or length > vdl2.MAX_BITS:
                    continue
                nd, _, nc = vdl2.layout(length)
                sym = math.ceil((vdl2.HEADER_BITS + 8 * (nd + nc)) / 3)
                per[int(h.row[k])].append({"at": int(h.at[k]), "rho2": float(h.rho2[k]), "turn": float(turn[k]), "length": length, "fixed": fixed, "symbols": sym,
                                           "log10_p": log10_hit(float(h.rho2[k]), fixed)})
        out = []
        for b, fc in enumerate(fcs):
            size = {"n": max(float(h.windows[b]), 1.0)}
            q = per[b]
            if not q:
                out.append(self.result(None, evidence="no unique word with a header behind it", events=[], search=size, handoff={"_hits": []}))
                continue
            ev = [span_event(max(x["at"] / fy - 5 / RATE, 0.0), min((x["at"] + (16 + x["symbols"]) * sps) / fy, len(X[b]) / fs), fc + x["turn"] * RATE / (2 * np.pi), CHANNEL_HZ, "burst",
                             log10_p=x["log10_p"]) for x in q]
            pfa = self.bound_events(ev, size)
            best = max(q, key=lambda x: x["rho2"])
            meas = {"channel_mhz": round(fc / 1e6, 4), "bursts": len(q), "carrier_offset_hz": round(best["turn"] * RATE / (2 * np.pi)), "word_match": round(best["rho2"], 3),
                    "headers_corrected": sum(x["fixed"] for x in q)}
            out.append(self.result(pfa, score=len(q), evidence=f"{len(q)} VDL2 bursts: unique word (explains {100 * best['rho2']:.0f} % of its symbols) and header, log10 Pfa {pfa:.1f}",
                                   measurements=meas, handoff={"_hits": [dict(x, y=y, row=b, sps=sps, fy=fy) for x in q]}, events=ev, search=size))
        return out


def change_bits(s: np.ndarray, turn: np.ndarray) -> np.ndarray:
    """(H, 3 (n - 1)) bits of the phase changes between n samples a symbol apart."""
    d = s[:, 1:] * np.conj(s[:, :-1]) * np.exp(-1j * np.asarray(turn))[:, None]
    k = np.round(np.angle(d) / (np.pi / 4)).astype(int) % 8
    g = vdl2.GRAY[k]
    return np.stack([(g >> 2) & 1, (g >> 1) & 1, g & 1], axis=-1).reshape(len(s), -1).astype(np.uint8)


def settle_turn(s: np.ndarray, turn: float) -> float:
    """The carrier offset of one burst from all its symbols: what is left of the phase changes after the nearest multiple of 45 degrees, averaged (weak symbols count less)."""
    for _ in range(2):
        d = s[1:] * np.conj(s[:-1]) * np.exp(-1j * turn)
        r = d * np.exp(-0.25j * np.pi * np.round(np.angle(d) / (np.pi / 4)))
        turn += float(np.angle(r.sum()))
    return turn


VERIFIER = Vdl2Verifier()
