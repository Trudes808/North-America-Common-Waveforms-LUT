"""LMS-6 blocks: Viterbi decoding, then the Reed-Solomon codeword behind the marker.

A block is decoded where its marker puts it and only when all of it lies in the record (867 ms). Integrity: the 256 bits of the codeword's 32 parity octets less log2 V(255, e) for the e octets that were
corrected and less the choice of e (17): 256 without an error, 41 with sixteen; one try a block, blocks charged by the integrity form. The marker is not counted. One block confirms; a block sent again is one
check (2026-12-28).
Every constant word is a codeword of this code (its length is the field's), zeros among them: a block needs MIN_VALUES different octets after correction, and there are 87 to 117 in received ones.
Inside the blocks run the sonde's own frames, 223 octets that begin with 24 54 00 00 and end in a CRC-16: they are counted where the check holds, and add nothing to the integrity.
Read: blocks, frames, octets corrected, bit rate, channel. The sonde's number, position, time and measurements are not read or returned. The format has no encryption.
Sources: nacw/core/fec/ccsds.py; the frame's first octets and its CRC (0x1021 from 0): one source (rs1729/RS, as the catalogue has it), and right in 19 of 19 frames of a received recording.
"""
from __future__ import annotations

import math
import time
from dataclasses import replace

import numpy as np

from ...core.backend import to_host, xp_of
from ...core.dsp import fm_sync
from ...core.events import copies, distinct
from ...core.fec import ccsds
from ...core.fec.crc import crc16_ccitt_false
from ...core.fec.viterbi_batch import viterbi_batch
from ...core.types import DemodResult, Payload
from ...stage2_verify.waveforms import radiosonde_lms6 as s2
from ..base import Demodulator, usable_handoff

WAVEFORM_ID = s2.WAVEFORM_ID
HALF_HZ = 5.5e3
MIN_VALUES = 32
HEAD, FRAME = bytes([0x24, 0x54, 0, 0]), 223
CLOCKS = np.arange(-12, 13) * 50e-6            # clock errors looked at by the size of the soft bits alone (one source has a variant 460 ppm slow)
TAIL = 12                                      # coded bits behind the block, for the end of the trace back


def block_bits(fixed: int) -> float:
    """Check bits of a codeword with `fixed` octets corrected."""
    if not fixed:
        return 256.0 - math.log2(17)
    return 256.0 - math.log2(17) - math.log2(sum(math.comb(255, i) * 255 ** i for i in range(fixed + 1)))


def soft_blocks(x, fs: float, hits: list[dict]) -> list:
    """(soft coded bits from the marker to the end of the block and TAIL beyond, bit rate), or None where the block is not whole."""
    xp = xp_of(x)
    dc = float(np.median([h["dc"] for h in hits]))
    t = xp.arange(x.shape[0], dtype=xp.float64) / fs
    b = fm_sync.symbols((x * xp.exp(-2j * math.pi * dc * t)).astype(xp.complex64)[None, :], fs, s2.BAUD, HALF_HZ)
    n, out = s2.BLOCK + TAIL, []
    k = np.arange(n)
    for h in hits:
        at = (h["bit"] + 32 + (k - 32)[None, :] * (1 + CLOCKS[:, None])) * b.sps
        whole = np.floor(at).astype(np.int64)
        ok = (whole >= 0) & (whole < b.f.shape[1] - 1)
        if not ok[len(CLOCKS) // 2, : n - TAIL - 1].all():
            out.append(None)
            continue
        j, w = xp.asarray(np.clip(whole, 0, b.f.shape[1] - 2)), xp.asarray((at - whole).astype(np.float32))
        v = xp.where(xp.asarray(ok), b.f[0][j] * (1 - w) + b.f[0][j + 1] * w - np.float32(h["dc"] - dc), 0) / np.float32(h["unit"])
        c = int(np.argmax(np.round(to_host(xp.abs(v).mean(axis=1)), 5) - 1e-5 * np.abs(np.arange(len(CLOCKS)) - len(CLOCKS) // 2)))
        out.append((v[c], s2.BAUD / (1 + float(CLOCKS[c]))))
    return out


def frames_in(blocks: list[tuple[float, np.ndarray]]) -> int:
    """Frames with a valid check in the data of blocks that follow one another; blocks: (where one begins, its octets)."""
    n, run, last = 0, b"", None
    for at, o in [*blocks, (math.inf, None)]:
        if last is not None and abs(at - last - s2.PERIOD) > 4:
            i = run.find(HEAD)
            while i >= 0:
                p = run[i: i + FRAME]
                ok = len(p) == FRAME and crc16_ccitt_false(p[:-2], init=0) == p[-2] << 8 | p[-1]
                n += ok
                i = run.find(HEAD, i + (FRAME if ok else 1))
            run = b""
        if o is not None:
            run += o[: ccsds.DATA].tobytes()
            last = at
    return n


class Lms6(Demodulator):
    """LMS-6 blocks to their Reed-Solomon codeword."""

    waveform_id = WAVEFORM_ID
    name = "Lockheed Martin LMS-6 radiosonde, 403 MHz"
    bandwidth_hz = s2.VERIFIER.bandwidth_hz
    oversample = s2.VERIFIER.oversample
    centre_rule = s2.VERIFIER.centre_rule
    min_duration_s = 0.87
    integrity = ("Reed-Solomon (255, 223) with octets least significant bit first: 256 bits less the words within the octets corrected (41 bits with all sixteen), one try a block; a word of fewer than "
                 f"{MIN_VALUES} different octets is none (constants are codewords)")
    open_fields = ("blocks", "blocks_whole", "blocks_ok", "frames", "octets_corrected", "bit_rate_hz", "channel_mhz")
    encryption = "none: the format of these sondes has none"
    sources = s2.VERIFIER.sources
    evidence_form = "events"
    names_variant = True               # the record holds other makers' sondes too
    occupied_hz = s2.OCCUPIED_HZ
    rows_native = True
    row_bytes_factor = s2.VERIFIER.row_bytes_factor

    def check_events(self, events, search):
        return super().check_events(distinct(sorted(events, key=lambda e: e.bits)), search)

    def demod_rows(self, X, fs, rows):
        t0 = time.time()
        vs = [row.ver if usable_handoff(row.ver, row.fc, fs) is not None and "_blocks" in row.ver.handoff else None for row in rows]
        miss = [i for i, v in enumerate(vs) if v is None]
        if miss:
            for i, v in zip(miss, s2.VERIFIER.verify_rows([X[i] for i in miss], fs, [rows[i] for i in miss])):
                vs[i] = v
        out = [self._result(X[r][: int(row.n_valid)] if row.n_valid else X[r], fs, v, row.fc) for r, (v, row) in enumerate(zip(vs, rows))]
        for d in out:
            d.seconds = (time.time() - t0) / max(len(rows), 1)
        return out

    def demod_iq(self, iq, fs, fc, ver=None):
        from ...core.types import StageRow
        return self.demod_rows([iq], fs, [StageRow(None, fc, 0.0, len(iq), ver=ver)])[0]

    def _result(self, x, fs, v, fc):
        got = v.handoff.get("_blocks", [])
        d = DemodResult(WAVEFORM_ID, attempted=True)
        if not got:
            d.evidence = "no LMS-6 block"
            return d
        soft = soft_blocks(x, fs, [h for h, _ in got])
        whole = [i for i, s in enumerate(soft) if s is not None]
        good, fixed, rates = [], 0, []
        if whole:
            xp = xp_of(x)
            llr = -xp.stack([soft[i][0] for i in whole])                          # positive: 0
            llr[:, 1::2] *= -1                                                   # the second output is inverted
            bits = to_host(viterbi_batch(llr, K=ccsds.K, gens=ccsds.GENS, start_zero=False)[0])
            octets, n = ccsds.correct(np.packbits(bits[:, 32: 32 + 8 * ccsds.N], axis=1, bitorder="little"))
            for i, o, e in zip(whole, octets, n):
                if e >= 0 and len(np.unique(o)) >= MIN_VALUES:
                    good.append((i, o, int(e)))
                    fixed += int(e)
                    rates.append(soft[i][1])
        d.n_tried, d.n_ok = len(whole), len(good)
        d.events = [replace(got[i][1], bits=block_bits(e), log10_p=None, group=hash(o.tobytes()), stats={"corrected": e}) for i, o, e in good]
        d.search = {"tried": max(len(whole) - copies(d.events), 1)}
        d.integrity_bits, d.ok, d.weak = self.check_events(d.events, d.search)
        frames = frames_in([(got[i][0]["bit"], o) for i, o, _ in good])
        d.fields = {"blocks": len(got), "blocks_whole": len(whole), "blocks_ok": len(good), "frames": frames, "octets_corrected": fixed,
                    "channel_mhz": round((fc + float(np.median([h["dc"] for h, _ in got]))) / 1e6, 3)}
        if rates:
            d.fields["bit_rate_hz"] = round(float(np.median(rates)), 1)
        d.evidence = f"{len(good)} of {len(whole)} whole LMS-6 blocks are Reed-Solomon codewords ({fixed} octets corrected), {frames} sonde frames in them; {d.integrity_bits:.0f} integrity bits"
        d.depth, d.variant = "D2" if d.ok else "D1", "LMS-6"
        if d.ok:
            d.payload, d.encryption = Payload.CLEAR, self.encryption
        return d


DEMODULATOR = Lms6()
