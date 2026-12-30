"""RS41 frames: Reed-Solomon correction, and the CRC-16 of each block.

The frames come from stage 2 with their place and carrier; the band is filtered again about that carrier. Whole frames are tried as received and, where a block fails, after Reed-Solomon
correction; of a frame cut off by the record's ends the whole blocks are tried as received.
Integrity: 16 bits for each block that passes, net of the choice among the blocks tried in that frame and of the two tries (as received, corrected); then the integrity form over the frames. The
sync word is not counted, nor is the code's own redundancy, so that two blocks are needed (32 bits before the choices): 24 net bits confirm. Nothing that is constant counts: a block of one
repeated octet, the filler (17 zeros), a codeword of one value.
A block that comes again with the same octets, in this frame or in another, is one check (2026-12-28): Event.group holds a hash of each block of a frame that passed, in memory only.
Read: frames, blocks by kind, octets corrected, bit rate, channel. The frame's number, the sonde's identity, its position and every measurement stay in the blocks: they are not read and not
returned. The format of these sondes has no encryption.
Sources: nacw/core/fec/rs41.py.
"""
from __future__ import annotations

import math
import time
from collections import Counter
from dataclasses import replace

import numpy as np

from ...core.backend import to_host, xp_of
from ...core.dsp import fm_sync
from ...core.fec import rs41 as fr
from ...core.types import DemodResult, Payload
from ...stage2_verify.waveforms import radiosonde_rs41 as s2
from ..base import Demodulator, usable_handoff

WAVEFORM_ID = s2.WAVEFORM_ID
HALF_HZ = 4.0e3                            # about the frame's own carrier
CLOCKS = np.arange(-4, 5) * 25e-6          # clock errors looked at, by the size of the soft bits alone: no check is tried for it


def frame_net_bits(passed: int, tried: int, tries: int) -> float:
    """Check bits of one frame, net of which of its blocks passed and of the forms it was tried in."""
    return 16.0 * passed - math.log2(math.comb(max(tried, passed), passed)) - math.log2(tries) if passed else 0.0


def soft_frames(x, fs: float, hits: list[dict]) -> list[tuple[np.ndarray, float]]:
    """(soft bits of the frame, NaN outside the record; bit rate) of each hit of one row."""
    xp = xp_of(x)
    t = xp.arange(x.shape[0], dtype=xp.float64) / fs
    by: dict[int, list[int]] = {}
    for i, h in enumerate(hits):                                                  # one filtering for the frames of one carrier
        by.setdefault(int(round(h["dc"] / 200.0)), []).append(i)
    out: list = [None] * len(hits)
    for q, ids in by.items():
        b = fm_sync.symbols((x * xp.exp(-2j * math.pi * 200.0 * q * t)).astype(xp.complex64)[None, :], fs, s2.BAUD, HALF_HZ)
        for i in ids:
            h, n = hits[i], 8 * hits[i]["n"]
            anchor = 8 * min(h["words"]) + 32                                     # the clock turns about the word that was found
            k = np.arange(n)
            at = (h["bit"] + anchor + (k - anchor)[None, :] * (1 + CLOCKS[:, None])) * b.sps
            whole = np.floor(at).astype(np.int64)
            ok = (whole >= 0) & (whole < b.f.shape[1] - 1)
            j, w = xp.asarray(np.clip(whole, 0, b.f.shape[1] - 2)), xp.asarray((at - whole).astype(np.float32))
            v = to_host(b.f[0][j] * (1 - w) + b.f[0][j + 1] * w)
            v = np.where(ok, (v - (h["dc"] - 200.0 * q)) / h["unit"], np.nan)
            open_ = np.nanmean(np.abs(v), axis=1) if ok.any() else np.zeros(len(CLOCKS))
            c = int(np.argmax(np.round(open_, 6) - 1e-6 * np.abs(np.arange(len(CLOCKS)) - len(CLOCKS) // 2)))
            out[i] = v[c], s2.BAUD / (1 + float(CLOCKS[c]))
    return out


class RS41(Demodulator):
    """RS41 frames to the check of each block."""

    waveform_id = WAVEFORM_ID
    name = "Vaisala RS41 radiosonde"
    bandwidth_hz = s2.VERIFIER.bandwidth_hz
    oversample = s2.VERIFIER.oversample
    centre_rule = s2.VERIFIER.centre_rule
    min_duration_s = s2.VERIFIER.min_duration_s
    integrity = ("CRC-16 (0x1021 from ones) of each block, as received or after RS(255, 231) correction: 16 bits a block net of the choice among the frame's blocks and of the two tries; the sync word "
                 "and the parity are not counted; constant blocks count nothing; two blocks of different content confirm")
    open_fields = ("frames", "frames_ok", "frames_whole", "blocks", "octets_corrected", "frame_octets", "bit_rate_hz", "channel_mhz")
    encryption = "none: the format of these sondes has none"
    sources = s2.VERIFIER.sources
    evidence_form = "events"
    names_variant = True               # the record holds other makers' sondes too: the verified signature says which this is
    occupied_hz = s2.OCCUPIED_HZ
    rows_native = True
    row_bytes_factor = s2.VERIFIER.row_bytes_factor

    def check_events(self, events, search):
        """The integrity form over the frames, each by the blocks no frame before it had."""
        seen, new = set(), []
        for e in sorted(events, key=lambda e: -e.bits):
            words = set(e.group) - seen
            seen |= words
            bits = frame_net_bits(len(words), e.stats["tried"] - (len(e.group) - len(words)), e.stats["tries"])
            if bits > 0:
                new.append(replace(e, bits=bits))
        return super().check_events(new, search)

    def demod_rows(self, X, fs, rows):
        t0 = time.time()
        vs = [row.ver if usable_handoff(row.ver, row.fc, fs) is not None and "_frames" in row.ver.handoff else None for row in rows]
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
        got = v.handoff.get("_frames", [])
        d = DemodResult(WAVEFORM_ID, attempted=True)
        if not got:
            d.evidence = "no RS41 frame"
            return d
        kinds, fixed, whole, rates, events = Counter(), 0, 0, [], []
        for (h, e), (soft, rate) in zip(got, soft_frames(x, fs, [h for h, _ in got])):
            octets = np.isfinite(soft).reshape(-1, 8).all(axis=1)
            raw = np.packbits((np.nan_to_num(soft) > 0).reshape(-1, 8), axis=1, bitorder="little")[:, 0] ^ np.frombuffer((fr.MASK * 9)[: h["n"]], dtype=np.uint8)
            good, tried = fr.blocks(raw, octets)
            tries, n_fix, read = 1, 0, raw
            if octets.all():
                whole += 1
                better, n_err = fr.correct(raw[None, :])
                if (n_err > 0).any():                                             # a second try, and paid for whether or not it helps
                    tries = 2
                    g2, t2 = fr.blocks(better[0], octets)
                    if len(g2) > len(good):
                        good, tried, n_fix, read = g2, t2, int(np.maximum(n_err[0], 0).sum()), better[0]
            bits = frame_net_bits(len(good), tried, tries)
            if bits <= 0:
                continue
            words = tuple(hash(bytes(read[p: p + n + 2])) for p, _, n in good)
            kinds.update(fr.KINDS[k] for _, k, _ in good)
            fixed += n_fix
            rates.append(rate)
            events.append(replace(e, bits=bits, log10_p=None, group=words, stats={"blocks": len(good), "tried": tried, "tries": tries}))
        d.n_tried, d.n_ok, d.events = len(got), len(events), events
        d.search = {"tried": len(got)}
        d.integrity_bits, d.ok, d.weak = self.check_events(events, d.search)
        d.fields = {"frames": len(got), "frames_ok": len(events), "frames_whole": whole, "blocks": dict(sorted(kinds.items())), "octets_corrected": fixed,
                    "frame_octets": {str(k): n for k, n in sorted(Counter(h["n"] for h, _ in got if h["typed"]).items())}, "channel_mhz": round((fc + float(np.median([h["dc"] for h, _ in got]))) / 1e6, 3)}
        if rates:
            d.fields["bit_rate_hz"] = round(float(np.median(rates)), 1)
        n = sum(kinds.values())
        d.evidence = (f"{len(events)} of {len(got)} RS41 frames ({whole} whole) with {n} blocks that pass the CRC-16" + (": " + ", ".join(f"{k} x{c}" for k, c in d.fields["blocks"].items()) if n else "")
                      + f"; {fixed} octets corrected; {d.integrity_bits:.0f} integrity bits")
        d.depth, d.variant = "D2" if d.ok else "D1", "RS41"
        if d.ok:
            d.payload, d.encryption = Payload.CLEAR, self.encryption
        return d


DEMODULATOR = RS41()
