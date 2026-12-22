"""FLEX: frame information word (cycle / frame) and block 0 after Sync 2 (BIW, address words -> capcodes).

Stage-3 demodulator of FLEX pagers. It takes the Sync-1 hits of the verifier (stage2_verify/waveforms/flex.py: front
end, bit phase, polarity, mode, the DC and outer level measured on the sync) and, without searching again:

  * reads the 32-bit frame information word 80 bits after the A word (1600 bit/s 2-level), in the DATA convention
    (the complement of the sync bits, multimon-ng demod_flex.c: sync bit = sym < 2, data bit = sym > 1) and LSB first
    (read_2fsk shifts each bit in at the top); BCH(31,21) + even parity uncorrected, then the 4-bit checksum (the
    nibbles of bits 0-19 plus bit 20 sum to 0xF), cycle (bits 4-7), frame (bits 8-14), fix3 (bits 15-20);
  * skips Sync 2 (25 ms at the data rate) and slices the data at the rate and levels the mode code names
    (1600 / 3200 sym/s, 2 or 4 levels; 4-level: bit a = the upper half, bit b = an inner level, threshold 2/3 of the
    outer level), symbol timing refined by the eye energy over block 0 (not by any check);
  * de-interleaves the phases (1600/2: A; 1600/4: A, B; 3200/2: A, C; 3200/4: A, B, C, D; at 3200 sym/s even symbols
    carry A / B and odd ones C / D) and the blocks (block b, word w, bit i is data bit 256 b + 8 i + w of its phase:
    8 words of 32 bits sent bit by bit across the words), and checks every word by BCH(31,21) + parity;
  * reads each phase's block information word (word 0: checksum, address start bits 8-9 + 1, vector start bits 10-15)
    and the short addresses between them (capcode = word - 0x8000). Blocks are decoded up to the end of the address
    field (block 0 at least); vector and message words are not read: message content is not retained.

Integrity: FIW 11 + 4 bits (BCH + parity, checksum), BIW 11 + 4, any other word 11 bits, each only when it passes
uncorrected; the all-0 / all-1 words (the idle fill on air, and what a constant tone produces) are neither tried nor
counted.
Phase 6B round 2, the joint form (nacw/stage3_demod/base.py; several checks per located packet:
nacw/core/joint_packets.py): ONE packet is a frame, located by the verifier's Sync-1 hit (a 64-bit window within 6
errors of one of 10 patterns, 5 mode codes x 2 polarities: p = 10 V(64, 6) / 2^64 = 10^HIT_LOG10_P = 10^-10.35,
-log2 p = 34.37) at its bit phase and polarity; every word is read at the place the hit fixes (the block timing
refinement uses the eye energy, never a check). j words passing among the n_f read in the frame (FIW and the block
words of every phase): c = their bits (15 / 15 / 11), m = C(n_f, j). K frames among the N windows of the verifier's
search (64-bit windows x 8 phases, search["windows"]):
    sum over frames (sum c - log2 C(n_f, j) + 34.37) - log2 C(N, K)  bits.
ONE frame: FIW and the 8 words of block 0 (1600/2) is 107 + 34.37 - log2 N, 128.2 at N = 9136 (the test
transmitter's 0.75 s case), 121.8 at N = 7.7e5 (a 60 s capture); the FIW alone in a frame of n_f = 9 words read is
15 - log2 9 + 34.37 - log2 N: 33.0 at N = 9136, 26.6 at N = 7.7e5 (24 is reached up to n_f = 56 at 60 s), where the
integrity form gave 15 - log2 9 = 11.8. Round 3, the floor of the stage-3 base (JOINT_MIN_CHECK_BITS = 16): a FIW
alone (15 - log2 n_f < 16) gets no sync term and counts as before, 11.8 here, VERIFIED at most; a FIW and one more word
of its frame (42.0) or two block words (38.0) pass the floor.
Events (phase 5F): one per word that passes, with its bits (15 FIW, 15 BIW, 11), the FIW over its 32 bits, a block
word over its 160 ms block (the words of a block are interleaved bit by bit across it), on the frame's carrier;
group = its frame, stats["check_tries"] = n_f, the hit's sync term (log10_p) on the frame's first passing word only
(the FIW when it passed); search = {"tried": the words read, "windows": N}; check_events: the joint form per frame
(joint_packets), ok with >= 11 bits.
Payload: FLEX has no encryption indicator -> Payload.UNKNOWN, "no indicator in the protocol; message content not
retained".
Legacy defect fixed here: the old decoder read the FIW in the sync polarity and MSB first, so its cycle / frame were
the complement of the true fields read backwards and the nibble checksum (reported, not required) passed by chance
(1 in 16); on air both 929.616 and 931.062 MHz now give checksum 0xF and cycle 12 (the minute of the hour / 4).
Sources: multimon-ng demod_flex.c, gen_flex.c, bch.c (commit 4b396ad): bit order and polarity, FIW / BIW / vector
layouts, Sync 2 = 25 ms, the phase and block interleave (read_data index ((c >> 5) & ~7) | (c & 7)), capcode =
address word - 0x8000, BCH(31,21) over GF(2^5) x^5 + x^2 + 1 (the POCSAG generator 0x769) with the first bit sent as
the highest-degree coefficient, even parity in bit 31.
"""
from __future__ import annotations

import time

import numpy as np

from ...core.backend import to_host, xp_of
from ...core.dsp import fsk_rows as fr
from ...core.fec.bch import bch3121_check
from ...core.events import span_event
from ...core.joint_packets import joint_packets
from ...core.types import DemodResult, Payload
from ...stage2_verify.waveforms import flex as s2
from ..base import Demodulator, integrity_bits, integrity_from, usable_handoff  # noqa: F401

WAVEFORM_ID = s2.WAVEFORM_ID
FLEX_MARKER = s2.FLEX_MARKER
FLEX_MODES = s2.FLEX_MODES
PHASE_WORDS = 88
MAX_FRAMES = 4                      # frames decoded per band
BLOCK_BITS = 256                    # per phase: 8 words x 32 bits
MODE_PHASES = {(1600, 2): "A", (1600, 4): "AB", (3200, 2): "AC", (3200, 4): "ABCD"}
SLICE_THRESHOLD = 2.0 / 3.0         # multimon-ng SLICE_THRESHOLD
_W32 = (1 << np.arange(31, -1, -1, dtype=np.uint64)).astype(np.uint64)
_I21 = (1 << np.arange(21, dtype=np.uint64)).astype(np.uint64)


def flex_checksum_ok(v: int) -> bool:
    """FIW / BIW / vector checksum: the nibbles of bits 0-19 plus bit 20 sum to 0xF (mod 16)."""
    return ((sum((v >> s) & 0xF for s in (0, 4, 8, 12, 16)) + ((v >> 20) & 1)) & 0xF) == 0xF


def flex_words(bits: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(n, 32) data bits in arrival order -> (cw32 as the POCSAG-convention integer: the first bit is the MSB, for
    bch3121_check; info: the 21 information bits, first bit = bit 0, as multimon-ng stores them)."""
    b = bits.astype(np.uint64)
    return (b * _W32[None, :]).sum(axis=1), (b[:, :21] * _I21[None, :]).sum(axis=1)


def _sym_means(f, n0: float, spsd: float, n_sym: int, offsets) -> np.ndarray:
    """Mean of f over the middle half of n_sym symbol periods starting at n0 + k spsd + offset, for every offset:
    host (len(offsets), n_sym), NaN where a symbol runs past the record."""
    xp = xp_of(f)
    N = int(f.shape[-1])
    w0, w1 = int(spsd // 4), int(round(spsd - spsd // 4))
    base = xp.asarray(np.floor(n0 + np.arange(n_sym) * spsd).astype(np.int64))
    o = xp.asarray(np.asarray(offsets, dtype=np.int64))[:, None, None]
    idx = base[None, :, None] + o + xp.arange(w0, w1)[None, None, :]
    ok = (idx >= 0) & (idx < N)
    v = xp.where(ok, f[xp.clip(idx, 0, N - 1)], 0).astype(xp.float64)
    m = v.sum(axis=-1) / xp.maximum(ok.sum(axis=-1), 1)
    return to_host(xp.where(ok.all(axis=-1), m, np.nan))


def _phase_streams(a: np.ndarray, b: np.ndarray, sym_rate: int, levels: int) -> dict[str, np.ndarray]:
    """Per-phase data bits indexed by the block bit counter."""
    if sym_rate == 1600:
        st = {"A": a, "B": b}
    else:
        st = {"A": a[0::2], "B": b[0::2], "C": a[1::2], "D": b[1::2]}
    return {p: st[p] for p in MODE_PHASES[(sym_rate, levels)]}


def _data_place(fs: float, h: dict) -> tuple[float, float, int]:
    """(first data sample after Sync 2, samples per data symbol, symbols per 160 ms block) of a hit's frame."""
    R = h["sym_rate"]
    return ((h["sym"] + s2.SYNC2_OFFSET) * h["sps"] + h["phase"] + s2.SYNC2_S * fs, fs / R, BLOCK_BITS * (R // 1600))


def _offsets(spsd: float) -> np.ndarray:
    return np.arange(-int(spsd // 2), int(spsd // 2) + 1)


class _FrameReads:
    """What _decode_frame reads of one frame's samples: the FIW's soft bits, the eye energy of block 0 at every timing
    offset (-inf where a symbol leaves the record) and the data symbols of the first blocks."""

    def __init__(self, fe, h):
        self.fe, self.h = fe, h

    def fiw(self) -> np.ndarray:
        h = self.h
        return s2.soft_at(s2.phases_soft(self.fe.f, h["sps"], h["step"]), [h["row"]], [h["sym"] + s2.FIW_OFFSET], 32)[0]

    def energy(self) -> np.ndarray:
        n0, spsd, per_block = _data_place(self.fe.fs, self.h)
        m0 = _sym_means(self.fe.f, n0, spsd, per_block, _offsets(spsd))
        ok = np.isfinite(m0).all(axis=1)
        if not ok.any():
            return np.full(len(m0), -np.inf)
        return np.where(ok, np.nanmean((m0 - self.h["dc_hz"]) ** 2, axis=1), -np.inf)

    def symbols(self, off: int, n_blocks: int, n_max: int) -> np.ndarray:
        n0, spsd, per_block = _data_place(self.fe.fs, self.h)
        return _sym_means(self.fe.f, n0 + off, spsd, n_blocks * per_block, [0])[0]


class _ReadAhead(_FrameReads):
    """_FrameReads of a frame of a device batch, read ahead in two transfers for every frame of the call (frames_of)."""

    def __init__(self, fiw, energy, symbols):
        self._fiw, self._energy, self._symbols = fiw, energy, symbols

    def fiw(self):
        return self._fiw

    def energy(self):
        return self._energy

    def symbols(self, off, n_blocks, n_max):
        return self._symbols[: n_max // 11 * n_blocks]


def _timing(energy: np.ndarray, fs: float, n: int, h: dict) -> tuple[int, int] | None:
    """(timing offset, blocks in the record) from the eye energies; None when no offset keeps block 0 in the record."""
    if not np.isfinite(energy).any():
        return None
    n0, spsd, per_block = _data_place(fs, h)
    off = int(_offsets(spsd)[int(np.argmax(energy))])
    return off, min(11, int((n - (n0 + off)) // spsd) // per_block)


def _decode_frame(fe, h: dict, reads: _FrameReads | None = None) -> dict:
    """FIW + blocks of one Sync-1 hit. Returns the frame record with its integrity counts."""
    reads = reads or _FrameReads(fe, h)
    sgn = -1.0 if h["inverted"] else 1.0                     # u = sgn (soft - dc): sync bit = u > 0, data bit a = u < 0
    dc, lvl = h["dc_hz"], h["level_hz"]
    fr = {"t_s": round(h["sample"] / fe.fs, 4), "mode": h["mode"], "a_word": h["a_word"], "inverted": h["inverted"],
          "fiw_ok": False, "words_ok": 0, "words_tried": 0, "constant_words": 0, "blocks": 0, "phases": {},
          "_bits": 0.0, "_tried": 0, "_ok": 0, "_events": []}
    fiw = reads.fiw()
    if np.all(np.isfinite(fiw)):
        bits = (sgn * (fiw - dc) < 0).astype(np.uint8)[None, :]
        cw, info = flex_words(bits)
        cw, v = int(cw[0]), int(info[0])
        fr["_tried"] += 1
        bch = bch3121_check(cw)
        ck = flex_checksum_ok(v)
        fr.update({"fiw_bch_ok": bch, "checksum_ok": ck})
        if bch and ck:
            fr.update({"fiw_ok": True, "cycle": (v >> 4) & 0xF, "frame": (v >> 8) & 0x7F, "fix3": (v >> 15) & 0x3F})
            fr["_bits"] += 15.0
            fr["_ok"] += 1
            a = (h["sym"] + s2.FIW_OFFSET) * h["sps"] + h["phase"]
            fr["_events"].append((a, a + 32 * h["sps"], "FIW", 15.0))
    # ---- data after Sync 2 at the mode's rate and levels
    R, L = h["sym_rate"], h["levels"]
    n0, spsd, per_block = _data_place(fe.fs, h)
    tm = _timing(reads.energy(), fe.fs, int(fe.n), h)
    if tm is None:
        return fr
    off, blocks_avail = tm
    fr["timing_offset_samples"] = off
    if blocks_avail < 1:
        return fr

    def slice_blocks(nb: int):
        m = reads.symbols(off, nb, 11 * per_block)
        u = sgn * (m - dc)
        a = (u < 0).astype(np.uint8)
        if L == 4:
            outer = np.abs(u[np.abs(u) >= SLICE_THRESHOLD * lvl])
            o = float(np.median(outer)) if len(outer) >= 16 else lvl
            b = (np.abs(u) < SLICE_THRESHOLD * o).astype(np.uint8)
        else:
            b = np.zeros_like(a)
        return _phase_streams(a, b, R, L)

    def words_of(stream: np.ndarray, blk: int) -> np.ndarray:
        return stream[BLOCK_BITS * blk: BLOCK_BITS * (blk + 1)].reshape(32, 8).T          # (8 words, 32 bits)

    streams = slice_blocks(1)
    need = 1
    biws = {}
    for p, st in streams.items():
        w = words_of(st, 0)
        cw, info = flex_words(w[:1])
        biw, cw0 = int(info[0]), int(cw[0])
        if cw0 not in (0, 0xFFFFFFFF) and bch3121_check(cw0) and flex_checksum_ok(biw):
            ao, vo = ((biw >> 8) & 3) + 1, (biw >> 10) & 0x3F
            biws[p] = (biw, ao, vo)
            if ao <= vo and vo + (vo - ao) <= PHASE_WORDS:
                need = max(need, (vo - 1) // 8 + 1)
    nb = min(need, blocks_avail)
    if nb > 1:
        streams = slice_blocks(nb)
    fr["blocks"] = nb
    for p, st in streams.items():
        w = np.concatenate([words_of(st, blk) for blk in range(nb)])
        cw, info = flex_words(w)
        caps, longw = [], []
        rec = {}
        for i, (c, v) in enumerate(zip(cw.tolist(), info.tolist())):
            if c in (0, 0xFFFFFFFF):
                fr["constant_words"] += 1
                continue
            fr["_tried"] += 1
            fr["words_tried"] += 1
            if not bch3121_check(c):
                continue
            if i == 0:
                if not flex_checksum_ok(v):
                    continue                          # a BIW whose checksum fails is a failed word
                fr["_bits"] += 4.0
            fr["_bits"] += 11.0
            fr["_ok"] += 1
            fr["words_ok"] += 1
            blk = i // 8                              # word i of the phase lies in block i // 8, interleaved across it
            a = n0 + off + blk * per_block * spsd
            fr["_events"].append((a, a + per_block * spsd, "BIW" if i == 0 else "block word", 15.0 if i == 0 else 11.0))
            if p in biws:
                _, ao, vo = biws[p]
                if ao <= i < vo:
                    if 0x8001 <= v <= 0x1E0000:
                        caps.append(v - 0x8000)           # short address
                    else:
                        longw.append(f"{v:06X}")          # a word of a long (two-word) address: reported raw
        if p in biws:
            biw, ao, vo = biws[p]
            rec = {"biw": f"{biw:06X}", "address_start": ao, "vector_start": vo, "capcodes": caps}
            if longw:
                rec["long_address_words"] = longw
        fr["phases"][p] = rec
    return fr


def decode_flex(y, fs: float, handoff: dict | None = None, fc: float = 0.0, reads: list | None = None) -> DemodResult:
    """FLEX frames: from the verifier's Sync-1 hits (handoff) or a fresh stage-2 search. Every word that passes is one
    event (its bits, its span, the frame's carrier at fc + the measured offset). `reads`: the frames' samples when the
    caller has read them (demod_rows)."""
    t0 = time.time()
    d = DemodResult(WAVEFORM_ID)
    if handoff is not None and "_front_end" in handoff:
        fe, hits, n_win = handoff["_front_end"], handoff.get("hits", []), int(handoff.get("windows", 1))
    else:
        fe = s2.front_end(y, fs)
        hits, n_win = s2.search(fe)
    d.fields["carrier_offset_hz"] = round(fe.f_off)
    frames = [_decode_frame(fe, h, reads[i] if reads else None) for i, h in enumerate(hits[:MAX_FRAMES])]
    events = []
    for fi, (h, f) in enumerate(zip(hits, frames)):
        fh = fc + s2.hit_offset_hz(fe, h)
        for i, (a, b, kind, wb) in enumerate(f.pop("_events")):
            a = min(max(int(round(a)), 0), int(fe.n))
            b = min(max(int(round(b)), a + 1), max(int(fe.n), a + 1))
            # one packet = this frame: its group, the words read in it, the hit's sync term on its first passing word
            # (the FIW when it passed) only
            events.append(span_event(a / fe.fs, b / fe.fs, fh, s2.OCCUPIED_HZ, kind, bits=wb, group=fi,
                                     log10_p=s2.HIT_LOG10_P if i == 0 else None,
                                     stats={"check_tries": int(f["_tried"])}))
    n_tried = sum(f.pop("_tried") for f in frames)
    n_ok = sum(f.pop("_ok") for f in frames)
    for f in frames:
        f.pop("_bits")
    d.n_ok, d.n_tried = n_ok, n_tried
    d.events, d.search = events, {"tried": n_tried, "windows": max(int(n_win), 1)}
    # the joint form per frame (module docstring), ok with >= 11 bits: the band and any subset alike
    d.integrity_bits, ok, d.weak = DEMODULATOR.check_events(events, d.search)
    caps = sorted({c for f in frames for ph in f["phases"].values() for c in ph.get("capcodes", [])})
    d.fields.update({"frames": frames, "capcodes": caps[:24]})
    fiw = next((f for f in frames if f["fiw_ok"]), None)
    d.ok = ok
    if d.ok:
        f0 = fiw or frames[0]
        d.variant = f"FLEX {f0['mode']}"
        words_ok = sum(f["words_ok"] for f in frames)
        d.evidence = (f"FLEX A={f0['a_word']} ({f0['mode']})"
                      + (f": FIW passes BCH + checksum, cycle {fiw['cycle']} frame {fiw['frame']}" if fiw else ": FIW fails")
                      + f"; {words_ok}/{sum(f['words_tried'] for f in frames)} block words pass BCH(31,21) + parity uncorrected"
                      + (f", capcodes {', '.join(str(c) for c in caps[:4])}" if caps else "")
                      + f"; {d.integrity_bits:.0f} integrity bits")
        d.payload = Payload.UNKNOWN
        d.encryption = "no indicator in the protocol; message content not retained"
        d.depth = "D3" if (fiw or caps) else "D2"
    else:
        d.depth = "D1" if hits else ""
        d.evidence = ((f"{len(hits)} sync 1; FIW {'passes' if fiw else 'fails'}, "
                       f"{sum(f['words_ok'] for f in frames)}/{sum(f['words_tried'] for f in frames)} block words pass: "
                       f"{d.integrity_bits:.0f} integrity bits") if hits else "no FLEX sync 1")
    d.seconds = time.time() - t0
    return d


class Flex(fr.DeviceDemodRows, Demodulator):
    """FLEX paging: frame information word and block 0 (BIW, addresses)."""

    waveform_id = WAVEFORM_ID
    name = "FLEX paging"
    bandwidth_hz = s2.VERIFIER.bandwidth_hz
    oversample = s2.VERIFIER.oversample
    centre_rule = s2.VERIFIER.centre_rule
    min_snr_db = 6.0
    integrity = ("BCH(31,21) + even parity uncorrected on the FIW (+ its 4-bit checksum) and on every word of block 0 (and "
                 "of the blocks holding the address field), 11 bits per passing word (+4 for a FIW / BIW checksum), net of "
                 "log2 C(read, passed) in its frame, with the frame's Sync-1 term (34.37 bits) once, net of log2 "
                 "C(windows, frames) (the joint form); constant all-0 / all-1 words excluded")
    open_fields = ("carrier_offset_hz", "frames", "capcodes")
    encryption = "no indicator in the protocol: payload UNKNOWN, vector / message words are not decoded or retained"
    sources = ("multimon-ng demod_flex.c, gen_flex.c, bch.c (4b396ad)", "ITU-R M.584-2 Annex 2")
    evidence_form = "events"            # one event per word that passes BCH(31,21) + parity (FIW / BIW with checksum)
    joint_form = True                   # per frame, its Sync-1 term once (module docstring, core.joint_packets)
    OK_MIN_BITS = 11.0

    def check_events(self, events, search):
        """The joint form over these words grouped by frame (core.joint_packets: per frame sum c - log2 C(n_f, j) and
        its Sync-1 term once, net of log2 C(N, frames), N = search["windows"]); ok with at least OK_MIN_BITS."""
        if not events:
            return 0.0, False, False
        bits = joint_packets(events, search.get("windows", len(events)), search.get("tried", len(events)))
        return bits, bits >= self.OK_MIN_BITS, False

    stage2 = s2.VERIFIER

    def frames_of(self, batch, hs):
        fl = [(i, h["_row"], x) for i, h in enumerate(hs) for x in h.get("hits", [])[:MAX_FRAMES]]
        out: list = [[] for _ in hs]
        if not fl:
            return out
        row = np.array([r for _, r, _ in fl], dtype=np.int64)
        n0, spsd, per = (np.array(v) for v in zip(*[_data_place(batch.fs, x) for _, _, x in fl]))
        s = batch.memo["soft"]
        fiw, en = fr.fetch(s.windows(row, [x["row"] for _, _, x in fl], [x["sym"] + s2.FIW_OFFSET for _, _, x in fl], 32),
                           fr.symbol_means(batch, row, n0, spsd, per, dc=np.array([x["dc_hz"] for _, _, x in fl]), half=(spsd // 2).astype(np.int64)))
        en = [e[: 2 * int(sp // 2) + 1] for e, sp in zip(en, spsd)]
        tm = [_timing(e, batch.fs, int(batch.n[r]), x) for e, (_, r, x) in zip(en, fl)]
        go = [k for k, t in enumerate(tm) if t is not None and t[1] >= 1]
        sym: dict = {}
        if go:                                          # every block in the record: the address field's length is not known yet
            v = fr.fetch(fr.symbol_means(batch, row[go], n0[go] + [tm[k][0] for k in go], spsd[go], [tm[k][1] * per[k] for k in go]))[0]
            sym = dict(zip(go, v))
        for k, (i, _, _) in enumerate(fl):
            out[i].append(_ReadAhead(fiw[k].astype(np.float64), en[k], sym.get(k)))
        return out

    def decode(self, iq, fs, handoff, fc, data):
        return decode_flex(iq, fs, handoff, fc=fc, reads=data)

    def demod_iq(self, iq, fs, fc, ver=None):
        return self.demod_row(iq, fs, fc, ver)


DEMODULATOR = Flex()
