"""LTE-V2X sidelink (C-V2X, PC5): the control block of each subframe the verifier found, and the broadcast block of a synchronisation subframe.

What is decoded: SCI format 1 (32 bits, CRC-16; TS 36.212 5.4.3) and MasterInformationBlock-SL-V2X (48 bits, CRC-16; 5.4.1). What comes out: how many passed, the modulation and coding
indices, the resource blocks of the shared channel (from its reference symbols), the sub-channel arithmetic that fits every control block, the carrier's width where a broadcast block says
it. THE SHARED CHANNEL IS NOT DECODED: it carries what vehicles say of themselves. Its scrambling and its bits are not touched; neither the CRC values, nor identities (of layer 2, of
synchronisation), nor any decoded word leave the function.

Confirmation. A CRC-16 is 16 bits, less than the library's 24. Each control block was LOCATED by its four reference symbols, a test of its own that is independent of the coded bits, so a
passed block counts in the joint form (nacw/stage3_demod/base.py): 16 bits (one check a place: the phase alternative is chosen by the decoder's metric before the CRC is computed) plus the
reference symbols' term, net of log2 of the ways to choose the blocks among all places searched. lte_downlink gets there otherwise (its broadcast block's three antenna masks and the
repeated identity); here several senders and changing words give several independent blocks. A word counts ONCE however often it is repeated: a unit that repeats one allocation, or a
recording that repeats itself, adds nothing. Constant words (the all-zero word passes a CRC that starts from zero) are refused.
"""
from __future__ import annotations

import time
from collections import Counter

from ...core.lte import sidelink as S
from ...core.types import DemodResult, Event, OutOfSpan, Payload
from ...stage2_verify.waveforms import cv2x_pc5 as s2
from ..base import Demodulator, joint_from, joint_term, usable_handoff

WAVEFORM_ID = s2.WAVEFORM_ID
ENCRYPTION = "none on the control and broadcast blocks; the shared channel (signed messages of IEEE 1609.2) is not decoded, by design"
MODULATION = {2: "QPSK", 4: "16QAM", 6: "64QAM"}


def demod_band(iq, fs: float, fc: float, band: float, handoff: dict | None = None, spans=None) -> DemodResult:
    res = handoff["_search"] if handoff is not None and "_search" in handoff else s2.search(iq, fs, fc, band, spans)
    return demod_found([(res, fc)])[0]


def demod_found(searches: list) -> list:
    """[(what a band's search found, its centre)] -> one result each. The blocks of all bands are decoded together, and what comes of a band is its own."""
    t0 = time.time()
    of = {kind: [(i, f) for i, (res, _) in enumerate(searches) for f in res.found if f.kind == kind] for kind in ("control", "sync")}
    word = {id(f): r for (_, f), r in zip(of["control"], S.decode_controls([f for _, f in of["control"]]))}
    word.update({id(f): r for (_, f), r in zip(of["sync"], S.decode_broadcasts([f for _, f in of["sync"]]))})
    passed = [f for _, f in of["control"] if word[id(f)] is not None]
    width = {id(f): w for f, (w, _) in zip(passed, S.shared_widths([(f, word[id(f)][1]) for f in passed]))}
    out = [_result(res, fc, word, width) for res, fc in searches]
    for d in out:
        d.seconds = (time.time() - t0) / len(out)
    return out


def _result(res, fc: float, word: dict, width: dict) -> DemodResult:
    d = DemodResult(WAVEFORM_ID, attempted=True, ok=False, payload=Payload.NOT_ATTEMPTED, encryption=ENCRYPTION, variant="LTE-V2X")
    fe, events, words, blocks, tried, rb = res.fe, [], {}, [], len(res.found), []
    for f in res.found:
        if word[id(f)] is None:
            continue
        bits, own = word[id(f)][0], f.rb
        if f.kind == "control":
            w = width[id(f)]
            blocks.append((bits, w, S.place_hz(fe, f)[0] / 180e3))
            own = 2 + w if w else f.rb
            rb.append(w)
        else:
            d.fields["channel_rb"] = S.broadcast_bandwidth(bits)
        g = words.setdefault((f.kind, bits.tobytes()), len(words))              # which blocks say the same: a number, in this process
        lo = S.place_hz(fe, f)[0]
        events.append(Event(f.t0, f.t0 + S.ON_AIR_S, fc + lo, fc + lo + 12 * own * S.SCS, kind=f.kind, log10_p=f.log10_p, bits=16.0, group=g, stats={"check_tries": 1, "rb": own}))
    d.events, d.search = events, {"windows": res.n, "tried": tried}
    d.n_ok, d.n_tried = len(events), tried
    d.integrity_bits, d.ok, d.weak = DEMODULATOR.check_events(events, d.search)
    n_ctl = sum(e.kind == "control" for e in events)
    d.fields.update(control_blocks=n_ctl, broadcast_blocks=len(events) - n_ctl, distinct_words=len(words), subframes_found=len(res.found))
    if blocks:
        pools = S.pools(blocks)
        d.fields["shared_channel_rb"] = dict(sorted(Counter(w for w in rb if w).items()))
        d.fields["shared_channel_matches"] = sum(1 for w in rb if w)
        d.fields["pools"] = [{"subchannels": n, "subchannel_rb": q} for n, q in pools]
        if pools:
            mcs = [Counter(S.sci_fields(a, n)["mcs"] for a, _, _ in blocks) for n in sorted({n for n, _ in pools})]
            if all(m == mcs[0] for m in mcs):                                   # (the place of the field depends on the number of sub-channels)
                d.fields["mcs"] = dict(sorted(mcs[0].items()))
                d.fields["modulation"] = sorted({MODULATION[S.modulation_order(m)] for m in mcs[0]})
    if d.ok:
        d.depth, d.payload = "D2", Payload.CLEAR                                # of the control and broadcast blocks, as lte_downlink says it of a cell's system information
    d.evidence = (f"C-V2X sidelink: {n_ctl} control block(s) and {len(events) - n_ctl} broadcast block(s) with a valid CRC-16 of {tried} found, {len(words)} different, "
                  f"{d.fields.get('shared_channel_matches', 0)} with the shared channel their CRC predicts; {d.integrity_bits:.1f} integrity bits net" if events
                  else f"no valid control or broadcast block of {tried} found")
    return d


class Cv2x(Demodulator):
    """Control and broadcast blocks of the sidelink; the shared channel is not decoded."""

    waveform_id = WAVEFORM_ID
    name = "C-V2X sidelink (SCI format 1 and MIB-SL-V2X; shared channel not decoded)"
    bandwidth_hz = s2.VERIFIER.bandwidth_hz
    oversample = s2.VERIFIER.oversample
    centre_rule = "box"
    min_snr_db = s2.VERIFIER.min_snr_db
    min_duration_s = s2.VERIFIER.min_duration_s
    cost = 3.0
    integrity = "CRC-16 of each control block (SCI format 1) and broadcast block, on subframes located by their reference symbols (joint form); each different word once"
    open_fields = ("control_blocks", "broadcast_blocks", "shared_channel_rb", "pools", "mcs", "modulation", "channel_rb")
    encryption = ENCRYPTION
    sources = s2.SOURCES
    evidence_form = "events"
    joint_form = True

    def check_events(self, events, search):
        """The joint form over the different words among these blocks, each by its best block."""
        best: dict = {}
        for e in events:
            if e.group not in best or joint_term(e) > joint_term(best[e.group]):
                best[e.group] = e
        if not best:
            return 0.0, False, False
        return joint_from(list(best.values()), search.get("windows", len(best)), search.get("tried", len(best))), True, False

    rows_native = True

    def demod_rows(self, X, fs, rows):
        """demod_iq of every row: the searches that are still to be made in one call, then the blocks of all rows in one."""
        hs = [usable_handoff(r.ver, r.fc, fs) for r in rows]
        res = [h.get("_search") if h else None for h in hs]
        go = [i for i, r in enumerate(res) if r is None]
        xs = [X[i][: int(rows[i].n_valid or len(X[i]))] for i in go]
        for i, r in zip(go, s2.search_many([(x, fs, min(self.bandwidth_hz, 0.9 * fs), None) for x in xs]) if go else []):
            res[i] = r
        return demod_found([(r, row.fc) for r, row in zip(res, rows)]) if rows else []

    def demod_many(self, ems, vers=None):
        """demod() of each emission. Device engine: the verified ones' searches come with the verifier's results, and the blocks of all emissions are decoded in one call."""
        from ...core.lte import rows as R
        vers = list(vers) if vers is not None else [None] * len(ems)
        if not R.device_engine() or len(ems) <= 1:
            return [self.demod(em, v) for em, v in zip(ems, vers)]
        return R.guarded_many(self, "demod_many", len(ems), lambda: self._demod_many_device(ems, vers), lambda i: self.demod(ems[i], vers[i]))

    def _demod_many_device(self, ems, vers):
        out: list = [None] * len(ems)
        held = []
        for i, (em, v) in enumerate(zip(ems, vers)):
            h = None if v is None or em.snr_db is not None and em.snr_db < self.min_snr_db else usable_handoff(v, em.fc, float(v.handoff.get("fs_hz", 0.0)))
            if h is None or "_search" not in h or "_t0_s" not in h:
                out[i] = self.demod(em, v)
            else:
                held.append((i, em, h))
        for (i, em, h), r in zip(held, demod_found([(h["_search"], em.fc) for _, em, h in held]) if held else []):
            r.fields.setdefault("fc_hz", em.fc)
            out[i] = self.place(r, em.fc, h["_t0_s"], h["_n"], float(h["fs_hz"]))
        return out

    def demod_iq(self, iq, fs, fc, ver=None):
        h = usable_handoff(ver, fc, fs)
        return demod_band(iq, fs, fc, (h or {}).get("band_hz", min(self.bandwidth_hz, 0.9 * fs)), h)

    def demod(self, em, ver=None):
        """The verifier's cut and its search when it verified, else a search of our own."""
        t_start = time.time()
        if em.snr_db is not None and em.snr_db < self.min_snr_db:
            return DemodResult(self.waveform_id, attempted=False, evidence=f"skipped (SNR {em.snr_db:.0f} dB)")
        try:
            iq, fs, ts, band = s2.cut(em, self.oversample)
        except OutOfSpan:
            return DemodResult(self.waveform_id, attempted=False, evidence="band outside the source")
        ts = float(ts or 0.0)
        try:
            r = demod_band(iq, fs, em.fc, band, usable_handoff(ver, em.fc, fs), s2.cut_spans(em, ts, len(iq), fs))
        except Exception as ex:  # noqa: BLE001
            r = self.error_result(ex)
        r.fields.setdefault("fc_hz", em.fc)
        self.place(r, em.fc, ts, len(iq), fs)
        r.seconds = time.time() - t_start
        return r


DEMODULATOR = Cv2x()
