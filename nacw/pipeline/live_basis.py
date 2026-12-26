"""What a box's label rests on in the live loop (phase 19L): the box itself, a carrier that is on all the time, or only its channel.

A ledger label carries the level its *entry* proved. For a station or a cell that is the box's level too: it sends all the time, and the box lies in its band. For
packets it is not: "confirmed" says that such packets were decoded on this channel at some time, not that one is in this box. `basis` says which, in the words of
every annotation (core.annotation.BASES):

  * `decoded_here`: the box's own samples passed a demodulator (`status` own_decode);
  * `packet_here`: a search of the channel found one of the entry's packets in it;
  * `emitter_piece`: the entry is an always-on emitter, or a licensed carrier, and at least half of the box lies in its own band;
  * `channel_entry`: nothing in the box was looked at, or nothing of the entry's was found in it: the entry's evidence is another moment's.

The packets a search finds are also used to put labels right: a box that holds a packet of one entry, and had been given the label of another entry of the channel in whose
favour nothing was found in the box, takes the label of the packet's. As in file mode a packet labels a box only when it covers 0.3 of the box's width
(boxes.BAND_COVER_MIN) and fills a quarter of its time (Intake._holds)."""
from __future__ import annotations

import time
from collections import deque

import numpy as np

from ..core import registry
from ..core.ble.le_phy import ADV_AA
from ..core.types import Level
from .boxes import BAND_COVER_MIN
from .confidence import CANDIDATE_CONF_CAP
from .emitters import ALWAYS

SAMPLES, PACKET, CARRIER, CHANNEL = "decoded_here", "packet_here", "emitter_piece", "channel_entry"      # of core.annotation.BASES
TIME_MIN = 0.25                    # of the box that packets must fill
REMEMBER = 50000                   # boxes whose packets are remembered


def _of_links(packets: list) -> list:
    """Of the packets a search for LE data lists, those of its links: two different PDUs of one access address imply one CRCInit. The search lists every candidate: advertising
    packets at 1 Msym/s, which are bluetooth_le's, and on a busy advertising channel dozens of chance addresses inside their payloads."""
    pdus: dict = {}
    for x in packets:
        p = (x.stats or {}).get("packet")
        if p is not None and p.crc_init is not None and (x.group != ADV_AA or x.f_hi - x.f_lo > 1.5e6):
            pdus.setdefault((x.group, p.crc_init), {}).setdefault(p.extra.get("pdu"), []).append(x)
    return [x for same in pdus.values() if len(same) >= 2 for xs in same.values() for x in xs]


def of_place(es: list, f_lo: float, f_hi: float) -> str:
    """The basis these entries give a box over [f_lo, f_hi] by its place alone."""
    part = 0.0
    for e in es:
        if e.waveform_id in ALWAYS or e.carrier:
            c, w = e.carrier or e.channel or (0.0, 0.0)
            part += max(0.0, min(f_hi, c + 0.5 * w) - max(f_lo, c - 0.5 * w))
    return CARRIER if part >= 0.5 * (f_hi - f_lo) else CHANNEL


class LiveBasis:
    """The part of LiveClassifier that knows what each box's label rests on (mixed into it; module docstring)."""

    def _init_basis(self) -> None:
        self._frames: dict[str, deque] = {}                # look -> [(first start, last end, ids, starts, ends, lower edges, upper edges, row, bin)] of the frames still held
        self._held_in: dict[int, tuple] = {}               # detection -> (entry, share of its time its packets fill)
        self._packets_in: dict[int, dict] = {}             # detection -> {entry: the best share of its time that entry's packets fill} (live_names)
        self._packets_by: dict[int, set] = {}              # detection -> the entries of packets sent during it inside its band, narrower than it
        self.basis_s = 0.0
        for k in ("boxes_with_packets", "boxes_moved"):
            self.stats.setdefault(k, 0)

    def _basis_frame(self, dets: list) -> None:
        """Remember a frame's boxes for the searches that will read its signal. Not those whose times had to be measured again (ARGUS's time-only snippets drop the detector's):
        whose burst such a time is is a guess where several cross the box's band, and packets put into boxes by it were wrong more often than right."""
        for look in {d.look for d in dets}:
            ds = [d for d in dets if d.look == look and d.source is not None and not d.parent and not d.meta.get("times_measured")]
            if not ds:
                continue
            q = self._frames.setdefault(look, deque())
            t0, t1 = np.array([d.t0 for d in ds]), np.array([d.end for d in ds])
            q.append((float(t0.min()), float(t1.max()), np.array([d.det_id for d in ds]), t0, t1, np.array([d.f_lo for d in ds]), np.array([d.f_hi for d in ds]), ds[0].row_s, ds[0].bin_hz))
            while q and self.cfg.iq_horizon_s is not None and q[0][1] < self.now - self.cfg.iq_horizon_s:
                q.popleft()

    def _basis_packets(self, w: str, found: list) -> None:
        """The packets of verified channels [(channel, view, stream time of its source, packets)]: which boxes hold them?"""
        t = time.perf_counter()
        for c, view, st0, packets in found:
            e = self.ledger.entries.get(c.eid)
            if w == "bluetooth_le_data":
                packets = _of_links(packets)
            if e is None or not packets or c.last is None or e.waveform_id != w:
                continue
            at = st0 + view.w0
            a, b = np.array([x.t0 for x in packets]) + at, np.array([x.t1 for x in packets]) + at
            half = 0.5 * float(getattr(registry.verifier(w), "bandwidth_hz", 0.0) or 0.0)
            least = self.ledger.tol.channel_min_frac * 2.0 * half if half >= 2.5e6 else 0.0      # inside a Wi-Fi channel others hop: a narrow box during its frame is not its
            lo, hi = max(c.fc - half, min(x.f_lo for x in packets)), min(c.fc + half, max(x.f_hi for x in packets))
            into: list = []
            for f0, f1, ids, t0, t1, blo, bhi, row, df in self._frames.get(c.last.look, ()):
                if f0 > b.max() or f1 < a.min():
                    continue
                big = np.flatnonzero((blo <= lo + df) & (bhi >= hi - df) & (hi - lo < BAND_COVER_MIN * (bhi - blo)))
                for i in ids[big[((np.minimum(t1[big][:, None], b[None, :]) - np.maximum(t0[big][:, None], a[None, :])) >= 0.5 * (b - a)[None, :]).any(axis=1)]].tolist():
                    self._packets_by.setdefault(i, set()).add(e.eid)
                    self._name_ask.add(i)
                    into.append(i)
                k = np.flatnonzero((np.minimum(bhi + df, hi) - np.maximum(blo - df, lo) >= BAND_COVER_MIN * (bhi - blo)) & (np.minimum(bhi, hi) > np.maximum(blo, lo))
                                   & (bhi - blo >= least))
                if not len(k):
                    continue
                on = np.clip(np.minimum(t1[k][:, None] + row, b[None, :]) - np.maximum(t0[k][:, None] - row, a[None, :]), 0.0, None).sum(axis=1) / np.maximum(t1[k] - t0[k], 1e-9)
                for i, share in zip(ids[k[on >= TIME_MIN]].tolist(), on[on >= TIME_MIN].tolist()):
                    self._basis_holds(i, e, min(share, 1.0))
                    into.append(i)
            self._tight_packets(e, w, packets, at, into)
        self.basis_s += time.perf_counter() - t

    def _basis_holds(self, i: int, e, share: float) -> None:
        """Detection i holds packets of entry e that fill this share of it."""
        mine = self._packets_in.setdefault(i, {})
        mine[e.eid] = max(mine.get(e.eid, 0.0), share)
        self._name_ask.add(i)
        was = self._held_in.get(i)
        if was is not None and was[0] != e.eid and was[1] >= share:
            return
        if was is None:
            self.stats["boxes_with_packets"] += 1
            if len(self._held_in) >= REMEMBER:
                for k in list(self._held_in)[: REMEMBER // 10]:
                    del self._held_in[k]
                    self._packets_in.pop(k, None)
                    self._packets_by.pop(k, None)
        self._held_in[i] = (e.eid, share)
        lab = self.labels.get(i)
        if lab is None or lab.status == "own_decode" or e.level < Level.VERIFIED:
            return
        if lab.status == "pending" and lab.explained_by[:1] != [e.eid] and lab.entry_level == "detected":
            return                                         # it waits for searches of its own: they, or `_fold_packets`, answer
        if lab.explained_by[:1] != [e.eid]:
            old = self.ledger.entries.get(lab.explained_by[0]) if lab.explained_by else None
            if old is not None and i in (m := self._members.get(old.eid, [])):
                m.remove(i)
            lab.label, lab.status, lab.entry_level = "~" + e.label, "explained" if e.state != "pending" else "pending", e.level.name.lower()
            lab.confidence, lab.explained_by, lab.library_entry, lab.coresident = min(e.confidence, CANDIDATE_CONF_CAP), [e.eid], e.library_entry, []
            if e.state == "pending":
                self._members.setdefault(e.eid, []).append(i)
            self.stats["boxes_moved"] += 1
        self._guess_moved.append(i)

    def basis(self, i: int, f_lo: float, f_hi: float) -> str:
        """What the label of detection i, a box over [f_lo, f_hi], rests on ('' below verified)."""
        lab = self.label_of(i)
        if lab is None:
            return ""
        if lab.status == "own_decode":
            return SAMPLES
        es = [self.ledger.entries[x] for x in lab.explained_by if x in self.ledger.entries]
        if not es or es[0].level < Level.VERIFIED:
            return ""
        if any(x in lab.explained_by for x in self._packets_in.get(i, ())):
            return PACKET
        return of_place(es, f_lo, f_hi)


__all__ = ["CARRIER", "CHANNEL", "LiveBasis", "PACKET", "SAMPLES", "of_place"]
