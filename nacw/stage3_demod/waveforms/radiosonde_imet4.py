"""iMet packets: the CRC-16 of each.

The packets come from stage 2, each placed and chosen by its start and stop bits before its check was looked at, so a check is tried once a packet. Integrity: 16 bits each (stage 2 asks for one of them; the ladder takes the better of the two figures and never adds them), net of which of the
packets passed; the start character, the kind and the start and stop bits are not counted. One packet is 16 bits and does not confirm; two of different content do (24 net bits), and these sondes
send two every second. A packet sent again with the same octets is one check (2026-12-28: core.events.distinct).
A packet whose contents are one repeated value is not looked at (stage 2).
Read: packets by kind, bit rate, channel. The position, the time, the measurements and what an attached instrument says stay in the packets: none is read or returned. The format has no encryption.
Sources: nacw/core/fec/imet.py.
"""
from __future__ import annotations

import time
from collections import Counter
from dataclasses import replace

import numpy as np

from ...core.events import copies, distinct
from ...core.fec import imet as fr
from ...core.types import DemodResult, Payload
from ...stage2_verify.waveforms import radiosonde_imet4 as s2
from ..base import Demodulator, usable_handoff

WAVEFORM_ID = s2.WAVEFORM_ID


class Imet4(Demodulator):
    """iMet packets with a valid CRC-16."""

    waveform_id = WAVEFORM_ID
    name = "InterMet iMet-4 radiosonde (Bell 202 packets)"
    bandwidth_hz = s2.VERIFIER.bandwidth_hz
    oversample = s2.VERIFIER.oversample
    centre_rule = s2.VERIFIER.centre_rule
    min_duration_s = s2.VERIFIER.min_duration_s
    integrity = "CRC-16 (0x1021 from 0x1D0F) of each packet, tried once a packet: 16 bits each net of the choice among the packets; header and framing are not counted; two packets of different content confirm"
    open_fields = ("packets", "packets_ok", "kinds", "bit_rate_hz", "channel_mhz")
    encryption = "none: the format of these sondes has none"
    sources = s2.VERIFIER.sources
    evidence_form = "events"
    names_variant = True               # the record holds other makers' sondes too
    occupied_hz = s2.OCCUPIED_HZ
    rows_native = True
    row_bytes_factor = s2.VERIFIER.row_bytes_factor

    def check_events(self, events, search):
        return super().check_events(distinct(events), search)

    def demod_rows(self, X, fs, rows):
        t0 = time.time()
        vs = [row.ver if usable_handoff(row.ver, row.fc, fs) is not None and "_packets" in row.ver.handoff else None for row in rows]
        miss = [i for i, v in enumerate(vs) if v is None]
        if miss:
            for i, v in zip(miss, s2.VERIFIER.verify_rows([X[i] for i in miss], fs, [rows[i] for i in miss])):
                vs[i] = v
        out = [self._result(v, row.fc) for v, row in zip(vs, rows)]
        for d in out:
            d.seconds = (time.time() - t0) / max(len(rows), 1)
        return out

    def demod_iq(self, iq, fs, fc, ver=None):
        from ...core.types import StageRow
        return self.demod_rows([iq], fs, [StageRow(None, fc, 0.0, len(iq), ver=ver)])[0]

    def _result(self, v, fc):
        got = v.handoff.get("_packets", [])
        d = DemodResult(WAVEFORM_ID, attempted=True)
        if not got:
            d.evidence = "no iMet packet"
            return d
        good = [(h, e) for h, e in got if h["ok"]]
        d.n_tried, d.n_ok = len(got), len(good)
        d.events = [replace(e, bits=16.0, log10_p=None, stats={}) for h, e in good]
        d.search = {"tried": len(got) - copies(d.events)}
        d.integrity_bits, d.ok, d.weak = self.check_events(d.events, d.search)
        kinds = Counter(fr.KINDS[h["kind"]] for h, _ in good)
        d.fields = {"packets": len(got), "packets_ok": len(good), "kinds": dict(sorted(kinds.items())), "bit_rate_hz": fr.BAUD,
                    "channel_mhz": round((fc + float(np.median([h["carrier"] for h, _ in got]))) / 1e6, 3)}
        d.evidence = (f"{len(good)} of {len(got)} iMet packets pass the CRC-16" + (": " + ", ".join(f"{k} x{n}" for k, n in d.fields["kinds"].items()) if good else "")
                      + f"; {d.integrity_bits:.0f} integrity bits")
        d.depth, d.variant = "D2" if d.ok else "D1", "iMet"
        if d.ok:
            d.payload, d.encryption = Payload.CLEAR, self.encryption
        return d


DEMODULATOR = Imet4()
