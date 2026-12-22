"""LTE uplink: what can be read of a UE's SC-FDMA bursts without the grant. The ceiling is VERIFIED.

Stage-3 demodulator. From the verifier's search (the handoff, no second search) or its own call of
`stage2_verify.waveforms.lte_ul.search` when it runs alone, it reports what was measured and recovers the physical
symbols of the strongest PUSCH subframe:

  * per subframe: time, allocation (RBs, lowest / highest subcarrier frequency), DM-RS sequence group u and base
    sequence v of each slot, cyclic shift of each slot (relative to the CP timing), group hopping (two slots of one
    subframe on different groups), the PCI mod 30 the group implies (u = (PCI + Delta_ss) mod 30, Delta_ss = 0 assumed,
    group hopping off), the subcarrier-grid offset mod 15 kHz (the LTE half-subcarrier shift shows as 2.5 / 7.5 /
    12.5 kHz on the 100 kHz raster when the receiver's frequency is right);
  * D1: the channel of each slot from its DM-RS (cyclic shift removed, 4 taps kept), the data symbols next to it
    equalised and IDFT-de-spread (TS 36.211 5.3.3 inverted), and the data constellation named (QPSK .. 256QAM: the
    lowest order whose decision EVM is below half its own half minimum distance).

No integrity check is readable: the PUSCH transport block (CRC-24A, turbo) needs the uplink grant (the DCI on the
downlink PDCCH, scrambled by the UE's C-RNTI) and the PUSCH scrambling sequence (c_init = n_RNTI 2^14 + q 2^13 +
floor(n_s / 2) 2^9 + N_ID_cell); PRACH has no CRC. So `ok` is always False, `integrity_bits` 0, the payload is not
attempted and the encryption indicator is "not read" (user data is ciphered at PDCP, above the PHY, which carries no
indicator). Depth D1 when the symbols were de-spread, else none (measurements only).
Events (phase 5F): none, no check passes (`events` = [], `search` = {"tried": the slot pairs tested}); the
verifier's events are the evidence.
"""
from __future__ import annotations

import time

import numpy as np

from ...core.lte import uplink as U
from ...core.lte import uplink_rx as rx
from ...core.types import DemodResult, OutOfSpan, Payload
from ...stage2_verify.waveforms import lte_ul as s2
from ..base import Demodulator, usable_handoff

WAVEFORM_ID = s2.WAVEFORM_ID
ENCRYPTION = ("not read: the PUSCH payload needs the uplink grant (DCI on the downlink PDCCH) and the UE's C-RNTI "
              "(scrambling), and user data is ciphered at PDCP above the PHY, which carries no indicator")


def despread_subframe(res: U.PuschSearch, det: dict) -> dict:
    """D1 of one detected subframe: both slots equalised from their DM-RS and de-spread; the constellation."""
    fe, hyp = res.fe, res.hyp
    out, snrs = [], []
    for sl in det["slots"]:
        h = sl["hyp"]
        b, s, k0, M = int(hyp.b[h]), int(hyp.s[h]), int(hyp.k0[h]), int(hyp.M[h])
        j = sl["label"]
        r = U.base_sequence(j // 2, j % 2, M)
        data = (s - 2, s - 1, s + 1, s + 2)
        k0 = rx.refine_allocation(fe, b, data, k0, M)
        n_cs = rx.cyclic_shift_of(fe, b, s, k0, r)
        sl["k0_refined"], sl["n_cs_refined"] = k0, n_cs
        d = rx.slot_symbols(fe, b, s, data, k0, M, r, n_cs=n_cs)
        if d is not None:
            out.append(d.reshape(-1))
            snrs.append(rx.allocation_snr_db(fe, b, data, k0, M))
    if not out:
        return {"modulation": "unknown"}
    return rx.modulation_of(np.concatenate(out), float(np.mean(snrs)))


def demod_band(iq, fs: float, fc: float, band: float, handoff: dict | None = None, pcis=(), spans=None) -> DemodResult:
    t0 = time.time()
    if handoff is not None and "_search" in handoff:
        res = handoff["_search"]
    else:
        res = s2.search(iq, fs, fc, band, pci_hint=list(pcis) or None, spans=spans)
    d = DemodResult(WAVEFORM_ID, attempted=True, ok=False, integrity_bits=0.0, payload=Payload.NOT_ATTEMPTED,
                    encryption=ENCRYPTION, variant="LTE")
    f = s2.measurements(res, fc, None, pcis)
    f["log10_pfa"] = round(res.log10_pfa, 1)
    if res.best:
        best = res.best[0]
        f["n_rb"] = best["n_rb"]
        f["u_seen"] = sorted({x["u"] for x in (res.detections or res.best)} | {x.get("u_slot1", x["u"]) for x in res.best})
        f["n_rb_seen"] = sorted({x["n_rb"] for x in (res.detections or res.best)})
        if res.log10_pfa <= -4.0:
            f.update(despread_subframe(res, best))
            d.depth = "D1" if f.get("modulation", "unknown") != "unknown" else ""
    d.fields = f
    d.n_tried = int(res.pairs_tested)
    d.events, d.search = [], {"tried": d.n_tried}                  # no check passes: nothing to list
    if res.best and res.log10_pfa <= -4.0:
        d.evidence = (f"LTE PUSCH: {f.get('subframes_detected', 0)} subframe(s), {f['n_rb_seen']} RB, DM-RS group(s) "
                      f"{f.get('dmrs_groups')}" + (f" (PCI mod 30 = {f['pci_mod_30']})" if "pci_mod_30" in f else ", group hopping")
                      + f", data {f.get('modulation', 'unknown')}; no check readable without the grant (VERIFIED is the ceiling)")
    else:
        d.evidence = f"no LTE PUSCH DM-RS pair (log10 Pfa {res.log10_pfa:.1f})"
    d.seconds = time.time() - t0
    return d


class LteUl(Demodulator):
    """LTE uplink measurements and D1 de-spreading (no readable check: never confirms)."""

    waveform_id = WAVEFORM_ID
    name = "LTE uplink (PUSCH DM-RS, de-spread data; no check without the grant)"
    bandwidth_hz = s2.VERIFIER.bandwidth_hz
    oversample = s2.VERIFIER.oversample
    centre_rule = "box"
    min_snr_db = s2.VERIFIER.min_snr_db
    cost = 3.0
    integrity = "none readable: PUSCH CRC-24A / turbo needs the grant and the C-RNTI; PRACH has no CRC"
    open_fields = ("subframes_detected", "n_rb", "allocations", "dmrs_groups", "pci_mod_30", "group_hopping", "n_cs",
                   "grid_offset_hz", "grid_class", "modulation")
    encryption = ENCRYPTION
    sources = s2.VERIFIER.sources
    evidence_form = "events"          # no check passes (VERIFIED is the ceiling): an empty event list

    def demod_many(self, ems, vers=None):
        """demod() of each emission (phase 8F2: it runs on the verified ones only and reads the verifier's search; its
        D1 de-spreading of a few slots stays per emission), so the verifier's batched verify_many is what the grouped
        ladder uses for this waveform."""
        vers = list(vers) if vers is not None else [None] * len(ems)
        return [self.demod(em, v) for em, v in zip(ems, vers)]

    def demod_iq(self, iq, fs, fc, ver=None):
        h = usable_handoff(ver, fc, fs)
        band = (h or {}).get("band_hz", min(self.bandwidth_hz, 0.9 * fs))
        return demod_band(iq, fs, fc, band, h)

    def demod(self, em, ver=None):
        """The verifier's cut (box plus margins), its search when it verified, else a search of our own."""
        t_start = time.time()
        if em.snr_db is not None and em.snr_db < self.min_snr_db:
            return DemodResult(self.waveform_id, attempted=False, evidence=f"skipped (SNR {em.snr_db:.0f} dB)")
        try:
            iq, fs, ts, band = s2.cut(em, self.oversample)
        except OutOfSpan:
            return DemodResult(self.waveform_id, attempted=False, evidence="band outside the source")
        h = usable_handoff(ver, em.fc, fs)
        cells = s2.dl_cells(em, None, "lte")
        try:
            r = demod_band(iq, fs, em.fc, band, h, [c["pci"] for c in cells],
                           s2.cut_spans(em, float(ts or 0.0), len(iq), fs))
        except Exception as ex:  # noqa: BLE001
            r = DemodResult(self.waveform_id, attempted=True, evidence=f"error {type(ex).__name__}: {str(ex)[:80]}")
        r.fields.setdefault("fc_hz", em.fc)
        self.place(r, em.fc, float(ts or 0.0), len(iq), fs)
        r.seconds = time.time() - t_start
        return r


DEMODULATOR = LteUl()
