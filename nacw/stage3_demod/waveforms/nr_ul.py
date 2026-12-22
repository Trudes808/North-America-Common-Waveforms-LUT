"""5G NR uplink: what can be read of a UE's PUSCH slots without the grant. The ceiling is VERIFIED.

Stage-3 demodulator. From the verifier's search (the handoff, no second search) or its own call of
`stage2_verify.waveforms.nr_ul.search` when it runs alone, it reports what was measured and, for DFT-s-OFDM,
recovers the physical symbols of the strongest slot:

  * per slot: time, SCS, waveform (DFT-s-OFDM when a low-PAPR sequence sits on the comb, else CP-OFDM), DM-RS
    offsets in the slot, allocation (RBs, lowest / highest subcarrier frequency), DM-RS sequence group (DFT-s-OFDM:
    u = n_ID mod 30, the cell id unless nPUSCH-Identity is configured), the subcarrier-grid offset;
  * D1 (DFT-s-OFDM): the channel from the comb DM-RS (4 taps kept, interpolated across the comb), the data symbols
    next to it equalised and de-spread (TS 38.211 6.3.1.4 inverted), the constellation named. A CP-OFDM DM-RS is a
    cell-specific Gold sequence indexed from point A: not equalised blind (modulation "unknown").

No integrity check is readable: the PUSCH transport block (CRC-24A / CRC-16, LDPC) needs the grant (DCI 0_x on the
downlink PDCCH, C-RNTI) and the data scrambling; PRACH has no CRC. `ok` is always False, `integrity_bits` 0, the
payload is not attempted and the encryption indicator is "not read" (ciphering is at PDCP, no PHY indicator).
Events (phase 5F): none, no check is readable (`events` = [], `search` = {"tried": 0}); the verifier's events are
the evidence.
"""
from __future__ import annotations

import time

import numpy as np

from ...core.lte import uplink_rx as rx
from ...core.nr import uplink as N
from ...core.types import DemodResult, OutOfSpan, Payload
from ...stage2_verify.waveforms import nr_ul as s2
from ..base import Demodulator, usable_handoff

WAVEFORM_ID = s2.WAVEFORM_ID
ENCRYPTION = ("not read: the PUSCH payload needs the uplink grant (DCI 0_x on the downlink PDCCH) and the UE's C-RNTI "
              "(scrambling), and user data is ciphered at PDCP above the PHY, which carries no indicator")


def despread_slot(res: N.NrSearch, slot: dict) -> dict:
    """D1 of one DFT-s-OFDM slot: data symbols next to each DM-RS symbol equalised from it and de-spread."""
    if not slot["form"].startswith("dft-s"):
        return {"modulation": "unknown (CP-OFDM: the DM-RS is the cell's Gold sequence, not equalised blind)"}
    fe, hyp = res.per_scs[slot["scs_hz"]][0], res.per_scs[slot["scs_hz"]][1]
    dmrs = {int(hyp.s[sy["hyp"]]) for sy in slot["symbols"]}
    out, snrs = [], []
    for sy in slot["symbols"]:
        if sy["u"] is None:
            continue
        h = sy["hyp"]
        b, s, k0, M = int(hyp.b[h]), int(hyp.s[h]), int(hyp.k0[h]), int(hyp.M[h])
        r = N.base_sequence(sy["u"], sy["v"] or 0, M // 2)
        data = [x for x in (s - 2, s - 1, s + 1, s + 2) if x not in dmrs]
        k0 = rx.refine_allocation(fe, b, data, k0, M)
        d = rx.slot_symbols(fe, b, s, data, k0, M, r, spacing=2, offset=sy["comb"])
        if d is not None:
            out.append(d.reshape(-1))
            snrs.append(rx.allocation_snr_db(fe, b, data, k0, M))
    return rx.modulation_of(np.concatenate(out), float(np.mean(snrs))) if out else {"modulation": "unknown"}


def demod_band(iq, fs: float, fc: float, band: float, handoff: dict | None = None, spans=None) -> DemodResult:
    t0 = time.time()
    if handoff is not None and "_search" in handoff:
        res = handoff["_search"]
    else:
        res = s2.search(iq, fs, fc, band, N.in_fdd_uplink_band(fc), spans=spans)
    d = DemodResult(WAVEFORM_ID, attempted=True, ok=False, integrity_bits=0.0, payload=Payload.NOT_ATTEMPTED,
                    encryption=ENCRYPTION, variant="NR")
    f = s2.measurements(res, fc)
    f["log10_pfa"] = round(res.log10_pfa, 1)
    f["comb_form_enabled"] = N.in_fdd_uplink_band(fc)
    verified = bool(res.best) and res.log10_pfa <= -4.0
    if verified:
        f["waveform"] = "DFT-s-OFDM" if res.best["form"].startswith("dft-s") else "CP-OFDM (or DFT-s-OFDM below the sequence gate)"
        f.update(despread_slot(res, res.best))
        d.depth = "D1" if not str(f.get("modulation", "unknown")).startswith("unknown") else ""
        d.evidence = (f"NR PUSCH at {f['scs_hz'] / 1e3:.0f} kHz: {f['waveform']}, DM-RS offsets {f['dmrs_pattern']}, "
                      f"{f['n_rb']} RB, {f['slots_detected']} slot(s), data {f.get('modulation')}; no check readable "
                      f"without the grant (VERIFIED is the ceiling)")
    else:
        d.evidence = f"no NR PUSCH DM-RS slot (log10 Pfa {res.log10_pfa:.1f})"
    d.fields = f
    d.events, d.search = [], {"tried": 0}                         # no check is readable: nothing tried, nothing to list
    d.seconds = time.time() - t0
    return d


class NrUl(Demodulator):
    """NR uplink measurements and D1 de-spreading of DFT-s-OFDM (no readable check: never confirms)."""

    waveform_id = WAVEFORM_ID
    name = "5G NR uplink (PUSCH DM-RS, de-spread DFT-s-OFDM data; no check without the grant)"
    bandwidth_hz = s2.VERIFIER.bandwidth_hz
    oversample = s2.VERIFIER.oversample
    centre_rule = "box"
    min_snr_db = s2.VERIFIER.min_snr_db
    cost = 4.0
    integrity = "none readable: PUSCH CRC-24A / CRC-16 + LDPC needs the grant and the C-RNTI; PRACH has no CRC"
    open_fields = ("scs_hz", "waveform", "dmrs_pattern", "n_rb", "dmrs_groups", "pci_mod_30", "slots", "grid_offset_hz",
                   "modulation")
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
        t_start = time.time()
        if em.snr_db is not None and em.snr_db < self.min_snr_db:
            return DemodResult(self.waveform_id, attempted=False, evidence=f"skipped (SNR {em.snr_db:.0f} dB)")
        try:
            iq, fs, ts, band = rx.cut(em, self.oversample)
        except OutOfSpan:
            return DemodResult(self.waveform_id, attempted=False, evidence="band outside the source")
        h = usable_handoff(ver, em.fc, fs)
        try:
            r = demod_band(iq, fs, em.fc, band, h, rx.cut_spans(em, float(ts or 0.0), len(iq), fs))
        except Exception as ex:  # noqa: BLE001
            r = DemodResult(self.waveform_id, attempted=True, evidence=f"error {type(ex).__name__}: {str(ex)[:80]}")
        r.fields.setdefault("fc_hz", em.fc)
        self.place(r, em.fc, float(ts or 0.0), len(iq), fs)
        r.seconds = time.time() - t_start
        return r


DEMODULATOR = NrUl()
