"""LTE-M (eMTC) on the downlink: the host LTE cell's MIB, CRC-checked, naming SIB1-BR (proof), and the PBCH repetition.

Stage-3 demodulator. Nothing is decoded twice: the verifier (stage2_verify/waveforms/lte_m.py) already ran the
lte_downlink verifier and demodulator on the emission (the MIB decode is lte_downlink's, reached through the
registry: TS 36.212 5.3.1 BCH, CRC-16 with the antenna-port mask over >= 2 frames under one hypothesis) and the
PBCH-repetition test; this file reads that result, or runs the same search when called on its own.

Integrity: the lte_downlink MIB claim, unchanged (16 n_ok - log2 of every hypothesis, cell and carrier tried: see
nacw/stage3_demod/waveforms/lte_downlink.py). `ok` needs that claim AND schedulingInfoSIB1-BR != 0 in the decoded MIB:
the cell schedules SIB1-BR, i.e. it serves BL/CE (LTE-M) devices. A cell whose MIB passes with
schedulingInfoSIB1-BR = 0 is an LTE cell without LTE-M: not ok (the LTE label is lte_downlink's to give).

Open fields: the LTE cell (PCI, bandwidth, ports, SFN, PHICH), schedulingInfoSIB1-BR (index 1..18 of TS 36.213 Table
7.1.6-1: SIB1-BR repetitions and transport block size; the table is not reproduced, the catalog marks it
unverified), systemInfoUnchanged-BR, the number of 6-RB narrowbands floor(N_RB / 6), whether the PBCH is repeated.
SIB1-BR itself (PDSCH in a narrowband, turbo code, CRC-24A) is not decoded. Payload: CLEAR (the MIB is broadcast);
no encryption indicator at the PHY.

Events (phase 5F): lte_downlink's MIB events (one per CRC-16 pass of the claim, placed by its demodulator) when the
claim names SIB1-BR, else none; the integrity of any subset is lte_downlink's check (`check_events`, through the
registry) with the whole decode's size. schedulingInfoSIB1-BR != 0 is part of the MIB content every pass of the claim
agrees on (lte_downlink groups passes by content).
"""
from __future__ import annotations

import time

from ...core import registry
from ...core.lte import lte_m as LM
from ...core.types import DemodResult, Payload
from ...stage2_verify.waveforms import lte_m as s2
from ..base import Demodulator

WAVEFORM_ID = s2.WAVEFORM_ID


def decode_lte_m(s: dict) -> DemodResult:
    """The LTE-M result from the verifier's search (parent LTE verify + MIB + repetition)."""
    d = DemodResult(WAVEFORM_ID)
    v, dl, rep, sib = s["lte_verify"], s["lte_demod"], s["repetition"], s["sib1_br"]
    d.events = []
    if dl is None:
        d.evidence = f"no LTE cell ({v.evidence[:120]})"
        return d
    d.search = dict(dl.search)
    d.fields = dict(dl.fields)
    d.n_tried, d.n_ok = dl.n_tried, dl.n_ok
    d.fields["narrowbands"] = LM.narrowbands(dl.fields.get("dl_bandwidth_rb"))
    if rep is not None:
        d.fields.update({"pbch_repetition": bool(rep.get("beyond_log10_p", rep["log10_p"]) <= s2.REPETITION_MAX_LOG10), "pbch_repetition_pairs": rep["pairs"],
                         "pbch_repetition_log10_p": round(rep["log10_p"], 1)})
    d.depth = dl.depth or "D1"
    pci = dl.fields.get("pci")
    if not dl.ok:
        d.evidence = f"LTE cell PCI {pci}: MIB not decoded ({dl.evidence[:120]})"
        d.encryption = "not read (MIB not decoded)"
        return d
    if not sib:
        d.evidence = f"LTE cell PCI {pci}: MIB passes but schedulingInfoSIB1-BR = 0 (no LTE-M)"
        d.encryption = "none at PHY: MIB is broadcast"
        return d
    d.events = list(dl.events or [])
    d.integrity_bits, d.ok, d.weak = DEMODULATOR.check_events(d.events, d.search)
    d.variant = "LTE-M"
    d.depth = "D4"
    d.payload = Payload.CLEAR
    d.encryption = "none at PHY: the MIB is broadcast (user data is ciphered at PDCP, not reached)"
    f = d.fields
    d.evidence = (f"LTE-M on LTE PCI {pci}: MIB CRC-16 passes ({dl.n_ok} frames, {dl.integrity_bits:.1f} integrity bits) with "
                  f"schedulingInfoSIB1-BR {sib}, {f.get('dl_bandwidth_rb')} RB = {f['narrowbands']} narrowbands"
                  + (f", PBCH repeated (log10 p {f['pbch_repetition_log10_p']})" if f.get("pbch_repetition") else ""))
    return d


class LteM(Demodulator):
    """LTE-M service of an LTE cell: its MIB (lte_downlink's decode) naming SIB1-BR."""

    waveform_id = WAVEFORM_ID
    name = "LTE-M (eMTC): host cell MIB schedulingInfoSIB1-BR, PBCH repetition"
    bandwidth_hz = s2.VERIFIER.bandwidth_hz
    oversample = s2.VERIFIER.oversample
    centre_rule = s2.VERIFIER.centre_rule
    min_snr_db = s2.VERIFIER.min_snr_db
    cost = 3.0
    integrity = ("the host LTE cell's MIB CRC-16 claim of lte_downlink (>= 2 frames under one hypothesis, net of every hypothesis) "
                 "with schedulingInfoSIB1-BR != 0")
    open_fields = ("pci", "dl_bandwidth_rb", "tx_ports", "sfn", "sib1_br_scheduling", "system_info_unchanged_br", "narrowbands",
                   "pbch_repetition", "phich_duration", "phich_resource", "duplex")
    encryption = "none at PHY: the MIB is broadcast in the clear (user data is ciphered at PDCP, not reached)"
    sources = s2.VERIFIER.sources
    evidence_form = "events"          # lte_downlink's MIB passes (one per frame / 40 ms period of the claim)

    def check_events(self, events, search):
        """lte_downlink's MIB check of these passes with the whole decode's size."""
        return registry.demodulator(s2.PARENT).check_events(events, search)

    def centres(self, em, ver=None):
        return s2.VERIFIER.centres(em)

    def demod(self, em, ver=None):
        t0 = time.time()
        if em.snr_db is not None and em.snr_db < self.min_snr_db:
            return DemodResult(self.waveform_id, attempted=False, evidence=f"skipped (SNR {em.snr_db:.0f} dB)")
        s = ver.handoff.get("_search") if (ver is not None and ver.verified) else None
        if s is None:
            s = s2.search(em)
        try:
            r = decode_lte_m(s)
        except Exception as ex:  # noqa: BLE001
            r = DemodResult(self.waveform_id, evidence=f"error {type(ex).__name__}: {str(ex)[:80]}")
        r.attempted = True
        r.seconds = time.time() - t0
        return r

    def demod_many(self, ems, vers=None):
        """demod() of each emission: the LTE-M result is read from the verifier's search (no device work here; the
        parent's decode ran batched in the verifier's verify_many)."""
        vers = list(vers) if vers is not None else [None] * len(ems)
        return [self.demod(em, v) for em, v in zip(ems, vers)]

    def demod_iq(self, iq, fs, fc, ver=None):
        """Band-level entry (GPU parity test): the verifier's search result from the handoff."""
        s = ver.handoff.get("_search") if ver is not None else None
        if s is None:
            return DemodResult(self.waveform_id, attempted=True, evidence="lte_m decodes from an emission (demod)")
        return decode_lte_m(s)


DEMODULATOR = LteM()
