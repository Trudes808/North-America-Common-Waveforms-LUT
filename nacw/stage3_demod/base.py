"""Stage 3, demodulation and decode: the proof.

A demodulator recovers the bits of one waveform and decodes everything that is open: identities, system
information, addresses, message types. It ends in an integrity check that noise cannot pass (CRC, BCH,
Reed-Solomon, a parity structure, a repeated identity); when that passes, the identification is certain and
the cascade reports the emission as CONFIRMED. It also says what it learned about the payload: readable,
encrypted according to the protocol's own indicator, proprietary, or not attempted.

One file per waveform in `waveforms/`, named by the waveform id, each with a module-level `DEMODULATOR`.
"""
from __future__ import annotations

from ..core.channels import centres_for
from ..core.types import DemodResult, Emission, VerifyResult


class Demodulator:
    """Base class. Subclasses set the class attributes and implement `demod_iq` (and `demod` when the
    default carrier-candidate loop does not fit, as for LTE)."""

    waveform_id: str = ""
    name: str = ""

    bandwidth_hz: float = 0.0
    oversample: float = 2.0
    centre_rule: str = "box"
    min_snr_db: float = 0.0
    cost: float = 1.0

    # what the catalog table says about this demodulator
    integrity: str = ""               # the check that proves a decode
    open_fields: tuple[str, ...] = ()  # what comes out in the clear
    encryption: str = ""              # how encryption shows in this protocol, in words
    sources: tuple[str, ...] = ()

    def centres(self, em: Emission, ver: VerifyResult | None = None) -> list[float]:
        if ver is not None and "fc_hz" in ver.handoff:
            return [float(ver.handoff["fc_hz"])]
        return centres_for(self.centre_rule, em.fc, em.bw, em.source.rate)

    def demod_iq(self, iq, fs: float, fc: float, ver: VerifyResult | None = None) -> DemodResult:
        """Demodulate one extracted band (complex baseband at `fs`, carrier nominally at 0 Hz)."""
        raise NotImplementedError

    def demod(self, em: Emission, ver: VerifyResult | None = None) -> DemodResult:
        """Try each carrier candidate; return the first full decode, else the best partial result."""
        if em.snr_db is not None and em.snr_db < self.min_snr_db:
            return DemodResult(self.waveform_id, attempted=False, evidence=f"skipped (SNR {em.snr_db:.0f} dB)")
        best: DemodResult | None = None
        for fc in self.centres(em, ver):
            iq, fs, _ = em.extract(fc, self.bandwidth_hz, self.oversample)
            if len(iq) < 256:
                continue
            try:
                r = self.demod_iq(iq, fs, fc, ver)
            except Exception as ex:  # noqa: BLE001  one bad emission must not stop a capture
                r = DemodResult(self.waveform_id, attempted=True, evidence=f"error {type(ex).__name__}: {str(ex)[:80]}")
            r.attempted = True
            r.fields.setdefault("fc_hz", fc)
            if best is None or (r.ok and not best.ok) or (r.ok == best.ok and r.n_ok > best.n_ok):
                best = r
            if r.ok and not r.weak:
                break
        return best or DemodResult(self.waveform_id, attempted=False, evidence="box centre not on a decodable channel")
