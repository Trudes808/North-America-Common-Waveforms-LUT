"""Stage 2, signature verification: is this emission really the waveform stage 1 thinks it could be?

A verifier tests what only that waveform has: its sync word or preamble (by correlation against the
modulated template), its pilot or reference structure, its exact symbol or chip rate, its frame, slot and
turnaround timing, its deviation or constellation. It does not decode. It answers with a `VerifyResult`
that carries a false-alarm bound and hands stage 3 what it measured (carrier offset, symbol timing, where
the frames start), so the demodulator does not search again.

One file per waveform in `waveforms/`, named by the waveform id, each with a module-level `VERIFIER`.
"""
from __future__ import annotations

from ..core.channels import centres_for
from ..core.types import Candidate, Emission, VerifyResult


class Verifier:
    """Base class. Subclasses set the class attributes and implement `verify`."""

    waveform_id: str = ""
    name: str = ""

    # what to cut from the source for one carrier candidate
    bandwidth_hz: float = 0.0
    oversample: float = 2.0
    centre_rule: str = "box"          # see core.channels.centres_for
    min_snr_db: float = 0.0           # below this the signature cannot be found: skip, do not fail
    min_duration_s: float = 0.0
    cost: float = 1.0                 # relative GPU cost, used to order work inside a time budget

    # what the catalog table says about this verifier
    signature: str = ""               # the thing that is correlated or measured, in words
    sources: tuple[str, ...] = ()     # standards the constants come from

    def centres(self, em: Emission, cand: Candidate | None = None) -> list[float]:
        """Carrier centres worth trying for this detector box."""
        return centres_for(self.centre_rule, em.fc, em.bw, em.source.rate)

    def verify(self, em: Emission, cand: Candidate | None = None) -> VerifyResult:
        raise NotImplementedError

    def skipped(self, why: str) -> VerifyResult:
        return VerifyResult(self.waveform_id, attempted=False, evidence=f"skipped ({why})")
