"""What was asked of a recording (phase 23E): every search of a waveform on a channel, noted where it is made, while a `Notes` is in use (file mode without `--quick`).

The ladder, the emitter search and the comb (pipeline.thorough) all search channels of the recording. A channel one of them searched is not searched again by the next, and every box says at the
end what was asked at its place. Without a `Notes` in use `note` does nothing."""
from __future__ import annotations

import contextlib
from collections import defaultdict

_IN_USE: list = []


class Notes:
    """The searches made: {waveform: {part of the recording: [(centre, f_lo, f_hi)]}}."""

    def __init__(self, parts: int = 1):
        self.parts = parts                                  # windows the ladder goes through the recording in (pipeline.windows)
        self.by: dict = defaultdict(lambda: defaultdict(list))

    def add(self, waveform: str, source, centres: list, width: float) -> None:
        part = "whole" if source is None or getattr(source, "n", 0) >= getattr(source, "n_total", 0) and not getattr(source, "start", 0) else getattr(source, "start", 0)
        self.by[waveform][part] += [(float(f), float(f) - 0.5 * width, float(f) + 0.5 * width) for f in centres]

    def asked(self, waveform: str, f: float, tol: float) -> bool:
        """Was the channel at f (within tol) searched over the whole recording, in one piece or in every window of it?"""
        got = {p for p, xs in self.by.get(waveform, {}).items() if any(abs(c - f) <= tol for c, _, _ in xs)}
        return "whole" in got or len(got) >= self.parts > 0

    def over(self, f_lo: float, f_hi: float) -> set:
        """The waveforms searched for on a channel that touches [f_lo, f_hi]."""
        return {w for w, ps in self.by.items() if any(lo < f_hi and hi > f_lo for xs in ps.values() for _, lo, hi in xs)}


@contextlib.contextmanager
def noting(notes: Notes | None):
    if notes is None:
        yield
        return
    _IN_USE.append(notes)
    try:
        yield
    finally:
        _IN_USE.pop()


def note(waveform: str, source, centres: list, width: float) -> None:
    """`waveform` was searched for on channels `width` wide at these centres of `source`."""
    if _IN_USE:
        _IN_USE[-1].add(waveform, source, centres, width)


def note_result(waveform: str, em, v, d) -> None:
    """The same from a stage call: the channel a verifier says it used, else the emission's own centre; nothing when it did not run."""
    if not _IN_USE or not any(r is not None and r.attempted for r in (v, d)):
        return
    from ..core import registry
    st = registry.verifier(waveform) or registry.demodulator(waveform)
    h = v.handoff if v is not None else {}
    cs = [float(f) for f in h.get("channels") or []] or [float(h.get("fc_hz") or em.fc)]
    if getattr(st, "all_channels", False):                 # it tried every channel of the band it was given
        cs = sorted({*cs, *st.centres(em)})
    note(waveform, em.source, cs, float(getattr(st, "occupied_hz", 0.0) or getattr(st, "bandwidth_hz", 0.0) or em.bw))


__all__ = ["Notes", "note", "note_result", "noting"]
