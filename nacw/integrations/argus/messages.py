"""A Python mirror of what ARGUS hands a classifier (Holohub usrp_wideband_signal_detection, signal_snip_types.hpp).

`SnippetBatchMessage` holds the `SignalSnippet`s of one or more detector frames. The samples stay where they are:
`SignalSnippet.device_iq` may be anything with `__cuda_array_interface__`, a CuPy or NumPy array, or a bare device pointer
(an int, with `n_iq` samples), which is what an embedded interpreter in a C++ operator passes. `samples()` wraps it without
a copy. `owner` is any object that keeps the buffer alive: it is referenced for as long as the samples are and dropped with
them (integrations.argus.stream says when).

Compressed snippets (`codec`, snippet_compression.hpp) are decoded where they are, on the device when the bytes are there:
"sc16", "bfp8" and "bfp12", the three codecs the application writes. The decoded samples are a new array (that is the one copy) and
the compressed buffer is dropped at once. Any other codec raises `UnsupportedCodec`, by name.

The snipper waits for its stream before it emits a batch (signal_snipper.cu, compute()), so the samples are complete when a
consumer sees them; `stream` is there for a producer that does not.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ...core.backend import HAVE_CUPY, from_device_pointer, xp_of

CODECS = ("sc16", "bfp8", "bfp12")


class UnsupportedCodec(ValueError):
    """A compressed snippet in a codec this package does not decode."""


@dataclass
class SnipAnnotation:
    freq_lower_hz: float
    freq_upper_hz: float
    label: str = "UNLABELED"             # the detector's; never read as a classification
    kind: str = "waveform"


@dataclass
class SignalSnippet:
    """One cutout: a detection moved to 0 Hz and decimated (frequency mode), or the whole band for an interval (time-only)."""

    frame_number: int
    orig_sample_start: int               # index of the first sample in the full-rate stream
    orig_sample_count: int
    orig_sample_rate_hz: float           # the stream's rate, which is the span of the band
    sample_rate_hz: float                # the snippet's own rate
    center_freq_hz: float                # its own centre: the band's in time-only mode, the box's in frequency mode
    n_iq: int = 0
    device_iq: Any = None
    annotations: list = field(default_factory=list)
    channel: int = 0
    codec: str = ""
    comp_bytes: int = 0
    device_comp: Any = None
    comp_scale: float = 1.0
    comp_block: int = 0
    owner: Any = None                    # keeps the buffer alive; dropped with the samples
    stream: int | None = None            # a cudaStream_t whose work must finish before the samples are read (None: they are ready)
    band_center_hz: float | None = None  # NOT in ARGUS's message (docs/ARGUS_BRIDGE.md asks for it): the tuned centre
    ref: Any = None                      # the caller's own name for it, handed back with its label

    @property
    def decimation(self) -> int:
        return max(1, int(round(self.orig_sample_rate_hz / self.sample_rate_hz)))

    def samples(self):
        """The complex64 samples (CuPy or NumPy, no copy unless they are compressed), or None: geometry only."""
        if self.codec and self.codec not in ("none", "cf32_le"):
            if self.device_comp is None:
                return None
            raw = _wrap(self.device_comp, self.comp_bytes, np.uint8, self.owner, self.stream)
            return decode_payload(self.codec, raw, int(self.n_iq), float(self.comp_scale), int(self.comp_block))
        if self.device_iq is None:
            return None
        return _wrap(self.device_iq, self.n_iq, np.complex64, self.owner, self.stream)


@dataclass
class SnippetBatchMessage:
    snippets: list
    frame_number: int = 0
    channel: int = 0


def _wrap(a, n: int, dtype, owner, stream):
    if stream:
        import cupy as cp
        cp.cuda.ExternalStream(int(stream)).synchronize()
    if isinstance(a, (int, np.integer)):
        if dtype is np.complex64:
            return from_device_pointer(int(a), int(n), owner)
        import cupy as cp
        mem = cp.cuda.UnownedMemory(int(a), int(n), owner, 0)
        return cp.ndarray((int(n),), dtype=dtype, memptr=cp.cuda.MemoryPointer(mem, 0))
    if hasattr(a, "__cuda_array_interface__"):
        if not HAVE_CUPY:
            raise RuntimeError("a device array needs CuPy")
        import cupy as cp
        x = cp.asarray(a)                                  # shares the memory
    else:
        x = np.asarray(a)
    if dtype is np.complex64 and x.dtype == np.float32:    # interleaved I, Q as ARGUS stores it
        x = x.reshape(-1).view(np.complex64)
    if x.dtype != dtype:
        raise TypeError(f"snippet samples of type {x.dtype}: expected {np.dtype(dtype).name}")
    return x.reshape(-1)[: int(n)] if n else x.reshape(-1)


def decode_payload(codec: str, raw, n_iq: int, scale: float = 1.0, block: int = 64):
    """The samples of one compressed payload (uint8 array, on either backend), as snippet_compression.cu wrote it."""
    if codec not in CODECS:
        raise UnsupportedCodec(f"snippet codec {codec!r} is not decoded here (known: {', '.join(CODECS)}); "
                               "set snippet_compression.codec to one of them or to none")
    xp = xp_of(raw)
    if codec == "sc16":
        flat = raw[: 4 * n_iq].view(np.int16).astype(np.float32) * np.float32(scale)
    else:
        B = int(block) or 64
        size = 1 + (2 * B if codec == "bfp8" else 3 * B)
        m = raw[: len(raw) // size * size].reshape(-1, size)
        e = xp.exp2(m[:, 0].view(np.int8).astype(np.float32))
        if codec == "bfp8":
            v = m[:, 1:].copy().view(np.int8).astype(np.float32)
        else:
            p = m[:, 1:].reshape(len(m), B, 3).astype(np.int32)
            v = xp.stack([(p[..., 0] << 4) | (p[..., 1] >> 4), ((p[..., 1] & 15) << 8) | p[..., 2]], axis=-1)
            v = ((v ^ 0x800) - 0x800).reshape(len(m), 2 * B).astype(np.float32)
        flat = (v * e[:, None]).reshape(-1)[: 2 * n_iq]
    if len(flat) < 2 * n_iq:
        raise ValueError(f"{codec} payload holds {len(flat) // 2} samples, {n_iq} announced")
    return xp.ascontiguousarray(flat).view(np.complex64)


def batch_of(d) -> SnippetBatchMessage:
    """A SnippetBatchMessage from what a caller has: one already, any object with the same attributes, or dicts (the C++ bridge
    builds dicts: no Python class is needed on that side)."""
    if isinstance(d, SnippetBatchMessage):
        return d
    get = (lambda o, k, z=None: o.get(k, z)) if isinstance(d, dict) else (lambda o, k, z=None: getattr(o, k, z))
    snips = []
    for s in get(d, "snippets") or []:
        if isinstance(s, SignalSnippet):
            snips.append(s)
            continue
        g = s.get if isinstance(s, dict) else (lambda k, z=None, s=s: getattr(s, k, z))
        kw = {k: g(k) for k in SignalSnippet.__dataclass_fields__ if g(k) is not None}
        kw["annotations"] = [a if isinstance(a, SnipAnnotation) else
                             SnipAnnotation(*(a[:2] if isinstance(a, (tuple, list)) else
                                              (a["freq_lower_hz"], a["freq_upper_hz"]) if isinstance(a, dict) else (a.freq_lower_hz, a.freq_upper_hz)))
                             for a in kw.get("annotations", [])]
        snips.append(SignalSnippet(**kw))
    return SnippetBatchMessage(snips, int(get(d, "frame_number", 0) or 0), int(get(d, "channel", 0) or 0))
