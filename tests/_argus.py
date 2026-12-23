"""A synthetic band and an ARGUS that cuts and writes it, for the tests of nacw.integrations.argus."""
from __future__ import annotations

import json

import numpy as np

from nacw.integrations.argus.geometry import frame_geometry
from nacw.integrations.argus.messages import SignalSnippet, SnipAnnotation
from nacw.integrations.argus.snipper import SnipperConfig, ddc


def noise(rng, n: int, power: float = 1.0) -> np.ndarray:
    return (rng.standard_normal(2 * n, dtype=np.float32) * np.float32(np.sqrt(0.5 * power))).view(np.complex64)


def snip(x, rate: float, fc: float, f_lo: float, f_hi: float, s0: int, n: int, frame: int = 1, cfg: SnipperConfig = SnipperConfig(), **kw) -> SignalSnippet:
    """A frequency-mode snippet of the box, as the snipper cuts it."""
    f0 = 0.5 * (f_lo + f_hi)
    y, q = ddc(x[s0: s0 + n], f0 - fc, rate, f_hi - f_lo, cfg)
    return SignalSnippet(frame, s0, n, rate, rate / q, f0, len(y), y, [SnipAnnotation(f_lo, f_hi)], **kw)


def time_only(x, rate: float, fc: float, boxes: list, s0: int, n: int, frame: int = 1, **kw) -> SignalSnippet:
    return SignalSnippet(frame, s0, n, rate, rate, fc, n, x[s0: s0 + n], [SnipAnnotation(*b) for b in boxes], **kw)


def cut_frames(x, rate: float, fc: float, boxes: list, mode: str = "frequency", cfg: SnipperConfig = SnipperConfig(), **kw) -> dict:
    """{frame number: snippets} of boxes [(f_lo, f_hi, t0, dur)] (seconds), on the detector's rows and cut at its frame edges."""
    FS = frame_geometry(rate)["frame_samples"]
    row = FS // 512
    out: dict = {}
    for f in range(1, len(x) // FS + 1):
        a0, a1 = (f - 1) * FS, f * FS
        rows = [(lo, hi, max(int(t * rate / row) * row, a0), min(int(np.ceil((t + d) * rate / row)) * row, a1)) for lo, hi, t, d in boxes]
        rows = [r for r in rows if r[3] - r[2] > 64]
        if not rows:
            continue
        if mode == "frequency":
            out[f] = [snip(x, rate, fc, lo, hi, a, b - a, f, cfg, **kw) for lo, hi, a, b in rows]
        else:
            a, b = min(r[2] for r in rows), max(r[3] for r in rows)
            out[f] = [time_only(x, rate, fc, [r[:2] for r in rows], a, b - a, f, **kw)]
    return out


def write_sink(folder, snips: list, layout: str = "per_signal", name: str = "snip", label: str = "waveform_detection", extra: dict | None = None) -> str:
    """One sink file as sigmf_file_sink.cpp writes it. Returns the stem."""
    folder.mkdir(parents=True, exist_ok=True)
    anns, blobs, off, raw_off = [], [], 0, 0
    comp = any(s.codec for s in snips)
    for s in snips:
        raw = np.asarray(s.device_comp if s.codec else s.device_iq)
        for a in s.annotations:
            b = {"core:sample_start": off, "core:sample_count": s.n_iq, "core:freq_lower_edge": a.freq_lower_hz, "core:freq_upper_edge": a.freq_upper_hz,
                 "core:label": label, "wfgt:kind": "waveform", "wfgt:frame_number": s.frame_number, "wfgt:orig_sample_start": s.orig_sample_start,
                 "wfgt:orig_sample_count": s.orig_sample_count, "wfgt:center_frequency": s.center_freq_hz, "wfgt:decimation_factor": s.orig_sample_count / s.n_iq,
                 "wfgt:orig_sample_rate": s.sample_rate_hz * s.orig_sample_count / s.n_iq, "wfgt:snippet_sample_rate": s.sample_rate_hz, **(extra or {})}
            if comp:
                b.update({"wfgt:compression": s.codec or "cf32_le", "wfgt:comp_byte_offset": raw_off, "wfgt:comp_byte_count": raw.nbytes,
                          "wfgt:comp_scale": s.comp_scale, "wfgt:comp_block": s.comp_block})
            anns.append(b)
        blobs.append(raw.tobytes())
        off += s.n_iq
        raw_off += raw.nbytes
    s0 = snips[0]
    g = {"core:datatype": "u8" if comp else "cf32_le", "core:sample_rate": s0.orig_sample_rate_hz if layout == "container" else s0.sample_rate_hz,
         "wfgt:orig_sample_start": s0.orig_sample_start, "wfgt:orig_sample_rate": s0.sample_rate_hz if layout == "pack" else s0.orig_sample_rate_hz}
    (folder / f"{name}.sigmf-data").write_bytes(b"".join(blobs))
    (folder / f"{name}.sigmf-meta").write_text(json.dumps({"global": g, "captures": [{"core:sample_start": 0, "core:frequency": s0.center_freq_hz}], "annotations": anns}))
    return name


def encode(codec: str, x: np.ndarray, block: int = 64) -> tuple[np.ndarray, float]:
    """(bytes, scale) of a compressed payload, as snippet_compression.cu writes it."""
    v = x.view(np.float32)
    if codec == "sc16":
        scale = float(np.abs(v).max() / 32767.0)
        return np.clip(np.rint(v / scale), -32767, 32767).astype("<i2").view(np.uint8), scale
    bits = 8 if codec == "bfp8" else 12
    qmax = 2 ** (bits - 1) - 1
    n = -(-len(x) // block)
    p = np.zeros((n, 2 * block), np.float32)
    p.reshape(-1)[: len(v)] = v
    e = np.ceil(np.log2(np.maximum(np.abs(p).max(axis=1), 1e-30) / qmax)).astype(int)
    q = np.clip(np.rint(p * np.exp2(-e)[:, None]), -qmax, qmax).astype(np.int32)
    if bits == 8:
        body = q.astype(np.int8).view(np.uint8).reshape(n, -1)
    else:
        m = (q & 0xFFF).reshape(n, block, 2)
        body = np.stack([m[..., 0] >> 4, ((m[..., 0] & 15) << 4) | (m[..., 1] >> 8), m[..., 1] & 255], axis=-1).astype(np.uint8).reshape(n, -1)
    return np.concatenate([e.astype(np.int8).view(np.uint8)[:, None], body], axis=1).reshape(-1), 1.0
