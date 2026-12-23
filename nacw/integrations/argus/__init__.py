"""The classifier behind ARGUS (Holohub usrp_wideband_signal_detection): docs/ARGUS_BRIDGE.md.

    classify_batch(batch)      one snippet batch in, one label per snippet out, never waiting for a decode (bridge)
    StreamLoop                 the live loop on snippet batches, in the caller's own thread (loop)
    SnippetBatchMessage, ...   a mirror of the message (messages)
    `nacw argus-follow`        the same loop behind the sink's output folder (follow)
"""
_WHERE = {"SignalSnippet": "messages", "SnipAnnotation": "messages", "SnippetBatchMessage": "messages", "UnsupportedCodec": "messages",
          "StreamLoop": "loop", "SnippetLabel": "loop", "CutRequest": "loop", "wanted_cuts": "loop", "SnippetStream": "stream", "SnipperConfig": "snipper",
          "ArgusClassifier": "bridge", "classify_batch": "bridge", "configure": "bridge", "shutdown": "bridge"}


def __getattr__(name: str):                                  # (lazily: core.sigmf_io imports .geometry from here)
    if name in _WHERE:
        import importlib
        return getattr(importlib.import_module(f".{_WHERE[name]}", __name__), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = sorted(_WHERE)
