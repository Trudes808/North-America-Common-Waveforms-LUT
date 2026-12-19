"""The registry finds the twelve stage-3 demodulators, the library names only those, and every stage-3 waveform file
can be lifted out with nacw/core: it imports nothing but nacw.core, nacw.stage3_demod.base, numpy, scipy and the
standard library (checked on the source, so a lazy import inside a function counts too)."""
from __future__ import annotations

import ast
import sys
from pathlib import Path

from nacw.core import registry
from nacw.core.library import load_library
from nacw.stage3_demod.base import Demodulator

STAGE3 = Path(registry.__file__).resolve().parents[1] / "stage3_demod" / "waveforms"
TWELVE = {"mode_s_adsb_1090", "fm_broadcast", "bluetooth_le", "lte_downlink", "pocsag", "flex", "itron_ert", "p25_phase1", "dmr",
          "dect", "ieee802154_oqpsk", "uat_978"}


def test_registry_lists_the_twelve_demodulators():
    cov = registry.coverage()
    assert {w for w, c in cov.items() if c["demod"]} == TWELVE
    assert {w for w, c in cov.items() if c["synth"]} == TWELVE
    for w in TWELVE:
        d = registry.demodulator(w)
        assert isinstance(d, Demodulator) and d.waveform_id == w
        assert d.bandwidth_hz > 0 and d.centre_rule and d.name
        assert d.integrity and d.open_fields and d.encryption and d.sources, w


def test_library_names_only_existing_demodulators():
    lib = load_library()
    named = {w for e in lib["entries"] for w in e.get("waveforms", [])}
    assert named == TWELVE
    assert sum(1 for e in lib["entries"] if e.get("waveforms")) == 20


def _absolute(module: str, node: ast.ImportFrom) -> str:
    if not node.level:
        return node.module or ""
    base = module.split(".")[: -node.level]
    return ".".join(base + ([node.module] if node.module else []))


def test_stage3_waveform_files_import_only_core_base_numpy_scipy_stdlib():
    allowed_pkgs = ("numpy", "scipy", "__future__")
    for p in sorted(STAGE3.glob("*.py")):
        if p.name == "__init__.py":
            continue
        module = f"nacw.stage3_demod.waveforms.{p.stem}"
        for node in ast.walk(ast.parse(p.read_text())):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [_absolute(module, node)]
            for name in names:
                top = name.split(".")[0]
                ok = (name == "nacw.stage3_demod.base" or name.startswith("nacw.core.") or name == "nacw.core"
                      or top in allowed_pkgs or top in sys.stdlib_module_names)
                assert ok, f"{p.name} imports {name}"
