"""The registry finds the twelve verifiers, demodulators and test transmitters, the library names only those, and every
waveform can be lifted out with nacw/core (checked on the source, so a lazy import inside a function counts too):
  * a stage-2 file imports nacw.core, nacw.stage2_verify.base, numpy, scipy and the standard library;
  * a stage-3 file also nacw.stage3_demod.base and the SAME waveform's stage-2 module;
  * a synth file also nacw.synth.modulators, nacw.synth.waveforms._base and the same waveform's stage-2 / 3 modules."""
from __future__ import annotations

import ast
import sys
from pathlib import Path

from nacw.core import registry
from nacw.core.library import load_library
from nacw.stage3_demod.base import Demodulator

STAGE3 = Path(registry.__file__).resolve().parents[1] / "stage3_demod" / "waveforms"
STAGE2 = Path(registry.__file__).resolve().parents[1] / "stage2_verify" / "waveforms"
SYNTH = Path(registry.__file__).resolve().parents[1] / "synth" / "waveforms"
TWELVE = {"mode_s_adsb_1090", "fm_broadcast", "bluetooth_le", "lte_downlink", "pocsag", "flex", "itron_ert", "p25_phase1", "dmr",
          "dect", "ieee802154_oqpsk", "uat_978"}


def _registered():
    """The phase-2A twelve plus every later waveform that has all three stage files (wave 2 adds them by file)."""
    cov = registry.coverage()
    return {w for w, c in cov.items() if c["demod"] or c["verify"] or c["synth"]}


def test_registry_lists_the_twelve_demodulators():
    cov = registry.coverage()
    allw = _registered()
    assert TWELVE <= allw
    assert {w for w, c in cov.items() if c["demod"]} == allw
    assert {w for w, c in cov.items() if c["verify"]} == allw
    assert {w for w, c in cov.items() if c["synth"]} == allw
    assert all(registry.synth(w) is not None and registry.verifier(w) is not None for w in allw)
    for w in allw:
        d = registry.demodulator(w)
        assert isinstance(d, Demodulator) and d.waveform_id == w
        assert d.bandwidth_hz > 0 and d.centre_rule and d.name
        assert d.integrity and d.open_fields and d.encryption and d.sources, w


def test_library_names_only_existing_demodulators():
    lib = load_library()
    named = {w for e in lib["entries"] for w in e.get("waveforms", [])}
    assert TWELVE <= named <= _registered()
    assert sum(1 for e in lib["entries"] if e.get("waveforms")) >= 20


def _absolute(module: str, node: ast.ImportFrom) -> str:
    if not node.level:
        return node.module or ""
    base = module.split(".")[: -node.level]
    return ".".join(base + ([node.module] if node.module else []))


def _imports(p: Path, module: str) -> list[str]:
    out = []
    for node in ast.walk(ast.parse(p.read_text())):
        if isinstance(node, ast.Import):
            out += [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            base = _absolute(module, node)
            out.append(base)
            if node.module is None or base in ("nacw.stage2_verify.waveforms", "nacw.stage3_demod.waveforms", "nacw.synth.waveforms", "nacw.synth"):
                out += [f"{base}.{a.name}" for a in node.names]       # from ...stage2_verify.waveforms import dmr
    return out


def _common_ok(name: str) -> bool:
    top = name.split(".")[0]
    return name == "nacw.core" or name.startswith("nacw.core.") or top in ("numpy", "scipy", "__future__") or top in sys.stdlib_module_names


def _check_folder(folder: Path, pkg: str, allowed_extra) -> None:
    for p in sorted(folder.glob("*.py")):
        if p.name == "__init__.py":
            continue
        module = f"{pkg}.{p.stem}"
        for name in _imports(p, module):
            ok = _common_ok(name) or name in allowed_extra(p.stem)
            assert ok, f"{p.name} imports {name}"


def test_stage3_waveform_files_import_only_core_base_their_stage2_numpy_scipy_stdlib():
    _check_folder(STAGE3, "nacw.stage3_demod.waveforms",
                  lambda wid: {"nacw.stage3_demod.base", f"nacw.stage2_verify.waveforms.{wid}", "nacw.stage2_verify.waveforms"})


def test_stage2_waveform_files_import_only_core_base_numpy_scipy_stdlib():
    _check_folder(STAGE2, "nacw.stage2_verify.waveforms", lambda wid: {"nacw.stage2_verify.base"})


def test_synth_waveform_files_import_only_core_modulators_and_their_own_stages():
    _check_folder(SYNTH, "nacw.synth.waveforms",
                  lambda wid: {"nacw.synth.modulators", "nacw.synth", "nacw.synth.waveforms._base", "nacw.synth.waveforms",
                               f"nacw.stage2_verify.waveforms.{wid}", f"nacw.stage3_demod.waveforms.{wid}",
                               "nacw.stage2_verify.waveforms", "nacw.stage3_demod.waveforms"}
                  if not wid.startswith("_") else {"nacw.synth.waveforms"})
