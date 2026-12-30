"""The recorded wideband looks (>= 50 MSps by default) and one classifier run over all of them.

    python -m tools.wideband_looks list [--min-rate 50e6]
    python -m tools.wideband_looks run --out <dir> [--select <substr> ...] [--redo] [--wait-gpu 600]
            [--measure batch --stages device] [--quick | --time-budget <s>]

`list` names every recording under the OOD_captures root that has detector output (OTA mask arrays; the sweep and X410
snippet folders) with its rate, seconds and analysed seconds. `run` classifies each in file mode (`nacw classify
--no-write`, which goes
through every possibility; `--quick` for the first answers, the mode every stored run before 2026-12-29 has) into <out>/<look id>/ and adds run.json (mode, rate, centre, seconds, engine, commit, stage
fallbacks); a look that already has a run.json is skipped, so a run that was cut off continues. Nothing is written
beside the recordings. tools/wideband_scorecard.py scores such a folder.

A look id is <set>/<capture>. Two sets repeat recordings with other detector output: sweep_b holds byte-identical copies of
25 sweep recordings, detected again without the detector's occupancy guard (which had dropped every frame of the crowded
bands); x410_rt is the X410 set detected in the live application's down-sampled geometry instead of the native one.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from nacw.core.capture import _DTYPES, MAX_SAMPLES

OOD = Path("/srv/shared/Datasets/ARGUS/OOD_captures")
MIN_RATE = 50e6
# set name -> (folder of the recordings, folder of the detector output or None for masks/M12S.npz, recording site and day)
SETS = {"OTA": ("OTA", None, "n320 2026-11-03"),
        "sweep": ("lut_sweep_2026-11-10", "lut_sweep_2026-11-10_preprocessed_m12s", "n320 2026-11-10"),
        "sweep_b": ("lut_sweep_2026-11-10_b", "lut_sweep_2026-11-10_b_preprocessed_m12s", "n320 2026-11-10"),
        "x410": ("x410_491_2026-11-16", "x410_491_2026-11-16_preprocessed_m12s_native", "x410 2026-11-16"),
        "x410_rt": ("x410_491_2026-11-16", "x410_491_2026-11-16_preprocessed_m12s_rt", "x410 2026-11-16")}


@dataclass
class Look:
    id: str               # <set>/<capture>
    stem: str
    set: str
    rate: float
    fc: float
    seconds: float        # of the recording
    analysed_s: float     # what one pass of CaptureIQ analyses (MAX_SAMPLES); run.json says what the run analysed
    source: str           # what `nacw classify` reads
    data_root: str        # the recording's folder

    @property
    def span(self) -> tuple[float, float]:
        return self.fc - 0.5 * self.rate, self.fc + 0.5 * self.rate

    def classify_args(self) -> list[str]:
        return [self.source, "--masks", "M12S"] if self.set == "OTA" else [self.source, "--data-root", self.data_root]


def ood_root() -> Path:
    for r in [*os.environ.get("NACW_DATA", "").split(os.pathsep), str(OOD)]:
        if r.strip() and (Path(r).expanduser() / "OTA").is_dir():
            return Path(r).expanduser()
    return OOD


def look_from_meta(meta: Path, set_name: str, source: Path) -> Look:
    m = json.loads(meta.read_text())
    g = m["global"]
    rate = float(g["core:sample_rate"])
    data = meta.with_name(meta.name[: -len("-meta")] + "-data")
    n = data.stat().st_size // _DTYPES[g.get("core:datatype", "cf32_le")][2]
    stem = meta.name[: -len(".sigmf-meta")]
    return Look(f"{set_name}/{stem}", stem, set_name, rate, float(m["captures"][0]["core:frequency"]), n / rate,
                min(n, MAX_SAMPLES) / rate, str(source), str(meta.parent))


def discover(root: Path | None = None, min_rate: float = MIN_RATE, max_rate: float = float("inf")) -> list[Look]:
    """Every recorded look in [min_rate, max_rate] with detector output, in set and name order."""
    root = root or ood_root()
    out = []
    for name, (rec, pre, _) in SETS.items():
        if not (root / rec).is_dir():
            continue
        for meta in sorted((root / rec).glob("*/*.sigmf-meta")):
            stem = meta.name[: -len(".sigmf-meta")]
            source = meta.parent if pre is None else root / pre / stem
            if not ((source / "masks" / "M12S.npz").exists() if pre is None else source.is_dir()):
                continue
            look = look_from_meta(meta, name, source)
            if min_rate * (1 - 1e-9) <= look.rate <= max_rate * (1 + 1e-9):
                out.append(look)
    return out


# ------------------------------------------------------------------------------------------------ the shared GPU
def gpu_users(min_handles: int = 12) -> list[int]:
    """Other Python processes of this user that work on the GPU: at least `min_handles` open /dev/nvidia* handles (a
    process that only created a context holds 7; seen on the GB10, where nvidia-smi does not run)."""
    out = []
    for p in Path("/proc").iterdir():
        if not p.name.isdigit() or int(p.name) == os.getpid():
            continue
        try:
            if "python" not in os.readlink(p / "exe"):
                continue
            n = sum(1 for f in (p / "fd").iterdir() if "nvidia" in os.readlink(f))
        except OSError:
            continue
        if n >= min_handles:
            out.append(int(p.name))
    return out


def wait_gpu(max_wait_s: float) -> float:
    """Wait until no other process works on the GPU (looked at twice, 3 s apart), at most max_wait_s; seconds waited."""
    t0 = time.time()
    while time.time() - t0 < max_wait_s:
        if not gpu_users():
            time.sleep(3)
            if not gpu_users():
                break
        time.sleep(4)
    return time.time() - t0


# ------------------------------------------------------------------------------------------------ the run
def commit() -> str:
    r = subprocess.run(["git", "describe", "--always", "--dirty"], capture_output=True, text=True, cwd=Path(__file__).resolve().parents[1])
    return r.stdout.strip()


def mode_of(extra: list[str] | None) -> str:
    return "quick" if "--quick" in (extra or []) else "thorough"


def finished(out: Path) -> dict | None:
    """The run.json `classify` wrote here last (the command's own file of that name is no end of a look)."""
    p = out / "run.json"
    info = json.loads(p.read_text()) if p.exists() else {}
    return info if "run_seconds" in info else None


def classify(look: Look, out: Path, measure: str, stages: str, extra: list[str] | None = None) -> dict:
    """File mode on one look; the report files and run.json in `out`."""
    from nacw import cli
    from nacw.core import stage_engine
    from nacw.stage1_lut import measure_batch as mb
    out.mkdir(parents=True, exist_ok=True)
    mb.reset_fallbacks()
    stage_engine.reset_fallbacks()
    t0 = time.time()
    rc = cli.main(["classify", *look.classify_args(), "--no-write", *(["--attempt-decode"] if "--quick" in (extra or []) else []), "--quiet", "--report-dir", str(out),
                   "--measure", measure, "--stages", stages, *(extra or [])])
    info = {**asdict(look), "mode": mode_of(extra), "rc": rc, "run_seconds": round(time.time() - t0, 1), "measure": measure, "stages": stages,
            "backend": os.environ.get("NACW_BACKEND", ""), "commit": commit(), "measure_fallbacks": mb.fallback_count(),
            "stage_fallbacks": stage_engine.fallback_count(), "fallback_events": [str(e)[:300] for e in stage_engine.fallback_events()][:20]}
    if "--first-part-only" not in (extra or []):
        info["analysed_s"] = look.seconds            # phase 11A: file mode goes through the whole recording
    if (out / "run.json").exists() and mode_of(extra) == "thorough":
        info["thorough"] = json.loads((out / "run.json").read_text())["thorough"]
    for p in out.glob("sdw_*.json"):                 # every measured number of every track: large, and not scored
        p.unlink()
    (out / "run.json").write_text(json.dumps(info, indent=1))
    return info


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=("list", "run", "one"), help="one: a single look (--select <id>) into --out itself")
    ap.add_argument("--min-rate", type=float, default=MIN_RATE)
    ap.add_argument("--max-rate", type=float, default=float("inf"))
    ap.add_argument("--select", nargs="*", default=None, help="only looks whose id contains one of these")
    ap.add_argument("--out", default=None)
    ap.add_argument("--redo", action="store_true", help="classify looks that already have a run.json again")
    ap.add_argument("--measure", default="batch")
    ap.add_argument("--stages", default="device")
    ap.add_argument("--split-wide", action="store_true")
    how = ap.add_mutually_exclusive_group()
    how.add_argument("--quick", action="store_true", help="nacw classify --quick --attempt-decode: the first answers")
    how.add_argument("--thorough", action="store_true", help="the default; accepted for old command lines")
    ap.add_argument("--time-budget", type=float, default=None, help="seconds a look (not with --quick)")
    ap.add_argument("--wait-gpu", type=float, default=0.0, metavar="S", help="before each look wait up to S seconds for the GPU to be free")
    a = ap.parse_args(argv)
    if a.quick and a.time_budget is not None:
        ap.error("--time-budget is not an option of --quick")
    looks = [x for x in discover(None, a.min_rate, a.max_rate) if not a.select or any(s in x.id for s in a.select)]
    if a.command == "list":
        for x in looks:
            print(f"{x.id:110s} {x.rate / 1e6:7.2f} MSps {x.seconds:5.2f} s, {x.analysed_s:5.3f} s analysed")
        print(f"{len(looks)} looks")
        return 0
    if not a.out:
        ap.error("run needs --out")
    more = [*(["--split-wide"] if a.split_wide else []), *(["--quick"] if a.quick else []), *(["--time-budget", str(a.time_budget)] if a.time_budget is not None else [])]
    if a.command == "one":
        x = next(x for x in looks if x.id == a.select[0])
        return classify(x, Path(a.out), a.measure, a.stages, more or None)["rc"]
    mixed = 0
    for i, x in enumerate(looks):
        out = Path(a.out) / x.id
        old = finished(out)
        if old is not None and not a.redo:
            if old.get("mode", "thorough" if "thorough" in old else "quick") != mode_of(more):
                print(f"[{i + 1}/{len(looks)}] {x.id}: {out} holds a run of the other mode: another --out, or --redo", flush=True)
                mixed += 1
            continue
        waited = wait_gpu(a.wait_gpu) if a.wait_gpu else 0.0
        # one process per look: the GPU is released between looks, and a crash ends one look only
        r = subprocess.run([sys.executable, "-m", "tools.wideband_looks", "one", "--select", x.id, "--out", str(out), "--measure", a.measure,
                            "--min-rate", str(a.min_rate), "--max-rate", str(a.max_rate),
                            "--stages", a.stages, *more], capture_output=True, text=True)
        if r.returncode == 0:
            info = json.loads((out / "run.json").read_text())
            print(f"[{i + 1}/{len(looks)}] {x.id}: {info['run_seconds']:.0f} s (waited {waited:.0f}), {info['stage_fallbacks']} stage fallbacks", flush=True)
        else:
            print(f"[{i + 1}/{len(looks)}] {x.id}: FAILED\n{r.stderr[-2000:]}", flush=True)
    return int(mixed > 0)


if __name__ == "__main__":
    sys.exit(main())
