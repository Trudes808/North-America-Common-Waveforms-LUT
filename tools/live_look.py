"""One live look, or a campaign of them: capture off the air, detect, classify, score, draw. Receive only.

    python -m tools.live_look ports                                     # does any port hear a signal? (short receive-only scan)
    python -m tools.live_look look --near 889e6 [--fc 875e6] [--rate 61.44e6] [--radio n320] [--name cell850]
    python -m tools.live_look campaign --targets cell850 fm wifi24 --looks 4 --seed 1
    python -m tools.live_look replay <capture folder>                   # steps 3 to 6 again on a look already taken
    python -m tools.live_look capture --centres 500e6 700e6 --rate 200e6 --seconds 0.1 --allow-deaf --name survey
                                                                        # steps 1 and 2 only, several tunings after one port scan

What `look` does:
  1. asks the radio who holds it (`claimed: False`) and scans the port at a few references that are on the air everywhere
     (an LTE or NR carrier, an FM station, Wi-Fi bursts); a port that hears none of them is deaf, and the look is refused
     unless --allow-deaf, which marks it `argus:deaf_port` and never counts it as a validation;
  2. captures 0.3 to 1 s at a real rate of the radio, 50 MSps or more unless asked otherwise, centred so that the target
     lies at random in the usable 80 % of the band (every third draw near its edge), not on the centre;
  3. runs the detector on every frame (tools/detect_look.py);
  4. runs `nacw classify` (every possibility; --quick for the first answers), and `nacw live` with --live;
  5. scores the labels against the truth table (tools/wideband_scorecard.py): it was made on this bench's site;
  6. draws the stage figure (tools/plot_spectrograms.py --box-levels).
Everything goes to ~/NACW-live/<date>_<name>/: the recording in the collector's SigMF layout
(tools/collect_common_waveforms.py takes it), report/, figure/, look.json. Captures never go into the repository or under
/srv/shared. `--discard` deletes the IQ once it is scored. Reports hold what `nacw classify` writes; look.json and what is
printed hold waveforms, levels and counts only, no identity read off the air.

The tool only ever starts UHD's rx_samples_to_file: nothing here can transmit or change a radio's settings. If a capture
fails because the radio is in use, it stops and says so. One capture at a time on the bench: before each one it waits until no
rx_samples_to_file of any user is running. The radio's serial goes into the recording's metadata (argus:radio_serial), so that
file mode finds the receiver's profile (tools/receiver_profile.py).
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

import numpy as np

from nacw.integrations.usrp_rates import achievable_rates

UHD = Path(os.environ.get("NACW_UHD", "~/opt/uhd-deb/root")).expanduser()
LIVE_ROOT = Path("~/NACW-live").expanduser()
RADIOS = {  # address, the ports (channel, connector) for looks below / above 1.5 GHz as they were wired in November, gains
    "n320": {"args": "addr=192.168.10.2", "low": (1, "TX/RX"), "high": (0, "TX/RX"), "gain": 50.0, "max_gain": 60.0},
    "x310": {"args": "addr=192.168.40.2", "low": (0, "TX/RX"), "high": (1, "TX/RX"), "gain": 25.0, "max_gain": 31.5}}
# known receiver spurs (Hz): lines found on open ports, never a sign of an antenna
SPURS = {"n320": [99.54e6, 2455e6, 2457.95e6], "x310": [200e6 * k for k in range(1, 31)]}
# references: centre, what to look for ("plateau": a block of at least so many Hz; "burst": the same in the peak-hold)
REFERENCES = {"low": [(751e6, "plateau", 3e6), (881.5e6, "plateau", 3e6), (95e6, "plateau", 1e5)],
              "high": [(1960e6, "plateau", 3e6), (2132e6, "plateau", 3e6), (2437e6, "burst", 10e6)]}
EDGE_DB = 4.0
TARGETS = {"fm": 94.7e6, "atsc": 521e6, "cell700": 751e6, "p25": 853.1e6, "cell850": 889e6, "ism900": 915e6, "paging": 930.5e6, "adsb": 1090e6,
           "pcs": 1952.5e6, "aws": 2137.5e6, "wifi24": 2437e6, "nr2500": 2506.95e6, "cband": 3709.9e6, "wifi5": 5220e6, "noaa": 162.4e6}


class RadioBusy(RuntimeError):
    pass


def uhd_env() -> dict:
    lib = f"{UHD}/usr/lib/aarch64-linux-gnu:{UHD}/usr/lib"
    return dict(os.environ, LD_LIBRARY_PATH=lib, PATH=f"{UHD}/usr/bin:" + os.environ.get("PATH", ""))


def rx_binary() -> Path:
    return UHD / "usr/libexec/uhd/examples/rx_samples_to_file"


def find(radio: str) -> dict:
    """What uhd_find_devices says of the radio: {found, claimed (None when it does not say), serial}."""
    for k in range(3):                                    # discovery is one UDP exchange: a lost packet is not a missing radio
        r = subprocess.run([str(UHD / "usr/bin/uhd_find_devices"), "--args", RADIOS[radio]["args"]], env=uhd_env(), capture_output=True,
                           text=True, timeout=60)
        if "Device Address" in r.stdout:
            break
        time.sleep(2)
    m = re.search(r"claimed:\s*(\w+)", r.stdout)
    s = re.search(r"serial:\s*(\S+)", r.stdout)
    return {"found": "Device Address" in r.stdout, "claimed": m.group(1).lower() == "true" if m else None, "serial": s.group(1) if s else ""}


def wait_idle(max_wait_s: float = 600.0) -> float:
    """Wait until no rx_samples_to_file runs on this machine, whoever started it; seconds waited. RadioBusy past max_wait_s."""
    t0 = time.time()
    while subprocess.run(["pgrep", "-x", "rx_samples_to_f"], capture_output=True).returncode == 0:      # the kernel keeps 15 letters
        if time.time() - t0 > max_wait_s:
            raise RadioBusy("another capture has been running on this machine for " + f"{max_wait_s:.0f} s")
        time.sleep(2)
    return time.time() - t0


def grab(radio: str, port: tuple, fc: float, rate: float, seconds: float, gain: float) -> np.ndarray:
    """A short look into memory (the port scan): complex64, full scale 1."""
    ch, ant = port
    wait_idle()
    with tempfile.NamedTemporaryFile(dir="/dev/shm", suffix=".dat") as f:
        r = subprocess.run([str(rx_binary()), "--args", RADIOS[radio]["args"], "--file", f.name, "--type", "short", "--nsamps",
                            str(int(seconds * rate)), "--rate", str(rate), "--freq", str(fc), "--gain", str(gain), "--ant", ant,
                            "--channel", str(ch)], env=uhd_env(), capture_output=True, text=True, timeout=120)
        raw = np.fromfile(f.name, dtype="<i2")
    if raw.size < 1000:
        text = r.stdout + r.stderr
        if re.search(r"claimed|in use|busy|another", text, re.I):
            raise RadioBusy(f"{radio} is in use: {text.strip()[-200:]}")
        raise RuntimeError(f"{radio} gave no samples: {text.strip()[-300:]}")
    return ((raw[0::2].astype(np.float32) + 1j * raw[1::2].astype(np.float32)) / 32768.0).astype(np.complex64)


def blocks(x: np.ndarray, fc: float, rate: float, kind: str, min_hz: float, spurs=(), db: float = 5.0) -> list[tuple[float, float, float]]:
    """(lo, hi, mean dB) of every block at least min_hz wide standing `db` over the floor, in the mean spectrum (plateau) or
    in the upper percentile over time (burst), with a steep edge on at least one side (EDGE_DB within a fraction of a MHz, away
    from the centre line). The edge is what tells a carrier from the receiver itself: a deaf N320 port shows a smooth 24 MHz
    hump, 7 dB over the band's ends, centred on whatever it is tuned to. The centre line and the known spurs are masked."""
    n = 1024 if min_hz >= 1e6 else 8192
    m = len(x) // n
    S = np.abs(np.fft.fftshift(np.fft.fft(x[: m * n].reshape(m, n) * np.hanning(n).astype(np.float32), axis=1), axes=1)) ** 2
    if kind == "burst":                                   # 1 ms rows, so that noise peaks average out
        k = max(1, int(1e-3 * rate / n))
        S = S[: m // k * k].reshape(-1, k, n).mean(axis=1)
        P = np.percentile(S, 98, axis=0) / np.median(np.percentile(S, 98, axis=0)) * np.median(S)
        P = np.maximum(P, S.mean(axis=0))
    else:
        P = S.mean(axis=0)
    f = fc + (np.arange(n) - n // 2) * rate / n
    ok = np.abs(f - fc) < 0.42 * rate
    d = 10 * np.log10(P / np.percentile(P[ok], 10 if kind == "plateau" else 25))
    raw = d.copy()
    d[np.abs(f - fc) < 0.3e6] = 0.0
    for s in spurs:
        d[np.abs(f - s) < 0.15e6] = 0.0
    hot = (d >= db) & ok
    out, i = [], 0
    while i < n:
        if not hot[i]:
            i += 1
            continue
        j = i
        while j < n and hot[j]:
            j += 1
        w = max(2, int(min(0.3e6, 0.4 * (j - i) * rate / n) / (rate / n)))

        def step(k: int, sgn: int) -> float:              # inside minus outside across the edge at bin k (sgn: outwards)
            if abs(f[min(max(k, 0), n - 1)] - fc) < 0.45e6 or not (w * 2 < k < n - w * 2):
                return 0.0
            a, b = sorted((k - sgn * w, k)), sorted((k + sgn * w, k + 2 * sgn * w))
            return float(np.median(raw[a[0]: a[1]]) - np.median(raw[b[0]: b[1]]))
        if (j - i) * rate / n >= min_hz and max(step(i, -1), step(j - 1, 1)) >= EDGE_DB:
            out.append((float(f[i]), float(f[j - 1]), round(float(d[i:j].mean()), 1)))
        i = j
    return out


def hears(radio: str, port: tuple, group: str, gain: float | None = None) -> dict:
    """The port scan: {hears, seen: [reference MHz, blocks]}."""
    seen = []
    for fc, kind, width in REFERENCES[group]:
        x = grab(radio, port, fc, 50e6, 0.2 if kind == "burst" else 0.05, gain or RADIOS[radio]["max_gain"] - 5)
        b = blocks(x, fc, 50e6, kind, width, SPURS[radio])
        if width < 1e6:                                   # FM: at least two stations, on their 200 kHz channels
            b = [c for c in b if 87.8e6 <= 0.5 * (c[0] + c[1]) <= 108e6]
            b = b if len(b) >= 2 else []
        if b:
            seen.append({"reference_mhz": fc / 1e6, "blocks_mhz_db": [[round(lo / 1e6, 2), round(hi / 1e6, 2), d] for lo, hi, d in b[:6]]})
    return {"radio": radio, "channel": port[0], "port": port[1], "group": group, "hears": bool(seen), "seen": seen}


def rates_of(radio: str, lo: float = 50e6) -> list[float]:
    return achievable_rates(radio, lo) if radio != "x310" else [r for r in achievable_rates("x310", lo) if abs(200e6 / r - round(200e6 / r)) < 1e-6]


def draw_look(rng, target: float, radio: str, k: int = 0, min_rate: float = 50e6, max_rate: float = 250e6) -> tuple[float, float]:
    """(centre, rate) of a look near the target: a real rate, the target anywhere in the usable 80 %; every third draw puts
    it in the outer fifth of that."""
    rs = [r for r in rates_of(radio, min_rate) if r <= max_rate]
    rate = float(rs[rng.integers(len(rs))])
    off = rng.uniform(0.32, 0.40) if k % 3 == 2 else rng.uniform(0.02, 0.40)
    fc = target + off * rate * (1 if rng.random() < 0.5 else -1)
    return max(round(fc / 1e4) * 1e4, 30e6), rate


def capture(radio: str, port: tuple, fc: float, rate: float, seconds: float, gain: float, out: Path, note: str) -> Path:
    """The collector takes the look (its SigMF layout and metadata); returns the .sigmf-meta."""
    wait_idle()
    r = subprocess.run([sys.executable, "-m", "tools.collect_common_waveforms", "--out", str(out), "--freqs", f"{fc:.0f}", "--rates", f"{rate:.3f}",
                        "--dur", f"{seconds:.3f}", "--args", RADIOS[radio]["args"], "--radio", radio, "--channel", str(port[0]), "--ant", port[1],
                        "--gain", f"{gain:g}", "--rx-bin", str(rx_binary()), "--backend", "rx_samples_to_file", "--site", note],
                       env=uhd_env(), capture_output=True, text=True, cwd=Path(__file__).resolve().parents[1])
    metas = sorted(out.glob("*/*.sigmf-meta"), key=lambda p: p.stat().st_mtime)
    if r.returncode != 0 or not metas:
        raise RuntimeError(f"capture failed: {(r.stdout + r.stderr).strip()[-600:]}")
    return metas[-1]


def mark(meta: Path, serial: str, deaf: bool) -> None:
    """The radio's serial and, for a port that hears nothing, argus:deaf_port into a recording's metadata."""
    m = json.loads(meta.read_text())
    if serial:
        m["global"]["argus:radio_serial"] = serial
    if deaf:
        m["global"]["argus:deaf_port"] = True
    meta.write_text(json.dumps(m, indent=2))


def process(meta: Path, folder: Path, site: str, device: str, measure: str, stages: str, live: bool, figure: bool, quick: bool = False) -> dict:
    """Steps 3 to 6 on a recording: masks, report, score, figure."""
    from nacw import cli
    from nacw.core import stage_engine
    from tools import detect_look
    from tools.wideband_scorecard import TRUTH, read, score_look
    m = json.loads(meta.read_text())
    rate, fc = float(m["global"]["core:sample_rate"]), float(m["captures"][0]["core:frequency"])
    det = detect_look.detect(meta, device)
    rep = folder / "report"
    stage_engine.reset_fallbacks()
    cli.main(["classify", str(meta.parent), "--masks", "M12S", "--no-write", *(["--quick", "--attempt-decode"] if quick else []), "--quiet", "--report-dir", str(rep),
              "--measure", measure, "--stages", stages])
    for p in rep.glob("sdw_*.json"):
        p.unlink()
    s = score_look(rep, read(TRUTH), site, rate, fc)
    res = {"mode": "quick" if quick else "thorough", "rate": rate, "fc": fc, "detector": det, "stage_fallbacks": stage_engine.fallback_count(), "boxes": s["boxes"], "box_levels": s["box_levels"],
           "tracks": s["tracks"], "tracks_unlabelled": s["tracks_open"], "emitters": [{k: e[k] for k in ("waveform", "fc_hz", "level")} for e in s["emitters"]],
           "services": [{k: e[k] for k in ("waveform", "fc_hz", "boxes", "guess", "verified", "confirmed")} for e in s["services"]],
           "not_in_truth": [{k: u[k] for k in ("f_lo_hz", "f_hi_hz", "label", "level")} for u in s["unexpected"]]}
    if live:
        cli.main(["live", str(meta.parent), "--masks", "M12S", "--report-dir", str(folder / "live"), "--quiet", "--stages", stages])
        led = json.loads((folder / "live" / "ledger.json").read_text())
        ents = led.get("entries", led if isinstance(led, list) else [])
        res["live_entries"] = len(ents)
    if figure:
        from tools import plot_spectrograms
        plot_spectrograms.main([str(meta.parent), "--masks", "M12S", "--report", str(rep), "--box-levels", "--out", str(folder / "figure")])
        res["figure"] = [str(p) for p in sorted((folder / "figure").rglob("*.png"))]
    return res


def summary(res: dict) -> str:
    c = Counter(e["level"] for e in res["emitters"])
    b = res["box_levels"]
    return (f"{res['fc'] / 1e6:.2f} MHz at {res['rate'] / 1e6:g} MSps: {res['boxes']} boxes ({b['open']} open, {b['guess']} guess, {b['verified']} verified, "
            f"{b['confirmed']} confirmed); known emitters: {c['confirmed']} confirmed, {c['verified']} verified, {c['guess']} guess, {c['open']} open, "
            f"{c['nothing']} without a box; {len(res['not_in_truth'])} labels outside the truth table" + ("; DEAF PORT, not a validation" if res.get("deaf") else ""))


def one(a, target: float, name: str, fc: float | None, rate: float | None, k: int, rng, scan_cache: dict) -> dict:
    d_fc, d_rate = draw_look(rng, target, a.radio, k, a.min_rate, a.max_rate)
    if rate is None and fc is None:
        fc, rate = d_fc, d_rate
    elif rate is None:
        rate = d_rate
    elif fc is None:
        fc = target + (d_fc - target) / d_rate * rate
    rate = min(rates_of(a.radio, 1e6), key=lambda r: abs(r - rate))
    group = "low" if fc < 1.5e9 else "high"
    port = (a.channel, a.ant) if a.channel is not None else RADIOS[a.radio][group]
    st = find(a.radio)
    if not st["found"]:
        raise RuntimeError(f"{a.radio} not found")
    if st["claimed"]:
        raise RadioBusy(f"{a.radio} is claimed by somebody else")
    if (port, group) not in scan_cache:
        scan_cache[(port, group)] = hears(a.radio, port, group)
    scan = scan_cache[(port, group)]
    if not scan["hears"] and not a.allow_deaf:
        raise RuntimeError(f"{a.radio} ch{port[0]} {port[1]} hears none of the references ({', '.join(f'{f / 1e6:g}' for f, _, _ in REFERENCES[group])} MHz): "
                           "no antenna? A look on a deaf port validates nothing (--allow-deaf takes it to prove the chain)")
    folder = LIVE_ROOT / f"{dt.date.today().isoformat()}_{name}"
    folder.mkdir(parents=True, exist_ok=True)
    seconds = float(np.clip(a.seconds, 0.05, 1.0))
    meta = capture(a.radio, port, fc, rate, seconds, a.gain or RADIOS[a.radio]["gain"], folder, "deaf port, chain check" if not scan["hears"] else "live look")
    mark(meta, st["serial"], not scan["hears"])
    res = {"radio": a.radio, "port": list(port), "scan": scan, "deaf": not scan["hears"], "target_hz": target, "offset": round((target - fc) / rate, 3),
           "recording": str(meta), **process(meta, folder, a.site, a.device, a.measure, a.stages, a.live, not a.no_figure, a.quick)}
    if a.discard:
        shutil.rmtree(meta.parent)
        res["recording"] = "deleted"
    (folder / "look.json").write_text(json.dumps(res, indent=1))
    print(summary(res) + f" -> {folder}", flush=True)
    return res


def capture_only(a) -> list[Path]:
    """`capture`: steps 1 and 2 at every --centres, the port of each band scanned once; the recordings' metadata files."""
    out, scans = [], {}
    rate = min(rates_of(a.radio, 1e6), key=lambda r: abs(r - (a.rate or 100e6)))
    folder = LIVE_ROOT / f"{dt.date.today().isoformat()}_{a.name or 'capture_' + a.radio}"
    folder.mkdir(parents=True, exist_ok=True)
    for fc in a.centres:
        group = "low" if fc < 1.5e9 else "high"
        port = (a.channel, a.ant) if a.channel is not None else RADIOS[a.radio][group]
        if (port, group) not in scans:
            scans[(port, group)] = hears(a.radio, port, group)["hears"]
        if not scans[(port, group)] and not a.allow_deaf:
            raise RuntimeError(f"{a.radio} ch{port[0]} {port[1]} hears nothing (--allow-deaf captures all the same)")
        wait_idle()
        st = find(a.radio)
        if not st["found"]:
            raise RuntimeError(f"{a.radio} not found")
        if st["claimed"]:
            raise RadioBusy(f"{a.radio} is claimed by somebody else")
        deaf = not scans[(port, group)]
        meta = capture(a.radio, port, fc, rate, float(np.clip(a.seconds, 0.05, 1.0)), a.gain or RADIOS[a.radio]["gain"], folder,
                       "deaf port, receiver survey" if deaf else "live look")
        mark(meta, st["serial"], deaf)
        out.append(meta)
        print(f"{a.radio} {fc / 1e6:.3f} MHz at {rate / 1e6:g} MSps{', deaf port' if deaf else ''} -> {meta}", flush=True)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=("ports", "look", "campaign", "replay", "capture"))
    ap.add_argument("folder", nargs="?", help="replay: the capture folder (holding the .sigmf-meta)")
    ap.add_argument("--radio", default="n320", choices=sorted(RADIOS))
    ap.add_argument("--near", default=None, help=f"target frequency in Hz or a name ({', '.join(TARGETS)})")
    ap.add_argument("--targets", nargs="+", default=["fm", "cell700", "p25", "pcs", "wifi24"])
    ap.add_argument("--looks", type=int, default=3, help="campaign: looks per target")
    ap.add_argument("--centres", nargs="+", type=float, default=None, help="capture: the tunings, Hz")
    ap.add_argument("--fc", type=float, default=None, help="centre (default: drawn)")
    ap.add_argument("--rate", type=float, default=None, help="rate (default: drawn from the radio's list)")
    ap.add_argument("--min-rate", type=float, default=50e6)
    ap.add_argument("--max-rate", type=float, default=250e6)
    ap.add_argument("--seconds", type=float, default=0.5)
    ap.add_argument("--gain", type=float, default=None)
    ap.add_argument("--channel", type=int, default=None)
    ap.add_argument("--ant", default="TX/RX", help="with --channel: the connector to receive on")
    ap.add_argument("--name", default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--site", default="n320", help="whose truth rows to score with")
    ap.add_argument("--allow-deaf", action="store_true")
    ap.add_argument("--live", action="store_true", help="also replay the look through the live loop")
    ap.add_argument("--no-figure", action="store_true")
    ap.add_argument("--quick", action="store_true", help="nacw classify --quick: the first answers instead of every possibility")
    ap.add_argument("--discard", action="store_true", help="delete the IQ once the look is scored")
    ap.add_argument("--device", default="cpu", help="detector: cpu or cuda")
    ap.add_argument("--measure", default="batch")
    ap.add_argument("--stages", default="host")
    a = ap.parse_args(argv)
    if a.command == "replay":
        meta = next(p for p in Path(a.folder).expanduser().glob("*.sigmf-meta"))
        res = process(meta, meta.parent.parent, a.site, a.device, a.measure, a.stages, a.live, not a.no_figure, a.quick)
        res["deaf"] = bool(json.loads(meta.read_text())["global"].get("argus:deaf_port"))
        (meta.parent.parent / "look.json").write_text(json.dumps(res, indent=1))
        print(summary(res))
        return 0
    try:
        if a.command == "ports":
            st = find(a.radio)
            print(json.dumps(st))
            if not st["found"] or st["claimed"]:
                return 1
            heard = False
            for ch in (0, 1):
                for ant in ("TX/RX", "RX2"):
                    for group in ("low", "high"):
                        s = hears(a.radio, (ch, ant), group)
                        heard |= s["hears"]
                        print(f"{a.radio} ch{ch} {ant:5s} {group:4s}: {'HEARS ' + json.dumps(s['seen']) if s['hears'] else 'nothing'}", flush=True)
            return 0 if heard else 2
        if a.command == "capture":
            if not a.centres:
                ap.error("capture needs --centres")
            capture_only(a)
            return 0
        rng = np.random.default_rng(a.seed)
        scans: dict = {}
        if a.command == "look":
            if a.near is None and a.fc is None:
                ap.error("look needs --near or --fc")
            t = TARGETS.get(str(a.near), None) or float(a.near if a.near is not None else a.fc)
            one(a, t, a.name or (a.near if a.near in TARGETS else f"{t / 1e6:g}MHz"), a.fc, a.rate, 0, rng, scans)
            return 0
        for t in a.targets:
            for k in range(a.looks):
                one(a, TARGETS.get(t) or float(t), f"{a.name or 'campaign'}_{t}_{k}", None, a.rate, k, rng, scans)
        return 0
    except RadioBusy as ex:
        print(f"stopped: {ex}", file=sys.stderr)
        return 3
    except RuntimeError as ex:
        print(f"stopped: {ex}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
