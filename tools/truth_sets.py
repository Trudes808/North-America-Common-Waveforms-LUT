"""The labelled datasets of the truth run (phase 22T), one small adapter each: tools/truth_run.py runs and scores what they yield.

An adapter is a generator of `Case`s: one recording (or a piece of one), the frequency it is presented at, and its true emissions. The datasets are read only: `prepare`
writes a metadata file of our own into a scratch folder beside a symbolic link to the samples (or beside a cut of them, which the runner deletes after the run).

Names of cases are made here and hold no site, device or person. Of LoRaIQ's table only the columns named in LORA_COLS are read (it also holds payloads and positions).
$NACW_TRUTH_DATA names the folder of the datasets.
"""
from __future__ import annotations

import csv
import json
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get("NACW_TRUTH_DATA", "/srv/shared/Datasets"))
NP = {"cf32_le": np.complex64, "cf64_le": np.complex128}
LORA_COLS = ("rx_sample_rate", "bandwidth", "sf", "cr", "area_type", "cfo", "snr", "sigmf_file", "sigmf_file_offset", "sigmf_file_n_samples")


@dataclass
class Case:
    name: str                              # unique within the set
    set: str
    data: Path                             # the recording
    dtype: str
    rate: float
    fc: float                              # where it is presented (Hz)
    truth: list                            # [{cls, t0, t1, f_off_lo, f_off_hi, ...}], times from the start of the piece, frequencies from the centre
    recording: str = ""                    # what is resampled for the intervals
    snr: float | None = None
    start: int = 0                         # a piece: its first sample and length
    count: int | None = None
    meta: dict = field(default_factory=dict)
    resample: tuple | None = None          # (up, down): the samples are resampled by this ratio, `rate` is the rate after it

    def samples(self) -> np.ndarray:
        """The piece as complex64, resampled where the case says so (short recordings only)."""
        size = np.dtype(NP[self.dtype]).itemsize
        x = np.fromfile(self.data, NP[self.dtype], count=-1 if self.count is None else self.count, offset=self.start * size).astype(np.complex64)
        if self.resample:
            from scipy.signal import resample_poly
            x = resample_poly(x, *self.resample).astype(np.complex64)
        return x

    @property
    def seconds(self) -> float:
        n = self.count if self.count else self.data.stat().st_size // np.dtype(NP[self.dtype]).itemsize
        return n * (self.resample[0] / self.resample[1] if self.resample else 1.0) / self.rate

    def emissions(self) -> list[dict]:
        """The truth at the frequencies it is presented at."""
        return [{**{k: v for k, v in e.items() if not k.startswith("f_off")}, "f_lo": self.fc + e["f_off_lo"], "f_hi": self.fc + e["f_off_hi"]} for e in self.truth]


def prepare(c: Case, folder: Path, boxes: str = "truth", copy_to: str = "cf32_le") -> Path:
    """<folder>/<name>.sigmf-meta + link or cut; with boxes == "truth" every true emission is an unlabelled detection, in the order of the truth."""
    folder.mkdir(parents=True, exist_ok=True)
    data = folder / f"{c.name}.sigmf-data"
    if data.is_symlink() or data.exists():
        data.unlink()
    dtype = c.dtype
    if c.resample:
        c.samples().tofile(data)
        dtype = "cf32_le"
    elif c.count is None:
        data.symlink_to(c.data)
    else:
        x = np.memmap(c.data, dtype=NP[c.dtype], mode="r", offset=c.start * np.dtype(NP[c.dtype]).itemsize, shape=(c.count,))
        with open(data, "wb") as f:
            for k in range(0, c.count, 1 << 24):
                x[k: k + (1 << 24)].astype(NP[copy_to]).tofile(f)
        dtype = copy_to
    em = c.emissions()
    anns = [{"core:sample_start": int(round(e["t0"] * c.rate)), "core:sample_count": max(1, int(round((e["t1"] - e["t0"]) * c.rate))),
             "core:freq_lower_edge": e["f_lo"], "core:freq_upper_edge": e["f_hi"], "core:label": "signal"} for e in em] if boxes == "truth" else []
    meta = {"global": {"core:datatype": dtype, "core:sample_rate": c.rate, "core:version": "1.0.0"},
            "captures": [{"core:sample_start": 0, "core:frequency": c.fc}], "annotations": anns}
    path = folder / f"{c.name}.sigmf-meta"
    path.write_text(json.dumps(meta))
    return path


# ----------------------------------------------------------------------------------------------- the composed scene and its LTE companion
def _argus(folder: str, name: str, fc: float, lib: Path, select=None):
    side = {}
    for p in sorted((ROOT / "ARGUS" / folder).glob("*.sigmf-meta")):
        stem = p.name[: -len(".sigmf-meta")]
        if select and not any(s in stem for s in select):
            continue
        m = json.loads(p.read_text())
        rate, truth = float(m["global"]["core:sample_rate"]), []
        for a in m["annotations"]:
            var = a.get("wfgt:variation", "")
            if var and var not in side:
                side[var] = json.loads((lib / a["wfgt:class"] / f"{var}.json").read_text())["durationSeconds"]
            s, n = a["core:sample_start"], a["core:sample_count"]
            truth.append({"cls": a["core:label"], "var": var, "t0": s / rate, "t1": (s + n) / rate, "f_off_lo": a["core:freq_lower_edge"], "f_off_hi": a["core:freq_upper_edge"],
                          **({"packet_s": side[var]} if var else {})})
        yield Case(stem, name, p.with_name(stem + ".sigmf-data"), "cf32_le", rate, fc, truth, stem, float(m["global"]["wfgt:snr_db"]))


def scene(fc: float = 2000e6, select=None, **_):
    yield from _argus("main_captures", "scene", fc, ROOT / "ARGUS/original_tx_files", select)


def scene_lte(fc: float = 2000e6, select=None, **_):
    yield from _argus("OOD_captures/LTE", "scene_lte", fc, ROOT / "ARGUS/original_tx_files", select)


# ----------------------------------------------------------------------------------------------- T-PRIME
def _tprime(p: Path, name: str, rate: float, emissions: list, group: str, meta: dict):
    n = p.stat().st_size // 16
    half = 0.5 * rate
    truth = [{"cls": c, "t0": 0.0, "t1": n / rate, "f_off_lo": max(-half, off - 10e6), "f_off_hi": min(half, off + 10e6)} for c, off in emissions]
    return Case(name, "tprime", p, "cf64_le", rate, 2442e6, truth, group, None, meta=meta)


def tprime(n: int = 10, seed: int = 22, select=None, **_):
    """`n` files of every room and protocol, `n` // 2 of every overlap, rate and ordered pair, all rooms' noise folders."""
    rng = np.random.default_rng(seed)
    base = ROOT / "T-PRIME"
    for room in sorted((base / "DATASET3_0").iterdir()):
        for d in sorted(q for q in room.iterdir() if q.is_dir()):
            proto = d.name.split("_")[0].replace("802.11", "")
            if proto not in ("b", "g", "n", "ax", "noise") or "upsampled" in d.name or d.name.endswith("_z"):
                continue                                                             # undocumented variants
            files = sorted(d.glob("*.bin"))
            for k in sorted(rng.choice(len(files), min(n, len(files)), replace=False)):
                em = [] if proto == "noise" else [(f"wifi_{proto}", 0.0)]
                name = f"{room.name}_{d.name.replace('.', '')}_{k:04d}"
                if not select or any(s in name for s in select):
                    yield _tprime(files[k], name, 31.25e6, em, f"{room.name}/{d.name}", {"proto": proto, "power": d.name.split("_")[1] if "power" in room.name else ""})
    for sr, rate in (("SR20MHZ", 20e6), ("SR625MHZ", 62.5e6)):
        for ov, off in (("OVERLAP25", 15e6), ("OVERLAP50", 10e6)):
            for d in sorted((base / "DATASET3_3" / sr / ov).iterdir()):
                pair = [(a, d.name[len(a):]) for a in ("ax", "b", "g", "n") if d.name.startswith(a) and d.name[len(a):] in ("ax", "b", "g", "n")][0]
                files = sorted(d.glob("*.bin"))
                for k in sorted(rng.choice(len(files), max(1, n // 2), replace=False)):
                    name = f"pair_{sr}_{ov}_{d.name}_{k:04d}"
                    if not select or any(s in name for s in select):
                        yield _tprime(files[k], name, rate, [(f"wifi_{pair[0]}", 0.0), (f"wifi_{pair[1]}", off)], f"{sr}/{ov}/{d.name}", {"proto": "+".join(pair), "overlap": ov})


def tprime_clock(n: int = 10, seed: int = 22, select=None, **_):
    """The same files at the clock their signals keep. The repetition of the short training field (0.8 us) spans 15.6 samples in the recordings said to be at 31.25 MSps (10.4 in
    RM_573C_1), so against the standard's clock they are at 19.53 (13.02) MSps; resampled here to 20. The 802.11b chips run at the 20 MSps of the OFDM samples instead of 11 Mchip/s; in the
    pairs both transmitters share one recording, so 802.11b stays too fast there. The recordings at 62.5 MSps keep their rate but are centred on 2450 MHz, not 2442. All found in the first trial."""
    for c in tprime(n, seed, select):
        proto, single = c.meta["proto"], not c.name.startswith("pair")
        if c.rate == 20e6:
            c.resample = None
        elif c.rate == 62.5e6:
            c.fc = 2450e6
        else:
            up, down = (192, 125) if c.recording.startswith("RM_573C_1") else (128, 125)
            c.resample, c.rate = ((up * 20, down * 11) if proto == "b" else (up, down)), 20e6
        total = c.data.stat().st_size // 16 * (c.resample[0] / c.resample[1] if c.resample else 1.0) / c.rate
        for i, e in enumerate(c.truth):
            off = 2442e6 - c.fc + (0.0 if i == 0 else 15e6 if c.meta["overlap"] == "OVERLAP25" else 10e6)
            e.update(t1=total, f_off_lo=max(-c.rate / 2, off - 10e6), f_off_hi=min(c.rate / 2, off + 10e6))
            if e["cls"] == "wifi_b" and not single:
                e["clock"] = 20 / 11
        c.set = "tprime_clock"
        yield c


# ----------------------------------------------------------------------------------------------- the 900 MHz field set
X410 = {"OFDM": "OFDM", "ssm": "SSM", "hoppedssm": "SSM_hopped", "LoRa": "LoRa", "5GNR": "5GNR_915", "Zigbee": "Zigbee_915", "Nbiot": "NBIoT_915", "smart_meter": "smart_meter", "noise": "noise"}


def x410(piece_s: float = 1.0, select=None, **_):
    """One piece of `piece_s` from the middle of every chunk. Chunks its metadata marks as crossed by ambient smart meters are left out (their truth is not complete)."""
    for d, cls in X410.items():
        base = ROOT / "x410_recordings/CleanedData" / d
        for k, m in enumerate(json.loads((base / "metadata.json").read_text())):
            name = f"x410_{cls}_{k:02d}"
            if m.get("interference", "none") != "none" or (select and not any(s in name for s in select)):
                continue
            p, rate = base / m["file_name"], float(m["sample_rate_hz"])
            total = p.stat().st_size // 8
            n = int(min(total, piece_s * rate))
            em = [] if cls == "noise" else [{"cls": cls, "t0": 0.0, "t1": n / rate, "f_off_lo": m["freq_lo"] * 1e6 - 915e6, "f_off_hi": m["freq_hi"] * 1e6 - 915e6}]
            yield Case(name, "x410", p, "cf32_le", rate, 915e6, em, name, m.get("approx_snr_db"), (total - n) // 2, n, {"scaling_error": m["scaling error"]})


# ----------------------------------------------------------------------------------------------- LoRaIQ
def loraiq(n: int = 400, seed: int = 22, fc: float = 862.5e6, select=None, **_):
    """`n` frames, the same number of every radio configuration and area type, SNR drawn evenly over its range (five strata) within each."""
    rng = np.random.default_rng(seed)
    with open(ROOT / "LoRaIQ/dataset.csv", newline="") as f:
        rd = csv.reader(f)
        head = next(rd)
        ix = [head.index(c) for c in LORA_COLS]
        rows = [tuple(r[i] for i in ix) for r in rd]
    strata: dict = {}
    for r in rows:
        snr = float(r[6])
        s = int(np.searchsorted([-10, -5, 0, 10], snr))
        strata.setdefault((r[2], r[4], s), []).append(r)
    each = max(1, n // len(strata))
    for key in sorted(strata):
        pool = strata[key]
        for j, k in enumerate(sorted(rng.choice(len(pool), min(each, len(pool)), replace=False))):
            r = dict(zip(LORA_COLS, pool[k]))
            rate, bw = float(r["rx_sample_rate"]), float(r["bandwidth"])
            p = ROOT / "LoRaIQ" / (r["sigmf_file"].removeprefix("./") + ".sigmf-data")
            total = p.stat().st_size // 8
            t0 = min(float(r["sigmf_file_offset"]), total - 1) / rate
            name = f"loraiq_sf{key[0]}_{key[1]}_{key[2]}_{j:03d}"
            if select and not any(s in name for s in select):
                continue
            off = float(r["cfo"])
            yield Case(name, "loraiq", p, "cf32_le", rate, fc, [{"cls": "LoRa", "t0": t0, "t1": total / rate, "f_off_lo": off - bw / 2, "f_off_hi": off + bw / 2, "sf": int(r["sf"]), "bw": bw}],
                       name, float(r["snr"]), meta={"area": r["area_type"]})


# ----------------------------------------------------------------------------------------------- low rates
def powder(n: int = 40, seed: int = 22, fc: float = 2685e6, select=None, **_):
    """With another `fc` the Wi-Fi recordings only, presented there. Every LTE and NR recording twice: at 7.69 MSps, as its metadata says, and at 7.68 (`_r768`), the rate at which LTE's 5 ms repetition fits (found in the first trial)."""
    rng = np.random.default_rng(seed)
    for kind, cls, bw in (("4G", "LTE_POWDER", 4.5e6), ("5G", "NR_POWDER", 4.5e6), ("WiFi", "wifi_a", 4.2e6)):
        if fc != 2685e6 and kind != "WiFi":
            continue
        files = sorted((ROOT / "POWDER/GlobecomPOWDER").glob(f"{kind}_*.bin"))
        for k in sorted(rng.choice(len(files), min(n, len(files)), replace=False)):
            total = files[k].stat().st_size // 8
            for rate in (5e6,) if kind == "WiFi" else (7.69e6, 7.68e6):
                name = f"powder_{kind}_{k:02d}" + ("_r768" if rate == 7.68e6 else "")
                if select and not any(s in name for s in select):
                    continue
                yield Case(name, "powder", files[k], "cf32_le", rate, fc, [{"cls": cls, "t0": 0.0, "t1": total / rate, "f_off_lo": -bw / 2, "f_off_hi": bw / 2,
                                                                                **({"clock": 0.25} if kind == "WiFi" else {})}], f"powder_{kind}_{k:02d}")


def oracle(n: int = 12, seed: int = 22, piece_s: float = 0.5, fc: float = 2450e6, select=None, **_):
    rng = np.random.default_rng(seed)
    files = sorted((ROOT / "ORACLE/KRI-16Devices-RawData").glob("*/*.sigmf-data"))
    for j, k in enumerate(sorted(rng.choice(len(files), n, replace=False))):
        name = f"oracle_{files[k].parent.name}_{j:02d}"
        if select and not any(s in name for s in select):
            continue
        yield Case(name, "oracle", files[k], "cf64_le", 5e6, fc, [{"cls": "wifi_a", "t0": 0.0, "t1": piece_s, "f_off_lo": -2.1e6, "f_off_hi": 2.1e6, "clock": 0.25}], name,
                   None, 0, int(piece_s * 5e6))


def genesys(n: int = 25, seed: int = 22, select=None, **_):
    """The box of the LTE carrier only, from the folder's bandwidth. Nothing else of this set is looked at."""
    rng = np.random.default_rng(seed)
    for folder, mhz, occ in (("5M", 5, 4.5e6), ("10M", 10, 9e6), ("15M", 15, 13.5e6), ("20M", 20, 18e6)):
        files = sorted((ROOT / "GENESYS_CBRS/IEEE_UPLOAD" / folder).glob("*.sigmf-data"))
        for j, k in enumerate(sorted(rng.choice(len(files), n, replace=False))):
            name = f"genesys_{folder}_{j:02d}"
            if select and not any(s in name for s in select):
                continue
            yield Case(name, "genesys", files[k], "cf32_le", 184.32e6, 3600e6, [{"cls": "LTE_CBRS", "t0": 0.0, "t1": 1228800 / 184.32e6, "f_off_lo": -occ / 2, "f_off_hi": occ / 2}], name,
                       meta={"mhz": mhz})


# ----------------------------------------------------------------------------------------------- drones, cut packets, signals without a name
def drone(places=(4,), select=None, **_):
    """DroneDetect_V2, whole files (2 s at 60 MSps about 2437.5 MHz), the files at `places` of every sorted folder in all four conditions. The truth is the aircraft of the folder: one emission over
    the band the receiver passes, so a box is judged by the link it names. Wave 3J tuned on places 0, 2 and 3; no folder has a place above 4."""
    base = ROOT / "DroneDetect_V2"
    for cond in ("CLEAN", "BLUE", "WIFI", "BOTH"):
        for d in sorted((base / cond).iterdir()):
            files = sorted(d.glob("*.dat"))
            for k in places:
                name = f"drone_{cond}_{d.name}_{k}"
                if k < len(files) and (not select or any(s in name for s in select)):
                    n = files[k].stat().st_size // 8
                    yield Case(name, "drone", files[k], "cf32_le", 60e6, 2437.5e6, [{"cls": f"drone_{d.name.split('_')[0]}", "var": f"{cond}_{d.name.split('_')[1]}", "t0": 0.0, "t1": n / 60e6,
                                                                                    "f_off_lo": -29.4e6, "f_off_hi": 29.4e6}], name, meta={"condition": cond, "folder": d.name, "place": k})


RFC = {"CommSignal2": (100, 43560), "CommSignal3": (139, 260000), "CommSignal5G1": (149, 230000), "EMISignal1": (530, 230000)}      # frames, samples in a frame
RFC_HEAD = 2048 // 8                      # the HDF5 files hold one contiguous array of complex64 from byte 2048 on (looked up with h5py, which this environment has not)
RFC_RATES = (10e6, 25e6, 61.44e6)         # assumed: the set does not state the rate
RFC_BANDS = (2440e6, 915e6, 5800e6, 2600e6)


def power_band(x: np.ndarray, share: float = 0.98, n: int = 1024) -> tuple[float, float]:
    """The band that holds the middle `share` of the power, in cycles per sample."""
    k = len(x) // n
    p = np.fft.fftshift(np.mean(np.abs(np.fft.fft(x[: k * n].reshape(k, n) * np.hanning(n), axis=1)) ** 2, axis=0))
    c = np.cumsum(p) / p.sum()
    lo, hi = np.searchsorted(c, [(1 - share) / 2, (1 + share) / 2])
    return (lo - n / 2) / n, (hi + 1 - n / 2) / n


def rfchallenge(n: int = 10, seed: int = 22, fc: float = 2440e6, select=None, **_):
    """`n` frames of each interference class of the training set, at each of three assumed rates; presented at `fc`. The box is the band of 98 % of the frame's power."""
    rng = np.random.default_rng(seed)
    for cls, (frames, size) in RFC.items():
        p = ROOT / "RFChallenge/dataset/interferenceset_frame" / f"{cls}_raw_data.h5"
        assert p.stat().st_size == 2048 + frames * size * 8 + 4112, p.name                  # the layout above, else nothing is read
        for k in sorted(rng.choice(frames, n, replace=False)):
            lo, hi = None, None
            for rate in RFC_RATES:
                name = f"rfc_{cls}_{k:03d}_r{rate / 1e6:g}"
                if select and not any(s in name for s in select):
                    continue
                c = Case(name, "rfchallenge", p, "cf32_le", rate, fc, [], f"rfc_{cls}_{k:03d}", None, RFC_HEAD + int(k) * size, size)
                if lo is None:
                    lo, hi = power_band(c.samples())
                c.truth = [{"cls": cls, "var": f"{rate / 1e6:g} MSps", "t0": 0.0, "t1": size / rate, "f_off_lo": lo * rate, "f_off_hi": hi * rate}]
                yield c


def wisig(n: int = 40, select=None, **_):
    """The packets tools/truth_wisig.py wrote into $NACW_TRUTH_WISIG as plain arrays: 256 samples at 25 MSps from the start of an 802.11a/g frame, 10.2 us."""
    base = Path(os.environ.get("NACW_TRUTH_WISIG", "/nonexistent"))
    for p in sorted(base.glob("wisig_*.npy")):
        with open(p, "rb") as f:
            np.lib.format.read_magic(f)
            shape, _, _ = np.lib.format.read_array_header_1_0(f)
            head = f.tell() // 8
        for k in range(min(n, shape[0])):
            name = f"{p.stem}_{k:02d}"
            if not select or any(s in name for s in select):
                yield Case(name, "wisig", p, "cf32_le", 25e6, 2462e6, [{"cls": "wifi_cut", "var": "equalised" if "_eq_" in p.stem else "raw", "t0": 0.0, "t1": shape[1] / 25e6, "f_off_lo": -8.5e6, "f_off_hi": 8.5e6}],
                           p.stem, None, head + k * shape[1], shape[1])


# ----------------------------------------------------------------------------------------------- a synthetic scene (tests)
def folder(path: str = "", **_):
    """Any folder of `<name>.sigmf-meta` + `<name>.truth.json` (the harness's own test scenes)."""
    for p in sorted(Path(path).glob("*.truth.json")):
        t = json.loads(p.read_text())
        stem = p.name[: -len(".truth.json")]
        m = json.loads(p.with_name(stem + ".sigmf-meta").read_text())
        yield Case(stem, "folder", p.with_name(stem + ".sigmf-data"), m["global"]["core:datatype"], float(m["global"]["core:sample_rate"]), float(m["captures"][0]["core:frequency"]), t["truth"], stem,
                   t.get("snr"))


SETS = {"scene": scene, "scene_lte": scene_lte, "tprime": tprime, "tprime_clock": tprime_clock, "x410": x410, "loraiq": loraiq, "powder": powder, "oracle": oracle, "genesys": genesys, "drone": drone, "rfchallenge": rfchallenge, "wisig": wisig,
        "folder": folder}
