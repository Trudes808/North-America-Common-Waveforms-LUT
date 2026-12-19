"""The original decoder round trip (the f60ea81 frames, seeds and SNRs) now through the evidence ladder.

Each case encodes frames with the encoders the synthetic scenes use (nacw/synth/waveforms, unchanged since f60ea81),
modulates them, adds noise at 10 / 15 / 20 / 30 dB with a random carrier offset (the cases and seeds of
decode_waveforms.py's test) and runs the waveform's verifier and, when it verifies, its demodulator, on the band cut
from an in-memory source centred on the waveform's channel. The level each case reaches and every stage output
(verified, bound, ok, weak, counts, integrity bits, payload, depth, variant, fields) must equal
tests/data/decode_ladder.json. The f60ea81 results (tests/data/decode_f60ea81.json) are left as they were;
tests/data/ladder_changes.md says, per case, what moved and why. Expected on purpose: the scenes' DMR and UAT bursts
carry a sync and random payload, the LTE scenes PSS / SSS only and the FLEX scenes a frame information word in the
pre-phase-2A bit convention, so those reach VERIFIED at most, never CONFIRMED.

    python -m pytest tests/test_decode_synthetic.py
    python -m tests.test_decode_synthetic [--write-baseline]          # report (and re-pin the baseline)
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from nacw.core import registry
from nacw.core.capture import SnippetSource
from nacw.core.types import Emission, Level
from nacw.pipeline.confidence import ladder
from nacw.synth import modulators as sm
from nacw.synth.waveforms.bluetooth_le import ble_adv_bits, ble_adv_pdu
from nacw.synth.waveforms.dect import dect_packet_bits
from nacw.synth.waveforms.dmr import dmr_burst_symbols
from nacw.synth.waveforms.flex import flex_frame_bits
from nacw.synth.waveforms.fm_broadcast import rds_groups
from nacw.synth.waveforms.ieee802154_oqpsk import oqpsk_chips_waveform, zigbee_chips, zigbee_frame_bytes, zigbee_ppdu_symbols
from nacw.synth.waveforms.itron_ert import ert_manchester_chips, scm_packet, scmplus_packet
from nacw.synth.waveforms.lte_downlink import lte_sync_overwrite
from nacw.synth.waveforms.mode_s_adsb_1090 import modes_ppm_waveform, modes_random_message
from nacw.synth.waveforms.p25_phase1 import p25_frame_symbols
from nacw.synth.waveforms.pocsag import pocsag_stream
from nacw.synth.waveforms.uat_978 import uat_frame_bits

from tests._helpers import DATA

HERE = Path(__file__).resolve().parent
BASELINE = DATA / "decode_ladder.json"


def add_noise(x: np.ndarray, fs: float, bw: float, snr_db: float, f_off: float, rng) -> np.ndarray:
    """In-band SNR over `bw` (the f60ea81 definition); the emission is offset by f_off."""
    on = np.abs(x) > 0
    p = float(np.mean(np.abs(x[on]) ** 2)) if on.any() else 1.0
    n0 = p / 10 ** (snr_db / 10) * fs / bw
    t = np.arange(len(x)) / fs
    nz = (rng.standard_normal(len(x)) + 1j * rng.standard_normal(len(x))).astype(np.complex64) / math.sqrt(2)
    return (x * np.exp(2j * np.pi * f_off * t) + nz * math.sqrt(n0)).astype(np.complex64)


def place(buf: np.ndarray, x: np.ndarray, fs: float, t0: float):
    n0 = int(t0 * fs)
    n = min(len(x), len(buf) - n0)
    if n > 0:
        buf[n0: n0 + n] += x[:n]


# ----------------------------------------------------------------------------------------- cases (f60ea81 frames)
# each returns (y, fs, rf centre, box width, truth); the RNG draws are those of the original test
def case_adsb(rng, snr):
    fs = 8e6
    buf = np.zeros(int(0.3 * fs), dtype=np.complex64)
    icaos = set()
    t = 0.002
    while t < 0.29:
        icao = int(rng.integers(0xA00000, 0xA000FF))
        icaos.add(icao)
        bits = modes_random_message(rng, icao, long=rng.random() < 0.8)
        place(buf, modes_ppm_waveform(fs, bits) * float(rng.uniform(0.4, 1.0)), fs, t)
        t += float(rng.uniform(0.002, 0.006))
    y = add_noise(buf, fs, 3e6, snr, float(rng.uniform(-100e3, 100e3)), rng)
    return y, fs, 1090e6, 3e6, {"icaos": {f"{i:06X}" for i in icaos}}


def case_rds(rng, snr):
    fs = 480e3
    pi = int(rng.integers(0x1000, 0xFFFF))
    bits = rds_groups(pi, "KARG", 10, 40, rng)
    x = sm.fm_stereo(fs, 1.0, 15e3, True, True, False, rng=rng, rds_bits=bits)
    y = add_noise(x, fs, 200e3, snr, float(rng.uniform(-3e3, 3e3)), rng)
    return y, fs, 98.1e6, 200e3, {"pi": f"{pi:04X}"}


def case_ble(rng, snr):
    fs = 8e6
    buf = np.zeros(int(0.2 * fs), dtype=np.complex64)
    mac = bytes(int(v) for v in rng.integers(0, 256, 6))
    mac = bytes([mac[0] | 0xC0]) + mac[1:]
    ch = int(rng.choice([37, 38, 39]))
    t = 0.001
    while t < 0.19:
        pdu = ble_adv_pdu(mac, 0 if rng.random() < 0.7 else 2, "ARGUS", rng, int(rng.integers(0, 10)))
        sym = ble_adv_bits(pdu, ch).astype(np.float64) * 2 - 1
        place(buf, sm.cpm(sym, 1e6, fs, 0.5, 0.5, 2), fs, t)
        t += float(rng.uniform(0.004, 0.02))
    y = add_noise(buf, fs, 1.2e6, snr, float(rng.uniform(-60e3, 60e3)), rng)
    return y, fs, {37: 2402e6, 38: 2426e6, 39: 2480e6}[ch], 1.2e6, {"mac": ":".join(f"{x:02X}" for x in mac)}


def case_lte(rng, snr):
    nid1, nid2 = int(rng.integers(0, 168)), int(rng.integers(0, 3))
    scs, cp = 15e3, 4.69e-6
    n_used = 300
    N = 512
    fs = N * scs
    fn = lte_sync_overwrite(nid1, nid2, N, scs, cp)
    x = sm.ofdm(fs, scs, cp, n_used, 0.03, rng=rng, sym_fn=fn, cp_pattern_s=[5.21e-6] + [4.69e-6] * 6)[: int(0.03 * fs)]
    y = add_noise(x, fs, n_used * scs, snr, float(rng.uniform(-1.5e3, 1.5e3)), rng)
    return y, fs, 751.0e6, n_used * scs, {"pci": 3 * nid1 + nid2}


def case_pocsag(rng, snr):
    rate = float(rng.choice([512.0, 1200.0, 2400.0]))
    fs = 76800.0
    bits, rics = pocsag_stream(rng, 3, 200)
    x = sm.cpm(bits.astype(np.float64) * 2 - 1, rate, fs, 2 * 4.5e3 / rate, None, 2)
    y = add_noise(x, fs, 20e3, snr, float(rng.uniform(-2e3, 2e3)), rng)
    return y, fs, 929.5e6, 20e3, {"rate": rate, "rics": set(rics)}


def case_flex(rng, snr):
    fs = 76800.0
    cyc, frm = int(rng.integers(0, 15)), int(rng.integers(0, 128))
    bits = np.concatenate([rng.integers(0, 2, 500).astype(np.uint8), flex_frame_bits(cyc, frm, rng)])
    x = sm.cpm(bits.astype(np.float64) * 2 - 1, 1600.0, fs, 2 * 4.8e3 / 1600.0, None, 2)
    y = add_noise(x, fs, 20e3, snr, float(rng.uniform(-2e3, 2e3)), rng)
    return y, fs, 929.5e6, 20e3, {"cycle": cyc, "frame": frm}


def case_ert(rng, snr):
    fs = 524288.0
    buf = np.zeros(int(0.25 * fs), dtype=np.complex64)
    ids = []
    t = 0.01
    while t < 0.22:
        eid = int(rng.integers(1, 2 ** 26))
        bits = scm_packet(eid, int(rng.integers(0, 16)), int(rng.integers(0, 2 ** 24))) if rng.random() < 0.6 else scmplus_packet(eid, 0x9C, int(rng.integers(0, 2 ** 24)))
        ids.append(eid)
        x = np.repeat(ert_manchester_chips(bits), 16).astype(np.complex64)
        place(buf, x, fs, t)
        t += len(x) / fs + float(rng.uniform(0.01, 0.04))
    y = add_noise(buf, fs, 100e3, snr, float(rng.uniform(-20e3, 20e3)), rng)
    return y, fs, 915.0e6, 100e3, {"ids": set(ids)}


def case_p25(rng, snr):
    fs = 48e3
    nac = int(rng.integers(0, 0x1000))
    sym = np.concatenate([p25_frame_symbols(nac, int(rng.choice([0, 5, 10])), 800, rng) for _ in range(3)])
    x = sm.cpm(sym, 4800.0, fs, 0.75, None, 4)
    y = add_noise(x, fs, 12.5e3, snr, float(rng.uniform(-1e3, 1e3)), rng)
    return y, fs, 460.0e6, 12.5e3, {"nac": f"{nac:03X}"}


def case_dmr(rng, snr):
    fs = 48e3
    buf = np.zeros(int(0.3 * fs), dtype=np.complex64)
    name = str(rng.choice(["BS_voice", "BS_data"]))
    t = 0.005
    while t + 0.0275 < 0.3:
        x = sm.cpm(dmr_burst_symbols(name, rng), 4800.0, fs, 0.81, None, 4)
        place(buf, x[: int(0.0275 * fs)], fs, t)
        t += 0.030
    y = add_noise(buf, fs, 12.5e3, snr, float(rng.uniform(-1e3, 1e3)), rng)
    return y, fs, 460.0e6, 12.5e3, {"sync": name}


def case_dect(rng, snr):
    fs = 4.608e6
    buf = np.zeros(int(0.05 * fs), dtype=np.complex64)
    rfpi = bytes(int(v) for v in rng.integers(0, 256, 5))
    t = 0.0005
    while t + 0.0004 < 0.05:
        bits = dect_packet_bits(True, rfpi if rng.random() < 0.5 else None, rng)
        place(buf, sm.cpm(bits.astype(np.float64) * 2 - 1, 1.152e6, fs, 0.5, 0.5, 2), fs, t)
        t += 0.01 / 24 * int(rng.integers(1, 6))
    y = add_noise(buf, fs, 1.4e6, snr, float(rng.uniform(-50e3, 50e3)), rng)
    return y, fs, 1924.992e6, 1.4e6, {"rfpi": rfpi.hex().upper()}


def case_zigbee(rng, snr):
    fs = 8e6
    buf = np.zeros(int(0.05 * fs), dtype=np.complex64)
    pan = int(rng.integers(0, 0xFFFF))
    t = 0.001
    n = 0
    while t < 0.045:
        psdu = zigbee_frame_bytes(bytes(int(v) for v in rng.integers(0, 256, int(rng.integers(4, 40)))), n, pan, 0x0000, int(rng.integers(1, 0xFFF0)))
        x = oqpsk_chips_waveform(fs, zigbee_chips(zigbee_ppdu_symbols(psdu)))
        place(buf, x, fs, t)
        t += len(x) / fs + float(rng.uniform(0.001, 0.004))
        n += 1
    y = add_noise(buf, fs, 2e6, snr, float(rng.uniform(-40e3, 40e3)), rng)
    return y, fs, 2425e6, 2e6, {"pan": f"{pan:04X}"}


def case_uat(rng, snr):
    fs = 4 * 1041666.67
    buf = np.zeros(int(0.05 * fs), dtype=np.complex64)
    t = 0.001
    while t < 0.045:
        bits = uat_frame_bits(False, 384 if rng.random() < 0.5 else 240, rng)
        place(buf, sm.cpm(bits.astype(np.float64) * 2 - 1, 1041666.67, fs, 0.6, None, 2), fs, t)
        t += len(bits) / 1041666.67 + float(rng.uniform(0.001, 0.005))
    y = add_noise(buf, fs, 1.3e6, snr, float(rng.uniform(-30e3, 30e3)), rng)
    return y, fs, 978e6, 1.3e6, {}


def _ident(name: str, truth: dict, v, d) -> bool:
    """The identity the frames carry was recovered (from the demodulator; from the verifier where the frames carry
    only a signature: LTE PCI, DMR / UAT syncs, FLEX sync)."""
    f = d.fields if d is not None else {}
    ok = d is not None and d.ok
    if name == "mode_s_adsb_1090":
        got = set(f.get("icao", []))
        return ok and bool(got) and got <= truth["icaos"]
    if name == "fm_broadcast":
        return ok and f.get("pi") == truth["pi"]
    if name == "bluetooth_le":
        return ok and truth["mac"] in f.get("adv_addresses", [])
    if name == "lte_downlink":
        return v is not None and v.verified and v.handoff.get("pci") == truth["pci"]
    if name == "pocsag":
        got = {a["ric"] for a in f.get("addresses", [])}
        return ok and f.get("baud") == truth["rate"] and bool(got) and got <= truth["rics"]
    if name == "itron_ert":
        got = {p["id"] for p in f.get("packets", [])}
        return ok and bool(got) and got <= truth["ids"]
    if name == "p25_phase1":
        return ok and {n["nac"] for n in f.get("nids", [])} == {truth["nac"]}
    if name == "dect":
        return ok and truth["rfpi"] in f.get("rfpi", [])
    if name == "ieee802154_oqpsk":
        return ok and f.get("pans") == [truth["pan"]]
    if name in ("dmr", "uat_978", "flex"):
        return v is not None and v.verified
    raise KeyError(name)


CASES = {"mode_s_adsb_1090": case_adsb, "fm_broadcast": case_rds, "bluetooth_le": case_ble, "lte_downlink": case_lte, "pocsag": case_pocsag,
         "flex": case_flex, "itron_ert": case_ert, "p25_phase1": case_p25, "dmr": case_dmr, "dect": case_dect,
         "ieee802154_oqpsk": case_zigbee, "uat_978": case_uat}
SNRS = [10.0, 15.0, 20.0, 30.0]
SIGNATURE_ONLY = {"dmr", "uat_978", "lte_downlink", "flex"}       # the scenes' frames of these carry no passing check


def run_case(name: str, snr: float, seed: int = 1):
    rng = np.random.default_rng(seed + int(snr))
    sm.set_seed(seed)
    y, fs, fc, bw, truth = CASES[name](rng, snr)
    em = Emission(source=SnippetSource(y, fs, fc), f_lo=fc - 0.5 * bw, f_hi=fc + 0.5 * bw)
    v = registry.verifier(name).verify(em)
    d = registry.demodulator(name).demod(em, v) if v.verified else None
    level, conf, _ = ladder(0.5, v, d)
    return v, d, level, conf, _ident(name, truth, v, d)


def record(v, d, level, conf, ident) -> dict:
    out = {"pass": bool(ident), "level": level.name.lower(), "confidence": round(conf, 4), "verified": bool(v.verified),
           "log10_pfa": None if v.log10_pfa is None else round(float(v.log10_pfa), 1)}
    if d is not None:
        out.update({"ok": d.ok, "weak": d.weak, "n_ok": d.n_ok, "n_tried": d.n_tried, "integrity_bits": round(d.integrity_bits, 1),
                    "payload": d.payload.value, "depth": d.depth, "variant": d.variant,
                    "fields": json.loads(json.dumps({k: v_ for k, v_ in d.fields.items()}, default=str))})
    return out


def run_all(seed: int = 1) -> dict:
    res = {}
    for name in CASES:
        for snr in SNRS:
            t0 = time.time()
            v, d, level, conf, ident = run_case(name, snr, seed)
            res[f"{name}@{snr:g}"] = record(v, d, level, conf, ident)
            res[f"{name}@{snr:g}"]["_seconds"] = round(time.time() - t0, 2)
    return res


@pytest.fixture(scope="module")
def results():
    return run_all()


def test_levels_and_outputs_equal_the_ladder_baseline(results):
    want = json.loads(BASELINE.read_text())["cases"]
    got = {k: {kk: vv for kk, vv in v.items() if not kk.startswith("_")} for k, v in results.items()}
    assert set(got) == set(want)
    for k in sorted(got):
        assert got[k] == want[k], k


def test_signature_only_frames_never_confirm(results):
    for k, r in results.items():
        if k.split("@")[0] in SIGNATURE_ONLY:
            assert r["level"] != "confirmed", k
            assert r.get("integrity_bits", 0.0) < 24 or not r.get("ok"), k


def test_frames_with_checks_confirm_from_15_db(results):
    """Every waveform whose scene frames carry a real check confirms at 15-30 dB and recovers the identity."""
    for k, r in results.items():
        name, snr = k.split("@")
        if name not in SIGNATURE_ONLY and float(snr) >= 15:
            assert r["level"] == "confirmed" and r["pass"], (k, r.get("level"))
        if name in SIGNATURE_ONLY and float(snr) >= 15:
            assert r["level"] == "verified" and r["pass"], (k, r.get("level"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--write-baseline", action="store_true", help="re-pin tests/data/decode_ladder.json")
    a = ap.parse_args()
    res = run_all(a.seed)
    old = json.loads((DATA / "decode_f60ea81.json").read_text())["cases"]
    legacy = {"mode_s_adsb_1090": "adsb", "fm_broadcast": "rds", "bluetooth_le": "ble_adv", "lte_downlink": "lte", "pocsag": "pocsag", "flex": "flex",
              "itron_ert": "ert", "p25_phase1": "p25", "dmr": "dmr", "dect": "dect", "ieee802154_oqpsk": "zigbee", "uat_978": "uat"}
    for k, r in res.items():
        name, snr = k.split("@")
        o = old[f"{legacy[name]}@{snr}"]
        print(f"{k:24s} f60ea81 pass={o['pass']!s:5s} ok={o['ok']!s:5s} weak={o['weak']!s:5s} -> {r['level']:9s} pass={r['pass']!s:5s} "
              f"bits={r.get('integrity_bits', '-')} ({r['_seconds']} s)", flush=True)
    if a.write_baseline:
        BASELINE.write_text(json.dumps({"seed": a.seed, "snrs": SNRS, "cases": {k: {kk: vv for kk, vv in v.items() if not kk.startswith("_")}
                                                                                  for k, v in res.items()}}, indent=1, sort_keys=True) + "\n")
        print(f"wrote {BASELINE}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
