"""Round trip of every stage-3 demodulator: frames are encoded (synth/waveforms), modulated (synth.modulators),
buried in noise at several SNRs with a random carrier offset, and decoded; the recovered identity fields must match.

The pass / fail of each (waveform, SNR) and every decoder output (ok, weak, counts, variant, evidence, fields) must
equal those of decode_waveforms.py at f60ea81 (tests/data/decode_f60ea81.json): 46 / 48, RDS and P25 fail at 10 dB.

    python -m pytest tests/test_decode_synthetic.py
    python -m tests.test_decode_synthetic [--snr 10 15 20 30] [--only mode_s_adsb_1090 bluetooth_le] [--seed 1]   # report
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

from nacw.core.types import DemodResult, Payload
from nacw.stage3_demod.waveforms.bluetooth_le import decode_ble_adv
from nacw.stage3_demod.waveforms.dect import decode_dect
from nacw.stage3_demod.waveforms.dmr import decode_dmr
from nacw.stage3_demod.waveforms.flex import decode_flex
from nacw.stage3_demod.waveforms.fm_broadcast import decode_rds
from nacw.stage3_demod.waveforms.ieee802154_oqpsk import decode_zigbee
from nacw.stage3_demod.waveforms.itron_ert import decode_ert
from nacw.stage3_demod.waveforms.lte_downlink import decode_lte
from nacw.stage3_demod.waveforms.mode_s_adsb_1090 import decode_adsb
from nacw.stage3_demod.waveforms.p25_phase1 import decode_p25
from nacw.stage3_demod.waveforms.pocsag import decode_pocsag
from nacw.stage3_demod.waveforms.uat_978 import decode_uat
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


def add_noise(x: np.ndarray, fs: float, bw: float, snr_db: float, f_off: float, rng) -> np.ndarray:
    """In-band SNR over `bw`; the emission is offset by f_off (the box-centre error a decoder must absorb)."""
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


# ----------------------------------------------------------------------------------------- cases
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
    d = decode_adsb(y, fs)
    got = {int(h, 16) for h in d.fields.get("icao", [])}
    return d, d.ok and len(got & icaos) >= 1 and len(got - icaos) == 0, f"{len(got & icaos)}/{len(icaos)} aircraft"


def case_rds(rng, snr):
    fs = 480e3
    pi = int(rng.integers(0x1000, 0xFFFF))
    bits = rds_groups(pi, "KARG", 10, 40, rng)
    x = sm.fm_stereo(fs, 1.0, 15e3, True, True, False, rng=rng, rds_bits=bits)
    y = add_noise(x, fs, 200e3, snr, float(rng.uniform(-3e3, 3e3)), rng)
    d = decode_rds(y, fs)
    return d, d.ok and d.fields.get("pi") == f"{pi:04X}", f"PI {d.fields.get('pi')} vs {pi:04X}, groups {d.fields.get('groups')}, PS {d.fields.get('ps')}"


def case_ble(rng, snr):
    fs = 8e6
    buf = np.zeros(int(0.2 * fs), dtype=np.complex64)
    mac = bytes(int(v) for v in rng.integers(0, 256, 6))
    mac = bytes([mac[0] | 0xC0]) + mac[1:]
    ch = int(rng.choice([37, 38, 39]))
    t = 0.001
    n = 0
    while t < 0.19:
        pdu = ble_adv_pdu(mac, 0 if rng.random() < 0.7 else 2, "ARGUS", rng, int(rng.integers(0, 10)))
        bits = ble_adv_bits(pdu, ch)
        sym = bits.astype(np.float64) * 2 - 1
        place(buf, sm.cpm(sym, 1e6, fs, 0.5, 0.5, 2), fs, t)
        t += float(rng.uniform(0.004, 0.02))
        n += 1
    y = add_noise(buf, fs, 1.2e6, snr, float(rng.uniform(-60e3, 60e3)), rng)
    d = decode_ble_adv(y, fs, ch)
    want = ":".join(f"{x:02X}" for x in mac)
    return d, d.ok and want in d.fields.get("adv_addresses", []), f"{d.n_ok}/{n} PDUs, {d.fields.get('adv_addresses')}, names {d.fields.get('names')}"


def case_lte(rng, snr):
    nid1, nid2 = int(rng.integers(0, 168)), int(rng.integers(0, 3))
    scs, cp = 15e3, 4.69e-6
    n_used = 300                                          # 5 MHz carrier (25 RBs)
    N = 512
    fs = N * scs
    fn = lte_sync_overwrite(nid1, nid2, N, scs, cp)
    x = sm.ofdm(fs, scs, cp, n_used, 0.03, rng=rng, sym_fn=fn, cp_pattern_s=[5.21e-6] + [4.69e-6] * 6)[: int(0.03 * fs)]
    y = add_noise(x, fs, n_used * scs, snr, float(rng.uniform(-1.5e3, 1.5e3)), rng)
    d = decode_lte(y, fs)
    return d, d.ok and d.fields.get("pci") == 3 * nid1 + nid2, f"PCI {d.fields.get('pci')} vs {3 * nid1 + nid2} ({d.fields.get('duplex')}, peak {d.fields.get('pss_peak')})"


def case_pocsag(rng, snr):
    rate = float(rng.choice([512.0, 1200.0, 2400.0]))
    fs = 76800.0
    bits, rics = pocsag_stream(rng, 3, 200)
    sym = bits.astype(np.float64) * 2 - 1
    x = sm.cpm(sym, rate, fs, 2 * 4.5e3 / rate, None, 2)
    y = add_noise(x, fs, 20e3, snr, float(rng.uniform(-2e3, 2e3)), rng)
    d = decode_pocsag(y, fs)
    got = {a["ric"] for a in d.fields.get("addresses", [])}
    return d, d.ok and d.fields.get("baud") == rate and got <= set(rics) and len(got) >= 1, f"{rate:g} bps -> {d.fields.get('baud')}, {len(got)}/{len(set(rics))} RICs, {d.fields.get('codewords_ok')} cw"


def case_flex(rng, snr):
    fs = 76800.0
    cyc, frm = int(rng.integers(0, 15)), int(rng.integers(0, 128))
    bits = np.concatenate([rng.integers(0, 2, 500).astype(np.uint8), flex_frame_bits(cyc, frm, rng)])
    sym = bits.astype(np.float64) * 2 - 1
    x = sm.cpm(sym, 1600.0, fs, 2 * 4.8e3 / 1600.0, None, 2)
    y = add_noise(x, fs, 20e3, snr, float(rng.uniform(-2e3, 2e3)), rng)
    d = decode_flex(y, fs)
    fr = d.fields.get("frames", [{}])
    fr = fr[0] if fr else {}
    return d, d.ok and fr.get("cycle") == cyc and fr.get("frame") == frm, f"cycle/frame {fr.get('cycle')}/{fr.get('frame')} vs {cyc}/{frm}"


def case_ert(rng, snr):
    fs = 524288.0
    buf = np.zeros(int(0.25 * fs), dtype=np.complex64)
    ids = []
    t = 0.01
    while t < 0.22:
        eid = int(rng.integers(1, 2 ** 26))
        if rng.random() < 0.6:
            bits = scm_packet(eid, int(rng.integers(0, 16)), int(rng.integers(0, 2 ** 24)))
        else:
            bits = scmplus_packet(eid, 0x9C, int(rng.integers(0, 2 ** 24)))
        ids.append(eid)
        chips = ert_manchester_chips(bits)
        x = np.repeat(chips, 16).astype(np.complex64)
        place(buf, x, fs, t)
        t += len(x) / fs + float(rng.uniform(0.01, 0.04))
    y = add_noise(buf, fs, 100e3, snr, float(rng.uniform(-20e3, 20e3)), rng)
    d = decode_ert(y, fs)
    got = {p["id"] for p in d.fields.get("packets", [])}
    return d, d.ok and got <= set(ids) and len(got) >= 1, f"{len(got)}/{len(ids)} meters ({', '.join(sorted({p['kind'] for p in d.fields.get('packets', [])}))})"


def case_p25(rng, snr):
    fs = 48e3
    nac = int(rng.integers(0, 0x1000))
    sym = np.concatenate([p25_frame_symbols(nac, int(rng.choice([0, 5, 10])), 800, rng) for _ in range(3)])
    x = sm.cpm(sym, 4800.0, fs, 0.75, None, 4)
    y = add_noise(x, fs, 12.5e3, snr, float(rng.uniform(-1e3, 1e3)), rng)
    d = decode_p25(y, fs)
    nacs = {n["nac"] for n in d.fields.get("nids", [])}
    return d, d.ok and not d.weak and nacs == {f"{nac:03X}"}, f"NAC {nacs} vs {nac:03X}, syncs {d.fields.get('frame_syncs')}"


def case_dmr(rng, snr):
    fs = 48e3
    buf = np.zeros(int(0.3 * fs), dtype=np.complex64)
    name = str(rng.choice(["BS_voice", "BS_data"]))
    t = 0.005
    n = 0
    while t + 0.0275 < 0.3:
        x = sm.cpm(dmr_burst_symbols(name, rng), 4800.0, fs, 0.81, None, 4)
        place(buf, x[: int(0.0275 * fs)], fs, t)
        t += 0.030
        n += 1
    y = add_noise(buf, fs, 12.5e3, snr, float(rng.uniform(-1e3, 1e3)), rng)
    d = decode_dmr(y, fs)
    return d, d.ok and name in d.fields.get("syncs", {}) and d.n_ok >= n // 2, f"{d.fields.get('syncs')} of {n} bursts, spacing {d.fields.get('burst_spacing_s')}"


def case_dect(rng, snr):
    fs = 4.608e6
    buf = np.zeros(int(0.05 * fs), dtype=np.complex64)
    rfpi = bytes(int(v) for v in rng.integers(0, 256, 5))
    t = 0.0005
    n = 0
    while t + 0.0004 < 0.05:
        bits = dect_packet_bits(True, rfpi if rng.random() < 0.5 else None, rng)
        sym = bits.astype(np.float64) * 2 - 1
        place(buf, sm.cpm(sym, 1.152e6, fs, 0.5, 0.5, 2), fs, t)
        t += 0.01 / 24 * int(rng.integers(1, 6))
        n += 1
    y = add_noise(buf, fs, 1.4e6, snr, float(rng.uniform(-50e3, 50e3)), rng)
    d = decode_dect(y, fs)
    return d, d.ok and rfpi.hex().upper() in d.fields.get("rfpi", []), f"{d.n_ok}/{n} A-fields, RFPI {d.fields.get('rfpi')} vs {rfpi.hex().upper()}"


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
    d = decode_zigbee(y, fs)
    pans = {f["pan"] for f in d.fields.get("frames", []) if "pan" in f}
    return d, d.ok and pans == {f"{pan:04X}"} and d.n_ok >= n // 2, f"{d.n_ok}/{n} frames, PAN {pans} vs {pan:04X}"


def case_uat(rng, snr):
    fs = 4 * 1041666.67
    buf = np.zeros(int(0.05 * fs), dtype=np.complex64)
    t = 0.001
    n = 0
    while t < 0.045:
        bits = uat_frame_bits(False, 384 if rng.random() < 0.5 else 240, rng)
        sym = bits.astype(np.float64) * 2 - 1
        place(buf, sm.cpm(sym, 1041666.67, fs, 0.6, None, 2), fs, t)
        t += len(bits) / 1041666.67 + float(rng.uniform(0.001, 0.005))
        n += 1
    y = add_noise(buf, fs, 1.3e6, snr, float(rng.uniform(-30e3, 30e3)), rng)
    d = decode_uat(y, fs)
    return d, d.ok and d.fields.get("syncs", {}).get("ADS-B", 0) >= n // 2, f"{d.fields.get('syncs')} of {n}"


# waveform id -> (case, decode_waveforms.py protocol name of the baseline)
CASES = {"mode_s_adsb_1090": (case_adsb, "adsb"), "fm_broadcast": (case_rds, "rds"), "bluetooth_le": (case_ble, "ble_adv"),
         "lte_downlink": (case_lte, "lte"), "pocsag": (case_pocsag, "pocsag"), "flex": (case_flex, "flex"), "itron_ert": (case_ert, "ert"),
         "p25_phase1": (case_p25, "p25"), "dmr": (case_dmr, "dmr"), "dect": (case_dect, "dect"), "ieee802154_oqpsk": (case_zigbee, "zigbee"),
         "uat_978": (case_uat, "uat")}
SNRS = [10.0, 15.0, 20.0, 30.0]


def run_cases(snrs=SNRS, only=None, seed: int = 1, reps: int = 1) -> list[tuple]:
    """[(waveform id, snr, pass, note, DemodResult, seconds)] with the seeding of the original script."""
    rows = []
    for name, (fn, _) in CASES.items():
        if only and name not in only:
            continue
        for snr in snrs:
            for r in range(reps):
                rng = np.random.default_rng(seed + 1000 * r + int(snr))
                sm.set_seed(seed + r)
                t0 = time.time()
                try:
                    d, ok, note = fn(rng, snr)
                except Exception as ex:  # noqa: BLE001
                    d, ok, note = DemodResult(name), False, f"ERROR {type(ex).__name__}: {ex}"
                rows.append((name, snr, ok, note, d, time.time() - t0))
    return rows


def write_report(rows: list[tuple], path: Path, seed: int = 1) -> None:
    fails = sum(1 for r in rows if not r[2])
    L = ["# Stage-3 demodulators on synthetic frames", "", f"{len(rows) - fails}/{len(rows)} cases pass (seed {seed}).", "",
         "| waveform | SNR dB | result | recovered | integrity bits | evidence | s |", "|---|---|---|---|---|---|---|"]
    for name, snr, ok, note, d, dt in rows:
        L.append(f"| {name} | {snr:g} | {'pass' if ok else 'FAIL'} | {note} | {d.integrity_bits:.1f} | {d.evidence[:120]} | {dt:.1f} |")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(L) + "\n")


# ----------------------------------------------------------------------------------------- tests
@pytest.fixture(scope="module")
def results():
    return run_cases()


@pytest.fixture(scope="module")
def baseline():
    return json.loads((DATA / "decode_f60ea81.json").read_text())["cases"]


def test_pass_fail_per_waveform_and_snr(results, baseline):
    got = {(name, snr): ok for name, snr, ok, *_ in results}
    want = {(name, snr): baseline[f"{CASES[name][1]}@{snr:g}"]["pass"] for name, snr in got}
    assert got == want
    assert sum(got.values()) == 46 and len(got) == 48
    assert {k for k, v in got.items() if not v} == {("fm_broadcast", 10.0), ("p25_phase1", 10.0)}


def test_decoder_outputs_equal_f60ea81(results, baseline):
    for name, snr, ok, note, d, _ in results:
        b = baseline[f"{CASES[name][1]}@{snr:g}"]
        got = {"pass": ok, "note": note, "ok": d.ok, "weak": d.weak, "n_ok": d.n_ok, "n_tried": d.n_tried, "variant": d.variant,
               "evidence": d.evidence, "fields": json.loads(json.dumps(d.fields, default=str))}
        assert got == b, f"{name} at {snr:g} dB"


def test_integrity_bits_and_payload(results):
    reads_payload = {"mode_s_adsb_1090", "fm_broadcast", "bluetooth_le", "pocsag", "flex", "itron_ert", "ieee802154_oqpsk"}
    for name, snr, ok, note, d, _ in results:
        assert d.waveform_id == name and d.integrity_bits >= 0.0
        if name in ("dmr", "uat_978", "lte_downlink"):
            assert d.integrity_bits == 0.0, name                       # sync-only, or an identity without a CRC
        want = Payload.CLEAR if (d.ok and name in reads_payload) else Payload.NOT_ATTEMPTED
        assert d.payload == want, (name, snr)
    by = {(n, s): d for n, s, _, _, d, _ in results}
    assert by[("mode_s_adsb_1090", 30.0)].integrity_bits > 24      # dozens of CRC-24 frames
    assert by[("dmr", 30.0)].integrity_bits == 0.0 and by[("uat_978", 30.0)].integrity_bits == 0.0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--snr", nargs="*", type=float, default=SNRS)
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--out", default=str(HERE / "results" / "decode_synthetic_eval.md"))
    a = ap.parse_args()
    rows = run_cases(a.snr, a.only, a.seed, a.reps)
    for name, snr, ok, note, d, dt in rows:
        print(f"{'PASS' if ok else 'FAIL'} {name:16s} {snr:4.0f} dB  {note}  | {d.evidence[:90]}  ({dt:.1f} s)", flush=True)
    write_report(rows, Path(a.out), a.seed)
    fails = sum(1 for r in rows if not r[2])
    print(f"{len(rows) - fails}/{len(rows)} pass -> {a.out}")
    return 0 if fails == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
