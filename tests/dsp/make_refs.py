#!/usr/bin/env python3
"""Freeze the outputs of the LEGACY single-track DSP functions as test references.

    python tests/dsp/make_refs.py --out <dir>       (writes <dir>/dsp_ref_*.npz)
    python tests/dsp/make_refs.py --check           (regenerates into a temporary folder and compares every array
                                                     with tests/data/dsp_ref_*.npz; writes nothing)

The legacy functions are the ones that moved into the package: measure_descriptors.py is
nacw.stage1_lut.measure (still the reference of the stage-1 measurement), decode_waveforms.py's helpers are in
nacw.core.dsp.basic, nacw.core.dsp.fsk4, nacw.core.bits, nacw.core.fec.crc and the stage-3 waveform files (collected
below under the old names). Inputs are regenerated from seeds by `_signals.py`; only the seeds, a fingerprint of each
input and the legacy outputs are stored (tests/data/dsp_ref_*.npz, frozen: --out defaults to a new folder, not
tests/data). Dict-valued legacy outputs are stored as JSON strings.
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
DATA = ROOT / "tests" / "data"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))

import _signals as S  # noqa: E402

from types import SimpleNamespace  # noqa: E402

from nacw.stage1_lut import measure as md  # noqa: E402   (legacy measure_descriptors.py)
from nacw.core import bits as _bits  # noqa: E402
from nacw.core.dsp import basic as _basic, fsk4 as _fsk4  # noqa: E402
from nacw.core.fec import crc as _crc  # noqa: E402
from nacw.stage3_demod.waveforms import bluetooth_le as _ble, mode_s_adsb_1090 as _modes, p25_phase1 as _p25, pocsag as _pocsag  # noqa: E402

# the decode_waveforms.py names used below, from where they live now
dw = SimpleNamespace(resample=_basic.resample, lowpass=_basic.lowpass, inst_freq=_basic.inst_freq, find_bursts=_basic.find_bursts,
                     carrier_offset=_basic.carrier_offset, center=_basic.center, slice_bits=_basic.slice_bits,
                     find_pattern=_bits.find_pattern, int_to_bits=_bits.int_to_bits, bits_to_int=_bits.bits_to_int,
                     dibits_to_symbols=_fsk4.dibits_to_symbols, _sync_corr=_fsk4._sync_corr,
                     _lmr_symbols_all_phases=_fsk4._lmr_symbols_all_phases, poly_remainder=_crc.poly_remainder,
                     crc_msb=_crc.crc_msb, P25_FS=_p25.P25_FS, P25_BCH_GEN=_p25.P25_BCH_GEN, MODES_GEN=_modes.MODES_GEN,
                     ble_crc24=_ble.ble_crc24, POCSAG_GEN=_pocsag.POCSAG_GEN)


def _json(o) -> np.ndarray:
    def default(v):
        if isinstance(v, (np.floating, np.integer)):
            return v.item()
        if isinstance(v, np.ndarray):
            return v.tolist()
        if isinstance(v, (np.bool_,)):
            return bool(v)
        raise TypeError(type(v))
    return np.array(json.dumps(o, default=default))


def _runs(mask: np.ndarray) -> np.ndarray:
    d = np.diff(np.asarray(mask).astype(np.int8), prepend=0, append=0)
    return np.stack([np.flatnonzero(d == 1), np.flatnonzero(d == -1)], axis=1).astype(np.int64).reshape(-1, 2)


def spectral_inputs():
    """(name, array, fs, complex_in) for the Welch / baseline / lines references."""
    out = []
    x, fs = S.tones_in_noise(11)
    out.append(("tones", x, fs, None))
    y, fs = S.psk_signal(12, order=2, f_off=20e3)
    out.append(("bpsk", y, fs, None))
    z1 = (np.abs(y) ** 2).astype(np.float32)
    z1 -= z1.mean()
    out.append(("bpsk_abs2", z1, fs, False))
    out.append(("bpsk_sq", (y * y).astype(np.complex64), fs, None))
    fm, fsf = S.fm_with_pilot(13)
    fi = np.angle(fm[1:] * np.conj(fm[:-1])).astype(np.float32) * (fsf / (2 * np.pi))
    fi -= fi.mean()
    out.append(("fm_disc", fi, fsf, False))
    out.append(("short100", x[:100], 1e6, None))
    out.append(("short300", x[:300], 1e6, None))
    out.append(("odd_len", x[:50001], 1e6, None))
    return out


def make_spectral():
    rec = {"names": _json([])}
    names = []
    for name, z, fs, cin in spectral_inputs():
        names.append(name)
        f, P = md._welch(z, fs, complex_in=cin)
        rec[f"{name}__fp"] = S.fingerprint(z)
        rec[f"{name}__f_ends"] = np.array([len(f)] + ([f[0], f[1], f[-1]] if len(f) > 1 else [0.0, 0.0, 0.0]))
        rec[f"{name}__P"] = P.astype(np.float32)
        if len(P) >= 32:
            for w in ((8, 37) if name == "tones" else (max(8, len(P) // 300),)):
                rec[f"{name}__base{w}"] = md._baseline(P, w).astype(np.float32)
            two = bool(f.min() < 0)
            fmax = fs / 2
            for tag, kw in (("default", dict(fmin=0.0, fmax=fmax)),
                            ("abs2", dict(fmin=max(50.0, 125e3 / 50.0), fmax=fmax)),
                            ("pilot", dict(fmin=20.0, fmax=fmax, min_snr_db=10.0, max_lines=10)),
                            ("band", dict(fmin=30e3, fmax=0.3 * fs, min_snr_db=6.0, max_lines=6, exclude_dc_hz=1e3)),
                            ("sep", dict(fmin=0.0, fmax=fmax, max_lines=8, min_sep_hz=2e3))):
                rec[f"{name}__lines_{tag}"] = _json(md._lines(f, P, **kw))
            rec[f"{name}__two_sided"] = np.array(two)
    # spectral shape features (occupied bandwidth, centroid) of modulation_features
    y, fs = S.psk_signal(12, order=2, f_off=20e3)
    on = np.ones(len(y), dtype=bool)
    rec["modfeat_bpsk"] = _json(md.modulation_features(y, fs, 160e3, on, 0.01 / fs))
    x, fs = S.tones_in_noise(11)
    rec["modfeat_tones"] = _json(md.modulation_features(x, fs, 700e3, np.ones(len(x), bool), 1.0 / fs))
    rec["names"] = _json(names)
    return rec


def make_bursts():
    rows, names, fs = S.burst_rows(21)
    rec = {"names": _json(names), "fs": np.array(fs), "fp": np.stack([S.fingerprint(r) for r in rows])}
    psets = S.burst_param_sets(fs)
    rec["psets"] = _json(psets)
    for pname, kw in psets.items():
        for noise_tag, noise_lin in (("n1", 1.0), ("n0", 0.0)):
            if noise_tag == "n0" and pname not in ("coarse", "nopeak"):
                continue
            for i, nm in enumerate(names):
                b, duty, thr, keep = md.detect_bursts(rows[i], fs, noise_lin, t_offset=0.0125, **kw)
                key = f"{nm}__{pname}__{noise_tag}"
                rec[key + "__bursts"] = np.array(b, dtype=np.float64).reshape(-1, 4)
                rec[key + "__duty"] = np.array(duty)
                rec[key + "__thr"] = np.array(thr)
                rec[key + "__mask_runs"] = _runs(keep)
                max_lag = 0.05 if pname == "fine" else 0.5
                rec[key + "__timing"] = _json(md.timing_stats(b, max_lag=max_lag))
    # the decoder-side find_bursts (segments for the decoders)
    fb = {}
    y, fsf, _ = S.fsk_burst_train(31)
    for tag, kw in (("a", dict(smooth_s=2e-3, min_len_s=0.005)), ("b", dict(smooth_s=0.5e-3, min_len_s=0.002, gap_s=1e-3)),
                    ("c", dict(smooth_s=4e-6 * 40, min_len_s=40e-6 * 10, gap_s=2e-6 * 300))):
        fb[f"fsk_{tag}"] = (S.fingerprint(y), dw.find_bursts(y, fsf, **kw), fsf, kw)
    x, fsx = S.tones_in_noise(11)
    fb["tones"] = (S.fingerprint(x), dw.find_bursts(x, fsx, 1e-4, 1e-3), fsx, dict(smooth_s=1e-4, min_len_s=1e-3))
    o, fso = S.ofdm_signal(41, gap_every=4)
    fb["ofdm_gaps"] = (S.fingerprint(o), dw.find_bursts(o, fso, 20e-6, 50e-6, gap_s=10e-6), fso, dict(smooth_s=20e-6, min_len_s=50e-6, gap_s=10e-6))
    # gap bridging on the burst rows (real envelopes: |y|^2 = p)
    for nm, kw in (("packets", dict(smooth_s=1e-6, min_len_s=2e-6, gap_s=5e-6)),
                   ("pairs", dict(smooth_s=0.5e-6, min_len_s=1e-6, gap_s=10e-6)),
                   ("pulses", dict(smooth_s=0.1e-6, min_len_s=0.2e-6, gap_s=0.4e-6)),
                   ("mixed", dict(smooth_s=2e-6, min_len_s=30e-6, gap_s=50e-6, margin_db=6.0))):
        env = np.sqrt(rows[names.index(nm)]).astype(np.float32)
        fb[f"rows_{nm}"] = (S.fingerprint(env), dw.find_bursts(env, fs, **kw), fs, kw)
    for k, (fp, segs, fsv, kw) in fb.items():
        rec[f"fb__{k}__fp"] = fp
        rec[f"fb__{k}__segs"] = np.array(segs, dtype=np.int64).reshape(-1, 2)
        rec[f"fb__{k}__kw"] = _json(kw)
    rec["fb_names"] = _json(list(fb))
    return rec


def make_ofdm():
    rec = {}
    cases = {
        "lte": (S.ofdm_signal(41), 1.08e6),
        "lte_gaps": (S.ofdm_signal(41, gap_every=4), 1.08e6),
        "wifi": (S.ofdm_signal(42, fs=40e6, nfft=128, cp=32, n_used=104, snr_db=20), 17e6),
        "psk": (S.psk_signal(43, n=1 << 16), 160e3),
        "noise": ((S.cnoise(np.random.default_rng(44), 1 << 16), 1e6), 400e3),
    }
    for name, ((y, fs), bw) in cases.items():
        rec[f"{name}__fp"] = S.fingerprint(y)
        rec[f"{name}__fs"] = np.array(fs)
        rec[f"{name}__bw"] = np.array(bw)
        rec[f"{name}__out"] = _json(md.ofdm_cp(y, fs, bw))
    rec["names"] = _json(list(cases))
    return rec


def make_rate():
    rec = {}
    cases = {}
    y, fs = S.psk_signal(12, order=2, f_off=20e3)
    cases["bpsk"] = (y, fs, 160e3, None)
    y, fs = S.psk_signal(51, order=4, sps=10, f_off=-35e3)
    cases["qpsk"] = (y, fs, 130e3, None)
    y, fs, on = S.fsk_burst_train(31)
    cases["fsk"] = (y, fs, 19.2e3, on)
    cases["fsk_ungated"] = (y, fs, 19.2e3, None)
    x, fs = S.tones_in_noise(11)
    cases["tones"] = (x, fs, 700e3, None)
    for name, (y, fs, bw, on) in cases.items():
        rec[f"{name}__fp"] = S.fingerprint(y)
        rec[f"{name}__fs"] = np.array(fs)
        rec[f"{name}__bw"] = np.array(bw)
        rec[f"{name}__gated"] = np.array(on is not None)
        rec[f"{name}__rate"] = _json(md.rate_lines(y, fs, bw, on))
        ff = md.finst_features(y, fs, bw, on)
        rec[f"{name}__finst_lines"] = _json(ff.get("finst_lines", None))
        rec[f"{name}__fm"] = _json(md.fm_demod_lines(y, fs, on))
        rec[f"{name}__am"] = _json(md.am_env_lines(y, fs))
    fm, fs = S.fm_with_pilot(13)
    rec["fmpilot__fp"] = S.fingerprint(fm)
    rec["fmpilot__fm"] = _json(md.fm_demod_lines(fm, fs, None))
    am, fsa = S.am_tone_signal(14)
    rec["amtone__fp"] = S.fingerprint(am)
    rec["amtone__am"] = _json(md.am_env_lines(am, fsa))
    rec["names"] = _json(list(cases))
    return rec


def make_decode():
    rec = {}
    y, fs, on = S.fsk_burst_train(32, n=1 << 15, n_bursts=3)
    rec["fsk__fp"] = S.fingerprint(y)
    # resample (rational polyphase), lowpass, inst_freq
    for tag, fs_out in (("48k", 48e3), ("100k", 100e3), ("same", fs)):
        r, fa = dw.resample(y, fs, fs_out)
        rec[f"resample_{tag}"] = r if tag != "same" else np.array(r is y)
        rec[f"resample_{tag}__fs"] = np.array(fa)
    rec["lowpass_10k"] = dw.lowpass(y, fs, 10e3)
    rec["lowpass_65"] = dw.lowpass(y, fs, 30e3, 65)
    rec["inst_freq"] = dw.inst_freq(y, fs)
    # carrier offset, with and without segments
    segs = dw.find_bursts(y, fs, 2e-3, 0.005)
    rec["co_segs"] = np.array(segs, dtype=np.int64).reshape(-1, 2)
    rec["co_with_segs"] = np.array(dw.carrier_offset(y, fs, segs))
    rec["co_no_segs"] = np.array(dw.carrier_offset(y, fs))
    yc, off = dw.center(y, fs, segs)
    rec["center_off"] = np.array(off)
    rec["center_head"] = yc[:4096]
    p, fsp = S.psk_signal(12, order=2, f_off=20e3)
    rec["psk__fp"] = S.fingerprint(p)
    rec["co_psk"] = np.array(dw.carrier_offset(p, fsp))
    # slicing
    f = dw.inst_freq(dw.lowpass(y, fs, 10e3), fs)
    rec["slice_f"] = f
    for ph in (0, 3, 17, 39):
        rec[f"slice_ph{ph}"] = dw.slice_bits(f, 40, ph, 123, 500)
        rec[f"slice_ph{ph}_inv"] = dw.slice_bits(f, 40, ph, 0, 10_000, invert=True)
    # pattern search on hard bits
    bits = S.random_bits(61, 5000)
    pat = S.random_bits(62, 32)
    for p0, ne in ((100, 0), (1700, 1), (3333, 2), (4900, 3)):
        bb = pat.copy()
        flip = np.random.default_rng(p0).choice(32, ne, replace=False)
        bb[flip] ^= 1
        bits[p0: p0 + 32] = bb
    rec["pattern_bits"] = bits
    rec["pattern"] = pat
    for me in (0, 1, 2):
        rec[f"find_pattern_{me}"] = np.array(dw.find_pattern(bits, pat, me), dtype=np.int64)
    # soft sync correlation (P25 / DMR form) and all-phase soft symbols
    pat_s = dw.dibits_to_symbols(dw.int_to_bits(dw.P25_FS, 48))
    soft = S.soft_symbol_stream(63, pattern=pat_s)
    rec["soft_stream"] = soft
    rec["soft_pattern"] = pat_s
    rec["sync_corr"] = dw._sync_corr(soft, pat_s)
    f48 = dw.inst_freq(dw.lowpass(y, fs, 7.5e3), fs)
    rec["lmr_f"] = f48[:20000]
    ph = dw._lmr_symbols_all_phases(f48[:20000] - float(np.mean(f48[:20000])), 40)
    rec["lmr_phases"] = np.array([p for p, _ in ph])
    rec["lmr_soft"] = np.stack([s for _, s in ph]).astype(np.float32)
    # CRC / remainder values for a few messages
    msgs = [S.random_bits(70 + i, n) for i, n in enumerate((8, 56, 88, 112, 200))]
    rec["crc_msgs"] = _json([m.tolist() for m in msgs])
    rec["crc_modes"] = np.array([dw.poly_remainder(m, dw.MODES_GEN, 24) for m in msgs], dtype=np.int64)
    rec["crc_ccitt_msb"] = np.array([dw.crc_msb(m, 0x1021, 16, 0xFFFF) for m in msgs], dtype=np.int64)
    rec["crc_ble"] = np.array([dw.bits_to_int(dw.ble_crc24(m)) for m in msgs], dtype=np.int64)
    rec["rem_p25"] = np.array([dw.poly_remainder(np.concatenate([m, m])[:63], dw.P25_BCH_GEN, 47) for m in msgs], dtype=np.int64)
    rec["rem_pocsag"] = np.array([dw.poly_remainder(np.concatenate([m, m, m])[:31], dw.POCSAG_GEN, 10) for m in msgs], dtype=np.int64)
    return rec


def make_channelizer():
    rec = {}
    x = S.capture_iq(81)
    rec["fp"] = S.fingerprint(x)
    win = 256
    with tempfile.TemporaryDirectory() as td:
        for dtype in ("ci16_le", "cf32_le"):
            path = Path(td) / f"cap_{dtype}.sigmf-data"
            S.write_capture(x, path, dtype)
            cap = md.CaptureIQ(path, dtype, S.CAP_RATE, S.CAP_FC)
            for i, (df, bw, ov, t0, t1) in enumerate(S.CHANNEL_REQUESTS):
                y, fs, ts = cap.extract(S.CAP_FC + df, bw, ov, t0, t1)
                key = f"{dtype}__{i}"
                q = int(round(S.CAP_RATE / fs))
                hop_out = cap.hop // q
                # windows: head, tail, and around every output chunk boundary
                idx = [np.arange(0, min(win, len(y)))]
                for kb in range(1, len(y) // max(hop_out, 1) + 2):
                    c = kb * hop_out - ((int(t0 * S.CAP_RATE) - (int(t0 * S.CAP_RATE) // cap.hop) * cap.hop) // q)
                    if 0 < c < len(y):
                        idx.append(np.arange(max(0, c - 64), min(len(y), c + 64)))
                idx.append(np.arange(max(0, len(y) - win), len(y)))
                idx = np.unique(np.concatenate(idx)).astype(np.int64)
                rec[key + "__n"] = np.array(len(y))
                rec[key + "__fs"] = np.array(fs)
                rec[key + "__ts"] = np.array(ts)
                rec[key + "__idx"] = idx
                rec[key + "__val"] = y[idx]
                rec[key + "__sum"] = np.array(y.astype(np.complex128).sum())
                rec[key + "__energy"] = np.array(float(np.vdot(y, y).real))
    return rec


MAKERS = (("spectral", make_spectral), ("bursts", make_bursts), ("ofdm", make_ofdm), ("rate", make_rate),
          ("decode", make_decode), ("channelizer", make_channelizer))


def check(names=None) -> int:
    """Regenerate every reference in memory and compare it with the frozen file: 0 when all arrays are identical."""
    bad = 0
    for name, fn in MAKERS:
        if names and name not in names:
            continue
        rec = fn()
        with np.load(DATA / f"dsp_ref_{name}.npz") as z:
            frozen = {k: z[k] for k in z.files}
        diff = sorted(set(rec) ^ set(frozen)) + [k for k in rec if k in frozen and not np.array_equal(rec[k], frozen[k], equal_nan=rec[k].dtype.kind in "fc")]
        bad += len(diff)
        print(f"dsp_ref_{name}.npz: {len(rec)} arrays, {len(diff)} differ" + (f" ({diff[:6]})" if diff else ""))
    return 1 if bad else 0


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--out", help="folder for the regenerated dsp_ref_*.npz")
    g.add_argument("--check", action="store_true", help="compare with tests/data instead of writing")
    ap.add_argument("--only", nargs="*", default=None)
    a = ap.parse_args()
    if a.check:
        return check(a.only)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, fn in MAKERS:
        if a.only and name not in a.only:
            continue
        rec = fn()
        path = out / f"dsp_ref_{name}.npz"
        np.savez_compressed(path, **rec)
        print(f"{path}: {path.stat().st_size / 1e3:.0f} kB, {len(rec)} arrays")
    return 0


if __name__ == "__main__":
    sys.exit(main())
