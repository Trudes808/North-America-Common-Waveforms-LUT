"""An audit of false positives at the verified and confirmed levels (phase 16F). Nothing here is part of the classifier: every trial calls the
pipeline's own entry point for many emissions (pipeline.grouped.run_stages_many: the verifier, then the demodulator of what verified) and its
own ladder, on signals that are not the waveform asked about.

    python -m tools.audit_false_positives labels --runs <runs>                                 what the stored runs' labels rest on
    python -m tools.audit_false_positives own --out own.csv                                    each waveform's own frames through the same path
    python -m tools.audit_false_positives library --out lib.csv --snr 0 10 30                  every test transmitter against every other target
    python -m tools.audit_false_positives other --out oth.csv --snr 0 10 30                    sources no waveform of the library makes
    python -m tools.audit_false_positives pool --look <id> --out <folder>                      file mode on one look, its stage results kept
    python -m tools.audit_false_positives real --look <id> --pool <folder> --out real.csv      reversed / mirrored / off raster / other band / empty
    python -m tools.audit_false_positives borrowed --runs <runs>                               boxes whose level or waveform is another carrier's
    python -m tools.audit_false_positives images --look <id> --pool <folder> [--runs <folder of the look>]    BR/EDR labels on the receiver's image
    python -m tools.audit_false_positives ledata                                               LE advertising with a wrong address bit, as LE data
    python -m tools.audit_false_positives summary <csv> [...]                                  trials and false results per target
    python -m tools.audit_false_positives matrix <csv> [...] --png matrix.png                  target x source

A trial is one (target waveform, piece of signal). Its row holds: test, target, source, snr_db, shift_hz, rate_hz, seconds, attempted (the
verifier ran: a piece too short for it is no trial), level, log10_pfa, ok, bits, and `why`, the evidence (which can hold an address: these files
stay in a scratch folder). `level` is what the pipeline would write, for a candidate of confidence 0.5. With --alone the demodulator is also run without the verifier
(columns alone_ok, alone_bits), as tests/test_negative_sets.py does.

Recordings whose span touches 3450-3550 MHz are refused by `pool` and `real` (looks_allowed).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import pickle
import re
import sys
import time
import zlib
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np

from nacw.core import registry, stage_engine
from nacw.core.capture import CaptureIQ, SnippetSource
from nacw.core.library import load_library
from nacw.core.types import Emission, Level
from nacw.pipeline.confidence import ladder
from nacw.synth.waveforms._base import noise_only, on_power, resample_complex

KEEP_OUT = (3450e6, 3550e6)                                  # no signal of this band is a source or a target here
LOOK_RATES = (50e6, 61.44e6, 100e6, 200e6, 491.52e6)
WAVEFORMS = tuple(w for w in registry.available("synth") if registry.synth(w) is not None)
FIELDS = ["test", "target", "source", "snr_db", "shift_hz", "rate_hz", "seconds", "where", "attempted", "level", "log10_pfa", "ok", "bits",
          "alone_ok", "alone_bits", "why"]
MAX_SAMPLES = 12_000_000                                    # of one piece


# ------------------------------------------------------------------------------------------------ what a target needs
def need_rate(w: str) -> float:
    return max(o.bandwidth_hz * o.oversample for o in (registry.verifier(w), registry.demodulator(w)) if o is not None)


def look_rate(w: str, at_least: float = 0.0, pick: int = 0) -> float:
    """The rate the channelizer hands the target's stages in a look of LOOK_RATES[pick]: that rate halved while it holds the band."""
    r, need = LOOK_RATES[pick % len(LOOK_RATES)], max(need_rate(w), at_least)
    while r / 2 >= need:
        r /= 2
    return r


def piece_seconds(w: str) -> float:
    """Seconds of one piece: what the verifier needs and a typical case of the waveform, whichever is longer."""
    return max(registry.synth(w).duration_s, 1.3 * registry.verifier(w).min_duration_s, 0.02)


@lru_cache(maxsize=None)
def bands_of(w: str) -> list[tuple[float, float]]:
    """Every band a record of the library names the waveform in (as its own or as a coexisting one)."""
    out: list = []
    for e in load_library()["entries"]:
        if w in (e.get("waveforms") or []) or w in (e.get("coexist") or []):
            out += [(float(a), float(b)) for a, b in e.get("freq_ranges_hz") or []]
    return out


def overlap_declared(target: str, source: str) -> str:
    """Why a pair of library waveforms is no negative ('' when it is one)."""
    st, ss = registry.synth(target), registry.synth(source)
    if target in getattr(ss, "overlaps", ()) or source in getattr(st, "overlaps", ()):
        return "overlaps"
    if target in getattr(ss, "also_valid_as", ()):
        return "also_valid_as"
    rides = lambda c, p: getattr(registry.verifier(c), "rides_on", None) == p  # noqa: E731
    return "rides_on" if rides(source, target) else "carried by it: verifies by design" if rides(target, source) else ""


def emission_of(w: str, iq: np.ndarray, fs: float, fc: float | None = None) -> Emission:
    """The piece as an emission on the target's nominal channel (or at fc), boxed as its own."""
    s = registry.synth(w)
    b, fc = min(s.bw_hz, 0.98 * fs), fc or s.fc_hz
    return Emission(source=SnippetSource(iq, fs, fc), f_lo=fc - 0.5 * b, f_hi=fc + 0.5 * b)


def judge(w: str, ems: list[Emission], alone: bool = False) -> list[dict]:
    from nacw.pipeline.grouped import run_stages_many
    out = []
    for em, (v, d) in zip(ems, run_stages_many(w, ems)):
        lv, _, _ = ladder(0.5, v, d)
        out.append({"attempted": int(bool(v.attempted)), "level": lv.name.lower(), "log10_pfa": "" if v.log10_pfa is None else round(v.log10_pfa, 2),
                    "ok": int(bool(d is not None and d.ok)), "bits": round(d.integrity_bits, 1) if d is not None else "",
                    "why": (v.evidence or "")[:260] + (" || " + (d.evidence or "")[:160] if d is not None else "")})
    if alone:
        with stage_engine.stage_scope():
            for r, d in zip(out, registry.demodulator(w).demod_many(ems)):
                r["alone_ok"], r["alone_bits"] = int(bool(d.ok)), round(d.integrity_bits, 1)
                if d.ok:
                    r["why"] += " || alone: " + (d.evidence or "")[:200]
    return out


class Out:
    """The rows of a run, appended to a file as they are made; trials already in it are not made again."""

    def __init__(self, path: str):
        self.path = Path(path)
        self.done = set()
        if self.path.exists():
            with open(self.path, newline="") as f:
                self.done = {self.key(r) for r in csv.DictReader(f)}
        self.f = open(self.path, "a", newline="")
        self.w = csv.DictWriter(self.f, fieldnames=FIELDS, extrasaction="ignore")
        if not self.done and self.path.stat().st_size == 0:
            self.w.writeheader()

    @staticmethod
    def key(r) -> tuple:
        return (r["test"], r["target"], r["source"], str(r["snr_db"]), str(r["where"]))

    def add(self, meta: dict, res: dict) -> None:
        self.w.writerow({**meta, **res})
        self.f.flush()
        if res["level"] in ("verified", "confirmed") or res.get("alone_ok"):
            print(f"{meta['test']}: {meta['target']} {res['level']} on {meta['source']} (snr {meta['snr_db']}, {meta['where']}): Pfa {res['log10_pfa']}, "
                  f"bits {res['bits']}, alone {res.get('alone_ok', '')} {res.get('alone_bits', '')}", flush=True)


# ------------------------------------------------------------------------------------------------ synthetic pieces
def with_noise(x: np.ndarray, fs: float, bw: float, snr_db: float, rng) -> np.ndarray:
    """Noise snr_db below the mean power of the signal's on-samples in the target's band `bw` (0 dB: as strong as the noise in it)."""
    p = on_power(x)
    return (x + noise_only(len(x), rng) * np.float32(math.sqrt(p / 10 ** (snr_db / 10) * fs / bw))).astype(np.complex64)


def shifted(x: np.ndarray, fs: float, df: float) -> np.ndarray:
    return x if df == 0 else (x * np.exp(2j * np.pi * df / fs * np.arange(len(x)))).astype(np.complex64)


def library_piece(source: str, seconds: float, fs: float, rng) -> np.ndarray:
    """Different frames of a test transmitter, one after the other, for `seconds` at rate fs (at most eight different cases, then in another order)."""
    s = registry.synth(source)
    parts, n, want = [], 0, int(seconds * s.fs)
    while n < want and len(parts) < 8:
        parts.append(s.case(rng, 60.0).iq)                       # with the transmitter's own carrier offset and start delay
        n += len(parts[-1])
    base = list(parts)
    while n < want:
        parts.append(base[int(rng.integers(len(base)))])
        n += len(parts[-1])
    return resample_complex(np.concatenate(parts)[:want], s.fs, fs)


SYMBOL_RATE = {"atsc_tv": 10.762238e6, "bluetooth_le": 1e6, "ble_beacons_trackers": 1e6, "bluetooth_classic": 1e6, "bluetooth_le_data": 2e6, "dect": 1.152e6,
               "dmr": 4800.0, "p25_phase1": 4800.0, "flex": 1600.0, "pocsag": 1200.0, "eas_same_afsk": 520.83, "fm_broadcast": 1187.5 * 8,
               "ieee802154_oqpsk": 2e6, "ism900_fhss_beacon_a": 9595.87, "itron_ert": 32768.0, "mode_s_adsb_1090": 2e6, "uat_978": 1.041667e6,
               "wifi_80211b_dsss": 11e6, "noaa_weather_radio": 2400.0, "nxdn": (2400.0, 4800.0), "p25_phase1_lsm": 4800.0, "ysf_c4fm": 4800.0, "dstar": 4800.0, "ais": 9600.0, "aprs_ax25_1200": 1200.0, "packet_9600_g3ruh": 9600.0,
               "mdc1200": 1200.0, "lmr_analog_nbfm": 2400.0, "p25_phase2_tdma_outbound": 6000.0,
               "zwave_908": (19200.0, 40000.0, 100000.0), "wisun_sun_fsk_900": (50e3, 100e3, 150e3, 200e3, 300e3), "landis_gyr_gridstream_900": (9600.0, 19200.0, 38400.0), "uhf_rfid_gen2_reader_900": (40e3, 80e3, 160e3), "nordic_esb_2g4_gfsk": (2e6, 1e6, 250e3), "bluetooth_le_ext_adv": (1e6, 2e6), "microwave_oven": (1e6, 2e6), "neptune_r900": 32768.0, "itron_idm": 32768.0, "zwave_lr_912": 800e3,
               "acars_vhf": 2400.0, "air_band_voice": 2400.0, "vdl2_136975": 10500.0, "uat_978_ground_uplink": 1.041667e6, "ssr_mode_ac_reply_1090": (1 / 1.45e-6, 2 / 1.45e-6),
               "ssr_interrogation_1030": (4e6, 1.25e6), "dme": (1 / 3.5e-6, 1 / 12e-6),
               "dji_ocusync_uplink": 1.08e6, "dji_lightbridge_uplink": 1e6, "remote_id_astm_f3411": 1e6,
               "radiosonde_rs41": 4800.0, "radiosonde_dfm": 2500.0, "radiosonde_imet4": 1200.0, "radiosonde_lms6": 4800.0, "iridium": 25e3, "vhf_dsc_ch70": 1200.0,
               "sirius_xm": (3.7584e6, 1.64e6),
               "gps_l1_ca": 1.023e6, "glonass_l1of": 511e3, "galileo_e1_os": 1.023e6}

SYMBOL_RATE["meteor_m_lrpt"] = 72e3


def _own(table: dict, target: str, default: float, rng) -> float:
    """The target's own rate or period; of a waveform with several (a tuple) one of them, drawn."""
    v = table.get(target, default)
    return float(v[int(rng.integers(len(v)))]) if isinstance(v, tuple) else v


def _gfsk(rng, n, fs, rs, h, bt=0.5, levels=2):
    k = int(n * rs / fs) + 4
    a = rng.integers(0, levels, k) * 2.0 - (levels - 1)
    a = a / max(levels - 1, 1)
    f = np.interp(np.arange(n) / fs * rs, np.arange(k), a) if bt < 0.4 else a[np.minimum((np.arange(n) / fs * rs).astype(np.int64), k - 1)]
    return np.exp(1j * 2 * np.pi * np.cumsum(f * 0.5 * h * rs) / fs)


def _psk(rng, n, fs, rs, kind):
    k = int(n * rs / fs) + 8
    q = rng.integers(0, 4, k)
    ph = np.cumsum(np.pi / 4 + np.pi / 2 * q) if kind == "pi4dqpsk" else np.pi / 4 + np.pi / 2 * q
    s = np.exp(1j * ph)
    t = np.arange(n) / fs * rs                                    # raised-cosine transitions between the symbols (alpha 0.35 as a shape, not a filter)
    i = np.minimum(t.astype(np.int64), k - 2)
    u = np.clip((t - i - 0.65) / 0.35, 0.0, 1.0)
    w = 0.5 - 0.5 * np.cos(np.pi * u)
    return s[i] * (1 - w) + s[i + 1] * w


def _audio(rng, n, fs, f_hi=3000.0):
    """Speech-like audio: noise in 300 Hz to f_hi with a syllabic envelope, unit peak."""
    m = max(int(n / fs * 4 * f_hi), 64)
    X = np.fft.rfft(rng.standard_normal(m))
    f = np.fft.rfftfreq(m, 1 / (4 * f_hi))
    a = np.fft.irfft(X * ((f > 300) & (f < f_hi)) / (1 + f / 800), m)
    a *= 0.15 + np.abs(np.interp(np.arange(m), np.linspace(0, m, max(int(m / (4 * f_hi) * 5), 3)), rng.uniform(0, 1, max(int(m / (4 * f_hi) * 5), 3))))
    return np.interp(np.arange(n) / fs * 4 * f_hi, np.arange(m), a / max(np.abs(a).max(), 1e-9))


def other_piece(kind: str, target: str, n: int, fs: float, rng) -> np.ndarray:
    """n samples of a source no waveform of the library makes, its width or rate chosen near the target's own."""
    bw = min(registry.synth(target).bw_hz, 0.8 * fs)
    t = np.arange(n) / fs
    rs = _own(SYMBOL_RATE, target, bw / 1.3, rng) * float(rng.uniform(0.985, 1.015))
    rs = min(rs, 0.7 * fs)
    if kind == "tone":
        return np.exp(2j * np.pi * (rng.uniform(-0.4, 0.4) * bw * t + rng.uniform()))
    if kind == "chirp":                                          # sweeps over the band, one after the other
        T = float(10 ** rng.uniform(-4, -1.5))
        u = np.mod(t, T)
        return np.exp(2j * np.pi * (-0.5 * bw * u + 0.5 * bw / T * u ** 2)) if rng.uniform() < 0.5 else np.exp(-2j * np.pi * (-0.5 * bw * u + 0.5 * bw / T * u ** 2))
    if kind == "mains-clocked sweep":                            # a frame-based radar or motion sensor: one sweep of 2.5 to 7 ms in every frame of 60 or 120 a second, up or up and down, off in between
        rate, on, span = float(rng.choice([60.0, 60.0, 120.0])), float(rng.uniform(2.5e-3, 7e-3)), min(float(rng.uniform(0.7, 2.0)) * bw, 0.8 * fs)
        on = min(on, 0.7 / rate)
        u = np.mod(t - float(rng.uniform(0, 1 / rate)), 1 / rate)
        z = np.minimum(u / on, 1.0)
        f = span * (np.abs(2 * z - 1) - 0.5) if rng.uniform() < 0.5 else span * (z - 0.5)
        return np.where(u < on, np.exp(2j * np.pi * np.cumsum(np.where(u < on, f, 0.0)) / fs), 0)
    if kind == "pulses":
        pri, wid = float(10 ** rng.uniform(-4.5, -2.7)), 0.0
        wid = float(rng.uniform(0.02, 0.4)) * pri
        return (np.mod(t, pri) < wid).astype(np.complex64) * np.exp(2j * np.pi * rng.uniform(-0.2, 0.2) * bw * t)
    if kind == "analogue FM":
        dev = 0.3 * bw if bw > 60e3 else 4.5e3 if bw > 11e3 else 0.3 * bw
        a = _audio(rng, n, fs, 3000.0 if bw <= 60e3 else 12e3)
        return np.exp(2j * np.pi * np.cumsum(a) * dev / fs)
    if kind == "AM":
        return (1 + 0.8 * _audio(rng, n, fs)) * np.exp(2j * np.pi * rng.uniform(-0.1, 0.1) * bw * t)
    if kind == "OFDM":                                           # FFT length, prefix and occupied share at random, QPSK
        nfft = int(2 ** rng.integers(5, 12) * rng.choice([1.0, 1.25, 1.5]))
        cp, used = int(nfft * rng.choice([1 / 32, 1 / 16, 1 / 14, 1 / 8, 1 / 4])), max(4, int(nfft * 0.8))
        m = int(n * bw / fs) // (nfft + cp) + 2
        X = np.zeros((m, nfft), complex)
        X[:, np.r_[1:used // 2 + 1, nfft - used // 2:nfft]] = np.exp(1j * (np.pi / 4 + np.pi / 2 * rng.integers(0, 4, (m, 2 * (used // 2)))))
        x = np.fft.ifft(X, axis=1)
        x = np.concatenate([x[:, -cp:], x], axis=1).ravel().astype(np.complex64) * math.sqrt(nfft)
        return resample_complex(x, bw, fs)[:n]
    if kind == "GFSK":
        return _gfsk(rng, n, fs, rs, float(rng.choice([0.32, 0.5, 0.7, 1.0])))
    if kind == "4-FSK":
        return _gfsk(rng, n, fs, rs, float(rng.choice([0.5, 0.75, 1.0])), levels=4)
    if kind == "QPSK":
        return _psk(rng, n, fs, rs, "qpsk")
    if kind == "pi/4-DQPSK":
        return _psk(rng, n, fs, rs, "pi4dqpsk")
    if kind == "OOK":
        k = int(n * rs / fs) + 2
        return rng.integers(0, 2, k)[(np.arange(n) * rs / fs).astype(np.int64)].astype(np.complex64)
    if kind == "spur comb":
        d = float(bw / rng.integers(4, 40))
        return sum(rng.uniform(0.3, 1.0) * np.exp(2j * np.pi * (k * d * t + rng.uniform())) for k in range(-12, 13) if abs(k * d) < 0.5 * fs)
    if kind == "spread-spectrum clock":
        fm, dev = float(rng.uniform(28e3, 34e3)), float(rng.uniform(0.2, 0.9)) * bw
        tri = 2 * np.abs(2 * np.mod(t * fm, 1.0) - 1) - 1
        return np.exp(2j * np.pi * np.cumsum(tri) * 0.5 * dev / fs)
    if kind == "zeros":
        return np.zeros(n, dtype=np.complex64)
    if kind == "constant":
        return np.ones(n, dtype=np.complex64)
    if kind == "noise":
        return noise_only(n, rng)
    if kind == "clipped noise":
        x = noise_only(n, rng)
        return np.clip(x.real, -0.5, 0.5) + 1j * np.clip(x.imag, -0.5, 0.5)
    if kind == "periodic noise":                                 # the same noise again and again: at the target's frame, or any period
        T = _own(PERIODS, target, 0.0, rng) if rng.uniform() < 0.6 else 0.0
        m = int(round((T or float(10 ** rng.uniform(-4, -1.7))) * fs))
        m = min(max(m, 64), max(n // 3, 64))
        return np.resize(noise_only(m, rng), n)
    if kind in REPEATING:
        return repeating_piece(kind, n, fs, bw, rng)
    raise ValueError(kind)


# What breaks a bound that counts samples, symbols or tones as independent values: a signal that comes back. After one period nothing in it is new, however long the
# piece is, and a chance match of the first period is there again in every other one (package of 2026-12-28, bounds on dependent samples).
REPEATING = ("keyed train", "frame without gaps", "repeated band noise", "stepped carrier")
REPEAT_S = (0.2e-3, 50e-3)


def repeating_piece(kind: str, n: int, fs: float, bw: float, rng) -> np.ndarray:
    """n samples of one of REPEATING inside the width bw. The period is drawn evenly on a log scale over REPEAT_S (at most a third of the piece), and is no whole
    number of samples but for the noise. The two of bits are switched on and off, or between two frequencies; the carrier goes on under the keying."""
    T = min(float(10 ** rng.uniform(*np.log10(REPEAT_S))), n / fs / 3)
    t = np.arange(n) / fs
    if kind == "repeated band noise":
        m = max(int(round(T * fs)), 64)
        f = np.abs(np.fft.fftfreq(m, 1 / fs))
        X = noise_only(m, rng) * (f <= 0.5 * bw * float(rng.uniform(0.2, 1.0)))
        if not X.any():
            X[1] = 1.0
        return np.resize(np.fft.ifft(X) * m / math.sqrt(max(np.count_nonzero(X), 1)), n)
    u = np.mod(t + float(rng.uniform(0, T)), T)
    if kind == "stepped carrier":
        k = int(rng.integers(2, 9))
        f = rng.uniform(-0.45, 0.45, k) * bw
        return np.exp(2j * np.pi * np.cumsum(f[np.minimum((u / T * k).astype(np.int64), k - 1)]) / fs)
    on = T * (float(rng.uniform(0.1, 0.9)) if kind == "keyed train" else 1.0)
    top = min(0.7 * fs, 0.7 * bw)
    bits = int(np.clip(on * 10 ** rng.uniform(math.log10(min(8 / on, 0.5 * top)), math.log10(top)), 8, 1e6))      # of one frame
    a = rng.integers(0, 2, bits)
    a[0] = 1
    a = a[np.minimum((u / on * bits).astype(np.int64), bits - 1)]
    fc = float(rng.uniform(-0.2, 0.2)) * bw
    if rng.uniform() < 0.5:
        x = a * np.exp(2j * np.pi * fc * t)
    else:
        x = np.exp(2j * np.pi * np.cumsum(fc + (a - 0.5) * float(rng.uniform(0.1, 0.5)) * bw) / fs)
    return np.where(u < on, x, 0)


PERIODS = {"lte_downlink": 5e-3, "lte_m": 10e-3, "nbiot": 10e-3, "nr_fr1_dl": 20e-3, "lte_ul": 0.5e-3, "nr_ul": 1e-3, "cv2x_pc5": (1e-3, 214.0625e-6), "atsc_tv": 313 * 832 / 10.762238e6, "atsc3_tv": 16384 / 6.912e6, "dect": 10e-3,
           "dmr": 30e-3, "hd_radio_fm": 32 * 2160 / 744187.5, "pocsag": 544 / 1200, "p25_phase1": 7.5e-3, "fm_broadcast": 26 / 1187.5, "uat_978": 1e-3,
           "nxdn": (80e-3, 40e-3), "p25_phase1_lsm": 7.5e-3, "ysf_c4fm": 100e-3, "dstar": 420e-3, "ais": 256 / 9600, "aprs_ax25_1200": 8 / 1200, "packet_9600_g3ruh": 8 / 9600, "mdc1200": 64 / 1200, "lmr_analog_nbfm": 7e-3, "p25_phase2_tdma_outbound": 30e-3,
           "dme": (12e-6, 30e-6, 36e-6), "ssr_mode_ac_reply_1090": (20.3e-6, 1.45e-6), "ssr_interrogation_1030": (2e-6, 8e-6, 21e-6), "uat_978_ground_uplink": 5.5e-3,
           "vdl2_136975": 16 / 10500, "acars_vhf": 24 / 2400, "air_band_voice": 5e-3,
           # wave 3J: the symbol without and with its prefix, and the distance of the reference symbols
           "dji_ocusync_link": (1 / 15e3, 1096 / 15.36e6, 7 * 1096 / 15.36e6), "dji_ocusync_uplink": (1 / 15e3, 137 / 1.92e6, 6 * 137 / 1.92e6), "dji_droneid_ocusync": (1 / 15e3, 2 * 1096 / 15.36e6),
           "dji_lightbridge_link": (1 / 10937.5, 1152 / 11.2e6), "dji_lightbridge_uplink": (1 / 10937.5, 1152 / 11.2e6), "expresslrs_2g4": (32 / 812.5e3, 2e-3, 4e-3), "expresslrs_900": (64 / 500e3, 5e-3),
           "radiosonde_rs41": (1.0, 512 / 4800), "radiosonde_dfm": 560 / 2500, "radiosonde_imet4": (1.0, 380 / 1200), "radiosonde_lms6": 4160 / 4800, "iridium": (90e-3, 28 / 25e3), "vhf_dsc_ch70": 20 / 1200,
           "sirius_xm": (1024 / 3.7584e6, 3456 / 1.64e6), "sirius_xm_terrestrial": (2048 / 8.1921375e6, 2232 / 8.1921375e6, 7.2e-3)}
PERIODS["meteor_m_lrpt"] = 8192 / 72e3
OTHER = ("tone", "chirp", "pulses", "analogue FM", "AM", "OFDM", "GFSK", "4-FSK", "QPSK", "pi/4-DQPSK", "OOK", "spur comb", "spread-spectrum clock", "zeros",
         "constant", "clipped noise", "periodic noise", "noise", "mains-clocked sweep") + REPEATING
NO_NOISE = ("zeros", "constant", "clipped noise", "periodic noise", "noise")      # as they are: noise would only hide them


def rng_of(*a) -> np.random.Generator:
    return np.random.default_rng(zlib.crc32("|".join(str(x) for x in a).encode()))


def other_trial(w: str, source: str, snr: float, k: int) -> tuple[dict, Emission]:
    """(the row's columns, the emission) of trial k of `other`: a source of OTHER at snr dB on the target's channel. The seed is the trial's
    name, so tests/test_negative_sets.py shows the verifiers the audit's own pieces."""
    sy, frac = registry.synth(w), SHIFTS[(k + int(snr) // 10) % 5]
    rng = rng_of("other", w, source, float(snr), k)
    fs = look_rate(w, 0.0, int(rng.integers(5)))
    secs = min(piece_seconds(w), MAX_SAMPLES / fs)
    x = shifted(np.asarray(other_piece(source, w, int(secs * fs), fs, rng), dtype=np.complex64), fs, frac * sy.bw_hz)
    if source not in NO_NOISE:
        x = with_noise(x, fs, sy.bw_hz, snr, rng)
    return {"test": "other", "target": w, "source": source, "snr_db": float(snr), "shift_hz": frac * sy.bw_hz, "where": f"trial {k}", "rate_hz": fs,
            "seconds": round(len(x) / fs, 4)}, emission_of(w, x, fs)


SHIFTS = (0.0, 0.25, -0.5, 0.1, -0.33)                       # of the target's bandwidth off its channel's centre


def synthetic(a) -> None:
    out = Out(a.out)
    targets = [w for w in WAVEFORMS if not a.target or w in a.target][a.part::a.parts]
    for w in targets:
        t0 = time.time()
        sy, sec = registry.synth(w), piece_seconds(w)
        jobs = []
        for snr in a.snr:
            if a.command == "own":
                srcs = [w]
            elif a.command == "library":
                srcs = [s for s in WAVEFORMS if s != w]
            else:
                srcs = [s for s in OTHER if s not in NO_NOISE or snr == a.snr[0]]
            for s in srcs:
                if a.source and s not in a.source:
                    continue
                for k in range(a.trials):
                    jobs.append((snr, s, k))
        batch: list = []
        for snr, s, k in jobs:
            test = {"own": "own", "library": "library", "other": "other"}[a.command]
            if a.command == "library" and overlap_declared(w, s):
                test = "library, declared (" + overlap_declared(w, s) + ")"
            frac = SHIFTS[(k + int(snr) // 10) % 5] if a.command != "own" else 0.0
            rng = rng_of(a.command, w, s, snr, k)
            where = f"trial {k}"
            meta = {"test": test, "target": w, "source": s, "snr_db": snr, "shift_hz": frac * sy.bw_hz, "where": where}
            if Out.key(meta) in out.done:
                continue
            if a.command == "other":
                batch.append(other_trial(w, s, snr, k))
                if sum(len(e.source.iq) for _, e in batch) > 4 * MAX_SAMPLES or len(batch) >= 32:
                    _flush(out, w, batch, a.alone)
                    batch = []
                continue
            fs = look_rate(w, registry.synth(s).fs, int(rng.integers(5)))
            secs = min(sec, MAX_SAMPLES / fs)
            if a.command == "own":                               # the transmitter's own case (its noise, its channel), at a look's rate
                c = registry.synth(w).case(rng, snr)
                x = resample_complex(c.iq, c.fs, fs)
                batch.append(({**meta, "rate_hz": fs, "seconds": round(len(x) / fs, 4)}, emission_of(w, x, fs, c.fc_hz)))
                continue
            x = with_noise(shifted(library_piece(s, secs, fs, rng), fs, frac * sy.bw_hz), fs, sy.bw_hz, snr, rng)
            batch.append(({**meta, "rate_hz": fs, "seconds": round(len(x) / fs, 4)}, emission_of(w, x, fs)))
            if sum(len(e.source.iq) for _, e in batch) > 4 * MAX_SAMPLES or len(batch) >= 32:
                _flush(out, w, batch, a.alone)
                batch = []
        _flush(out, w, batch, a.alone)
        print(f"-- {a.command} {w}: {len(jobs)} pieces of {sec:.3f} s, {time.time() - t0:.0f} s", flush=True)


def _flush(out: Out, w: str, batch: list, alone: bool = False) -> None:
    if batch:
        for (meta, _), r in zip(batch, judge(w, [e for _, e in batch], alone)):
            out.add(meta, r)


# ------------------------------------------------------------------------------------------------ recordings
def looks_allowed() -> dict:
    from tools.wideband_looks import discover
    return {x.id: x for x in discover(None, 0.0) if not (x.span[0] < KEEP_OUT[1] and x.span[1] > KEEP_OUT[0])}


def slim(r):
    if r is None:
        return None
    return {"verified": bool(getattr(r, "verified", False)), "ok": bool(getattr(r, "ok", False)), "log10_pfa": getattr(r, "log10_pfa", None),
            "bits": float(getattr(r, "integrity_bits", 0.0) or 0.0), "evidence": r.evidence, "events": list(r.events or []), "search": dict(r.search or {})}


def pool(a) -> None:
    """File mode on one look (the arguments tools.wideband_looks uses), with every stage result of its pool written to pool.pkl. The results hold
    addresses in memory form: a scratch folder only."""
    look = looks_allowed()[a.look]
    from nacw.pipeline import cascade
    from tools.wideband_looks import classify
    kept = {}
    real = cascade.add_box_labels

    def keep(stem, tracks, rows, pool, obs, *x, **k):
        kept["pool"] = [{"waveform": i.waveform, "entry": (i.entry or {}).get("id", ""), "role": i.role, "looks": i.looks, "v": slim(i.v), "d": slim(i.d)} for i in pool.items]
        kept["observed"] = obs
        kept["boxes"] = [(r.t0, r.t0 + r.dur, r.f_lo, r.f_hi, r.bin_hz, r.row_s) for t in tracks for r in t.regions]
        return real(stem, tracks, rows, pool, obs, *x, **k)
    cascade.add_box_labels = keep
    out = Path(a.out)
    info = classify(look, out, "batch", "device" if os.environ.get("NACW_BACKEND") != "numpy" else "host", ["--quick"])      # the audit of 2026-12-23 is of quick mode; run.json says so
    with open(out / "pool.pkl", "wb") as f:
        pickle.dump(kept, f)
    print(f"{a.look}: {info['run_seconds']} s, {len(kept.get('pool', []))} results", flush=True)


# ------------------------------------------------------------------------------------------------ the stored runs' labels
def labels(a) -> None:
    n, near = Counter(), []
    for p in sorted(Path(a.runs).glob("*/*/lut_boxes.csv")):
        look = f"{p.parent.parent.name}/{p.parent.name}"
        with open(p, newline="") as f:
            for r in csv.DictReader(f):
                if r["level"] not in ("verified", "confirmed"):
                    continue
                n[(r["waveform"], r["level"], r["how"])] += 1
                fc = 0.5 * (float(r["f_lo_hz"]) + float(r["f_hi_hz"]))
                if KEEP_OUT[0] <= fc <= KEEP_OUT[1]:
                    continue
                pf = re.findall(r"log10 Pfa (-?[\d.]+)", r["evidence"])
                bt = re.findall(r"confirmed: (\d+) integrity", r["evidence"])
                if r["level"] == "verified" and pf and float(pf[-1]) >= -5.0:
                    near.append((r["waveform"], "verified", float(pf[-1]), look))
                if r["level"] == "confirmed" and bt and float(bt[-1]) < 27:
                    near.append((r["waveform"], "confirmed", float(bt[-1]), look))
    print("| waveform | level | labelled by | boxes |\n|---|---|---|---|")
    for k, v in sorted(n.items()):
        print("| " + " | ".join(k) + f" | {v} |")
    c = Counter((w, lv) for w, lv, _, _ in near)
    print("\nwithin one decade of the bound (verified) or 3 bits of 24 (confirmed): " + ", ".join(f"{w} {lv} {k}" for (w, lv), k in sorted(c.items())))


# ------------------------------------------------------------------------------------------------ real pieces
# Where a waveform can be, beyond the bands its records name: the bands of every waveform of its family, and what is allocated to the service in the US.
FAMILIES = [({"bluetooth_le", "bluetooth_le_data", "bluetooth_classic", "ble_beacons_trackers", "bluetooth_le_ext_adv", "nordic_esb_2g4_gfsk", "microwave_oven"}, []),
            ({w for w in WAVEFORMS if w.startswith("wifi_") and w != "wifi_halow_80211ah"}, [(2400e6, 2500e6), (5150e6, 5895e6), (5925e6, 7125e6)]),
            ({"dji_ocusync_link", "dji_ocusync_uplink", "dji_droneid_ocusync", "dji_lightbridge_link", "dji_lightbridge_uplink", "drone_wifi_link", "remote_id_wifi", "wfb_broadcast_video", "remote_id_astm_f3411",
              "expresslrs_2g4"}, [(2400e6, 2500e6), (5725e6, 5850e6)]),
            ({"expresslrs_900"}, [(902e6, 928e6)]),
            ({"ieee802154_oqpsk"}, [(2400e6, 2485e6), (902e6, 928e6)]),
            ({"lte_downlink", "lte_m", "nbiot", "nr_fr1_dl"}, [(617e6, 652e6), (717e6, 768e6), (869e6, 894e6), (1525e6, 1559e6), (1930e6, 2020e6), (2110e6, 2200e6),
                                                               (2345e6, 2360e6), (2496e6, 2690e6), (3400e6, 4000e6), (859e6, 869e6), (935e6, 940e6)]),
            ({"lte_ul", "nr_ul"}, [(663e6, 716e6), (776e6, 798e6), (814e6, 849e6), (896e6, 901e6), (1626e6, 1661e6), (1695e6, 1780e6), (1850e6, 1920e6), (2305e6, 2320e6),
                                   (2496e6, 2690e6), (3400e6, 4000e6)]),
            ({"cv2x_pc5"}, [(5855e6, 5925e6)]),
            ({"p25_phase1", "p25_phase1_lsm", "p25_phase2_tdma_outbound", "dmr", "nxdn", "ysf_c4fm", "dstar", "aprs_ax25_1200", "packet_9600_g3ruh", "mdc1200", "ais", "lmr_analog_nbfm", "flex", "pocsag", "vhf_dsc_ch70"}, [(30e6, 50e6), (136e6, 174e6), (380e6, 512e6), (764e6, 776e6), (794e6, 824e6), (851e6, 869e6), (896e6, 902e6),
                                                       (929e6, 941e6)]),
            ({"itron_ert", "lora_us915", "ism900_fhss_beacon_a", "zwave_908", "wisun_sun_fsk_900", "landis_gyr_gridstream_900", "uhf_rfid_gen2_reader_900", "neptune_r900", "itron_idm", "zwave_lr_912"}, [(902e6, 928e6), (433e6, 435e6)]),
            ({"fm_broadcast", "hd_radio_fm", "eas_same_afsk"}, [(76e6, 108e6)]),
            ({"eas_same_afsk", "noaa_weather_radio"}, [(162e6, 163e6)])]
FAMILIES.append(({"meteor_m_lrpt"}, [(137e6, 138e6)]))
# half of each is how far `off raster` moves an emission
RASTER = {"fm_broadcast": 200e3, "hd_radio_fm": 200e3, "atsc_tv": 6e6, "atsc3_tv": 6e6, "noaa_weather_radio": 25e3, "p25_phase1": 12.5e3, "dmr": 12.5e3, "nxdn": 12.5e3, "p25_phase1_lsm": 12.5e3, "ysf_c4fm": 12.5e3, "dstar": 12.5e3, "aprs_ax25_1200": 25e3, "packet_9600_g3ruh": 25e3, "mdc1200": 12.5e3, "ais": 25e3, "lmr_analog_nbfm": 12.5e3, "p25_phase2_tdma_outbound": 12.5e3, "flex": 25e3, "pocsag": 25e3, "vhf_dsc_ch70": 25e3,
          "bluetooth_le": 2e6, "ble_beacons_trackers": 2e6, "bluetooth_le_data": 2e6, "bluetooth_classic": 1e6, "dect": 1.728e6, "ieee802154_oqpsk": 5e6,
          "lte_downlink": 100e3, "nr_fr1_dl": 1.44e6, "lora_us915": 200e3, "ism900_fhss_beacon_a": 361.816e3, "wisun_sun_fsk_900": 200e3, "landis_gyr_gridstream_900": 100e3, "uhf_rfid_gen2_reader_900": 500e3, "nordic_esb_2g4_gfsk": 1e6, "bluetooth_le_ext_adv": 2e6, "microwave_oven": 10e6, "neptune_r900": 131.072e3, "zwave_lr_912": 8e6, "mode_s_adsb_1090": 1e6, "uat_978": 1e6,
          "dji_ocusync_link": 2e6, "dji_ocusync_uplink": 2e6, "dji_droneid_ocusync": 15e6, "dji_lightbridge_link": 10e6, "dji_lightbridge_uplink": 1e6, "drone_wifi_link": 20e6, "remote_id_wifi": 20e6,
          "wfb_broadcast_video": 20e6, "remote_id_astm_f3411": 2e6, "expresslrs_2g4": 1e6, "expresslrs_900": 0.6e6,
          "gps_l1_ca": 1e3, "glonass_l1of": 1e3, "galileo_e1_os": 1e3,
          "wifi_80211b_dsss": 5e6, **{w: 20e6 for w in WAVEFORMS if w.startswith("wifi_") and w != "wifi_80211b_dsss"}, "wifi_halow_80211ah": 2e6}
RASTER["meteor_m_lrpt"] = 800e3
MARGIN = 2e6


@lru_cache(maxsize=None)
def possible_bands(w: str) -> list[tuple[float, float]]:
    out = list(bands_of(w))
    for ws, extra in FAMILIES:
        if w in ws:
            out += extra + [b for x in ws for b in bands_of(x)]
    return out


def can_be(w: str, lo: float, hi: float) -> bool:
    return any(lo < b + MARGIN and hi > a - MARGIN for a, b in possible_bands(w))


def own_places(w: str, kept: dict, n: int, rng) -> list[tuple[float, float, float, float]]:
    """(t0, t1, f_lo, f_hi) of up to n verified or confirmed emissions of w in a pool, no two in one channel and piece of time."""
    sec, seen, out = piece_seconds(w), set(), []
    from nacw.core.channels import centres_for
    rule = registry.verifier(w).centre_rule
    for it in kept["pool"]:
        if it["waveform"] != w or not (it["v"] and it["v"]["verified"] or it["d"] and it["d"]["ok"]):
            continue
        for e in (it["v"] or it["d"])["events"]:
            fc, bw = 0.5 * (e.f_lo + e.f_hi), e.f_hi - e.f_lo
            if rule.split(":")[0] in ("set", "raster", "fixed"):
                fc = (centres_for(rule, fc, bw, 1e8) or [fc])[0]
            k = (round(fc / 25e3), int(0.5 * (e.t0 + e.t1) / sec))
            if k not in seen:
                seen.add(k)
                out.append((e.t0, e.t1, fc - 0.5 * bw, fc + 0.5 * bw))
    return [out[i] for i in rng.permutation(len(out))[:n]]


class Look:
    def __init__(self, look):
        meta = json.loads((Path(look.data_root) / f"{look.stem}.sigmf-meta").read_text())
        self.cap = CaptureIQ(Path(look.data_root) / f"{look.stem}.sigmf-data", meta["global"]["core:datatype"], look.rate, look.fc, max_samples=1 << 30,
                             backend="numpy" if os.environ.get("NACW_BACKEND") == "numpy" else "cupy", cache_bytes=8 << 30)
        use = 400e6 if abs(look.rate - 491.52e6) < 1 else 0.98 * look.rate
        self.lo, self.hi, self.T = look.fc - 0.5 * use, look.fc + 0.5 * use, self.cap.duration

    def cut(self, w: str, fc: float, t_mid: float, sec: float):
        """The target's band around fc for `sec` seconds around t_mid: (iq, rate)."""
        t0 = min(max(t_mid - 0.5 * sec, 0.0), max(self.T - sec, 0.0))
        y, fs, _ = self.cap.extract(fc, need_rate(w), 1.0, t0, min(t0 + sec, self.T))
        return np.asarray(y, dtype=np.complex64), fs


def _em(iq, fs, fc, f_lo, f_hi) -> Emission:
    return Emission(source=SnippetSource(iq, fs, fc), f_lo=f_lo, f_hi=f_hi)


def real(a) -> None:
    look = looks_allowed()[a.look]
    with open(Path(a.pool) / "pool.pkl", "rb") as f:
        kept = pickle.load(f)
    out, L = Out(a.out), Look(look)
    boxes = np.array([b[:4] for b in kept.get("boxes", [])], dtype=float).reshape(-1, 4)
    named = _names(kept, boxes)
    with stage_engine.engine("host" if os.environ.get("NACW_BACKEND") == "numpy" else "device"):
        for w in [w for w in WAVEFORMS if not a.target or w in a.target]:
            sec, t0, batch = min(piece_seconds(w), L.T), time.time(), []
            half_span = 0.5 * need_rate(w)

            def put(test, source, where, em, shift=0.0):
                meta = {"test": test, "target": w, "source": source, "snr_db": "", "shift_hz": shift, "where": f"{a.look} {where}", "rate_hz": em.source.rate,
                        "seconds": round(em.source.duration, 4)}
                if Out.key(meta) not in out.done:
                    batch.append((meta, em))
                if len(batch) >= 32 or sum(len(e.source.iq) for _, e in batch) > 2 * MAX_SAMPLES:
                    _flush(out, w, batch)
                    batch.clear()
            if "own" in a.tests:
                for (e0, e1, flo, fhi) in own_places(w, kept, a.n_own, rng_of("own", a.look, w)):
                    fc = 0.5 * (flo + fhi)
                    if fc - 0.5 * registry.verifier(w).bandwidth_hz < L.lo - 5e6 or fc + 0.5 * registry.verifier(w).bandwidth_hz > L.hi + 5e6:
                        continue
                    x, fs = L.cut(w, fc, 0.5 * (e0 + e1), max(sec, 1.2 * min(e1 - e0, 0.2)))
                    b = max(fhi - flo, min(registry.synth(w).bw_hz, 0.98 * fs)) if w not in ("lte_ul", "nr_ul") else fhi - flo
                    at = f"{fc / 1e6:.4f} MHz {e0:.5f} s"
                    put("real, as received", w, at, _em(x, fs, fc, fc - 0.5 * b, fc + 0.5 * b))
                    put("real, reversed in time", w, at, _em(x[::-1].copy(), fs, fc, fc - 0.5 * b, fc + 0.5 * b))
                    put("real, spectrum mirrored", w, at, _em(np.conj(x), fs, fc, fc - 0.5 * b, fc + 0.5 * b))
                    if w in RASTER:
                        h = 0.5 * RASTER[w]
                        x2, fs = L.cut(w, fc + h, 0.5 * (e0 + e1), max(sec, 1.2 * min(e1 - e0, 0.2)))
                        put("real, half a channel off", w, at, _em(x2, fs, fc, fc - 0.5 * b, fc + 0.5 * b), h)
            tc, tb = registry.synth(w).fc_hz, registry.synth(w).bw_hz
            if "band" in a.tests and len(boxes):
                rng, got = rng_of("band", a.look, w), 0
                for i in rng.permutation(len(boxes))[: 40 * a.n]:
                    if got >= a.n:
                        break
                    b0, b1, flo, fhi = boxes[i]
                    if fhi - flo < 0.05 * tb:
                        continue
                    fc = float(rng.uniform(flo + 0.5 * tb, fhi - 0.5 * tb)) if fhi - flo > tb else 0.5 * (flo + fhi)
                    if fc - half_span < L.lo or fc + half_span > L.hi or can_be(w, fc - 0.5 * tb, fc + 0.5 * tb):
                        continue
                    x, fs = L.cut(w, fc, 0.5 * (b0 + b1), sec)
                    put("real, from another band", named[i], f"{fc / 1e6:.4f} MHz {b0:.5f} s", _em(x, fs, tc, tc - 0.5 * tb, tc + 0.5 * tb))
                    got += 1
            if "empty" in a.tests:
                rng, got = rng_of("empty", a.look, w), 0
                obs = kept.get("observed") or [(0.0, L.T)]
                lo, hi = L.lo + half_span, L.hi - half_span
                for _ in range(60 * a.n):
                    if got >= a.n or hi <= lo:
                        break
                    fc, (o0, o1) = float(rng.uniform(lo, hi)), obs[int(rng.integers(len(obs)))]
                    tm = float(rng.uniform(o0, o1))
                    s0 = min(max(tm - 0.5 * sec, 0.0), max(L.T - sec, 0.0))
                    if len(boxes) and np.any((boxes[:, 0] < s0 + sec) & (boxes[:, 1] > s0) & (boxes[:, 2] < fc + 0.5 * tb) & (boxes[:, 3] > fc - 0.5 * tb)):
                        continue
                    x, fs = L.cut(w, fc, tm, sec)
                    put("real, no box (its own band)" if can_be(w, fc - 0.5 * tb, fc + 0.5 * tb) else "real, no box", "no detection", f"{fc / 1e6:.4f} MHz {tm:.5f} s",
                        _em(x, fs, tc, tc - 0.5 * tb, tc + 0.5 * tb))
                    got += 1
            _flush(out, w, batch)
            print(f"-- {a.look} {w}: {time.time() - t0:.1f} s", flush=True)


def _names(kept: dict, boxes: np.ndarray) -> list[str]:
    """What each box holds as far as the pool says: the waveform of the best verified event in it, else 'unlabelled'."""
    out = ["unlabelled"] * len(boxes)
    for it in kept["pool"]:
        if not (it["v"] and it["v"]["verified"] or it["d"] and it["d"]["ok"]):
            continue
        for e in (it["v"] or it["d"])["events"]:
            for i in np.flatnonzero((boxes[:, 0] < e.t1) & (boxes[:, 1] > e.t0) & (boxes[:, 2] < e.f_hi) & (boxes[:, 3] > e.f_lo)):
                out[i] = it["waveform"]
    return out


def borrowed(a) -> None:
    """Boxes of an always-on track (they take the track's level untested) where no carrier of the box itself reached that level, or none of the box is the
    waveform named: the level or the waveform is another carrier's. Read from lut_boxes.csv and lut_emitters.csv alone."""
    rank, n, ex = {"verified": 1, "confirmed": 2}, Counter(), Counter()
    for p in sorted(Path(a.runs).glob("*/*/lut_boxes.csv")):
        if not (p.parent / "lut_emitters.csv").exists():
            continue
        look = f"{p.parent.parent.name}/{p.parent.name}"
        with open(p.parent / "lut_emitters.csv", newline="") as f:
            ems = [(r["waveform"], r["level"], float(r["f_lo_hz"]), float(r["f_hi_hz"]), float(r["fc_hz"])) for r in csv.DictReader(f)]
        with open(p, newline="") as f:
            for b in csv.DictReader(f):
                lo, hi, lv = float(b["f_lo_hz"]), float(b["f_hi_hz"]), b["level"]
                if b["how"] != "always-on track" or lv not in rank or b["waveform"] == "p25_phase1" or (lo < KEEP_OUT[1] and hi > KEEP_OUT[0]):
                    continue
                at = [e for e in ems if min(hi, e[3]) - max(lo, e[2]) > 0.1 * (hi - lo)]
                k = ("own" if any(e[0] == b["waveform"] and rank[e[1]] >= rank[lv] for e in at) else "no carrier fills a tenth of the box" if not at else
                     "waveform of another carrier" if any(rank[e[1]] >= rank[lv] for e in at) else "level of another carrier" if any(e[0] == b["waveform"] for e in at) else
                     "waveform and level of another carrier")
                n[(lv, b["waveform"], k)] += 1
                if k != "own":
                    ex[(look, b["track"], b["label"], b["waveform"], k, "; ".join(sorted({f"{e[0]} {e[4] / 1e6:.2f} MHz {e[1]}" for e in at})))] += 1
    print("| level | waveform written | whose | boxes |\n|---|---|---|---|")
    for k, v in sorted(n.items()):
        print("| " + " | ".join(k) + f" | {v} |")
    print("\n| look | track | label | waveform written | whose | carriers in the box | boxes |\n|---|---|---|---|---|---|---|")
    for k, v in ex.most_common():
        print("| " + " | ".join(k) + f" | {v} |")


def images(a) -> None:
    """Bluetooth BR/EDR packets found twice at one instant, mirrored about the tuned centre: the weaker is the receiver's image (or, at the edge of a complex
    recording, one packet read from both ends of the band). Prints the BR/EDR boxes labelled where only the weaker lies: right waveform, wrong frequency."""
    look = looks_allowed()[a.look]
    with open(Path(a.pool) / "pool.pkl", "rb") as f:
        kept = pickle.load(f)
    ev = {(round(e.t0, 6), round(0.5 * (e.f_lo + e.f_hi), -4), e.group): e for it in kept["pool"] if it["waveform"] == "bluetooth_classic" and it["v"]
          for e in it["v"]["events"]}
    ev = sorted(ev.values(), key=lambda e: e.t0)
    cap = Look(look).cap
    db = lambda e: 10 * math.log10(float(np.mean(np.abs(np.asarray(cap.extract(e.fc, 1e6, 1.0, e.t0 + 4e-6, e.t0 + 70e-6)[0])) ** 2)) + 1e-20)  # noqa: E731
    pairs = [(x, y) for i, x in enumerate(ev) for y in ev[i + 1: i + 60] if y.t0 - x.t0 <= 30e-6 and x.group == y.group and abs(x.fc + y.fc - 2 * look.fc) < 0.4e6
             and abs(x.fc - y.fc) > 0.6e6]
    with open(Path(a.runs or a.pool) / "lut_boxes.csv", newline="") as f:
        boxes = [b for b in csv.DictReader(f) if b["waveform"] == "bluetooth_classic" and b["level"] in ("verified", "confirmed")]
    print(f"{a.look}: {len(ev)} packets, {len(pairs)} of them at two places mirrored about {look.fc / 1e6:g} MHz")
    for x, y in pairs:
        lo, hi = sorted((x, y), key=db)
        for b in boxes:
            t0, t1, f0, f1 = (float(b[c]) for c in ("t0_s", "t1_s", "f_lo_hz", "f_hi_hz"))
            if t0 < lo.t1 and t1 > lo.t0 and f0 < lo.fc + 5e5 and f1 > lo.fc - 5e5 and not f0 < hi.fc < f1:
                print(f"  box {b['track']}.{b['box']} {f0 / 1e6:.2f}-{f1 / 1e6:.2f} MHz at {t0:.5f} s, {b['label']}, {b['level']} ({b['evidence']}): copy of the packet at "
                      f"{hi.fc / 1e6:.2f} MHz, {db(hi) - db(lo):.1f} dB weaker, FSK polarity {'inverted' if lo.stats['pol'] != hi.stats['pol'] else 'the same'}")


def ledata(a) -> None:
    """Bluetooth LE advertising packets on 2402 MHz whose access address has the same bit wrong in each: what the LE data waveform makes of them."""
    from nacw.synth import modulators
    from nacw.synth.waveforms._base import place
    from nacw.synth.waveforms.bluetooth_le_data import packet_bits
    rng, fs = np.random.default_rng(1), 8e6
    for flip in (0, 1):
        for k in (2, 3):
            x = np.zeros(int(0.1 * fs), dtype=np.complex64)
            for i in range(k):
                bits = packet_bits(0x8E89BED6 ^ (flip << 12), 0x555555, 37, 2, 0, 0, 0, bytes(rng.integers(0, 256, 20).astype(np.uint8)), 1e6)
                place(x, modulators.cpm(bits.astype(float) * 2 - 1, 1e6, fs, 0.5, 0.5, 2), fs, 0.01 + 0.02 * i)
            y = with_noise(x, fs, 1.2e6, 25.0, rng)
            for w in ("bluetooth_le", "bluetooth_le_data"):
                r = judge(w, [_em(y, fs, 2402e6, 2401.4e6, 2402.6e6)])[0]
                print(f"{k} advertising packets, {flip} address bits wrong: {w} {r['level']}, log10 Pfa {r['log10_pfa']}, {r['bits']} integrity bits")


# ------------------------------------------------------------------------------------------------ what the trials say
def load(paths) -> list[dict]:
    rows = []
    for p in paths:
        with open(p, newline="") as f:
            rows += list(csv.DictReader(f))
    return list({Out.key(r): r for r in rows}.values())           # a trial made in two runs (the same seed) counts once


def summary(a) -> None:
    t = defaultdict(Counter)
    for r in load(a.csv):
        c = t[(r["test"], r["target"])]
        c["pieces"] += 1
        c["trials"] += int(r["attempted"] or 0)
        c["verified"] += r["level"] in ("verified", "confirmed")
        c["confirmed"] += r["level"] == "confirmed"
        c["alone"] += r["alone_ok"] == "1"
    print("| test | target | pieces | trials (the verifier ran) | verified or better | confirmed | demodulator alone passed | 95 % bound on the rate when 0 |\n|---|---|---|---|---|---|---|---|")
    for (test, w), c in sorted(t.items()):
        print(f"| {test} | {w} | {c['pieces']} | {c['trials']} | {c['verified']} | {c['confirmed']} | {c['alone']} | "
              + (f"{3 / c['trials']:.2g}" if c["trials"] and not c["verified"] else "") + " |")


def matrix(a) -> None:
    """Target x source: how often a source verified (colour) or confirmed (marked) as the target, over every synthetic trial of the files."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = [r for r in load(a.csv) if r["test"].startswith(("library", "other")) and r["attempted"] == "1"]
    src = list(WAVEFORMS) + list(OTHER)
    n, v, c = (np.zeros((len(WAVEFORMS), len(src))) for _ in range(3))
    declared = np.zeros_like(n, dtype=bool)
    for r in rows:
        i, j = WAVEFORMS.index(r["target"]), src.index(r["source"])
        n[i, j] += 1
        v[i, j] += r["level"] in ("verified", "confirmed")
        c[i, j] += r["level"] == "confirmed"
        declared[i, j] |= "declared" in r["test"]
    img = np.ones((*n.shape, 3))
    img[n > 0] = (0.90, 0.94, 0.98)
    img[declared] = (0.88, 0.88, 0.88)
    fr = np.divide(v, n, out=np.zeros_like(v), where=n > 0)
    for i, j in zip(*np.nonzero((v > 0) & ~declared)):
        img[i, j] = (0.95, 0.65 - 0.45 * fr[i, j], 0.35 - 0.3 * fr[i, j])
    fig, ax = plt.subplots(figsize=(19, 13))
    ax.imshow(img, aspect="auto", interpolation="nearest")
    for i, j in zip(*np.nonzero(n)):
        if v[i, j]:
            ax.text(j, i, f"{int(v[i, j])}/{int(n[i, j])}" + (f"\n{int(c[i, j])} conf." if c[i, j] else ""), ha="center", va="center", fontsize=6)
    for i in range(len(WAVEFORMS)):
        ax.text(i, i, "own", ha="center", va="center", fontsize=6, color="0.5")
    ax.set_xticks(range(len(src)), src, rotation=75, ha="right", fontsize=8)
    ax.set_yticks(range(len(WAVEFORMS)), WAVEFORMS, fontsize=8)
    ax.set_xticks(np.arange(-0.5, len(src)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(WAVEFORMS)), minor=True)
    ax.grid(which="minor", color="white", lw=0.8)
    ax.tick_params(which="minor", length=0)
    ax.axvline(len(WAVEFORMS) - 0.5, color="0.3", lw=1.5)
    ax.set_xlabel("signal shown (left: the library's test transmitters; right: sources no waveform of the library makes)")
    ax.set_ylabel("verifier and demodulator asked")
    und = (v > 0) & ~declared
    ax.set_title(f"False verifications: {int(v[~declared].sum())} (of them confirmed: {int(c[~declared].sum())}) of {int(n[~declared].sum()):,} trials, in "
                 f"{int(und.sum())} of {int(((n > 0) & ~declared).sum()):,} pairs. Blue: none. Orange to red: some to all. Grey: pairs declared to belong to both.", fontsize=11)
    fig.tight_layout()
    fig.savefig(a.png, dpi=110)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=("labels", "own", "library", "other", "pool", "real", "summary", "matrix", "looks", "borrowed", "images", "ledata"))
    ap.add_argument("csv", nargs="*")
    ap.add_argument("--runs")
    ap.add_argument("--out")
    ap.add_argument("--png")
    ap.add_argument("--look")
    ap.add_argument("--pool")
    ap.add_argument("--target", nargs="*", default=None)
    ap.add_argument("--source", nargs="*", default=None)
    ap.add_argument("--snr", type=float, nargs="*", default=[0.0, 10.0, 30.0])
    ap.add_argument("--trials", type=int, default=1)
    ap.add_argument("--alone", action="store_true", help="run the demodulator without the verifier as well")
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--parts", type=int, default=1)
    ap.add_argument("--tests", nargs="*", default=["own", "band", "empty"])
    ap.add_argument("--n", type=int, default=12, help="pieces per look and target of the other-band and empty tests")
    ap.add_argument("--n-own", type=int, default=12)
    a = ap.parse_args(argv)
    if a.command == "looks":
        print("\n".join(looks_allowed()))
    elif a.command in ("own", "library", "other"):
        synthetic(a)
    else:
        {"labels": labels, "pool": pool, "real": real, "summary": summary, "matrix": matrix, "borrowed": borrowed, "images": images, "ledata": ledata}[a.command](a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
