"""Degenerate inputs: does a check of any waveform hold for a trivial reason?

A CRC that starts from zero holds on an all-zero word, a linear code has the all-zero word among its code words, parity holds on constants, a repeated word
passes a test of repetition, an alternating sync word correlates with a tone keyed at the symbol rate. The negative sets (tests/test_negative_sets.py,
tests/test_box_negative.py) show the stages noise, neighbours and random sources; here every waveform is shown signals without any information:

  GENERIC   at the waveform's own rate(s), deviation and width: a carrier on and off centre, a carrier with 60 Hz hum, two tones at the deviation, the
            frequency keyed by a square wave at the symbol rate and at half of it, constant-envelope frames of one repeated byte, silence with a step;
  KEYED     the waveform's own test transmitter with every bit it sends replaced by a constant or a short repeating pattern (its modulator, its frame
            lengths, its bursts);
  BEHIND    the same with the waveform's own sync word left in place: the case where only the check stands between the sync word and "confirmed".

GENERIC and KEYED: neither verified nor confirmed. BEHIND: the sync word is the waveform's own, so its verifier may rightly verify; nothing may confirm.
ALLOWED names the pairs where the signal is what the waveform is, with the reason. DEFECTS names what the audit of 2026-12-27 found and did not fix: those
cases are expected failures (strict: a fix must take its line out).

  REPEATED  one good frame sent again and again, for the waveforms whose single check is too short to confirm: copies are no further checks.
  COPIES    the same where one frame confirms by itself: the figure must not rise with the copies.
  CONSTANT  frames of zeros or of ones with a right check behind them: nothing may confirm.
  BARE      the checks themselves on five words without information (which of them hold), before any refusal.

NACW_DEGENERATE_LOG=<file> appends one JSON line per signal (level, bound, bits); no content of any kind.

    python -m pytest tests/test_degenerate_words.py [-k ais] [-m "slow or not slow"]
"""
from __future__ import annotations

import importlib
import json
import os
import zlib

import numpy as np
import pytest

from nacw.core import registry, stage_engine
from nacw.core.types import Level
from nacw.pipeline.confidence import ladder
from nacw.synth.waveforms._base import Case, add_noise, emission

from tests._stages import WAVEFORMS, target_rate

SNR_DB = 30.0
MAX_SAMPLES = 2_000_000

# waveform: (symbol rates, deviation in Hz). Where the format is no FSK: the rate at which its envelope or phase is keyed (OFDM: symbols a second), and a
# quarter of its width.
KEYING = {
    "acars_vhf": ((2400.0,), 1200.0), "air_band_voice": ((2400.0,), 1200.0), "ais": ((9600.0,), 2400.0), "aprs_ax25_1200": ((1200.0,), 3000.0),
    "atsc3_tv": ((2000.0, 6.912e6 / 9), 1.4e6), "atsc_tv": ((10.762238e6 / 4, 10.762238e6 / 832), 1.3e6), "ble_beacons_trackers": ((1e6,), 250e3),
    "bluetooth_classic": ((1e6,), 160e3), "bluetooth_le": ((1e6,), 250e3), "bluetooth_le_data": ((1e6, 2e6), 250e3), "dect": ((1.152e6,), 288e3),
    "dme": ((1 / 12e-6, 1 / 36e-6), 100e3), "dmr": ((4800.0,), 1944.0), "dstar": ((4800.0,), 1200.0), "eas_same_afsk": ((520.83,), 2000.0),
    "flex": ((1600.0, 3200.0), 4800.0), "fm_broadcast": ((1187.5, 19e3), 60e3), "hd_radio_fm": ((344.53,), 100e3), "ieee802154_oqpsk": ((2e6, 62.5e3), 500e3),
    "ism900_fhss_beacon_a": ((9595.87,), 20e3), "itron_ert": ((32768.0,), 25e3), "landis_gyr_gridstream_900": ((9600.0, 19200.0, 38400.0), 9600.0),
    "lmr_analog_nbfm": ((1200.0, 134.4), 2500.0), "lora_us915": ((976.56,), 31e3), "lte_downlink": ((14e3, 200.0), 1.1e6), "lte_m": ((14e3, 200.0), 1.1e6),
    "lte_ul": ((14e3, 2000.0), 450e3), "mdc1200": ((1200.0,), 3000.0), "mode_s_adsb_1090": ((1e6, 2e6), 500e3), "nbiot": ((14e3, 200.0), 45e3),
    "noaa_weather_radio": ((520.83, 1050.0), 4000.0), "nr_fr1_dl": ((28e3, 14e3), 2e6), "nr_ul": ((14e3, 28e3), 450e3), "nxdn": ((2400.0, 4800.0), 1050.0),
    "p25_phase1": ((4800.0,), 1800.0), "p25_phase1_lsm": ((4800.0,), 1800.0), "p25_phase2_tdma_outbound": ((6000.0,), 2250.0), "pocsag": ((512.0, 1200.0, 2400.0), 4500.0),
    "ssr_interrogation_1030": ((4e6, 1.25e6), 1.5e6), "ssr_mode_ac_reply_1090": ((1 / 1.45e-6, 2 / 1.45e-6), 700e3), "uat_978": ((1.041667e6,), 312.5e3),
    "uat_978_ground_uplink": ((1.041667e6,), 312.5e3), "uhf_rfid_gen2_reader_900": ((40e3, 80e3, 160e3), 100e3), "vdl2_136975": ((10500.0,), 2600.0),
    "wifi_80211b_dsss": ((1e6, 11e6), 5e6), "wisun_sun_fsk_900": ((50e3, 150e3), 25e3), "ysf_c4fm": ((4800.0,), 2700.0), "zwave_908": ((19200.0, 40e3, 100e3), 20e3),
    **{w: ((250e3, 1.25e6), 5e6) for w in ("wifi_awdl_apple", "wifi_direct_nan", "wifi_eht_80211be", "wifi_he_80211ax", "wifi_ht_80211n", "wifi_ofdm_80211ag",
                                           "wifi_vht_80211ac")},
}
GENERIC = ("carrier", "carrier off centre", "carrier with 60 Hz hum", "two tones", "square wave at the symbol rate", "square wave at half the symbol rate",
           "frames of one byte", "silence with a step")
FRAME_BYTES = (0x0F, 0x7E, 0xA5, 0x00)
# (waveform, signal): why it may verify. Nothing here may confirm.
ALLOWED = {
    ("noaa_weather_radio", "square wave at the symbol rate"): "1050 Hz is a weather station's own warning tone, and any continuous FM on its channel verifies at the floor of 10^-5 "
                                                              "(tests/test_negative_sets.py HARD_LIMITS)",
}
# (waveform, signal): what was found on 2026-12-27 and left, see docs/dev/reports/2026-12-27_burst_degenerate_words.md
DEFECTS = {
    ("atsc3_tv", "frames of one byte"): "OFDM body: the spread of the prefix products is that of independent samples; a keyed periodic signal has fewer (1 of 100 random ones, and this one)",
    ("hd_radio_fm", "keyed 0x0F repeated"): "HD Radio's own OFDM with another word on its reference subcarriers: the 22 of them count as 22 (stage2_verify/waveforms/hd_radio_fm.py says so)",
}
MARGINAL = {("atsc3_tv", "frames of one byte")}      # near the line: another engine's rounding may take it below


# ------------------------------------------------------------------------------------------------------------------- the judge
def results(wid: str, case: Case) -> tuple:
    """(level, verifier's result, demodulator's result): the verifier, the demodulator on its own (the full search) and, where the verifier verified, from its
    hand-over; the higher level counts. A stage that raises fails the test, one that could not run is no evidence."""
    with stage_engine.stage_scope(), stage_engine.strict():
        v = registry.verifier(wid).verify(emission(case))
        assert not stage_engine.is_error(v), f"{wid} crashed: {v.evidence}"
        best = None
        for hand in [None] + ([v] if v.verified else []):
            d = registry.demodulator(wid).demod(emission(case), hand)
            assert not stage_engine.is_error(d), f"{wid} demodulator crashed: {d.evidence}"
            lv = ladder(0.5, v, d)[0]
            if best is None or lv > best[0]:
                best = (lv, v, d)
    return best


def judge(wid: str, signal: str, what: str, case: Case, below: Level) -> None:
    lv, v, d = results(wid, case)
    path = os.environ.get("NACW_DEGENERATE_LOG")
    if path:
        with open(path, "a") as f:
            f.write(json.dumps({"waveform": wid, "signal": signal, "case": what, "attempted": bool(v.attempted), "level": lv.name.lower(), "log10_pfa": v.log10_pfa,
                                "ok": bool(d.ok), "bits": round(float(d.integrity_bits or 0), 1), "seconds": round(len(case.iq) / case.fs, 4)}) + "\n")
    if (wid, signal) in ALLOWED:
        below = Level.CONFIRMED
    assert lv < below, (f"{wid} {lv.name.lower()} on {what}: log10 Pfa {v.log10_pfa}, demodulator {'passed' if d.ok else 'did not pass'} with {d.integrity_bits:.1f} bits; "
                        f"{(v.evidence or '')[:300]} || {(d.evidence or '')[:300]}")


# seconds a case on the NumPy engine: the quick set shows these the signals of QUICK, `-m slow` the rest
SLOW = ("atsc3_tv", "atsc_tv", "ble_beacons_trackers", "bluetooth_classic", "bluetooth_le", "bluetooth_le_data", "hd_radio_fm", "ism900_fhss_beacon_a", "lora_us915", "lte_downlink", "lte_m",
        "mode_s_adsb_1090", "nbiot", "nr_fr1_dl", "ssr_interrogation_1030", "galileo_e1_os", "glonass_l1of", "gps_l1_ca")
SATELLITES = ("galileo_e1_os", "glonass_l1of", "gps_l1_ca")      # up to a minute a signal: only the copies of one frame in the quick set
QUICK = ("carrier", "square wave at half the symbol rate", "keyed zeros", "behind the sync word: zeros", "one frame repeated")


def params(signals, waveforms=WAVEFORMS) -> list:
    out = []
    for w in WAVEFORMS:
        for s in signals if w in waveforms else ():
            marks = [pytest.mark.xfail(strict=(w, s) not in MARGINAL, reason=DEFECTS[(w, s)])] if (w, s) in DEFECTS else []
            if w in SLOW and s not in QUICK or w in SATELLITES and s != "one frame repeated":
                marks.append(pytest.mark.slow)
            out.append(pytest.param(w, s, id=f"{w}-{s}", marks=marks))
    return out


# ------------------------------------------------------------------------------------------------------------------- generic signals
def piece(wid: str) -> tuple[float, int]:
    """(rate, samples): the transmitter's own length, but no more than MAX_SAMPLES unless the verifier needs more."""
    sy = registry.synth(wid)
    fs = target_rate(wid, sy.fs)
    need = 1.3 * max(o.min_duration_s for o in (registry.verifier(wid), registry.demodulator(wid)))
    return fs, int(fs * max(need, 0.02, min(sy.duration_s, MAX_SAMPLES / fs)))


def fm(f: np.ndarray, fs: float) -> np.ndarray:
    return np.exp(2j * np.pi * np.cumsum(f) / fs).astype(np.complex64)


def generic(wid: str, signal: str) -> list[tuple[str, np.ndarray, float]]:
    """[(what, samples, rate)] without noise."""
    fs, n = piece(wid)
    rates, dev = KEYING[wid]
    bw = min(registry.synth(wid).bw_hz, 0.8 * fs)
    t = np.arange(n) / fs
    if signal == "carrier":
        return [("a carrier", np.ones(n, np.complex64), fs)]
    if signal == "carrier off centre":
        return [(f"a carrier {f * bw / 1e3:.4g} kHz off", np.exp(2j * np.pi * f * bw * t).astype(np.complex64), fs) for f in (0.07, -0.3)]
    if signal == "carrier with 60 Hz hum":
        return [(f"a carrier with hum, depth {m}", (1 + m * np.cos(2 * np.pi * 60 * t)).astype(np.complex64), fs) for m in (0.1, 0.5)]
    if signal == "two tones":
        return [("two tones", (0.5 * np.exp(2j * np.pi * dev * t) + 0.5 * np.exp(-2j * np.pi * dev * t + 1j)).astype(np.complex64), fs)]
    if signal.startswith("square wave"):
        k = 2.0 if signal.endswith("at the symbol rate") else 1.0
        return [(f"a square wave of {k * r / 2:.6g} Hz", fm(dev * (1.0 - 2.0 * (np.floor(t * k * r).astype(np.int64) % 2)), fs), fs) for r in rates if k * r < 0.9 * fs]
    if signal == "frames of one byte":
        out = []
        for r in rates:
            for b in FRAME_BYTES:
                bits = np.array([(b >> (7 - i)) & 1 for i in range(8)])
                m = int(min(max(256 / r, 200e-6), 0.4 * n / fs) * fs)                                   # a frame of 256 bits, then as long a pause
                x = fm(dev * (2.0 * bits[np.floor(np.arange(m) / fs * r).astype(np.int64) % 8] - 1), fs)
                y = np.zeros(n, np.complex64)
                for i in range(m // 3, n - m, 2 * m):
                    y[i: i + m] = x
                out.append((f"frames of 0x{b:02X} at {r:.6g} bit/s", y, fs))
        return out
    if signal == "silence with a step":
        return [("silence, then a carrier (no noise)", (np.arange(n) >= n // 4).astype(np.complex64), fs)]
    raise ValueError(signal)


@pytest.mark.parametrize("wid,signal", params(GENERIC))
def test_generic(wid, signal):
    sy = registry.synth(wid)
    for what, x, fs in generic(wid, signal):
        rng = np.random.default_rng(zlib.crc32(f"{wid}|{what}".encode()))
        if signal != "silence with a step":
            x = add_noise(x, fs, min(sy.bw_hz, fs), SNR_DB, rng)
        judge(wid, signal, what, Case(x, fs, sy.fc_hz, sy.bw_hz, {}, SNR_DB), Level.VERIFIED)


# ------------------------------------------------------------------------------------------------------------------- the waveform's own transmitter, degenerate bits
PATTERNS = {"zeros": (0,), "ones": (1,), "alternating": (0, 1), "0x0F repeated": (0, 0, 0, 0, 1, 1, 1, 1)}
# behind the sync word also words that are constant but for one bit in 41: a decoder corrects them to the constant code word
BEHIND_PATTERNS = {**PATTERNS, "nearly zeros": (0,) * 20 + (1,) + (0,) * 20, "nearly ones": (1,) * 20 + (0,) + (1,) * 20}


class Bits:
    """The pattern as whatever a transmitter's function returns or takes. Every method gives n symbols (bits, octets, levels) of the pattern from its beginning."""

    def __init__(self, pattern: tuple):
        self.p = np.array(pattern, dtype=np.uint8)

    def bits(self, n: int) -> np.ndarray:
        return np.resize(self.p, int(n)).astype(np.uint8)

    def octets(self, n: int) -> bytes:
        return np.packbits(self.bits(8 * int(n))).tobytes()

    def after(self, x, keep: int):
        """x (list, string or array of bits) with everything from place `keep` on replaced."""
        if getattr(x, "ndim", 1) > 1:
            return self.after(x.reshape(-1), keep).reshape(x.shape)
        keep = min(int(keep), len(x))
        y = self.bits(len(x) - keep)
        if isinstance(x, str):
            return x[:keep] + "".join(map(str, y))
        if isinstance(x, (bytes, bytearray)):
            return bytes(x[:keep]) + self.octets(len(x) - keep)
        if isinstance(x, list):
            return x[:keep] + [int(v) for v in y]
        return np.concatenate([x[:keep], y.astype(x.dtype)])

    def levels(self, n: int, table=(1.0, 3.0, -1.0, -3.0)) -> np.ndarray:
        """Four levels from bit pairs."""
        b = self.bits(2 * int(n)).astype(int)
        return np.array(table)[2 * b[::2] + b[1::2]]


def _result(keep: int):
    """The line bits a function returns, replaced after the first `keep`."""
    return lambda real, b: lambda *a, **k: b.after(real(*a, **k), keep)


def _first(keep: int):
    """The same for the first argument of a modulator."""
    return lambda real, b: lambda x, *a, **k: real(b.after(x, keep), *a, **k)


def _const(real, b):
    """Every bit a coder returns."""
    return lambda *a, **k: b.after(real(*a, **k), 0)


def _levels(real, b):
    return lambda sym, *a, **k: real(b.levels(len(sym)), *a, **k)


def _behind_sync(period: int, keep: int):
    return lambda real, b: lambda sym, *a, **k: real(np.where(np.arange(len(sym)) % period < keep, sym, b.levels(len(sym))), *a, **k)


def _burst_dmr(real, b):
    """A DMR burst whose sync (bits 108 to 155) stays."""
    def f(*a, **k):
        x = np.asarray(real(*a, **k)).copy()
        y = b.bits(len(x))
        y[108:156] = x[108:156]
        return y
    return f


def _dstar(real, b):
    def f(bits, *a, **k):
        from nacw.synth.waveforms.dstar import DATA_SYNC
        head = list(bits[:4]) == [1, 0, 1, 0] and list(bits[64:79]) == [1, 1, 1, 0, 1, 1, 0, 0, 1, 0, 1, 0, 0, 0, 0]
        x, y = list(bits), [int(v) for v in b.bits(len(bits))]
        if head:
            y[:79] = x[:79]
        for i in range(739 if head else 0, len(x) - 95, 96):
            if x[i + 72: i + 96] == DATA_SYNC:
                y[i + 72: i + 96] = DATA_SYNC
        return real(y, *a, **k)
    return f


def _pocsag(real, b):
    """Preamble and the sync word of every batch stay."""
    def f(*a, **k):
        bits, rics = real(*a, **k)
        i = np.arange(len(bits)) - 576
        return np.where((i < 0) | (i % 544 < 32), bits, b.bits(len(bits))).astype(np.uint8), rics
    return f


def _p25p2(real, b):
    """The sync word S-ISCH stays, where two of every four timeslots begin; the I-ISCH words, a check of their own, are the pattern too."""
    def f(bits, *a, **k):
        from nacw.synth.waveforms.p25_phase2_tdma_outbound import S_ISCH, n2b
        x, y = np.asarray(bits), b.bits(len(bits))
        for i in range(0, len(x) - 39, 360):
            if list(x[i: i + 40]) == n2b(S_ISCH, 40):
                y[i: i + 40] = x[i: i + 40]
        return real(y, *a, **k)
    return f


def _zwave(real, b):
    """Preamble, start of frame and the length octet stay (without its length a packet is no frame)."""
    return lambda mode, octets, *a, **k: real(mode, [o if i == 7 else v for i, (o, v) in enumerate(zip(octets, b.octets(len(octets))))], *a, **k)


def _chars(real, b):
    """Gridstream: the frame up to its length octet, then characters of the pattern."""
    def f(kind, start, rng, preamble):
        t = real(kind, start, rng, preamble)
        i = t.index("0" + format(0x2A, "08b")[::-1] + "1", preamble + 18) + 50
        n = (len(t) - i) // 10
        return t[:i] + "".join("0" + format(v, "08b")[::-1] + "1" for v in b.octets(n))
    return f


def _acars(real, b):
    """'+' '*' SYN SYN SOH, then the pattern."""
    return lambda *a, **k: (lambda x: x[:5] + list(b.octets(len(x) - 5)))(real(*a, **k))


def _flex(real, b):
    """Sync 1 stays (its 112 symbols); the frame information word and the data are the pattern."""
    def f(fs, segments, *a, **k):
        lv = lambda n: 3.0 - 6.0 * b.bits(n)  # noqa: E731
        (tail, r0), (head, r1), (data, r2) = segments
        return real(fs, [(tail, r0), (np.concatenate([head[:112], lv(len(head) - 112)]), r1), (lv(len(data)), r2)], *a, **k)
    return f


def _zigbee(real, b):
    """Preamble, start of frame and length stay."""
    return lambda psdu: np.concatenate([real(psdu)[:12], real(b.octets(len(psdu)))[12:]])


def _psdu(real, b):
    """A Wi-Fi PPDU whose octets, frame check included, are the pattern (its preamble and SIGNAL fields stay)."""
    return lambda psdu, *a, **k: real(b.octets(len(psdu)), *a, **k)


def _packets(real, b):
    """ATSC: code words of the pattern (the data before the randomiser are its complement in the randomiser's sequence)."""
    def f(rng, n, *a, **k):
        from nacw.synth.waveforms.atsc_tv import randomizer_bytes
        r = randomizer_bytes().reshape(312, 187)
        w = np.frombuffer(b.octets(187), dtype=np.uint8)
        return [b"\x47" + (r[i % 312] ^ w).tobytes() for i in range(n)]
    return f


def _qam(real, b):
    return lambda bits, *a, **k: real(b.bits(np.asarray(bits).size).reshape(np.shape(bits)), *a, **k)


def _whitened(name: str, keep: int):
    """BLE: preamble and access address stay; what follows is the pattern BEFORE the whitening (the word the receiver's check sees)."""
    def wrap(real, b):
        def f(*a, **k):
            x = np.asarray(real(*a, **k))
            ch = {"bluetooth_le": lambda: a[1], "ble_beacons_trackers": lambda: a[1], "bluetooth_le_data": lambda: a[2]}[name]()
            n = keep if name != "bluetooth_le_data" or a[8] < 1.5e6 else keep + 8
            w = importlib.import_module("nacw.synth.waveforms.bluetooth_le_data")._whiten([int(v) for v in b.bits(len(x) - n)], ch)
            return np.concatenate([x[:n], np.array(w, dtype=np.uint8)])
        return f
    return wrap


def _sunfsk_coded(real, b):
    """Preamble, sync word and PHY header stay; the PSDU with its frame check is the pattern before the whitening."""
    def f(mpdu, fcs16, whiten, preamble=8, sfd=0x904E):
        x = real(mpdu, fcs16, whiten, preamble, sfd)
        n = 8 * preamble + 32
        y = b.bits(len(x) - n)
        from nacw.synth.waveforms.wisun_sun_fsk_900 import pn9_bits
        return x[:n] + [int(v) ^ (p if whiten else 0) for v, p in zip(y, pn9_bits(len(y)))]
    return f


def _vdl2_coded(real, b):
    """The header stays; the octets of data and checks are the pattern before the scrambler."""
    def f(frames):
        x = real(frames)
        reg, s = [int(c) for c in f"{0x6959:015b}"], []
        for _ in x:
            v = reg[14] ^ reg[0]
            reg = [v] + reg[:14]
            s.append(v)
        return x[:25] + [int(v) ^ w for v, w in zip(b.bits(len(x) - 25), s[25:])]
    return f


def _crc16_words(real, b):
    """Gen2: the command code stays, the rest of the command and its check are the pattern."""
    return lambda x: b.after(real(x), 8 if x.startswith("11") else 4)


def _speech(real, b):
    """No voice: silence, a steady deflection, a 1 kHz square wave, a 150 Hz square wave."""
    def f(rng, fs, dur):
        n = int(dur * fs)
        hz = {1: 0.0, 2: 1000.0, 8: 150.0}[len(b.p)]
        t = np.arange(n) / fs
        return np.full(n, float(b.p[0])) if hz == 0 else 1.0 - 2.0 * (np.floor(2 * hz * t) % 2)
    return f


def _barker(real, b):
    """The spreading code alone, keyed by the pattern, without any scrambler."""
    def f(psdu, rate, preamble):
        from nacw.synth.waveforms.wifi_80211b_dsss import BARKER
        n = len(real(psdu, rate, preamble)) // 11
        return (np.where(b.bits(n)[:, None] == 1, -1.0, 1.0) * BARKER[None, :]).reshape(-1).astype(complex)
    return f


def _lora_repeat(real, b):
    """One chirp again and again, with the shift the pattern gives."""
    def f(payload, sf, cr, sync_word, n_pre, os_, ldro=False):
        from nacw.synth.waveforms.lora_us915 import chirp
        n, w = len(real(payload, sf, cr, sync_word, n_pre, os_, ldro)) // ((1 << sf) * os_), b.bits(4096)
        v = [int("".join(map(str, w[sf * i: sf * i + sf])), 2) for i in range(8)]
        return np.concatenate([chirp(sf, v[i % 8], os_) for i in range(n)]).astype(np.complex64)
    return f


def _grid_const(real, b):
    """LTE: every resource element of every frame the same QPSK point (or the pattern's)."""
    def f(*a, **k):
        G = real(*a, **k)
        s = (1 - 2.0 * b.bits(2 * G.shape[-1])).reshape(-1, 2)
        return np.broadcast_to((s[:, 0] + 1j * s[:, 1]) / np.sqrt(2), G.shape).copy()
    return f


def _nr_grid(real, b):
    def f(cfg, X, *a, **k):
        s = (1 - 2.0 * b.bits(2 * X.shape[1])).reshape(-1, 2)
        return real(cfg, np.broadcast_to((s[:, 0] + 1j * s[:, 1]) / np.sqrt(2), X.shape).copy(), *a, **k)
    return f


def _symbol_const(real, b):
    """LTE / NR uplink: every symbol, reference symbols included, one point on every subcarrier of the allocation."""
    def f(x, cp):
        s, k, y = (1 - 2.0 * b.bits(2 * len(x))).reshape(-1, 2), np.flatnonzero(np.abs(x) > 0), np.zeros(len(x), complex)
        if len(k):
            y[k[0]: k[-1] + 1] = ((s[:, 0] + 1j * s[:, 1]) / np.sqrt(2))[k[0]: k[-1] + 1]
        return real(y, cp)
    return f


def _pulses(real, b):
    """Mode A / C: code pulses by the pattern (no pulse; all twelve)."""
    names = ("C1", "A1", "C2", "A2", "C4", "A4", "B1", "D1", "B2", "D2", "B4", "D4")
    return lambda rng: {n for n, v in zip(names, b.bits(12)) if v}


def _levels8(real, b):
    """ATSC: the eight-level symbols, syncs included."""
    return lambda lev, *a, **k: real((14.0 * b.bits(len(lev)) - 7.0).astype(np.float32), *a, **k)


SYNTHS, TX = "nacw.synth.waveforms.", "nacw.core.wifi.tx"
# waveform: [(module, function, how it is replaced), ...]: the whole of what is sent
KEYED = {
    "acars_vhf": [("", "audio", _first(0))], "air_band_voice": [("", "speech_like", _speech)], "ais": [("", "burst_bits", _const)], "aprs_ax25_1200": [("", "line_bits", _const)],
    "atsc_tv": [("", "modulate", _levels8)], "ble_beacons_trackers": [("", "adv_packet_bits", _const)], "bluetooth_classic": [("", "gfsk", _first(0))],
    "bluetooth_le": [("", "ble_adv_bits_air", _const)], "bluetooth_le_data": [("", "packet_bits", _const)], "dect": [("", "dect_p32_bits", _const)], "dmr": [("", "fsk4_rrc", _levels)],
    "dstar": [("", "gmsk", _first(0))], "eas_same_afsk": [("", "burst_bytes", _const)], "flex": [("", "flex_waveform", lambda real, b: lambda fs, seg, *a, **k: real(fs, [(3.0 - 6.0 * b.bits(len(v)), r) for v, r in seg], *a, **k))],
    "hd_radio_fm": [("", "scd_column", _const), ("", "conv_2_5", _const)], "ieee802154_oqpsk": [("", "zigbee_ppdu_symbols", lambda real, b: lambda psdu: real(b.octets(len(psdu) + 6))[12:])],
    "ism900_fhss_beacon_a": [("", "fsk", _first(0))], "itron_ert": [("", "ert_manchester_chips", _first(0))], "landis_gyr_gridstream_900": [("", "frame_text", _const)],
    "lmr_analog_nbfm": [("", "speech_like", _speech)], "lora_us915": [("", "lora_frame", _lora_repeat)], "lte_downlink": [("", "lte_dl_frame_grid", _grid_const)],
    "lte_m": [("lte_downlink", "lte_dl_frame_grid", _grid_const)], "lte_ul": [("", "sc_fdma_symbol", _symbol_const)], "mdc1200": [("", "burst_audio", _first(0))],
    "noaa_weather_radio": [("", "speech_like", _speech)], "nr_fr1_dl": [("", "ofdm", _nr_grid)], "nr_ul": [("", "ofdm_symbol", _symbol_const)], "nxdn": [("", "fsk4", _levels)],
    "p25_phase1": [("", "c4fm", _levels)], "p25_phase1_lsm": [("", "cqpsk", _levels)], "p25_phase2_tdma_outbound": [("", "dqpsk", _first(0))],
    "pocsag": [("", "pocsag_stream", lambda real, b: lambda *a, **k: (lambda r: (b.after(r[0], 0), r[1]))(real(*a, **k)))], "uat_978": [("", "uat_modulate", _first(0))],
    "uat_978_ground_uplink": [("", "frame", _const)], "vdl2_136975": [("", "burst_bits", _const), ("", "WORD", lambda real, b: ["".join(map(str, b.bits(48)[3 * i: 3 * i + 3])) for i in range(16)])],
    "wifi_80211b_dsss": [("", "ppdu_chips", _barker)], "wisun_sun_fsk_900": [("", "frame_bits", _const)], "ysf_c4fm": [("", "c4fm", _levels)],
    "zwave_908": [("", "tones", lambda real, b: lambda *a, **k: 1.0 - 2.0 * b.bits(len(real(*a, **k))))],
}
# formats whose signal holds no word of its own outside the frames (BEHIND shows them), and why
NOT_KEYED = {
    "atsc3_tv": "the bootstrap is the signal", "dme": "pulse pairs carry no bits", "fm_broadcast": "the pilot is the signal; its data are in BEHIND", "mode_s_adsb_1090": "the preamble belongs to the pulse modulator",
    "nbiot": "the synchronisation signals are the signal", "ssr_interrogation_1030": "the pulses belong to the format", "ssr_mode_ac_reply_1090": "the framing pulses belong to the format",
    "uhf_rfid_gen2_reader_900": "the delimiter belongs to the pulse-interval coder",
    **{w: "the training fields are the signal" for w in ("wifi_awdl_apple", "wifi_direct_nan", "wifi_eht_80211be", "wifi_he_80211ax", "wifi_ht_80211n", "wifi_ofdm_80211ag", "wifi_vht_80211ac")},
}
# the sync word, preamble or training stays; what the check covers is the pattern: on the line, and (second entry of a waveform) before the scrambler
BEHIND = {
    "acars_vhf": [[("", "block", _acars)]], "ais": [[("", "burst_bits", _result(32))]], "aprs_ax25_1200": [[("", "line_bits", _result(64))]],
    "atsc3_tv": [[("", "block_cells", _first(0))]], "atsc_tv": [[("", "ts_stream", _packets), ("", "rs_parity", lambda real, b: lambda m: np.resize(np.frombuffer(b.octets(20), np.uint8), (len(m), 20)))]],
    "ble_beacons_trackers": [[("", "adv_packet_bits", _result(40))], [("", "adv_packet_bits", _whitened("ble_beacons_trackers", 40))]],
    "bluetooth_classic": [[("", "gfsk", _first(72))]], "bluetooth_le": [[("", "ble_adv_bits_air", _result(40))], [("", "ble_adv_bits_air", _whitened("bluetooth_le", 40))]],
    "bluetooth_le_data": [[("", "packet_bits", _result(48))], [("", "packet_bits", _whitened("bluetooth_le_data", 40))]], "dect": [[("", "dect_p32_bits", _result(32))]],
    "dmr": [[("", "data_burst_bits", _burst_dmr), ("", "voice_burst_bits", _burst_dmr), ("", "cach_bits", _const)]],
    "dstar": [[("", "gmsk", _dstar)], [("", "header_octets", lambda real, b: lambda *a: b.octets(41))]],
    "eas_same_afsk": [[("", "burst_bytes", _result(20))]], "flex": [[("", "flex_waveform", _flex)]], "fm_broadcast": [[("", "rds_groups", _const)]],
    "hd_radio_fm": [[("", "conv_2_5", _const)], [("", "sis_pdu", _const)]], "ieee802154_oqpsk": [[("", "zigbee_ppdu_symbols", _zigbee)]], "ism900_fhss_beacon_a": [[("", "fsk", _first(63))]],
    "itron_ert": [[("", "ert_manchester_chips", _first(21))], [("", "ert_manchester_chips", _first(24))]], "landis_gyr_gridstream_900": [[("", "frame_text", _chars)]],
    "lora_us915": [[("", "lora_symbols", lambda real, b: lambda *a, **k: [int(v) for v in b.bits(len(real(*a, **k)))])], [("", "tx_hamming", _const)]],
    "lte_downlink": [[("", "bch_encode", _const)]], "lte_m": [[("lte_downlink", "bch_encode", _const)]], "lte_ul": [[("", "qam", _qam)]], "mdc1200": [[("", "enc_str", lambda real, b: lambda *a: list(b.octets(14)))]],
    "mode_s_adsb_1090": [[("", "modes_random_message", _const)], [("", "modes_random_message", _result(5))]], "nbiot": [[("", "rm_conv_tx", _const)]], "nr_fr1_dl": [[("", "encode_pbch", _const)]],
    "nr_ul": [[("", "qam", _qam)]], "nxdn": [[("", "frame_bits", _result(20))], [("", "code_channel", _const)]],
    "p25_phase1": [[("", "p25_du_symbols", lambda real, b: lambda *a, **k: (lambda x: np.concatenate([x[:24], b.levels(len(x) - 24)]))(real(*a, **k)))]],
    "p25_phase2_tdma_outbound": [[("", "dqpsk", _p25p2)], [("", "mac_burst", _const), ("", "voice_burst", _const), ("", "i_isch", _const)]], "pocsag": [[("", "pocsag_stream", _pocsag)]],
    "ssr_interrogation_1030": [[("", "uplink", _const)], [("", "uplink", _result(5))]], "ssr_mode_ac_reply_1090": [[("", "identity", _pulses), ("", "altitude", _pulses)]], "uat_978": [[("", "uat_modulate", _first(36))]],
    "uat_978_ground_uplink": [[("", "frame", _result(36))]], "uhf_rfid_gen2_reader_900": [[("", "with_crc16", _crc16_words), ("", "with_crc5", _crc16_words)]],
    "vdl2_136975": [[("", "burst_bits", _result(25))], [("", "burst_bits", _vdl2_coded)]], "wifi_80211b_dsss": [[("", "with_fcs", _const)], [("", "plcp_header", lambda real, b: lambda *a: ([int(v) for v in b.bits(48)],) + real(*a)[1:])]],
    "wisun_sun_fsk_900": [[("", "frame_bits", _sunfsk_coded)]], "ysf_c4fm": [[("", "c4fm", _behind_sync(480, 20))]], "zwave_908": [[("", "tones", _zwave)]],
    "wifi_awdl_apple": [[(TX, "nonht_ppdu", _psdu)]], "wifi_direct_nan": [[(TX, "nonht_ppdu", _psdu)]], "wifi_ofdm_80211ag": [[(TX, "nonht_ppdu", _psdu)]],
    "wifi_ht_80211n": [[("nacw.core.wifi.sig", "htsig_pack", _const)]], "wifi_vht_80211ac": [[("nacw.core.wifi.sig", "vhtsiga_pack", _const)]], "wifi_he_80211ax": [[(TX, "he_siga_bits", _const)]],
    "wifi_eht_80211be": [[(TX, "usig_bits", _const)]],
}
BEHIND["p25_phase1_lsm"] = [[("p25_phase1",) + x[1:] for x in y] for y in BEHIND["p25_phase1"]]
NOT_BEHIND = {"air_band_voice": "no sync word and no check", "dme": "no bits", "lmr_analog_nbfm": "no sync word and no check", "noaa_weather_radio": "no sync word; its SAME header is eas_same_afsk's"}



# ------------------------------------------------------------------------------------------------------------------- the ids of waves 3H and 3J and of the burst (2026-12-28)
def _octets_after(keep: int):
    """Octets a function returns, replaced after the first `keep`."""
    return lambda real, b: lambda *a, **k: (lambda x: bytes(x[:keep]) + b.octets(len(x) - keep))(bytes(real(*a, **k)))


def _psdu_fcs(real, b):
    """A Wi-Fi PPDU of the pattern with a right frame check behind it."""
    from nacw.core.wifi.tx import crc32
    return lambda psdu, *a, **k: real(b.octets(len(psdu) - 4) + crc32(b.octets(len(psdu) - 4)), *a, **k)


def _zwave_lr_fcs(real, b):
    """Z-Wave Long Range: every octet but the length the pattern's, the check right."""
    from nacw.synth.waveforms.zwave_lr_912 import crc16_serial
    def f(*a, **k):
        n = len(real(*a, **k))
        x = [n if i == 7 else o for i, o in enumerate(b.octets(n - 2))]
        return x + list(crc16_serial(x).to_bytes(2, "big"))
    return f


def _filled(real, b):
    """The information of an array of words, coded as it should be."""
    return lambda m, *a, **k: real(b.bits(np.size(m)).reshape(np.shape(m)), *a, **k)


def _same_words(real, b):
    """One word of an array of words in every place."""
    return lambda m, *a, **k: real(np.broadcast_to(np.reshape(m, (-1, np.shape(m)[-1]))[0], np.shape(m)).copy(), *a, **k)


def _train(period: int, keep: int):
    """Frames of `period` bits whose first `keep` stay."""
    return lambda real, b: lambda *a, **k: (lambda x: np.where(np.arange(x.size) % period < keep, x.reshape(-1), b.bits(x.size)).reshape(x.shape).astype(np.uint8))(np.asarray(real(*a, **k)))


def _ext_adv(real, b):
    """LE extended advertising: preamble and access address stay (coded: spread eight times)."""
    return lambda pdu, ch, phy: b.after(real(pdu, ch, phy), {"1M": 40, "2M": 48}.get(phy, 336))


def _iridium_behind(real, b):
    """Lead-in and unique word stay; the block code's symbols are the pattern. Traffic too: the only kind whose check is short."""
    def f(rng, kind, *a, **k):
        kind = ("ring alert", "broadcast", "traffic")[int(rng.integers(3))]
        w = b.bits(400).reshape(-1, 2).tolist()
        return real(rng, kind, bits=[tuple(v) for v in w][: {"ring alert": 48, "broadcast": 35, "traffic": 23}[kind]])[0], {"satellite": 0, "beam": 0}
    return f


def _traffic_again(real, b):
    """One traffic burst again and again."""
    kept: dict = {}
    return lambda rng, kind, *a, **k: kept.setdefault("x", (real(rng, "traffic")[0], {"satellite": 0, "beam": 0})) if not kept else kept["x"]


def _same_link_word(real, b):
    """Traffic bursts of different payload behind one link control word."""
    from nacw.synth.waveforms.iridium import link_word
    w = link_word(np.random.default_rng(3))
    return lambda rng, kind, *a, **k: (real(rng, "traffic", bits=w)[0], {"satellite": 0, "beam": 0})


def _dfm_nibbles(real, b):
    """DFM: the 33 codewords are those of the pattern's nibbles."""
    return lambda nibbles: real([int(v) for v in b.bits(4 * len(nibbles)).reshape(-1, 4) @ np.array([8, 4, 2, 1])])


def _dfm_poor(real, b):
    """One DFM frame that holds six values besides 0: 23.6 bits."""
    return lambda nibbles: real([(0, 1, 2, 3, 5, 8, 13)[i % 7] for i in range(len(nibbles))])


def _blocks_of(real, b):
    """LMS-6: blocks of the pattern, their parity right (every constant is a code word)."""
    return lambda datas: real([b.octets(len(d)) for d in datas])


def _blocks_line(real, b):
    """LMS-6: the marker of every block stays, on the line."""
    return lambda datas: (lambda x: [v if i % 4160 < 80 else int(w) for i, (v, w) in enumerate(zip(x, b.bits(len(x))))])(real(datas))


def _rs41_block(real, b):
    """RS41: kind and length of a block stay, its octets and its check are the pattern."""
    return lambda kind, body: (lambda x: x[:2] + b.octets(len(x) - 2))(real(kind, body))


def _rs41_poor(real, b):
    """RS41: only the first block of a frame has a right check, and it is the same block in every frame."""
    def f(kind, body):
        x = real(kind, bytes((7 * i + 1) & 255 for i in range(len(body))) if kind == 0x79 else body)
        return x if kind == 0x79 else x[:-1] + bytes([x[-1] ^ 1])
    return f


def _meteor_line(real, b):
    """LRPT: the marker of every frame stays."""
    return lambda body, *a, **k: (lambda x: x[:4] + list(b.octets(len(x) - 4)))(real(body, *a, **k))


def _meteor_body(real, b):
    """LRPT: frames of the pattern, coded and randomised as the filler of zeros is."""
    return lambda body, *a, **k: real(list(b.octets(len(body))), *a, **k)


def _dsc_call(real, b):
    """DSC: a call whose content is one character over and over, its check right."""
    return lambda fmt, content, eos, *a: real(fmt, [int(b.octets(1)[0]) & 127] * len(content), eos, *a)


def _dsc_line(real, b):
    """DSC: dots and phasing stay (as far as the first character of the call)."""
    return lambda *a, **k: b.after(real(*a, **k).replace("Y", "1").replace("B", "0"), 20 + 130).replace("1", "Y").replace("0", "B")


def _tiled(times: int):
    """The whole piece sent `times` times over."""
    return lambda real, b: lambda self, rng: (lambda r: (np.tile(np.asarray(r[0]), times), r[1]))(real(self, rng))


def _gps_words(real, b):
    """GPS: every word's 24 data bits are the pattern, its parity right for the word before it."""
    def f(rng, n, first):
        from nacw.synth.waveforms.gps_l1_ca import MASKS
        m, s29, s30, out = np.array([[int(c) for c in row] for row in MASKS]), 0, 0, []
        for w in range(n):
            d = b.bits(24).astype(int)
            par = (m @ d + np.array([s29, s30, s29, s30, s30, s29])) % 2
            out.append(np.concatenate([d ^ s30, par]))
            s29, s30 = int(par[4]), int(par[5])
        return np.concatenate(out)
    return f


def _one_gps_word(real, b):
    """GPS: one word in every place of every satellite's stream."""
    return _gps_words(real, Bits(tuple(np.random.default_rng(7).integers(0, 2, 24))))


def _same_stream(real, b):
    """GNSS: every satellite sends the same words."""
    return lambda rng, *a, **k: real(np.random.default_rng(5), *a, **k)


def _whole_poor(real, b):
    """GLONASS: elements of the pattern in front of the time mark."""
    return lambda rng, *a, **k: b.after(real(rng, *a, **k)[::-1], 30)[::-1]


def _turns(real, b):
    """Iridium: symbols whose phase turns by the pattern."""
    return lambda *a, **k: (lambda r: (np.exp(0.5j * np.pi * np.cumsum(b.bits(len(r[0])))), r[1]))(real(*a, **k))


CHECKLESS = {
    "analog_video_fpv": "analogue video", "dji_lightbridge_link": "no public check", "dji_lightbridge_uplink": "no public check", "dji_ocusync_link": "no public check",
    "dji_ocusync_uplink": "no public check", "expresslrs_2g4": "its CRC starts from the bind phrase", "expresslrs_900": "its CRC starts from the bind phrase",
    "iem_ifb_fm_stereo": "analogue sound", "ils_localizer": "tones", "lte_laa_b46": "no broadcast channel, control channels masked", "microwave_oven": "no message",
    "sirius_xm": "no public check", "sirius_xm_terrestrial": "no public check", "vor": "tones", "wireless_mic_uhf": "analogue sound",
}
KEYING.update({
    "analog_video_fpv": ((15.734e3, 60.0), 3e6), "bluetooth_le_ext_adv": ((1e6, 2e6), 250e3), "cv2x_pc5": ((14e3, 1e3), 2.3e6), "dji_droneid_ocusync": ((14e3,), 2.3e6),
    "dji_lightbridge_link": ((9.7e3,), 2.3e6), "dji_lightbridge_uplink": ((9.7e3,), 300e3), "dji_ocusync_link": ((14e3,), 4.5e6), "dji_ocusync_uplink": ((14e3,), 270e3),
    "drone_wifi_link": ((250e3, 1.25e6), 5e6), "dsrc_80211p": ((125e3, 625e3), 2.5e6), "edacs_control": ((9600.0,), 2800.0), "expresslrs_2g4": ((25.4e3,), 200e3), "expresslrs_900": ((7.8e3,), 125e3),
    "galileo_e1_os": ((1.023e6,), 1e6), "glonass_l1of": ((511e3,), 2e6), "gps_l1_ca": ((1.023e6,), 500e3), "iem_ifb_fm_stereo": ((19e3,), 45e3), "ils_localizer": ((90.0, 150.0), 2e3),
    "iridium": ((25e3,), 6e3), "itron_idm": ((32768.0,), 25e3), "lte_laa_b46": ((14e3, 200.0), 4.5e6), "meteor_m_lrpt": ((72e3,), 18e3), "microwave_oven": ((120.0,), 400e3),
    "motorola_type2_control": ((3600.0,), 3000.0), "neptune_r900": ((32768.0,), 25e3), "nordic_esb_2g4_gfsk": ((250e3, 1e6, 2e6), 320e3), "packet_9600_g3ruh": ((9600.0,), 3000.0),
    "public_safety_4940": ((125e3, 625e3), 2.5e6), "radiosonde_dfm": ((2500.0,), 2400.0), "radiosonde_imet4": ((1200.0,), 3200.0), "radiosonde_lms6": ((4800.0, 9600.0), 2800.0),
    "radiosonde_rs41": ((4800.0,), 2400.0), "remote_id_astm_f3411": ((1e6,), 250e3), "remote_id_wifi": ((250e3, 1.25e6), 5e6), "sensor_telemetry_433": ((1600.0, 10e3), 20e3), "sirius_xm": ((1.64e6,), 1.1e6),
    "sirius_xm_terrestrial": ((4e3,), 1e6), "vhf_dsc_ch70": ((1200.0,), 3000.0), "vor": ((30.0, 9960.0), 5e3), "wfb_broadcast_video": ((250e3, 1.25e6), 5e6), "wifi_halow_80211ah": ((25e3, 125e3), 500e3),
    "wifi_ofdm_5mhz": ((62.5e3, 312.5e3), 1.25e6), "wireless_mic_uhf": ((1000.0, 32e3), 40e3), "zwave_lr_912": ((25e3, 800e3), 200e3),
})
KEYED.update({
    "bluetooth_le_ext_adv": [("", "symbols", _const)], "edacs_control": [("nacw.core.fec.edacs", "encode", _const)],
    "iridium": [("", "burst", _turns)], "itron_idm": [("", "packet", _octets_after(0))], "meteor_m_lrpt": [("", "code", _const)], "motorola_type2_control": [("nacw.core.fec.smartnet", "encode", _const)],
    "neptune_r900": [("", "message_text", _const)], "nordic_esb_2g4_gfsk": [("", "frame_text", _const)], "packet_9600_g3ruh": [("", "scramble", _const)], "radiosonde_dfm": [("", "chips", _const)],
    "radiosonde_imet4": [("", "line", _const)], "radiosonde_lms6": [("", "coded", _const)], "radiosonde_rs41": [("", "on_air", _const)], "remote_id_astm_f3411": [("", "le_advertising_bits", _const)],
    "sensor_telemetry_433": [("", "acurite_frame", _const)], "vhf_dsc_ch70": [("", "line", lambda real, b: lambda *a, **k: b.after("0" * len(real(*a, **k)), 0).replace("1", "Y").replace("0", "B"))],
    "zwave_lr_912": [("", "chips_of", _const)],
})
NOT_KEYED.update({
    **{w: f"never confirms ({why}); its signature is the signal itself" for w, why in CHECKLESS.items()},
    "cv2x_pc5": "the reference symbols are the signal", "dji_droneid_ocusync": "the two reference symbols are the signal", "galileo_e1_os": "the pilot is the signal", "glonass_l1of": "the spreading code is the signal", "gps_l1_ca": "the spreading code is the signal",
    **{w: "the training fields are the signal" for w in ("drone_wifi_link", "dsrc_80211p", "public_safety_4940", "remote_id_wifi", "wfb_broadcast_video", "wifi_halow_80211ah", "wifi_ofdm_5mhz")},
})
BEHIND.update({
    "bluetooth_le_ext_adv": [[("", "symbols", _ext_adv)], [("", "_whiten", _first(0))]], "cv2x_pc5": [[("", "encode", _const)]], "dji_droneid_ocusync": [[("", "encode", _const)]],
    "drone_wifi_link": [[(TX, "nonht_ppdu", _psdu)]], "dsrc_80211p": [[(TX, "nonht_ppdu", _psdu)]], "public_safety_4940": [[(TX, "nonht_ppdu", _psdu)]],
    "edacs_control": [[("nacw.core.fec.edacs", "encode", _train(288, 48))]],
    "galileo_e1_os": [[("", "part_symbols", _result(10))]],
    "glonass_l1of": [[("", "string", _whole_poor)]],
    "iridium": [[("", "burst", _iridium_behind)]], "itron_idm": [[("", "packet", _octets_after(8))]],
    "meteor_m_lrpt": [[("", "frame", _meteor_line)]], "motorola_type2_control": [[("nacw.core.fec.smartnet", "encode", _train(84, 8))]],
    "neptune_r900": [[("", "message_text", _result(64))]],
    "nordic_esb_2g4_gfsk": [[("", "frame_text", _result(8))]], "packet_9600_g3ruh": [[("", "line_bits", lambda real, b: lambda fr, before, after: b.after(real(fr, before, after), 8 * before))]], "radiosonde_dfm": [[("", "frame", _result(16))]],
    "radiosonde_imet4": [[("", "packet", _octets_after(2))]], "radiosonde_lms6": [[("", "coded", _blocks_line)]], "radiosonde_rs41": [[("", "block", _rs41_block)]],
    "remote_id_astm_f3411": [[("", "le_advertising_bits", _result(40))]], "remote_id_wifi": [[(TX, "nonht_ppdu", _psdu)]], "sensor_telemetry_433": [[("", "acurite_frame", _const)]],
    "vhf_dsc_ch70": [[("", "line", _dsc_line)]], "wfb_broadcast_video": [[(TX, "ht_ppdu", _psdu)]],
    "wifi_halow_80211ah": [[("nacw.core.wifi.s1g_tx", "ppdu", lambda real, b: lambda psdu, *a, **k: real(None if psdu is None else b.octets(len(psdu)), *a, **k))]], "wifi_ofdm_5mhz": [[(TX, "nonht_ppdu", _psdu)]],
    "zwave_lr_912": [[("", "mpdu", lambda real, b: lambda *a, **k: (lambda x: [v if i == 7 else o for i, (v, o) in enumerate(zip(x, b.octets(len(x))))])(real(*a, **k)))]],
})
# content of one bit value with a RIGHT check behind it (zeros and ones only: a code of a sender that says nothing). The frames of the ids that are not here cannot be constant: a length, a type or an
# address is asked for in them
CONSTANT = {
    "cv2x_pc5": [("", "sci", _const)], "edacs_control": [("nacw.core.fec.edacs", "encode", _filled)], "motorola_type2_control": [("nacw.core.fec.smartnet", "encode", _filled)],
    "galileo_e1_os": [("", "page", lambda real, b: lambda rng, turn=0, bits=None: real(rng, turn, b.bits(192)))], "glonass_l1of": [("", "string", lambda real, b: lambda rng, data=None: real(rng, b.bits(76)))], "gps_l1_ca": [("", "words", _gps_words)],
    "itron_idm": [("", "packet", lambda real, b: lambda n, t, c: real(b.octets(4), t, b.octets(75)))], "meteor_m_lrpt": [("", "frame", _meteor_body)],
    "neptune_r900": [("", "message_text", lambda real, b: lambda data, parity=None: real(b.bits(5 * len(data)).reshape(-1, 5) @ np.array([16, 8, 4, 2, 1])))],
    "radiosonde_dfm": [("", "frame", _dfm_nibbles)], "radiosonde_imet4": [("", "packet", lambda real, b: lambda kind, body: real(kind, b.octets(len(body))))],
    "radiosonde_lms6": [("", "coded", _blocks_of)], "radiosonde_rs41": [("", "block", lambda real, b: lambda kind, body: real(kind, b.octets(len(body))))], "vhf_dsc_ch70": [("", "call_symbols", _dsc_call)],
    "packet_9600_g3ruh": [("", "frame", _octets_after(0))], "zwave_lr_912": [("", "mpdu", _zwave_lr_fcs)],
    **{w: [(TX, "nonht_ppdu", _psdu_fcs)] for w in ("dsrc_80211p", "public_safety_4940", "wifi_ofdm_5mhz", "drone_wifi_link", "remote_id_wifi")}, "wfb_broadcast_video": [(TX, "ht_ppdu", _psdu_fcs)],
    "wifi_halow_80211ah": [("nacw.core.wifi.s1g_tx", "ppdu", lambda real, b: lambda psdu, *a, **k: _psdu_fcs(real, b)(psdu, *a, **k) if psdu is not None and not k.get("aggregation") else real(None, *a, **{**k, "ndp": True}) if psdu is None else real(b.octets(len(psdu)), *a, **k))],
}
NOT_BEHIND["gps_l1_ca"] = "no sync word: the parity of the words, in CONSTANT"
NOT_BEHIND.update({w: f"no check: {why}" for w, why in CHECKLESS.items()})


def degenerate_case(wid: str, seams: list, pattern: tuple, seed: int, monkeypatch) -> Case:
    """A case of the waveform's own transmitter with those functions replaced."""
    b = Bits(pattern)
    with monkeypatch.context() as m:
        for mod, name, wrap in seams:
            mod = mod if "." in mod else SYNTHS + (mod or wid)
            obj = importlib.import_module(mod)
            *of, name = name.split(".")
            obj = getattr(obj, of[0]) if of else obj
            m.setattr(obj, name, wrap(getattr(obj, name), b))
        return registry.synth(wid).case(np.random.default_rng(seed), SNR_DB)


@pytest.mark.parametrize("wid,signal", params([f"keyed {p}" for p in PATTERNS], KEYED))
def test_keyed_without_information(wid, signal, monkeypatch):
    p = signal.removeprefix("keyed ")
    for seed in (1, 2):
        judge(wid, signal, f"its own transmitter, all bits {p}, seed {seed}", degenerate_case(wid, KEYED[wid], PATTERNS[p], seed, monkeypatch), Level.VERIFIED)


@pytest.mark.parametrize("wid,signal", params([f"behind the sync word: {p}" for p in BEHIND_PATTERNS], BEHIND))
def test_behind_its_own_sync_word(wid, signal, monkeypatch):
    p = signal.removeprefix("behind the sync word: ")
    for i, seams in enumerate(BEHIND[wid]):
        for seed in (1, 2):
            judge(wid, signal, f"its own sync, then {p} (form {i + 1}), seed {seed}", degenerate_case(wid, seams, BEHIND_PATTERNS[p], seed, monkeypatch), Level.CONFIRMED)


@pytest.mark.parametrize("wid,signal", params([f"constant content, right check: {p}" for p in ("zeros", "ones")], CONSTANT))
def test_constant_content_with_a_right_check(wid, signal, monkeypatch):
    p = signal.split(": ")[1]
    for seed in (1, 2):
        judge(wid, signal, f"its own frames of {p}, seed {seed}", degenerate_case(wid, CONSTANT[wid], PATTERNS[p], seed, monkeypatch), Level.CONFIRMED)


def _once(real, b):
    """The first thing a coder makes, whatever it is asked for afterwards."""
    kept: dict = {}
    return lambda *a, **k: kept.setdefault("x", real(*a, **k)) if "x" not in kept else kept["x"]


def _once_worn(real, b):
    """ERT: the same packet, but one bit of its first sixteen, which no check covers, is wrong in each copy, another one every time."""
    kept: list = []

    def f(*a, **k):
        kept.append(1)
        x = _once_worn.first.setdefault(id(kept), real(*a, **k))
        n = len(kept) % 8 + 1
        return bytes([x[0] ^ 1 << n - 1]) + x[1:] if isinstance(x, bytes) else np.where(np.arange(len(x)) == n, 1 - np.asarray(x), x)
    return f


_once_worn.first = {}


def _idle(real, b):
    """DMR: the idle burst, whose only checks are the slot type and the CACH's."""
    from nacw.synth.waveforms.dmr import DT, IDLE_BLOCK
    x = real("BS_data", 5, DT["idle"], IDLE_BLOCK)
    return lambda *a, **k: x


def _one_word(real, b):
    """POCSAG: one message code word in every place of every batch."""
    def f(rng, *a, **k):
        from nacw.core.bits import int_to_bits
        from nacw.synth.waveforms.pocsag import pocsag_message_codeword
        bits, rics = real(rng, *a, **k)
        w, i = np.asarray(int_to_bits(pocsag_message_codeword(int(rng.integers(1, 1 << 20))), 32)), np.arange(len(bits)) - 576
        return np.where((i < 0) | (i % 544 < 32), bits, w[i % 32]).astype(np.uint8), rics
    return f


# one frame of the waveform, its check right, sent again and again. Its check is one check: where one frame does not confirm, copies of it must not (a transmitter of something
# else that repeats itself passes a check of c bits with 2^-c once, and then every time). The waveforms whose single check is short, and which do not say that copies count once.
REPEATED = {
    "dect": [("", "dect_p32_bits", _once)], "dmr": [("", "voice_burst_bits", lambda real, b: _idle(importlib.import_module(SYNTHS + "dmr").data_burst_bits, b)), ("", "data_burst_bits", _idle), ("", "cach_bits", _once)],
    "hd_radio_fm": [("", "sis_pdu", _once)],
    "itron_ert": [[("", "scm_packet", once), ("", "scmplus_packet", lambda real, b: lambda *a, **k: importlib.import_module(SYNTHS + "itron_ert").scm_packet(5, 4, 77))] for once in (_once, _once_worn)],
    "pocsag": [("", "pocsag_stream", _one_word)], "landis_gyr_gridstream_900": [("", "frame_text", _once)],
    "uhf_rfid_gen2_reader_900": [("", "with_crc16", _once), ("", "query", _once)],
    "wifi_ht_80211n": [(TX, "ht_ppdu", lambda real, b: _once(lambda psdu, *a, **k: real(psdu[:-1] + bytes([psdu[-1] ^ 1]), *a, **k), b))], "wifi_vht_80211ac": [(TX, "vht_ppdu", _once)],
    "wifi_he_80211ax": [(TX, "he_su_ppdu", _once)], "wifi_eht_80211be": [(TX, "eht_mu_ppdu", _once)],
}


# the ids of waves 3H and 3J and of the burst: what one frame says must be under 24 net bits here (a frame that confirms by itself is in COPIES)
REPEATED.update({
    "edacs_control": [("nacw.core.fec.edacs", "encode", _same_words)], "motorola_type2_control": [("nacw.core.fec.smartnet", "encode", _same_words)],
    "galileo_e1_os": [("", "page", _once)], "glonass_l1of": [("", "string", _once)], "gps_l1_ca": [[("", "words", _one_gps_word)], [("", "words", _same_stream)]],
    "iridium": [[("", "burst", _traffic_again)], [("", "burst", _same_link_word)]], "nordic_esb_2g4_gfsk": [("", "frame_text", _once)], "radiosonde_dfm": [("", "frame", _dfm_poor)],
    "radiosonde_imet4": [("", "random_packet", _once)], "radiosonde_rs41": [("", "block", _rs41_poor)], "sensor_telemetry_433": [("", "acurite_frame", _once)],
})
# one frame confirms by itself: copies of it must not raise the figure (a search a thousand times as long would otherwise be paid for by copies)
COPIES = {
    "bluetooth_le_ext_adv": [("", "symbols", _once)], "cv2x_pc5": [("", "sci", _once)], "dji_droneid_ocusync": [("", "DroneIdSynth.burst", _once)], "drone_wifi_link": [(TX, "nonht_ppdu", _once)],
    "dsrc_80211p": [(TX, "nonht_ppdu", _once)], "public_safety_4940": [(TX, "nonht_ppdu", _once)], "itron_idm": [("", "packet", _once_worn)],
    "meteor_m_lrpt": [("", "frame", _once)], "neptune_r900": [("", "message_text", _once)], "packet_9600_g3ruh": [("", "frame", _once)], "radiosonde_dfm": [("", "frame", _once)],
    "radiosonde_lms6": [("", "coded", lambda real, b: lambda datas: real([datas[0]] * len(datas)))], "radiosonde_rs41": [("", "frame", _once)], "remote_id_astm_f3411": [("", "le_advertising_bits", _once)],
    "remote_id_wifi": [(TX, "nonht_ppdu", _once)], "vhf_dsc_ch70": [("", "DscSynth.frames", _tiled(3))], "wfb_broadcast_video": [(TX, "ht_ppdu", _once)],
    "wifi_halow_80211ah": [("nacw.core.wifi.s1g_tx", "ppdu", _once)], "wifi_ofdm_5mhz": [(TX, "nonht_ppdu", _once)], "zwave_lr_912": [("", "mpdu", _once)],
}
NO_CHECK = ("air_band_voice", "dme", "lmr_analog_nbfm", "lte_ul", "nr_ul", "ssr_mode_ac_reply_1090")
ALONE = "one of its frames confirms by itself, or its own rule asks for different ones (docs/dev/reports/2026-12-27_burst_degenerate_words.md, section 1); whether copies raise the figure was not looked at"
NOT_REPEATED = {
    **{w: f"no check: {why}" for w, why in CHECKLESS.items()}, **{w: "no check: verified at most" for w in NO_CHECK},
    **{w: ALONE for w in ("acars_vhf", "ais", "aprs_ax25_1200", "atsc3_tv", "atsc_tv", "ble_beacons_trackers", "bluetooth_classic", "bluetooth_le", "bluetooth_le_data", "dstar", "eas_same_afsk", "flex",
                          "fm_broadcast", "ieee802154_oqpsk", "ism900_fhss_beacon_a", "lora_us915", "lte_downlink", "lte_m", "mdc1200", "mode_s_adsb_1090", "nbiot", "noaa_weather_radio", "nr_fr1_dl", "nxdn",
                          "p25_phase1", "p25_phase1_lsm", "p25_phase2_tdma_outbound", "ssr_interrogation_1030", "uat_978", "uat_978_ground_uplink", "vdl2_136975", "wifi_80211b_dsss", "wifi_awdl_apple",
                          "wifi_direct_nan", "wifi_ofdm_80211ag", "wisun_sun_fsk_900", "ysf_c4fm", "zwave_908")},
}


@pytest.mark.parametrize("wid,signal", params(["one frame repeated"], REPEATED))
def test_one_frame_repeated(wid, signal, monkeypatch):
    forms = REPEATED[wid] if isinstance(REPEATED[wid][0], list) else [REPEATED[wid]]
    for i, seams in enumerate(forms):
        for seed in (1, 2):
            judge(wid, signal, f"one of its frames again and again (form {i + 1}), seed {seed}", degenerate_case(wid, seams, (0,), seed, monkeypatch), Level.CONFIRMED)


@pytest.mark.parametrize("wid,signal", params(["copies of a frame that confirms"], COPIES))
def test_copies_add_nothing(wid, signal, monkeypatch):
    """Several copies of one frame are worth what the best of them is worth alone in the same search."""
    d = results(wid, degenerate_case(wid, COPIES[wid], (0,), 1, monkeypatch))[2]
    passed = [e for e in d.events or [] if e.bits > 0]
    assert len(passed) >= 2, f"{wid}: {len(passed)} copies passed, nothing is shown ({d.evidence})"
    alone = max(registry.demodulator(wid).check_events([e], d.search)[0] for e in passed)
    assert d.integrity_bits <= alone + 0.05, f"{wid}: {len(passed)} copies of one frame are worth {d.integrity_bits:.1f} bits, one {alone:.1f}"


# ------------------------------------------------------------------------------------------------------------------- the checks alone
WORDS = {"zeros": (0,), "ones": (1,), "octet": (1, 0, 1, 0, 0, 1, 0, 1), "alternating": (0, 1), "three bits": (0, 1, 1)}


def _bare_checks_new(B, O, M) -> dict:
    """Those of the ids of waves 3H and 3J and of the burst (2026-12-28)."""
    from nacw.core.dsp import ca_code, galileo_code, glonass_code
    from nacw.core.fec import ccsds, dfm, dsc, edacs, imet, iridium, r900, rs41, smartnet
    from nacw.core.fec.crc import crc16_ccitt_false, crc16_poly
    from nacw.core.uas import droneid
    from nacw.stage3_demod.waveforms import itron_idm, sensor_telemetry_433 as sensor
    fives = lambda w: B(w, 105).reshape(21, 5) @ np.array([16, 8, 4, 2, 1])                                # noqa: E731
    return {
        "C-V2X control CRC-16": lambda w: crc16_poly(M(w, 4), 0x1021, 0) == int.from_bytes(M(w, 6)[4:], "big"),
        "DroneID CRC-24A": lambda w: int(droneid.crc24a(B(w, droneid.K)[None])[0]) == 0,
        "DroneID CRC-16": lambda w: any(droneid.crc16(M(w, n)[:-2]) == int.from_bytes(M(w, n)[-2:], "little") for n in range(5, 173)),
        "EDACS BCH": lambda w: bool((B(w, 28).astype(int) @ edacs.CHECK % 2 == B(w, 40)[28:]).all()),
        "SmartNet word": lambda w: bool(smartnet.decode(B(w, 76)[None])[1][0]),
        "Iridium BCH and parity": lambda w: iridium.word(B(w, 32))[0] is not None and iridium.word(B(w, 32))[1] == 0,
        "ERT interval packet": lambda w: itron_idm.checks(M(w, 92)),
        "R900 Reed-Solomon": lambda w: bool(r900.passes(fives(w))),
        "CCSDS Reed-Solomon": lambda w: int(ccsds.correct(np.frombuffer(M(w, 255), np.uint8)[None])[1][0]) == 0,
        "RS41 Reed-Solomon": lambda w: int(rs41._RS.decode(np.frombuffer(M(w, 255), np.uint8)[None])[1][0]) == 0,
        "RS41 block CRC-16": lambda w: any(crc16_ccitt_false(O(w, n)[:-2]) == int.from_bytes(O(w, n)[-2:], "little") for n in range(6, 92)),
        "iMet CRC-16": lambda w: any(crc16_ccitt_false(O(w, n), init=0x1D0F) == 0 for n in range(8, 40)),
        "DFM Hamming": lambda w: bool((np.asarray(B(w, 280))[dfm._ORDER].reshape(-1, 8)[:, None] == dfm.CODE[None]).all(axis=2).any(axis=1).all()),
        "DSC characters": lambda w: bool((dsc.symbols(B(w, 200).reshape(-1, 10)) >= 0).all()),
        "Galileo CRC-24": lambda w: bool(galileo_code.crc_ok(B(w, 220))),
        "GLONASS string": lambda w: bool(glonass_code.string_checks(B(w, 85)).all()),
        "GPS parity": lambda w: bool(ca_code.word_checks(B(w, 92))[0].all()),
        "Z-Wave Long Range CRC-16": lambda w: any(crc16_poly(M(w, n)[:-2], 0x1021, 0x1D0F) == int.from_bytes(M(w, n)[-2:], "big") for n in range(14, 193)),
        "AcuRite sum": lambda w: any(sum(M(w, n)[:-1]) & 0xFF == M(w, n)[-1] for n in set(sensor.ACURITE_OCTETS.values())),
        "La Crosse digest": lambda w: sensor.digest(M(w, 4)) == M(w, 5)[4],
        "La Crosse CRC-8": lambda w: sensor.poly_remainder(B(w, 64).tolist(), sensor.TX141_POLY, 8) == 0,
        "Inkbird CRC-16": lambda w: sensor.crc16_reflected(M(w, 13)) == int.from_bytes(M(w, 15)[13:], "little"),
    }


def _bare_checks() -> dict:
    """{check: (word -> does it hold)}, WITHOUT the refusals the demodulators put around it: which checks hold for nothing. Octet checks at every length a frame can have."""
    from nacw.core.atsc3 import l1
    from nacw.core.ble import le_phy
    from nacw.core.dsp import acars, hdlc, same, ssr_uplink
    from nacw.core.fec import bch, crc, dstar, gen2, golay, lora, lte_bch, mdc1200, nrsc5_pids, nxdn, p25_fec, p25p2, polar, sunfsk, uat_fec, vdl2, ysf
    from nacw.core.fec.gf2 import crc_value
    from nacw.core.fec.rs import ReedSolomon
    from nacw.core.lte import nbiot
    from nacw.core.wifi import dsss_plcp, lsig, mac, ppdu, sig
    from nacw.stage2_verify.waveforms import fm_broadcast
    from nacw.stage3_demod.waveforms import bluetooth_classic, dect, dmr, flex, itron_ert, zwave_908
    from nacw.stage3_demod.waveforms import mode_s_adsb_1090 as modes
    B = lambda w, n: np.resize(np.array(w, dtype=np.uint8), n)  # noqa: E731
    O = lambda w, n: np.packbits(B(w, 8 * n), bitorder="little").tobytes()  # noqa: E731, E741  sent least significant bit first
    M = lambda w, n: np.packbits(B(w, 8 * n)).tobytes()  # noqa: E731
    I = lambda b: int("".join(map(str, b)), 2)  # noqa: E731, E741
    le = lambda o: int.from_bytes(o, "little")  # noqa: E731
    rs = ReedSolomon(8, 0x11D, 0, 1, 20)
    hexbits = lambda w, n: [I(B(w, 6 * n)[6 * i: 6 * i + 6]) for i in range(n)]  # noqa: E731
    return {
        "ACARS block check": lambda w: any(acars.crc(O(w, n)) == 0 for n in range(15, 240)),
        "HDLC frame check (AIS, AX.25, VDL2)": lambda w: any(hdlc.fcs(O(w, n)[:-2]) == le(O(w, n)[-2:]) for n in range(7, 332)),
        "VDL2 Reed-Solomon": lambda w: vdl2.decode_block(list(M(w, 249)), list(M(w, 6)))[1] == 0,
        "ATSC 3.0 L1 CRC-32": lambda w: bool(l1.crc_ok(B(w, 200)[None])[0]),
        "ATSC Reed-Solomon": lambda w: list(rs.parity(list(M(w, 187)))) == list(M(w, 207)[187:]),
        "BLE CRC-24": lambda w: any(le_phy.crc24(B(w, 8 * n)[:-24], 0x555555) == I(B(w, 8 * n)[-24:]) for n in range(5, 42)),
        "BR/EDR payload CRC-16, any UAP": lambda w: any(bluetooth_classic.crc16_ok(B(w, n), u) for u in range(256) for n in (40, 80, 240)),
        "DECT R-CRC": lambda w: dect.dect_rcrc(B(w, 48)) == I(B(w, 64)[48:]),
        "DMR slot type": lambda w: golay.decode2087(I(B(w, 20)))[1] == 0,
        "DMR TACT": lambda w: dmr.tact_decode(B(w, 24))[1] == 0,
        "DMR CRC and RS blocks": lambda w: any(dmr.crc_block_ok(M(w, 12), t) for t in dmr.CRC_MASKS) or any(dmr.rs_block_decode(M(w, 12), t)[0] is not None for t in dmr.RS_MASKS),
        "D-STAR header": lambda w: dstar.crc_ok(np.frombuffer(O(w, 41), np.uint8)),
        "SAME grammar": lambda w: same.parse_header(same.bits_to_text(B(w, 1600))[0]) is not None,
        "FLEX / POCSAG code word": lambda w: bool(bch.bch3121_check(I(B(w, 32)))),
        "FLEX checksum": lambda w: flex.flex_checksum_ok(I(B(w, 21))),
        "RDS offset words": lambda w: bool((np.asarray(fm_broadcast._syndrome_names(B(w, 200))) >= 0).any()),
        "NRSC-5 SIS CRC-12": lambda w: nrsc5_pids.crc_ok(B(w, 80)),
        "802.15.4 CRC-16": lambda w: any(crc.crc16_kermit(O(w, n)[:-2]) == le(O(w, n)[-2:]) for n in range(5, 128)),
        "SUN FSK CRC-32": lambda w: any(sunfsk.fcs_ok(O(w, n), 32) for n in range(5, 300)),
        "ERT SCM": lambda w: crc.crc16_poly(M(w, 12)[2:], itron_ert.SCM_BCH_POLY, 0) == 0,
        "ERT SCM+": lambda w: crc.crc16_ccitt_false(M(w, 14)[2:], 0xFFFF) ^ 0xFFFF == int.from_bytes(M(w, 16)[14:], "big"),
        "LoRa header": lambda w: lora.header_checksum(*[I(B(w, 12)[4 * i: 4 * i + 4]) for i in range(3)]) == I(B(w, 20)[12:]) & 31,
        "LoRa payload CRC": lambda w: any(lora.crc16_lora(M(w, n)[:-2]) == le(M(w, n)[-2:]) for n in range(5, 60)),
        "LTE MIB, one port": lambda w: lte_bch.bch_crc(B(w, 24)) ^ lte_bch.CRC_MASKS[1] == I(B(w, 40)[24:]),
        "NB-IoT MIB, one port": lambda w: int(crc_value(B(w, 34)[None], 0x1021, 16)[0]) ^ nbiot.CRC_MASK[1] == I(B(w, 50)[34:]),
        "NR PBCH CRC-24C": lambda w: bool(np.all(polar.crc24c_ok(B(w, 56)))),
        "MDC1200": lambda w: mdc1200.crc(list(O(w, 4)) + [0]) == le(O(w, 6)[4:]),
        "Mode S parity (DF17, DF18, DF11)": lambda w: modes.check_message(B(w, 112))[0] != "",
        "NXDN CRCs": lambda w: any(int(nxdn.crc_rows(B(w, n)[None], c, g)[0]) == I(B(w, n + c)[n:]) for n, c, g in ((80, 12, 0x80F), (184, 15, 0x4CC5), (155, 16, 0x1021))),
        "NXDN CRC-6": lambda w: int(nxdn.crc_rows(B(w, 26)[None], 6, 0x27)[0]) == I(B(w, 32)[26:]),
        "P25 network id": lambda w: p25_fec.nid_decode(B(w, 64))[0] is not None,
        "P25 CRC-16": lambda w: p25_fec.crc16_ok(M(w, 12)),
        "P25 Reed-Solomon": lambda w: any(p25_fec.rs_code(n, k).decode(hexbits(w, n), max_errors=0)[0] is not None for n, k in ((36, 20), (24, 16), (24, 12))),
        "P25 phase 2 I-ISCH": lambda w: int(p25p2.isch_decode(B(w, 40)[None])[0][0]) >= 0,
        "P25 phase 2 CRC-12": lambda w: p25p2.crc12_ok(B(w, 156)),
        "Mode S uplink parity": lambda w: any(ssr_uplink.to_everybody(B(w, n)) for n in (56, 112)),
        "UAT Reed-Solomon": lambda w: bool(uat_fec.decode_adsb(M(w, 48)).kind or uat_fec.decode_uplink(M(w, 552)).kind),
        "Gen2 CRC-5": lambda w: gen2.crc5_ok(B(w, 22)),
        "Gen2 CRC-16": lambda w: any(gen2.crc16_ok(B(w, n)) for n in range(40, 80)),
        "802.11 FCS": lambda w: any(mac.fcs_ok(O(w, n)) for n in range(14, 400)),
        "802.11 L-SIG": lambda w: bool(lsig.lsig_parse(B(w, 24)[None])["ok"][0]),
        "802.11 SIG CRC-8": lambda w: bool(np.ravel(sig.crc8_sig_ok(B(w, 48)[None]))[0]),
        "802.11 SIG CRC-4": lambda w: bool(np.ravel(ppdu.sig_crc4_ok(B(w, 52)[None]))[0]),
        "802.11b PLCP header": lambda w: bool(dsss_plcp.plcp_header_parse(B(w, 48)[None])["crc_ok"][0]),
        "System Fusion FICH": lambda w: bool(ysf.crc_ok(B(w, 48)[None])[0]),
        "Z-Wave checksum": lambda w: any(zwave_908.check("R1", M(w, n))[0] for n in range(9, 64)),
        "Z-Wave CRC-16": lambda w: any(zwave_908.check("R3", M(w, n))[0] for n in range(11, 170)),
        **_bare_checks_new(B, O, M),
    }


# the checks that hold on a word without information; each is refused in the demodulator (the report names the line), which the BEHIND cases show
HOLDS = {
    "ACARS block check": ("zeros",),
    "VDL2 Reed-Solomon": ("zeros", "ones", "octet", "alternating", "three bits"),
    "ATSC Reed-Solomon": ("zeros",),
    "DMR slot type": ("zeros",),
    "DMR TACT": ("zeros", "ones", "alternating"),
    "FLEX / POCSAG code word": ("zeros", "ones"),
    "802.15.4 CRC-16": ("zeros",),
    "SUN FSK CRC-32": ("ones",),
    "ERT SCM": ("zeros",),
    "LoRa header": ("zeros",),
    "LoRa payload CRC": ("zeros",),
    "LTE MIB, one port": ("zeros",),
    "NB-IoT MIB, one port": ("zeros",),
    "NR PBCH CRC-24C": ("zeros",),
    "NXDN CRC-6": ("three bits",),
    "P25 network id": ("zeros", "ones"),
    "P25 Reed-Solomon": ("zeros",),
    "UAT Reed-Solomon": ("zeros",),
    "Z-Wave checksum": ("ones",),
    # 2026-12-28; the RS41's code is not what confirms it (its blocks' CRC-16 is), DroneID's zeros fail its second check
    "C-V2X control CRC-16": ("zeros",),
    "DroneID CRC-24A": ("zeros",),
    "EDACS BCH": ("zeros",),
    "Iridium BCH and parity": ("zeros", "ones"),
    "R900 Reed-Solomon": ("zeros",),
    "CCSDS Reed-Solomon": ("zeros", "ones", "octet", "alternating", "three bits"),
    "RS41 Reed-Solomon": ("zeros", "three bits"),
    "DFM Hamming": ("zeros", "ones", "alternating"),
    "Galileo CRC-24": ("zeros",),
    "GLONASS string": ("zeros",),
    "GPS parity": ("zeros", "ones"),
    "AcuRite sum": ("zeros",),
    "La Crosse digest": ("zeros",),
    "La Crosse CRC-8": ("zeros",),
}


def test_which_checks_hold_for_nothing():
    got = {k: tuple(w for w, p in WORDS.items() if f(p)) for k, f in _bare_checks().items()}
    assert {k: v for k, v in got.items() if v} == HOLDS


def test_every_waveform_is_covered():
    assert set(KEYING) == set(registry.available("verify")) == set(WAVEFORMS)
    assert not set(KEYED) & set(NOT_KEYED) and set(KEYED) | set(NOT_KEYED) == set(WAVEFORMS)
    assert set(CONSTANT) <= set(BEHIND) | {"gps_l1_ca"}
    assert not set(BEHIND) & set(NOT_BEHIND) and set(BEHIND) | set(NOT_BEHIND) == set(WAVEFORMS)
    assert not set(REPEATED) & set(NOT_REPEATED) and set(REPEATED) | set(COPIES) | set(NOT_REPEATED) == set(WAVEFORMS)
