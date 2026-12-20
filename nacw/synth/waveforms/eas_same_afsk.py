"""Reference transmitter of EAS / SAME: AFSK header and end-of-message bursts, on an AM broadcast carrier.

Written from the documents, not from the receiver (nacw/core/dsp/same.py is never imported here): its own constants
as 47 CFR 11.31(a)(1) and NWSI 10-1712 A.1.1.2 state them (bit 1.92 ms, logic one 2083.3 Hz, logic zero 1562.5 Hz),
its own byte framing (16 x 0xAB, ASCII LSB first, no start / stop bits, eighth bit 0 as NWSI A.1.2 says or, now and
then, 1 as 11.31(a)(1) allows), its own phase-continuous tone generator (the phase is the running sum of the
instantaneous frequency, so it is continuous at every bit boundary), and its own header builder (a random originator,
event, one to three PSSCCC locations, valid time in the rule's steps, day of year and UTC time, sender id), sent three
times with 1 s +- 5 % pauses (NWSI A.1.1).

SYNTH (EasSameSynth) puts the three header bursts on an AM broadcast carrier (1000 kHz, on the 10 kHz raster),
modulation index 0.5-0.9, with a random tone twist of +-3 dB (pre-emphasis): no other registered verifier claims an AM
carrier (`fm_broadcast` needs its 19 kHz pilot or RDS, `noaa_weather_radio` an NBFM carrier on its seven channels),
so the negative sets stay clean while `eas_same_afsk` must decode it. The case is 4.6-5.5 s: the three copies of a
short header (one or two locations) with their two pauses. `transmission()` builds the full sequence (headers, optional 1050 Hz WAT or 853 +
960 Hz attention signal, EOM triple) for the tests; `nbfm()` and `wfm_mono()` put audio on the other two hosts.
"""
from __future__ import annotations

import math

import numpy as np

from ._base import Synth

BIT_SEC = 0.00192                   # 47 CFR 11.31(a)(1): "Mark and space time must be 1.92 milliseconds"
F_MARK = 2083.3                     # logic one
F_SPACE = 1562.5                    # logic zero
PREAMBLE = bytes([0xAB]) * 16       # NWSI A.1.1.1
PAUSE_S = 1.0                       # NWSI A.1.1: one second (+- 5 %)

ORGS = ("EAS", "CIV", "WXR", "PEP")
EVENTS = ("RWT", "RMT", "TOR", "SVR", "FFW", "SPS", "DMO", "CAE", "EVI", "WSW", "FLW", "SVS", "TOA", "SVA", "HWW",
          "BZW", "CEM", "NPT", "SMW", "FFA", "HUW", "TSW", "SPW", "ADR", "AVW", "CDW", "LAE", "SQW", "EWW", "SSW")
STATES = ("48", "40", "22", "05", "35", "01", "06", "12", "13", "36", "39", "29", "20", "31", "77", "75", "57", "91")
VALID = ("0015", "0030", "0045", "0100", "0130", "0200", "0300", "0430", "0600", "1200")


def random_header(rng, n_loc: int | None = None) -> tuple[str, dict]:
    """A grammatical header 'ZCZC-ORG-EEE-PSSCCC(-PSSCCC)+TTTT-JJJHHMM-LLLLLLLL-' and its fields."""
    org = str(rng.choice(ORGS))
    eee = str(rng.choice(EVENTS))
    n = int(rng.integers(1, 4)) if n_loc is None else int(n_loc)
    locs = [f"{int(rng.integers(0, 10)) if rng.random() < 0.2 else 0}{rng.choice(STATES)}{int(rng.integers(1, 1000)):03d}"
            for _ in range(n)]
    ttt = str(rng.choice(VALID))
    jjj, hh, mm = int(rng.integers(1, 367)), int(rng.integers(0, 24)), int(rng.integers(0, 60))
    if org == "WXR":
        snd = "K" + "".join(chr(int(c)) for c in rng.integers(65, 91, 3)) + "/NWS"
    else:
        snd = (("K" if rng.random() < 0.6 else "W") + "".join(chr(int(c)) for c in rng.integers(65, 91, 3))
               + str(rng.choice(["/FM ", "/AM ", "/TV ", "    "])))
    text = f"ZCZC-{org}-{eee}-{'-'.join(locs)}+{ttt}-{jjj:03d}{hh:02d}{mm:02d}-{snd}-"
    return text, {"originator": org, "event": eee, "locations": locs, "valid_time": "+" + ttt,
                  "issue_day": jjj, "issue_hhmm": f"{hh:02d}{mm:02d}", "sender": snd, "header": text}


def burst_bytes(text: str, eighth_bit: int = 0) -> bytes:
    """Preamble + the ASCII text with the eighth bit set as asked."""
    return PREAMBLE + bytes((ord(c) & 0x7F) | (0x80 if eighth_bit else 0) for c in text)


def afsk(data: bytes, fs: float, phase0: float = 0.0, twist_db: float = 0.0) -> np.ndarray:
    """Phase-continuous AFSK of the bytes, each sent least significant bit first: (n,) float, unit peak for the
    louder tone (the mark tone is `twist_db` louder than the space tone)."""
    bits = []
    for b in data:
        bits += [(b >> i) & 1 for i in range(8)]
    bits = np.array(bits, dtype=np.int8)
    n = int(round(len(bits) * BIT_SEC * fs))
    k = np.minimum((np.arange(n) / (BIT_SEC * fs)).astype(np.int64), len(bits) - 1)
    f = np.where(bits[k] == 1, F_MARK, F_SPACE)
    ph = phase0 + 2 * np.pi * np.cumsum(f) / fs
    g = 10 ** (twist_db / 20.0)
    amp = np.where(bits[k] == 1, g, 1.0) / max(g, 1.0)
    return (amp * np.sin(ph)).astype(np.float64)


def transmission(rng, fs: float, header: str, copies: int = 3, eom: bool = False, attention: str = "",
                 lead_s: float = 0.2, tail_s: float = 0.2, eighth_bit: int = 0, twist_db: float = 0.0,
                 voice_s: float = 0.0):
    """Audio (unit peak) of a SAME sequence: `copies` header bursts with 1 s pauses, then optionally an attention
    signal ('wat' 1050 Hz or 'eas' 853 + 960 Hz, 1 s here), a stretch of silence standing for the voice message,
    and the EOM triple. Returns (audio, events [(kind, t_start, t_end)])."""
    parts, events, t = [np.zeros(int(lead_s * fs))], [], lead_s
    more = bool(attention or voice_s or eom)
    for i in range(copies):
        x = afsk(burst_bytes(header, eighth_bit), fs, rng.uniform(0, 2 * np.pi), twist_db)
        parts.append(x)
        events.append(("header", t, t + len(x) / fs))
        t += len(x) / fs
        if i < copies - 1 or more:                  # the pause after the last copy only when something follows
            p = PAUSE_S * rng.uniform(0.95, 1.05)
            parts.append(np.zeros(int(p * fs)))
            t += int(p * fs) / fs
    if attention:
        n = int(1.0 * fs)
        tt = np.arange(n) / fs
        x = np.sin(2 * np.pi * 1050.0 * tt) if attention == "wat" else 0.5 * (np.sin(2 * np.pi * 853 * tt) + np.sin(2 * np.pi * 960 * tt))
        parts.append(x)
        events.append((attention, t, t + n / fs))
        t += n / fs
        parts.append(np.zeros(int(1.0 * fs)))
        t += int(1.0 * fs) / fs
    if voice_s:
        parts.append(np.zeros(int(voice_s * fs)))
        t += int(voice_s * fs) / fs
    if eom:
        for i in range(3):
            x = afsk(burst_bytes("NNNN", eighth_bit), fs, rng.uniform(0, 2 * np.pi), twist_db)
            parts.append(x)
            events.append(("eom", t, t + len(x) / fs))
            t += len(x) / fs
            p = PAUSE_S * rng.uniform(0.95, 1.05)
            parts.append(np.zeros(int(p * fs)))
            t += int(p * fs) / fs
    parts.append(np.zeros(int(tail_s * fs)))
    return np.concatenate(parts), events


def am(audio: np.ndarray, m: float) -> np.ndarray:
    """AM broadcast envelope (1 + m a(t)), a carrier of unit amplitude."""
    return (1.0 + m * audio).astype(np.complex64)


def nbfm(audio: np.ndarray, fs: float, dev_hz: float) -> np.ndarray:
    """Narrow-band FM (NOAA Weather Radio: SAME at +-4..5 kHz, NWSI A.1)."""
    return np.exp(2j * np.pi * np.cumsum(dev_hz * audio) / fs).astype(np.complex64)


def wfm_mono(audio: np.ndarray, fs: float, dev_hz: float = 60e3) -> np.ndarray:
    """Mono wide-band FM with no 19 kHz pilot and no RDS (the audio is the whole multiplex)."""
    return np.exp(2j * np.pi * np.cumsum(dev_hz * audio) / fs).astype(np.complex64)


class EasSameSynth(Synth):
    """Three SAME header bursts (1 s pauses) on an AM broadcast carrier at 1000 kHz, modulation index 0.5-0.9,
    tone twist +-3 dB, eighth bit 1 in one case of five; about 5 s at 50 kHz."""

    waveform_id = "eas_same_afsk"
    fs = 50e3
    fc_hz = 1000e3                   # AM broadcast, 10 kHz raster (47 CFR 73.14 / 73.21)
    bw_hz = 10e3                     # AM channel: the SNR reference band and the detector box
    duration_s = 5.0
    max_f_off_hz = 20.0              # 47 CFR 73.1545(a): AM carrier within +- 20 Hz
    max_t_off_s = 0.1
    confirm_expected = True
    verify_min_snr_db = 10.0
    confirm_min_snr_db = 10.0

    def frames(self, rng):
        header, truth = random_header(rng, n_loc=int(rng.integers(1, 3)))
        e8 = int(rng.random() < 0.2)
        audio, events = transmission(rng, self.fs, header, copies=3, lead_s=float(rng.uniform(0.05, 0.3)),
                                     tail_s=0.15, eighth_bit=e8, twist_db=float(rng.uniform(-3, 3)))
        m = float(rng.uniform(0.5, 0.9))
        x = am(audio, m) * np.complex64(np.exp(2j * np.pi * rng.random()))
        return x, dict(truth, copies=3, eighth_bit=e8, mod_index=m, events=events)

    def check(self, truth, d):
        f = d.fields
        return bool(d.ok and f.get("originator") == truth["originator"] and f.get("event") == truth["event"]
                    and f.get("locations") == truth["locations"] and f.get("sender") == truth["sender"]
                    and f.get("valid_time") == truth["valid_time"] and f.get("issue_day") == truth["issue_day"]
                    and f.get("issue_hhmm") == truth["issue_hhmm"])


SYNTH = EasSameSynth()
