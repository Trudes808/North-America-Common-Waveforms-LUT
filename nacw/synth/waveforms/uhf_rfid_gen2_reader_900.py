"""Reference transmitter of an EPC Gen2 reader, apart from the receiver: checks by polynomial division, the envelope drawn symbol by symbol, DSB-ASK (modulation depth 90 %) or PR-ASK (the carrier's sign
turns at every notch), edges rounded by a Gaussian. Masks, handles and numbers are random; the tags' answers are left out (the carrier stays on for their time).

SYNTH: 60 ms of one channel: a carrier with inventory rounds of a random link (Tari, RTcal, TRcal, encoding, session, Q).
"""
from __future__ import annotations

import numpy as np

from ...core.types import Payload
from ._base import Synth


def divide(bits: str, poly: int, width: int, preset: int) -> str:
    """The remainder of the message with the preset XORed onto its first bits, by long division."""
    v = int(bits, 2) ^ preset << (len(bits) - width)
    v <<= width
    g = poly | 1 << width
    while v.bit_length() > width:
        v ^= g << (v.bit_length() - width - 1)
    return format(v, f"0{width}b")


def with_crc5(b: str) -> str:
    return b + divide(b, 0x09, 5, 0x09)


def with_crc16(b: str) -> str:
    return b + format(int(divide(b, 0x1021, 16, 0xFFFF), 2) ^ 0xFFFF, "016b")


def query(rng, dr: int, m: int, session: int, q: int) -> str:
    return with_crc5("1000" + str(dr) + format(m, "02b") + str(int(rng.integers(0, 2))) + "00" + format(session, "02b") + str(int(rng.integers(0, 2))) + format(q, "04b"))


class Gen2ReaderSynth(Synth):
    """SNR in 500 kHz, of the carrier when it is on."""

    waveform_id = "uhf_rfid_gen2_reader_900"
    fs = 4e6
    fc_hz = 915.25e6
    bw_hz = 500e3
    duration_s = 0.06
    max_f_off_hz = 5e3
    max_t_off_s = 1e-3
    verify_min_snr_db = 20.0
    confirm_min_snr_db = 20.0
    mode: str | None = None

    def frames(self, rng):
        mode = self.mode or str(rng.choice(["DSB", "PR"]))
        tari = float(rng.choice([6.25, 12.5, 25.0]))
        one = tari * float(rng.uniform(1.6, 2.0))
        rtcal = tari + one
        dr, m, session = int(rng.integers(0, 2)), int(rng.integers(0, 4)), int(rng.integers(0, 4))
        blf = float(rng.uniform(max(1.02, (64 / 3 if dr else 8.0) / 0.64 / rtcal), 2.95)) * rtcal                      # TRcal; the link frequency at most 640 kHz
        pw = max(2.2, tari * float(rng.uniform(0.35, 0.5)))
        rnd = lambda n: "".join(str(int(v)) for v in rng.integers(0, 2, n))  # noqa: E731
        segs: list[tuple[float, bool]] = [(400.0, True)]                                     # (microseconds, carrier on)
        sent = []

        def send(bits: str, full: bool, after: float) -> None:
            for w in [None, tari, rtcal] + ([blf] if full else []) + [one if b == "1" else tari for b in bits]:
                segs.extend([(12.5, False)] if w is None else [(w - pw, True), (pw, False)])
            segs.append((after, True))
        while sum(s for s, _ in segs) < self.duration_s * 1e6 - 9000:
            q = int(rng.integers(0, 5))
            send(with_crc16("1010" + "000" + "000" + "01" + "00100000" + "00010000" + rnd(16) + "0"), False, 300.0)
            send(query(rng, dr, m, session, q), True, 600.0)
            sent += ["Select", "Query"]
            for _ in range(int(rng.integers(1, 4))):
                send("00" + format(session, "02b"), False, 400.0)
                sent.append("QueryRep")
            send("01" + rnd(16), False, 1200.0)
            send(with_crc16("11000001" + rnd(16)), False, 700.0)
            sent += ["ACK", "Req_RN"]
        n = int(self.duration_s * self.fs)
        edges = np.cumsum([s for s, _ in segs]) * 1e-6 * self.fs
        seg = np.minimum(np.searchsorted(edges, np.arange(n), side="right"), len(segs) - 1)
        on = np.array([v for _, v in segs])
        turn = np.cumsum(np.concatenate([[False], on[1:] & ~on[:-1]]))                       # notches passed
        level = np.where(on, (1.0 - 2.0 * (turn % 2)) if mode == "PR" else 1.0, 0.0 if mode == "PR" else 0.1)
        a = level[seg]
        t = np.arange(-8, 9)
        g = np.exp(-0.5 * (t / 1.4) ** 2)
        a = np.convolve(a, g / g.sum(), mode="same")
        return a.astype(np.complex64), {"kind": f"{mode} Tari {tari:g}", "tari": tari, "trcal": blf, "dr": dr, "m": m, "session": session, "sent": sent}

    def check(self, truth, d):
        f = d.fields
        return bool(d.ok and "tari_us" in f and abs(f["tari_us"] - truth["tari"]) < 0.3 and abs(f["link_frequency_khz"] - (64 / 3 if truth["dr"] else 8.0) / truth["trcal"] * 1e3) < 0.03 * f["link_frequency_khz"]
                    and f["encoding"] == [("FM0", "Miller-2", "Miller-4", "Miller-8")[truth["m"]]] and f["session"] == [f"S{truth['session']}"] and set(f["commands"]) <= set(truth["sent"])
                    and d.payload == Payload.CLEAR)


SYNTH = Gen2ReaderSynth()
