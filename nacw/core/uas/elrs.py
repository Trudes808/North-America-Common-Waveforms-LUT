"""ExpressLRS radio control links: LoRa packets of one spreading factor at the exact interval of an air rate (wave 3J).

Numbers from the ExpressLRS firmware (GPL-3.0, read, not copied): src/src/common.cpp (air rates), src/lib/FHSS/FHSS.cpp (channels). A radio stays on a channel for 2 or 4 packets, then hops; the header is implicit
and LoRa's own check is off. The packets' CRC-14 or CRC-16 starts from the bind phrase, which a listener does not have: nothing here is confirmed, and nothing of a packet is read.

    band       channels                       bandwidth    rate (Hz): spreading factor, interval
    2.4 GHz    80, 2400.4 to 2479.4 MHz       812.5 kHz    500: 5, 2 ms; 333: 5, 3.003 ms; 250: 6, 4 ms; 150: 7, 6.666 ms; 100: 7, 10 ms; 50: 8, 20 ms
    900 MHz    40, 903.5 to 926.9 MHz (US)    500 kHz      200: 6, 5 ms; 100: 6 or 7, 10 ms; 50: 8, 20 ms; 25: 9, 40 ms
Its FSK and FLRC rates (K1000, F500, F1000, D rates in FLRC) are not searched.
"""
from __future__ import annotations

from ..dsp import lora_search as ls

BANDS = {
    "2g4": {"bw": 812.5e3, "channels": tuple(2400.4e6 + 1e6 * k for k in range(80)), "rates": ((500, 5, 2.0e-3), (333, 5, 3.003e-3), (250, 6, 4.0e-3), (150, 7, 6.666e-3), (100, 7, 10e-3), (50, 8, 20e-3))},
    "900": {"bw": 500e3, "channels": tuple(903.5e6 + 0.6e6 * k for k in range(40)), "rates": ((200, 6, 5e-3), (100, 6, 10e-3), (100, 7, 10e-3), (50, 8, 20e-3), (25, 9, 40e-3))},
}
SCALE = 500e3                          # the bandwidth the search is run at


def search(x, fs: float, band: str) -> tuple[list[dict], dict]:
    """(packets with t0, t1 in seconds, "inverted" and what the LoRa search says of each, best bound first; {"n", "f_off"}): both chirp directions (half of the links send the mirrored one)."""
    b = BANDS[band]
    k = SCALE / b["bw"]
    hyps = [(SCALE, sf) for sf in sorted({sf for _, sf, _ in b["rates"]})]
    out, n, off = [], 0.0, 0.0
    for inv in (False, True):
        packets, size = ls.search(x.conj() if inv else x, fs * k, hyps=hyps, on_channel=True)
        n += size["n"]
        for p in packets:
            mark = p["frame"].get("data_start")                    # the end of the start-of-frame chirps, to a sixteenth of a symbol; a run may begin a window late
            out.append(dict(p, mark=mark / p["fs_z"] * k if mark is not None else None, t0=p["t0"] * k, t1=p["t1"] * k, inverted=inv, f_off=(-1 if inv else 1) * size["f_off"] / k))
        if packets and (not out[:-len(packets)] or packets[0]["log10_p"] <= min(p["log10_p"] for p in out)):
            off = out[-1]["f_off"]
    out.sort(key=lambda p: p["log10_p"])
    return out, {"n": max(n, 1.0), "f_off": off}


def trains(packets: list[dict], band: str, slack: float = 0.6) -> list[dict]:
    """Packets that follow one another at an air rate's interval: [{"rate", "sf", "packets"}], the longest first. At least two intervals in a row (one slot may hold the answer of the other side and be missing); a
    start is known to `slack` of a symbol."""
    b = BANDS[band]
    best: list[dict] = []
    for rate, sf, step in b["rates"]:
        tol = slack * (1 << sf) / b["bw"] + 2e-4 * step
        for inv in (False, True):
            ps = sorted((p for p in packets if p["sf"] == sf and p["inverted"] == inv), key=lambda p: p["t0"])
            i = 0
            while i < len(ps):
                run = [ps[i]]
                for q in ps[i + 1:]:
                    two = q["mark"] is not None and run[-1]["mark"] is not None
                    d = q["mark"] - run[-1]["mark"] if two else q["t0"] - run[-1]["t0"]
                    m = round(d / step)
                    if m > 3:
                        break
                    if m >= 1 and abs(d - m * step) <= (tol if two else 2 * tol):
                        run.append(q)
                if len(run) >= 3:
                    best.append({"rate": rate, "sf": sf, "step": step, "packets": run, "inverted": inv})
                    i = ps.index(run[-1]) + 1
                else:
                    i += 1
    best.sort(key=lambda t: (-len(t["packets"]), -t["step"]))                      # as many packets at the longer interval: that rate, not every second slot of a faster one
    kept: list[dict] = []
    for t in best:                                          # packets belong to one rate: 10 ms is also two intervals of 5 ms
        if not any(any(p is q for q in k["packets"]) for k in kept for p in t["packets"]):
            kept.append(t)
    return kept
