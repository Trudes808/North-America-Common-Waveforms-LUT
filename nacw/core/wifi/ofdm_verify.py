"""What the five OFDM generation verifiers (and the NAN / AWDL ones above them) share: the 20 MHz channel plan, the
front end cached per band, the per-format checks and the two false-alarm terms, and the measurements.

    fe = cached_front_end(iq, fs)                     # one ppdu.front_end per band cut, shared by every verifier
    ev = format_evidence(fe, "ht")                    # PPDUs tested / passed, the bits of the two bounds
    centres = channel_centres(fc_box, bw_box)         # the 20 MHz primary-channel candidates of a detector box
    events = ppdu_events(fe, ev["idx"], fc)           # one Event per passing PPDU; bound_events(events, search_of(ev))

The false-alarm bound of a format X (`format_evidence`) is the larger of two Poisson / union terms over the k
PPDUs that pass X's checks (the stage-2 base turns them into log10 P(>= k) <= (N p)^k / k!):
  A  noise or a non-Wi-Fi emission: every decoded bit is a coin, so a PPDU passes with p = 2^-bits_A, the L-SIG
     checks (parity 1, RATE valid 1, reserved 1, tail 6 = 9 bits; measured on random LLRs: 0.00185 against
     2^-9 = 0.00195) plus X's own checks; N = the L-SIG decodes performed (candidates that passed the two
     channel-blind L-LTF tests). The L-LTF tests themselves are not counted (they are not bounded for structured
     interferers).
  B  a Wi-Fi PPDU of another format whose L-SIG is right: only X's own checks; N = the PPDUs the detector put in
     X's class (only those are tested).
Bits per format (A / B):
  non-HT  18 / 9   SERVICE: the 9 reserved bits are 0 after the descrambler (rates other than 6 Mbps cannot be
                   a later format either, but only the SERVICE bits are counted)
  HT      24 / 15  HT-SIG CRC-8, reserved B26 = 1, tail 6 (random LLRs: 2.25e-5 against 2^-15 = 3.05e-5)
  VHT     25 / 16  VHT-SIG-A CRC-8, tail 6, two of the three reserved bits (random LLRs: 1.5e-5 against 2^-17;
                   one bit is given away to stay above the measured rate)
  HE      27 / 9   RL-SIG (correlation > 0.5 with L-SIG, counted 8 bits: weighted, fewer than 48 effective
                   terms), HE-SIG-A tail 6 and CRC-4 4; against EHT only the L-SIG LENGTH rule protects (an EHT
                   L-SIG must be misread into LENGTH mod 3 != 0 and still pass its 9 check bits; U-SIG passes the
                   same CRC-4 and tail)
  EHT     31 / 10  RL-SIG 8, U-SIG tail 6, CRC-4 4, PHY version 0 (3), validate B25 (1); against HE the L-SIG
                   rule (9) and the validate bit (1)
The CRC-4 of HE-SIG-A / U-SIG (ppdu.sig_crc4) is settled on air: see the HE verifier module docstring.

Events (phase 5F, `ppdu_events`): one per PPDU that passed the format's checks, from its L-STF start to its end per
L-SIG (the TXTIME of a non-HT PPDU; for HT / VHT / HE / EHT the L-SIG duration the transmitter sets to cover the
PPDU, TXTIME rounded up to the next 4 us symbol), on its 20 MHz channel: the cut's centre + the PPDU's CFO +-
OCCUPIED_HALF_HZ. The bound of any set of them is `bound_events`: the two terms above over k = the PPDUs given, with
the N's of the whole search (`search_of`: L-SIG decodes, PPDUs in the class).
"""
from __future__ import annotations

import math
import weakref
from collections import Counter

import numpy as np

from ..backend import to_host, xp_of
from ..dsp.recent import cut_key
from . import detect, ppdu
from .rows import CutCache

# ------------------------------------------------------------------------------------------ channel plan (US)
CH_2G4 = tuple(2412e6 + 5e6 * k for k in range(11))                                      # channels 1-11
CH_5G = tuple([5180e6 + 20e6 * k for k in range(8)] + [5500e6 + 20e6 * k for k in range(12)]
              + [5745e6 + 20e6 * k for k in range(8)])                                     # 36-64, 100-144, 149-177
CH_6G = tuple(5955e6 + 20e6 * k for k in range(59))                                      # 1, 5, ... 233
ALL_CHANNELS = CH_2G4 + CH_5G + CH_6G
SET_RULE = "set:" + ",".join(f"{c:.0f}" for c in ALL_CHANNELS) + ":3e6"
CENTRE_RULE = "box"            # the pipeline's rule; the stage classes override centres() with channel_centres()
MAX_CENTRES = 4
MAX_CENTRES_ALL = 16           # a verifier that reports every channel of its box (all_channels) tries them all (phase 6G)
MIN_BOX_HZ = 0.0               # phase 5F: no width rule (W2-A refused boxes under 12 MHz; own-evidence attribution replaced it)


def channel_centres(fc_box: float, bw_box: float, channels=ALL_CHANNELS, max_n: int = MAX_CENTRES,
                    min_box_hz: float = MIN_BOX_HZ) -> list:
    """20 MHz channel centres a detector box may hold: every channel whose centre lies inside the box less 8 MHz
    on each side (at least +-3 MHz around the box centre), nearest to the box centre first, at most max_n. Every
    20 MHz sub-channel of a wider PPDU carries the legacy preamble and the signalling fields, so any of them
    serves the verifier. A box narrower than `min_box_hz` gets no centre (0 since phase 5F: W2-A refused boxes under
    12 MHz because the band is cut over the whole capture and a narrow Bluetooth box inherited the channel's Wi-Fi
    verdict; the file pipeline now labels a box only from the PPDUs inside its own regions)."""
    if bw_box < min_box_hz:
        return []
    tol = max(0.5 * bw_box - 8e6, 3e6)
    c = [f for f in channels if abs(f - fc_box) <= tol]
    c.sort(key=lambda f: abs(f - fc_box))
    return c[:max_n]


# ------------------------------------------------------------------------------------------ cached front end
_CACHE: list = []
_CACHE_MAX = 4


def clocked_front_end(x, fs: float, clock: float = 1.0) -> ppdu.Ppdus:
    """ppdu.front_end of a PHY run at `clock` times the 20 MHz channel's clock: its samples at 20 MSps x clock are those of a 20 MHz PPDU at 20 MSps, so the whole front end
    is the same computation on the same numbers; `Ppdus.clock` turns its times, offsets and rates into the emission's."""
    fe = ppdu.front_end(x, fs / clock)
    fe.clock = float(clock)
    return fe


def cached_front_end(iq, fs: float, clock: float = 1.0) -> ppdu.Ppdus:
    """ppdu.front_end of this very array (the band cut that Emission.extract_cached shares between the
    verifiers and demodulators of one emission), computed once per clock."""
    for ref, f, fe in _CACHE:
        if ref() is iq and f == fs and fe.clock == clock:
            return fe
    fe = clocked_front_end(iq, fs, clock)
    try:
        _CACHE.append((weakref.ref(iq), fs, fe))
    except TypeError:                                   # an array type without weak references: no caching
        return fe
    while len(_CACHE) > _CACHE_MAX:
        _CACHE.pop(0)
    return fe


def clear_cache():
    _CACHE.clear()
    _SRC.clear()
    FRONTS.clear()


# the band cut of an emission source, shared across the Emission objects the cascade builds for each waveform it
# tries (each has its own Emission.cache): keyed by the source (weak) and the cut
_SRC: list = []
_SRC_MAX = 4
MIN_FS = 19.9e6


def band_cut(em, fc: float, bw: float, oversample: float):
    """(iq, fs, t_start) of em's band around fc (t_start: the cut's start time in the source, the third value of
    Emission.extract_cached), cut once per source and window; also stored in em.cache so the demodulator's
    extract_cached returns the very array the verifier used (and the front end cached on it). (None, None, None)
    when the source does not cover the band."""
    from ..types import OutOfSpan
    key = em.cut_key(fc, bw, oversample)               # the band, the window and the stage engine (phase 8P)
    for ref, k, val in _SRC:
        if ref() is em.source and k == key:
            em.cache[key] = val
            return val[0], val[1], val[2]
    try:
        val = em.extract_cached(fc, bw, oversample)
    except OutOfSpan:
        return None, None, None
    try:
        _SRC.append((weakref.ref(em.source), key, val))
    except TypeError:
        pass
    while len(_SRC) > _SRC_MAX:
        _SRC.pop(0)
    return val[0], val[1], val[2]


def box_spans(boxes, fc: float, t_start: float, half_hz: float = 8.3e6) -> list[tuple[float, float]]:
    """File mode (phase 6B round 2): the time spans (s from the cut's start, merged) of the detector boxes (t0, t1,
    f_lo, f_hi; Emission.meta["boxes"]) that overlap this 20 MHz channel's occupied band by half of the narrower of the
    two: the demodulators decode every PSDU inside them (ofdm_demod.pick_in_spans), the cap applies to the rest."""
    lo, hi = fc - half_hz, fc + half_hz
    out: list[list[float]] = []
    for a, b in sorted((a - t_start, b - t_start) for a, b, f0, f1 in boxes
                       if min(f1, hi) - max(f0, lo) >= 0.5 * min(f1 - f0, hi - lo) - 1e-6):
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [(a, b) for a, b in out]


def verify_emission(ver, em, cand=None):
    """Verifier.verify with the band cut shared between the Wi-Fi verifiers of one source (see band_cut): the
    same carrier loop, first verified result else the lowest bound. Cuts below 20 MSps cannot hold the channel.
    Every result is placed in the source (Verifier.place: event times move by the cut's start time). A verifier with
    `all_channels` (the OFDM generations, phase 6G) tries every 20 MHz channel of the box and reports every one that
    verifies (Verifier.merge_channels): a box over two networks is credited with both. Phase 8F4: one emission of
    verify_emissions (the same loop over many emissions)."""
    import time
    t0 = time.time()
    r = verify_emissions(ver, [em], [cand])[0]
    r.seconds = time.time() - t0
    return r


def verify_emissions(ver, ems: list, cands: list | None = None) -> list:
    """verify_emission of many emissions at once (phase 8F4: the grouped ladder's rounds and the live loop's steps hand a
    Wi-Fi verifier many emissions). Each emission's channels are taken in its centre order exactly as verify_emission
    takes them, in passes: a pass takes every remaining channel of an `all_channels` emission (every one is tried) and
    the next channel of the others; the rows of a pass at one rate go through one Verifier.run_rows call (on the device
    engine a native verify_rows in calls of max_rows rows and MAX_BATCH_BYTES; on the host engine each row alone, the
    exact reference). Results per emission: first verified else the lowest bound (ties keep the earlier channel),
    every verified channel merged with all_channels. `seconds`: the call's time shared equally."""
    import time
    from ..types import StageRow
    t_start = time.time()
    cands = list(cands) if cands is not None else [None] * len(ems)
    every = bool(getattr(ver, "all_channels", False))
    out: list = [None] * len(ems)
    sts = []
    for i, (em, cand) in enumerate(zip(ems, cands)):
        if em.snr_db is not None and em.snr_db < ver.min_snr_db:
            out[i] = ver.skipped(f"SNR {em.snr_db:.0f} dB")
            continue
        sts.append({"i": i, "em": em, "cand": cand, "fcs": list(ver.centres(em, cand)), "k": 0, "best": None, "tried": [],
                    "verified": [], "done": False})
    live = [st for st in sts if st["fcs"]]
    while live:
        rows = []                                                   # (state, iq, fs, ts, fc)
        for st in live:
            while st["k"] < len(st["fcs"]):
                fc = st["fcs"][st["k"]]
                st["k"] += 1
                iq, fs, ts = band_cut(st["em"], fc, ver.bandwidth_hz, ver.oversample)
                if iq is None or fs < getattr(ver, "min_fs", MIN_FS) or len(iq) < 256 or len(iq) < ver.min_duration_s * fs:
                    continue
                rows.append((st, iq, fs, ts, fc))
                if not every:
                    break
        by_fs: dict = {}
        for g in rows:
            by_fs.setdefault(float(g[2]), []).append(g)
        res = {}
        for fs, grp in by_fs.items():
            got = ver.run_rows([g[1] for g in grp], fs,
                               [StageRow(g[0]["em"], g[4], float(g[3] or 0.0), len(g[1]), g[0]["cand"]) for g in grp])
            for g, r in zip(grp, got):
                res[id(g)] = r
        for g in rows:                                              # in each emission's centre order
            st, iq, fs, ts, fc = g
            r = res[id(g)]
            r.attempted = True
            r.handoff.setdefault("fc_hz", fc)
            r.handoff.setdefault("fs_hz", fs)
            if st["em"].meta.get("boxes"):                          # file mode: the detector's boxes on this channel
                r.handoff["box_spans"] = box_spans(st["em"].meta["boxes"], fc, float(ts or 0.0), getattr(ver, "occupied_half_hz", OCCUPIED_HALF_HZ))
            ver.place(r, fc, float(ts or 0.0), len(iq), fs)
            if st["done"]:
                continue
            st["tried"].append(r)
            best = st["best"]
            if best is None or (r.verified and not best.verified) or (
                    r.verified == best.verified and (r.log10_pfa if r.log10_pfa is not None else 0.0)
                    < (best.log10_pfa if best.log10_pfa is not None else 0.0)):
                st["best"] = r
            if r.verified:
                st["verified"].append(r)
                if not every:
                    st["done"] = True
        live = [st for st in live if not st["done"] and st["k"] < len(st["fcs"])]
    for st in sts:
        best = st["best"]
        if len(st["verified"]) > 1:
            best = ver.merge_channels(st["verified"], st["tried"])
        if best is None:
            best = ver.skipped("box narrower than a Wi-Fi channel, or no 20 MHz channel inside it at >= 20 MSps")
        out[st["i"]] = best
    dt = (time.time() - t_start) / max(len(ems), 1)
    for r in out:
        r.seconds = dt
    return out


# ------------------------------------------------------------------------------------------ the front end of a cut (8F4)
# The seven verifiers on the shared front end (the five OFDM generations, NAN / P2P, AWDL) cut the same band (20 MHz,
# oversampling 1) and run the same ppdu.front_end on it. A ladder tries several of them on one cut (a box that could be
# 802.11a/g, n, ac, ax or be, and the two service-discovery ids), and the grouped ladder asks for one waveform at a time
# over every track: the front end is kept per CUT (recent.cut_key: the emission's source and window, the channel, the
# band, the valid length, the stage engine), whichever id runs first computing it. FRONTS_SIZE covers every 20 MHz
# channel of a 2.4 GHz capture (11) and the 5 GHz channels of a 100 MSps look.
FRONTS_SIZE = 16
FRONTS = CutCache(FRONTS_SIZE)
CUT_BANDWIDTH_HZ, CUT_OVERSAMPLE = 20e6, 1.0
FE_ROW_BYTES_FACTOR = 15.0       # device bytes held by a ppdu.front_end call per byte of its rows, the rows included
                                 # (CuPy pool peak on real cuts of the 100 MSps capture, 1-16 rows of 0.02-0.5 s: 12-15)


def front_ends(X, fs: float, rows: list, clock: float = 1.0, bandwidth_hz: float = CUT_BANDWIDTH_HZ) -> list:
    """The shared OFDM front end of every row of a stage call (core.types.StageRow; X an (R, N) array or a sequence of
    rows), each the row's own (a one-row Ppdus). Rows whose cut was searched before are served from FRONTS (a row
    without an emission: from the array-identity cache, cached_front_end); the others go through ppdu.front_end: on the
    device engine one call over the rows of one valid length (at most MAX_BATCH_BYTES of working set, Ppdus.split), on
    the host engine each row alone (the exact reference: NumPy's FFT over several rows is not bit for bit the FFT of
    each row alone). Rows of one cut in a call are computed once. `clock`, `bandwidth_hz`: a half- or quarter-clocked PHY
    and the band its cuts have (core.wifi.clocked); the front end is kept per cut and clock."""
    from ..lte.rows import device_engine
    out: list = [None] * len(rows)
    todo: dict = {}
    keys = []
    for i, row in enumerate(rows):
        ck = cut_key(row, bandwidth_hz, CUT_OVERSAMPLE)
        if ck is not None and clock != 1.0:
            ck = (ck[0], ck[1] + (clock,))
        keys.append(ck)
        if ck is None:
            out[i] = cached_front_end(_valid(X[i], row), fs, clock)
            continue
        hit = FRONTS.get(*ck)
        if hit is not None:
            out[i] = hit
            continue
        todo.setdefault((id(ck[0]),) + ck[1], []).append(i)
    if not todo:
        return out
    lead = [ids[0] for ids in todo.values()]
    if device_engine() and len(lead) > 1:
        from ...stage2_verify.base import MAX_BATCH_BYTES
        lens: dict = {}
        for i in lead:
            lens.setdefault(int(rows[i].n_valid or len(X[i])), []).append(i)
        for n, ids in lens.items():
            per = max(1, int(MAX_BATCH_BYTES // max(n * 8 * FE_ROW_BYTES_FACTOR, 1)))
            for j in range(0, len(ids), per):
                part = ids[j: j + per]
                xp = xp_of(X[part[0]])
                Xg = _valid(X[part[0]], rows[part[0]])[None] if len(part) == 1 else \
                    xp.stack([_valid(X[i], rows[i]) for i in part])
                for i, fe in zip(part, clocked_front_end(Xg, fs, clock).split()):
                    out[i] = fe
    else:
        for i in lead:
            out[i] = clocked_front_end(_valid(X[i], rows[i]), fs, clock)
    for ids in todo.values():
        i0 = ids[0]
        FRONTS.put(keys[i0][0], keys[i0][1], out[i0])
        for i in ids[1:]:
            out[i] = out[i0]
    return out


def _valid(x, row):
    return x if not row.n_valid or len(x) == row.n_valid else x[: row.n_valid]


def verify_many(ver, ems: list, cands: list | None = None) -> list:
    """Verifier.verify_many of a Wi-Fi verifier (phase 8F4): on the device engine verify_emissions over all of them (a
    batch that raises is re-run emission by emission on the host engine and counted: lte.rows.guarded_many); on the
    host engine verify() of each emission (the exact reference)."""
    from ..lte import rows as R
    cands = list(cands) if cands is not None else [None] * len(ems)
    if not R.device_engine() or len(ems) <= 1:
        return [ver.verify(em, c) for em, c in zip(ems, cands)]
    return R.guarded_many(ver, "verify_many", len(ems), lambda: verify_emissions(ver, ems, cands),
                          lambda i: ver.verify(ems[i], cands[i]))


class FrontEndRows:
    """The batched contract of the seven verifiers on the shared OFDM front end (phase 8F4; mixed in before
    core.ble.rows.RowsThroughBatch and Verifier): rows are (emission, 20 MHz channel) cuts; verify_rows takes every row's
    front end from front_ends (kept per cut, shared by the seven ids; batched per length on the device engine) and
    builds each row's result on the host from its own front end (`verify_front`, the waveform's); verify() and
    verify_many() are verify_emission / verify_emissions (the Wi-Fi carrier loop: the band cut shared across the
    emissions of a source, no channel below 20 MSps, the detector boxes' spans in the handoff)."""

    rows_native = True
    row_bytes_factor = FE_ROW_BYTES_FACTOR

    def verify_front(self, fe, fc: float):
        raise NotImplementedError

    def verify(self, em, cand=None):
        return verify_emission(self, em, cand)

    def verify_many(self, ems, cands=None):
        return verify_many(self, ems, cands)

    def verify_rows(self, X, fs, rows):
        return [self.verify_front(fe, row.fc) for fe, row in zip(front_ends(X, fs, rows), rows)]


# ------------------------------------------------------------------------------------------ format checks
GROUPS = {
    "non_ht": (detect.NON_HT,),
    "ht": (detect.HT_MF,),
    "vht": (detect.VHT,),
    "he": (detect.HE_SU, detect.HE_ER_SU, detect.HE_MU, detect.HE_TB, detect.HE_SU_OR_TB, detect.HE_MU_OR_ER_SU),
    "eht": (detect.EHT, detect.EHT_OR_UHR),
}
BITS_A = {"non_ht": 18, "ht": 24, "vht": 25, "he": 27, "eht": 31}
BITS_B = {"non_ht": 9, "ht": 15, "vht": 16, "he": 9, "eht": 10}
CHECKS = {"non_ht": "SERVICE reserved bits 0 after descrambling",
          "ht": "HT-SIG CRC-8, reserved B26 = 1, tail 0",
          "vht": "VHT-SIG-A CRC-8, reserved bits 1, tail 0",
          "he": "RL-SIG, L-SIG LENGTH mod 3 in {1, 2}, HE-SIG-A CRC-4 and tail 0",
          "eht": "RL-SIG, L-SIG LENGTH mod 3 = 0, U-SIG CRC-4, tail 0, PHY version 0, validate bit 1"}


def _h(a):
    return np.asarray(to_host(a))


def passes(fe: ppdu.Ppdus, group: str) -> tuple:
    """(in_class (n,) bool host, passed (n,) bool host) for a format group. Every field from the front end's host
    copy (Ppdus.host / hval: on the device one transfer for all of them, phase 8F4)."""
    if fe.n == 0:
        z = np.zeros(0, dtype=bool)
        return z, z
    f = fe.host("fmt")
    cls = np.isin(f, GROUPS[group])
    if group == "non_ht":
        ok = fe.host("service_ok")
    elif group == "ht":
        ok = fe.hval("ht", "ok")
    elif group == "vht":
        ok = fe.hval("vht", "ok")
    elif group == "he":
        ok = fe.host("crc4_ok") & fe.hval("he", "tail_ok") & (fe.hval("lsig", "length") % 3 != 0)
    elif group == "eht":
        ok = (fe.host("crc4_ok") & fe.hval("usig", "tail_ok") & (fe.hval("usig", "phy_version") == 0)
              & (fe.hval("usig", "validate_u1b25") == 1) & (fe.hval("lsig", "length") % 3 == 0))
    else:
        raise ValueError(group)
    return cls, cls & ok


def format_evidence(fe: ppdu.Ppdus, group: str) -> dict:
    """k PPDUs passing, the two (N, bits) terms of the bound, and the indices of the passing PPDUs."""
    cls, ok = passes(fe, group)
    k = int(ok.sum())
    return {"k": k, "n_class": int(cls.sum()), "n_lsig": int(fe.n_phy), "bits_a": BITS_A[group],
            "bits_b": BITS_B[group], "idx": np.nonzero(ok)[0].tolist(), "idx_class": np.nonzero(cls)[0].tolist()}


def log10_terms(ev: dict) -> tuple:
    """(log10 lambda_A, log10 lambda_B): expected chance passes under the two alternatives."""
    la = math.log10(max(ev["n_lsig"], 1)) - ev["bits_a"] * math.log10(2)
    lb = math.log10(max(ev["n_class"], 1)) - ev["bits_b"] * math.log10(2)
    return la, lb


# ------------------------------------------------------------------------------------------ measurements
def measurements(fe: ppdu.Ppdus, group: str, ev: dict) -> dict:
    """What a verifier reports: counts per format, PHY statistics of the passing PPDUs, the group's fields."""
    out = {"ppdus": int(fe.n), "plateaus": int(fe.n_candidates), "lsig_decodes": int(fe.n_phy),
           "in_class": ev["n_class"], "passed": ev["k"]}
    if fe.n == 0:
        return out
    f = fe.host("fmt")
    out["formats"] = {detect.FORMAT_NAMES[c]: int(n) for c, n in Counter(f.tolist()).most_common()}
    i = np.asarray(ev["idx"], dtype=np.int64)
    if i.size == 0:
        return out
    out["snr_db_median"] = round(float(np.median(fe.host("snr_db")[i])), 1)
    out["cfo_hz_median"] = round(float(np.median(fe.host("cfo_hz")[i])) * fe.clock)
    out["ltf_lag64_median"] = round(float(np.median(fe.host("lag64_corr")[i])), 3)
    out["ltf_compact_median"] = round(float(np.median(fe.host("compact")[i])), 3)
    ts = fe.host("stf_start")[i] / (ppdu.FS * fe.clock)
    out["first_ppdu_s"] = round(float(ts.min()), 6)
    rate = fe.hval("lsig", "rate_mbps")[i]
    if group == "non_ht":
        out["rates_mbps"] = {int(r) if fe.clock == 1.0 else r * fe.clock: int(n) for r, n in Counter(rate.tolist()).most_common()}
    elif group == "ht":
        h = {k: fe.hval("ht", k)[i] for k in fe.ht}
        out["mcs"] = {int(m): int(n) for m, n in Counter(h["mcs"].tolist()).most_common()}
        out["cbw40"] = int(h["cbw40"].sum())
        out["aggregated"] = int(h["aggregation"].sum())
        out["short_gi"] = int(h["short_gi"].sum())
        out["ldpc"] = int(h["ldpc"].sum())
        out["stbc"] = int((h["stbc"] > 0).sum())
    elif group == "vht":
        v = {k: fe.hval("vht", k)[i] for k in fe.vht}
        out["bw_mhz"] = {int(20 << b): int(n) for b, n in Counter(v["bw"].tolist()).most_common()}
        su = v["is_su"]
        out["su"] = int(su.sum())
        out["mcs_su"] = {int(m): int(n) for m, n in Counter(v["su_mcs"][su].tolist()).most_common()}
        out["nsts_su"] = {int(m): int(n) for m, n in Counter(v["nsts"][su].tolist()).most_common()}
        out["group_ids"] = {int(g): int(n) for g, n in Counter(v["group_id"].tolist()).most_common(8)}
        out["n_partial_aids"] = int(len(set(v["partial_aid"][su].tolist())))
    elif group == "he":
        he = {k: fe.hval("he", k)[i] for k in fe.he if k != "crc4_bits"}
        fn = Counter(detect.FORMAT_NAMES[c] for c in f[i])
        out["he_formats"] = dict(fn)
        su = np.isin(f[i], (detect.HE_SU, detect.HE_ER_SU, detect.HE_SU_OR_TB))
        color = np.where(su, he["bss_color"], he["mu_bss_color"])
        out["bss_colors"] = {int(c): int(n) for c, n in Counter(color.tolist()).most_common(8)}
        uldl = np.where(su, he["ul_dl"], he["mu_ul_dl"])
        out["uplink"] = int(uldl.sum())
        out["mcs_su"] = {int(m): int(n) for m, n in Counter(he["mcs"][su].tolist()).most_common()}
        txop = np.where(su, he["txop"], he["mu_txop"])
        out["txop_unspecified"] = int((txop == 127).sum())
    elif group == "eht":
        u = {k: fe.hval("usig", k)[i] for k in fe.usig if k != "crc4_bits"}
        out["bss_colors"] = {int(c): int(n) for c, n in Counter(u["bss_color"].tolist()).most_common(8)}
        out["bw_code"] = {int(b): int(n) for b, n in Counter(u["bw"].tolist()).most_common()}
        out["uplink"] = int(u["ul_dl"].sum())
        out["ppdu_type"] = {int(b): int(n) for b, n in Counter(u["ppdu_type"].tolist()).most_common()}
        out["eht_ppdu"] = {int(b): int(n) for b, n in Counter(u["eht_ppdu"].tolist()).most_common()}
    return out


def handoff(fe: ppdu.Ppdus, ev: dict) -> dict:
    return {"_fe": fe, "ppdus": ev["idx"], "n_class": ev["n_class"]}


__all__ = ["CH_2G4", "CH_5G", "CH_6G", "ALL_CHANNELS", "SET_RULE", "channel_centres", "cached_front_end", "clocked_front_end",
           "clear_cache", "band_cut", "verify_emission", "verify_emissions", "front_ends", "verify_fe", "FRONTS", "CENTRE_RULE", "MIN_BOX_HZ", "GROUPS", "BITS_A", "BITS_B", "CHECKS", "passes", "format_evidence", "log10_terms",
           "measurements", "handoff", "OCCUPIED_HALF_HZ", "ppdu_events", "search_of", "bound_events"]


def log10_poisson_tail(log10_lam: float, k: int) -> float:
    """Union bound on P(>= k chance passes) with log10 of their expected number: (lambda^k / k!), capped at 0
    (the same formula as nacw.stage2_verify.base.log10_poisson_tail)."""
    k = max(int(k), 1)
    return min(0.0, k * log10_lam - math.lgamma(k + 1) / math.log(10))


def bound(ev: dict) -> tuple:
    """(log10_pfa, log10 term A, log10 term B) for the k passing PPDUs of a format (None when k = 0)."""
    if ev["k"] == 0:
        return None, None, None
    la, lb = log10_terms(ev)
    a = log10_poisson_tail(la, ev["k"])
    b = log10_poisson_tail(lb, ev["k"])
    return max(a, b), a, b


# ------------------------------------------------------------------------------------------ events (phase 5F)
OCCUPIED_HALF_HZ = 8.3e6       # a 20 MHz OFDM PPDU's energy: tones +-26 of 312.5 kHz and half a tone (16.6 MHz)


def wide_centre(fc: float, width_hz: float) -> float | None:
    """The centre of the 40, 80 or 160 MHz channel that holds the 20 MHz channel at fc (IEEE 802.11-2020 annex E; 802.11ax for 6 GHz: the pairs are fixed there). None at
    2.4 GHz, where a 40 MHz PPDU may lie to either side, and for 320 MHz, whose two rasters overlap."""
    n = round(width_hz / 20e6)
    if n not in (2, 4, 8):
        return None
    for first, last in ((5180e6, 5320e6), (5500e6, 5720e6), (5745e6, 5885e6), (5955e6, 7115e6)):
        if first - 1e6 <= fc <= last + 1e6:
            k = round((fc - first) / 20e6) // n
            c = first + (k * n + 0.5 * (n - 1)) * 20e6
            return c if c + 0.5 * width_hz <= last + 11e6 else None
    return None


# width of the outermost tones and what lies between them, HT and VHT / HE and EHT
TONES = {20e6: (57 * 312.5e3, 245 * 78.125e3), 40e6: (117 * 312.5e3, 489 * 78.125e3), 80e6: (245 * 312.5e3, 1001 * 78.125e3), 160e6: (501 * 312.5e3, 2025 * 78.125e3)}


def ppdu_bands(fe: ppdu.Ppdus, i, fc: float) -> list:
    """Per PPDU index its (f_lo, f_hi) by the format and the bandwidth field of its SIG (phase 21T: Event.emission), (None, None) where the width or the place is not known; without
    its CFO. A legacy PPDU repeated on several channels (non-HT duplicate) does not say so: it is 16.6 MHz here."""
    f, out, half0 = np.asarray(fe.host("fmt"))[i], [], OCCUPIED_HALF_HZ * fe.clock
    said = {k: np.asarray(fe.hval(src, name))[i].astype(int) for k, src, name in (("ht", "ht", "cbw40"), ("vht", "vht", "bw"), ("he", "he", "bw"), ("mu", "he", "mu_bw"), ("eht", "usig", "bw"))
            if name in (getattr(fe, src, None) or {})}
    for j, x in enumerate(f.tolist()):
        if x in (detect.NON_HT, detect.UNKNOWN):
            out.append((fc - half0, fc + half0))
            continue
        code, new = 0, x not in (detect.HT_MF, detect.HT_GF, detect.VHT)
        if x in (detect.HE_TB, detect.HE_SU_OR_TB, detect.HE_MU_OR_ER_SU):             # a station's part of a triggered PPDU: not the whole of it
            code = 9
        elif x != detect.HE_ER_SU:                                                      # (that one is 20 MHz always)
            code = int(said["ht" if x in (detect.HT_MF, detect.HT_GF) else "vht" if x == detect.VHT else "he" if x == detect.HE_SU else "mu" if x == detect.HE_MU else "eht"][j])
            if x == detect.HE_MU and code > 3:                                          # 80 or 160 MHz with holes
                code = 2 if code < 6 else 3
        w = 20e6 * (1 << code) if code <= 3 else 0.0
        c = fc if w == 20e6 else wide_centre(fc, w)
        half = 0.5 * TONES[w][new] if c is not None else 0.0
        out.append((None, None) if c is None else (c - half, c + half))
    return out


def ppdu_events(fe: ppdu.Ppdus, idx, fc: float, kind: str = "PPDU", bits: float = 0.0, log10_p: float | None = None,
                group=None) -> list:
    """One core.types.Event per PPDU index of the front end (times relative to the band cut, at ppdu.FS): from its
    L-STF start to its end per L-SIG (fe.end: the exact TXTIME of a non-HT PPDU; for HT / VHT / HE / EHT the L-SIG
    duration the standard sets to cover the PPDU, TXTIME rounded up to a 4 us symbol), clipped to the cut; in
    frequency the 20 MHz channel's occupied band around the cut's centre fc + the PPDU's CFO. `stats["ppdu"]` is its
    index in the front end; `emission` its whole band (ppdu_bands)."""
    from ..events import span_event
    if not len(idx):
        return []
    i = np.asarray(idx, dtype=np.int64)
    rate = ppdu.FS * fe.clock
    dur = fe.n_samples / rate
    t0 = np.clip(fe.host("stf_start")[i] / rate, 0.0, dur)
    t1 = np.clip(fe.host("end")[i] / rate, 0.0, dur)
    cfo = fe.host("cfo_hz")[i] * fe.clock
    return [span_event(a, max(b, a), fc + float(c), 2 * OCCUPIED_HALF_HZ * fe.clock, kind, log10_p=log10_p, bits=float(bits),
                       group=group, stats={"ppdu": int(j)}, emission=(a, max(b, a), *(None if x is None else x + float(c) for x in band)))
            for a, b, c, j, band in zip(t0.tolist(), t1.tolist(), cfo.tolist(), i.tolist(), ppdu_bands(fe, i, fc))]


def search_of(ev: dict) -> dict:
    """The size of the whole search behind format_evidence (VerifyResult.search): the N's and bits of the two terms."""
    return {"n_lsig": int(ev["n_lsig"]), "n_class": int(ev["n_class"]), "bits_a": int(ev["bits_a"]),
            "bits_b": int(ev["bits_b"])}


def bound_events(events: list, search: dict) -> float | None:
    """log10 Pfa of a set of passing PPDUs (one event each) of a format: `bound` with k = the PPDUs given and the N's
    of the whole search (search_of), so a track's own PPDUs never escape the penalty of the search. None for none."""
    if not events:
        return None
    return bound({"k": len(events), **search})[0]


def verify_format(iq, fs: float, group: str, what: str, fc: float = 0.0) -> dict:
    """Everything a generation verifier returns for one band: log10_pfa (bound_events over every passing PPDU),
    score, evidence, measurements, handoff, events (one per passing PPDU, see ppdu_events) and search (search_of)."""
    return verify_fe(cached_front_end(iq, fs), group, what, fc)


def verify_fe(fe: ppdu.Ppdus, group: str, what: str, fc: float = 0.0) -> dict:
    """verify_format on a front end already computed (one row: ofdm_verify.front_ends, phase 8F4). Host work only."""
    ev = format_evidence(fe, group)
    search = search_of(ev)
    events = ppdu_events(fe, ev["idx"], fc, log10_p=-ev["bits_a"] * math.log10(2))
    pfa = bound_events(events, search)
    _, a, b = bound({"k": len(events), **search})
    meas = measurements(fe, group, ev)
    if pfa is not None:
        meas["log10_term_noise"] = round(a, 2)
        meas["log10_term_other_wifi"] = round(b, 2)
    if ev["k"]:
        evid = (f"{ev['k']} {what} PPDUs ({CHECKS[group]}) of {ev['n_class']} in class, {fe.n} PPDUs on the channel; "
                f"log10 Pfa {pfa:.1f} (noise {a:.1f}, other Wi-Fi formats {b:.1f})")
    elif fe.n:
        fm = ", ".join(f"{k} {v}" for k, v in meas.get("formats", {}).items())
        evid = f"no {what} PPDU among {fe.n} ({fm}; {ev['n_class']} in class failed {CHECKS[group]})"
    else:
        evid = f"no 802.11 OFDM PPDU ({fe.n_candidates} L-STF plateaus, {fe.n_phy} passed the L-LTF tests)"
    return {"log10_pfa": pfa, "score": float(ev["k"]), "evidence": evid, "measurements": meas,
            "handoff": handoff(fe, ev), "events": events, "search": search}
