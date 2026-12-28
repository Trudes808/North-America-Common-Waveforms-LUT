"""HD Radio FM (NRSC-5 hybrid / extended hybrid), signature: the digital sidebands' OFDM symbol timing and the DBPSK
system control data sequence on their reference subcarriers.

Stage-2 verifier (conventions in nacw/stage2_verify/base.py; reference implementation bluetooth_le.py). The engine is
nacw/core/dsp/nrsc5.py (constants and their two sources are listed there):

  front_end(iq, fs)   the first VERIFY_WINDOW_S = 0.35 s (3.8 L1 blocks) of the cut, Fourier-resampled once to
                      744187.5 Sa/s keeping only 120 <= |f| <= 210 kHz (the PM sidebands: the analog host is kept out),
                      conjugated (1011s 14.2.2: the RF spectrum is inverted, so the standard's LOWER sideband is the
                      RF-upper one); host and sideband powers from the same spectrum
  search(fe)          (1) cyclic-prefix timing: z[n] z*[n + 2048] folded modulo the 2160-sample symbol over the window,
                      weighted by the pulse ramps (sin x cos over 112 lags): symbol start and fractional CFO;
                      (2) OFDM symbols (pulse folded, 2048-point FFT); (3) on the 22 MP1 reference subcarriers
                      (+-356 .. +-546, every 19th), hard DBPSK decisions sign Re(D e^-j theta), D = Y_s conj(Y_s-1),
                      theta from sum D^2 (blind to the signs), compared with the known transitions of the system
                      control sequence (sync 0110010 / Sync3 / RSID / Sync2 / Sync1:0, r7 = r8, r12 ^ r13 = RSID1 ^
                      RSID0: 15 checks per block and reference) at every integer CFO shift (+-10 subcarriers =
                      +-3.6 kHz) x block alignment (32) x theta polarity (2), for both sidebands together and for each
                      alone; (4) at the best hypothesis: the 32-bit words per block -> block count, PSMI, parities.
                      Batched: the array work runs on (B, N) at once; `search` returns a dict per row
  search_looks(iq,fs) the first look on 0.35 s; when it does not verify but came close (best tail <= 10^-4.5) and the
                      record is longer, a second look on up to 1.5 s (weak stations: KLBJ in the OTA stress capture)
  VERIFIER            HdRadioFmVerifier: verified when the agreement count is too high for chance

Evidence form (phase 5F): "window". The agreement count is one statistic over every OFDM symbol of the analysed window
(0.35 s, or 1.5 s on a second look) at the hypothesis chosen on that whole window: one window event over the analysed
time (search["window_s"]) spanning both sidebands' outer edges (+-199 kHz around the station), its agreements /
checks in stats; bound_events gives the binomial tail x the hypotheses of the whole search.

False alarm: under circular noise the decisions are independent fair coins (differential phases of independent
uniform phases are independent and uniform; theta from sum D^2 does not see the signs), so the agreement count of one
hypothesis is Binomial(n, 1/2). log10_pfa = log10 P(Bin(n, 1/2) >= A) + log10(2160 x 21 x 32 x 2 x 3 x 2): every
symbol timing the CP stage could have picked (2160), integer CFO shift (21), block alignment (32), theta polarity (2),
sideband set (both / lower / upper: 3) and look (2, counted whether the second look ran or not), 1.7 x 10^7 hypotheses
(+7.24). Phase 17V: that holds for noise only. All 22 references carry one word and every block repeats most of it, so
a structured signal's decisions are not n coins. Noise repeated with the block period verified in 30 of 44 trials: the
bound is therefore the weaker of the binomial one and of one that takes all blocks as one (structure_tails "blocks",
bound_events). A signal on NRSC-5's own symbols and reference subcarriers with ANOTHER word on them (a station's reversed in
time: 60 to 89 % agreement, "10^-160") is not excluded: with the references as one coin the known word is worth 15 bits a
block ("refs", reported, log10_tail_refs), more than 0.137 s of a 491 MSps look can give, and nothing on the air is known
to be such a signal. The CP timing is not a separate statistic (it is counted as a search). Measured: on 200 noise records of
0.35 s the best binomial tail was 10^-5.65 at most (median 10^-3.2): log10_pfa stayed at its cap of 0 on all of them;
on the other registered waveforms' frames at 20 dB moved onto the channel (3 each) log10_pfa stayed 0 (or the record
was too short to search); on the FM raster channels without HD sidebands of the six Austin looks (2026-11-10 sweep and
OTA, 478 channel-looks, first look) the strongest tail was 10^-6.19 (log10_pfa >= +1.05); none verified.
Sources: SY_IDD_1011s rev H (3.5, 5.2, 11.2-11.3, 12.2-12.3, 13.2, 14.2.2), nrsc5 (acquire.c, sync.c, defines.h),
gr-nrsc5 (l1_fm_encoder_impl.cc).
"""
from __future__ import annotations

import math

import numpy as np

from ...core.backend import to_host, xp_of
from ...core.dsp import nrsc5 as N
from ...core.extent import STANDARD, STRETCH, Extent
from ..base import VERIFY_MAX_LOG10_PFA, Verifier

WAVEFORM_ID = "hd_radio_fm"

VERIFY_WINDOW_S = 0.35               # first look
SECOND_LOOK_S = 1.5                  # second look (the whole record up to this), only when the first came close
SECOND_LOOK_TAIL = -4.5              # ... i.e. its best binomial tail was <= 10^-4.5 (noise: median 10^-3.2)
SHIFT_MAX = 10                       # integer CFO search, subcarriers (+-3.63 kHz)
SHIFTS = np.arange(-SHIFT_MAX, SHIFT_MAX + 1)
N_TIMING = N.NSYM
N_ALIGN = N.BLKSZ
N_POLARITY = 2
N_SETS = 3
N_LOOKS = 2                          # every bound counts both looks (union bound), whether the second ran or not
LOG10_N_HYP = math.log10(N_TIMING * len(SHIFTS) * N_ALIGN * N_POLARITY * N_SETS * N_LOOKS)
SET_NAMES = ("both", "lower", "upper")          # the standard's sidebands; RF: lower = above the carrier
RF_NAME = {"lower": "rf_upper", "upper": "rf_lower"}
GUARD_SC = (560, 576)                # |subcarrier| range of the guard bins used for the noise floor (inside the kept band)
MIN_SYMBOLS = 40
CHANNEL_HZ = 2 * 199e3              # an event's band: the two PM sidebands' outer edges (+-198.4 kHz) around the station


def front_end(iq, fs: float, max_s: float | None = VERIFY_WINDOW_S) -> N.Nrsc5Front:
    """Resample to 744187.5 Sa/s keeping the PM sidebands, conjugate (nacw.core.dsp.nrsc5.front_end)."""
    return N.front_end(iq, fs, max_s=max_s)


def _checks(st: N.SyncScores, b: int):
    """(32, 3) checks per alignment and set of row b: the call's (one emission) or the row's own (rows of a batch)."""
    return st.n if st.n.ndim == 2 else st.n[b]


def log10_sign_flip_tail(s) -> float:
    """log10 of the bound on P(sum_u e_u |s_u| >= sum_u s_u) for independent fair signs e_u: min over l > 0 of prod_u
    cosh(l |s_u|) exp(-l sum s_u) (Chernoff). The units' magnitudes are taken as they are, whatever made them."""
    s = np.asarray(s, dtype=np.float64).reshape(-1)
    s = s[s != 0]
    t = float(s.sum())
    if t <= 0:
        return 0.0
    lam = np.geomspace(1e-3, 8.0, 200) / float(np.abs(s).max())
    lam = np.concatenate([lam, lam * 100.0])
    x = lam[:, None] * np.abs(s)[None, :]
    return min(0.0, float(((np.logaddexp(x, -x) - math.log(2.0)).sum(axis=1) - lam * t).min()) / math.log(10))


def structure_tails(soft, align: int, which: str) -> dict:
    """The agreement at the chosen hypothesis when the decisions are not n fair coins (phase 17V). The binomial tail takes
    every decision as independent of every other; a structured signal breaks that in two ways:
      "refs"    all reference subcarriers carry one word (what HD Radio does by design, and any signal of its kind): the 22
                decisions of one symbol are one, and only the rows of the blocks are independent;
      "blocks"  the signal repeats with the block period of 92.9 ms (noise repeated periodically, a looped transmitter): the
                blocks are one, and only the rows x references are.
    Each: the agreements minus disagreements summed over what is one, and the chance that fair signs of these sums reach
    the total (log10_sign_flip_tail). soft: (n_sym - 1, 22) transition decisions (positive: no flip), the polarity applied."""
    P, Q = N._pattern_host(tuple(int(v) for v in N.MP1_REF_RSID))
    side = {"both": np.ones(len(N.MP1_REF_SIDE), dtype=bool), "lower": np.asarray(N.MP1_REF_SIDE) == 0, "upper": np.asarray(N.MP1_REF_SIDE) == 1}[which]
    h = np.where(np.asarray(soft) < 0, -1.0, 1.0)
    q = (1 + np.arange(len(h)) - int(align)) % N.BLKSZ
    c1, c2 = (P[q] * h)[:, side], (Q[q[:-1]] * h[:-1] * h[1:])[:, side]
    by_row = [np.stack([c[r == i].sum(axis=0) for i in range(N.BLKSZ)]) for c, r in ((c1, q), (c2, q[:-1]))]
    return {"refs": log10_sign_flip_tail(np.concatenate([c1.sum(axis=1), c2.sum(axis=1)])),
            "blocks": log10_sign_flip_tail(np.concatenate(by_row))}


def _set_best(st: N.SyncScores, b: int = 0) -> list[dict]:
    """Per set (both, lower, upper): the hypothesis with the largest z-score, its agreement and binomial tail."""
    out = []
    for si in range(N_SETS):
        a = st.agree[b][..., si]                                   # (S, 32, 2)
        n = _checks(st, b)[:, si]                                  # (32,)
        nn = np.maximum(n, 1.0)[None, :, None]
        z = (2 * a - nn) / np.sqrt(nn)
        i = np.unravel_index(int(np.argmax(z)), z.shape)
        A, nk = int(round(a[i])), int(n[i[1]])
        tail = N.log10_binom_tail(nk, A) if nk > 0 else 0.0
        out.append({"set": SET_NAMES[si], "shift": int(st.shifts[i[0]]), "align": int(i[1]), "flip": int(i[2]),
                    "agree": A, "n": nk, "z": float(z[i]), "log10_tail": tail,
                    "log10_pfa": min(0.0, tail + LOG10_N_HYP), "theta": float(st.theta[b, i[0]])})
    return out


def _fit_bc(words) -> tuple[int | None, int, int]:
    """BC of the first word under the rule BC(block i) = BC0 + i mod 16, chosen by the most blocks whose majority BC
    agrees; (BC0, agreeing blocks, blocks with a BC)."""
    have = [(i, w.bc) for i, w in enumerate(words) if w.bc is not None]
    if not have:
        return None, 0, 0
    votes = np.zeros(16, dtype=int)
    for i, bc in have:
        votes[(bc - i) % 16] += 1
    bc0 = int(np.argmax(votes))
    return bc0, int(votes[bc0]), len(have)


def _majority(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return None, 0
    u, c = np.unique(vals, return_counts=True)
    return int(u[np.argmax(c)]), int(c.max())


def search(fe: N.Nrsc5Front):
    """CP timing, OFDM symbols, reference-subcarrier sync over every shift x alignment x polarity x set (array work on
    the whole batch at once), then per row the best hypothesis, the system control words and the powers. Returns one
    host dict for a single emission (fe.z of one row), a list of dicts for a batch; `_Y` holds the row's symbol grids."""
    B = int(fe.z.shape[0]) if fe.z.ndim == 2 else 1
    try:
        tm = N.cp_timing(fe.z, fe.n_valid)
    except ValueError:
        outs = [{"ok": False, "n_sym": 0} for _ in range(B)]
        return outs[0] if B == 1 else outs
    if B == 1:                         # one emission: the computation it always had
        Y = N.ofdm_symbols(fe.z, tm.t0, tm.cfo_hz, n_valid=fe.n_valid)                # (1, n_sym, 2048)
        if Y.ndim == 2:
            Y = Y[None]
        n_rows = np.array([int(Y.shape[1])], dtype=np.int64)
        st = N.sync_scores(Y, SHIFTS) if n_rows[0] >= MIN_SYMBOLS else None
    else:                              # rows of a batch (phase 8F3): every row on its own symbols, as alone
        Y, n_rows = N.ofdm_symbols(fe.z, tm.t0, tm.cfo_hz, n_valid=fe.n_valid, per_row=True)
        st = N.sync_scores(Y, SHIFTS, n_sym=n_rows) if (n_rows >= MIN_SYMBOLS).any() else None
    outs = [_search_row(fe, tm, Y, st, b, int(n_rows[b])) for b in range(B)]
    _row_reads(outs, Y, fe)
    return outs[0] if B == 1 else outs


_GUARD = np.r_[np.arange(GUARD_SC[0], GUARD_SC[1]), -np.arange(GUARD_SC[0], GUARD_SC[1])]


def _search_row(fe: N.Nrsc5Front, tm: N.CpTiming, Y, st, b: int, n_sym: int) -> dict:
    """Row b's search up to the hypothesis (st: the call's scores); the system control words and powers are finished by
    _row_reads with every row's values in one transfer."""
    out = {"ok": False, "n_sym": n_sym, "t0": int(tm.t0[b]), "cfo_hz": float(tm.cfo_hz[b]), "cp_rho": float(tm.rho[b]),
           "cp_peak_ratio": float(tm.peak_ratio[b])}
    if st is None or n_sym < MIN_SYMBOLS:
        return out
    sets = _set_best(st, b)
    best = min(sets, key=lambda s: s["log10_pfa"])
    Yb = Y[b] if n_sym == int(Y.shape[1]) else Y[b, :n_sym]
    out.update(ok=True, sets=sets, best=best, _Y=Yb, _b=b)
    # per sideband at the chosen hypothesis
    i_sh = int(np.flatnonzero(SHIFTS == best["shift"])[0])
    per = {}
    for si, nm in ((1, "lower"), (2, "upper")):
        A = int(round(st.agree[b][i_sh, best["align"], best["flip"], si]))
        nk = int(_checks(st, b)[best["align"], si])
        tail = N.log10_binom_tail(nk, A) if nk > 0 else 0.0
        per[nm] = {"agree": A, "n": nk, "rate": A / max(nk, 1), "log10_pfa": min(0.0, tail + LOG10_N_HYP)}
    out["per_sideband"] = per
    return out


def _row_reads(outs: list[dict], Y, fe: N.Nrsc5Front) -> None:
    """Finish every searched row (phase 8F3: one transfer for the call instead of three reads per row): the soft
    transitions of the system control words at the row's hypothesis, its reference powers and its guard-band floor,
    each computed on the row's own symbols with the arithmetic of the single-row path, then _finish_row on the host."""
    rows = [o for o in outs if o.get("ok")]
    if not rows:
        return
    xp = xp_of(Y)
    parts = []
    for o in rows:
        Yb, best = o["_Y"], o["best"]
        soft = N.scd_transitions_dev(Yb, best["shift"], best["theta"], best["flip"])          # (n_sym - 1, 22)
        ref_p = (xp.abs(N.ref_values(Yb, best["shift"])) ** 2).mean(axis=0)                  # (22,)
        noise = (xp.abs(Yb[:, xp.asarray(N.bins(_GUARD, best["shift"]))]) ** 2).mean()
        parts += [soft.astype(xp.float64).reshape(-1), ref_p.astype(xp.float64).reshape(-1),
                  noise.astype(xp.float64).reshape(1)]
    host = to_host(xp.concatenate(parts))
    i = 0
    for o in rows:
        L = (int(o["_Y"].shape[0]) - 1) * 22
        # the reference powers back to float32 (exact): their per-sideband means are taken as the single-row path took them
        _finish_row(o, fe, host[i: i + L].reshape(-1, 22), host[i + L: i + L + 22].astype(np.float32), float(host[i + L + 22]))
        i += L + 23


def _finish_row(out: dict, fe: N.Nrsc5Front, soft, ref_p, noise_bin: float) -> None:
    """System control words, parities and powers of one searched row from its host values: soft transitions (n_sym - 1,
    22) float64, reference powers (22,), guard-band floor per bin (the row's front-end powers from fe)."""
    b, best, per = int(out.pop("_b")), out["best"], out["per_sideband"]
    # system control words (majority over references, each sideband weighted by its agreement margin)
    wts = np.array([max(0.0, 2 * per["lower"]["rate"] - 1)] * 11 + [max(0.0, 2 * per["upper"]["rate"] - 1)] * 11)
    if wts.sum() <= 0:
        wts = np.ones(22)
    words = N.scd_words(out["_Y"], best["shift"], best["align"], best["theta"], best["flip"], weights=wts, soft=soft)
    out["words"] = words
    out["structure"] = structure_tails(soft, best["align"], best["set"])
    bc0, n_bc_ok, n_bc = _fit_bc(words)
    psmi, n_psmi = _majority([w.psmi for w in words])
    out.update(bc0=bc0, bc_consistent=n_bc_ok, bc_blocks=n_bc, psmi=psmi, psmi_votes=n_psmi,
               sci=_majority([w.sci for w in words])[0])
    side = N.MP1_REF_SIDE
    for nm, s_ in (("lower", 0), ("upper", 1)):
        po = np.concatenate([w.parity_ok[side == s_] for w in words if w.complete] or [np.zeros(0, bool)])
        per[nm]["parity_ok_rate"] = float(po.mean()) if po.size else None
    # power: reference subcarriers vs the guard-band floor (per FFT bin), then the digital / analog ratio
    for nm, s_ in (("lower", 0), ("upper", 1)):
        ps = float(ref_p[side == s_].mean())
        per[nm]["snr_db"] = round(10 * math.log10(max(ps - noise_bin, 1e-30) / max(noise_bin, 1e-30)), 1)
    n0 = noise_bin / (N.NFFT * N.FS)                                                       # noise power per Hz
    bw_sb = N.SIDEBAND_EDGES_HZ[1] - N.SIDEBAND_EDGES_HZ[0]
    dig = sum(max(float(fe.band_power[b, i]) - n0 * bw_sb, 0.0) for i in (0, 1))
    host = max(float(fe.host_power[b]) - n0 * 2 * N.HOST_BAND_HZ, 1e-30)
    out["digital_to_analog_db"] = round(10 * math.log10(max(dig, 1e-30) / host), 1) if dig > 0 else None
    out["sideband_power_db"] = [round(10 * math.log10(max(float(v), 1e-30)), 1) for v in fe.band_power[b]]
    out["noise_bin"] = noise_bin


def search_looks(iq, fs: float):
    """First look on VERIFY_WINDOW_S; when it does not verify but its best tail is <= 10^SECOND_LOOK_TAIL and the record
    is longer, a second look on up to SECOND_LOOK_S (both looks are counted in LOG10_N_HYP). Returns
    (search dict, front end, window seconds, looks)."""
    return search_looks_rows([iq], fs, [int(iq.shape[-1])])[0]


def _look_bound(r: dict) -> float:
    """The bound of one look (bound_events): the binomial tail or the one with the blocks as one, whichever is weaker."""
    return min(0.0, max(r["best"]["log10_tail"], r["structure"]["blocks"]) + LOG10_N_HYP)


def _looked(X, fs: float, ids: list, n_of: dict, max_s: float) -> dict:
    """{row: (search dict, front end)} of the rows `ids` on their first min(n, max_s fs) samples: one front end and one
    search per length (rows of one length share them; a row's result is its own, search() on a batch)."""
    from ...core.ble.rows import stack_rows
    cap = int(max_s * fs)
    by: dict = {}
    for i in ids:
        by.setdefault(min(int(n_of[i]), cap), []).append(i)
    out = {}
    for n, grp in by.items():
        fe = front_end(stack_rows(X, grp, n), fs, max_s=max_s)
        rs = search(fe)
        for i, r in zip(grp, rs if isinstance(rs, list) else [rs]):
            out[i] = (r, fe)
    return out


def search_looks_rows(X, fs: float, n_valid: list) -> list:
    """search_looks of every row of X (rows of a batched call, row r's samples X[r][:n_valid[r]]): the first looks of
    all rows, then the second looks of the rows that need one, each grouped by length (phase 8F3). [(search dict, front
    end, window seconds, looks)] in row order; each row's as search_looks on that row alone."""
    R = len(n_valid)
    n_of = {i: int(n_valid[i]) for i in range(R)}
    first = _looked(X, fs, list(range(R)), n_of, VERIFY_WINDOW_S)
    again = [i for i in range(R) if (first[i][0].get("ok") and _look_bound(first[i][0]) > VERIFY_MAX_LOG10_PFA
                                    and first[i][0]["best"]["log10_tail"] <= SECOND_LOOK_TAIL
                                    and n_of[i] > 1.3 * VERIFY_WINDOW_S * fs)]
    second = _looked(X, fs, again, n_of, SECOND_LOOK_S) if again else {}
    out = []
    for i in range(R):
        r, fe = first[i]
        win = min(VERIFY_WINDOW_S, n_of[i] / fs)
        if i not in second:
            out.append((r, fe, win, 1))
            continue
        r2, fe2 = second[i]
        if r2.get("ok") and _look_bound(r2) <= _look_bound(r):
            out.append((r2, fe2, min(SECOND_LOOK_S, n_of[i] / fs), 2))
        else:
            out.append((r, fe, win, 2))
    return out


class HdRadioFmVerifier(Verifier):
    """NRSC-5 digital sidebands of an FM station (200 kHz raster from 87.9 MHz): OFDM timing + reference sync."""

    waveform_id = WAVEFORM_ID
    name = "HD Radio FM (NRSC-5 IBOC digital sidebands)"
    bandwidth_hz = 420e3
    oversample = 1.75
    centre_rule = "raster:200e3:87.9e6"
    min_snr_db = 0.0
    min_duration_s = 0.12
    cost = 2.0
    signature = ("NRSC-5 OFDM at 744187.5 Sa/s (FFT 2048, CP 112, symbol 2.9025 ms) in both PM sidebands (+-129.4 .. "
                 "198.4 kHz, host kept out); DBPSK system control sequence on the 22 reference subcarriers "
                 "(+-356 .. +-546 every 19th): sync 0110010 / Sync3 / RSID / Sync2 / Sync1:0 and two parity pairs, "
                 "15 checks per L1 block and reference, every 32-symbol block alignment; block count, PSMI, parities")
    false_alarm = ("hard DBPSK decisions are fair coins under noise: Binomial(n, 1/2) tail of the agreement count x "
                   "2160 timings x 21 integer CFO shifts x 32 block alignments x 2 polarities x 3 sideband sets x 2 looks "
                   "(+7.24 in log10); the weaker of that and of the same with all blocks of the window as one "
                   "(sign-flip tail); verified at <= -4; 0.35 s first look, 1.5 s second. Measured: best tail on 200 "
                   "noise records 10^-5.65, on 478 non-HD FM channel-looks of six real captures 10^-6.19 (bound >= +1.05)")
    sources = ("NRSC-5-E / SY_IDD_1011s rev H (3.5, 5.2, 11.2, 11.3, 12.2, 12.3, 13.2, 14.2.2)",
               "theori-io/nrsc5 acquire.c, sync.c, defines.h", "argilo/gr-nrsc5 l1_fm_encoder_impl.cc")

    evidence_form = "window"            # one agreement count over the OFDM symbols of the analysed window
    extent = Extent(STANDARD, 396.8e3, "NRSC-5-D: subcarriers to +-546 of 363.4 Hz about the station", STRETCH, "a station is on all the time")
    occupied_hz = CHANNEL_HZ

    def bound_events(self, events, search):
        """log10 P(Bin(n, 1/2) >= agreements) of the best hypothesis (the window event's stats) x the hypotheses of the
        whole search (search["log10_hyp"] = LOG10_N_HYP), capped at 0; None without the window event. Phase 17V: the
        weaker of this and of the tail of a signal that repeats with the block period (structure_tails, "blocks")."""
        w = [e for e in events if e.window and "agree" in e.stats]
        if not w:
            return None
        n, a = int(w[0].stats["n"]), int(w[0].stats["agree"])
        tail = N.log10_binom_tail(n, a) if n > 0 else 0.0
        hyp, st = float(search.get("log10_hyp", LOG10_N_HYP)), w[0].stats
        return min(0.0, max(tail, float(st.get("blocks", -math.inf))) + hyp)

    # phase 8F3: the batched contract, native. A call's rows are searched together (search_looks_rows: one front end and
    # one search per row length for the first looks, then for the second looks); each row's result is that of the row
    # alone (search: every row on its own OFDM symbols, nrsc5.ofdm_symbols(per_row=True)). verify_iq is the one-row case.
    rows_native = True
    row_bytes_factor = 3.0            # pool peak of one call / its rows' bytes: 2.1 / 2.4 at 1 / 4 rows of 1 s (the
                                      # first look reads 0.35 s of each row; phase 8F3)

    def verify_rows(self, X, fs, rows):
        nv = [int(row.n_valid or len(X[i])) for i, row in enumerate(rows)]
        return [self._result(fc, *looked) for fc, looked in zip([row.fc for row in rows], search_looks_rows(X, fs, nv))]

    def verify_iq(self, iq, fs, fc):
        return self._result(fc, *search_looks(iq, fs))

    def _result(self, fc, r, fe, window, looks):
        """The VerifyResult of one row's looks (search_looks)."""
        if not r.get("ok"):
            return self.result(None, evidence=f"too short for the sync search ({r.get('n_sym', 0)} OFDM symbols)",
                               measurements={"ofdm_symbols": r.get("n_sym", 0)}, search={"window_s": window})
        best, per = r["best"], r["per_sideband"]
        events = [self.window_event(fc, 0.0, window, stats={"agree": int(best["agree"]), "n": int(best["n"]), "set": best["set"],
                                                                 **{k: round(v, 2) for k, v in r["structure"].items()}})]
        size = {"log10_hyp": LOG10_N_HYP, "window_s": window}
        pfa = self.bound_events(events, size)
        cfo_z = r["cfo_hz"] + best["shift"] * N.DF
        psmi = r["psmi"]
        mode = N.PSMI_NAMES.get(psmi, f"PSMI {psmi}") if psmi is not None else None
        bcs = [w.bc for w in r["words"]]
        meas = {
            "carrier_offset_hz": round(-cfo_z, 1),                    # RF (z is conjugated)
            "symbol_start_s": round(r["t0"] / fe.fs, 7), "ofdm_symbols": r["n_sym"], "window_s": round(window, 3), "looks": looks,
            "cp_correlation": round(r["cp_rho"], 3), "cp_peak_ratio": round(r["cp_peak_ratio"], 1),
            "integer_shift": best["shift"], "block_alignment": best["align"], "best_set": best["set"],
            "agreements": f"{best['agree']}/{best['n']}", "service_mode": mode, "psmi": psmi,
            "psmi_votes": r["psmi_votes"], "block_counts": bcs, "bc_consistent_blocks": f"{r['bc_consistent']}/{r['bc_blocks']}",
            "sci": r["sci"], "digital_to_analog_db": r["digital_to_analog_db"],
            "sideband_power_db_rf_upper_lower": r["sideband_power_db"],
            "log10_tail_refs": round(r["structure"]["refs"], 1), "log10_tail_blocks": round(r["structure"]["blocks"], 1),
            "log10_pfa_both": round(r["sets"][0]["log10_pfa"], 1),
        }
        side_ok = {}
        for nm in ("lower", "upper"):
            p = per[nm]
            side_ok[nm] = p["log10_pfa"] <= VERIFY_MAX_LOG10_PFA
            meas[f"sideband_{RF_NAME[nm]}"] = {"standard_sideband": nm, "verified": bool(side_ok[nm]),
                                               "agreements": f"{p['agree']}/{p['n']}", "log10_pfa": round(p["log10_pfa"], 1),
                                               "snr_db": p.get("snr_db"), "parity_ok_rate": p.get("parity_ok_rate")}
        sides = [RF_NAME[nm].replace("rf_", "RF-") for nm in ("lower", "upper") if side_ok[nm]]
        ev = (f"NRSC-5 reference sync {best['agree']}/{best['n']} checks ({best['set']}), shift {best['shift']:+d}, "
              f"sidebands verified: {', '.join(sides) if sides else 'none alone'}; {mode or 'PSMI not read'}, "
              f"BC {bcs[:6]}, D/A {r['digital_to_analog_db']} dB, {window:.2f} s, log10 Pfa {pfa:.1f}")
        handoff = {"t0": r["t0"], "cfo_hz": r["cfo_hz"], "shift": best["shift"], "align": best["align"],
                   "flip": best["flip"], "theta": best["theta"], "fs_z": fe.fs, "psmi": psmi, "bc0": r["bc0"],
                   "side_rate": [per["lower"]["rate"], per["upper"]["rate"]],
                   "sides_verified": [bool(side_ok["lower"]), bool(side_ok["upper"])],
                   "n_hypotheses_log10": LOG10_N_HYP}
        return self.result(pfa, score=-pfa, evidence=ev, measurements=meas, handoff=handoff, events=events, search=size)


VERIFIER = HdRadioFmVerifier()
