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
(+7.24). The CP timing is not a separate statistic (it is counted as a search). Measured: on 200 noise records of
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


def _set_best(st: N.SyncScores, b: int = 0) -> list[dict]:
    """Per set (both, lower, upper): the hypothesis with the largest z-score, its agreement and binomial tail."""
    out = []
    for si in range(N_SETS):
        a = st.agree[b][..., si]                                   # (S, 32, 2)
        n = st.n[:, si]                                            # (32,)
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
    Y = N.ofdm_symbols(fe.z, tm.t0, tm.cfo_hz, n_valid=fe.n_valid)                    # (B, n_sym, 2048)
    if Y.ndim == 2:
        Y = Y[None]
    n_sym = int(Y.shape[1])
    st = N.sync_scores(Y, SHIFTS) if n_sym >= MIN_SYMBOLS else None
    outs = [_search_row(fe, tm, Y, st, b) for b in range(B)]
    return outs[0] if B == 1 else outs


def _search_row(fe: N.Nrsc5Front, tm: N.CpTiming, Y, st, b: int) -> dict:
    n_sym = int(Y.shape[1])
    out = {"ok": False, "n_sym": n_sym, "t0": int(tm.t0[b]), "cfo_hz": float(tm.cfo_hz[b]), "cp_rho": float(tm.rho[b]),
           "cp_peak_ratio": float(tm.peak_ratio[b])}
    if st is None:
        return out
    sets = _set_best(st, b)
    best = min(sets, key=lambda s: s["log10_pfa"])
    Yb = Y[b]
    out.update(ok=True, sets=sets, best=best, _Y=Yb)
    # per sideband at the chosen hypothesis
    i_sh = int(np.flatnonzero(SHIFTS == best["shift"])[0])
    per = {}
    for si, nm in ((1, "lower"), (2, "upper")):
        A = int(round(st.agree[b][i_sh, best["align"], best["flip"], si]))
        nk = int(st.n[best["align"], si])
        tail = N.log10_binom_tail(nk, A) if nk > 0 else 0.0
        per[nm] = {"agree": A, "n": nk, "rate": A / max(nk, 1), "log10_pfa": min(0.0, tail + LOG10_N_HYP)}
    out["per_sideband"] = per
    # system control words (majority over references, each sideband weighted by its agreement margin)
    wts = np.array([max(0.0, 2 * per["lower"]["rate"] - 1)] * 11 + [max(0.0, 2 * per["upper"]["rate"] - 1)] * 11)
    if wts.sum() <= 0:
        wts = np.ones(22)
    words = N.scd_words(Yb, best["shift"], best["align"], best["theta"], best["flip"], weights=wts)
    out["words"] = words
    bc0, n_bc_ok, n_bc = _fit_bc(words)
    psmi, n_psmi = _majority([w.psmi for w in words])
    out.update(bc0=bc0, bc_consistent=n_bc_ok, bc_blocks=n_bc, psmi=psmi, psmi_votes=n_psmi,
               sci=_majority([w.sci for w in words])[0])
    side = N.MP1_REF_SIDE
    for nm, s_ in (("lower", 0), ("upper", 1)):
        po = np.concatenate([w.parity_ok[side == s_] for w in words if w.complete] or [np.zeros(0, bool)])
        per[nm]["parity_ok_rate"] = float(po.mean()) if po.size else None
    # power: reference subcarriers vs the guard-band floor (per FFT bin), then the digital / analog ratio
    xp = xp_of(Yb)
    ref_p = to_host((xp.abs(N.ref_values(Yb, best["shift"])) ** 2).mean(axis=0))          # (22,)
    g = np.r_[np.arange(GUARD_SC[0], GUARD_SC[1]), -np.arange(GUARD_SC[0], GUARD_SC[1])]
    noise_bin = float(to_host((xp.abs(Yb[:, xp.asarray(N.bins(g, best["shift"]))]) ** 2).mean()))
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
    return out


def search_looks(iq, fs: float):
    """First look on VERIFY_WINDOW_S; when it does not verify but its best tail is <= 10^SECOND_LOOK_TAIL and the record
    is longer, a second look on up to SECOND_LOOK_S (both looks are counted in LOG10_N_HYP). Returns
    (search dict, front end, window seconds, looks)."""
    fe = front_end(iq, fs)
    r = search(fe)
    n_in = int(iq.shape[-1])
    win = min(VERIFY_WINDOW_S, n_in / fs)
    if (r.get("ok") and r["best"]["log10_pfa"] > VERIFY_MAX_LOG10_PFA and r["best"]["log10_tail"] <= SECOND_LOOK_TAIL
            and n_in > 1.3 * VERIFY_WINDOW_S * fs):
        fe2 = front_end(iq, fs, max_s=SECOND_LOOK_S)
        r2 = search(fe2)
        if r2.get("ok") and r2["best"]["log10_pfa"] <= r["best"]["log10_pfa"]:
            return r2, fe2, min(SECOND_LOOK_S, n_in / fs), 2
        return r, fe, win, 2
    return r, fe, win, 1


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
                   "(+7.24 in log10); verified at <= -4; 0.35 s first look, 1.5 s second. Measured: best tail on 200 "
                   "noise records 10^-5.65, on 478 non-HD FM channel-looks of six real captures 10^-6.19 (bound >= +1.05)")
    sources = ("NRSC-5-E / SY_IDD_1011s rev H (3.5, 5.2, 11.2, 11.3, 12.2, 12.3, 13.2, 14.2.2)",
               "theori-io/nrsc5 acquire.c, sync.c, defines.h", "argilo/gr-nrsc5 l1_fm_encoder_impl.cc")

    evidence_form = "window"            # one agreement count over the OFDM symbols of the analysed window
    occupied_hz = CHANNEL_HZ

    def bound_events(self, events, search):
        """log10 P(Bin(n, 1/2) >= agreements) of the best hypothesis (the window event's stats) x the hypotheses of the
        whole search (search["log10_hyp"] = LOG10_N_HYP), capped at 0; None without the window event."""
        w = [e for e in events if e.window and "agree" in e.stats]
        if not w:
            return None
        n, a = int(w[0].stats["n"]), int(w[0].stats["agree"])
        tail = N.log10_binom_tail(n, a) if n > 0 else 0.0
        return min(0.0, tail + float(search.get("log10_hyp", LOG10_N_HYP)))

    def verify_iq(self, iq, fs, fc):
        r, fe, window, looks = search_looks(iq, fs)
        if not r.get("ok"):
            return self.result(None, evidence=f"too short for the sync search ({r.get('n_sym', 0)} OFDM symbols)",
                               measurements={"ofdm_symbols": r.get("n_sym", 0)}, search={"window_s": window})
        best, per = r["best"], r["per_sideband"]
        events = [self.window_event(fc, 0.0, window, stats={"agree": int(best["agree"]), "n": int(best["n"]), "set": best["set"]})]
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
