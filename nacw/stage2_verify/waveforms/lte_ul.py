"""LTE uplink (SC-FDMA), signature: PUSCH DM-RS, a Zadoff-Chu base sequence on all the allocated subcarriers in
symbol 3 of both slots of a 1 ms subframe, at 15 kHz with the LTE cyclic prefix.

Stage-2 verifier (see nacw/stage2_verify/base.py for the conventions); the engine is nacw.core.lte.uplink_rx and the
LTE sequences / pair logic nacw.core.lte.uplink:

  cut(em)             the detector box plus a margin of max(25 %, 360 kHz) on each side (the noise floor and the
                      allocation edges need quiet subcarriers), at most MAX_CANON_SAMPLES of canonical samples long
                      (the whole second for boxes up to 7 MHz)
  search(iq, fs, fc, band_hz, pci_hint)
                      active segments (180 kHz sub-bands above the noise floor, 0.5 ms smoothing; the 24 strongest,
                      <= 8 ms each), per segment the CP timing and grid offset at 15 kHz (van de Beek over the 0.5 ms
                      pattern 160 / 144 Ts: the measured grid offset includes the LTE half-subcarrier shift), the
                      symbol grid, allocation hypotheses from the occupied subcarriers (widths 12 x 2^a 3^b 5^c), the
                      DM-RS test of every symbol against the 30 groups x v of that width (60 labels; Rayleigh-randomised
                      phases, IDFT, energy window: exact Beta null), and the pairs one slot apart (uplink.pusch_bound)
  VERIFIER            LteUlVerifier: verified when the bound is <= 1e-4

Events (phase 5F): one per slot pair that enters the bound (uplink.pair_records): its subframe (3 symbols before the
first DM-RS to 3 symbols after the second, from the segment's CP timing) and its allocation's own subcarriers (both
slots, absolute frequency); stats = the pair's group statistics X_u, its group-hopping statistic and DM-RS times, the
bound of any set of them is uplink.pairs_bound with the size of the whole search (pairs, hypothesis counts, hinted
groups) in `search`; log10_p = the pair's own per-subframe p (its own hypotheses counted).

File mode (em.meta["spans"], the track's own time in the source, set by the pipeline when it labels a track from its own
evidence): the cut is the same, but the active segments are taken only inside those spans (uplink_rx.cut_spans,
find_segments), so the segment selection, the CP timing and the pair search run on the track's own time and the bound
counts the pairs tested there. Without spans (live loop, tests, `nacw decode`) the whole cut is searched.

What separates it from a chirp or an FM carrier, whose spectrum in one symbol can be a Zadoff-Chu sequence (phase 17V: 24
of 792 trials verified): the cyclic prefix of all 14 symbols and data, not more sequences, in the 12 symbols around the
two DM-RS (uplink.add_structure_evidence); the bound is the weaker of the two, and only a pair that passes both counts.

What separates it from nr_ul (and from every downlink): two DM-RS symbols exactly 7 symbols (0.5 ms) apart, each on
its own significant (p <= 1e-3 with its hypotheses counted) and holding at least 1/4 of the pair's mean evidence;
full-band (the two combs within a factor 4 of each other, and no twin peak half the taps away: an NR DM-RS / SRS comb
has one), LTE base sequences of the allocation's own length (the length-12 / 24 tables differ from NR's); the
symbols next to each DM-RS not carrying the same group (PUCCH formats 1 / 2 and NR PUCCH format 1 carry a base
sequence in every symbol: counted as `pucch_like`, not claimed). Known residual ambiguity: an NR PUCCH format 3 / 4
of 14 symbols without frequency hopping and without additional DM-RS (DM-RS in symbols 3 and 10, the same
Zadoff-Chu sequences from 3 RB up) is the same structure; only the 7.5 kHz grid offset (`grid_offset_hz`, needs an
absolute frequency reference) tells it apart. A 1-RB PUSCH (and PUCCH) is not verifiable: a test of 12 values with
the Rayleigh randomisation that makes its null exact cannot reach p <= 1e-3 per symbol (the phases alone are not
bounded by the Gaussian law, see nacw.core.lte.uplink_rx).

Measurements: subframes, allocation edges (absolute frequency), DM-RS group per slot, cyclic shifts, the PCI mod 30
(group hopping off) or, with group hopping on, the PCI whose hopping pattern explains every slot's group
(`pci_from_group_hopping`, uplink.pci_from_hopping: 17 patterns x 20 slot numbers x 30 shifts searched, its own
chance bound), the grid offset mod 15 kHz (LTE: 2.5 / 7.5 / 12.5 kHz on the 100 kHz raster), the paired downlink PCI
when handed over (em.meta / cand.hints "dl_cells") and whether the groups match it.

False alarm: see `LteUlVerifier.false_alarm` (the bound, and what was measured).
Sources: 3GPP TS 36.211 V19.3.0 5.3.3, 5.5.1 (Tables 5.5.1.2-1 / -2, equal to srsRAN_4G zc_sequence.c), 5.5.1.3,
5.5.1.4, 5.5.2.1, 5.5.2.2.2 (Table 5.5.2.2.2-1), 5.5.3, 5.6 (Table 5.6-1); TS 36.213 8.1 (PUSCH widths).
"""
from __future__ import annotations

import numpy as np

from ...core.extent import DECODED, FRAMES, Extent
from ...core.lte import uplink as U
from ...core.lte import uplink_rx as rx
from ...core.types import Event, OutOfSpan
from ..base import Verifier

WAVEFORM_ID = "lte_ul"
MAX_CANON_SAMPLES = rx.MAX_CUT_SAMPLES
cut, cut_bandwidth, dl_cells, lo_ppm, grid_offset = rx.cut, rx.cut_bandwidth, rx.dl_cells, rx.lo_ppm, rx.grid_offset
cut_spans = rx.cut_spans


def search(iq, fs: float, fc_hz: float = 0.0, band_hz: float | None = None, pci_hint=None, spans=None) -> U.PuschSearch:
    """The PUSCH DM-RS search of one band (the function the demodulator calls when it runs on its own); `spans`:
    sample intervals of iq to search in (file mode, cut_spans), None for the whole band."""
    band = min(0.95 * fs, band_hz or 0.9 * fs)
    return U.search_pusch(iq, fs, band, fc_hz=fc_hz, pci_hint=pci_hint, spans=spans)


def spans_text(spans, fs: float) -> str:
    """' in the track's own time (n spans, x ms)' for a span-restricted search, '' otherwise."""
    if spans is None:
        return ""
    return f" in the track's own time ({len(spans)} span(s), {sum(b - a for a, b in spans) / fs * 1e3:.1f} ms)"


def pair_events(res: U.PuschSearch) -> list[Event]:
    """One Event per slot pair of the search (times relative to the band cut, absolute frequencies): kind "subframe",
    log10_p its own per-subframe p, group its best DM-RS group (-1: group hopping), stats what pairs_bound reads."""
    return [Event(r["t0_s"], r["t1_s"], r["f_lo_hz"], r["f_hi_hz"], kind="subframe", log10_p=r["log10_p"], group=r["u"],
                  stats={"x": r["x"], "xh": r["xh"], "t": r["t"], "key": r["key"], "cp": r.get("cp")}) for r in res.pairs]


def measurements(res: U.PuschSearch, fc_hz: float, ppm=None, pcis=()) -> dict:
    """What was measured: subframes, allocations, DM-RS groups (and the PCI mod 30 they imply), cyclic shifts, grid."""
    fe = res.fe
    m = {"pairs_tested": res.pairs_tested, "segments": fe.B if fe is not None else 0,
         "pucch_like": res.pucch_like, "form": res.form}
    if fe is None:
        return m
    dets = res.detections or res.best
    m["subframes_detected"] = len(res.detections)
    if dets:
        us = [d["u"] for d in dets]
        m["dmrs_groups"] = sorted(set(us))
        m["group_hopping"] = any("u_slot1" in d for d in dets) or len(set(us)) > 1
        if not m["group_hopping"]:
            m["pci_mod_30"] = us[0]                     # u = (PCI + Delta_ss) mod 30, Delta_ss = 0 assumed
        else:
            fit = U.pci_from_hopping(res.detections)
            if fit is not None:
                m["pci_from_group_hopping"] = fit       # the cell whose hopping pattern explains the slots' groups
        m["n_rb"] = sorted({d["n_rb"] for d in dets})
        m["allocations"] = [{"t_s": d["t_subframe_s"], "n_rb": d["n_rb"], "f_lo_hz": d["f_lo_hz"],
                             "f_hi_hz": round(d["f_lo_hz"] + 12 * d["n_rb"] * U.SCS, 1), "u": d["u"], "v": d["v"],
                             "n_cs": d["n_cs"], "log10_p": d["log10_p"]} for d in dets[:16]]
        segs = sorted({d["segment"] for d in dets})
        cfo = float(np.median(fe.cfo_hz[segs]))
        m.update(grid_offset(fc_hz, cfo, U.SCS, ppm))
        m["cp_metric"] = round(float(np.median(fe.cp_metric[segs])), 3)
        if pcis:
            m["paired_pci_groups"] = sorted({int(p) % 30 for p in pcis})
            m["group_matches_paired_pci"] = bool(set(m["dmrs_groups"]) & set(m["paired_pci_groups"]))
            fit = m.get("pci_from_group_hopping")
            if fit:
                m["hopping_matches_paired_pci"] = fit["best"][0]["pci"] in {int(p) for p in pcis}
    return m


class LteUlVerifier(Verifier):
    """PUSCH DM-RS pairs one slot apart (LTE base sequences on the whole allocation) in the active segments of a band."""

    waveform_id = WAVEFORM_ID
    name = "LTE uplink (SC-FDMA PUSCH DM-RS)"
    bandwidth_hz = 4.5e6              # nominal cut (25 RB): `verify` cuts the box plus margins instead
    oversample = 1.25
    centre_rule = "box"
    min_snr_db = -10.0
    min_duration_s = 0.0015
    cost = 3.0
    signature = ("PUSCH DM-RS: an LTE base sequence (TS 36.211 5.5.1: Zadoff-Chu of the largest prime below the width, "
                 "or the 12 / 24 tables; 30 groups x v) on every subcarrier of an allocation of 12 x 2^a 3^b 5^c "
                 "subcarriers, in two SC-FDMA symbols exactly one slot (7 symbols, 0.5 ms) apart, at 15 kHz with the "
                 "LTE CP (160 / 144 Ts); full-band (not a comb), data symbols around it")
    false_alarm = (
        "Per symbol and hypothesis: phases of the L allocated subcarriers with independent Rayleigh magnitudes (exactly "
        "circular Gaussian under any null with uniform phases), times conj(template), L-point IDFT, largest energy "
        "fraction F in W = max(2, ceil(2 us x bandwidth) + 1) circular taps: p0 = min(1, L P(Beta(W, L-W) > F)) "
        "(measured on 3e6 noise and 3e6 constant-modulus QPSK trials per width: at most 1.0 x the bound at p = 1e-4). "
        "Pairs (s, s+7), each symbol p0 <= 1e-3 x its own hypotheses and >= 1/4 of the pair's mean -ln p: "
        "log10 Pfa = min( log10(120 C(P,K) c_max^K) + log10 P(Erlang(2K) > sum of the K best disjoint pairs of one "
        "group) + log10 16 [same group, v free per slot, K <= 16 subframes], log10(60^2 sum c) + log10 P(Erlang(2) > "
        "best pair) [group hopping] [, the same with the paired PCI's group: 4 labels] ) + log10(forms), P the pairs "
        "tested, c = (allocation hypotheses of one symbol) x (of the other). That is the bound for noise; the result is the "
        "weaker of it and of the bound for chirps and FM (phase 17V, uplink.add_structure_evidence): the cyclic prefix of the "
        "subframe's 14 symbols (independent phases without one) and the pair's evidence against that of the 12 symbols around "
        "it (F test), Poisson form over the pairs. MEASURED (2026-12-19): 300 noise records "
        "(24 ms, 101 with active segments) and 200 noise records with every symbol searched (forced segments): 0 verified, "
        "lowest bound 0.0; the 13 other synthetic waveforms at 20 dB on the channel, 5 cases each: 0 verified, lowest 0.0; "
        "NR uplink frames (DFT-s / CP-OFDM, 15 / 30 kHz), 40 cases at 10 and at 25 dB: 0 verified, lowest 0.0; real "
        "downlink boxes (LTE 700 / 850 / AWS / PCS looks, NR C-band TDD, PSD blocks and 1.4 MHz sub-boxes): 0 verified; "
        "on air the 700 MHz uplink look verifies (bounds -15 to -73) with the groups of PCI 208's hopping pattern")
    sources = ("3GPP TS 36.211 V19.3.0 5.3.3, 5.5.1, 5.5.1.3, 5.5.1.4, 5.5.2.1, 5.5.2.2.2, 5.5.3, 5.6",
               "3GPP TS 36.213 8.1 (PUSCH widths 2^a 3^b 5^c)",
               "srsRAN_4G lib/src/phy/common/zc_sequence.c, ch_estimation/refsignal_ul.c (second source of the tables, "
               "n_PN and the q formula)")

    evidence_form = "events"          # one event per slot pair (a PUSCH subframe): its subframe, its allocation
    extent = Extent(DECODED, 0.0, "the resource blocks its reference signals occupy (3GPP TS 36.211, 5.5)",
                    FRAMES, "subframes of 1 ms on the cell's timing", join_s=0.0002)

    def bound_events(self, events, search):
        """uplink.pairs_bound over these pairs with the whole search's size (search: pairs, count_sum, count_max,
        groups_hint, min_sep_s): the search's bound over all of them, a track's own subframes over a subset."""
        if not events or not search:
            return None
        return U.pairs_bound([e.stats for e in events], search)["log10_pfa"]

    def verify(self, em, cand=None):
        """The box plus margins (not the nominal bandwidth), the paired downlink's PCI when handed over; in file mode
        only the track's own time of that cut (em.meta["spans"])."""
        import time
        t_start = time.time()
        if em.snr_db is not None and em.snr_db < self.min_snr_db:
            r = self.skipped(f"SNR {em.snr_db:.0f} dB")
            r.seconds = time.time() - t_start
            return r
        try:
            iq, fs, t0, band = cut(em, self.oversample)
        except OutOfSpan:
            r = self.skipped("band outside the source")
            r.seconds = time.time() - t_start
            return r
        cells = dl_cells(em, cand, "lte")
        spans = cut_spans(em, float(t0 or 0.0), len(iq), fs)
        try:
            r = self._verify_band(iq, fs, em.fc, band, [c["pci"] for c in cells], lo_ppm(cells), t0, spans)
        except Exception as ex:  # noqa: BLE001  one bad emission must not stop a capture
            from ...core.types import VerifyResult
            r = VerifyResult(self.waveform_id, attempted=True, evidence=f"error {type(ex).__name__}: {str(ex)[:80]}")
        r.attempted = True
        r.handoff.setdefault("fc_hz", em.fc)
        r.handoff.setdefault("fs_hz", fs)
        r.handoff["band_hz"] = band
        self.place(r, em.fc, float(t0 or 0.0), len(iq), fs)
        r.seconds = time.time() - t_start
        return r

    # phase 8F2: many emissions at once (device engine). A row is one emission's band (the box plus margins); every
    # band's segments, front end and allocation hypotheses are its own, and the DM-RS tests of all bands of a call run
    # in one pass per width and template comb (uplink.search_pusch_many); each band's slot pairs and bound are its own,
    # so each result equals verify() of that emission alone.
    rows_native = True

    def est_cut_bytes(self, em) -> int:
        """Device bytes of one emission's cut (the grouped ladder's chunks): the box plus margins over its window (at
        most MAX_CUT_SAMPLES of the cut's rate)."""
        from ...core.channelizer import decimation
        rate = float(getattr(em.source, "rate", 0.0) or 0.0)
        if rate <= 0:
            return 0
        band = cut_bandwidth(em.bw)
        dur = (em.source.duration if em.t1 is None else em.t1 - em.t0)
        fs = rate / decimation(rate, band, self.oversample)
        return int(min(dur * fs, MAX_CANON_SAMPLES * fs / (self.oversample * band))) * 8

    def verify_many(self, ems, cands=None):
        """verify() of many emissions: host engine, verify() of each (the reference); device engine, every emission cut
        as verify() cuts it and searched in one batched call (see above), each result finished as verify() finishes it."""
        from ...core.lte import rows as R
        cands = list(cands) if cands is not None else [None] * len(ems)
        if not R.device_engine() or len(ems) <= 1:
            return [self.verify(em, c) for em, c in zip(ems, cands)]
        return R.guarded_many(self, "verify_many", len(ems), lambda: self._verify_many_device(ems, cands),
                              lambda i: self.verify(ems[i], cands[i]))

    def _verify_many_device(self, ems, cands):
        import time
        t_start = time.time()
        out: list = [None] * len(ems)
        rows = []
        for i, (em, cand) in enumerate(zip(ems, cands)):
            if em.snr_db is not None and em.snr_db < self.min_snr_db:
                out[i] = self.skipped(f"SNR {em.snr_db:.0f} dB")
                continue
            try:
                iq, fs, t0, band = cut(em, self.oversample)
            except OutOfSpan:
                out[i] = self.skipped("band outside the source")
                continue
            cells = dl_cells(em, cand, "lte")
            spans = cut_spans(em, float(t0 or 0.0), len(iq), fs)
            rows.append((i, em, iq, fs, t0, band, cells, spans))
        go = [r for r in rows if len(r[2]) >= self.min_duration_s * r[3]]
        res = U.search_pusch_many([(r[2], r[3], min(0.95 * r[3], r[5] or 0.9 * r[3]), r[1].fc, [c["pci"] for c in r[6]] or None, r[7])
                                     for r in go]) if go else []
        found = dict(zip([r[0] for r in go], res))
        for i, em, iq, fs, t0, band, cells, spans in rows:
            r = self._verify_band(iq, fs, em.fc, band, [c["pci"] for c in cells], lo_ppm(cells), t0, spans, res=found.get(i))
            r.attempted = True
            r.handoff.setdefault("fc_hz", em.fc)
            r.handoff.setdefault("fs_hz", fs)
            r.handoff["band_hz"] = band
            self.place(r, em.fc, float(t0 or 0.0), len(iq), fs)
            out[i] = r
        dt = (time.time() - t_start) / max(len(ems), 1)
        for r in out:
            r.seconds = dt
        return out

    def verify_rows(self, X, fs, rows):
        """verify_iq of every row (the nominal band), the searches in one search_pusch_many call."""
        xs = [X[i][: int(r.n_valid or len(X[i]))] for i, r in enumerate(rows)]
        band = min(self.bandwidth_hz, 0.9 * fs)
        go = [i for i, x in enumerate(xs) if len(x) >= self.min_duration_s * fs]
        res = dict(zip(go, U.search_pusch_many([(xs[i], fs, min(0.95 * fs, band or 0.9 * fs), rows[i].fc, None, None) for i in go])
                       if go else []))
        return [self._verify_band(x, fs, r.fc, band, res=res.get(i)) for i, (x, r) in enumerate(zip(xs, rows))]

    def verify_iq(self, iq, fs, fc):
        return self._verify_band(iq, fs, fc, min(self.bandwidth_hz, 0.9 * fs))

    def _verify_band(self, iq, fs, fc, band, pcis=(), ppm=None, t0: float = 0.0, spans=None, res=None):
        if len(iq) < self.min_duration_s * fs:
            return self.result(None, evidence=f"record shorter than {self.min_duration_s * 1e3:.1f} ms", events=[])
        if res is None:
            res = search(iq, fs, fc, band, pci_hint=list(pcis) or None, spans=spans)
        meas = measurements(res, fc, ppm, pcis)
        handoff = {"_search": res, "band_hz": band, "t0_s": t0}
        own = spans_text(spans, fs)
        if spans is not None:
            meas["own_spans"], meas["own_spans_s"] = len(spans), round(sum(b - a for a, b in spans) / fs, 6)
            handoff["spans"] = list(spans)
        if res.fe is None:
            return self.result(None, evidence="no active segment in the band" + own, measurements=meas, handoff=handoff,
                               events=[])
        events, size = pair_events(res), dict(res.size)
        # the bound of every pair found (= the search's); no pair with a positive statistic: nothing found (0)
        pfa = self.bound_events(events, size) if events else res.log10_pfa
        meas["log10_pfa"] = round(pfa, 1)
        if res.best and pfa <= -4.0:
            d = res.best[0]
            ev = (f"LTE PUSCH DM-RS: {res.form}, group u {meas.get('dmrs_groups')}, {d['n_rb']} RB at "
                  f"{d['f_lo_hz'] / 1e6:.4f} MHz, {meas.get('subframes_detected', 0)} subframe(s) passing alone "
                  f"(log10 Pfa {pfa:.1f}; {res.pairs_tested} slot pairs x hypotheses searched{own}; grid "
                  f"{meas.get('grid_offset_hz', 0) / 1e3:.2f} kHz mod 15)")
            return self.result(pfa, score=-pfa, evidence=ev, measurements=meas, handoff=handoff, events=events, search=size)
        ev = (f"no LTE PUSCH DM-RS pair: best log10 Pfa {pfa:.1f} over {res.pairs_tested} slot pairs in {res.fe.B} "
              f"segment(s){own}" + (f", {res.pucch_like} PUCCH-like pair(s) (not claimed)" if res.pucch_like else ""))
        return self.result(pfa, score=-pfa, evidence=ev, measurements=meas, handoff=handoff, events=events, search=size)


VERIFIER = LteUlVerifier()
