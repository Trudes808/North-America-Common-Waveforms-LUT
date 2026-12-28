"""5G NR uplink, signature: PUSCH DM-RS configuration type 1, a comb of every 2nd subcarrier (the other comb empty) in
2 to 4 symbols of a 14-symbol slot at the positions of TS 38.211 Table 6.4.1.1.3-3, at 15 or 30 kHz with the NR CP.

Stage-2 verifier (see nacw/stage2_verify/base.py for the conventions); the engine is nacw.core.lte.uplink_rx and the
NR sequences / pattern logic nacw.core.nr.uplink:

  cut(em)             as lte_ul (the box plus margins, at most 8e6 samples)
  search(iq, fs, fc, band_hz)
                      for SCS 15 and 30 kHz: active segments, CP timing and grid offset, the symbol grid, allocation
                      hypotheses (any whole number of RB), per symbol the comb F test on both combs and the low-PAPR
                      sequence test on the comb (NR Tables 5.2.2.2-1..-4 / Zadoff-Chu, 60 labels, M_ZC = M / 2), then
                      the slot patterns of DM-RS offsets {0,4}..{0,10}, {0,3,6}, {0,4,7}, {0,4,8}, {0,5,9}, {0,5,10},
                      {0,3,6,9} (type A l0 = 2 / 3 with pos1..pos3, type B) (nr.uplink.search_pusch)
  VERIFIER            NrUlVerifier: verified when the bound is <= 1e-4

Events (phase 5F): one per pattern match that enters the bound (nr.uplink.match_records): from the CP start of its
first DM-RS symbol to the end of its last (the part of the slot the pattern pins down; the slot start is not known)
and its allocation's own subcarriers (absolute frequency); stats = its class (numerology, form, DM-RS symbols) and
statistic, the bound of any set of them is nr.uplink.classes_bound with the N_k of every class of the whole search in
`search`; log10_p = the match's own p (its hypotheses x labels, as a slot passing alone).

File mode (em.meta["spans"]): as lte_ul, the active segments are taken only inside the track's own time of the cut, so
the segment selection, the CP timing at both numerologies and the pattern search run there and N_k counts the
patterns tested there. Without spans the whole cut is searched.

Forms: DFT-s-OFDM (transform precoding): every pattern symbol a comb whose other half is empty (p <= 0.01) carrying a
low-PAPR sequence (p <= 1e-3 with its hypotheses counted), one group u for the slot (v free) or any label per symbol
(group hopping). CP-OFDM: the comb with the other half empty in every pattern symbol (p <= 1e-3 counted) - only in an
FDD uplink band (663-716, 777-798, 814-849, 1695-1780, 1850-1915, 2305-2315 MHz), because the NR downlink's PDSCH DM-RS
is the same comb at the same positions: in a TDD band a CP-OFDM uplink is not claimed (stays a candidate), a DFT-s-OFDM
one is (the downlink has no Zadoff-Chu comb). Every pattern symbol holds >= 1/4 of the mean evidence (one strong SRS
symbol plus chance is not a slot).

What separates it from a clock or a comb of lines about 30 kHz apart (phase 17V: a real clock line verified in two
recordings, synthetic ones down to 10^-439): in a PUSCH only the DM-RS symbols leave every second subcarrier empty, the
symbols between them carry data on all of them (TS 38.211 6.3.1.6, 6.4.1.1.3). uplink_rx.contrast_many measures it on every
match that would verify against noise; the ten uplink finds of the recordings keep their bounds.

What separates the comb alone (CP-OFDM) from a keyed signal (2026-12-28: 5 of 1600 trains of repeated frames verified, down to 10^-8): the comb's F test takes the subcarriers for
independent. Those of a keyed carrier are lines or the sidebands of a few bits, and it finds a "comb" of 10^-5 to 10^-10 in any symbol. So the statistic is divided by the mean of the same
test in the symbols between, where a slot has data and the mean is 1. And the symbols from the first DM-RS to the last must begin with a copy of their ends (uplink_rx.cp_evidence_many), which no
part of the comb tests: coherence 0.6 to 0.95 in slots from 4 dB up, 0.27 to 0.50 in the trains. (An LTE uplink has the same prefix: this says OFDM of 15 or 30 kHz, not NR.)

What separates it from lte_ul: the comb (an LTE PUSCH DM-RS fills every subcarrier: it fails the comb test, and the
comb low-PAPR test does not count without the comb); the positions (an LTE SRS is one comb symbol per subframe, at
its end: no pattern of two); the NR length-6 / 12 / 18 / 24 tables. Residual: an LTE uplink with ul-DMRS-IFDMA
(Rel-13, comb DM-RS in symbols 3 and 10, rare) matches pattern {0, 7} (NR type A l0 = 2 with d = 10..12, pos1).

False alarm: see `NrUlVerifier.false_alarm`.
Sources: 3GPP TS 38.211 V19.5.0 5.2.2 (Tables 5.2.2.2-1..-4, equal to srsRAN_4G zc_sequence.c), 5.3.1, 6.3.1.4,
6.4.1.1.1, 6.4.1.1.3 (Tables 6.4.1.1.3-1, -3); TS 38.214 6.1.2.2 (DFT-s-OFDM widths); TS 38.101-1 Table 5.2-1 (bands).
"""
from __future__ import annotations

import time

from ...core.extent import DECODED, NOT_STATED, Extent
from ...core.lte.uplink_rx import MAX_CUT_SAMPLES, cut, cut_bandwidth, cut_spans, dl_cells, grid_offset, lo_ppm
from ...core.nr import uplink as N
from ...core.types import Event, OutOfSpan, VerifyResult
from ..base import Verifier

WAVEFORM_ID = "nr_ul"


def search(iq, fs: float, fc_hz: float = 0.0, band_hz: float | None = None, comb_form: bool | None = None,
           spans=None) -> N.NrSearch:
    """The NR PUSCH DM-RS search of one band at 15 and 30 kHz (the function the demodulator calls on its own);
    `spans`: sample intervals of iq to search in (file mode, cut_spans), None for the whole band."""
    band = min(0.95 * fs, band_hz or 0.9 * fs)
    return N.search_pusch(iq, fs, band, fc_hz=fc_hz, comb_form=comb_form, spans=spans)


def spans_text(spans, fs: float) -> str:
    """' in the track's own time (n spans, x ms)' for a span-restricted search, '' otherwise."""
    if spans is None:
        return ""
    return f" in the track's own time ({len(spans)} span(s), {sum(b - a for a, b in spans) / fs * 1e3:.1f} ms)"


def match_events(res: N.NrSearch) -> list[Event]:
    """One Event per pattern match of the search (times relative to the band cut, absolute frequencies): kind "slot",
    log10_p its own p, group its class, stats what classes_bound reads."""
    return [Event(r["t0_s"], r["t1_s"], r["f_lo_hz"], r["f_hi_hz"], kind="slot", log10_p=r["log10_p"], group=r["cls"],
                  stats={"cls": r["cls"], "k": r["k"], "x": r["x"], "xc": r.get("xc"), "held": r.get("held"), "cp": r.get("cp")}) for r in res.records]


def measurements(res: N.NrSearch, fc_hz: float, ppm=None, pcis=()) -> dict:
    m = {"comb_form_enabled": None, "slots_detected": len(res.slots)}
    if not res.best:
        return m
    b = res.best
    scs = b["scs_hz"]
    m.update({"scs_hz": scs, "form": res.form, "dmrs_pattern": b["pattern"], "n_rb": b["n_rb"],
              "f_lo_hz": b["f_lo_hz"], "f_hi_hz": round(b["f_lo_hz"] + 12 * b["n_rb"] * scs, 1)})
    if b["form"].startswith("dft-s"):
        m["transform_precoding"] = True
        us = sorted({s["u"] for s in b["symbols"] if s["u"] is not None})
        m["dmrs_groups"] = us
        if b["form"] == "dft-s same u" and us:
            m["pci_mod_30"] = us[0]                      # u = n_ID mod 30 (n_ID = the cell id unless nPUSCH-Identity)
    m["slots"] = [{"t_s": d["t_s"], "form": d["form"], "pattern": d["pattern"], "n_rb": d["n_rb"], "u": d["u"],
                   "f_lo_hz": d["f_lo_hz"], "log10_p": d["log10_p"]} for d in res.slots[:16]]
    fe = res.per_scs[scs][0]
    seg = b["segment"]
    m.update(grid_offset(fc_hz, float(fe.cfo_hz[seg]), scs, ppm))
    m["cp_metric"] = round(float(fe.cp_metric[seg]), 3)
    if pcis:
        m["paired_pci_groups"] = sorted({int(p) % 30 for p in pcis})
    return m


class NrUlVerifier(Verifier):
    """NR PUSCH DM-RS comb patterns of a slot (DFT-s-OFDM anywhere, CP-OFDM in FDD uplink bands) at 15 / 30 kHz."""

    waveform_id = WAVEFORM_ID
    name = "5G NR uplink (PUSCH DM-RS comb, 15 / 30 kHz)"
    bandwidth_hz = 4.5e6
    oversample = 1.25
    centre_rule = "box"
    min_snr_db = -10.0
    min_duration_s = 0.0015
    cost = 4.0
    signature = ("PUSCH DM-RS configuration type 1: every 2nd subcarrier of the allocation, the other comb empty, in 2-4 "
                 "symbols of a 14-symbol slot at offsets of TS 38.211 Table 6.4.1.1.3-3 (type A l0 = 2 / 3 + pos1..pos3, "
                 "type B), at 15 or 30 kHz with the NR CP; DFT-s-OFDM: an NR low-PAPR sequence on the comb (30 groups); "
                 "CP-OFDM (Gold DM-RS, not searchable blind): the comb alone, in FDD uplink bands only")
    false_alarm = (
        "Per symbol and hypothesis (allocation x comb): comb F test p = P(F(2L, 2L) <= other / RS comb energy) (exact "
        "for Gaussian data; measured 0.0101 at p = 0.01 on 2e5 noise trials); low-PAPR test on the comb as lte_ul "
        "(Rayleigh-randomised phases, Beta(W, L-W) window bound, measured <= 1.0 x). A pattern symbol counts when its "
        "own p <= 1e-3 x (2 combs x its allocation hypotheses [x 60 labels]) and it holds >= 1/4 of the mean evidence. "
        "Per class (SCS, form, pattern length k): N_k = sum over segments, first symbols and the 13 patterns of "
        "prod(2 x hypotheses of each symbol) x (30 x 2^k same group | 60^k group hopping | 1 comb only); "
        "log10 Pfa = min over classes of log10 N_k + log10 P(Erlang(k) > the class's best sum) + log10(classes "
        "searched, <= 18). That is the bound for noise; each match's term is the weaker of it and of the one for lines that are "
        "there all the time (phase 17V, uplink_rx.contrast_many): the comb the DM-RS leaves empty must be filled by data in the "
        "symbols between (and empty again beyond the slot), x segments x first symbols x patterns x 2 x allocations; and the comb-only statistic is divided by the comb test's mean in the "
        "symbols between (1 for independent carriers, more for a keyed signal's), and a cyclic prefix at 10^-1.5 is a condition. MEASURED (2026-12-19): 300 noise records and 200 with every symbol searched (comb form on): "
        "0 verified, lowest bound 0.0; the 13 other synthetic waveforms at 20 dB, 5 cases each: 0 verified, lowest 0.0 "
        "(before the comb-spread condition the comb form verified 8 narrowband FSK / FM waveforms: a tone on one comb); "
        "LTE uplink frames incl. SRS, 40 cases at 10 and 25 dB: 0 verified, lowest 0.0; real downlink boxes: 0 verified; "
        "the comb form forced on in the C-band TDD look verified the NR downlink's PDSCH DM-RS on 4 of 12 boxes (bound "
        "down to -156): hence FDD uplink bands only")
    sources = ("3GPP TS 38.211 V19.5.0 5.2.2, 5.3.1, 6.3.1.4, 6.4.1.1.1, 6.4.1.1.3",
               "3GPP TS 38.214 6.1.2.2 (DFT-s-OFDM widths 2^a 3^b 5^c)",
               "srsRAN_4G lib/src/phy/common/zc_sequence.c (second source of Tables 5.2.2.2-1..-4)")

    evidence_form = "events"          # one event per DM-RS pattern match (a PUSCH slot): its DM-RS span, its allocation
    extent = Extent(DECODED, 0.0, "the resource blocks its reference signals occupy (3GPP TS 38.211, 6.4.1.1)",
                    NOT_STATED, "the symbols between its reference signals are placed; the allocation can begin before and end after them")

    def bound_events(self, events, search):
        """nr.uplink.classes_bound over these matches with the classes of the whole search (search["classes"]: N_k of
        every class searched): the search's bound over all of them, a track's own slots over a subset."""
        if not events or not search:
            return None
        return N.classes_bound([e.stats for e in events], search)[0]

    def verify(self, em, cand=None):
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
        cells = dl_cells(em, cand, "nr")
        spans = cut_spans(em, float(t0 or 0.0), len(iq), fs)
        try:
            r = self._verify_band(iq, fs, em.fc, band, [c["pci"] for c in cells], lo_ppm(cells), t0, spans)
        except Exception as ex:  # noqa: BLE001
            r = VerifyResult(self.waveform_id, attempted=True, evidence=f"error {type(ex).__name__}: {str(ex)[:80]}")
        r.attempted = True
        r.handoff.setdefault("fc_hz", em.fc)
        r.handoff.setdefault("fs_hz", fs)
        r.handoff["band_hz"] = band
        self.place(r, em.fc, float(t0 or 0.0), len(iq), fs)
        r.seconds = time.time() - t_start
        return r

    # phase 8F2: many emissions at once (device engine). A row is one emission's band (the box plus margins); every
    # band's segments, front end (both numerologies) and allocation hypotheses are its own, and the DM-RS tests of all
    # bands of a call run in one pass per width and template comb (nr.uplink.search_pusch_many); each band's pattern
    # search and bound are its own, so each result equals verify() of that emission alone.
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
        return int(min(dur * fs, MAX_CUT_SAMPLES * fs / (self.oversample * band))) * 8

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
            cells = dl_cells(em, cand, "nr")
            spans = cut_spans(em, float(t0 or 0.0), len(iq), fs)
            rows.append((i, em, iq, fs, t0, band, cells, spans))
        go = [r for r in rows if len(r[2]) >= self.min_duration_s * r[3]]
        res = N.search_pusch_many([(r[2], r[3], min(0.95 * r[3], r[5] or 0.9 * r[3]), r[1].fc, N.in_fdd_uplink_band(r[1].fc), r[7])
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
        res = dict(zip(go, N.search_pusch_many([(xs[i], fs, min(0.95 * fs, band or 0.9 * fs), rows[i].fc,
                                                 N.in_fdd_uplink_band(rows[i].fc), None) for i in go]) if go else []))
        return [self._verify_band(x, fs, r.fc, band, res=res.get(i)) for i, (x, r) in enumerate(zip(xs, rows))]

    def verify_iq(self, iq, fs, fc):
        return self._verify_band(iq, fs, fc, min(self.bandwidth_hz, 0.9 * fs))

    def _verify_band(self, iq, fs, fc, band, pcis=(), ppm=None, t0: float = 0.0, spans=None, res=None):
        if len(iq) < self.min_duration_s * fs:
            return self.result(None, evidence=f"record shorter than {self.min_duration_s * 1e3:.1f} ms", events=[])
        comb_form = N.in_fdd_uplink_band(fc)
        if res is None:
            res = search(iq, fs, fc, band, comb_form, spans=spans)
        meas = measurements(res, fc, ppm, pcis)
        meas["comb_form_enabled"] = comb_form
        handoff = {"_search": res, "band_hz": band, "t0_s": t0, "comb_form": comb_form}
        own = spans_text(spans, fs)
        if spans is not None:
            meas["own_spans"], meas["own_spans_s"] = len(spans), round(sum(b - a for a, b in spans) / fs, 6)
            handoff["spans"] = list(spans)
        events, size = match_events(res), dict(res.size)
        # the bound of every match found (= the search's); no match: nothing found (0)
        pfa = self.bound_events(events, size) if events else res.log10_pfa
        meas["log10_pfa"] = round(pfa, 1)
        if not res.best:
            return self.result(None, evidence="no NR DM-RS comb pattern (no active segment, or no comb symbol)" + own,
                               measurements=meas, handoff=handoff, events=events, search=size)
        b = res.best
        if pfa <= -4.0:
            ev = (f"NR PUSCH DM-RS at {b['scs_hz'] / 1e3:.0f} kHz: {res.form}, offsets {b['pattern']}, {b['n_rb']} RB at "
                  f"{b['f_lo_hz'] / 1e6:.4f} MHz" + (f", group u {meas.get('dmrs_groups')}" if meas.get("dmrs_groups") else "")
                  + f", {len(res.slots)} slot(s) passing alone{own} (log10 Pfa {pfa:.1f})")
        else:
            ev = (f"no NR DM-RS slot: best {res.form} at {b['scs_hz'] / 1e3:.0f} kHz, log10 Pfa {pfa:.1f}{own}"
                  + ("" if comb_form else " (CP-OFDM comb form off outside FDD uplink bands)"))
        return self.result(pfa, score=-pfa, evidence=ev, measurements=meas, handoff=handoff, events=events, search=size)


VERIFIER = NrUlVerifier()
