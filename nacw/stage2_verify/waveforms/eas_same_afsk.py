"""EAS / SAME, signature: 520.83 bit/s AFSK (2083.3 / 1562.5 Hz) bursts whose bits hold the 0xAB preamble followed by
'ZCZC' (header) or 'NNNN' (end of message), in the audio of an analog host.

Stage-2 verifier (conventions in nacw/stage2_verify/base.py; the shared decoder is nacw/core/dsp/same.py):

  front_end(iq, fs, host)  the host audio at 12.5 kHz (nacw.core.dsp.same_audio), one row per host demodulation tried:
                           "narrow" (a detector box under 60 kHz: NOAA Weather Radio NBFM, AM broadcast, other NBFM):
                           the FM discriminator after a +-10 kHz channel filter AND the AM envelope after +-4.5 kHz,
                           both cheap, as two rows; "wide" (a box of 60 kHz or more: FM broadcast): the discriminator
                           after +-110 kHz, one row
  search(fe)               nacw.core.dsp.same.search over all rows at once: tone-energy burst finder, one burst per row
                           of afsk_demod (bit timing and rate per burst), the best preamble + ZCZC / NNNN position of
                           every burst
  VERIFIER                 EasSameAfskVerifier: verified when the sync hits are too many for chance

How the host audio is found: the cut follows the detector box. A box narrower than 60 kHz is cut 25 kHz wide (2x
oversampled) and both an FM discriminator and an AM envelope are tried (SAME rides on NWR NBFM, on AM broadcast and on
other NBFM / AM voice channels); a wider box is an FM broadcast station, cut 240 kHz wide (1.6x, the cut of
fm_broadcast, so the band is shared through Emission.extract_cached when the box sits on the FM raster) and only the
discriminator is tried. Digital audio hosts (ATSC AC-3, SiriusXM, HD Radio) are out of reach: their audio is coded.

False alarm: a sync hit is a window of the burst's bits within SYNC_MAX_ERR (4) errors of the last 4 preamble bytes
followed by 'ZCZC' or 'NNNN', 60 checked bits (the eighth bit of each character masked, 47 CFR 11.31(a)(1) lets it be
either value): p = V(60, 4) / 2^60 = 10^-12.3 per window and pattern. N = every window searched in every burst of every
host row (the bit timing of a burst is chosen from |soft| only, independent of the bit signs, as for RDS), 2 patterns;
k = the hits of the host row with the most hits (hits of two host rows at the same burst are not counted twice);
P(>= k hits) <= (2 N p)^k / k!. One hit among a few thousand windows is 10^-8. An EOM carries nothing beyond its sync:
it verifies, stage 3 cannot confirm it.
Events (phase 5F): one per burst whose sync matched, on every host row: the burst's span in the host audio, the host's
channel around the cut's centre (NBFM 20 kHz, AM 9 kHz, FM broadcast 200 kHz), the host row and sync word in stats;
bound_events takes k = the hits of the best host row among the events given and N of the whole search.
Sources: 47 CFR 11.31(a)(1), (c); NWSI 10-1712 A.1.1-A.1.2, A.2.4, A.2.12; multimon-ng demod_eas.c (constants, the
0xAB / ZCZC / NNNN framing, LSB first).
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from ...core.backend import xp_of
from ...core.dsp import same
from ...core.dsp._util import flat
from ...core.dsp.same_audio import am_audio, fm_audio
from ...core.events import span_event
from ...core.extent import NOT_STATED, Extent
from ...core.types import Candidate, Emission, OutOfSpan, VerifyResult
from ..base import LOG10_2, Verifier, _better, log10_pattern_p, log10_pattern_pfa

WAVEFORM_ID = "eas_same_afsk"

NARROW = (25e3, 2.0)                # cut of a narrow host (NBFM / AM)
WIDE = (240e3, 1.6)                 # cut of an FM broadcast host (as fm_broadcast)
WIDE_BOX_HZ = 60e3                  # boxes at least this wide are FM broadcast
NBFM_CUT_HZ = 10e3
AM_CUT_HZ = 4.5e3
WFM_CUT_HZ = 110e3
FM_BAND = (87.7e6, 108.1e6)
HOST_CHANNEL_HZ = {"fm": 2 * NBFM_CUT_HZ, "am": 2 * AM_CUT_HZ, "wfm": 200e3}     # an event's band, per host demodulation


@dataclass
class EasFront:
    audio: object                   # (B x H, Na) float32 host audio rows at fs_audio (backend): emission b, host h at b H + h
    fs_audio: float
    hosts: tuple                    # the H host demodulations of every emission: "fm", "am" or "wfm"
    n_emissions: int


def front_end(iq, fs: float, host: str = "narrow") -> EasFront:
    """The host audio rows (module docstring) of (B, N) band cuts (one emission per row) or one (N,) cut."""
    xp = xp_of(iq)
    x2, _ = flat(iq)
    B = x2.shape[0]
    if host == "wide":
        a, fa, _ = fm_audio(x2, fs, WFM_CUT_HZ)
        return EasFront(a, fa, ("wfm",), B)
    a1, fa, _ = fm_audio(x2, fs, NBFM_CUT_HZ)
    a2, _, _ = am_audio(x2, fs, AM_CUT_HZ)
    n = min(a1.shape[1], a2.shape[1])
    rows = xp.stack([a1[:, :n], a2[:, :n]], axis=1).reshape(2 * B, n)
    return EasFront(rows, fa, ("fm", "am"), B)


def search(fe: EasFront) -> same.SameSearch:
    """The SAME burst / sync search over every host row of every emission at once (nacw.core.dsp.same.search). With
    several emissions each one's bursts are demodulated as in a call of its own (rows_per_group = its host rows, phase
    8F3: an emission's bit rate and bit count never depend on the other emissions of the batch)."""
    if fe.n_emissions > 1:
        return same.search(fe.audio, fe.fs_audio, rows_per_group=len(fe.hosts))
    return same.search(fe.audio, fe.fs_audio)


def bound(ss: same.SameSearch, fe: EasFront, b: int = 0) -> tuple[float, int, int]:
    """(log10 bound, k, best host index) of emission b's sync hits (module docstring)."""
    H = len(fe.hosts)
    if ss.bursts.n == 0:
        return 0.0, 0, -1
    mine = (ss.bursts.row // H) == b
    per_host = np.bincount(ss.bursts.row[mine & (ss.kind > 0)] % H, minlength=H)
    k = int(per_host.max())
    if k == 0:
        return 0.0, 0, -1
    n_pos = int(np.maximum(ss.count_host[mine] - same.SYNC_LEN + 1, 0).sum())
    pfa = log10_pattern_pfa(same.SYNC_CHECKED, same.SYNC_MAX_ERR, max(n_pos, 1), k, n_patterns=2)
    return pfa, k, int(per_host.argmax())


def burst_events(ss: same.SameSearch, fe: EasFront, b: int, fc: float) -> list:
    """One Event per burst of emission b whose sync matched (phase 5F), on every host row: the burst [start, end) of
    the host audio (sample / fs_audio from the cut's start: every filter is zero-phase), the host's channel at fc
    (HOST_CHANNEL_HZ), log10_p = one window matching either sync pattern (2 V(60, 4) / 2^60, for reading: the bound is
    EasSameAfskVerifier.bound_events), stats = host demodulation, sync word, sync errors."""
    if ss.bursts.n == 0:
        return []
    H = len(fe.hosts)
    idx = np.nonzero(((ss.bursts.row // H) == b) & (ss.kind > 0))[0]
    lp = log10_pattern_p(same.SYNC_CHECKED, same.SYNC_MAX_ERR) + LOG10_2
    out = []
    for i in idx[np.argsort(ss.bursts.start[idx], kind="stable")]:
        h = fe.hosts[int(ss.bursts.row[i]) % H]
        out.append(span_event(ss.bursts.start[i] / ss.fs, ss.bursts.end[i] / ss.fs, fc, HOST_CHANNEL_HZ[h], "SAME burst",
                              log10_p=lp, stats={"host": h, "sync": "ZCZC" if ss.kind[i] == 1 else "NNNN",
                                                 "errors": int(ss.n_err[i])}))
    return out


def host_cut(em: Emission) -> tuple[str, float, float]:
    """("narrow" | "wide", bandwidth, oversample) for a detector box."""
    if em.bw >= WIDE_BOX_HZ:
        return "wide", WIDE[0], WIDE[1]
    return "narrow", NARROW[0], NARROW[1]


def host_centres(em: Emission, host: str) -> list[float]:
    """The box centre; a wide box in the FM band snaps to the 200 kHz raster (the band fm_broadcast cuts)."""
    if host == "wide" and FM_BAND[0] <= em.fc <= FM_BAND[1]:
        return [87.9e6 + round((em.fc - 87.9e6) / 200e3) * 200e3]
    return [em.fc]


class EasSameAfskVerifier(Verifier):
    """SAME preamble + ZCZC / NNNN in the AFSK bursts of a host's audio (FM discriminator and / or AM envelope)."""

    waveform_id = WAVEFORM_ID
    name = "EAS / SAME AFSK"
    bandwidth_hz = NARROW[0]
    oversample = NARROW[1]
    centre_rule = "box"
    min_snr_db = 0.0
    min_duration_s = 0.3
    signature = ("520.83 bit/s AFSK bursts (2083.3 / 1562.5 Hz, LSB first) holding 4 x 0xAB + 'ZCZC' or 'NNNN' (60 checked "
                 "bits, <= 4 errors) in the host audio: FM discriminator + AM envelope for boxes < 60 kHz, the wide-band "
                 "FM discriminator for FM broadcast boxes")
    false_alarm = ("(2 N p)^k / k!, p = V(60, 4) / 2^60 = 10^-12.3, N = sync windows searched in every burst of every host "
                   "row, 2 patterns, k = hits of the best host row. Measured: 300 noise records of 5 s, no AFSK-like burst "
                   "and no sync; the 14 other registered waveforms' frames at 10 / 20 / 30 dB (210 cases), 0 verified (3 "
                   "NWR voice cases held one AFSK-like burst, no sync); speech-like programme audio on AM and NBFM, 0 verified")
    sources = ("47 CFR 11.31(a)(1), (c)", "NWSI 10-1712 (April 2022) A.1-A.2", "multimon-ng demod_eas.c")

    evidence_form = "events"            # one event per burst whose sync matched, on every host row
    extent = Extent(NOT_STATED, 0.0, "tones in the audio of a station: the station's own waveform has the carrier", NOT_STATED, "part of a station's programme")

    def bound_events(self, events, search):
        """bound() over a set of burst events: (2 N p)^k / k!, k = the events of the host row with the most of them, N =
        the sync windows of every burst and host row of the whole search (search["n_pos"]). None for no event."""
        per: dict = {}
        for e in events:
            per[e.stats.get("host")] = per.get(e.stats.get("host"), 0) + 1
        k = max(per.values(), default=0)
        if k == 0:
            return None
        return log10_pattern_pfa(same.SYNC_CHECKED, same.SYNC_MAX_ERR, max(int(search.get("n_pos", 1)), 1), k, n_patterns=2)

    def verify_iq(self, iq, fs, fc, host: str = "narrow"):
        fe = front_end(iq, fs, host)
        ss = search(fe)
        return self.result_of(fe, ss, 0, host, fc)

    def result_of(self, fe: EasFront, ss: same.SameSearch, b: int, host: str, fc: float = 0.0):
        """The VerifyResult of emission b of a batched front end and search (events at the cut's centre fc)."""
        H = len(fe.hosts)
        _, k, best = bound(ss, fe, b)
        mine = (ss.bursts.row // H) == b if ss.bursts.n else np.zeros(0, dtype=bool)
        hit = mine & (ss.kind > 0)
        n_hdr, n_eom = int((mine & (ss.kind == 1)).sum()), int((mine & (ss.kind == 2)).sum())
        n_pos = int(np.maximum(ss.count_host[mine] - same.SYNC_LEN + 1, 0).sum()) if ss.bursts.n else 0
        events = burst_events(ss, fe, b, fc)
        size = {"n_pos": n_pos, "n": 2 * max(n_pos, 1)}
        pfa = self.bound_events(events, size)
        t, pauses = [], np.zeros(0)
        if best >= 0:
            on = hit & (ss.bursts.row % H == best)
            o = np.argsort(ss.bursts.start[on])
            st, en = ss.bursts.start[on][o] / ss.fs, ss.bursts.end[on][o] / ss.fs
            t = st.round(3).tolist()
            pauses = st[1:] - en[:-1]                    # NWSI A.1.1: one second (+- 5 %) between bursts
        meas = {"host": fe.hosts[best] if best >= 0 else None, "hosts_tried": list(fe.hosts), "bursts": int(mine.sum()),
                "header_syncs": n_hdr, "eom_syncs": n_eom, "sync_windows": n_pos,
                "sync_errors": ss.n_err[hit].tolist()[:12] if ss.bursts.n else [],
                "bit_rate_hz": (round(float(np.median(ss.baud[hit])), 2) if hit.any() else None),
                "burst_starts_s": t[:12], "burst_pauses_s": np.round(pauses, 3).tolist()[:12]}
        ev = (f"SAME sync in {k} bursts ({n_hdr} ZCZC, {n_eom} NNNN over the hosts tried) on the {meas['host']} audio, "
              f"bit rate {meas['bit_rate_hz']} Hz, {n_pos} windows searched, log10 Pfa {pfa:.1f}") if k else \
            f"no SAME preamble + ZCZC / NNNN in {int(mine.sum())} AFSK-like bursts ({'/'.join(fe.hosts)} audio)"
        handoff = {"host": host, "cut_bw_hz": self._cut(host)[0], "cut_oversample": self._cut(host)[1],
                   "_front_end": fe, "_same": ss, "_row": b}
        return self.result(pfa, score=float(k), evidence=ev, measurements=meas, handoff=handoff, events=events, search=size)

    @staticmethod
    def _cut(host: str):
        return WIDE if host == "wide" else NARROW

    # ---------------------------------------------------------------------------------- phase 8F3: rows, many emissions
    # The cut and the host demodulations follow the box width (host_cut), so a row's host comes from its emission
    # (StageRow.em; "narrow" without one, as verify_iq's default). verify_rows is native: rows grouped by (host, length),
    # one front end and one burst / sync search per group with every emission's bursts demodulated as alone
    # (same.search(rows_per_group=)). verify_many cuts every emission's band (one Channelizer.extract_many per recording
    # on the device engine) and runs them through run_rows; on the host engine it is verify() of each emission.
    rows_native = True
    row_bytes_factor = 8.0            # pool peak of one call / its rows' bytes: 6.8 at 1 and 4 rows of 5 s (phase 8F3)

    @staticmethod
    def _host_of(row) -> str:
        return host_cut(row.em)[0] if row.em is not None else "narrow"

    def row_result(self, x, fs, row):
        try:
            return self.verify_iq(x if not row.n_valid or len(x) == row.n_valid else x[: row.n_valid], fs, row.fc,
                                  self._host_of(row))
        except Exception as ex:  # noqa: BLE001  as Verifier.row_result (counted: core.stage_engine)
            return self.error_result(ex)

    def verify_rows(self, X, fs, rows):
        from ...core.ble.rows import stack_rows
        out = [None] * len(rows)
        by: dict = {}
        for i, row in enumerate(rows):
            by.setdefault((self._host_of(row), int(row.n_valid or len(X[i]))), []).append(i)
        for (host, n), ids in by.items():
            fe = front_end(stack_rows(X, ids, n), fs, host)
            ss = search(fe)
            for b, i in enumerate(ids):
                out[i] = self.result_of(fe, ss, b, host, rows[i].fc)
        return out

    def verify_many(self, ems: list, cands: list | None = None) -> list:
        """verify() of many emissions (the grouped ladder's rounds, the live loop's steps): on the device engine every
        emission's cut through run_rows (native batches); on the host engine verify() per emission (the reference)."""
        from ...core.lte.rows import device_engine, guarded_many
        cands = list(cands) if cands is not None else [None] * len(ems)
        if not device_engine():
            return [self.verify(em, c) for em, c in zip(ems, cands)]
        return guarded_many(self, "verify_many", len(ems), lambda: self._verify_many_device(ems),
                            lambda i: self.verify(ems[i], cands[i]))

    def _verify_many_device(self, ems: list) -> list:
        from ...core.capture import prefetch_cuts
        from ...core.types import StageRow
        from ..base import _by_rate
        t_start = time.time()
        jobs = []
        for i, em in enumerate(ems):
            host, bw, os_ = host_cut(em)
            jobs.append((i, em, bw, os_, host_centres(em, host)[0]))
        prefetch_cuts([(em, fc, bw, os_) for _, em, bw, os_, fc in jobs])
        rows = []
        for i, em, bw, os_, fc in jobs:
            try:
                iq, fs, ts = em.extract_cached(fc, bw, os_)
            except OutOfSpan:
                continue
            if len(iq) < 256 or len(iq) < self.min_duration_s * fs:
                continue
            rows.append((i, iq, fs, ts, fc))
        out: list = [None] * len(ems)
        for fs, grp in _by_rate(rows).items():
            res = self.run_rows([g[1] for g in grp], fs, [StageRow(ems[g[0]], g[4], float(g[3] or 0.0), len(g[1])) for g in grp])
            for (i, iq, _, ts, fc), r in zip(grp, res):
                r.attempted = True
                r.handoff.setdefault("fc_hz", fc)
                r.handoff.setdefault("fs_hz", fs)
                self.place(r, fc, float(ts or 0.0), len(iq), fs)
                out[i] = r
        dt = (time.time() - t_start) / max(len(ems), 1)
        for i in range(len(ems)):
            if out[i] is None:
                out[i] = self.skipped("the box's band is not in the source or is too short")
            out[i].seconds = dt
        return out

    def verify(self, em: Emission, cand: Candidate | None = None):
        """As the base loop, but the cut (and the host demodulations tried) follows the box width."""
        t_start = time.time()
        host, bw, os_ = host_cut(em)
        best = None
        for fc in host_centres(em, host):
            try:
                iq, fs, ts = em.extract_cached(fc, bw, os_)
            except OutOfSpan:
                continue
            if len(iq) < 256 or len(iq) < self.min_duration_s * fs:
                continue
            try:
                r = self.verify_iq(iq, fs, fc, host)
            except Exception as ex:  # noqa: BLE001  one bad emission must not stop a capture
                r = VerifyResult(self.waveform_id, attempted=True, evidence=f"error {type(ex).__name__}: {str(ex)[:80]}")
            r.attempted = True
            r.handoff.setdefault("fc_hz", fc)
            r.handoff.setdefault("fs_hz", fs)
            self.place(r, fc, float(ts or 0.0), len(iq), fs)
            if best is None or _better(r, best):
                best = r
            if r.verified:
                break
        if best is None:
            best = self.skipped("the box's band is not in the source or is too short")
        best.seconds = time.time() - t_start
        return best


def log10_single_hit() -> float:
    """log10 p of one window and one pattern (for the docs and tests)."""
    return same.log10_sync_p()


VERIFIER = EasSameAfskVerifier()
