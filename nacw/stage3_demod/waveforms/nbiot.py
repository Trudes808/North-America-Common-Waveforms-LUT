"""NB-IoT downlink anchor carrier: NPBCH / MasterInformationBlock-NB.

Stage-3 demodulator (core: nacw/core/lte/nbiot.py, npbch_decode_batch; batched over rows on NumPy or CuPy, one transfer
of 37 numbers per block at the end). From the verifier's grid (the anchor's 12 subcarriers, per-symbol phase removed),
PCI and n_f mod 8 (from the NSSS theta_f): every block of 8 consecutive frames from n_f mod 8 = 0 in the record is
equalised on the NRS of both ports (1-port MRC and 2-port SFBC), its frames' theta_f removed and the 8 frames combined;
then for each of the 8 positions b of the block in the 64-frame period: descrambled, de-rate-matched, tail-biting
Viterbi decoded, and the CRC-16 checked under the port count's mask (0x0000 one port, 0xFFFF two): 16 hypotheses a block.

Integrity: each block whose CRC-16 passes is an event of 16 bits; the search is 16 hypotheses per block decoded, so the
result's bits are sum 16 - log2 C(16 x blocks, passes) (integrity_from): 3 blocks (240 ms of record) are needed for 24.
Fields: PCI, ports, MIB-NB (operation mode, raster offset of a guard-band / in-band anchor, SFN MSBs and the block's
frame number, hyper-SFN LSBs, SIB1 scheduling, SI value tag, access barring), the anchor's centre frequency.

Sources: 3GPP TS 36.211 10.2.4 (NPBCH), 10.2.6 (NRS), 6.3.4.3 (SFBC); TS 36.212 6.4.1 (BCH-NB: CRC-16 masks, TBCC,
rate matching); TS 36.331 MasterInformationBlock-NB; srsRAN_4G lib/src/phy/phch/npbch.c. On air: 11 of 11 blocks pass
in each of three 700 MHz looks (PCI 319, 2 ports, guard-band, raster offset -2.5 kHz).
"""
from __future__ import annotations

import time

import numpy as np

from ...core.backend import xp_of
from ...core.lte import nbiot as nb
from ...core.types import DemodResult, Event, OutOfSpan, Payload
from ...stage2_verify.waveforms import nbiot as s2
from ..base import Demodulator, integrity_from

WAVEFORM_ID = "nbiot"
CHECK_BITS = 16.0


def _from_handoffs(vers, R: int):
    """[(state, row in its Y)] of verifier results over these rows (each from NbiotVerifier.verify_batch: its handoff
    holds its batch's device state and its row there), else None (a result without one: search here)."""
    if vers is None or len(vers) != R:
        return None
    out = []
    for v in vers:
        st = v.handoff.get("_state") if v is not None else None
        if st is None or "Y" not in st:
            return None
        out.append((st, int(v.handoff.get("_row", 0))))
    return out


def demod_batch(x, fs: float, fcs, vers=None, n_valid=None) -> list[DemodResult]:
    """Batched stage 3 (module docstring): rows x (R, N) at fs, carriers fcs (R,), the verifier's results for the same
    rows (their device states are reused, each row decoded from its own row of its batch's grid; without them the
    stage-2 search runs here). One DemodResult per row; rows whose NSSS gave no cell (no verifier result, or a search
    with fewer than s2.MIN_FRAMES frames) are not decoded. Every row is decoded from its own frames (phase 8F2: the
    rows of one device state are decoded in one npbch_decode_batch; a row's blocks are its own)."""
    t0 = time.time()
    x2 = x if x is None or x.ndim == 2 else x[None, :]
    R = len(fcs)
    where = _from_handoffs(vers, R)
    if where is None:
        res, st = s2.search(x2, fs, n_valid)
        parts = st.get("parts") or [(np.arange(R), st)]
        where = [(parts[int(st["part"][i])][1], int(st["index"][i])) if "part" in st else (st, i) for i in range(R)]
        rows = [r if r.get("frames", 0) >= s2.MIN_FRAMES else None for r in res]
        pci = [r["pci"] if r else 0 for r in rows]
        nf8 = [r["nf8_first"] if r else 0 for r in rows]
        f_c = [float(fcs[i]) + rows[i]["f_centre_hz"] if rows[i] else float(fcs[i]) for i in range(R)]
        use = [r is not None for r in rows]
        win = [(r["o"] / where[i][0]["fs_z"], (r["o"] + r["frames"] * 10 * where[i][0]["SF"]) / where[i][0]["fs_z"]) if r
               else (0.0, 0.0) for i, r in enumerate(rows)]
    else:
        pci = [int(v.handoff["pci"]) for v in vers]
        nf8 = [int(v.handoff["nf8_first"]) for v in vers]
        f_c = [float(v.handoff["anchor_centre_hz"]) for v in vers]
        use = [True] * R
        win = [v.handoff["window_s"] for v in vers]
    out: list = [None] * R
    groups: dict = {}                                    # device state -> the rows decoded from it
    for i in range(R):
        st = where[i][0]
        if use[i] and st.get("F", 0) >= s2.MIN_FRAMES:
            groups.setdefault(id(st), (st, []))[1].append(i)
        else:
            out[i] = DemodResult(WAVEFORM_ID, attempted=True, evidence="no NB-IoT cell found (NPSS / NSSS)")
    for st, idx in groups.values():
        rows_y = [where[i][1] for i in idx]
        Y = st["Y"][:, :, 2]
        if rows_y != list(range(int(Y.shape[0]))):
            xp = xp_of(Y)
            Y = Y[xp.asarray(np.asarray(rows_y, dtype=np.int64))]
        ok, b, ports, mib, metric, first = nb.npbch_decode_batch(Y, [pci[i] for i in idx], [nf8[i] for i in idx])
        for j, i in enumerate(idx):
            out[i] = _result(i, ok[j], b[j], ports[j], mib[j], metric[j], first[j], pci[i], f_c[i], win[i][0], st["fs_z"],
                             st["SF"], True)
    dt = time.time() - t0
    for d in out:
        d.seconds = dt / max(R, 1)
    return out


def _result(i, ok, b, ports, mib, metric, first, pci, f_c, w0, fs_z, SF, use) -> DemodResult:
    d = DemodResult(WAVEFORM_ID, attempted=True)
    if not use:
        d.evidence = "no NB-IoT cell found (NPSS / NSSS)"
        return d
    blocks = [m for m in range(len(first)) if first[m] >= 0]
    d.n_tried = nb.NPBCH_HYPS * len(blocks)
    d.search = {"tried": d.n_tried, "blocks": len(blocks)}
    d.fields = {"pci": int(pci), "anchor_centre_hz": round(f_c), "npbch_blocks": len(blocks)}
    d.depth = "D1"
    d.variant = "NB-IoT"
    d.encryption = "not read (MIB-NB not decoded)"
    events = []
    passed = [m for m in blocks if ok[m]]
    for m in passed:
        # the block's NPBCH subframes: frames first[m] .. first[m] + 7, subframe 5 after the NPSS subframe of each
        t_a = w0 + (first[m] * 10 + 5) * 1e-3
        t_b = w0 + ((first[m] + 7) * 10 + 6) * 1e-3
        events.append(Event(t_a, t_b, f_c - 90e3, f_c + 90e3, kind="NPBCH block", bits=CHECK_BITS, group=int(pci),
                            identity={"pci": int(pci)}, stats={"b": int(b[m]), "ports": int(ports[m])}))
    d.events = events
    d.n_ok = len(passed)
    d.integrity_bits = integrity_from([e.bits for e in events], d.n_tried)
    d.ok = bool(passed)
    d.fields["npbch_crc_pass"] = len(passed)
    if passed:
        m0 = passed[0]
        f = nb.parse_mib_nb(mib[m0])
        same_ports = all(int(ports[m]) == int(ports[m0]) for m in passed)
        # consecutive blocks: b advances by one a block (and the SFN MSBs when b wraps)
        consec = all((int(b[m]) - int(b[m0]) - (m - m0)) % 8 == 0 for m in passed)
        d.fields.update(f)
        d.fields.update({"ports": int(ports[m0]), "frame_number": int(f["sfn_msb4"]) * 64 + int(b[m0]) * 8,
                         "blocks_consistent": bool(same_ports and consec),
                         "viterbi_metric": round(float(np.mean([metric[m] for m in passed])), 3)})
        d.depth = "D4"
        d.payload = Payload.CLEAR
        d.encryption = "none at PHY: MIB-NB is broadcast"
        d.evidence = (f"NB-IoT PCI {pci}, MIB-NB CRC-16 passes in {len(passed)} of {len(blocks)} NPBCH blocks "
                      f"({int(ports[m0])} port{'s' if ports[m0] > 1 else ''}, blocks {'consecutive' if consec else 'NOT consecutive'}): "
                      f"{f['operation_mode']}" + (f", raster offset {f['raster_offset_khz']:+g} kHz" if 'raster_offset_khz' in f else "")
                      + f"; {d.integrity_bits:.1f} integrity bits")
    else:
        d.evidence = f"NB-IoT PCI {pci}: no NPBCH block passes its CRC-16 ({len(blocks)} blocks, 16 hypotheses each)"
    return d


class Nbiot(Demodulator):
    """NPBCH / MIB-NB of an NB-IoT anchor carrier (cell from the NPSS / NSSS verifier)."""

    waveform_id = WAVEFORM_ID
    name = "NB-IoT downlink anchor (NPBCH, MIB-NB)"
    bandwidth_hz = s2.VERIFIER.bandwidth_hz
    oversample = s2.VERIFIER.oversample
    centre_rule = "box"
    min_snr_db = s2.VERIFIER.min_snr_db
    min_duration_s = 0.09
    cost = 2.0
    integrity = ("MIB-NB CRC-16 (0x1021, port mask 0x0000 / 0xFFFF) per NPBCH block of 8 frames, 16 hypotheses a block "
                 "(block position in the 64-frame period x port count); 16 bits a pass net of log2 C(16 blocks, passes)")
    open_fields = ("pci", "ports", "operation_mode", "raster_offset_khz", "frame_number", "hyper_sfn_lsb2",
                   "scheduling_info_sib1", "si_value_tag", "ab_enabled", "anchor_centre_hz")
    encryption = "none at PHY: MIB-NB is broadcast in the clear (user data is ciphered above the PHY, not reached)"
    sources = ("3GPP TS 36.211 10.2.4, 10.2.6, 6.3.4.3", "3GPP TS 36.212 6.4.1", "3GPP TS 36.331 MasterInformationBlock-NB",
               "srsRAN_4G npbch.c")
    evidence_form = "events"
    occupied_hz = 180e3

    rows_native = True

    def demod(self, em, ver=None):
        """On the band the verifier cut (box + 2 MHz) with its state; without a verified result, cut and search here."""
        t0 = time.time()
        h = ver.handoff if ver is not None and ver.verified else None
        bw = float(h["cut_hz"]) if h and "cut_hz" in h else s2.cut_width(em)
        try:
            iq, fs, ts = em.extract_cached(em.fc, bw, 1.0, min_s=self.min_duration_s)
        except OutOfSpan:
            return DemodResult(self.waveform_id, attempted=False, evidence="box not inside the source",
                               seconds=time.time() - t0)
        try:
            r = demod_batch(iq, fs, [em.fc], [ver] if h and "_state" in h else None)[0]
        except Exception as ex:  # noqa: BLE001  one bad emission must not stop a capture
            r = DemodResult(self.waveform_id, attempted=True, evidence=f"error {type(ex).__name__}: {str(ex)[:80]}")
        return self._finish(r, em, iq, fs, ts, t0)

    def _finish(self, r, em, iq, fs, ts, t0):
        r.attempted = True
        r.fields.setdefault("fc_hz", em.fc)
        self.place(r, em.fc, float(ts or 0.0), len(iq), fs)
        r.seconds = time.time() - t0
        return r

    def demod_many(self, ems, vers=None):
        """demod() of many emissions: host engine, demod() of each; device engine, every emission whose verify result
        holds its device state decoded in one demod_batch (one npbch_decode_batch per state), the others as demod()."""
        from ...core.lte import rows as R
        vers = list(vers) if vers is not None else [None] * len(ems)
        if not R.device_engine() or len(ems) <= 1:
            return [self.demod(em, v) for em, v in zip(ems, vers)]
        return R.guarded_many(self, "demod_many", len(ems), lambda: self._demod_many_device(ems, vers),
                              lambda i: self.demod(ems[i], vers[i]))

    def _demod_many_device(self, ems, vers):
        t0 = time.time()
        out: list = [None] * len(ems)
        batch = []
        for i, (em, ver) in enumerate(zip(ems, vers)):
            h = ver.handoff if ver is not None and ver.verified else None
            if not (h and "_state" in h):
                out[i] = self.demod(em, ver)
                continue
            bw = float(h["cut_hz"]) if "cut_hz" in h else s2.cut_width(em)
            try:
                iq, fs, ts = em.extract_cached(em.fc, bw, 1.0, min_s=self.min_duration_s)
            except OutOfSpan:
                out[i] = DemodResult(self.waveform_id, attempted=False, evidence="box not inside the source")
                continue
            batch.append((i, em, ver, iq, fs, ts))
        if batch:
            res = demod_batch(None, 0.0, [b[1].fc for b in batch], [b[2] for b in batch])
            for (i, em, ver, iq, fs, ts), r in zip(batch, res):
                out[i] = self._finish(r, em, iq, fs, ts, t0)
        dt = (time.time() - t0) / max(len(ems), 1)
        for r in out:
            r.seconds = dt
        return out

    def demod_iq(self, iq, fs, fc, ver=None):
        h = ver.handoff if ver is not None and ver.verified else None
        return demod_batch(iq, fs, [fc], [ver] if h and "_state" in h else None)[0]

    def demod_batch(self, x, fs, fcs, vers=None, n_valid=None):
        return demod_batch(x, fs, fcs, vers, n_valid)


DEMODULATOR = Nbiot()
