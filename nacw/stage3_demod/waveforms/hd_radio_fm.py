"""HD Radio FM (NRSC-5): PIDS logical channel -> Station Information Service (station ID, call sign, names, location,
service information), each PDU checked by its CRC.

Stage-3 demodulator (conventions in nacw/stage3_demod/base.py). From the verifier's handoff (symbol timing, CFO,
integer shift, block alignment, DBPSK polarity) it rebuilds the OFDM grids over the WHOLE record (the verifier looks at
its first 0.35 s only; no second search), reads the system control words of every block, fixes the frame-constant
fields (SCI, ASM, reserved, PSMI) by majority over blocks and the block count by BC0 + i, and then per complete L1
block (32 symbols, 92.88 ms):
  * reference symbols R (the differentially encoded words, bit 0 -> -1-j) -> data-aided channel per reference with a
    common phase per symbol, linear interpolation across each 19-subcarrier partition (nacw.core.dsp.nrsc5);
  * matched-filter soft bits of the 20 PM partitions (QPSK, I = column 2j, Q = 2j+1), per-sideband noise weighting;
  * PIDS: the 200 coded bits Interleaver II put in this block, depuncture [1 1 1 1 1 0], tail-biting Viterbi
    (K = 7, 133 / 171 / 165), descramble (x^11 + x^2 + 1), byte order undone, CRC (nacw.core.fec.nrsc5_pids).
Without a verifier result it runs the stage-2 front end and search itself and decodes only when that search verifies.

Integrity: 12 check bits per PDU that passes, net of the blocks tried: integrity_bits(12 n_ok, n_blocks, n_ok); the
block alignment comes from the reference subcarriers, not from the CRC, so the blocks are the only candidates. A PDU
that is constant (all zero / all one, or the bare scrambler sequence) never counts. ok needs two passes; three are
needed to reach 24 net bits (a 1 s record holds about ten blocks). The station identity repeated across PDUs is
evidence for the fields, not extra check bits.
Events (phase 5F): one per PDU whose CRC passed (12 bits), spanning its L1 block (32 OFDM symbols from the block start
at the verifier's symbol timing) and both sidebands (+-199 kHz around the station), identity the SIS station fields
it carried (facility ID, country, call sign, short name); pdu_check counts the band and any subset.
The CRC used is the one on air (16-bit register, x^16 + x^11 + x^3 + x + 1, truncated, XOR 0x955; gr-nrsc5 / nrsc5);
the CRC written in 1020s 4.11 (x^12 + x^11 + x^3 + x + 1) is also computed and reported (`crc_text_ok`): on the Austin
captures it passed on none of the PDUs the on-air check passed.
Payload: the audio (P1, HDC codec) is proprietary and is interleaved over a whole L1 frame (1.486 s, longer than the
1 s captures): `payload: proprietary`, not attempted. Encryption / access: the SIS service descriptors' Access bit
(1020s 4.6.1: 0 public, 1 restricted) where a Service Information PDU was read, else "not read". Station messages and
emergency-alert text are not read (identify, do not intercept).
"""
from __future__ import annotations

import time

import numpy as np

from ...core.backend import to_host, xp_of
from ...core.dsp import nrsc5 as N
from ...core.events import distinct, span_event
from ...core.fec import nrsc5_pids as P
from ...core.types import DemodResult, Payload
from ...stage2_verify.waveforms import hd_radio_fm as s2
from ..base import Demodulator, integrity_from, usable_handoff

WAVEFORM_ID = s2.WAVEFORM_ID
CHECK_BITS = 12
MIN_OK = 2
CONST_ROWS = (N.ROW_SCI, N.ROW_ASM1, N.ROW_RES1, N.ROW_ASM0, N.ROW_RES0) + N.ROW_PSMI


def _frame_words(words, bc0):
    """Per complete block: the r vector with the frame-constant rows by majority over blocks and BC = bc0 + i."""
    cons = {}
    for row in CONST_ROWS:
        v = [int(w.r_major[row]) for w in words if w.r_major[row] >= 0]
        cons[row] = int(np.mean(v) > 0.5) if v else (1 if row == N.ROW_ASM0 else 0)
    out = []
    for i, w in enumerate(words):
        if not w.complete:
            continue
        r = np.where(w.r_major < 0, 0, w.r_major).astype(np.int64)
        for row, v in cons.items():
            r[row] = v
        bc = w.bc if bc0 is None else (bc0 + i) % 16
        for j, row in enumerate(N.ROW_BC):
            r[row] = (bc >> (3 - j)) & 1
        out.append((w, r, bc))
    return out


def _accumulate(msgs: list[dict], f: dict) -> None:
    """Fold decoded SIS messages into the identity fields (votes per value)."""
    def vote(key, val):
        d = f.setdefault("_votes", {}).setdefault(key, {})
        d[val] = d.get(val, 0) + 1
    for m in msgs:
        mid = m.get("msg_id")
        if mid == 0:
            vote("country", m["country"])
            vote("facility_id", int(m["facility_id"]))
        elif mid == 1:
            vote("call_sign", m["call_sign"])
            vote("short_name", m["short_name"])
        elif mid == 2:
            f.setdefault("long_name_frames", {})[int(m["frame"])] = m["text"]
            f["long_name_n_frames"] = int(m["last_frame"]) + 1
        elif mid == 4:
            key = "latitude" if m.get("high") else "longitude"
            vote(key, m[key])
        elif mid in (6, 10):
            if m.get("category") == "audio":
                f.setdefault("audio_programs", {})[int(m["program"])] = {"type": int(m["program_type"]),
                                                                          "access": m["access"]}
            elif m.get("category") == "data":
                f.setdefault("data_services", {})[int(m["service_type"])] = {"access": m["access"],
                                                                              "mime_hash": int(m["mime_hash"])}
        elif mid == 7:
            f.setdefault("sis_parameters", {})[int(m["index"])] = int(m["value"])
        elif mid == 8:
            key = "universal_name_frames" if m.get("kind") == "universal_short_name" else "slogan_frames"
            f.setdefault(key, {})[int(m["frame"])] = m["text"]
        elif mid == 5:
            f["station_message_pdus"] = f.get("station_message_pdus", 0) + 1
        elif mid == 9:
            f["emergency_alert_pdus"] = f.get("emergency_alert_pdus", 0) + 1


def pdu_check(events, tried: int) -> tuple[float, bool, bool]:
    """(integrity bits, ok, weak) of a set of PDUs that passed (one Event each, CHECK_BITS): their bits net of the L1
    blocks tried in the whole record (integrity_from); ok with MIN_OK passes, weak below 24 net bits; PDUs of equal bits are one pass (2026-12-27). decode_hd and
    HdRadioFm.check_events (a track's own PDUs) count through here."""
    if not events:
        return 0.0, False, False
    events = distinct(events)
    bits = integrity_from([e.bits for e in events], tried)
    ok = len(events) >= MIN_OK
    return bits, ok, ok and bits < 24


def _station_identity(sis: dict) -> dict:
    """The station identity fields (IDENTITY_FIELDS) one SIS PDU carried: facility ID and country, call sign and short
    name."""
    out = {}
    for m in sis.get("messages", []) if sis.get("type") == 0 else []:
        if m.get("msg_id") == 0:
            out.update(country=m["country"], facility_id=int(m["facility_id"]))
        elif m.get("msg_id") == 1:
            out.update(call_sign=m["call_sign"], short_name=m["short_name"])
    return out


def _blocks_device(Y, jobs: list):
    """The complete L1 blocks of one or several grids on the device: their PM soft bits in one batch
    (nrsc5.pm_soft_bits_blocks), the 200 PIDS bits of every block gathered there and decoded by one tail-biting Viterbi
    batch (viterbi_tailbiting, K = 7, 133 / 171 / 165, depunctured; LLR sign: positive = 0, so the soft bits (+ = 1) are
    negated), one transfer of the decoded bits and metrics; descrambling, the CRC and the SIS fields on the host
    (nrsc5_pids._finish). Y (n_sym, 2048) or (B, n_sym, 2048); jobs [(row of Y, shift, blk)] with blk [(block start,
    r bits, BC)]. Returns per job (PmBlock records without their soft bits, decode dicts as decode_pids_batch's)."""
    from ...core.fec.viterbi_batch import viterbi_tailbiting
    xp = xp_of(Y)
    flat = [(j, row, sh, s0, r, bc) for j, (row, sh, blk) in enumerate(jobs) for s0, r, bc in blk]
    out = [([], []) for _ in jobs]
    if not flat:
        return out
    nb = len(flat)
    soft, st = N.pm_soft_bits_blocks(Y, np.array([f[2] for f in flat]), np.array([f[3] for f in flat]),
                                     np.stack([N.ref_symbols_abs(f[4]) for f in flat]),
                                     rows=None if Y.ndim == 2 else np.array([f[1] for f in flat]))
    pids = soft.reshape(nb, -1)[:, xp.asarray(P.pids_positions())]                         # (nb, 200)
    keep = np.flatnonzero(np.tile(np.array(P.PUNCTURE_2_5, bool), 40))
    llr = xp.zeros((nb, 240), dtype=xp.float32)
    llr[:, xp.asarray(keep)] = -pids
    bits, metric = viterbi_tailbiting(llr, K=P.CODE.K, gens=tuple(int(g) for g in P.CODE.gens))
    hb = to_host(xp.concatenate([bits.astype(xp.float32), metric.astype(xp.float32)[:, None]], axis=1))
    for i, (j, _, _, s0, _, bc) in enumerate(flat):
        out[j][0].append(N.PmBlock(int(s0), int(bc), None, st[i, 0:2], st[i, 2:4], st[i, 4:6], st[i, 6:8]))
        out[j][1].append(P._finish(hb[i, :P.PIDS_BITS].astype(np.uint8), float(hb[i, P.PIDS_BITS])))
    return out


def _handoff(iq, fs: float, handoff: dict | None):
    """The handoff to decode with: the verifier's, else the stage-2 search's when it verifies (None: it does not)."""
    if handoff is not None:
        return handoff
    r = s2.search_looks(iq, fs)[0]
    if not r.get("ok") or r["best"]["log10_pfa"] > s2.VERIFY_MAX_LOG10_PFA:
        return None
    b = r["best"]
    per = r["per_sideband"]
    return {"t0": r["t0"], "cfo_hz": r["cfo_hz"], "shift": b["shift"], "align": b["align"], "flip": b["flip"],
            "theta": b["theta"], "side_rate": [per["lower"]["rate"], per["upper"]["rate"]], "psmi": r["psmi"]}


def _weights(h: dict):
    sr = h.get("side_rate", [1.0, 1.0])
    wts = np.array([max(0.0, 2 * sr[0] - 1)] * 11 + [max(0.0, 2 * sr[1] - 1)] * 11)
    return wts if wts.sum() > 0 else None


def _blocks(words, bc0, sym_e, n_sym: int) -> list:
    """[(block start, r bits, BC)] of the complete L1 blocks inside the grid whose symbols all carry energy."""
    return [(w.block_start, r, bc) for w, r, bc in _frame_words(words, bc0)
            if not (w.block_start < 0 or w.block_start + N.BLKSZ > n_sym or np.any(sym_e[w.block_start: w.block_start + N.BLKSZ] <= 0))]


def decode_hd(iq, fs: float, handoff: dict | None = None, fc: float = 0.0) -> DemodResult:
    t_start = time.time()
    d = DemodResult(WAVEFORM_ID)
    h = _handoff(iq, fs, handoff)
    if h is None:
        d.evidence = "no NRSC-5 reference sync (stage-2 search did not verify): PIDS not attempted"
        d.seconds = time.time() - t_start
        return d
    fe = s2.front_end(iq, fs, max_s=None)                                                   # the whole record
    Y = N.ofdm_symbols(fe.z, h["t0"], h["cfo_hz"], n_valid=fe.n_valid)
    Y = Y[0] if Y.ndim == 3 else Y
    xp = xp_of(Y)
    words = N.scd_words(Y, int(h["shift"]), int(h["align"]), float(h["theta"]), int(h["flip"]), weights=_weights(h))
    bc0, n_bc_ok, n_bc = s2._fit_bc(words)
    sym_e = to_host((xp.abs(Y) ** 2).sum(axis=-1))                                          # per-symbol energy
    blk = _blocks(words, bc0, sym_e, int(Y.shape[0]))
    if xp is np:                       # the host: block by block (the reference)
        pbs = [N.pm_soft_bits(Y, int(h["shift"]), s0, N.ref_symbols_abs(r), bc) for s0, r, bc in blk]
        pos = P.pids_positions()
        decoded = P.decode_pids_batch(np.array([pb.soft.reshape(-1)[pos] for pb in pbs]).reshape(-1, P.PIDS_B))
    else:                              # the device (phase 8F3): every block at once, the PIDS Viterbi on the device
        pbs, decoded = _blocks_device(Y, [(0, int(h["shift"]), blk)])[0]
    return _finish(d, h, fc, fe.fs, (bc0, n_bc_ok, n_bc), pbs, decoded, t_start)


def decode_hd_rows(X, fs: float, hs: list, fcs: list) -> list:
    """decode_hd of the rows of X (B, n) (one length) that all have a handoff (phase 8F3, the device's demod_rows): one front end over
    the rows, every row's own OFDM symbols (ofdm_symbols(per_row=True)), the system control transitions and symbol
    energies of every row in one transfer, every complete block of every row through one _blocks_device batch."""
    t_start = time.time()
    xp = xp_of(X)
    B = len(hs)
    fe = s2.front_end(X, fs, max_s=None)                                                    # X (B, n): one length
    Y, n_rows = N.ofdm_symbols(fe.z, np.array([int(h["t0"]) for h in hs]), np.array([float(h["cfo_hz"]) for h in hs]),
                               n_valid=fe.n_valid, per_row=True)
    parts = []
    for b, h in enumerate(hs):
        Yb = Y[b, : n_rows[b]]
        parts += [N.scd_transitions_dev(Yb, int(h["shift"]), float(h["theta"]), int(h["flip"])).astype(xp.float64).reshape(-1),
                  (xp.abs(Yb) ** 2).sum(axis=-1).astype(xp.float64)]
    host = to_host(xp.concatenate(parts))
    i, rows = 0, []
    for b, h in enumerate(hs):
        L = max(int(n_rows[b]) - 1, 0) * 22
        soft, sym_e = host[i: i + L].reshape(-1, 22), host[i + L: i + L + int(n_rows[b])].astype(np.float32)
        i += L + int(n_rows[b])
        words = N.scd_words(Y[b, : n_rows[b]], int(h["shift"]), int(h["align"]), float(h["theta"]), int(h["flip"]),
                            weights=_weights(h), soft=soft)
        bcs = s2._fit_bc(words)
        rows.append((bcs, _blocks(words, bcs[0], sym_e, int(n_rows[b]))))
    done = _blocks_device(Y, [(b, int(h["shift"]), rows[b][1]) for b, h in enumerate(hs)])
    out = []
    for b, h in enumerate(hs):
        out.append(_finish(DemodResult(WAVEFORM_ID), h, fcs[b], fe.fs, rows[b][0], done[b][0], done[b][1], t_start))
    dt = (time.time() - t_start) / max(B, 1)
    for d in out:
        d.seconds = dt
    return out


def _finish(d: DemodResult, h: dict, fc: float, fs_z: float, bcs: tuple, pbs: list, decoded: list, t_start: float) -> DemodResult:
    """The result of one row from its decoded blocks (PDUs, fields, events, integrity, evidence)."""
    bc0, n_bc_ok, n_bc = bcs
    fields: dict = {}
    blocks, n_tried, n_ok, n_text_ok, mers, snrs, metrics = [], 0, 0, 0, [], [], []
    events = []
    t0_z = float(h["t0"])
    for pb, res in zip(pbs, decoded):
        bc = pb.bc
        n_tried += 1
        good = res["crc_ok"] and not res["constant"]
        n_ok += int(good)
        n_text_ok += int(res["crc_text_ok"] and not res["constant"])
        mers.append(pb.mer_db)
        snrs.append(pb.snr_db)
        metrics.append(res["metric"])
        info = {"bc": bc, "crc_ok": bool(good), "mer_db": [round(float(x), 1) for x in pb.mer_db]}
        if good:
            sis = res["sis"]
            a = (t0_z + pb.block_start * N.NSYM) / fs_z                   # symbol s starts at t0 + s x 2160 (z samples)
            events.append(span_event(a, a + N.BLKSZ * N.NSYM / fs_z, fc, s2.CHANNEL_HZ, "PIDS PDU", bits=float(CHECK_BITS),
                                     identity=_station_identity(sis), stats={"bc": int(bc)}, group=hash(np.asarray(res["pdu"], dtype=np.uint8).tobytes())))
            info["msgs"] = [m.get("msg") for m in sis.get("messages", [])] if sis.get("type") == 0 else ["llds"]
            if sis.get("type") == 0:
                _accumulate(sis["messages"], fields)
                fields.setdefault("time_locked", sis["time_locked"])
        blocks.append(info)
    votes = fields.pop("_votes", {})
    for k, v in votes.items():
        fields[k] = max(v.items(), key=lambda kv: kv[1])[0]
        if len(v) > 1:
            fields[k + "_votes"] = {str(a): c for a, c in v.items()}
    if "long_name_frames" in fields:
        fr = fields["long_name_frames"]
        n_fr = fields.get("long_name_n_frames", len(fr))
        fields["long_name"] = "".join(fr[i] for i in sorted(fr))
        fields["long_name_complete"] = all(i in fr for i in range(n_fr))
    if "universal_name_frames" in fields:
        fields["universal_short_name"] = "".join(v for _, v in sorted(fields["universal_name_frames"].items()))
    psmi = h.get("psmi")
    mode = N.PSMI_NAMES.get(psmi, f"PSMI {psmi}") if psmi is not None else None
    mer = np.mean(np.array(mers), axis=0) if mers else None
    fields.update({"service_mode": mode, "psmi": psmi, "bc_first": bc0, "bc_consistent_blocks": f"{n_bc_ok}/{n_bc}",
                   "pdus_ok": n_ok, "pdus_tried": n_tried, "crc_text_ok": n_text_ok,
                   "mer_db_rf_upper_lower": (None if mer is None else [round(float(x), 1) for x in mer]),
                   "ref_snr_db_rf_upper_lower": (None if not snrs else [round(float(x), 1) for x in np.mean(snrs, axis=0)]),
                   "viterbi_metric_median": (round(float(np.median(metrics)), 3) if metrics else None),
                   "carrier_offset_hz": round(-(float(h["cfo_hz"]) + int(h["shift"]) * N.DF), 1),
                   "blocks": blocks[:16]})
    d.fields = fields
    d.n_tried = n_tried
    d.n_ok = n_ok
    d.events, d.search = events, {"tried": n_tried}
    d.integrity_bits, d.ok, d.weak = pdu_check(events, n_tried)
    d.variant = mode or ""
    d.payload = Payload.PROPRIETARY
    progs = fields.get("audio_programs", {})
    if progs:
        d.encryption = "SIS audio service descriptors (Access bit): " + ", ".join(
            f"program {k} {v['access']}" for k, v in sorted(progs.items()))
    else:
        d.encryption = "not read (no Service Information PDU decoded)"
    ident = fields.get("call_sign") or fields.get("universal_short_name")
    if d.ok and (ident or "facility_id" in fields):
        d.depth = "D3"
    elif d.ok:
        d.depth = "D2"
    elif n_tried:
        d.depth = "D1"
    idtxt = ", ".join(x for x in (
        (f"call sign {ident}" if ident else ""),
        (f"facility ID {fields['facility_id']} ({fields.get('country', '?')})" if "facility_id" in fields else ""),
        (f"long name '{fields['long_name']}'" if fields.get("long_name") else "")) if x)
    d.evidence = (f"PIDS: {n_ok}/{n_tried} PDUs pass the CRC-12 ({d.integrity_bits:.1f} bits net)"
                  + (f"; {idtxt}" if idtxt else "") + (f"; {mode}" if mode else "")
                  + (f"; MER {fields['mer_db_rf_upper_lower']} dB (RF-upper / RF-lower sideband)" if mer is not None else "")
                  + (" (fewer than 24 bits net: not confirmed)" if d.weak else "" if d.ok
                     else " (fewer than two PDUs: not confirmed)" if n_tried else "; no complete L1 block"))
    d.seconds = time.time() - t_start
    return d


class HdRadioFm(Demodulator):
    """NRSC-5 FM: PIDS -> Station Information Service with its CRC."""

    waveform_id = WAVEFORM_ID
    name = "HD Radio FM (NRSC-5 PIDS / SIS)"
    bandwidth_hz = s2.VERIFIER.bandwidth_hz
    oversample = s2.VERIFIER.oversample
    centre_rule = s2.VERIFIER.centre_rule
    min_snr_db = 0.0
    cost = 3.0
    integrity = ("SIS PDU CRC (on air: 16-bit register x^16 + x^11 + x^3 + x + 1 truncated to 12 bits, XOR 0x955), 12 bits "
                 "per PDU net of the L1 blocks tried; two passes for ok, 24 net bits (three PDUs) to confirm; constant "
                 "PDUs excluded")
    open_fields = ("service_mode", "psmi", "bc_first", "pdus_ok", "pdus_tried", "call_sign", "short_name",
                   "universal_short_name", "country", "facility_id", "long_name", "slogan_frames", "latitude",
                   "longitude", "audio_programs", "data_services", "sis_parameters", "time_locked",
                   "mer_db_rf_upper_lower", "ref_snr_db_rf_upper_lower", "carrier_offset_hz")
    encryption = ("SIS service descriptors carry an Access bit per audio program / data service (0 public, 1 restricted); "
                  "the HDC audio itself is proprietary and not decoded")
    sources = ("NRSC-5-E / SY_IDD_1011s rev H (8.2, 9.3, 10.2.4, 10.4.1, 12.2, 12.3)", "SY_IDD_1020s rev K (4, 4.1-4.6, 4.11)",
               "theori-io/nrsc5 decode.c, pids.c", "argilo/gr-nrsc5 sis_encoder_impl.cc, l1_fm_encoder_impl.cc")

    evidence_form = "events"            # one event per PDU whose CRC passed (12 bits, its L1 block); two for ok, 24 bits net
    min_checks = MIN_OK

    def check_events(self, events, search):
        """pdu_check over these PDUs with the L1 blocks tried in the whole record."""
        return pdu_check(events, int(search.get("tried", len(events))))

    def demod_iq(self, iq, fs, fc, ver=None):
        return decode_hd(iq, fs, usable_handoff(ver, fc, fs), fc=fc)

    # phase 8F3: the batched contract, native. Rows with the verifier's handoff are grouped by length and decoded together
    # (decode_hd_rows: one front end, every block of every row in one soft-bit batch and one Viterbi batch); a row without
    # it (no verified search to start from) and a group of one go through demod_iq.
    rows_native = True
    row_bytes_factor = 10.0           # pool peak of one call / its rows' bytes: 8.7 at 4 rows of 1 s (phase 8F3)

    def demod_rows(self, X, fs, rows):
        from ...core.ble.rows import by_length, stack_rows
        out = [None] * len(rows)
        hs = [usable_handoff(row.ver, row.fc, fs) for row in rows]
        for i, h in enumerate(hs):
            if h is None:
                out[i] = self.row_result(X[i], fs, rows[i])
        todo = [i for i, h in enumerate(hs) if h is not None]
        groups = by_length([rows[i] for i in todo], [X[i] for i in todo])
        for n, ids in groups.items():
            idx = [todo[j] for j in ids]
            if len(idx) == 1:
                out[idx[0]] = self.row_result(X[idx[0]], fs, rows[idx[0]])
                continue
            Z = stack_rows(X, idx, n)
            for i, d in zip(idx, decode_hd_rows(Z, fs, [hs[i] for i in idx], [rows[i].fc for i in idx])):
                out[i] = d
        return out


DEMODULATOR = HdRadioFm()
