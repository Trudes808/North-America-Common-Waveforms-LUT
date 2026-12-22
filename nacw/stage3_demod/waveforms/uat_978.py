"""UAT 978 MHz: Reed-Solomon decode of the ADS-B messages (RS(30,18) Basic, RS(48,34) Long) and of the ground uplink
(6 interleaved RS(92,72) blocks) -> address, qualifier, payload type, callsign, position; ground-station header.

Stage-3 demodulator of UAT. It takes the sync hits the verifier found and measured (stage2_verify/waveforms/uat_978.py:
front end, both sync words, the DC of each sync) and, without searching again, slices the bits after each sync at the
hit's bit phase (then the two neighbouring phases), subtracts the sync's DC, packs them MSB first and decodes them as
dump978 does (nacw/core/fec/uat_fec.py): an ADS-B sync is tried as Long (type code != 0) then Basic (type code 0), an
uplink sync as the 6-block interleaved uplink. When those fail the other polarity is tried (an ADS-B sync is an
inverted uplink sync and vice versa: spectrally inverted captures). Without a verifier result it runs the stage-2
front end and search itself.

Integrity (phase 6B round 2, the joint form of nacw/stage3_demod/base.py): every frame that decodes was located by
one of the verifier's sync hits (36 bits within 3 errors, 4 patterns: p = 4 ball(36, 3) / 2^36 per window, -log2 p =
21.1 bits: s2.HIT_LOG10_P, path A's term; consistency and framing are not required of it and not counted) and its
check is rs.decode_bits(n, k, 8, e) of the code that decoded (c = 96 for a clean Basic frame, 112 Long, 6 x 160
uplink; less after e corrections) at one of m hypotheses tried at that hit: the 3 bit phases x the codes its burst
holds (Long and Basic for an ADS-B reading, the uplink for an uplink reading, each polarity: _check_tries; 3 for a
Basic burst, 6 Long, 9 uplink). k such frames among the N windows of the verifier's search (36-bit windows inside
the padded bursts x 4 bit phases) are worth sum (c - log2 m + 21.1) - log2 C(N, k). One clean Long frame: 130.5 -
log2 N, 117.0 bits in the 50 ms test record (N = 11704) where the integrity form gave 112 - log2 7 = 109.2; what it
changes is the heavily corrected frame: a Basic frame after 6 corrections (c = 28.9) is worth 48.3 - log2 N, 34.8
there, where 28.9 - log2 n_tried falls below 24 once 29 hypotheses are tried in the record.
A sync alone is never `ok` (the legacy decoder returned `ok` on two syncs with no check).
Fields (dump978 uat_decode.c): payload type code and address qualifier (byte 0), 24-bit address
(bytes 1-3), state vector latitude / longitude / altitude / NIC (bytes 4-11), mode status callsign base-40 and
emitter category (bytes 17-22, payload types 1 and 3); uplink header: ground-station latitude / longitude, position
valid, UTC coupled, application data valid, slot ID, TIS-B site ID (bytes 0-7).
Events (phase 5F): one per frame that decodes (its RS decode bits; an uplink's six blocks together, with its hit's sync
term in log10_p and stats["check_tries"]), over the frame (sync + 240 / 384 / 4416 bits) on its own carrier, never its
address; search = the hypotheses tried ("tried") and the verifier's windows ("windows"); the base check_events (the
joint form, one frame is ok).
Payload: UAT has no encryption (DO-282B; catalog: "None. Anonymous mode hides identity, not content"): clear when a
frame decodes.
"""
from __future__ import annotations

import time

import numpy as np

from ...core.backend import to_host, xp_of
from ...core.dsp import fsk_rows as fr
from ...core.fec import uat_fec
from ...core.fec.rs import decode_bits
from ...core.fec.rs_batch import RsBatch
from ...core.types import DemodResult, Payload
from ...stage2_verify.waveforms import uat_978 as s2
from ..base import Demodulator, usable_handoff

WAVEFORM_ID = s2.WAVEFORM_ID
UAT_RATE = s2.UAT_RATE
UAT_FS = s2.UAT_FS
UAT_SYNC_ADSB = s2.UAT_SYNC_ADSB
UAT_SYNC_UPLINK = s2.UAT_SYNC_UPLINK

BASE40 = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ  .."            # dump978 base40_alphabet
ADDRESS_QUALIFIERS = ("ICAO address via ADS-B", "reserved (national use)", "ICAO address via TIS-B",
                      "TIS-B track file address", "Vehicle address", "Fixed ADS-B Beacon Address", "ADS-R / other",
                      "reserved (7)")
PHASE_OFFSETS = (0, -1, 1)
MAX_HITS = 400


# ------------------------------------------------------------------------------------------ field parsing (host)
def _lat_lon(b0: int, b1: int, b2: int, b3: int, b4: int, b5: int) -> tuple[float, float]:
    """dump978: 23-bit latitude and 24-bit longitude in units of 360 / 2^24 degrees (bytes 4-9 of an SV, 0-5 of an
    uplink header)."""
    raw_lat = (b0 << 15) | (b1 << 7) | (b2 >> 1)
    raw_lon = ((b2 & 0x01) << 23) | (b3 << 15) | (b4 << 7) | (b5 >> 1)
    lat = raw_lat * 360.0 / 16777216.0
    lon = raw_lon * 360.0 / 16777216.0
    return (lat - 180 if lat > 90 else lat), (lon - 360 if lon > 180 else lon)


def parse_adsb(data: bytes) -> dict:
    """HDR, SV and (payload types 1, 3) MS of an ADS-B / TIS-B / ADS-R message (dump978 uat_decode.c)."""
    f = data
    out = {"payload_type": f[0] >> 3, "address_qualifier": f[0] & 7, "address": f"{(f[1] << 16) | (f[2] << 8) | f[3]:06X}"}
    nic = f[11] & 15
    lat, lon = _lat_lon(f[4], f[5], f[6], f[7], f[8], f[9])
    raw_lat = (f[4] << 15) | (f[5] << 7) | (f[6] >> 1)
    raw_lon = ((f[6] & 1) << 23) | (f[7] << 15) | (f[8] << 7) | (f[9] >> 1)
    if nic or raw_lat or raw_lon:
        out["lat"], out["lon"] = round(lat, 5), round(lon, 5)
    raw_alt = (f[10] << 4) | (f[11] >> 4)
    if raw_alt:
        out["altitude_ft"] = (raw_alt - 1) * 25 - 1000
        out["altitude_type"] = "geometric" if f[9] & 1 else "barometric"
    out["nic"] = nic
    if out["address_qualifier"] in (2, 3):
        out["tisb_site_id"] = f[16] & 0x0F
    else:
        out["utc_coupled"] = bool(f[16] & 0x08)
    if out["payload_type"] in (1, 3) and len(f) >= 27:
        v1, v2, v3 = (f[17] << 8) | f[18], (f[19] << 8) | f[20], (f[21] << 8) | f[22]
        cs = (BASE40[(v1 // 40) % 40] + BASE40[v1 % 40] + BASE40[(v2 // 1600) % 40] + BASE40[(v2 // 40) % 40]
              + BASE40[v2 % 40] + BASE40[(v3 // 1600) % 40] + BASE40[(v3 // 40) % 40] + BASE40[v3 % 40])
        out["emitter_category"] = (v1 // 1600) % 40
        out["callsign"] = cs.rstrip()
        out["callsign_type"] = "callsign" if f[26] & 0x02 else "squawk"
        out["transmit_mso"] = (f[24] >> 2) & 0x3F
    return out


def parse_uplink(data: bytes) -> dict:
    """The 8-byte UAT-specific header of a ground uplink (dump978 uat_decode_uplink_mdb)."""
    lat, lon = _lat_lon(data[0], data[1], data[2], data[3], data[4], data[5])
    return {"lat": round(lat, 5), "lon": round(lon, 5), "position_valid": bool(data[5] & 0x01),
            "utc_coupled": bool(data[6] & 0x80), "app_data_valid": bool(data[6] & 0x20), "slot_id": data[6] & 0x1F,
            "tisb_site_id": data[7] >> 4}


# ------------------------------------------------------------------------------------------ bits of the hits
def _gather(soft, hits: list[dict], n_bits: int) -> tuple[np.ndarray, list[tuple[int, int]], np.ndarray]:
    """Soft values after the sync of every (hit, phase offset), DC removed: (rows, n_bits) float32 on the host (one
    transfer), the rows' (hit, offset) and the number of bits available per row."""
    xp = xp_of(soft)
    P, n_sym = soft.shape
    rows, ph, sy, dc = _alignments(hits, P)
    if not rows:
        return np.zeros((0, n_bits), dtype=np.float32), rows, np.zeros(0, dtype=np.int64)
    pi = xp.asarray(np.array(ph))
    si = xp.asarray(np.array(sy))
    idx = si[:, None] + xp.arange(n_bits)[None, :]
    vals = to_host(soft[pi[:, None], xp.minimum(idx, n_sym - 1)]).astype(np.float32)
    avail = np.maximum(n_sym - np.array(sy), 0)
    return vals - np.array(dc, dtype=np.float32)[:, None], rows, avail


def _alignments(hits: list[dict], P: int) -> tuple[list, list, list, list]:
    """The (hit, phase offset) rows tried, and the phase row, first symbol after the sync and sync DC of each."""
    rows, ph, sy, dc = [], [], [], []
    for i, h in enumerate(hits):
        for o in PHASE_OFFSETS:
            p, s = h["phase"] + o, h["sym"] + s2.SYNC_LEN
            if p < 0:
                p, s = p + P, s - 1
            elif p >= P:
                p, s = p - P, s + 1
            rows.append((i, o))
            ph.append(p)
            sy.append(s)
            dc.append(h.get("dc_hz", 0.0))
    return rows, ph, sy, dc


class _Decoded:
    """Every Reed-Solomon hypothesis of every hit of a device call, decoded together: the bits after each sync packed on
    the device, the Long, Basic and uplink words of every (hit, bit phase, polarity) the burst holds through one RsBatch
    call per code, one transfer. decode(r, ...) is what uat_fec.decode_adsb / decode_uplink give on row r."""

    RS = {"long": RsBatch(uat_fec.UAT_GF_POLY, uat_fec.UAT_FCR, uat_fec.LONG_BYTES - uat_fec.LONG_DATA),
          "basic": RsBatch(uat_fec.UAT_GF_POLY, uat_fec.UAT_FCR, uat_fec.BASIC_BYTES - uat_fec.BASIC_DATA),
          "uplink": RsBatch(uat_fec.UAT_GF_POLY, uat_fec.UAT_FCR, uat_fec.UPLINK_BLOCK_BYTES - uat_fec.UPLINK_BLOCK_DATA)}
    SIZE = {"long": (uat_fec.LONG_BYTES, uat_fec.LONG_DATA), "basic": (uat_fec.BASIC_BYTES, uat_fec.BASIC_DATA)}

    def __init__(self, s, row, ph, sy, dc, patterns: list[str], nb: np.ndarray):
        import cupy as cp
        n_bytes = uat_fec.UPLINK_BYTES if (nb >= uat_fec.UPLINK_BITS).any() else uat_fec.LONG_BYTES
        R = len(row)
        base = (np.asarray(row, dtype=np.int64) * s.P + np.asarray(ph, dtype=np.int64)) * s.S
        raw = cp.empty((R, n_bytes), dtype=cp.uint8)
        fr.kernel("uat_bytes", "raw float32 v, raw int64 t, raw float32 dc, int64 R, int64 M", "uint8 b", """
            long long r = i / M, k = t[r] + 8 * (i - r * M);
            unsigned int acc = 0;
            for (int j = 0; j < 8; ++j) acc = (acc << 1) | (k + j < t[R + r] && v[k + j] - dc[r] > 0.0f ? 1u : 0u);
            b = (unsigned char)acc;""")(s.v, fr._i64(base + np.asarray(sy), base + s.n_sym[np.asarray(row)]),
                                        cp.asarray(np.array(dc, dtype=np.float32)), R, n_bytes, raw)
        self.at: dict = {}
        want: dict = {"long": [], "basic": [], "uplink": []}
        for r in range(R):
            for code, inv in _hypotheses(patterns[r]):
                kinds = [k for k, m in (("long", uat_fec.LONG_BITS), ("basic", uat_fec.BASIC_BITS)) if nb[r] >= m] if code == "adsb" \
                    else (["uplink"] if nb[r] >= uat_fec.UPLINK_BITS else [])
                for k in kinds:
                    self.at[(r, k, inv)] = len(want[k])
                    want[k].append((r, inv))
        reads, names = [], []
        for k, w in want.items():
            if not w:
                continue
            sel = raw[cp.asarray(np.array([r for r, _ in w], dtype=np.int64))] ^ cp.asarray(np.array([255 * inv for _, inv in w], dtype=np.uint8))[:, None]
            if k == "uplink":                            # transmitted byte 6 i + b is byte i of block b
                words = sel.reshape(len(w), uat_fec.UPLINK_BLOCK_BYTES, uat_fec.UPLINK_BLOCKS).transpose(0, 2, 1).reshape(-1, uat_fec.UPLINK_BLOCK_BYTES)
                keep = uat_fec.UPLINK_BLOCK_DATA
            else:
                words, keep = sel[:, : self.SIZE[k][0]], self.SIZE[k][1]
            fixed, e = self.RS[k].decode(cp.ascontiguousarray(words), fused=True)
            reads += [fixed[:, :keep], e]
            names.append(k)
        got = fr.fetch(*reads)
        self.res = {k: (got[2 * i], got[2 * i + 1]) for i, k in enumerate(names)}

    def decode(self, r: int, code: str, inv: bool, nb: int) -> uat_fec.UatDecode:
        if code == "uplink":
            out = uat_fec.UatDecode(tried=1)
            data, e = self.res["uplink"]
            q = uat_fec.UPLINK_BLOCKS * self.at[(r, "uplink", inv)]
            errs = e[q: q + uat_fec.UPLINK_BLOCKS].tolist()
            if min(errs) < 0:
                return out
            return uat_fec.UatDecode("uplink", data[q: q + uat_fec.UPLINK_BLOCKS].tobytes(), errs,
                                     sum(decode_bits(uat_fec.UPLINK_BLOCK_BYTES, uat_fec.UPLINK_BLOCK_DATA, 8, x) for x in errs), 1)
        out = uat_fec.UatDecode()
        for k in ("long", "basic"):                      # decode_adsb's order: Long (type code not 0), then Basic (type code 0)
            q = self.at.get((r, k, inv))
            if q is None:
                continue
            out.tried += 1
            data, e = self.res[k][0][q], int(self.res[k][1][q])
            if e >= 0 and ((int(data[0]) >> 3) != 0) == (k == "long"):
                return uat_fec.UatDecode(k, data.tobytes(), [e], decode_bits(*self.SIZE[k], 8, e), out.tried)
        return out


def _host_decode(vals, r: int, code: str, inv: bool, nb: int) -> uat_fec.UatDecode:
    """One hypothesis of row r of _gather's soft values, decoded with the scalar coder."""
    b = (vals[r] > 0).astype(np.uint8)
    if inv:
        b = 1 - b
    if code == "adsb":
        return uat_fec.decode_adsb(uat_fec.bits_to_bytes(b[: uat_fec.LONG_BITS]), allow_long=nb >= uat_fec.LONG_BITS)
    return uat_fec.decode_uplink(uat_fec.bits_to_bytes(b[: uat_fec.UPLINK_BITS]))


def _bits_in_burst(hits: list[dict], start: np.ndarray, end: np.ndarray) -> np.ndarray:
    """Bits after each hit's sync word that still lie inside the burst holding the hit (0 when it holds none)."""
    out = np.zeros(len(hits), dtype=np.int64)
    for i, h in enumerate(hits):
        j = int(np.searchsorted(start, h["sample"], side="right")) - 1
        if j >= 0 and h["sample"] < end[j]:
            out[i] = max(0, (int(end[j]) - int(h["sample"])) // s2.UAT_SPS - s2.SYNC_LEN)
    return out


def _constant(data: bytes) -> bool:
    """All 0x00 or all 0xFF payload bytes: what a zero-filled stretch or a dead carrier decodes to (the all-zero word is
    a codeword of every RS code here). Never accepted as a frame."""
    return len(set(data)) <= 1 and (not data or data[0] in (0x00, 0xFF))


def _hypotheses(pattern: str) -> list[tuple[str, bool]]:
    """(code, inverted) in the order tried: the pattern's own reading first, the other polarity after."""
    if pattern == "adsb":
        return [("adsb", False), ("uplink", True)]
    return [("uplink", False), ("adsb", True)]


FRAME_DATA_BITS = {"basic": uat_fec.BASIC_BITS, "long": uat_fec.LONG_BITS, "uplink": uat_fec.UPLINK_BITS}


def _check_tries(pattern: str, nb: int) -> int:
    """The RS hypotheses decode_uat may try on one (hit, bit phase) row whose burst holds nb bits after the sync,
    whichever passes first: an ADS-B reading Basic and (when it fits) Long, an uplink reading the 6-block uplink; both
    polarities (_hypotheses). Summed over a hit's 3 phases: the joint form's m of that hit."""
    n = 0
    for code, _ in _hypotheses(pattern):
        if code == "adsb":
            n += (1 + int(nb >= uat_fec.LONG_BITS)) if nb >= uat_fec.BASIC_BITS else 0
        else:
            n += int(nb >= uat_fec.UPLINK_BITS)
    return n


def decode_uat(y, fs: float, handoff: dict | None = None, fc: float = 0.0, ahead: tuple | None = None) -> DemodResult:
    """UAT frames: from the verifier's sync hits (handoff) or a fresh stage-2 front end + search. Every frame that
    decodes is one event (its RS decode bits with its hit's sync term, its frame, its carrier at fc + the measured
    offset). `ahead`: (rows, bits available per row, decode(row, code, inverted, bits)) when the caller has decoded the
    hypotheses of every row of the call together (demod_rows)."""
    t0 = time.time()
    d = DemodResult(WAVEFORM_ID)
    if handoff is not None and "_front_end" in handoff:
        fe, hits = handoff["_front_end"], handoff.get("hits", [])
        n_win = int(handoff["windows"]) if "windows" in handoff else s2.search_windows(fe)
    else:
        fe = s2.front_end(y, fs)
        hits, n_win = s2.search(fe)
    hits = hits[:MAX_HITS]
    d.fields["carrier_offset_hz"] = round(fe.f_off)
    if ahead is None:
        vals, rows, avail = _gather(s2.bit_soft(fe.f), hits, uat_fec.UPLINK_BITS)

        def decode(*a):
            return _host_decode(vals, *a)
    else:
        rows, avail, decode = ahead
    # a frame must lie inside its (padded) burst: outside the bursts the front end holds no data (the discriminator is
    # zeroed there, which would read as the all-zero codeword, a valid RS word: 2026-12-19 coordinator review)
    in_burst = _bits_in_burst(hits, fe.start, fe.end)
    tries = np.zeros(len(hits), dtype=np.int64)                 # the joint form's m of every hit (all its phases)
    for r, (i, _) in enumerate(rows):
        tries[i] += _check_tries(hits[i]["pattern"], min(int(avail[r]), int(in_burst[i])))
    done: set[int] = set()
    check_bits, n_ok = 0.0, 0
    addrs: dict[str, int] = {}
    quals: dict[str, str] = {}
    types: dict[int, int] = {}
    kinds: dict[str, int] = {}
    calls, positions, stations, rs_err = set(), [], [], []
    passed, pbits, plen, ptries = [], [], [], []
    for r, (i, o) in enumerate(rows):
        if i in done:
            continue
        nb = min(int(avail[r]), int(in_burst[i]))
        for code, inv in _hypotheses(hits[i]["pattern"]):
            if nb < (uat_fec.BASIC_BITS if code == "adsb" else uat_fec.UPLINK_BITS):
                continue
            res = decode(r, code, inv, nb)
            d.n_tried += res.tried
            if not res.kind or _constant(res.data):
                continue
            done.add(i)
            n_ok += 1
            check_bits += res.check_bits
            passed.append(hits[i])
            ptries.append(max(int(tries[i]), 1))
            pbits.append(float(res.check_bits))
            plen.append(s2.SYNC_LEN + FRAME_DATA_BITS.get(res.kind, uat_fec.LONG_BITS))
            rs_err.append(sum(res.errors))
            kinds[res.kind] = kinds.get(res.kind, 0) + 1
            if res.kind == "uplink":
                st = parse_uplink(res.data)
                if len(stations) < 8:
                    stations.append(st)
            else:
                m = parse_adsb(res.data)
                addrs[m["address"]] = addrs.get(m["address"], 0) + 1
                quals[m["address"]] = ADDRESS_QUALIFIERS[m["address_qualifier"]]
                types[m["payload_type"]] = types.get(m["payload_type"], 0) + 1
                if m.get("callsign"):
                    calls.add(m["callsign"])
                if "lat" in m and len(positions) < 12:
                    positions.append({k: m[k] for k in ("address", "lat", "lon", "altitude_ft") if k in m})
            if inv:
                kinds["inverted"] = kinds.get("inverted", 0) + 1
            break
    d.n_ok = n_ok
    d.events = s2.hit_events(fe, passed, fc, kind="frame", bits=pbits, n_bits=plen)
    for e, m in zip(d.events, ptries):                 # the joint form: the sync term of the hit the frame decoded at
        e.log10_p = s2.HIT_LOG10_P
        e.stats["check_tries"] = m
    d.search = {"tried": d.n_tried, "windows": max(int(n_win), 1)}
    # the joint form: sum (c - log2 m + 21.1) - log2 C(N, n_ok), ok with one frame: the band and any subset alike
    d.integrity_bits, d.ok, d.weak = DEMODULATOR.check_events(d.events, d.search)
    d.fields.update({"addresses": [k for k, _ in sorted(addrs.items(), key=lambda kv: -kv[1])[:16]],
                     "address_qualifiers": quals, "payload_types": types, "frames": kinds, "callsigns": sorted(calls)[:12],
                     "positions": positions, "uplink_stations": stations, "rs_errors": rs_err[:32],
                     "sync_hits": len(hits), "bursts": int(len(fe.start))})
    if d.ok:
        what = ", ".join(f"{k} x{v}" for k, v in sorted(kinds.items()))
        d.evidence = (f"{n_ok} UAT frames pass Reed-Solomon ({what}) of {len(hits)} syncs, {d.n_tried} hypotheses, "
                      f"{len(addrs)} addresses" + (f", callsigns {', '.join(sorted(calls)[:3])}" if calls else "")
                      + (f", {len(stations)} ground uplinks" if stations else ""))
        d.variant = "uplink" if kinds.get("uplink") and not addrs else "ADS-B"
        d.payload = Payload.CLEAR
        d.encryption = "none: UAT ADS-B messages and ground uplinks are not encrypted (DO-282B)"
        d.depth = "D4"
    else:
        d.depth = "D1" if hits else ""
        d.evidence = f"{len(hits)} UAT syncs, no frame passes Reed-Solomon ({d.n_tried} hypotheses)"
    d.seconds = time.time() - t0
    return d


class Uat978(fr.DeviceDemodRows, Demodulator):
    """UAT ADS-B and ground uplink frames at 978 MHz."""

    waveform_id = WAVEFORM_ID
    name = "UAT 978 MHz"
    bandwidth_hz = s2.VERIFIER.bandwidth_hz
    oversample = s2.VERIFIER.oversample
    centre_rule = s2.VERIFIER.centre_rule
    min_snr_db = 6.0
    integrity = ("Reed-Solomon over GF(256) (0x187, fcr 120): RS(48,34) Long / RS(30,18) Basic ADS-B with the type code "
                 "consistent with the length, 6 x RS(92,72) interleaved ground uplink; rs.decode_bits net of the "
                 "corrections, in the joint form: net of the hypotheses at its hit plus the hit's sync term (21.1 bits), "
                 "net of log2 C(N, k) over the verifier's windows")
    open_fields = ("carrier_offset_hz", "addresses", "address_qualifiers", "payload_types", "frames", "callsigns",
                   "positions", "uplink_stations", "rs_errors", "sync_hits", "bursts")
    encryption = "none: UAT ADS-B, TIS-B / ADS-R and FIS-B uplinks are broadcast in the clear"
    sources = ("mutability/dump978 fec.c, uat_decode.c", "RTCA DO-282B (through dump978)")
    evidence_form = "events"            # one event per frame that passes Reed-Solomon (its decode bits); the base form
    joint_form = True                   # each frame event carries its hit's sync term (s2.HIT_LOG10_P, _check_tries)

    stage2 = s2.VERIFIER

    def frames_of(self, batch, hs):
        s = batch.memo["soft"]
        rows, row, ph, sy, dc, pat, nb, cut = [], [], [], [], [], [], [], [0]
        for h in hs:
            hits, i = h.get("hits", [])[:MAX_HITS], h["_row"]
            a = _alignments(hits, s.P)
            av = np.maximum(int(s.n_sym[i]) - np.array(a[2], dtype=np.int64), 0)
            inb = _bits_in_burst(hits, batch.bt.start[i], batch.bt.end[i])
            rows.append((a[0], av))
            row += [i] * len(a[0])
            ph, sy, dc = ph + a[1], sy + a[2], dc + a[3]
            pat += [hits[k]["pattern"] for k, _ in a[0]]
            nb += [min(int(v), int(inb[k])) for v, (k, _) in zip(av, a[0])]
            cut.append(len(row))
        if not row:
            return [(r, av, None) for r, av in rows]
        dec = _Decoded(s, row, ph, sy, dc, pat, np.array(nb, dtype=np.int64))
        return [(r, av, lambda k, *a, c=c: dec.decode(c + k, *a)) for (r, av), c in zip(rows, cut)]

    def decode(self, iq, fs, handoff, fc, data):
        return decode_uat(iq, fs, handoff, fc=fc, ahead=data)

    def demod_iq(self, iq, fs, fc, ver=None):
        return self.demod_row(iq, fs, fc, ver)


DEMODULATOR = Uat978()
