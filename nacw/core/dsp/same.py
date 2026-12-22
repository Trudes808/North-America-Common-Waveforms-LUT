"""EAS / SAME (Specific Area Message Encoding): the burst finder, the sync search, the header grammar, the 2-of-3 vote
and the integrity count, shared by every host that carries SAME in its audio (NOAA Weather Radio NBFM, FM and AM
broadcast).

    bursts = find_bursts(audio, fs)                   # (B, N) host audio at fs -> AFSK bursts (row, start, end)
    s = search(audio, fs)                             # bursts -> afsk_demod one burst per row -> sync hits
    copies = header_copies(s)                         # the ZCZC hits as soft-bit copies (host)
    msgs, n_tried = decode_messages(copies)           # group, vote, parse, count the integrity bits

Protocol (47 CFR 11.31(a)(1), (c); NWSI 10-1712 A.1.1-A.2.12; multimon-ng demod_eas.c)
--------------------------------------------------------------------------------------
AFSK at 520.83 bit/s (bit 1.92 ms), logic one (mark) 2083.3 Hz, logic zero (space) 1562.5 Hz: exactly 4 and 3 cycles
per bit, phase continuous. Bytes LSB first, no start / stop / parity bits. Each burst: preamble 16 x 0xAB, then 'ZCZC'
and the header, or 'NNNN' (end of message). Headers and EOMs are sent three times with 1 s (+- 5 %) pauses. A burst
is at most 268 bytes. Characters are 7-bit ASCII; the eighth bit is 0 in NWSI 10-1712 A.1.2 but "either 0 or 1" in
47 CFR 11.31(a)(1), so this decoder masks it (and reports what it was) and never counts it as a check.

Header grammar (11.31(c), NWSI A.2.1): ZCZC-ORG-EEE-PSSCCC(-PSSCCC){0..30}+TTTT-JJJHHMM-LLLLLLLL-
  ORG   one of EAS CIV WXR PEP (11.31(d)(1); NWSI A.2.6)
  EEE   one of the 11.31(e) event codes plus the NWS-only codes of NWSI A.4 (SQW, TXB, TXF, TXO, TXP)
  P     0-9 (county subdivision); SS one of the 11.31(f) state / territory / offshore codes, or 99 (the NWSI A.3.7
        demonstration location 999000); CCC 000-999
  TTTT  valid time HHMM, HH 00-99 (NWSI footnote 3: up to 99 h 30), MM one of 00 15 30 45
  JJJHHMM  day of year 001-366, UTC hour 00-23, minute 00-59
  LLLLLLLL 8 printable ASCII characters other than '-' and '+' (call signs use '/', 11.31(b))
  every field closed by '-' (the '+' opens TTTT).

Sync search and its bound (stage 2)
-----------------------------------
The audio is cut into AFSK bursts by a tone-energy detector (mark and space correlators over one bit, compared with
the window energy), each burst is demodulated as one row of `afsk.afsk_demod` (bit timing and rate per row, the tone
energies balanced against pre-emphasis twist), and every bit position is compared with the last SYNC_PRE_BYTES
preamble bytes followed by 'ZCZC' or 'NNNN': 32 + 4 x 7 = 60 bits that are checked (the four eighth bits are
masked), at most SYNC_MAX_ERR errors. Under random bits one window matches one pattern with p = V(60, 4) / 2^60 =
10^-12.3; the verifier's bound is the union / Poisson bound (2 N p)^k / k! over the N windows searched in every
burst of every host demodulation tried (the per-row timing phase is chosen on |soft| only, independent of the bit
signs). The preamble and the 'ZCZC' / 'NNNN' word are the sync that was searched for: they verify, they are never
counted as integrity.

Integrity (stage 3): what the three-way repeat and the grammar really give
--------------------------------------------------------------------------
Null hypothesis: no SAME; after each false sync the bits are independent and uniform. The copies of one message are
aligned at the bit after 'ZCZC' and voted bitwise (three copies: majority of the hard bits; two: the sign of the sum
of the soft values; one: that copy). The voted string is then parsed by the grammar above; its length fixes the
span (8 bits per character, the eighth bits included: a real encoder repeats them too).
  * Repetition. At a position covered by three copies all three agree with probability 1/4 under the null, by two
    copies with probability 1/2. With A3 of n3 three-copy positions and A2 of n2 two-copy positions agreeing,
    T = 2 A3 + A2 (each agreement worth its log2 likelihood ratio) and the repetition bits are
    -log2 P(T >= t_obs) <= -log2 min_theta E[e^(theta T)] e^(-theta t_obs) (the Chernoff bound, so the bits are a
    lower bound; full agreement gives exactly 2 n3 + n2). A position covered by one copy gives nothing, so a
    header heard once has no repetition bits; with three copies, positions where one copy disagrees simply do not
    count (the binomial tail of the all-agree positions, as the vote tolerates them).
  * Grammar. Under the null the voted string is uniform and independent of the agreement pattern (flipping the
    three bits of a position keeps the agreement and flips the vote), so the grammar test multiplies in. Its
    false-pass probability is the probability that uniform 7-bit characters parse as a header of ANY length,
    G = sum_m P_m (m = 1..31 locations; P_m = 128^-(m + 6) x 4/128^3 x |EEE|/128^3 x (10 |SS| 1000/128^6)^m x
    400/128^4 x (366 x 24 x 60)/128^7 x (93/128)^8). Taking the any-length probability (not the probability of
    the layout actually decoded) is what keeps the sum of the two terms a valid bound although the parsed length
    chooses the span: P(G-term + R-term >= s) = sum_m P_m P(R >= s - g | m) <= 2^-s. GRAMMAR_ANY_BITS = -log2 G is
    about 157 bits; each further location would add about 29.6 bits to the layout but is not counted.
  * The two add; `decode_messages` returns check_bits = GRAMMAR_ANY_BITS + repetition bits and n_tried = the
    groupings of copies tested over every host demodulation (all copies of one row when there are at most three,
    else every run of three consecutive copies), and the demodulators report integrity_bits(check_bits, n_tried)
    (stage3_demod.base): log2 of the ways the copies could have been chosen is subtracted.
  * An EOM ('NNNN' x 3) has nothing after its sync: it verifies, it never adds integrity.
  * Guards: the grammar rejects constant strings (all-zero / all-one bytes are not ASCII headers), and a copy is
    read only inside its own burst (bits past the burst's count are missing, not zero).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from ..backend import to_host, xp_of
from ._util import flat
from .afsk import afsk_demod, byte_pattern_bits
from .segments import runs

# --------------------------------------------------------------------------------------------- protocol constants
BIT_S = 1.92e-3                     # 47 CFR 11.31(a)(1); NWSI 10-1712 A.1.1.2 (1920 us +- 1 us)
BAUD = 1.0 / BIT_S                  # 520.833 bit/s (the rule says 520.83)
MARK_HZ = 4.0 * BAUD                # 2083.33 Hz, logic one (the rule says 2083.3)
SPACE_HZ = 3.0 * BAUD               # 1562.5 Hz, logic zero
PREAMBLE_BYTE = 0xAB
PREAMBLE_BYTES = 16
MAX_BURST_BYTES = 268               # NWSI A.1.2
HEADER_START = b"ZCZC"
EOM_WORD = b"NNNN"
MAX_LOCATIONS = 31
MAX_HEADER_CHARS = 1 + 3 + 1 + 3 + 7 * MAX_LOCATIONS + 1 + 4 + 1 + 7 + 1 + 8 + 1      # 248 after 'ZCZC'

SYNC_PRE_BYTES = 4                  # preamble bytes in the sync pattern (the last 4 of 16)
SYNC_MAX_ERR = 4                    # bit errors allowed over the 60 checked sync bits
MIN_BURST_S = 0.2                   # an EOM burst is 20 bytes = 0.307 s
TONE_ON = 0.5                       # smoothed tone fraction above which the audio is AFSK
SMOOTH_BITS = 8
MERGE_GAP_BITS = 3
EDGE_BITS = 2

ORIGINATORS = {"EAS": "EAS participant (broadcast station or cable system)", "CIV": "civil authorities",
               "WXR": "National Weather Service", "PEP": "Primary Entry Point System (United States Government)"}

# 47 CFR 11.31(e) Table 2 (as of 91 FR 1404, Jan. 14 2026) and NWSI 10-1712 A.4 (adds SQW and the NWR control codes)
EVENT_CODES = {
    "EAN": "Emergency Action Notification", "NIC": "National Information Center", "NPT": "National Periodic Test",
    "RMT": "Required Monthly Test", "RWT": "Required Weekly Test", "ADR": "Administrative Message",
    "AVW": "Avalanche Warning", "AVA": "Avalanche Watch", "BZW": "Blizzard Warning", "BLU": "Blue Alert",
    "CAE": "Child Abduction Emergency", "CDW": "Civil Danger Warning", "CEM": "Civil Emergency Message",
    "CFW": "Coastal Flood Warning", "CFA": "Coastal Flood Watch", "DSW": "Dust Storm Warning",
    "EQW": "Earthquake Warning", "EVI": "Evacuation Immediate", "EWW": "Extreme Wind Warning", "FRW": "Fire Warning",
    "FFW": "Flash Flood Warning", "FFA": "Flash Flood Watch", "FFS": "Flash Flood Statement", "FLW": "Flood Warning",
    "FLA": "Flood Watch", "FLS": "Flood Statement", "HMW": "Hazardous Materials Warning", "HWW": "High Wind Warning",
    "HWA": "High Wind Watch", "HUW": "Hurricane Warning", "HUA": "Hurricane Watch", "HLS": "Hurricane Statement",
    "LEW": "Law Enforcement Warning", "LAE": "Local Area Emergency", "MEP": "Missing and Endangered Persons",
    "NMN": "Network Message Notification", "TOE": "911 Telephone Outage Emergency", "NUW": "Nuclear Power Plant Warning",
    "DMO": "Practice/Demo Warning", "RHW": "Radiological Hazard Warning", "SVR": "Severe Thunderstorm Warning",
    "SVA": "Severe Thunderstorm Watch", "SVS": "Severe Weather Statement", "SPW": "Shelter in Place Warning",
    "SMW": "Special Marine Warning", "SPS": "Special Weather Statement", "SSA": "Storm Surge Watch",
    "SSW": "Storm Surge Warning", "TOR": "Tornado Warning", "TOA": "Tornado Watch", "TRW": "Tropical Storm Warning",
    "TRA": "Tropical Storm Watch", "TSW": "Tsunami Warning", "TSA": "Tsunami Watch", "VOW": "Volcano Warning",
    "WSW": "Winter Storm Warning", "WSA": "Winter Storm Watch",
    # NWSI 10-1712 A.4.1 (not conveyed to the EAS) and A.4.3 (NWR transmitter control codes)
    "SQW": "Snow Squall Warning", "TXF": "Transmitter Carrier Off", "TXO": "Transmitter Carrier On",
    "TXB": "Transmitter Backup On", "TXP": "Transmitter Primary On",
}

# 47 CFR 11.31(f) Table 3: All U.S., states and DC, territories, offshore marine areas; plus 99 (NWSI A.3.7 "999000")
STATE_CODES = {
    "00": "All U.S.", "01": "AL", "02": "AK", "04": "AZ", "05": "AR", "06": "CA", "08": "CO", "09": "CT", "10": "DE",
    "11": "DC", "12": "FL", "13": "GA", "15": "HI", "16": "ID", "17": "IL", "18": "IN", "19": "IA", "20": "KS",
    "21": "KY", "22": "LA", "23": "ME", "24": "MD", "25": "MA", "26": "MI", "27": "MN", "28": "MS", "29": "MO",
    "30": "MT", "31": "NE", "32": "NV", "33": "NH", "34": "NJ", "35": "NM", "36": "NY", "37": "NC", "38": "ND",
    "39": "OH", "40": "OK", "41": "OR", "42": "PA", "44": "RI", "45": "SC", "46": "SD", "47": "TN", "48": "TX",
    "49": "UT", "50": "VT", "51": "VA", "53": "WA", "54": "WV", "55": "WI", "56": "WY",
    "60": "AS", "64": "FM", "66": "GU", "68": "MH", "70": "PW", "72": "PR", "74": "UM", "78": "VI",
    "57": "marine: Eastern North Pacific", "58": "marine: North Pacific near Alaska", "59": "marine: Central Pacific",
    "61": "marine: South Central Pacific", "65": "marine: Western Pacific", "73": "marine: Western North Atlantic (north)",
    "75": "marine: Western North Atlantic (south) and Caribbean", "77": "marine: Gulf of Mexico", "91": "Lake Superior",
    "92": "Lake Michigan", "93": "Lake Huron", "94": "Lake St. Clair", "96": "Lake Erie", "97": "Lake Ontario",
    "98": "St. Lawrence River", "99": "special (demonstration location 999000)",
}
VALID_TIME_MINUTES = ("00", "15", "30", "45")
SENDER_CHARS = frozenset(chr(c) for c in range(0x20, 0x7F)) - {"-", "+"}


# --------------------------------------------------------------------------------------------- grammar
def _log2_layout_p(m: int) -> float:
    """log2 P(uniform 7-bit characters form a header with exactly m locations) (module docstring)."""
    lc = math.log2(128.0)
    fixed = (m + 6) * -lc
    org = math.log2(len(ORIGINATORS)) - 3 * lc
    eee = math.log2(len(EVENT_CODES)) - 3 * lc
    loc = m * (math.log2(10 * len(STATE_CODES) * 1000) - 6 * lc)
    ttt = math.log2(100 * len(VALID_TIME_MINUTES)) - 4 * lc
    jjj = math.log2(366 * 24 * 60) - 7 * lc
    snd = 8 * (math.log2(len(SENDER_CHARS)) - lc)
    return fixed + org + eee + loc + ttt + jjj + snd


def _grammar_any_bits() -> float:
    l2 = [_log2_layout_p(m) for m in range(1, MAX_LOCATIONS + 1)]
    mx = max(l2)
    return -(mx + math.log2(sum(2.0 ** (v - mx) for v in l2)))


GRAMMAR_ANY_BITS = _grammar_any_bits()         # about 157 bits


def _digits(s: str, n: int) -> bool:
    return len(s) == n and all("0" <= c <= "9" for c in s)


def parse_header(text: str) -> dict | None:
    """Parse the characters after 'ZCZC' (7-bit ASCII, eighth bits already masked) by the grammar of the module
    docstring. Returns the fields and `length` (characters consumed, the closing '-' included), or None."""
    t = text
    if len(t) < 38 or t[0] != "-" or t[4] != "-" or t[8] != "-":
        return None
    org, eee = t[1:4], t[5:8]
    if org not in ORIGINATORS or eee not in EVENT_CODES:
        return None
    p = 9
    locs = []
    while True:
        loc = t[p: p + 6]
        if not _digits(loc, 6) or loc[1:3] not in STATE_CODES:
            return None
        locs.append(loc)
        sep = t[p + 6: p + 7]
        p += 7
        if sep == "+":
            break
        if sep != "-" or len(locs) >= MAX_LOCATIONS:
            return None
    ttt = t[p: p + 4]
    if not _digits(ttt, 4) or ttt[2:] not in VALID_TIME_MINUTES or t[p + 4: p + 5] != "-":
        return None
    p += 5
    jt = t[p: p + 7]
    if not _digits(jt, 7) or not (1 <= int(jt[:3]) <= 366 and int(jt[3:5]) <= 23 and int(jt[5:]) <= 59) or t[p + 7: p + 8] != "-":
        return None
    p += 8
    snd = t[p: p + 8]
    if len(snd) != 8 or any(c not in SENDER_CHARS for c in snd) or t[p + 8: p + 9] != "-":
        return None
    p += 9
    hh, mm = int(ttt[:2]), int(ttt[2:])
    return {"length": p, "originator": org, "originator_name": ORIGINATORS[org], "event": eee,
            "event_name": EVENT_CODES[eee], "locations": locs,
            "location_states": sorted({STATE_CODES[x[1:3]] for x in locs}),
            "valid_time": f"+{ttt}", "valid_minutes": 60 * hh + mm,
            "valid_time_in_rule_steps": bool(hh == 0 and mm > 0) or (hh >= 1 and mm in (0, 30)),
            "issue_time": f"{jt[:3]} {jt[3:5]}:{jt[5:]} UTC", "issue_day": int(jt[:3]), "issue_hhmm": jt[3:],
            "sender": snd, "header": "ZCZC" + t[:p]}


# --------------------------------------------------------------------------------------------- sync patterns
def _sync_pattern(word: bytes) -> tuple[np.ndarray, np.ndarray]:
    """(bits, mask) of the last SYNC_PRE_BYTES preamble bytes + word, LSB first; the eighth bit of every character
    of the word is masked (47 CFR 11.31(a)(1) allows either value)."""
    pre = byte_pattern_bits(bytes([PREAMBLE_BYTE]) * SYNC_PRE_BYTES)
    w = byte_pattern_bits(word)
    mask = np.ones(len(pre) + len(w), dtype=np.uint8)
    mask[len(pre) + 7:: 8] = 0
    return np.concatenate([pre, w]).astype(np.uint8), mask


SYNC_ZCZC, SYNC_MASK = _sync_pattern(HEADER_START)
SYNC_NNNN, _ = _sync_pattern(EOM_WORD)
SYNC_LEN = int(len(SYNC_ZCZC))                         # 64 bits on air
SYNC_CHECKED = int(SYNC_MASK.sum())                     # 60 bits compared


def log10_sync_p() -> float:
    """log10 P(a window of random bits matches one sync pattern within SYNC_MAX_ERR of its 60 checked bits)."""
    v = sum(math.comb(SYNC_CHECKED, i) for i in range(SYNC_MAX_ERR + 1))
    return math.log10(v) - SYNC_CHECKED * math.log10(2.0)


# --------------------------------------------------------------------------------------------- burst finder
def _phasor(f_hz: float, n: int, fs: float, xp):
    k = xp.arange(n, dtype=xp.float64) * (float(f_hz) / float(fs))
    k -= xp.floor(k)
    return xp.exp(-2j * math.pi * k)


def tone_fraction(audio, fs: float):
    """Fraction of the audio energy in a one-bit window [s, s + L) that the mark and space correlators hold, (B, N)
    float32 (0 past N - L): about 1 inside an AFSK burst (a tone of exactly 4 or 3 cycles per bit gives exactly 1),
    about 4 / L for white noise, between 0.5 and 1 across a bit transition."""
    xp = xp_of(audio)
    x2, _ = flat(audio)
    B, N = x2.shape
    L = max(int(round(fs / BAUD)), 2)
    x = x2.astype(xp.float64)
    e = xp.concatenate([xp.zeros((B, 1)), xp.cumsum(x * x, axis=1)], axis=1)
    S = e[:, L:] - e[:, :-L]
    den = 0.5 * L * S                            # |W|^2 of a tone of that energy at 4 or 3 cycles per window
    tot = xp.zeros((B, max(N - L + 1, 0)), dtype=xp.float64)
    for f in (MARK_HZ, SPACE_HZ):
        c = xp.concatenate([xp.zeros((B, 1), dtype=xp.complex128), xp.cumsum(x * _phasor(f, N, fs, xp)[None, :], axis=1)], axis=1)
        W = c[:, L:] - c[:, :-L]
        tot += W.real * W.real + W.imag * W.imag
    r = xp.where(den > 0, tot / xp.where(den > 0, den, 1.0), 0.0)
    out = xp.zeros((B, N), dtype=xp.float32)
    out[:, : r.shape[1]] = xp.clip(r, 0.0, 1.5).astype(xp.float32)
    return out


@dataclass
class SameBursts:
    """AFSK bursts found in host audio rows, as host integer arrays (one entry per burst)."""

    row: np.ndarray            # audio row of the burst
    start: np.ndarray          # first sample
    end: np.ndarray            # one past the last sample
    fs: float
    tone: object = None        # the smoothed tone fraction (B, N), backend

    @property
    def n(self) -> int:
        return int(len(self.row))


def find_bursts(audio, fs: float, n_valid=None) -> SameBursts:
    """AFSK bursts in every row of (B, N) audio: the tone fraction smoothed over SMOOTH_BITS bits above TONE_ON,
    gaps shorter than MERGE_GAP_BITS bits bridged, runs of at least MIN_BURST_S kept and widened by EDGE_BITS bits
    on both sides (and by the one-bit window at the end). One host transfer (the run boundaries)."""
    xp = xp_of(audio)
    x2, _ = flat(audio)
    B, N = x2.shape
    L = max(int(round(fs / BAUD)), 2)
    if N < 4 * L:
        z = np.zeros(0, dtype=np.int64)
        return SameBursts(z, z, z, fs)
    r = tone_fraction(x2, fs)
    if n_valid is not None:
        nv = xp.asarray(np.broadcast_to(to_host(xp.asarray(n_valid)), (B,)).astype(np.int64))
        r = xp.where(xp.arange(N)[None, :] < (nv[:, None] - L), r, 0)
    w = SMOOTH_BITS * L
    c = xp.concatenate([xp.zeros((B, 1)), xp.cumsum(r.astype(xp.float64), axis=1)], axis=1)
    lo = xp.clip(xp.arange(N) - w // 2, 0, N)
    hi = xp.clip(xp.arange(N) - w // 2 + w, 0, N)
    rs = ((c[:, hi] - c[:, lo]) / w).astype(xp.float32)
    on = rs > TONE_ON
    g = MERGE_GAP_BITS * L                         # closing: bridge short dips
    if g > 0:
        cs = xp.concatenate([xp.zeros((B, 1)), xp.cumsum(on.astype(xp.float32), axis=1)], axis=1)
        a = xp.clip(xp.arange(N) - g, 0, N)
        b = xp.clip(xp.arange(N) + g + 1, 0, N)
        left = (cs[:, xp.arange(N) + 1] - cs[:, a]) > 0
        right = (cs[:, b] - cs[:, xp.arange(N)]) > 0
        on = on | (left & right)
    rr = runs(on)
    row, st, en = (to_host(v).astype(np.int64) for v in (rr.row, rr.start, rr.end))
    keep = (en - st) >= int(MIN_BURST_S * fs)
    row, st, en = row[keep], st[keep], en[keep]
    st = np.maximum(st - EDGE_BITS * L, 0)
    en = np.minimum(en + (EDGE_BITS + 1) * L, N)
    return SameBursts(row, st, en, fs, rs)


# --------------------------------------------------------------------------------------------- sync search
def _masked_errors(bits, pat: np.ndarray, mask: np.ndarray, chunk_rows: int = 64):
    """Errors of every window of (R, nb) bits against the masked pattern: (R, nb - m + 1) int16."""
    xp = xp_of(bits)
    R, nb = bits.shape
    m = len(pat)
    P = nb - m + 1
    if P <= 0:
        return xp.zeros((R, 0), dtype=xp.int16)
    pa = xp.asarray(pat.astype(np.uint8))
    ma = xp.asarray(mask.astype(np.uint8))
    idx = xp.arange(P)[:, None] + xp.arange(m)[None, :]
    out = xp.empty((R, P), dtype=xp.int16)
    for i in range(0, R, chunk_rows):
        w = bits[i: i + chunk_rows][:, idx]                       # (r, P, m)
        out[i: i + chunk_rows] = (((w ^ pa) & ma).sum(axis=-1)).astype(xp.int16)
    return out


@dataclass
class SameSearch:
    """Result of `search`: the bursts, their AFSK demodulation (one burst per row, backend arrays) and the best sync
    hit of every burst (host arrays)."""

    bursts: SameBursts
    soft: object               # (R, nb) float32 backend, > 0 = mark = 1
    count: object              # (R,) int64 backend, bits per burst
    baud: np.ndarray           # (R,) host, bit rate the demodulator tracked
    eye: np.ndarray            # (R,) host
    kind: np.ndarray           # (R,) host int8: 0 none, 1 'ZCZC' header, 2 'NNNN' EOM
    pos: np.ndarray            # (R,) host int64: bit index of the sync pattern's first bit
    n_err: np.ndarray          # (R,) host int16: errors over the 60 checked sync bits
    count_host: np.ndarray     # (R,) host int64
    n_positions: int           # sync windows searched (per pattern), all bursts
    fs: float
    copies_cache: list | None = None   # header_copies() of this search, computed once

    @property
    def n_hits(self) -> int:
        return int((self.kind > 0).sum())


def search(audio, fs: float, n_valid=None, max_err: int = SYNC_MAX_ERR, rows_per_group: int | None = None) -> SameSearch:
    """Bursts -> AFSK bits (one burst per row, batched) -> the best ZCZC / NNNN sync of each burst.

    `rows_per_group`: the audio rows of one emission (a verifier's host rows): the bursts of rows r // rows_per_group
    are demodulated exactly as `search` on that emission's rows alone (`afsk_demod(groups=)`), so an emission's result
    does not depend on the other emissions in the batch. None: every burst is demodulated with the call's longest
    burst as its width (today's behaviour for one emission)."""
    xp = xp_of(audio)
    x2, _ = flat(audio)
    b = find_bursts(x2, fs, n_valid)
    R = b.n
    if R == 0:
        e = np.zeros(0)
        return SameSearch(b, xp.zeros((0, 0), dtype=xp.float32), xp.zeros(0, dtype=xp.int64), e, e,
                          np.zeros(0, np.int8), np.zeros(0, np.int64), np.zeros(0, np.int16), np.zeros(0, np.int64), 0, fs)
    lens = b.end - b.start
    Lm = int(lens.max())
    st = xp.asarray(b.start)
    rw = xp.asarray(b.row)
    j = xp.arange(Lm)[None, :]
    idx = xp.minimum(st[:, None] + j, x2.shape[1] - 1)
    rows = x2[rw[:, None], idx]
    rows = xp.where(j < xp.asarray(lens)[:, None], rows, 0).astype(xp.float32)
    groups = None
    if rows_per_group:
        groups = xp.asarray(np.unique(b.row // int(rows_per_group), return_inverse=True)[1].astype(np.int64))
    a = afsk_demod(rows, fs, MARK_HZ, SPACE_HZ, BAUD, track=True, n_valid=xp.asarray(lens), balance=True, groups=groups)
    bits = a.bits
    cnt = a.count
    e_z = _masked_errors(bits, SYNC_ZCZC, SYNC_MASK)
    e_n = _masked_errors(bits, SYNC_NNNN, SYNC_MASK)
    P = e_z.shape[1]
    big = xp.int16(1000)
    if P > 0:
        ok = (xp.arange(P)[None, :] + SYNC_LEN) <= cnt[:, None]
        e_z = xp.where(ok, e_z, big)
        e_n = xp.where(ok, e_n, big)
        pz, pn = xp.argmin(e_z, axis=1), xp.argmin(e_n, axis=1)
        ez = xp.take_along_axis(e_z, pz[:, None], axis=1)[:, 0]
        en = xp.take_along_axis(e_n, pn[:, None], axis=1)[:, 0]
        n_pos = int(to_host(xp.maximum(cnt - SYNC_LEN + 1, 0).sum()))
    else:
        pz = pn = xp.zeros(R, dtype=xp.int64)
        ez = en = xp.full(R, 1000, dtype=xp.int16)
        n_pos = 0
    ez_h, en_h, pz_h, pn_h = (to_host(v) for v in (ez, en, pz, pn))
    kind = np.zeros(R, dtype=np.int8)
    use_z = (ez_h <= max_err) & (ez_h <= en_h)
    use_n = (en_h <= max_err) & ~use_z
    kind[use_z], kind[use_n] = 1, 2
    pos = np.where(use_z, pz_h, np.where(use_n, pn_h, -1)).astype(np.int64)
    nerr = np.where(use_z, ez_h, np.where(use_n, en_h, -1)).astype(np.int16)
    return SameSearch(b, a.soft, cnt, to_host(a.baud).astype(np.float64), to_host(a.eye).astype(np.float64), kind, pos,
                      nerr, to_host(cnt).astype(np.int64), n_pos, fs)


# --------------------------------------------------------------------------------------------- copies, vote, parse
@dataclass
class Copy:
    """One header burst after its 'ZCZC': soft bits on the host from the first header bit to the end of the burst."""

    row: int                   # audio row (host demodulation) it came from
    burst: int
    t_s: float                 # time of the sync pattern's first bit in the audio row (s)
    soft: np.ndarray           # (n,) float32, > 0 = 1
    sync_errors: int

    @property
    def hard(self) -> np.ndarray:
        return (self.soft > 0).astype(np.uint8)


def header_copies(s: SameSearch) -> list[Copy]:
    """The ZCZC hits of a search as copies (host transfer of the bits of those bursts only, once per search)."""
    if s.copies_cache is not None:
        return list(s.copies_cache)
    out = []
    hits = np.nonzero(s.kind == 1)[0]
    if len(hits) == 0:
        s.copies_cache = []
        return out
    xp = xp_of(s.soft)
    soft = to_host(s.soft[xp.asarray(hits)])
    for k, i in enumerate(hits):
        a = int(s.pos[i]) + SYNC_LEN
        n = int(s.count_host[i]) - a
        if n <= 0:
            continue
        t = (s.bursts.start[i] + (s.pos[i] * s.bursts.fs / max(s.baud[i], 1.0))) / s.bursts.fs
        out.append(Copy(int(s.bursts.row[i]), int(i), float(t), soft[k, a: a + min(n, 8 * MAX_HEADER_CHARS)].astype(np.float32),
                        int(s.n_err[i])))
    s.copies_cache = out
    return list(out)


def bits_to_text(bits: np.ndarray) -> tuple[str, np.ndarray]:
    """LSB-first bytes -> (7-bit text, the eighth bits)."""
    n = len(bits) // 8
    by = np.packbits(bits[: 8 * n].reshape(n, 8).astype(np.uint8), axis=1, bitorder="little")[:, 0]
    return "".join(chr(int(v) & 0x7F) for v in by), (by >> 7).astype(np.uint8)


def _log2_chernoff_tail(n3: int, n2: int, t: int) -> float:
    """log2 of the Chernoff bound on P(2 A3 + A2 >= t), A3 ~ Bin(n3, 1/4), A2 ~ Bin(n2, 1/2) (exact at the maximum)."""
    tmax = 2 * n3 + n2
    if t <= 0:
        return 0.0
    if t >= tmax:
        return -float(tmax) if t == tmax else -math.inf
    mean = 0.5 * n3 + 0.5 * n2
    if t <= mean:
        return 0.0

    def f(th: float) -> float:
        return (n3 * math.log(0.75 + 0.25 * math.exp(2 * th)) + n2 * math.log(0.5 + 0.5 * math.exp(th)) - th * t) / math.log(2)

    lo, hi = 0.0, 40.0
    for _ in range(200):                       # golden-section search on the convex exponent
        a = lo + 0.382 * (hi - lo)
        b = lo + 0.618 * (hi - lo)
        if f(a) < f(b):
            hi = b
        else:
            lo = a
    return min(0.0, f(0.5 * (lo + hi)))


def repetition_bits(n3: int, k3: int, n2: int, k2: int) -> float:
    """-log2 of the bound on P(2 A3 + A2 >= 2 k3 + k2) under the null (module docstring); 0 without repeats."""
    return max(0.0, -_log2_chernoff_tail(int(n3), int(n2), 2 * int(k3) + int(k2)))


@dataclass
class Message:
    """One decoded header: the voted text, the fields and the integrity count (check bits before the search)."""

    fields: dict
    copies: int
    host_row: int
    check_bits: float          # GRAMMAR_ANY_BITS + repetition bits
    repetition_bits: float
    grammar_bits: float
    n3: int
    k3: int
    n2: int
    k2: int
    copy_errors: list = field(default_factory=list)      # bits in the span where each copy differs from the vote
    copy_parsed: list = field(default_factory=list)      # whether each copy parses on its own
    eighth_bits: str = ""                                 # "0", "1" or "mixed" over the voted header
    t_s: list = field(default_factory=list)


def vote(copies: list[Copy]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Bitwise vote of up to three aligned copies: (voted bits (n,), copies available (n,), all-available-agree (n,))."""
    n = max(len(c.soft) for c in copies)
    C = len(copies)
    S = np.zeros((C, n), dtype=np.float32)
    A = np.zeros((C, n), dtype=bool)
    for i, c in enumerate(copies):
        S[i, : len(c.soft)] = c.soft
        A[i, : len(c.soft)] = True
    H = (S > 0) & A
    navail = A.sum(axis=0)
    ones = H.sum(axis=0)
    maj = ones * 2 > navail
    tie = ones * 2 == navail
    soft_sum = (S * A).sum(axis=0)
    v = np.where(tie, soft_sum > 0, maj).astype(np.uint8)
    agree = (navail >= 2) & ((ones == navail) | (ones == 0))
    return v, navail, agree


def decode_group(copies: list[Copy]) -> Message | None:
    """Vote a group of copies of one message, parse the voted header, count its bits."""
    if not copies:
        return None
    v, navail, agree = vote(copies)
    text, b8 = bits_to_text(v)
    f = parse_header(text)
    if f is None:
        return None
    span = 8 * f["length"]
    nav = navail[:span]
    ag = agree[:span]
    n3, k3 = int((nav >= 3).sum()), int((ag & (nav >= 3)).sum())
    n2, k2 = int((nav == 2).sum()), int((ag & (nav == 2)).sum())
    rep = repetition_bits(n3, k3, n2, k2)
    errs, parsed = [], []
    for c in copies:
        m = min(len(c.soft), span)
        errs.append(int((c.hard[:m] != v[:m]).sum()))
        parsed.append(parse_header(bits_to_text(c.hard)[0]) is not None)
    e8 = b8[: f["length"]]
    eighth = "0" if not e8.any() else ("1" if e8.all() else "mixed")
    return Message(f, len(copies), copies[0].row, GRAMMAR_ANY_BITS + rep, rep, GRAMMAR_ANY_BITS, n3, k3, n2, k2,
                   errs, parsed, eighth, [round(c.t_s, 3) for c in copies])


def groups(copies: list[Copy]) -> list[list[Copy]]:
    """The groupings tried: all copies of one host row when there are at most three, else every run of three
    consecutive copies (each grouping is one hypothesis in the integrity count)."""
    out = []
    by_row: dict[int, list[Copy]] = {}
    for c in sorted(copies, key=lambda c: (c.row, c.t_s)):
        by_row.setdefault(c.row, []).append(c)
    for cs in by_row.values():
        if len(cs) <= 3:
            out.append(cs)
        else:
            out += [cs[i: i + 3] for i in range(len(cs) - 2)]
    return out


def decode_messages(copies: list[Copy]) -> tuple[list[Message], int]:
    """Every grouping voted and parsed; returns (the messages that parse, best first; n_tried = the groupings tested,
    over every host row: each grouping is one test that random bits could pass, so the demodulator subtracts
    log2 C(n_tried, n_ok)). A host demodulation without a header copy tests nothing at this level (its sync search
    is in the verifier's bound)."""
    gs = groups(copies)
    msgs = [m for m in (decode_group(g) for g in gs) if m is not None]
    msgs.sort(key=lambda m: -m.check_bits)
    return msgs, max(len(gs), 1)


def message_span(s: SameSearch, m: Message) -> tuple[float, float]:
    """(start, end) in seconds of the audio row of the bursts whose header copies message m was voted from (the copies
    of its host row at its copy times), from the first burst's start to the last burst's end (phase 5F: where the
    message lies in the host's audio)."""
    bs = [c.burst for c in header_copies(s) if c.row == m.host_row and round(c.t_s, 3) in m.t_s]
    if not bs:                                     # not from this search: the copy times alone
        return (min(m.t_s), max(m.t_s)) if m.t_s else (0.0, 0.0)
    i = np.asarray(bs, dtype=np.int64)
    return float(s.bursts.start[i].min()) / s.bursts.fs, float(s.bursts.end[i].max()) / s.bursts.fs


def message_events(s: SameSearch, msgs: list[Message], fc: float, width_hz) -> list:
    """One core.types.Event per decoded message (phase 5F): the bursts of its copies in the host audio (message_span,
    seconds from the cut's start), the host's channel at fc (width_hz: a number, or a function of the message's host
    row), bits = its check bits (grammar + repetition, before the search), identity its originator and sender (never
    the alert itself)."""
    from ..events import span_event
    out = []
    for m in msgs:
        a, b = message_span(s, m)
        w = width_hz(m.host_row) if callable(width_hz) else width_hz
        out.append(span_event(a, b, fc, w, "SAME header", bits=float(m.check_bits),
                              identity={"originator": m.fields["originator"], "sender": m.fields["sender"]},
                              stats={"copies": int(m.copies)}))
    return out


__all__ = ["BAUD", "MARK_HZ", "SPACE_HZ", "BIT_S", "EVENT_CODES", "ORIGINATORS", "STATE_CODES", "GRAMMAR_ANY_BITS",
           "SYNC_CHECKED", "SYNC_LEN", "SYNC_MAX_ERR", "parse_header", "tone_fraction", "find_bursts", "search",
           "header_copies", "vote", "decode_group", "decode_messages", "repetition_bits", "log10_sync_p", "Copy",
           "Message", "SameSearch", "SameBursts", "bits_to_text"]
