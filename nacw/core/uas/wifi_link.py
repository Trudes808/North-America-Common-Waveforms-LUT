"""Which 802.11 frames are a drone's: the maker's registered prefix in an address, or the maker's element in a beacon (wave 3J).

An address is read in memory only: its first three octets are looked up here and nothing of it is kept or returned. The table is the IEEE registry's (standards-oui.ieee.org, MA-L, read 2026-12-26) for makers
of small aircraft. DJI and Parrot also make other things (cameras, hands-free sets): the label says the maker, not the model. Autel and the makers of toy drones have no prefix of their own there.
Elements: DJI's, 26:37:12 (Kismet, dot11_ie_221_dji_droneid.h); Parrot's own prefix (seen in its beacons). ASTM Remote ID's (FA:0B:BC) is not a maker's: see remote_id_astm_f3411.
"""
from __future__ import annotations

from collections import Counter

from ..types import Payload

PREFIXES = {
    "DJI": ("60601F", "481CB9", "8C5823", "0C9AE6", "E47A2C", "882985", "58B858", "34D262", "04A85A", "4C43F6"),
    "Parrot": ("00121C", "00267E", "9003B7", "903AE6", "A0143D"),
    "Skydio": ("381D14",),
    "Zipline": ("74B80F",),
}
_OF = {bytes.fromhex(p): m for m, ps in PREFIXES.items() for p in ps}
_ELEMENT = {**_OF, bytes.fromhex("263712"): "DJI"}
P_HEADER = 3 * len(_OF) * 2.0 ** -24            # a header of random octets: one of its (up to) three addresses begins with one of them


def maker(octets: bytes) -> str | None:
    """The maker one of the frame's addresses belongs to (maker_address)."""
    return maker_address(octets)[0]


def maker_address(octets: bytes) -> tuple[str | None, int]:
    """(the maker one of the frame's addresses belongs to, a hash of that address: in memory only, it tells frames of one station from those of another). `octets`: the frame from its first octet; control frames have one or two addresses, the others three."""
    if len(octets) < 10 or octets[0] & 3:
        return None, 0
    kind, sub = octets[0] >> 2 & 3, octets[0] >> 4
    n = 3 if kind in (0, 2) else (1 if sub in (12, 13) else 2 if sub in (8, 9, 10, 11, 14, 15) else 0)
    for i in range(n):
        m = _OF.get(bytes(octets[4 + 6 * i: 7 + 6 * i]))
        if m:
            return m, hash(bytes(octets[4 + 6 * i: 10 + 6 * i]))
    return None, 0


def maker_elements(mpdu: bytes) -> str | None:
    """The maker whose vendor element a beacon or probe response carries."""
    if len(mpdu) < 40 or mpdu[0] not in (0x80, 0x50):
        return None
    i, end = 36, len(mpdu) - 4
    while i + 2 <= end:
        n = mpdu[i + 1]
        if mpdu[i] == 221 and n >= 3 and i + 2 + n <= end:
            m = _ELEMENT.get(bytes(mpdu[i + 2: i + 5]))
            if m:
                return m
        i += 2 + n
    return None


def of_heads(heads: dict) -> dict:
    """{PPDU index: maker} of the frame heads the front end decoded."""
    out = {i: maker(b) for i, b in heads.items()}
    return {i: m for i, m in out.items() if m}


def summary(frames: list[bytes]) -> dict:
    """Counts over frames whose check held: kinds, and the makers seen. No address, no name, no octet of a body."""
    kinds: Counter = Counter()
    makers: Counter = Counter()
    for f in frames:
        kinds[("management", "control", "data", "extension")[f[0] >> 2 & 3]] += 1
        m = maker(f) or maker_elements(f)
        if m:
            makers[m] += 1
    return {"frame_kinds": dict(kinds), "makers": dict(makers.most_common())}


def protection(frames: list[bytes]) -> tuple[Payload, str]:
    """The state of the data frames, by their own Protected bit."""
    data = [f for f in frames if f[0] >> 2 & 3 == 2 and not f[0] >> 4 & 4]
    on = sum(bool(f[1] & 0x40) for f in data)
    if not data:
        return Payload.NONE, "no data frame read"
    return (Payload.ENCRYPTED if on else Payload.CLEAR), f"Protected bit set on {on} of {len(data)} data frames"


# ------------------------------------------------------------------------------------------------ recognitions that need whole frames
WFB_HEAD = bytes.fromhex("0801")
WFB_BITS = 100                             # frame control, broadcast receiver, "WB" and the transmitter repeated as the third address


def is_wfb(f: bytes) -> bool:
    """A frame of WFB-ng (svpcom/wfb-ng, GPL-3.0, src/wifibroadcast.hpp): an unprotected data frame to everybody whose second and third address are the same and begin with "WB"."""
    return len(f) >= 28 and f[:2] == WFB_HEAD and f[4: 10] == b"\xff" * 6 and f[10: 12] == b"WB" and f[10: 16] == f[16: 22]


def whole_frames(fe, formats: tuple, first_octets: tuple = (), most: int = 256) -> tuple[list, int]:
    """([(PPDU, frame with a right FCS)], PSDUs tried) of the front end's PPDUs of `formats`; with `first_octets` only those whose decoded head begins with one of them. Kept on the front end."""
    import numpy as np

    from ..wifi import psdu, special
    key = f"_whole_{formats}_{first_octets}"
    got = getattr(fe, key, None)
    if got is None:
        if first_octets:
            idx = [i for i, b in sorted(special.heads(fe).items()) if b and b[0] in first_octets]
        else:
            idx = np.flatnonzero(np.isin(fe.host("fmt"), formats)).tolist() if fe.n else []
        res = psdu.decode(fe, idx[:most]) if idx else []
        got = [(r.index, m) for r in res for m in r.mpdus], sum(r.n_fcs_tried for r in res)
        setattr(fe, key, got)
    return got
