"""What stage 3 reports from the MPDUs it decoded, shared by every Wi-Fi demodulator (DSSS and OFDM generations,
Wi-Fi Direct / NAN, AWDL): one summary of the open fields, the encryption indicators and the protocol marks.

    s = FrameSummary()
    s.add(mpdu_bytes, phy="non_ht", rate_mbps=6)     # an MPDU whose FCS passed (header + body + FCS)
    d.fields.update(s.fields())                       # networks, frame kinds, SSIDs, RSN suites, ...
    s.encryption_text(), s.payload()                  # from the Protected bit and the RSN elements, never entropy

"Identify, do not intercept": only headers, management bodies (beacons, probes, action frames: SSID, channel,
country, capability elements, RSN suites, vendor OUIs) and the clear security header of protected frames are
read. Data-frame bodies are neither kept nor returned: a data MPDU contributes its addresses, its kind and its
Protected bit only. Addresses are reported as counts in `fields` (`n_bssids`, `n_transmitters`) and as values
in `fields["bssids"]` (open fields of the protocol, like BLE advertiser addresses), capped at 16.

Sources: the frame layouts are those of nacw.core.wifi.mac / ies (Linux include/linux/ieee80211.h, see there).
"""
from __future__ import annotations

from collections import Counter

from . import mac

MAX_LIST = 16
NO_BODY_DATA = (4, 12)          # Null and QoS Null data subtypes: no frame body, nothing to protect


class FrameSummary:
    """Accumulates the parse of MPDUs that passed their FCS."""

    def __init__(self):
        self.n = 0
        self.kinds = Counter()
        self.ssids = Counter()
        self.bssids = Counter()
        self.transmitters = Counter()
        self.channels = Counter()
        self.countries = Counter()
        self.beacon_intervals = Counter()
        self.privacy_networks = set()
        self.open_networks = set()
        self.rsn = {}                                  # bssid -> {"pairwise": [...], "akm": [...], "group": ...}
        self.protected = 0
        self.unprotected_data = 0
        self.null_data = 0
        self.vendor_ouis = Counter()
        self.capabilities = Counter()                  # HT / VHT / HE / EHT elements seen in beacons / probes
        self.phy = Counter()
        self.awdl = Counter()                          # AWDL subtypes (psf / mif / other)
        self.nan = Counter()                           # NAN SDF / beacon
        self.p2p = Counter()
        self.nan_clusters = Counter()
        self.timestamps = []                           # (beacon TSF us, bssid) of beacons, for timing tests

    # ------------------------------------------------------------------------------------------ input
    def add(self, mpdu: bytes, phy: str = "", rate_mbps: float | None = None, t_s: float | None = None) -> mac.ParsedFrame:
        """Parse one MPDU (with its 4-octet FCS, already checked by the caller) and fold it into the summary."""
        pf = mac.parse_frame(mpdu, has_fcs=True, check_fcs=False)
        self.n += 1
        h = pf.header
        self.kinds[pf.kind] += 1
        if phy:
            self.phy[phy if rate_mbps is None else f"{phy} {rate_mbps:g} Mbps"] += 1
        if h.addr2:
            self.transmitters[h.addr2] += 1
        bssid = _bssid(h)
        if bssid:
            self.bssids[bssid] += 1
        if h.protected:
            self.protected += 1
        elif h.ftype == mac.TYPE_DATA and h.subtype not in NO_BODY_DATA and h.body_end > h.body_start:
            self.unprotected_data += 1                 # a data MPDU with a body in the clear (body not kept)
        elif h.ftype == mac.TYPE_DATA:
            self.null_data += 1
        body = pf.body or {}
        el = body.get("elements") or {}
        if el:
            ss = el.get("ssid")
            if ss and ss.get("ok") and h.subtype in (mac.ST_BEACON, mac.ST_PROBE_RESP):
                self.ssids["<hidden>" if ss.get("hidden") else ss.get("text", "")] += 1
            if el.get("channel") is not None:
                self.channels[int(el["channel"])] += 1
            c = el.get("country")
            if c and c.get("ok"):
                self.countries[c["country"]] += 1
            r = el.get("rsn")
            if r and r.get("ok") and bssid:
                self.rsn[bssid] = {"group": _name(r.get("group_cipher")),
                                   "pairwise": [_name(x) for x in r.get("pairwise", [])],
                                   "akm": [_name(x) for x in r.get("akm", [])]}
            for k in ("has_ht", "has_vht", "has_he", "has_eht"):
                if el.get(k):
                    self.capabilities[k[4:].upper()] += 1
            for v in el.get("vendor", []):
                if v.get("ok"):
                    self.vendor_ouis[f"{v['oui']}/{v.get('oui_type')}"] += 1
            if el.get("has_p2p"):
                self.p2p[pf.kind] += 1
            if el.get("has_nan"):
                self.nan[pf.kind] += 1
        if h.subtype in (mac.ST_BEACON, mac.ST_PROBE_RESP) and h.ftype == mac.TYPE_MGMT and "privacy" in body:
            (self.privacy_networks if body["privacy"] else self.open_networks).add(bssid)
            if body.get("beacon_interval_tu"):
                self.beacon_intervals[int(body["beacon_interval_tu"])] += 1
            if h.subtype == mac.ST_BEACON and "timestamp_us" in body and t_s is not None:
                self.timestamps.append((float(t_s), int(body["timestamp_us"]), bssid))
        if pf.kind.startswith("awdl"):
            self.awdl[pf.kind] += 1
        if pf.kind == "nan_sdf":
            self.nan[pf.kind] += 1
        if pf.kind == "p2p_action":
            self.p2p[pf.kind] += 1
        if pf.kind in ("nan_sdf", "nan_beacon") and h.addr3:
            self.nan_clusters[h.addr3] += 1
        return pf

    # ------------------------------------------------------------------------------------------ output
    def fields(self) -> dict:
        top = lambda c: [k for k, _ in c.most_common(MAX_LIST)]  # noqa: E731
        out = {"mpdus_fcs_ok": self.n, "frame_kinds": dict(self.kinds.most_common()),
               "n_bssids": len(self.bssids), "n_transmitters": len(self.transmitters), "bssids": top(self.bssids),
               "ssids": top(self.ssids), "protected_mpdus": self.protected, "unprotected_data_mpdus": self.unprotected_data,
               "null_data_mpdus": self.null_data}
        if self.channels:
            out["ds_channels"] = dict(self.channels.most_common())
        if self.countries:
            out["countries"] = dict(self.countries.most_common())
        if self.beacon_intervals:
            out["beacon_interval_tu"] = dict(self.beacon_intervals.most_common())
        if self.rsn:
            out["rsn"] = {b: v for b, v in list(self.rsn.items())[:MAX_LIST]}
        if self.capabilities:
            out["capability_elements"] = dict(self.capabilities)
        if self.vendor_ouis:
            out["vendor_elements"] = dict(self.vendor_ouis.most_common(MAX_LIST))
        if self.phy:
            out["phy_rates"] = dict(self.phy.most_common())
        if self.awdl:
            out["awdl_frames"] = dict(self.awdl)
        if self.nan:
            out["nan_frames"] = dict(self.nan)
        if self.p2p:
            out["p2p_frames"] = dict(self.p2p)
        if self.nan_clusters:
            out["nan_clusters"] = top(self.nan_clusters)
        return out

    def encryption_text(self) -> str:
        """The encryption indicators read: the Protected Frame bit of the MPDUs, the Privacy capability bit and
        the RSN suites of the networks' beacons. Empty when no MPDU was read."""
        if self.n == 0:
            return ""
        parts = [f"Protected bit set on {self.protected} of {self.n} MPDUs"]
        if self.rsn:
            suites = Counter()
            for v in self.rsn.values():
                suites[f"{'/'.join(x for x in v['pairwise'] if x) or '?'} + {'/'.join(x for x in v['akm'] if x) or '?'}"] += 1
            parts.append("RSN " + ", ".join(f"{k} ({n} BSS)" for k, n in suites.most_common(4)))
        if self.open_networks:
            parts.append(f"{len(self.open_networks)} open network(s) (Privacy bit clear)")
        return "; ".join(parts)

    def payload(self):
        """Payload state from the protocol's own indicators: clear when data MPDUs with a body were seen without
        the Protected bit (their bodies are not kept); encrypted when protected MPDUs were read and no clear data;
        none when only management, control and Null data frames were read."""
        from ..types import Payload
        if self.unprotected_data:
            return Payload.CLEAR
        if self.protected:
            return Payload.ENCRYPTED
        if self.n:
            return Payload.NONE
        return Payload.NOT_ATTEMPTED


def _bssid(h: mac.MacHeader):
    """BSSID of a frame (management: A3; data: by the DS bits; control: none)."""
    if h.ftype == mac.TYPE_MGMT:
        return h.addr3
    if h.ftype == mac.TYPE_DATA:
        if not h.to_ds and not h.from_ds:
            return h.addr3
        if h.to_ds and not h.from_ds:
            return h.addr1
        if h.from_ds and not h.to_ds:
            return h.addr2
    return None


def _name(s):
    if not s:
        return None
    return s.get("name") or f"{s.get('oui')}:{s.get('type')}"


__all__ = ["FrameSummary", "MAX_LIST"]
