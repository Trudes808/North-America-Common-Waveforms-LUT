"""The channel ledger of the live mode (PLAN 3.6): what has been found where, keyed by absolute RF.

An `Entry` says "this spot in frequency holds this waveform": the box shapes it was seen with (`footprints`), the
channel a verifier or demodulator placed it on (`channel`), the parameter set it was found with (`Params`, from the
stage-1 descriptor), the classification and the level proven, its state (`pending`, `settled`, `parked`) and its
history (first / last seen, detections, attempts and their cost). Entries may overlap: querying a frequency returns
the stack (2426 MHz can hold BLE advertising channel 38, a BR/EDR hop channel, a 20 MHz Wi-Fi channel and an 802.15.4
channel at once).

Two tests decide whether a detection is something the ledger already knows:

  * `geometry_match` (no measurement): the detection's box has the same footprint as one an entry was seen with,
    centre and width within the tolerances of `Tolerances` (bins of the detector, or a fraction of the width).
  * `novelty` (with the detection's stage-1 descriptor): an entry explains a measured detection when the box is the
    same footprint, lies inside the entry's channel, or is a fragment of one of its footprints (inside it, with edges
    that are no edges: the power does not drop across them), and no descriptor field contradicts the entry's parameter set
    (modulation class, deviation, symbol-rate line, burst length, OFDM sub-carrier spacing, occupied bandwidth). A
    field measured on one side only is neutral. The tolerances are chosen from data (docs/dev/reports, phase 4S).

Settled means no more stage-2 or stage-3 work for the detections an entry explains: CONFIRMED settles; VERIFIED
settles when the waveform cannot do better (`waveform_ceiling`: a property the stage classes declare, `ceiling`,
defaulting to CONFIRMED when the waveform has a demodulator and VERIFIED when it has only a verifier); a CANDIDATE
with nothing to try settles at CANDIDATE. An entry whose attempts failed is `parked` (an unknown, or a candidate that
never verified) and still explains later detections with its parameter set.

Ageing: an entry not seen for `stale_after_s` becomes stale and is re-checked cheaply the next time it is seen;
expiry (`expire_after_s`) is off by default. `save` / `load` keep what was learned across a restart (JSON);
`table_rows`, `to_csv` and `to_markdown` list what is at each frequency, stacks grouped per channel.

Identify, do not intercept: `identity` keeps only network and station identifiers a demodulator already reported
(IDENTITY_FIELDS: cell identity, RDS PI / call sign, P25 NAC / WACN / system, DMR colour code, PAN ids, ...); device
addresses, names and payload are never kept.
"""
from __future__ import annotations

import csv
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from ..core import registry
from ..core.sigmf_io import ALTERNATIVES_SEP, ESTIMATE_PREFIX
from ..core.types import Level

STATES = ("pending", "settled", "parked")
LEDGER_VERSION = "nacw ledger 1 (phase 4S)"

# network and station identities a demodulator reports that the ledger may keep; nothing else of DemodResult.fields
IDENTITY_FIELDS = ("pci", "nid1", "nid2", "duplex", "dl_bandwidth_rb", "tx_ports",          # LTE cell
                   "pi", "callsign", "pi_codes", "pty", "pty_name", "ps",                    # RDS station (PS: its name)
                   "call_sign", "short_name", "universal_short_name", "facility_id", "country",  # HD Radio SIS station identity
                   "tsid", "tvct_tsid", "virtual_channels", "bsid",                            # ATSC transport and its PSIP channels
                   "sender", "originator",                                                   # SAME: the station sending (not the message)
                   "nac", "wacn", "system_id", "rfss_id", "site_id",                         # P25 system
                   "colour_code", "colour_codes",                                            # DMR
                   "rfpi",                                                                   # DECT base
                   "pans",                                                                   # 802.15.4 PAN ids
                   "channel", "mode", "baud", "chip_rate_hz", "variant")                     # PHY facts


# =========================================================================================== carrier channels
# Licensed carriers whose band holds nothing but themselves (phase 7S): an entry of one of these waveforms, once VERIFIED,
# keeps the carrier's occupied band (`Entry.carrier`, at most this wide) beside its channel, and every detector box inside
# that band is a fragment of it, however narrow (a 122 kHz piece of a 5 MHz LTE carrier is the carrier, not a newcomer: on
# the 700 MHz capture 58 such pieces were parked as unknowns, each measured and tried). The channel itself (what spot
# checks, co-resident probes and merge-on-verify use) stays the verifier's. Unlicensed channels (Wi-Fi) are not here:
# Bluetooth, 802.15.4 and other bursts share them (the 15 % rule, Tolerances.channel_min_frac, keeps those apart).
CARRIER_MAX_HZ = {"lte_downlink": 20.0e6, "nr_fr1_dl": 100.0e6, "atsc_tv": 6.0e6, "atsc3_tv": 6.0e6}
CARRIER_EDGE_FRAC = 0.03       # a carrier's box spills past its occupied band by a bin or two and flickers: this share of slack


def carrier_channel(e) -> bool:
    """The entry is a verified licensed carrier with a known occupied band: boxes inside it are its fragments."""
    return bool(e.carrier) and e.waveform_id in CARRIER_MAX_HZ and e.level >= Level.VERIFIED


# Shared channels (phase 7S round 2): a verified Wi-Fi channel is no carrier (Bluetooth and 802.15.4 hop through it),
# but a box inside it at least Tolerances.wide_fragment_hz wide and narrower than a packet (fragment_max_frac of the
# channel) is a piece of the Wi-Fi emission when its own descriptor shows the WAVEFORM's class (class_disagreements):
# not compared with what the entry's first box measured (an entry verified as 802.11 OFDM whose first box measured "fm",
# "am" or "psk" kept OFDM pieces apart: 13 boxes 3 MHz or wider were parked as unknowns on the 2.4 GHz capture). The
# class must be shown, not merely not contradicted: on the real 2.4 GHz capture Bluetooth boxes are drawn up to 4.6 MHz
# wide and measure "fsk" or "noise", and "no contradiction" let 13 of them join Wi-Fi entries. Per waveform: the classes
# that show it, the OFDM sub-carrier spacings that show it (a measured spacing is evidence on its own), and the least
# width of a box it explains -- 802.11b's class group (single carrier) is Bluetooth's and 802.15.4's too, so a DSSS
# fragment must be wider than any box of theirs (5 MHz).
_WIFI_OFDM = (("ofdm",), (312500.0, 78125.0), 0.0)
WAVEFORM_CLASS = {"wifi_80211b_dsss": (("psk",), (), 5.0e6),
                  **{w: _WIFI_OFDM for w in ("wifi_ofdm_80211ag", "wifi_ht_80211n", "wifi_vht_80211ac", "wifi_he_80211ax",
                                             "wifi_eht_80211be", "wifi_awdl_apple", "wifi_direct_nan")},
                  **{w: (("ofdm",), (156250.0, 78125.0), 0.0) for w in ("dsrc_80211p", "public_safety_4940")}}


# =========================================================================================== waveform ceilings
def waveform_ceiling(waveform_id: str) -> Level:
    """The best level a waveform can reach by design: the stage classes may declare `ceiling` (a Level); otherwise
    CONFIRMED when it has a demodulator, VERIFIED when it has only a verifier, CANDIDATE when it has neither."""
    dem, ver = registry.demodulator(waveform_id), registry.verifier(waveform_id)
    for obj in (dem, ver):
        c = getattr(obj, "ceiling", None) if obj is not None else None
        if c is not None:
            return Level(c)
    if dem is not None:
        return Level.CONFIRMED
    if ver is not None:
        return Level.VERIFIED
    return Level.CANDIDATE


def ceiling_of(waveforms: list[str]) -> Level:
    """The best level any of these waveforms can reach (CANDIDATE when the list is empty)."""
    return max((waveform_ceiling(w) for w in waveforms), default=Level.CANDIDATE)


# =========================================================================================== parameter set
@dataclass
class Params:
    """The parameter set of a detection or an entry: geometry of the box plus the stage-1 descriptor fields that
    separate waveforms sharing a spot. None = not measured (neutral in comparisons)."""

    fc_hz: float
    bw_hz: float
    centroid_hz: float | None = None      # power centroid (absolute Hz), SNR >= 6 dB only
    obw_hz: float | None = None           # 99 % occupied bandwidth, SNR >= 6 dB only
    snr_db: float | None = None
    mod_class: str | None = None          # stage-1 coarse class (fm, fsk, psk, ofdm, am, cw, pulse, css, vsb, noise)
    class_conf: float | None = None
    dev_hz: float | None = None           # FM / FSK deviation estimate
    rate_hz: float | None = None          # strongest symbol-rate line (|y|^2 or instantaneous-frequency transitions)
    rate_snr_db: float | None = None
    burst_s: float | None = None          # median burst length (coarse scale)
    duty: float | None = None             # fraction of the window on (coarse scale)
    ofdm_scs_hz: float | None = None      # OFDM sub-carrier spacing (cyclic-prefix correlation)
    edge_db: float | None = None          # power drop across the box edges: small when the emission runs past the box
    temporal: str | None = None           # track temporal class
    n: int = 1                            # measurements behind these values

    def to_dict(self) -> dict:
        return {k: (round(v, 6) if isinstance(v, float) else v) for k, v in asdict(self).items() if v is not None}

    @classmethod
    def from_dict(cls, d: dict) -> Params:
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


def params_from_sdw(sdw: dict | None, f_lo: float, f_hi: float, temporal: str | None = None) -> Params:
    """The parameter set of a box from its stage-1 descriptor (measure.measure_track output); geometry only when the
    descriptor is missing or not measured."""
    p = Params(0.5 * (f_lo + f_hi), f_hi - f_lo, temporal=temporal)
    if not sdw or not sdw.get("measured"):
        return p
    m, L, c, o = sdw.get("mod", {}), sdw.get("lines", {}), sdw.get("coarse", {}), sdw.get("ofdm", {})
    snr = max(float(m.get("snr_db", -99.0) or -99.0), float(m.get("snr_tight_db", -99.0) or -99.0))
    p.snr_db = round(snr, 1) if snr > -99 else None
    p.mod_class = m.get("class")
    p.class_conf = m.get("class_conf")
    if snr >= 6.0:
        if m.get("obw99_hz"):
            p.obw_hz = float(m["obw99_hz"])
        if m.get("centroid_hz") is not None:
            p.centroid_hz = float(sdw.get("fc_hz", p.fc_hz)) + float(m["centroid_hz"])
    if p.mod_class in ("fm", "fsk") and m.get("dev_est_hz"):
        p.dev_hz = float(m["dev_est_hz"])
    lines = [(f, s) for f, s in (L.get("abs2") or [])[:1] + (L.get("finst") or [])[:1]]
    if lines:
        f, s = max(lines, key=lambda x: x[1])
        p.rate_hz, p.rate_snr_db = abs(float(f)), float(s)
    if c.get("dur_p50"):
        p.burst_s = float(c["dur_p50"])
    if c.get("duty") is not None:
        p.duty = float(c["duty"])
    if o.get("scs_hz") and o.get("peaks") and o["peaks"][0].get("ratio", 0) >= 6:
        p.ofdm_scs_hz = float(o["scs_hz"])
    if m.get("edge_drop_db") is not None:
        p.edge_db = float(m["edge_drop_db"])
    return p


@dataclass
class Tolerances:
    """When two parameter sets describe the same emitter. Chosen from data (phase 4S report: repeated detections of
    one emitter on the real captures must match their own entry, detections of other waveforms at the same spot on
    synthetic mixtures must not)."""

    fc_bins: float = 2.0                  # geometry: |delta centre| <= max(fc_bins x bin, fc_frac x width)
    fc_frac: float = 0.25
    bw_bins: float = 3.0                  # geometry: |delta width| <= max(bw_bins x bin, bw_frac x width)
    bw_frac: float = 0.35
    channel_slack_bins: float = 1.0       # a box inside an entry's channel (+- this many bins) is a fragment of it ...
    channel_min_frac: float = 0.15        # ... when at least this share of the channel wide (FM fragments 0.2; BLE in Wi-Fi 0.05)
    fragment_edge_db: float | None = None # a box inside a footprint whose edges are no edges (power drop across them below
                                          # this) is a fragment of that emission; None (default, from data: 3 dB absorbed
                                          # other waveforms on 2.4 GHz): fragments only inside a verified channel
    fragment_obw_ratio: float | None = 1.5   # ... or whose occupied bandwidth is this many times its box (runs past it)
    class_min_conf: float = 0.6           # classes contradict only when both are at least this confident ...
    class_min_snr_db: float = 10.0        # ... and both measured at this SNR or better
    class_groups: tuple = (("fm", "fsk", "cw", "am", "psk"), ("ofdm",), ("pulse",), ("css",), ("vsb",))   # single-carrier classes
                                          # flip on one burst (an 802.15.4 frame measured "am"); keeping them apart separated nothing
    dev_ratio: float = 1.25               # deviation: contradiction when the ratio exceeds this (both fm / fsk)
    dev_min_snr_db: float = 10.0
    rate_tol: float = 0.03                # symbol-rate lines: contradiction when both strong and further apart
    rate_min_line_db: float = 15.0
    burst_ratio: float = 4.0              # burst length: contradiction when both bursty and the ratio exceeds this
    burst_max_duty: float = 0.5
    scs_tol: float = 0.05                 # OFDM sub-carrier spacing
    obw_ratio: float = 2.0                # occupied bandwidth: contradiction when both measured >= 10 dB SNR
    obw_min_snr_db: float = 10.0
    wide_fragment_hz: float | None = 3.0e6   # a box this wide or wider inside a verified shared channel (WAVEFORM_CLASS) ...
    fragment_max_frac: float = 0.7        # ... and narrower than this share of it is compared with the waveform's class

    def geometry_tol(self, bin_hz: float, bw_hz: float) -> tuple[float, float]:
        return max(self.fc_bins * bin_hz, self.fc_frac * bw_hz), max(self.bw_bins * bin_hz, self.bw_frac * bw_hz)


TOLERANCES = Tolerances()


def _group(cls: str | None, tol: Tolerances) -> int | None:
    for i, g in enumerate(tol.class_groups):
        if cls in g:
            return i
    return None


def compare_params(a: Params, b: Params, tol: Tolerances = TOLERANCES, fragment: bool = False) -> list[str]:
    """The descriptor fields on which two parameter sets contradict each other (empty = compatible). Geometry is
    not compared here (Entry.relation). `fragment`: `a` is measured on a box cut out of `b`'s emission, so its
    occupied bandwidth says nothing."""
    out = []
    snr_a, snr_b = a.snr_db if a.snr_db is not None else -99.0, b.snr_db if b.snr_db is not None else -99.0
    ga, gb = _group(a.mod_class, tol), _group(b.mod_class, tol)
    if (ga is not None and gb is not None and ga != gb and (a.class_conf or 0) >= tol.class_min_conf
            and (b.class_conf or 0) >= tol.class_min_conf and min(snr_a, snr_b) >= tol.class_min_snr_db):
        out.append(f"class {a.mod_class} vs {b.mod_class}")
    if a.dev_hz and b.dev_hz and min(snr_a, snr_b) >= tol.dev_min_snr_db:
        r = max(a.dev_hz, b.dev_hz) / max(min(a.dev_hz, b.dev_hz), 1e-9)
        if r > tol.dev_ratio:
            out.append(f"deviation {a.dev_hz / 1e3:.1f} vs {b.dev_hz / 1e3:.1f} kHz")
    if (a.rate_hz and b.rate_hz and (a.rate_snr_db or 0) >= tol.rate_min_line_db and (b.rate_snr_db or 0) >= tol.rate_min_line_db
            and abs(a.rate_hz - b.rate_hz) > tol.rate_tol * max(a.rate_hz, b.rate_hz)):
        out.append(f"rate line {a.rate_hz:.0f} vs {b.rate_hz:.0f} Hz")
    if (a.burst_s and b.burst_s and (a.duty if a.duty is not None else 1.0) <= tol.burst_max_duty
            and (b.duty if b.duty is not None else 1.0) <= tol.burst_max_duty):
        r = max(a.burst_s, b.burst_s) / max(min(a.burst_s, b.burst_s), 1e-12)
        if r > tol.burst_ratio:
            out.append(f"burst {a.burst_s * 1e3:.3g} vs {b.burst_s * 1e3:.3g} ms")
    if a.ofdm_scs_hz and b.ofdm_scs_hz and abs(a.ofdm_scs_hz - b.ofdm_scs_hz) > tol.scs_tol * max(a.ofdm_scs_hz, b.ofdm_scs_hz):
        out.append(f"OFDM spacing {a.ofdm_scs_hz:.0f} vs {b.ofdm_scs_hz:.0f} Hz")
    if a.obw_hz and b.obw_hz and min(snr_a, snr_b) >= tol.obw_min_snr_db and not fragment:
        r = max(a.obw_hz, b.obw_hz) / max(min(a.obw_hz, b.obw_hz), 1.0)
        if r > tol.obw_ratio:
            out.append(f"OBW {a.obw_hz / 1e3:.0f} vs {b.obw_hz / 1e3:.0f} kHz")
    return out


def class_disagreements(a: Params, waveform_id: str, width_hz: float, tol: Tolerances = TOLERANCES) -> list[str]:
    """Why a wide fragment (width_hz) does not show a waveform's class (WAVEFORM_CLASS); empty = it does. It shows it
    with an OFDM sub-carrier spacing of the waveform, or with a class of the waveform's group measured confidently
    (class_min_conf) at class_min_snr_db or better (the conditions under which compare_params trusts a class); a
    measured spacing that is not the waveform's, or a box narrower than the waveform's least width, disagrees."""
    classes, scs, min_w = WAVEFORM_CLASS[waveform_id]
    snr = a.snr_db if a.snr_db is not None else -99.0
    if width_hz < min_w:
        return [f"{width_hz / 1e6:.1f} MHz, narrower than a {waveform_id} fragment ({min_w / 1e6:.0f} MHz)"]
    if a.ofdm_scs_hz and scs:
        if any(abs(a.ofdm_scs_hz - s) <= tol.scs_tol * max(a.ofdm_scs_hz, s) for s in scs):
            return []
        return [f"OFDM spacing {a.ofdm_scs_hz:.0f} Hz vs {waveform_id}"]
    ga = _group(a.mod_class, tol)
    if ga is not None and (a.class_conf or 0) >= tol.class_min_conf and snr >= tol.class_min_snr_db \
            and ga in {_group(c, tol) for c in classes}:
        return []
    return [f"class {a.mod_class} ({a.class_conf or 0:.1f}, {snr:.0f} dB) does not show {waveform_id} ({'/'.join(classes)})"]


def merge_params(old: Params, new: Params) -> Params:
    """An entry's parameter set after one more measurement: running means of the numeric fields (the class of the
    more confident measurement), counts kept. Geometry is not merged (footprints keep it)."""
    out = Params(**asdict(old))
    w0, w1 = old.n / (old.n + 1.0), 1.0 / (old.n + 1.0)
    for k in ("centroid_hz", "obw_hz", "snr_db", "dev_hz", "burst_s", "duty", "ofdm_scs_hz"):
        a, b = getattr(old, k), getattr(new, k)
        setattr(out, k, b if a is None else a if b is None else w0 * a + w1 * b)
    if new.rate_hz and (old.rate_hz is None or (new.rate_snr_db or 0) > (old.rate_snr_db or 0)):
        out.rate_hz, out.rate_snr_db = new.rate_hz, new.rate_snr_db
    if new.mod_class and (old.mod_class in (None, "unknown") or (new.class_conf or 0) > (old.class_conf or 0)):
        out.mod_class, out.class_conf = new.mod_class, new.class_conf
    out.n = old.n + 1
    return out


# =========================================================================================== entries
@dataclass
class Footprint:
    """A box shape an entry was seen with (absolute Hz) and the detector resolution it was drawn at."""

    f_lo: float
    f_hi: float
    bin_hz: float
    n: int = 1

    @property
    def fc(self) -> float:
        return 0.5 * (self.f_lo + self.f_hi)

    @property
    def bw(self) -> float:
        return self.f_hi - self.f_lo


@dataclass
class Entry:
    eid: str
    footprints: list[Footprint]
    params: Params
    state: str = "pending"                 # pending | settled | parked
    stage: str = "unmeasured"              # pending entries: sighted (placed by its box's geometry alone, waiting for a search of its
                                           # channel: no IQ looked at, level DETECTED) | unmeasured (no stage 1 yet) | measured |
                                           # swept (verified by a channel search, waiting for a longer one)
    channel: tuple | None = None           # (centre Hz, width Hz) placed by a verifier / demodulator, or None
    carrier: tuple | None = None           # licensed carrier (CARRIER_MAX_HZ): (centre Hz, occupied width Hz), its fragments' band
    label: str = "signal"                  # bare label ("FM_broadcast", "A|B" for an open tie); written via label_text
    library_entry: str = ""
    waveform_id: str = ""
    level: Level = Level.DETECTED
    confidence: float = 0.0
    alternatives: list = field(default_factory=list)      # labels of an open stage-1 tie
    resolved_by: str = ""
    verified_by: str = ""
    integrity_bits: float = 0.0
    identity: dict = field(default_factory=dict)
    payload: str = "not_attempted"
    encryption: str = ""
    waveforms: list = field(default_factory=list)          # waveforms stage 1 lets the ladder try
    note: str = ""                                         # why the entry is in its state (parked: what failed)
    look: str = ""                                         # the tuned band it was found in
    first_seen: float = 0.0
    last_seen: float = 0.0
    detections: int = 0
    frames: int = 0
    attempts: list = field(default_factory=list)           # [{t, window_s, level, seconds, waveforms, why}]
    stage1_s: float = 0.0
    stage23_s: float = 0.0
    stale: bool = False
    parent: str = ""                                       # sub-channel: the entry of the wide box it was cut from
    children: dict = field(default_factory=dict)           # wide box: summary of its sub-channels
    kind: str = "detection"                                # detection | child
    reached: dict = field(default_factory=dict)            # level / state -> stream time first reached (time to label)
    sighting: dict = field(default_factory=dict)           # what the box's geometry admits (pipeline.intake; no IQ): {admits: record
                                                           # labels, waveforms, searched: waveforms its channels were searched for, low}
    absent: dict = field(default_factory=dict)             # co-resident waveforms tried and not found: {waveform: {t, n, why}}
    averaged: bool = False                                 # verified by its block averaged over a second (pipeline.live_average): the ordinary verifier does not see it
    how: str = ""                                          # a last best guess (pipeline.live_guesses): the rule that gave the label ("receiver artefact", "clock
                                                           # interference", "licensed band", "burst in a shared band") or withdrew stage 1's ("none")
    evidence: str = ""                                     # ... and its words
    was: dict = field(default_factory=dict)                # ... and what the stages had left there: {label, library_entry, level, confidence, alternatives}

    # ------------------------------------------------------------------ geometry
    def span(self) -> tuple[float, float]:
        """(f_lo, f_hi): the footprints and the channel. Cached until a footprint is added or replaced (add_footprint
        counts its changes in `_fpv`) or the channel changes (phase 7S round 2: the gate asks every entry's span for
        every detection, 7 M times in 5 s of the 100 MSps capture)."""
        fps = self.footprints
        key = (len(fps), self.__dict__.get("_fpv", 0), self.channel)
        c = self.__dict__.get("_span")
        if c is not None and c[0] == key:
            return c[1]
        lo = [fp.f_lo for fp in fps]
        hi = [fp.f_hi for fp in fps]
        if self.channel:
            lo.append(self.channel[0] - 0.5 * self.channel[1])
            hi.append(self.channel[0] + 0.5 * self.channel[1])
        v = (min(lo), max(hi))
        self.__dict__["_span"] = (key, v)
        return v

    @property
    def f_lo(self) -> float:
        return self.span()[0]

    @property
    def f_hi(self) -> float:
        return self.span()[1]

    @property
    def fc(self) -> float:
        return self.channel[0] if self.channel else self.params.fc_hz

    def same_footprint(self, f_lo: float, f_hi: float, bin_hz: float, tol: Tolerances = TOLERANCES) -> bool:
        fc, bw = 0.5 * (f_lo + f_hi), f_hi - f_lo
        for fp in self.footprints:
            dfc, dbw = tol.geometry_tol(max(bin_hz, fp.bin_hz), max(bw, fp.bw))
            if abs(fc - fp.fc) <= dfc and abs(bw - fp.bw) <= dbw:
                return True
        return False

    def in_channel(self, f_lo: float, f_hi: float, bin_hz: float, tol: Tolerances = TOLERANCES) -> bool:
        """The box lies inside the entry's channel and is not much narrower than it (a fragment of what the channel
        holds: a 1 MHz Bluetooth burst inside a 20 MHz Wi-Fi channel is not one)."""
        if not self.channel:
            return False
        c, w = self.channel
        s = tol.channel_slack_bins * bin_hz
        return f_lo >= c - 0.5 * w - s and f_hi <= c + 0.5 * w + s and (f_hi - f_lo) >= tol.channel_min_frac * w

    def class_fragment(self, f_lo: float, f_hi: float, bin_hz: float, tol: Tolerances = TOLERANCES) -> bool:
        """The box is a wide fragment of a verified shared channel (WAVEFORM_CLASS): inside the channel, at least
        wide_fragment_hz wide and narrower than fragment_max_frac of it. Such a box is compared with the waveform's
        class (class_disagreements), not with the entry's measured parameters."""
        if not tol.wide_fragment_hz or self.level < Level.VERIFIED or self.waveform_id not in WAVEFORM_CLASS or not self.channel:
            return False
        w = f_hi - f_lo
        return self.in_channel(f_lo, f_hi, bin_hz, tol) and tol.wide_fragment_hz <= w < tol.fragment_max_frac * self.channel[1]

    def in_carrier(self, f_lo: float, f_hi: float, bin_hz: float, tol: Tolerances = TOLERANCES) -> bool:
        """The box lies inside the occupied band of a verified licensed carrier (carrier_channel), any width; it may run past the edge by the slack, not begin there."""
        if not carrier_channel(self):
            return False
        c, w = self.carrier
        if f_lo >= c + 0.5 * w or f_hi <= c - 0.5 * w:      # all of it lies past the edge: a line or another emission beside the carrier (phase 19L)
            return False
        s = max(tol.channel_slack_bins * bin_hz, CARRIER_EDGE_FRAC * w)
        return f_lo >= c - 0.5 * w - s and f_hi <= c + 0.5 * w + s

    def beside_carrier(self, f_lo: float, f_hi: float) -> bool:
        """The box's centre lies past the carrier's own band (in the slack in_carrier allows, where a neighbour's band may begin)."""
        c, w = self.carrier
        return abs(0.5 * (f_lo + f_hi) - c) > 0.5 * w

    def in_footprint(self, f_lo: float, f_hi: float, bin_hz: float, params: Params | None, tol: Tolerances = TOLERANCES) -> bool:
        """Part of the same emission as one of the entry's footprints: a narrower box inside it whose edges are no
        edges (the power does not drop across them, or its occupied bandwidth runs past the box), or a wider box
        holding it when the footprint's own edges were no edges (the entry was first seen as a fragment)."""
        if tol.fragment_edge_db is None:
            return False

        def cut(p: Params | None, width: float) -> bool:
            if p is None:
                return False
            if p.edge_db is not None and p.edge_db < tol.fragment_edge_db:
                return True
            return bool(tol.fragment_obw_ratio and p.obw_hz and p.obw_hz >= tol.fragment_obw_ratio * width)

        w = f_hi - f_lo
        for fp in self.footprints:
            s = tol.channel_slack_bins * max(bin_hz, fp.bin_hz)
            if f_lo >= fp.f_lo - s and f_hi <= fp.f_hi + s and w < fp.bw and cut(params, w):
                return True
            if f_lo <= fp.f_lo + s and f_hi >= fp.f_hi - s and w > fp.bw and fp is self.footprints[0] and cut(self.params, fp.bw):
                return True
        return False

    def relation(self, f_lo: float, f_hi: float, bin_hz: float, params: Params | None = None, tol: Tolerances = TOLERANCES) -> str | None:
        """How a box relates to the entry: "footprint" (same shape), "channel" (inside the channel a stage placed the
        entry on), "fragment" (inside a footprint, edges that are no edges), or None."""
        if self.same_footprint(f_lo, f_hi, bin_hz, tol):
            return "footprint"
        if self.in_channel(f_lo, f_hi, bin_hz, tol):
            return "channel"
        if self.in_carrier(f_lo, f_hi, bin_hz, tol):
            return "carrier"
        if self.in_footprint(f_lo, f_hi, bin_hz, params, tol):
            return "fragment"
        return None

    def add_footprint(self, f_lo: float, f_hi: float, bin_hz: float, max_n: int = 16, tol: Tolerances = TOLERANCES) -> None:
        for fp in self.footprints:
            dfc, dbw = tol.geometry_tol(max(bin_hz, fp.bin_hz), max(f_hi - f_lo, fp.bw))
            if abs(0.5 * (f_lo + f_hi) - fp.fc) <= dfc and abs((f_hi - f_lo) - fp.bw) <= dbw:
                fp.n += 1
                return
        if len(self.footprints) >= max_n:
            self.footprints.remove(min(self.footprints, key=lambda x: x.n))
        self.footprints.append(Footprint(f_lo, f_hi, bin_hz))
        self.__dict__["_fpv"] = self.__dict__.get("_fpv", 0) + 1

    # ------------------------------------------------------------------ label
    @property
    def label_text(self) -> str:
        """The entry's label as written: bare when CONFIRMED, "~label" below, "signal" when nothing was found."""
        if self.level <= Level.DETECTED or self.label == "signal":
            return "signal"
        return self.label if self.level == Level.CONFIRMED else ESTIMATE_PREFIX + self.label

    # what the stages say of the entry, whatever a last best guess wrote over it: the loop decides by these, so that a guess never changes what is
    # searched, measured, folded or matched
    @property
    def stage_level(self) -> Level:
        return Level[self.was["level"].upper()] if self.was else self.level

    @property
    def stage_label(self) -> str:
        return self.was["label"] if self.was else self.label

    @property
    def stage_entry(self) -> str:
        return self.was["library_entry"] if self.was else self.library_entry

    def guess(self, label: str, entry: str, level: Level, confidence: float, how: str, evidence: str) -> None:
        """Write a last best guess (or its opposite, `signal`) over what the stages left; at most CANDIDATE."""
        if not self.was:
            self.was = {"label": self.label, "library_entry": self.library_entry, "level": self.level.name.lower(), "confidence": self.confidence,
                        "alternatives": list(self.alternatives)}
        self.label, self.library_entry, self.level, self.confidence, self.alternatives = label, entry, min(level, Level.CANDIDATE), confidence, []
        self.how, self.evidence = how, evidence

    def unguess(self) -> None:
        """Back to what the stages left."""
        if self.was:
            w = self.was
            self.label, self.library_entry, self.level = w["label"], w["library_entry"], Level[w["level"].upper()]
            self.confidence, self.alternatives = w["confidence"], list(w["alternatives"])
            self.how, self.evidence, self.was = "", "", {}

    @property
    def settled(self) -> bool:
        return self.state == "settled"

    # ------------------------------------------------------------------ serialisation
    def to_dict(self) -> dict:
        d = {k: v for k, v in asdict(self).items() if k not in ("footprints", "params")}
        d["level"] = self.level.name.lower()
        d["footprints"] = [[round(fp.f_lo, 1), round(fp.f_hi, 1), round(fp.bin_hz, 2), fp.n] for fp in self.footprints]
        d["params"] = self.params.to_dict()
        d["channel"] = list(self.channel) if self.channel else None
        d["carrier"] = list(self.carrier) if self.carrier else None
        return d

    @classmethod
    def from_dict(cls, d: dict) -> Entry:
        d = dict(d)
        fps = [Footprint(*fp) for fp in d.pop("footprints")]
        params = Params.from_dict(d.pop("params"))
        lvl = Level[str(d.pop("level")).upper()]
        ch = d.pop("channel", None)
        car = d.pop("carrier", None)
        e = cls(eid=d.pop("eid"), footprints=fps, params=params, level=lvl, channel=tuple(ch) if ch else None,
                carrier=tuple(car) if car else None,
                **{k: v for k, v in d.items() if k in cls.__dataclass_fields__})
        return e


def keep_identity(fields: dict | None) -> dict:
    """The network / station identities of a demodulator's fields (IDENTITY_FIELDS only; short values only)."""
    out = {}
    for k in IDENTITY_FIELDS:
        v = (fields or {}).get(k)
        if v is None or v == "" or v == []:
            continue
        if isinstance(v, (list, tuple)):
            v = [x if isinstance(x, (int, float, str)) else
                 ({kk: vv for kk, vv in x.items() if isinstance(vv, (int, float, str, bool))} if isinstance(x, dict) else str(x))
                 for x in list(v)[:8]]
        elif not isinstance(v, (int, float, str, bool)):
            v = str(v)[:80]
        out[k] = v
    return out


# =========================================================================================== the gate's index
class FootprintIndex:
    """The footprints of every entry as sorted arrays (phase 9L): `match(boxes)` answers Ledger.geometry_match's question
    (Entry.same_footprint, whatever the state) for a whole frame of boxes in one array comparison, instead of asking every
    entry for every detection. Built from the ledger as it is; Ledger.footprint_index() rebuilds it when an entry or a
    footprint was added or removed."""

    def __init__(self, entries: list[Entry], tol: Tolerances):
        self.tol, self.entries = tol, entries
        rows = [(0.5 * (fp.f_lo + fp.f_hi), fp.f_hi - fp.f_lo, fp.bin_hz, i) for i, e in enumerate(entries) for fp in e.footprints]
        rows.sort(key=lambda r: r[0])
        a = np.array(rows, dtype=np.float64).reshape(-1, 4)
        self.fc, self.bw, self.bin, self.owner = a[:, 0], a[:, 1], a[:, 2], a[:, 3].astype(np.int64)

    def match(self, f_lo, f_hi, bin_hz) -> list[list[Entry]]:
        """Per box, the entries one of whose footprints is that box (ledger order)."""
        f_lo, f_hi, bin_hz = (np.atleast_1d(np.asarray(v, dtype=np.float64)) for v in (f_lo, f_hi, bin_hz))
        out: list[list[Entry]] = [[] for _ in f_lo]
        if not len(self.fc) or not len(f_lo):
            return out
        t = self.tol
        fc, bw = 0.5 * (f_lo + f_hi), f_hi - f_lo
        b = np.maximum(bin_hz[:, None], self.bin[None, :])
        w = np.maximum(bw[:, None], self.bw[None, :])
        ok = (np.abs(fc[:, None] - self.fc[None, :]) <= np.maximum(t.fc_bins * b, t.fc_frac * w)) \
            & (np.abs(bw[:, None] - self.bw[None, :]) <= np.maximum(t.bw_bins * b, t.bw_frac * w))
        i, j = np.nonzero(ok)
        seen: list[set] = [set() for _ in out]
        for k, o in zip(i.tolist(), self.owner[j].tolist()):
            seen[k].add(o)
        for k, s in enumerate(seen):
            if s:                                        # as Ledger.overlap: the entry's span meets the box
                out[k] = [e for e in (self.entries[o] for o in sorted(s)) if e.span()[0] < f_hi[k] and e.span()[1] > f_lo[k]]
        return out


# =========================================================================================== the ledger
class Ledger:
    """Entries keyed by absolute RF; stacks per spot; the geometry and novelty tests; ageing; save / load."""

    def __init__(self, tol: Tolerances | None = None, stale_after_s: float = 60.0, expire_after_s: float | None = None):
        self.entries: dict[str, Entry] = {}
        self.tol = tol or TOLERANCES
        self.stale_after_s = float(stale_after_s)
        self.expire_after_s = expire_after_s
        self._next = 0
        self._index: tuple | None = None
        self.merged: dict[tuple, dict] = {}         # box edges -> the emitters that explained a box (LiveEmitters): {entries, label,
                                                    # level, n}: a merged box, or a piece no entry has as a footprint

    # ------------------------------------------------------------------ bookkeeping
    def new_id(self) -> str:
        self._next += 1
        return f"E{self._next:06d}"

    def add(self, e: Entry) -> Entry:
        self.entries[e.eid] = e
        return e

    def remove(self, eid: str) -> Entry | None:
        return self.entries.pop(eid, None)

    def note_merged(self, f_lo: float, f_hi: float, eids: list, label: str, level: str) -> None:
        """A box explained by emitters rather than by a footprint (the newest MERGED_MAX box shapes are kept)."""
        k = (round(f_lo), round(f_hi))
        m = self.merged.pop(k, None) or {"n": 0}
        self.merged[k] = {"entries": list(eids), "label": label, "level": level, "n": m["n"] + 1}
        while len(self.merged) > self.MERGED_MAX:
            self.merged.pop(next(iter(self.merged)))

    MERGED_MAX = 2000

    def __len__(self) -> int:
        return len(self.entries)

    def __iter__(self):
        return iter(sorted(self.entries.values(), key=lambda e: (e.fc, e.eid)))

    # ------------------------------------------------------------------ queries
    def overlap(self, f_lo: float, f_hi: float, states: tuple = STATES) -> list[Entry]:
        """Entries whose span overlaps [f_lo, f_hi] (any of the given states)."""
        out = []
        for e in self.entries.values():
            if e.state in states:
                lo, hi = e.span()
                if lo < f_hi and hi > f_lo:
                    out.append(e)
        return out

    def stack(self, f_hz: float, states: tuple = STATES) -> list[Entry]:
        """What the ledger holds at one frequency: every entry whose span contains it, best level first."""
        return sorted((e for e in self.entries.values() if e.state in states and e.f_lo <= f_hz <= e.f_hi),
                      key=lambda e: (-int(e.stage_level), -int(e.level), -e.detections, e.eid))

    def geometry_match(self, f_lo: float, f_hi: float, bin_hz: float, states: tuple = ("settled", "parked")) -> list[Entry]:
        """Entries (of the given states) one of whose footprints is this box: the gate without measurement. Best
        level first, then the most often seen."""
        hits = [e for e in self.overlap(f_lo, f_hi, states) if e.same_footprint(f_lo, f_hi, bin_hz, self.tol)]
        return sorted(hits, key=lambda e: (-int(e.stage_level), -e.detections, e.eid))

    def carrier_match(self, f_lo: float, f_hi: float, bin_hz: float, states: tuple = ("settled", "pending")) -> list[Entry]:
        """Verified licensed carriers (carrier_channel; settled, or verified and waiting to confirm) whose occupied band
        holds this box: the gate explains a fragment of a carrier without measuring it. A carrier whose own band holds it comes before one that
        only reaches it with the slack (phase 17A: else a verified carrier's edge took the level of a confirmed neighbour); then the best level, then
        the most often seen."""
        hits = [e for e in self.entries.values() if e.carrier and e.state in states and e.in_carrier(f_lo, f_hi, bin_hz, self.tol)]
        return sorted(hits, key=lambda e: (e.beside_carrier(f_lo, f_hi), -int(e.level), -e.detections, e.eid))

    def novelty(self, f_lo: float, f_hi: float, bin_hz: float, params: Params, states: tuple = STATES,
                exclude: tuple = ()) -> Entry | None:
        """The entry that explains a measured detection, or None (the detection is new): same footprint or inside the
        entry's channel, and no contradicting descriptor field. Among several, the best level, then the one with
        the most detections."""
        best = None
        for e in self.overlap(f_lo, f_hi, states):
            if e.eid in exclude:
                continue
            rel = e.relation(f_lo, f_hi, bin_hz, params, self.tol)
            if rel is None:
                continue
            # inside a licensed carrier's band a box is the carrier, whatever one narrow piece of it measures (an OFDM
            # fragment of 100 kHz measures as cw or fsk); a wide piece of a shared channel is compared with the
            # waveform's class; everywhere else a contradicting field keeps it apart
            if rel == "channel" and e.class_fragment(f_lo, f_hi, bin_hz, self.tol):
                if class_disagreements(params, e.waveform_id, f_hi - f_lo, self.tol):
                    continue
            elif rel != "carrier" and compare_params(params, e.params, self.tol, fragment=rel != "footprint"):
                continue
            if best is None or (int(e.stage_level), e.detections) > (int(best.stage_level), best.detections):
                best = e
        return best

    def footprint_index(self) -> FootprintIndex:
        """The index over the entries' footprints, rebuilt when an entry came or went or a footprint changed."""
        es = list(self.entries.values())
        key = (len(es), self._next, es[0].eid if es else "", sum([e.__dict__.get("_fpv", 0) + len(e.footprints) for e in es]))
        if self._index is None or self._index[0] != key or self._index[1].entries != es:
            self._index = (key, FootprintIndex(es, self.tol))
        return self._index[1]

    def same_channel(self, waveform_id: str, centre_hz: float, exclude: str = "") -> Entry | None:
        """An entry that already verified this waveform on this channel (merge-on-verify), the best level first."""
        hits = [e for e in self.entries.values() if e.eid != exclude and e.waveform_id == waveform_id and e.channel
                and e.level >= Level.VERIFIED and abs(e.channel[0] - centre_hz) <= max(1.0, 0.02 * e.channel[1])]
        return max(hits, key=lambda e: (int(e.level), e.detections), default=None)

    # ------------------------------------------------------------------ ageing
    def touch(self, e: Entry, now: float, new_frame: bool = True) -> bool:
        """Count one detection of an entry at `now`. Returns True when the entry was stale (not seen for
        stale_after_s): the caller re-checks it cheaply."""
        was_stale = e.state == "settled" and e.detections > 0 and now - e.last_seen > self.stale_after_s
        if was_stale:
            e.stale = True
        e.detections += 1
        e.frames += 1 if new_frame else 0
        e.last_seen = max(e.last_seen, now)
        return was_stale

    def expire(self, now: float) -> list[str]:
        """Remove entries not seen for expire_after_s (off when None). Returns the removed ids."""
        if self.expire_after_s is None:
            return []
        gone = [k for k, e in self.entries.items() if e.state != "pending" and now - e.last_seen > self.expire_after_s]
        for k in gone:
            del self.entries[k]
        return gone

    # ------------------------------------------------------------------ save / load
    def to_json(self) -> dict:
        return {"version": LEDGER_VERSION, "next": self._next, "tolerances": asdict(self.tol),
                "stale_after_s": self.stale_after_s, "expire_after_s": self.expire_after_s,
                "entries": [e.to_dict() for e in self], "merged": [[*k, m["entries"], m["label"], m["level"], m["n"]] for k, m in self.merged.items()]}

    def save(self, path) -> Path:
        path = Path(path)
        path.write_text(json.dumps(self.to_json(), indent=1, default=_json_default) + "\n")
        return path

    @classmethod
    def from_json(cls, d: dict) -> Ledger:
        tol = Tolerances(**{k: (tuple(tuple(g) for g in v) if k == "class_groups" else v) for k, v in d.get("tolerances", {}).items()
                            if k in Tolerances.__dataclass_fields__})
        led = cls(tol, d.get("stale_after_s", 60.0), d.get("expire_after_s"))
        for x in d.get("entries", []):
            led.add(Entry.from_dict(x))
        led.merged = {(lo, hi): {"entries": list(es), "label": lab, "level": lv, "n": n} for lo, hi, es, lab, lv, n in d.get("merged", [])}
        led._next = max([int(d.get("next", 0))] + [int(e.eid[1:]) for e in led.entries.values() if e.eid[1:].isdigit()])
        return led

    def resume(self) -> int:
        """Make a saved ledger one a new loop can go on from. An entry that was still being worked lost its samples and measurements with the process:
        one not verified yet is dropped (it comes back with its next detection), a verified one waits for a longer search as before. Returns how many
        were dropped."""
        gone = [e.eid for e in self.entries.values() if e.state == "pending" and e.level < Level.VERIFIED]
        for i in gone:
            self.remove(i)
        for e in self.entries.values():
            if e.state == "pending":
                e.stage = "swept"
        return len(gone)

    @classmethod
    def load(cls, path) -> Ledger:
        return cls.from_json(json.loads(Path(path).read_text()))

    # ------------------------------------------------------------------ the table "what is at each frequency"
    def channels(self, states: tuple = ("settled", "parked", "pending")) -> list[list[Entry]]:
        """Entries grouped into spots: overlapping spans chain into one group, sorted by frequency."""
        es = sorted((e for e in self.entries.values() if e.state in states), key=lambda e: (e.f_lo, e.f_hi))
        groups: list[list[Entry]] = []
        hi = -math.inf
        for e in es:
            if groups and e.f_lo < hi:
                groups[-1].append(e)
                hi = max(hi, e.f_hi)
            else:
                groups.append([e])
                hi = e.f_hi
        return groups

    def table_rows(self, states: tuple = ("settled", "parked", "pending")) -> list[dict]:
        rows = []
        for gi, g in enumerate(self.channels(states)):
            lo, hi = min(e.f_lo for e in g), max(e.f_hi for e in g)
            for e in sorted(g, key=lambda x: (-int(x.level), x.fc)):
                rows.append({"spot": gi, "spot_lo_mhz": round(lo / 1e6, 6), "spot_hi_mhz": round(hi / 1e6, 6), "stack": len(g),
                             "entry": e.eid, "fc_mhz": round(e.fc / 1e6, 6), "bw_khz": round((e.channel[1] if e.channel else e.params.bw_hz) / 1e3, 2),
                             "label": e.label_text, "level": e.level.name.lower(), "confidence": round(e.confidence, 3),
                             "state": e.state + (" (stale)" if e.stale else "") + (f" ({e.stage})" if e.state == "pending" and e.stage != "measured" else ""), "library_entry": e.library_entry, "waveform": e.waveform_id,
                             "alternatives": ALTERNATIVES_SEP.join(e.alternatives), "identity": json.dumps(e.identity, default=str) if e.identity else "",
                             "payload": e.payload if e.level >= Level.VERIFIED else "", "detections": e.detections, "attempts": len(e.attempts),
                             "work_s": round(e.stage1_s + e.stage23_s, 2), "first_seen_s": round(e.first_seen, 3), "last_seen_s": round(e.last_seen, 3),
                             "parent": e.parent, "children": json.dumps(e.children, default=str) if e.children else "", "kind": e.kind,
                             "absent": ";".join(f"{w}x{a.get('n', 1)}" for w, a in sorted(e.absent.items())),
                             "admits": "|".join(e.sighting.get("admits") or []) if e.level < Level.CANDIDATE else "",
                             "note": e.note[:200], "how": e.how, "evidence": e.evidence[:300]})
        return rows

    def to_csv(self, path, states: tuple = ("settled", "parked", "pending")) -> Path:
        rows = self.table_rows(states)
        path = Path(path)
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["spot"])
            w.writeheader()
            w.writerows(rows)
        return path

    def to_markdown(self, path=None, states: tuple = ("settled", "parked", "pending")) -> str:
        cols = ["spot_lo_mhz", "spot_hi_mhz", "stack", "entry", "fc_mhz", "bw_khz", "label", "level", "state", "identity", "detections", "attempts", "work_s",
                "parent", "absent", "admits"]
        rows = self.table_rows(states)
        lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
        prev = None
        for r in rows:
            spot = r["spot"]
            vals = [("" if (spot == prev and c in ("spot_lo_mhz", "spot_hi_mhz", "stack")) else str(r[c])).replace("|", "\\|") for c in cols]
            lines.append("| " + " | ".join(vals) + " |")
            prev = spot
        text = "\n".join(lines) + "\n"
        if path is not None:
            Path(path).write_text(text)
        return text


def _json_default(o):
    try:
        import numpy as np
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
    except ImportError:  # pragma: no cover
        pass
    return str(o)
