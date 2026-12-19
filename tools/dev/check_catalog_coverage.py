#!/usr/bin/env python3
"""Cross-check the research catalog in docs/catalog/ and write three reports next to it.

    python tools/dev/check_catalog_coverage.py           # write docs/catalog/COVERAGE.md, CORRECTIONS_TO_LIBRARY.md
                                                         # and UNVERIFIED.md
    python tools/dev/check_catalog_coverage.py --check   # compute and print the summary, write nothing

COVERAGE.md
  (a) duplicates: the same waveform described under two ids (or the same id in two files), found by name and band
      similarity, with the record the map uses (docs/catalog/priorities.yaml `duplicates`);
  (b) holes: emitters named in the site profiles (08), in the band rows of the allocation backbone (00), in the
      non-terrestrial and unintentional lists, that match no waveform record, ranked by how likely a sensor meets them;
  (c) waveform records that no site profile lists;
  (d) band segments with emitters but no waveform record overlapping them;
  (e) constants on which two files disagree (duplicates and records that share a physical layer).
  Matching is fuzzy (weighted name tokens plus band overlap); its limits are stated in the report.
CORRECTIONS_TO_LIBRARY.md
  every `corrections_to_existing` entry of every family file, plus corrections stated only in record notes or gaps,
  grouped by library entry, the ones that make the present library reject real signals first. Nothing is applied.
UNVERIFIED.md
  per family, the facts the researchers could not confirm from an opened source (`unverified`, `gaps`, stub
  records), ordered by how much is built on them.
"""
from __future__ import annotations

import argparse
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_catalog_tables as B  # noqa: E402  (same folder: shared loaders and text helpers)

ROOT = B.ROOT
CATALOG = B.CATALOG
LIBRARY = ROOT / "lut_library_usa.yaml"
OUT_COVERAGE = CATALOG / "COVERAGE.md"
OUT_CORR = CATALOG / "CORRECTIONS_TO_LIBRARY.md"
OUT_UNV = CATALOG / "UNVERIFIED.md"

md, cell, clip, norm, as_list, empty, code = B.md, B.cell, B.clip, B.norm, B.as_list, B.empty, B.code

# ============================================================================================== fuzzy names
ALIASES = [(r"wi-?fi", "wifi"), (r"802\.11", " 80211 "), (r"802\.15\.4", " 802154 "), (r"802\.16", " 80216 "),
           (r"ads-b", "adsb"), (r"\bmode[ -]s\b", "modes"), (r"mode a/c|mode a and mode c|mode a/c", "modeac"),
           (r"1090 ?es", "adsb 1090"), (r"bluetooth low energy|bluetooth le\b|\bble\b", "ble"),
           (r"br/edr|bluetooth classic", "bredr"), (r"lte-m\b", "ltem"), (r"nb-iot", "nbiot"), (r"\b5g nr\b", "nr"),
           (r"c-v2x", "cv2x"), (r"z-wave", "zwave"), (r"wi-sun", "wisun"), (r"d-star", "dstar"), (r"e-?zpass", "ezpass"),
           (r"sirius ?xm", "siriusxm"), (r"\bsdars\b", "siriusxm sdars"), (r"hd radio", "hdradio"),
           (r"atsc ?3\.0|nextgen tv", "atsc3"), (r"atsc ?1\.0", "atsc"), (r"cospas-?sarsat", "cospassarsat"),
           (r"dect ?6\.0", "dect"), (r"lorawan", "lora"), (r"vdl ?mode ?2|vdl2", "vdl2"), (r"noaa weather radio", "nwr"),
           (r"weather radio", "nwr"), (r"radiosondes?", "radiosonde"), (r"\bgps\b", "gps gnss"), (r"\bgnss\b", "gnss"),
           (r"a/c", "ac"), (r"p-?25", "p25"), (r"tv white space", "tvws"), (r"glide ?slope|glide ?path", "glideslope"),
           (r"wsr-88d", "nexrad"), (r"ham radio|amateur radio", "amateur"), (r"walkie-talkie", "frs"),
           (r"x-?band", "xband"), (r"s-band", "sband"), (r"l-band", "lband"), (r"c-band", "cband"), (r"uhf", "uhf"),
           (r"e-?zpass|toll tag|toll transponder", "toll ezpass"), (r"key ?fob", "keyfob"), (r"tire|tyre", "tire"),
           (r"micro-?wave oven", "microwave oven"), (r"anti-?theft", "eas antitheft"), (r"power-?line", "powerline"),
           (r"in-?ear", "iem"), (r"drone id|droneid", "droneid"), (r"remote id", "remoteid"), (r"dmr\b", "dmr")]
STOP = set("""the and of a an in on at to for from with by or as is are its their mhz ghz khz hz band bands signal signals
system systems us usa etc eg e g via plus only also some other all any both typically mostly near use used using data
radio radios device devices transmitter transmitters station stations service services network networks traffic
channel channels type types including incl new old common various many most more per each one two three four five
six seven eight nine ten s it this that these those than then into over under up down out off not no
frequency frequencies emission emissions link links class based like see also user users site sites""".split())
KEEP_S = {"ais", "gps", "dme", "uas", "las", "ils", "pass", "class", "gnss", "ss", "bus", "status", "ras", "atlas", "lens",
          "glass", "plus", "has", "was", "nas", "dss", "das", "mss", "fss", "bss", "bas", "sas", "ics", "cbrs", "wmts", "eas",
          "aws", "ims", "fms", "nms", "tvs", "pcs", "gmrs", "frs", "murs", "rcrs", "atcs", "dgps", "wars", "ras"}


def tokens(text: str) -> set[str]:
    s = " " + norm(text).lower() + " "
    for a, b in ALIASES:
        s = re.sub(a, f" {b} ", s)
    out = set()
    for t in re.split(r"[^a-z0-9]+", s):
        if not t or t in STOP or (len(t) < 2 and not t.isdigit()):
            continue
        if len(t) > 4 and t.endswith("s") and t not in KEEP_S and not t.endswith("ss"):
            t = t[:-1]
        if t.isdigit() or re.fullmatch(r"[bn]\d{1,3}[a-z]?", t):
            continue                                    # frequencies and band numbers: the band overlap covers them
        out.add(t)
    return out


def core(text: str) -> str:
    """The head of an emitter name, before its first parenthesis or colon."""
    return re.split(r"\s\(|:\s|;\s", norm(text), maxsplit=1)[0]


def segments(text: str) -> list[str]:
    """The head, plus the first few clauses of a prose emitter description."""
    segs = [core(text)] + [s for s in re.split(r"[(:;,)]|\s-\s|\s/\s", norm(text)) if s.strip()][:6]
    return [s for s in segs if tokens(s)]


class Matcher:
    """Weighted token overlap between short emitter names and waveform records, gated by band overlap."""

    def __init__(self, recs: list[dict]):
        self.recs = recs
        self.docs = [tokens(f"{r.get('name', '')} {str(r['id']).replace('_', ' ')}") for r in recs]
        df = Counter(t for d in self.docs for t in d)
        n = len(recs)
        self.idf = {t: math.log((n + 1) / (c + 0.5)) + 1 for t, c in df.items()}
        self.unknown_idf = math.log(n + 1) + 1
        self.ranges = [B.merge_ranges(B.us_ranges(r.get("bands_mhz"))[0]) for r in recs]

    def w(self, t: str) -> float:
        return self.idf.get(t, self.unknown_idf)

    @staticmethod
    def overlap(a: list[tuple[float, float]], b: list[tuple[float, float]]) -> bool:
        for lo, hi in a:
            for lo2, hi2 in b:
                tol = 0.002 * max(1.0, (lo + hi) / 2)
                if lo <= hi2 + tol and lo2 <= hi + tol:
                    return True
        return False

    def score(self, et: set[str], i: int, mode: str = "contain") -> float:
        rt = self.docs[i]
        shared = sum(self.w(t) for t in et & rt)
        if not shared:
            return 0.0
        se = sum(self.w(t) for t in et)
        sr = sum(self.w(t) for t in rt)
        return shared / (se if mode == "contain" else min(se, sr))

    def best(self, text: str, bands, family: str | None = None, mode: str = "contain", top: int = 3):
        et = tokens(text)
        segs = [tokens(s) for s in (segments(text) if mode == "prose" else [core(text)])]
        eb = B.merge_ranges(B.us_ranges({"us": bands})[0]) if bands is not None else []
        out = []
        for i, r in enumerate(self.recs):
            s = max([self.score(et, i)] + [self.score(sg, i) * (0.9 if mode == "prose" else 1.0) for sg in segs if sg])
            if s <= 0:
                continue
            ov = self.overlap(eb, self.ranges[i]) if eb else False
            if family and r["_fam"] == family:
                s += 0.05
            out.append((s + (0.15 if ov else 0.0), s, ov, r))
        out.sort(key=lambda x: -x[0])
        return out[:top]


MATCH_WITH_BAND = 0.35     # containment score needed when the bands overlap
MATCH_NO_BAND = 0.65       # ... and when they do not (band disagreement is then reported)
MATCH_PROSE = 0.30         # band-row emitters (prose): best clause, x 0.9, against records overlapping the row


def is_match(s: float, ov: bool) -> bool:
    return (ov and s >= MATCH_WITH_BAND) or s >= MATCH_NO_BAND


# ============================================================================================== curated knowledge
# Candidate duplicate pairs reviewed and judged to be different waveforms (so they are not folded in the map).
DISTINCT = {
    frozenset({"02/hf_ssb_voice_aero_marine", "03/hf_ssb_voice"}): "same J3E modulation, different services, bands and sites",
    frozenset({"02/gnss_jammer", "08/illegal_swept_jammer"}): "08 covers cellular and GNSS jammers 700-2700 MHz; 02 is GNSS-only",
    frozenset({"02/gnss_jammer", "02/counter_uas_and_jammers"}): "different targets and bands",
    frozenset({"02/counter_uas_and_jammers", "08/illegal_swept_jammer"}): "counter-UAS (433 / 915 / 2.4 / 5.8 GHz) vs consumer jammers",
    frozenset({"02/air_to_ground_broadband", "04/cdma2000_1x_evdo_legacy"}): "same Gogo ATG network, different receivers (LTE / 5G vs EV-DO)",
    frozenset({"03/wildlife_telemetry", "08/motus_wildlife_tags"}): "Motus coded tags are one specific system inside the broad class",
    frozenset({"05/baby_monitor_analog_av_sender", "06/analog_fm_audio_900"}): "overlapping consumer analog senders; kept apart (video vs audio)",
    frozenset({"03/p25_phase1_c4fm", "03/federal_lmr_p25"}): "same receiver; separate record for the federal bands and sites",
    frozenset({"01/sirius_xm", "01/sirius_xm_terrestrial"}): "satellite single-carrier vs terrestrial COFDM: different receivers",
    frozenset({"02/uat_978_adsb", "02/uat_978_ground_uplink"}): "same channel, different burst formats and FEC",
    frozenset({"03/ft4", "03/ft8"}): "different modes (4-GFSK 20.8 Bd, 7.5 s slots vs 8-GFSK 6.25 Bd, 15 s slots)",
    frozenset({"06/consumer_915_sensors_misc", "06/govee_subg_fsk_912"}): "catch-all record vs one vendor's own record",
    frozenset({"06/garage_secplus_v1", "06/garage_secplus_v2"}): "different protocols (Security+ 1.0 ternary OOK vs 2.0)",
    frozenset({"02/d2c_cellular_from_satellite", "04/ast_spacemobile_d2c"}): "02's umbrella record is folded into 04/starlink_d2c_lte; AST keeps its own record",
}
# Records that share a physical layer: constants they both state are compared in section (e).
SAME_PHY = [("05/dect_6_0", "01/dect_band_pro_audio"), ("05/dect_6_0", "05/upcs_1g9_pro_audio_intercom"),
            ("03/p25_phase1_c4fm", "03/federal_lmr_p25"), ("05/bluetooth_le", "05/ble_beacons_trackers"),
            ("05/bluetooth_le", "05/ble_esl_pawr"), ("05/bluetooth_le", "05/remote_id_astm_f3411"),
            ("05/bluetooth_le", "05/ble_le_audio_auracast"), ("04/lte_dl", "04/starlink_d2c_lte"),
            ("04/lte_dl", "04/cbrs_3550"), ("04/lte_dl", "04/laa_5g"), ("04/lte_dl", "04/ast_spacemobile_d2c"),
            ("05/ieee802154_oqpsk_2g4", "05/ieee802154_tsch_wirelesshart_isa100"),
            ("02/dme", "02/tacan"), ("05/wifi_ofdm_80211ag", "05/drone_wifi_link"),
            ("05/wifi_80211b_dsss", "05/dji_wifi_droneid_legacy"),
            ("03/ysf_c4fm", "03/p25_phase1_c4fm"), ("02/radiosonde_rs41", "02/dropsonde_rd41")]

# Corrections stated only in a record's notes (or a file's gaps): (file/id, library entry, field, effect tier).
NOTE_CORRECTIONS = {
    "03/nxdn": ("lmr_vhf_high / lmr_uhf_450 / lmr_800_trunked (variant nxdn)", "descriptor mod_index", 1),
    "03/cb_radio_27mhz": ("cb_radio_27mhz", "descriptor modulation (add fm)", 1),
    "03/p25_phase1_lsm": ("lmr_800_trunked / public_safety_700 (variant p25)", "manifest variant modulation (fsk vs psk)", 1),
    "08/microwave_oven": ("microwave_oven", "descriptor.timing.period_s (120 Hz option)", 2),
    "03/frs_gmrs": ("frs_gmrs", "source text (GMRS bandwidth)", 4),
    "03/wmts_608": ("wmts_608", "source (rule citation)", 4),
    "03/paging_pocsag": ("paging_929", "source (ITU-R M.584 annex)", 4),
}
NOTE_PAT = re.compile(r"(?i)(correction for the existing library|existing library correction|correction to the existing|"
                      r"correction candidate|existing library text says|existing library entry cites|existing library descriptor)")

# Effect of each corrections_to_existing entry on the present library, by (id, field). 1 = rejects real signals,
# 2 = mislabels or merges (accepts what is not there, or one label for two receivers), 3 = coverage to add (a missing
# entry, variant or verification constant), 4 = text, citation, synthesis or note only. Unlisted entries fall back
# to the keyword rule in effect_tier().
TIER = {
    ("wireless_mic_uhf", "freq_ranges_hz"): 1, ("wireless_mic_uhf", "deviation_hz.peak_max"): 1,
    ("sirius_xm", "channel_centers_hz (manifest)"): 1, ("sirius_xm", "synth.symbol_rate_hz"): 1,
    ("atsc3_tv", "descriptor.ofdm.cp_s"): 1, ("atsc3_tv", "timing.period_s (frame length)"): 1,
    ("atsc_tv_uhf", "source (RRC roll-off 0.0575)"): 4, ("wwv_time_signal", "freq_ranges_hz (manifest) / source"): 1,
    ("shortwave_broadcast_hf", "freq_ranges_hz"): 1, ("fm_broadcast", "source"): 4,
    ("am_broadcast", "source (HD AM sidebands)"): 4, ("ssr_interrogation_1030", "source text"): 4,
    ("ssr_interrogation_1030", "descriptor.timing.pulse_s"): 1,
    ("ssr_adsb_1090", "manifest channel_tolerance_hz / library source 'SSR replies at 1090 +-1 MHz'"): 1,
    ("ssr_adsb_1090", "source text"): 4, ("dme_tacan", "manifest freq_ranges_hz"): 1, ("dme_tacan", "synth.pairs_per_s"): 4,
    ("dme_tacan", "manifest raster / coverage note"): 2, ("uat_978", "synth.burst_bits / source text"): 4,
    ("vor_ils_nav", "band_exclusive (manifest)"): 2, ("vor_ils_nav", "coverage of the ILS system"): 3,
    ("air_band_voice", "modulation note (manifest)"): 1, ("vdl2_136975", "bandwidth_hz.nominal"): 2,
    ("vdl2_136975", "burst_s.max"): 1, ("acars_vhf", "source / emission"): 4, ("ais", "source"): 4,
    ("ais", "descriptor.timing.burst_s.min"): 1, ("ais", "freq_ranges_hz / channel_centers_hz (manifest)"): 1,
    ("ais", "source (one message = 256 bits = 26.67 ms)"): 4,
    ("l_band_radar", "descriptor.timing.pulse_s.max (and manifest burst_s.max 200e-6)"): 1,
    ("l_band_radar", "descriptor.timing.pri_s"): 1, ("l_band_radar", "descriptor.timing.period_s"): 1,
    ("l_band_radar", "descriptor.timing.duty.max"): 1, ("l_band_radar", "source text"): 4,
    ("l_band_radar", "manifest freq_ranges_hz (US)"): 2, ("s_band_radar", "descriptor.timing.pulse_s.max"): 1,
    ("s_band_radar", "source text (ASR-11 long pulse)"): 4, ("s_band_radar", "descriptor.timing.duty.max"): 1,
    ("tdwr_5600", "descriptor.timing.pri_s"): 1, ("tdwr_5600", "source text pulse width"): 4, ("tdwr_5600", "synth.scan_s"): 4,
    ("gps_l1", "source (received level)"): 4, ("gps_l1", "source (scope)"): 3, ("gps_l1", "manifest bandwidth_hz.max"): 1,
    ("iridium (manifest)", "raster.offset_hz"): 1, ("iridium (manifest)", "burst_s"): 1, ("iridium (library)", "source text"): 4,
    ("inmarsat_l_band", "descriptor.symbol_rate_hz"): 1, ("inmarsat_l_band", "bandwidth_hz"): 2, ("inmarsat_l_band", "source text"): 4,
    ("vhf_satellite_137 (variant orbcomm)", "synth.burst_s"): 4,
    ("vhf_satellite_137", "variants[apt] and source / name (NOAA APT 137.1 / 137.62 / 137.9125 MHz)"): 2,
    ("vhf_satellite_137", "variants[lrpt].descriptor.symbol_rate_hz"): 1, ("vhf_satellite_137", "bandwidth_hz / LRPT occupied width"): 1,
    ("radiosonde_403", "name / source / descriptor"): 1, ("radiosonde_403", "freq_ranges_hz lower edge"): 2,
    ("radio_altimeter_4200", "source"): 4, ("radio_altimeter_4200", "descriptor.timing.period_s"): 1,
    ("radio_altimeter_4200", "bandwidth_hz.min"): 1, ("radio_altimeter_4200", "descriptor.envelope"): 1,
    ("amateur_70cm", "source"): 4, ("amateur_2m", "decode"): 3, ("amateur_70cm", "decode"): 3,
    ("shortwave_broadcast_hf", "freq_ranges_hz / band_exclusive"): 2,
    ("amateur_2m", "name / bandwidth_hz / descriptor.envelope / variants"): 1, ("amateur_70cm", "bandwidth_hz / variants"): 1,
    ("cell_700_dl", "common_ota_waveforms_manifest_usa.yaml freq_ranges_hz"): 1,
    ("cell_cband_tdd", "source / descriptor.timing.period_s"): 1, ("cell_cband_tdd", "source (rule citation)"): 4,
    ("cell_2500_tdd", "source / descriptor.timing.period_s"): 1, ("cbrs_3550", "source (deployment patterns)"): 1,
    ("cell_aws_ul", "freq_ranges_hz"): 1, ("cell_aws_dl", "freq_ranges_hz (coverage gap)"): 1, ("cell_1900_dl", "notes"): 4,
    ("laa_5g", "prevalence"): 2, ("wifi_5g", "common_ota_waveforms_manifest_usa.yaml freq_ranges_hz / channel_centers_hz"): 1,
    ("cell_850_dl", "notes (manifest/library)"): 2, ("bluetooth_le", "descriptor.deviation_hz"): 1, ("bluetooth_le", "variants / hop"): 1,
    ("dect_6_0", "descriptor.deviation_hz"): 1, ("dect_6_0", "source (US carriers)"): 3, ("wifi_5g", "source (channel formula)"): 4,
    ("wifi_6e", "source (6 GHz rules)"): 4, ("wifi_6e", "ofdm descriptor"): 1, ("drone_link_ofdm", "descriptor.ofdm"): 3,
    ("drone_link_ofdm", "bandwidth_hz"): 1, ("analog_video_fpv", "source (regulation)"): 4,
    ("ism_2g4_proprietary_gfsk", "name / scope"): 2, ("ism_2g4_proprietary_gfsk", "bandwidth_hz.nominal"): 2,
    ("microwave_oven", "freq_ranges / source"): 4, ("ism_433", "source"): 4, ("ism_remotes_300_400", "source"): 2,
    ("ism_900_generic", "source (Wi-SUN)"): 2, ("ism_900_generic", "variants.rfid_reader / source (EPC Gen2)"): 2,
    ("zwave_908", "descriptor.symbol_rate_hz (R1)"): 1, ("ism_900_generic", "variants"): 3,
    ("lora_us915", "library descriptor.chirp / timing.burst_s (lut_library_usa.yaml)"): 1,
    ("regulatory_notes.part15_249 (this file, 06_subghz_ism_devices.yaml)", "list of 15.249 users"): 4,
}
TIER_SHORT = {1: "rejects", 2: "mislabels", 3: "adds", 4: "text"}
TIER_NAMES = {1: "Rejects real signals", 2: "Mislabels or merges", 3: "Coverage to add", 4: "Text, citation, synthesis or note only"}
TIER_TEXT = {1: "the library's descriptor, range or manifest excludes emissions that are on the air, so stage 1 never "
                "proposes the right label for them",
             2: "the library accepts something that is not there, or gives one label to emissions that need two "
                "receivers (or the opposite), so stage 1 proposes a wrong or ambiguous candidate",
             3: "an entry, variant, decoder or verification constant the library lacks",
             4: "the source text, a citation, a synthesis recipe or a note is wrong or incomplete; matching is unaffected"}


def effect_tier(cid: str, field: str) -> int:
    t = TIER.get((cid, field))
    if t:
        return t
    f = field.lower()
    if re.search(r"^(source|notes?|comment)|citation|synth", f):
        return 4
    if re.search(r"variant|coverage|decode|add", f):
        return 3
    if re.search(r"exclusive|prevalence|scope|name", f):
        return 2
    return 1


def library_ids() -> dict:
    try:
        y = yaml.safe_load(LIBRARY.read_text())
        return {e.get("id"): e for e in as_list((y or {}).get("entries")) if isinstance(e, dict)}
    except (OSError, yaml.YAMLError):
        return {}


def lib_key(cid: str) -> str:
    """'iridium (manifest)' -> 'iridium'; 'vhf_satellite_137 (variant orbcomm)' -> 'vhf_satellite_137'."""
    return re.split(r"\s*\(|\s+", cid.strip(), maxsplit=1)[0]


# ============================================================================================== helpers
def rx_weight(x) -> float:
    return {"strong": 1.0, "moderate": 0.8, "weak": 0.5, "below_noise": 0.3}.get(norm(x).lower(), 0.6)


LIKELY_W = {"always": 4, "usually": 3, "sometimes": 2, "rarely": 1}
ACTIVITY_W = {"continuous": 4, "bursty": 3, "intermittent": 2, "rare": 1, "passive": 0, "none": 0}
NOT_EMITTER = re.compile(r"(?i)\breceive(-only| only)?( earth)? stations?\b|\(receive\)|receive-only|\blicen[cs]es?\b|"
                         r"\bholdings?\b|\bacquir|\bauction|\bmay light up\b|\bpermitted\b|\bplanned\b|\bproposed\b|"
                         r"\bpipeline\b|\bguard-?band\b|\bunpaired\)?$")
QUIET = re.compile(r"(?i)^(little or no|no (known |current |regular )?(activity|transmitter|emitter|use|us use)|none\b|"
                   r"passive|radio astronomy|reserved|unused|nothing|quiet|no emitters)")


def key_of(r: dict) -> str:
    return r["_key"]


def fam_of_site_family(f: str) -> str | None:
    return B.SITE_FAMILY_KEYS.get(norm(f))


def value_set(rec: dict, path: str) -> set:
    """A comparable set of numbers (or hex strings) from a record field."""
    L = rec.get("lut") or {}
    if path == "sync_hex":
        out = set()
        for s in B.syncs(rec):
            for h in re.findall(r"(?:0x)?([0-9A-Fa-f]{4,})", norm(s.get("value_hex"))):
                out.add(h.upper().lstrip("0") or "0")
        return out
    if path == "chip_rate_hz":
        v = L.get("chip_rate_hz")
        if empty(v) and isinstance(L.get("spreading"), dict):
            v = L["spreading"].get("chip_rate_hz")
    elif path == "bandwidth_khz":
        v = (rec.get("channel") or {}).get("bandwidth_khz")
    else:
        v = L.get(path)
    out = set()
    for x in as_list(v):
        f = B.to_float(x)
        if f is not None:
            out.add(round(f, 6))
    return out


def agree(va: set, vb: set, tol: float = 0.02) -> bool:
    """Two value sets agree if a value matches within 2 %, or one falls inside the other's [min, max] when that side
    gives exactly two values (a range)."""
    for x in va:
        for y in vb:
            if abs(x - y) <= tol * max(abs(x), abs(y), 1e-12):
                return True
    for rng, other in ((va, vb), (vb, va)):
        if len(rng) == 2:
            lo, hi = min(rng), max(rng)
            if any(lo * (1 - tol) <= v <= hi * (1 + tol) for v in other):
                return True
    return False


# ============================================================================================== COVERAGE.md
def coverage(data: dict) -> tuple[str, dict]:
    recs = data["records"]
    by_key = {r["_key"]: r for r in recs}
    live = [r for r in recs if not r["_dropped"] and r["_wave"] != 0]
    M = Matcher(recs)
    Mlive = Matcher(live)
    pr = data.get("priorities") or {}
    dups = {k: v for k, v in (pr.get("duplicates") or {}).items() if isinstance(v, dict)}
    summary = {}

    # ---- (a) duplicate candidates
    cands = {}
    for i, a in enumerate(recs):
        for j in range(i + 1, len(recs)):
            b = recs[j]
            if a["_fam"] == b["_fam"] and a["id"] != b["id"]:
                same_file = True
            else:
                same_file = False
            ov = Matcher.overlap(M.ranges[i], M.ranges[j])
            s = max(M.score(M.docs[i], j, "min"), M.score(M.docs[j], i, "min"))
            if a["id"] == b["id"] or (ov and s >= (0.62 if same_file else 0.5)):
                cands[frozenset({a["_key"], b["_key"]})] = (s, ov)
    for k, v in dups.items():
        if k in by_key and v.get("same_as") in by_key:
            cands.setdefault(frozenset({k, v["same_as"]}), (1.0, True))
    rows_folded, rows_distinct, rows_new = [], [], []
    for pair, (s, ov) in sorted(cands.items(), key=lambda kv: (-kv[1][0], sorted(kv[0]))):
        a, b = sorted(pair)
        folded = None
        if a in dups and dups[a].get("same_as") == b:
            folded = (a, b, dups[a].get("why"))
        elif b in dups and dups[b].get("same_as") == a:
            folded = (b, a, dups[b].get("why"))
        else:
            # transitively folded into the same record
            ta = dups.get(a, {}).get("same_as", a)
            tb = dups.get(b, {}).get("same_as", b)
            if ta == tb:
                folded = (a if a in dups else b, ta, "both folded into the same record")
        if folded:
            drop, keep, why = folded
            rows_folded.append([code(drop), md(B.short_name(by_key[drop], 40)), code(keep), md(B.short_name(by_key[keep], 40)),
                                cell(why, 160)])
        elif pair in DISTINCT:
            rows_distinct.append([code(a), code(b), cell(DISTINCT[pair], 140), f"{s:.2f}"])
        else:
            rows_new.append([code(a), md(B.short_name(by_key[a], 40)), code(b), md(B.short_name(by_key[b], 40)), f"{s:.2f}",
                             "yes" if ov else "no"])
    summary["duplicates_folded"] = len(rows_folded)
    summary["duplicates_unreviewed"] = len(rows_new)

    # ---- (e) disagreements on constants
    fields = [("symbol_rate_hz", "symbol rate (Hz)"), ("bit_rate_bps", "bit rate (bit/s)"), ("chip_rate_hz", "chip rate (Hz)"),
              ("deviation_hz", "deviation (Hz)"), ("bandwidth_khz", "bandwidth (kHz)"), ("sync_hex", "sync words (hex)")]
    pairs = [(k, v["same_as"]) for k, v in dups.items() if k in by_key and v.get("same_as") in by_key]
    pairs += [p for p in SAME_PHY if p[0] in by_key and p[1] in by_key]
    dis_rows = []
    n_dup_pairs = len(pairs) - len([p for p in SAME_PHY if p[0] in by_key and p[1] in by_key])
    for pi, (a, b) in enumerate(pairs):
        ra, rb = by_key[a], by_key[b]
        same_wave = pi < n_dup_pairs
        for f, label in fields:
            if not same_wave and f in ("bandwidth_khz", "bit_rate_bps"):
                continue            # deployment choices, not PHY constants
            va, vb = value_set(ra, f), value_set(rb, f)
            if not va or not vb or va & vb or (f != "sync_hex" and agree(va, vb)):
                continue
            if f == "sync_hex":
                # different sync sets are normal for different layers; flag only same-length words that differ
                la = {len(x) for x in va}
                lb = {len(x) for x in vb}
                if not (la & lb):
                    continue
            fa = ", ".join(sorted(B.num(x) if not isinstance(x, str) else x for x in va))
            fb = ", ".join(sorted(B.num(x) if not isinstance(x, str) else x for x in vb))
            dis_rows.append([code(a), code(b), md(label), cell(fa, 120), cell(fb, 120),
                             "same waveform" if same_wave else "shared PHY"])
        pa, pb = B.prevalence(ra), B.prevalence(rb)
        if same_wave and pa and pb and pa != pb:
            dis_rows.append([code(a), code(b), "prevalence (US)", md(pa), md(pb), "same waveform"])
    summary["disagreements"] = len(dis_rows)

    # ---- (b) holes: site profile entries
    sp = data.get("sites") or {}
    ue_list = [x for x in as_list(sp.get("unintentional_emitters")) if isinstance(x, dict)]
    ue_recs = [{"id": re.sub(r"\W+", "_", norm(x.get("name")).lower())[:40], "name": x.get("name"), "_fam": "ue",
                "_key": "ue/" + norm(x.get("name"))[:40], "bands_mhz": {"us": x.get("bands_mhz")}} for x in ue_list]
    UE = Matcher(ue_recs) if ue_recs else None

    def unintentional(text, bands):
        if not UE:
            return None
        for _, s, ov, r in UE.best(text, bands):
            if is_match(s, ov):
                return r
        return None

    site_entries = []
    for s in as_list(sp.get("sites")):
        if not isinstance(s, dict):
            continue
        for e in as_list(s.get("emitters")):
            if isinstance(e, dict):
                site_entries.append((s.get("id"), e))
    matched_rec_keys = Counter()
    unmatched, named_only, band_disagree = [], [], []
    for sid, e in site_entries:
        fam = fam_of_site_family(e.get("family"))
        best = M.best(e.get("name", ""), e.get("bands_mhz"), fam)
        ok = [(t, s, ov, r) for t, s, ov, r in best if is_match(s, ov)]
        if ok:
            for t, s, ov, r in ok:
                tgt = dups.get(r["_key"], {}).get("same_as", r["_key"])
                matched_rec_keys[tgt] += 1
            if not ok[0][2]:
                band_disagree.append((sid, e, ok[0][3]))
            continue
        u = unintentional(e.get("name", ""), e.get("bands_mhz"))
        if u:
            named_only.append((sid, e, u))
        else:
            unmatched.append((sid, e, best[0] if best else None))

    def group(entries):
        groups = {}
        for sid, e, best in entries:
            tk = frozenset(tokens(e.get("name", "")))
            gkey = None
            for g in groups:
                if len(tk & g) / max(1, len(tk | g)) >= 0.5:
                    gkey = g
                    break
            if gkey is None:
                gkey = tk
                groups[gkey] = {"names": [], "sites": [], "score": 0.0, "bands": [], "best": best, "family": e.get("family"),
                                "likely": Counter(), "rx": Counter()}
            g = groups[gkey]
            g["names"].append(norm(e.get("name")))
            g["sites"].append(sid)
            g["score"] += LIKELY_W.get(norm(e.get("likelihood")), 1) * rx_weight(e.get("rx_level"))
            g["bands"] += [b for b in as_list(e.get("bands_mhz"))]
            g["likely"][norm(e.get("likelihood"))] += 1
            g["rx"][norm(e.get("rx_level"))] += 1
        return sorted(groups.values(), key=lambda g: -g["score"])

    holes_site = group(unmatched)
    named_site = group([(sid, e, None) for sid, e, u in named_only])

    # ---- (b) holes: allocation backbone band rows
    bb = data.get("backbone") or {}
    band_h, band_gap = {}, {}
    rows_d = []
    n_band_em = n_band_skipped = 0
    for b in as_list(bb.get("bands")):
        if not isinstance(b, dict):
            continue
        lo, hi = B.to_float(b.get("lo_mhz")), B.to_float(b.get("hi_mhz"))
        if lo is None or hi is None:
            continue
        act = norm(b.get("typical_activity")).lower()
        aw = ACTIVITY_W.get(act, 1)
        ems = [norm(x) for x in as_list(b.get("emitters")) if not empty(x) and not QUIET.match(norm(x))]
        overl = [r for i, r in enumerate(Mlive.recs) if Matcher.overlap([(lo, hi)], Mlive.ranges[i])]
        if ems and aw and not overl:
            rows_d.append((aw * (1 + len(B.sites_of(b)) / 16), b, ems))
        for em in ems:
            n_band_em += 1
            if overl and (NOT_EMITTER.search(em) or not any(Mlive.w(x) for x in tokens(em))):
                n_band_skipped += 1     # a licensing / receive-only note, or nothing to match by name: covered by band
                continue
            best = Mlive.best(em, [[lo, hi]], None, mode="prose")
            if any(ov and s >= MATCH_PROSE for t, s, ov, r in best):
                continue
            sc = aw * (0.5 + len(B.sites_of(b)) / 16)
            strong = [(s, r) for t, s, ov, r in best if s >= MATCH_NO_BAND]
            if strong:
                k = (em, strong[0][1]["_key"])
                g = band_gap.setdefault(k, {"em": em, "rec": strong[0][1], "s": strong[0][0], "rows": [], "score": 0})
                g["rows"].append((lo, hi))
                g["score"] = max(g["score"], sc)
                continue
            if unintentional(em, [[lo, hi]]):
                continue
            g = band_h.setdefault(em, {"em": em, "rows": [], "score": 0.0, "best": best[0] if best else None, "sites": set(),
                                       "act": Counter()})
            g["rows"].append((lo, hi))
            g["score"] = max(g["score"], sc)
            g["sites"] |= set(B.sites_of(b))
            g["act"][act] += 1
    holes_band = sorted(band_h.values(), key=lambda g: (-g["score"], g["rows"][0]))
    band_gaps = sorted(band_gap.values(), key=lambda g: (-g["score"], g["rows"][0]))

    # ---- non-terrestrial and unintentional lists
    nt_un, ue_un = [], []
    for x in as_list(sp.get("non_terrestrial")):
        if isinstance(x, dict):
            best = M.best(x.get("name", ""), x.get("bands_mhz"), "02")
            if not any(is_match(s, ov) for t, s, ov, r in best):
                nt_un.append((x, best[0] if best else None))
    for x in ue_list:
        best = M.best(x.get("name", ""), x.get("bands_mhz"), None)
        if not any(is_match(s, ov) for t, s, ov, r in best):
            ue_un.append((x, best[0] if best else None))

    # ---- (c) records no site lists: either direction of containment, bands overlapping
    ent_tok = [(tokens(e.get("name", "")), tokens(core(e.get("name", ""))),
                B.merge_ranges(B.us_ranges({"us": e.get("bands_mhz")})[0])) for _, e in site_entries]
    no_site = []
    for i, r in enumerate(Mlive.recs):
        if matched_rec_keys.get(r["_key"], 0):
            continue
        rc = tokens(B.short_name(r, 200)) | tokens(str(r["id"]).replace("_", " "))
        wr = sum(Mlive.w(x) for x in rc) or 1.0
        hit = False
        for et, ec, eb in ent_tok:
            if not Matcher.overlap(eb, Mlive.ranges[i]):
                continue
            s1 = Mlive.score(et, i)
            s2 = sum(Mlive.w(x) for x in rc & et) / wr
            if max(s1, s2) >= MATCH_WITH_BAND:
                hit = True
                break
        if not hit:
            no_site.append(r)
    no_site.sort(key=B.rank_key)

    # ---- the combined ranking of holes
    combined = []
    mx_site = max((g["score"] for g in holes_site), default=1) or 1
    mx_band = max((g["score"] for g in holes_band), default=1) or 1
    for g in holes_site:
        combined.append((10 * g["score"] / mx_site, "site profiles", sorted(set(g["names"]), key=len)[0],
                         ", ".join(B.SITE_NAMES.get(s, s) for s in B.SITE_IDS if s in set(g["sites"])),
                         B.bands_text({"us": g["bands"]}, 3), g["family"]))
    for g in holes_band:
        combined.append((4 * g["score"] / mx_band, "band rows", g["em"], B.sites_text([s for s in B.SITE_IDS if s in g["sites"]]),
                         B.bands_text({"us": [list(x) for x in g["rows"]]}, 3), "00"))
    combined.sort(key=lambda x: -x[0])
    summary["holes_site_groups"] = len(holes_site)
    summary["holes_band_emitters"] = len(holes_band)
    summary["top_holes"] = [(round(c[0], 1), c[1], c[2][:100], c[4]) for c in combined[:20]]
    summary["records_no_site"] = len(no_site)
    summary["bands_no_record"] = len(rows_d)

    # ---- write
    L = ["# Catalog coverage: duplicates, holes and disagreements", "",
         "Generated by `tools/dev/check_catalog_coverage.py` from the YAML files in this folder; do not edit by hand. "
         "It cross-checks the seven family files against each other, against the 625 ranked emitters of the site "
         "profiles (`08_us_site_profiles.yaml` `sites`), the 310 band rows of the allocation backbone "
         "(`00_allocation_backbone.yaml`) and the non-terrestrial and unintentional lists.", "",
         "## How the matching works, and its limits", "",
         "- Names are reduced to tokens (lower case, common words dropped, a few spellings unified: `Wi-Fi`, `802.11`, "
         "`ADS-B`, `BLE`, `LTE-M`, `NB-IoT`, `ATSC 3.0` …) and weighted by rarity across the record names (a word that "
         "names one waveform weighs more than `voice` or `digital`).",
         f"- An emitter matches a record when its weighted tokens are at least {MATCH_WITH_BAND:.0%} contained in the "
         f"record's name and id **and** their US bands overlap, or at least {MATCH_NO_BAND:.0%} contained whatever the bands. "
         "A site entry may match several records (\"LTE / 5G NR downlink\" matches both).",
         "- **Limits.** The matcher reads names, not meaning. It misses a match when the two texts share no distinctive "
         "word (a site entry \"Fixed point-to-point microwave\" and a record \"Part 101 point-to-point microwave, Lower 6 "
         "GHz\" match; \"Motorola DTR / DLR\" and \"licence-free 900 MHz business radio\" would not), and it can match "
         "two different things that share a rare word and a band (a site entry \"Power-line arcing\" matches the "
         "powerline-networking record). Band-row emitters are prose sentences; they are matched on their head (the text "
         "before the first parenthesis) as well as in full, against the records whose bands overlap the row. Every list "
         "below is therefore a list of *candidates* to look at, ranked so the likely real holes come first; none of it is "
         "applied automatically.",
         "- Emitters that match an entry of the site research's `unintentional_emitters` list are not counted as holes: "
         "they are named in the map's non-communication table and need no waveform record (they are listed separately).", "",
         "## Summary", "",
         f"- (a) **{len(rows_folded)}** duplicate pairs folded in the map, **{len(rows_distinct)}** candidate pairs judged "
         f"distinct, **{len(rows_new)}** candidate pairs not yet reviewed.",
         f"- (b) **{len(holes_site)}** site-profile emitters (grouped by name, from {len(unmatched)} of the {len(site_entries)} "
         f"entries) and **{len(holes_band)}** distinct band-row emitters (of {n_band_em}; {n_band_skipped} skipped as "
         f"licensing or receive-only notes, or names with nothing to match in a row that a record covers) match no "
         f"waveform record; "
         f"**{len(band_gaps)}** band-row emitters name a record whose US bands lack that segment; "
         f"**{len(nt_un)}** non-terrestrial signals match none. {len(named_only)} site entries are unintentional emitters "
         "named in the map.",
         f"- (c) **{len(no_site)}** waveform records are listed by no site profile entry.",
         f"- (d) **{len(rows_d)}** band segments have emitters but no waveform record overlapping them.",
         f"- (e) **{len(dis_rows)}** disagreements between files on a constant or on prevalence.", ""]
    L += ["## Top holes", "", "The emitters most likely to be met that no waveform record describes, from the site "
          "profiles and the band rows together (score 0-10: site entries by likelihood x level summed over the sites "
          "that list them; band rows by activity and site count, scaled to at most 4 because a band row names what is "
          "allocated, a site profile what is expected).", ""]
    L += B.table(["#", "Score", "From", "Emitter", "Sites", "MHz", "Family"],
                 [[str(i), f"{c[0]:.1f}", c[1], cell(c[2], 150), cell(c[3], 120), md(c[4]), md(c[5])]
                  for i, c in enumerate(combined[:40], 1)]) + [""]
    L += ["## (a) Duplicates", "", "### Folded in the map", "", "The map shows the record on the right; the one on the left is "
          "folded into it (its row says *also in*). Curated in [`priorities.yaml`](priorities.yaml) `duplicates`.", ""]
    L += B.table(["Folded", "Name", "Map uses", "Name", "Why"], rows_folded) + [""]
    L += ["### Candidates judged different", "", "Similar names and overlapping bands, but different waveforms or receivers; "
          "both stay in the map.", ""]
    L += B.table(["Record", "Record", "Why kept apart", "Similarity"], rows_distinct) + [""]
    if rows_new:
        L += ["### Candidates not yet reviewed", "", "Similar names and overlapping bands; probably related, perhaps the "
              "same waveform. Both are in the map.", ""]
        L += B.table(["Record", "Name", "Record", "Name", "Similarity", "Bands overlap"], rows_new) + [""]
    L += ["## (b) Emitters that match no waveform record", "", "### From the site profiles", "",
          "Grouped by name; score = likelihood weight (always 4, usually 3, sometimes 2, rarely 1) x level weight (strong 1, "
          "moderate 0.8, weak 0.5, below noise 0.3), summed over the sites that list the emitter. The closest record is "
          "shown with its score: a near miss above 0.2 is often a match the tokens missed.", ""]
    rows = []
    for i, g in enumerate(holes_site, 1):
        best = g["best"]
        bt = f"{code(best[3]['id'])} ({best[1]:.2f}{', bands overlap' if best[2] else ''})" if best else "-"
        names = sorted(set(g["names"]), key=len)
        rows.append([str(i), f"{g['score']:.1f}", f"**{cell(names[0], 120)}**" + (f" (+{len(names) - 1} similar)" if len(names) > 1 else ""),
                     md(B.bands_text({"us": g["bands"]}, 3)), cell(", ".join(B.SITE_NAMES.get(s, s) for s in sorted(set(g["sites"]))), 140),
                     md(", ".join(f"{k} {v}" for k, v in g["likely"].most_common())), md(g["family"]), bt])
    L += B.table(["#", "Score", "Emitter", "MHz", "Sites", "Likelihood", "Family", "Closest record"], rows) + [""]
    L += ["### From the band rows of the allocation backbone", "", "Emitters named in a band row of "
          "`00_allocation_backbone.yaml` that no waveform record overlapping the row matches. Score = activity of the row "
          "(continuous 4, bursty 3, intermittent 2, rare 1) x (0.5 + site types / 16). Many are services described at "
          "allocation level (\"Part 90 LMR\") that a family record covers under another name: read the closest record.", ""]
    rows = []
    for i, g in enumerate(holes_band, 1):
        best = g["best"]
        bt = f"{code(best[3]['id'])} ({best[1]:.2f})" if best else "-"
        rows.append([str(i), f"{g['score']:.1f}", md(B.bands_text({"us": [list(x) for x in g["rows"]]}, 3)), cell(g["em"], 170),
                     md(", ".join(f"{k}" for k in g["act"])), cell(B.sites_text([s for s in B.SITE_IDS if s in g["sites"]]), 90), bt])
    L += B.table(["#", "Score", "MHz", "Emitter", "Activity", "Sites", "Closest record"], rows) + [""]
    if band_gaps:
        L += ["### Band-row emitters whose record lacks the band", "", "The emitter's name matches a record strongly, but "
              "the record's US bands do not include this segment: either the record's band list is incomplete or the "
              "name match is spurious (\"Amateur\" in a microwave amateur band matches the amateur-satellite record).", ""]
        L += B.table(["MHz", "Emitter", "Record", "Record's US bands"],
                     [[md(B.bands_text({"us": [list(x) for x in g["rows"]]}, 3)), cell(g["em"], 150), code(g["rec"]["id"]),
                       md(B.bands_text(g["rec"].get("bands_mhz"), 4))] for g in band_gaps]) + [""]
    if named_site:
        L += ["### Site entries that are unintentional emitters", "", "Matched to the `unintentional_emitters` list of the "
              "site research, named in the map's non-communication table; no waveform record needed.", ""]
        L += B.table(["Emitter", "Sites", "Score"],
                     [[cell(sorted(set(g["names"]), key=len)[0], 120), cell(", ".join(B.SITE_NAMES.get(s, s) for s in B.SITE_IDS if s in set(g["sites"])), 160),
                       f"{g['score']:.1f}"] for g in named_site]) + [""]
    L += ["### Non-terrestrial signals with no record", ""]
    L += B.table(["Signal", "MHz", "Level", "Waveform", "Closest record"],
                 [[cell(x.get("name"), 80), md(B.bands_text(x.get("bands_mhz"), 3)), md(x.get("rx_level")),
                   cell(x.get("waveform_summary"), 140), (f"{code(b[3]['id'])} ({b[1]:.2f})" if b else "-")] for x, b in nt_un]) + [""]
    L += ["### Unintentional emitters with no record", "", "Expected: most of these are names only (wave 6) and are listed "
          "in the map's \"Non-communication emitters\" table.", ""]
    L += B.table(["Emitter", "MHz", "Sites", "Closest record"],
                 [[cell(x.get("name"), 90), md(B.bands_text(x.get("bands_mhz"), 3)), cell(B.sites_text(B.sites_of(x, "sites")), 100),
                   (f"{code(b[3]['id'])} ({b[1]:.2f})" if b else "-")] for x, b in ue_un]) + [""]
    if band_disagree:
        L += ["### Site entries matched by name whose bands do not overlap the record", "", "Either the record lacks a "
              "band, the site entry is wrong, or the match is spurious.", ""]
        L += B.table(["Site", "Emitter", "Its MHz", "Record", "Record MHz"],
                     [[md(B.SITE_NAMES.get(sid, sid)), cell(e.get("name"), 90), md(B.bands_text(e.get("bands_mhz"), 3)),
                       code(r["id"]), md(B.bands_text(r.get("bands_mhz"), 3))] for sid, e, r in band_disagree]) + [""]
    L += ["## (c) Waveform records that no site profile lists", "", "The record names site types in its own `us_sites`, "
          "but no entry of those site profiles matched it. Common ones are either missing from the profiles or "
          "described there under a name the matcher does not connect.", ""]
    L += B.table(["Record", "Name", "Prevalence", "Level", "Its own us_sites", "Wave"],
                 [[code(r["id"]), md(B.short_name(r, 44)), md(B.prevalence(r)), md(r.get("rx_level")),
                   md(B.sites_text(B.sites_of(r))), str(r["_wave"])] for r in no_site]) + [""]
    L += ["## (d) Band segments with emitters but no waveform record", "", "No record of the map has a US band overlapping "
          "these rows. Ranked by activity and number of site types.", ""]
    rows_d.sort(key=lambda x: (-x[0], B.to_float(x[1].get("lo_mhz")) or 0))
    L += B.table(["MHz", "Services", "Emitters", "Activity", "Sites"],
                 [[f"{B.num(b.get('lo_mhz'))}-{B.num(b.get('hi_mhz'))}",
                   cell(", ".join(norm(s) for s in as_list((b.get('us') or {}).get('services'))), 90),
                   cell(" · ".join(ems), 260), cell(b.get("typical_activity"), 16), cell(B.sites_text(B.sites_of(b)), 90)]
                  for _, b, ems in rows_d]) + [""]
    L += ["## (e) Constants on which two files disagree", "", "For each folded duplicate: the rates, deviation, bandwidth, "
          "same-length sync words and prevalence both records state. For each pair of records that share a physical layer "
          "(listed in the script): symbol and chip rate, deviation and same-length sync words. A row means the two value "
          "sets have nothing in common (within 2 %, or inside a stated [min, max]). Recorded, not resolved: the right "
          "value needs the source.", ""]
    L += B.table(["Record", "Record", "Field", "First says", "Second says", "Relation"], dis_rows) + [""]
    return "\n".join(L) + "\n", summary


# ============================================================================================== CORRECTIONS_TO_LIBRARY.md
_URL = re.compile(r"https?://[^\s;,<>|]+[^\s;,.<>|)]")


def source_md(src: str) -> str:
    """Source text with every URL as an autolink and the prose around it escaped."""
    out, pos = [], 0
    for m in _URL.finditer(src):
        out.append(md(src[pos:m.start()]))
        out.append(f"<{m.group(0)}>")
        pos = m.end()
    out.append(md(src[pos:]))
    return " ".join(x for x in out if x)


def corrections(data: dict) -> tuple[str, dict]:
    lib = library_ids()
    recs = data["records"]
    by_key = {r["_key"]: r for r in recs}
    items = []
    for fam, (fname, y) in sorted(data["families"].items()):
        for c in as_list(y.get("corrections_to_existing")):
            if not isinstance(c, dict):
                continue
            cid, field = norm(c.get("id")), norm(c.get("field"))
            items.append({"lib": lib_key(cid), "cid": cid, "field": field, "was": c.get("was"), "new": c.get("should_be"),
                          "src": norm(c.get("source")), "from": f"{fam}", "tier": effect_tier(cid, field), "how": "corrections_to_existing"})
    for k, (libid, field, tier) in NOTE_CORRECTIONS.items():
        r = by_key.get(k)
        if not r:
            continue
        note = norm(r.get("notes"))
        m = NOTE_PAT.search(note)
        excerpt = note[m.start():] if m else note
        excerpt = re.split(r"(?<=\.)\s", excerpt, maxsplit=1)[0] if len(excerpt) > 300 else excerpt
        items.append({"lib": lib_key(libid), "cid": libid, "field": field, "was": "(see the record's note)", "new": excerpt,
                      "src": f"record `{k}` notes", "from": k.split("/")[0], "tier": tier, "how": "record notes"})
    for fam, (fname, y) in sorted(data["families"].items()):
        for g in as_list(y.get("gaps")):
            if re.search(r"(?i)existing-library correction candidate", norm(g)) and not any(
                    i["how"] == "record notes" and i["lib"] == "microwave_oven" for i in items):
                items.append({"lib": "microwave_oven", "cid": "microwave_oven", "field": "gaps", "was": "", "new": norm(g),
                              "src": f"{fname} gaps", "from": fam, "tier": 2, "how": "gaps"})
    groups = defaultdict(list)
    for it in items:
        groups[it["lib"]].append(it)

    # how often a sensor meets what the entry describes: the records that name it as their existing entry
    impact = Counter()
    for r in recs:
        ee = norm(r.get("existing_entry"))
        for k in groups:
            if k and re.search(rf"\b{re.escape(k)}\b", ee):
                w = {"common": 3, "occasional": 2, "rare": 1}.get(B.prevalence(r), 0) * len(B.sites_of(r))
                impact[k] = max(impact[k], w)

    def group_key(k):
        g = groups[k]
        return (min(i["tier"] for i in g), -impact[k], -sum(1 for i in g if i["tier"] == 1), 0 if k in lib else 1, k)

    order = sorted(groups, key=group_key)
    tc = Counter(i["tier"] for i in items)
    L = ["# Corrections to the present library", "",
         "Generated by `tools/dev/check_catalog_coverage.py` from the `corrections_to_existing` lists of the family files "
         "in this folder, plus corrections the researchers stated only in a record's notes or a file's gaps. They concern "
         "`lut_library_usa.yaml` and `common_ota_waveforms_manifest_usa.yaml` at the repository root (and, in a few "
         "cases, the research files themselves). **Nothing here has been applied**; this is the work list for the step "
         "that migrates the library (PLAN.md phase 2).", "",
         f"{len(items)} corrections to {len(groups)} entries. Each is tagged with its effect on stage 1:", ""]
    for t in sorted(TIER_NAMES):
        L.append(f"- **{t}. {TIER_NAMES[t]}** ({tc.get(t, 0)}): {TIER_TEXT[t]}.")
    L += ["", "Entries are ordered so that the ones holding a *rejects real signals* correction come first, and among "
          "those the ones a sensor meets most often (prevalence x site types of the records that name the entry as their "
          "`existing_entry`); within an entry, by effect. *Was* and *should be* are as the researcher wrote them "
          "(clipped only when very long; the YAML has the full text).", ""]
    L += ["## Index", ""]
    L += B.table(["Library entry", "In the library", "Rejects", "Mislabels", "Adds", "Text"],
                 [[f"[`{k}`](#{B.slug(k)})", "yes" if k in lib else "no", *(str(sum(1 for i in groups[k] if i["tier"] == t)) for t in (1, 2, 3, 4))]
                  for k in order]) + [""]
    for k in order:
        L += [f"## {k}", ""]
        if k not in lib:
            L += ["_Not an entry of `lut_library_usa.yaml`: a manifest section, a comment or a research file._", ""]
        rows = []
        for it in sorted(groups[k], key=lambda i: (i["tier"], i["field"])):
            src_md = source_md(it["src"])
            rows.append([f"**{it['tier']}** {TIER_SHORT[it['tier']]}", md(it["field"]) + (f" (`{md(it['cid'])}`)" if it["cid"] != k else ""),
                         cell(B.fmt(it["was"]), 300), cell(B.fmt(it["new"]), 600), src_md, f"{it['from']} {md(it['how'].replace('_', ' '))}"])
        L += B.table(["Effect", "Field", "Was", "Should be", "Source", "From"], rows) + [""]
    return "\n".join(L) + "\n", {"corrections": len(items), "by_tier": dict(sorted(tc.items())), "entries": len(groups),
                                 "first": [(k, min(i["tier"] for i in groups[k])) for k in order[:12]]}


# ============================================================================================== UNVERIFIED.md
CONST_PAT = re.compile(r"(?i)sync|preamble|polynom|crc|bch|golay|reed|\brs\b|scrambl|whiten|access code|unique word|"
                       r"training|pilot|zadoff|\bzc\b|gold|prn|code|interleav|integrity|fec|ldpc|turbo|convolution|parity|"
                       r"checksum|syndrome|seed|header|frame format|sfd|asm|verify\.|demod\.chain|demod\.integrity")
PARAM_PAT = re.compile(r"(?i)symbol|chip|bit ?rate|baud|deviation|mod(ulation|_index)|ofdm|scs|\bcp\b|fft|bandwidth|raster|"
                       r"\brate|timing|frame|slot|burst|pri\b|prf|pulse|hop|period|interval|duty|spacing|tone|chirp|sweep|"
                       r"lut\.|channel|centre|center|frequenc|emission|rolloff|bt\b|filter")
ESTIMATE_PAT = re.compile(r"(?i)^(demod\.)?(min_snr_db|min_snr|min_capture_ms|min_cn0_dbhz|complexity)\b|^min_snr")


def unverified(data: dict) -> tuple[str, dict]:
    recs = [r for r in data["records"] if not r["_dropped"]]
    wave_w = {1: 6, 2: 5, 3: 4, 4: 3, 5: 3, 6: 1, 0: 0.5}
    prev_w = {"common": 1.0, "occasional": 0.7, "rare": 0.4, "sunset": 0.2}

    def weight(r):
        return wave_w.get(r["_wave"], 2) * prev_w.get(B.prevalence(r), 0.5)

    def is_stub(r):
        L = r.get("lut") or {}
        no_rate = all(empty(L.get(k)) for k in ("symbol_rate_hz", "bit_rate_bps", "chip_rate_hz")) and empty(L.get("ofdm")) \
            and empty(L.get("pulse"))
        return (not B.has_sync(r) and not B.has_integrity(r) and no_rate) or empty(L.get("modulation"))

    L = ["# Not yet verified", "",
         "Generated by `tools/dev/check_catalog_coverage.py`; do not edit by hand. The facts the researchers could not "
         "confirm from a source they opened (each record's `unverified` list), the records that are stubs, and the gaps "
         "each family reported. Values were still given (as the researcher's best value) unless the record says `null`. "
         "A later pass should verify from the top of each list down.", "",
         "**Order.** Within a family: first the constants stages 2 and 3 are built on (sync words, codes, polynomials, "
         "frame formats), then stage-1 parameters (rates, deviation, numerology, timing, bands), then deployment facts "
         "(prevalence, sites, operators), then engineering estimates (minimum SNR, capture length). Within each group, "
         "records are ordered by build wave and prevalence (a wave-1 common waveform first), because more is built on "
         "them sooner.", ""]
    total = Counter()
    fam_names = {f: B.FAMILY_TITLES.get(f, f) for f in data["families"]}
    toc = []
    body = []
    for fam, (fname, y) in sorted(data["families"].items()):
        fr = sorted([r for r in recs if r["_fam"] == fam], key=lambda r: (-weight(r), B.rank_key(r)))
        cls = {"const": [], "param": [], "deploy": [], "est": []}
        for r in fr:
            buckets = defaultdict(list)
            for u in as_list(r.get("unverified")):
                u = norm(u)
                if not u:
                    continue
                if ESTIMATE_PAT.search(u):
                    buckets["est"].append(u)
                elif CONST_PAT.search(u):
                    buckets["const"].append(u)
                elif PARAM_PAT.search(u):
                    buckets["param"].append(u)
                else:
                    buckets["deploy"].append(u)
            for k, v in buckets.items():
                cls[k].append((r, v))
                total[k] += len(v)
        stubs = [r for r in fr if is_stub(r)]
        title = f"{fam}. {fam_names[fam]}"
        toc.append(f"[{fam}](#{B.slug(title)})")
        n_items = sum(len(v) for k in cls for _, v in cls[k])
        body += [f"## {title}", "", f"From [`{fname}`]({fname}): {n_items} unconfirmed facts in {len(fr)} records, "
                 f"{len(stubs)} stub records, {len(as_list(y.get('gaps')))} gaps.", ""]
        for k, head in (("const", "Constants stages 2 and 3 rest on"), ("param", "Stage-1 parameters"),
                        ("deploy", "Deployment, bands and site facts")):
            if not cls[k]:
                continue
            body += [f"### {head}", ""]
            for r, v in cls[k]:
                body.append(f"- {code(r['id'])} (wave {r['_wave']}, {md(B.prevalence(r))}): " + "; ".join(md(clip(x, 220)) for x in v))
            body.append("")
        if cls["est"]:
            ids = [r["id"] for r, _ in cls["est"]]
            body += ["### Engineering estimates", "", f"- minimum SNR / capture length / complexity are estimates in "
                     f"{len(ids)} records: " + ", ".join(code(i) for i in ids), ""]
        if stubs:
            body += ["### Stub records (no rates, no sync, no integrity check, or no modulation)", ""]
            for r in stubs:
                body.append(f"- {code(r['id'])} (wave {r['_wave']}, {md(B.prevalence(r))}): {cell(B.short_name(r, 70), 80)}; "
                            f"modulation: {cell((r.get('lut') or {}).get('modulation') or 'none given', 120)}")
            body.append("")
        gaps = [norm(g) for g in as_list(y.get("gaps")) if not empty(g)]
        if gaps:
            body += ["### Gaps the researcher reported", ""] + [f"- {md(clip(g, 600))}" for g in gaps] + [""]
        if fam == "08":
            fg = [x for x in as_list(y.get("family_gap_flags")) if isinstance(x, dict)]
            if fg:
                body += ["### Flagged by the site research to the families", ""]
                body += [f"- {md(x.get('family'))}: **{md(x.get('item'))}**: {md(clip(x.get('why'), 300))}" for x in fg] + [""]
    bb = data.get("backbone") or {}
    rows_unv = [(b, norm(u)) for b in as_list(bb.get("bands")) if isinstance(b, dict) for u in as_list(b.get("unverified")) if not empty(u)]
    body += ["## 00. Allocation backbone", "", f"From [`00_allocation_backbone.yaml`](00_allocation_backbone.yaml): "
             f"{len(as_list(bb.get('unverified_global')))} whole-table caveats and {len(rows_unv)} band-row facts.", "",
             "### Whole table", ""] + [f"- {md(x)}" for x in as_list(bb.get("unverified_global"))] + [""]
    if rows_unv:
        body += ["### Band rows", ""] + [f"- {B.num(b.get('lo_mhz'))}-{B.num(b.get('hi_mhz'))} MHz: {md(clip(u, 240))}" for b, u in rows_unv] + [""]
    L += ["**Families:** " + " · ".join(toc) + " · [00](#00-allocation-backbone)", "",
          f"Totals: {total['const']} constants, {total['param']} stage-1 parameters, {total['deploy']} deployment facts, "
          f"{total['est']} estimates.", ""] + body
    return "\n".join(L) + "\n", dict(total)


# ============================================================================================== main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="compute and print the summary, write nothing")
    a = ap.parse_args(argv)
    data = B.load_all()
    for p in data["problems"]:
        print("problem:", p)
    out = {}
    cov, s1 = coverage(data)
    cor, s2 = corrections(data)
    unv, s3 = unverified(data)
    out = {OUT_COVERAGE: cov, OUT_CORR: cor, OUT_UNV: unv}
    errs = []
    for p, text in out.items():
        errs += B.check_tables(p.name, text)
    for k, v in {**s1, **s2, "unverified": s3}.items():
        if isinstance(v, list):
            print(f"{k}:")
            for x in v:
                print("   ", x)
        else:
            print(f"{k}: {v}")
    for e in errs[:40]:
        print("table:", e)
    if a.check:
        print("check:", "FAIL" if errs else "ok")
        return 1 if errs else 0
    for p, text in out.items():
        p.write_text(text)
        print("wrote", p.relative_to(ROOT), f"({text.count(chr(10))} lines, {len(text.encode()) // 1024} KiB)")
    return 1 if errs else 0


if __name__ == "__main__":
    sys.exit(main())
