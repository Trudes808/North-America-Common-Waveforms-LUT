"""What the library should say of every class of the labelled datasets (phase 22T), as data: docs/dev/truth_expectations.md is the same table in words
and was committed with this file before the first run. tests/test_truth_run.py checks that both name the same classes. Second edition (2026-12-28, a tree of 99 ids): the
page's last sections say which rows changed and why; the first edition is this file at 25307f4.

`expect(emission)` gives, for one true emission at the frequency it is presented at, what the library may say:

    known     the library holds a record of this waveform in this band: a label is owed
    ceiling   the highest level the waveform can reach here by design (rate, length, what was transmitted)
    right     waveform ids that are right at verified and confirmed
    kin       ids of the same family that are wrong only in the generation or variant (counted apart from other wrong names)
    entries   records whose name is right as a best guess
    extra     link: the drone link of a recording (a name of another link is wrong); ambient: ids of what else is on the air in it, which its truth does not list (outcome "ambient")
    band      records that say no more than "a device of this band": true of everything in it, neither right nor false
    why       the reason of the ceiling, or of "unknown"

`judge(expectation, level, waveform, entry, label)` turns a label into one word of OUTCOMES.
"""
from __future__ import annotations

from dataclasses import dataclass, field

LEVELS = ("detected", "candidate", "verified", "confirmed")
OUTCOMES = ("hard right", "soft right", "guess right", "band", "ambient", "kin", "wrong guess", "wrong soft", "wrong hard", "open")
WIFI = ("wifi_80211b_dsss", "wifi_ofdm_80211ag", "wifi_ht_80211n", "wifi_vht_80211ac", "wifi_he_80211ax", "wifi_eht_80211be", "wifi_direct_nan", "wifi_awdl_apple")
WIFI_ENTRIES = ("wifi_2g4", "wifi_5g", "wifi_6e")
BT_LE = ("bluetooth_le", "bluetooth_le_data", "ble_beacons_trackers")
CELL_DL = ("cell_600_dl", "cell_700_dl", "cell_850_dl", "cell_1900_dl", "cell_aws_dl", "cell_2500_tdd", "cbrs_3550", "cell_cband_tdd", "wcs_2300")
NR_DL = tuple(e for e in CELL_DL if e != "wcs_2300")
METERS = ("itron_ert", "landis_gyr_gridstream_900", "wisun_sun_fsk_900", "neptune_r900", "itron_idm")
BAND_ONLY = ("ism_900_generic",)
# the bands in which a record of the library lists the waveform, Hz (from nacw/stage1_lut/waveforms on fecb00f)
B_WIFI5 = ((5150e6, 5350e6), (5470e6, 5895e6))
B_WIFI2 = ((2400e6, 2483.5e6),)
B_BT = ((2401e6, 2481e6),)
B_LTE = ((617e6, 652e6), (728e6, 768e6), (862e6, 894e6), (1930e6, 2020e6), (2110e6, 2200e6), (2496e6, 2690e6))
B_NR = B_LTE + ((3550e6, 3980e6),)
B_LMR = ((450e6, 470e6),)
B_ISM9 = ((902e6, 928e6),)
WIFI_RASTER = tuple([5180e6 + 20e6 * k for k in range(8)] + [5500e6 + 20e6 * k for k in range(12)] + [5745e6 + 20e6 * k for k in range(8)])
WIFI5M_RASTER = tuple(2407e6 + 5e6 * k for k in range(1, 14))      # wifi_ofdm_5mhz looks on these channels of 2.4 GHz, 1.6 MHz to either side
B_DRONE = ((2400e6, 2483.5e6), (5725e6, 5850e6))
B_NRU = ((5150e6, 5250e6), (5725e6, 5850e6))
OCUSYNC = ("dji_ocusync_uplink", "dji_ocusync_link", "dji_droneid_ocusync")
LIGHTBRIDGE = ("dji_lightbridge_uplink", "dji_lightbridge_link")
DRONES = {"drone_MP1": ("OcuSync 1", OCUSYNC, "verified"), "drone_MP2": ("OcuSync 2", OCUSYNC, "verified"), "drone_AIR": ("OcuSync 3", OCUSYNC, "verified"),
          "drone_INS": ("Lightbridge", LIGHTBRIDGE, "verified"), "drone_PHA": ("Lightbridge", LIGHTBRIDGE, "verified"),
          "drone_MIN": ("DJI Wi-Fi", ("wifi_ofdm_5mhz",), "confirmed"), "drone_DIS": ("Parrot Wi-Fi", ("drone_wifi_link", "wifi_ht_80211n", "wifi_ofdm_80211ag"), "confirmed")}
DRONE_IDS = OCUSYNC + LIGHTBRIDGE + ("wifi_ofdm_5mhz", "drone_wifi_link", "expresslrs_2g4", "analog_video_fpv", "remote_id_astm_f3411", "remote_id_wifi", "wfb_broadcast_video")
AMBIENT_2G4 = WIFI + BT_LE + ("bluetooth_classic", "bluetooth_le_ext_adv", "ieee802154_oqpsk", "nordic_esb_2g4_gfsk", "microwave_oven")
RFC = ("CommSignal2", "CommSignal3", "CommSignal5G1", "EMISignal1")
RASTER_TOL = 1.0e6                       # a 20 MHz sub-channel farther than this from the channel raster is not one the verifier cuts


@dataclass
class Expect:
    known: bool
    ceiling: str = "detected"
    right: tuple = ()
    kin: tuple = ()
    entries: tuple = ()
    band: tuple = BAND_ONLY
    why: str = ""
    extra: dict = field(default_factory=dict)


def inside(f_lo: float, f_hi: float, bands) -> bool:
    c = 0.5 * (f_lo + f_hi)
    return any(a <= c <= b for a, b in bands)


def unknown(why: str) -> Expect:
    return Expect(False, why=why)


NO_ID = "no waveform id: any name is a false name"


def _wifi(gen: str, e: dict) -> Expect:
    """Wi-Fi of a known generation, on 20 MHz channels, 20 MSps or more."""
    fc, dur = 0.5 * (e["f_lo"] + e["f_hi"]), e["t1"] - e["t0"]
    right = {"b": ("wifi_80211b_dsss",), "g": ("wifi_ofdm_80211ag",), "n": ("wifi_ht_80211n", "wifi_vht_80211ac"), "ax": ("wifi_he_80211ax",)}[gen]
    kin = tuple(w for w in WIFI if w not in right)
    if e.get("clock", 1.0) == 0.25 and gen == "g" and inside(e["f_lo"], e["f_hi"], B_DRONE):
        on = fc > 5e9 or any(abs(fc - c) <= 0.5e6 for c in WIFI5M_RASTER)      # the recordings are 5 MSps wide: only their own centre can be cut
        return Expect(True, "confirmed" if on else "candidate", ("wifi_ofdm_5mhz",), WIFI, ("drone_link_ofdm",),
                      why="802.11a at a quarter of the clock, a frame whose FCS passes" if on else "no channel of wifi_ofdm_5mhz can be cut from the recording")
    if e.get("clock", 1.0) != 1.0:
        return unknown(f"802.11 clocked down {1 / e['clock']:g} times: no id")
    if inside(e["f_lo"], e["f_hi"], B_WIFI2):
        if e.get("cut_s", 1.0) < 20e-6:
            return Expect(True, "candidate", right, kin, WIFI_ENTRIES, why="cut before the L-SIG ends (20 us): nothing a verifier could test")
        top = "verified" if gen in ("b", "g") else "candidate"
        return Expect(True, top, right, kin, WIFI_ENTRIES, why="the 2.4 GHz record tries 802.11a/g and b only" if top == "candidate" else "no FCS of the set's frames passed in 22T")
    if inside(e["f_lo"], e["f_hi"], B_WIFI5):
        if gen != "ax":
            return Expect(True, "confirmed", right, kin, WIFI_ENTRIES)
        n20 = max(1, round((e["f_hi"] - e["f_lo"]) / 20e6))
        subs = [fc + (k - 0.5 * (n20 - 1)) * 20e6 for k in range(n20)]
        if not any(abs(s - c) <= RASTER_TOL for s in subs for c in WIFI_RASTER):
            return Expect(True, "candidate", right, kin, WIFI_ENTRIES, why="no 20 MHz sub-channel on the channel raster")
        n = dur / e.get("packet_s", 1e9)
        top = "verified" if n >= 1.0 else "candidate"
        return Expect(True, top, right, kin, WIFI_ENTRIES, why="one PPDU repeated: equal signalling fields count once since 2026-12-27, 4 bits")
    return unknown("Wi-Fi outside the bands of its records")


def expect(e: dict) -> Expect:
    """`e`: cls, f_lo, f_hi (Hz, where it is presented), t0, t1 (s), and where the set has them var, packet_s (length of one packet), clock."""
    c, var = e["cls"], e.get("var", "")
    bw, dur, lo, hi = e["f_hi"] - e["f_lo"], e["t1"] - e["t0"], e["f_lo"], e["f_hi"]
    if c in ("BPSK", "QPSK", "16QAM", "OFDM", "ZC", "METADATA", "SSM", "SSM_hopped", "Zigbee_915", *RFC):
        return unknown(NO_ID)
    if c in DRONES:
        link, ids, top = DRONES[c]
        return Expect(True, top, ids, (), ("drone_link_ofdm",) + (("wifi_2g4",) if c == "drone_DIS" else ()), why="coding not public; DroneID confirms where it is sent" if top == "verified" else "a frame whose FCS passes",
                      extra={"link": link, "ambient": AMBIENT_2G4})
    if c == "wifi_cut":
        return _wifi("g", {**e, "cut_s": e["t1"] - e["t0"]})
    if c == "noise":
        return unknown("nothing is transmitted")
    if c == "Broadband_FM":
        if bw < 0.46e6 and inside(lo, hi, ((88e6, 108e6),)):
            return Expect(True, "candidate", ("fm_broadcast",), (), ("fm_broadcast",), why="mono, no pilot, 20 ms")
        return unknown("FM outside 88-108 MHz, or wider than a station")
    if c == "Narrowband_FM":
        if inside(lo, hi, B_LMR):
            return Expect(True, "candidate", ("lmr_analog_nbfm",), (), ("lmr_uhf_450",), why="20 ms; the verifier needs 0.5 s")
        return unknown("voice FM outside the land-mobile bands")
    if c == "Bluetooth":
        if not inside(lo, hi, B_BT):
            return unknown("Bluetooth outside 2.4 GHz")
        if "_br_" in var or "_edr" in var:
            n = dur / e.get("packet_s", 625e-6)
            top = "verified" if n >= 1.0 else "candidate"
            return Expect(True, top, ("bluetooth_classic",), BT_LE, ("bluetooth_classic",), why="one packet repeated: its copies count once")
        return Expect(True, "candidate", BT_LE + ("bluetooth_le_ext_adv",), ("bluetooth_classic",), ("bluetooth_le",), why="not the advertising access address (22T), payload without a CRC: nothing to verify at 1M, 2M or coded")
    if c == "802_11ax":
        return _wifi("ax", e)
    if c == "5G_Downlink":
        if inside(lo, hi, B_NR):
            return Expect(True, "candidate", ("nr_fr1_dl",), ("lte_downlink", "lte_m", "nbiot"), NR_DL, why="PDSCH on every resource block, no SS/PBCH block")
        if inside(lo, hi, B_NRU) and 17e6 <= bw <= 20e6:
            return Expect(True, "candidate", (), ("lte_laa_b46",), ("laa_5g",), why="the record says LTE-LAA or NR-U; NR-U has no verifier")
        return unknown("NR outside its bands")
    if c == "LTE":
        if inside(lo, hi, B_LTE):
            top = "verified" if dur >= 0.011 else "candidate"
            return Expect(True, top, ("lte_downlink", "lte_m"), ("nr_fr1_dl", "nbiot"), CELL_DL, why="one 10 ms frame repeated: no run of MIBs with rising frame numbers; the verifier needs 11 ms")
        return unknown("LTE outside its bands")
    if c in ("wifi_b", "wifi_g", "wifi_n", "wifi_ax", "wifi_a"):
        return _wifi({"wifi_a": "g"}.get(c, c[5:]), e)
    if c == "LoRa":
        if inside(lo, hi, B_ISM9):
            return Expect(True, "verified" if e.get("sf") is None else "confirmed", ("lora_us915",), ("expresslrs_900",), ("lora_us915",), why="no check held in 22T (x410)" if e.get("sf") is None else "header checksum and CRC-16 of a frame")
        return unknown("LoRa outside 902-928 MHz")
    if c in ("NBIoT_915", "5GNR_915"):
        return unknown("a cellular waveform in 902-928 MHz: the records of the band do not try it")
    if c == "smart_meter":
        return Expect(True, "confirmed", METERS, ("ism900_fhss_beacon_a", "lora_us915", "zwave_908", "zwave_lr_912", "wifi_halow_80211ah", "uhf_rfid_gen2_reader_900"), ("ism_900_generic",), (),
                      why="maker unknown: any meter id is accepted, and none is owed")
    if c == "LTE_POWDER":
        return Expect(True, "verified", ("lte_downlink", "lte_m"), ("nr_fr1_dl", "nbiot"), CELL_DL, why="0.7 s of LTE in 2496-2690 MHz; no MIB passed in 22T")
    if c == "NR_POWDER":
        return Expect(True, "candidate", ("nr_fr1_dl",), ("lte_downlink", "lte_m", "nbiot"), NR_DL, why="the verifier needs 8 MHz of band, the recording has 7.69")
    if c == "LTE_CBRS":
        return Expect(True, "candidate", ("lte_downlink", "lte_m"), ("nr_fr1_dl",), ("cbrs_3550",), why="6.7 ms; the record of the band tries NR only")
    raise KeyError(c)


CLASSES = ("BPSK", "QPSK", "16QAM", "OFDM", "ZC", "METADATA", "Broadband_FM", "Narrowband_FM", "Bluetooth", "802_11ax", "5G_Downlink", "LTE", "wifi_b", "wifi_g",
           "wifi_n", "wifi_ax", "wifi_a", "LoRa", "SSM", "SSM_hopped", "Zigbee_915", "NBIoT_915", "5GNR_915", "smart_meter", "noise", "LTE_POWDER", "NR_POWDER", "LTE_CBRS", *DRONES, *RFC, "wifi_cut")


def link_of(waveform: str, label: str) -> str | None:
    """The drone link a label speaks for (its variant names the generation or the maker); None for one that names none. DroneID says OcuSync, not which."""
    from tools.drone_truth import link_of as named
    return named(waveform, label)


def judge(x: Expect, level: str, waveform: str, entry: str, label: str) -> str:
    """One label against one expectation. At verified and confirmed the waveform id decides; below, the record (`entry`, "A|B" ties: any of them)."""
    if level == "detected" or label in ("", "signal"):
        return "open"
    entries = [s for s in entry.replace(";", "|").split("|") if s]
    if level == "candidate":
        if x.known and any(s in x.entries for s in entries):
            return "guess right"
        if x.extra.get("ambient") and not any(s == "drone_link_ofdm" or s == "expresslrs_2g4" or s == "analog_video_fpv" for s in entries):
            return "ambient"
        return "band" if entries and all(s in x.band for s in entries) else "wrong guess"
    if "link" in x.extra:
        k = link_of(waveform, label)
        if k is not None and k != x.extra["link"] and not (k == "OcuSync, any" and x.extra["link"].startswith("OcuSync")):
            return "wrong hard" if level == "confirmed" else "wrong soft"
        if waveform in x.extra["ambient"] and waveform not in x.right:
            return "ambient"
    if x.known and waveform in x.right:
        return "hard right" if level == "confirmed" else "soft right"
    if x.known and waveform in x.kin:
        return "kin"
    return "wrong hard" if level == "confirmed" else "wrong soft"
