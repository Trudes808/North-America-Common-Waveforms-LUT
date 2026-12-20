"""wifi_direct_nan: P2P group-owner beacons (DIRECT- SSID) and NAN frames by their fixed structure, FCS-checked."""
import numpy as np

from nacw.core.wifi import tx
from nacw.synth.waveforms import wifi_direct_nan as syn

from tests._wifi_cases import case_of, stages

WID = "wifi_direct_nan"


def test_p2p_go_beacon_alone_verifies_and_confirms():
    rng = np.random.default_rng(11)
    v, d = stages(WID, case_of([tx.nonht_ppdu(syn.p2p_beacon("02:00:00:00:00:07", "DIRECT-xy-Printer", rng), 6, 9)], 2437e6))
    assert v.verified and v.measurements["matches"] == {"p2p_go": 1}
    assert d.ok and d.fields["ssids"] == ["DIRECT-xy-Printer"] and d.fields["social_channel"]


def test_nan_service_ids():
    rng = np.random.default_rng(12)
    sdf = syn.nan_sdf("02:00:00:00:00:08", "50:6f:9a:01:ab:cd", bytes.fromhex("a1b2c3d4e5f6"), rng)
    v, d = stages(WID, case_of([tx.nonht_ppdu(sdf, 6, 3)], 2437e6))
    assert d.ok and d.fields["nan_service_ids"] == {"a1b2c3d4e5f6": 1}


def test_ordinary_beacons_are_not_p2p():
    b = tx.beacon("00:11:22:33:44:55", "DIRECTV-Guest", 6)
    v, _ = stages(WID, case_of([tx.nonht_ppdu(b, 6, 3)] * 3, 2437e6))
    assert not v.verified
