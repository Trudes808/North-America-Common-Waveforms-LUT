"""wifi_awdl_apple: the AWDL action header (checked on air), FCS-checked; TLV values (host names) are not kept."""
import numpy as np

from nacw.core.wifi import tx
from nacw.synth.waveforms import wifi_awdl_apple as syn

from tests._wifi_cases import case_of, stages

WID = "wifi_awdl_apple"


def test_awdl_frames_confirm_without_keeping_tlv_values():
    rng = np.random.default_rng(13)
    fr = [syn.awdl_frame("02:00:00:00:00:0a", s, rng) for s in (0, 3)]
    v, d = stages(WID, case_of([tx.nonht_ppdu(f, 6, 5) for f in fr], 5745e6))
    assert v.verified and d.ok and d.fields["awdl_subtypes"] == {0: 1, 3: 1}
    assert d.fields["awdl_versions"] == {"1.0": 2} and set(d.fields["awdl_tlv_types"]) == {4, 5, 6, 7, 18}
    assert "none at 802.11" in d.encryption


def test_ordinary_action_frames_are_not_awdl():
    rng = np.random.default_rng(14)
    f = bytearray(syn.awdl_frame("02:00:00:00:00:0a", 0, rng))
    f[16:22] = bytes.fromhex("001122334455")                  # another BSSID
    f = bytes(f[:-4]) + tx.crc32(bytes(f[:-4]))
    v, _ = stages(WID, case_of([tx.nonht_ppdu(f, 6, 5)] * 2, 5745e6))
    assert not v.verified
