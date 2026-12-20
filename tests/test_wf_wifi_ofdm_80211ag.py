"""wifi_ofdm_80211ag: non-HT PPDUs verify on their SERVICE field (two needed), confirm on the FCS, and report the
networks' open fields and encryption indicators; later formats on the same channel are not non-HT."""
import numpy as np

from nacw.core.types import Payload
from nacw.core.wifi import tx

from tests._wifi_cases import case_of, stages

WID = "wifi_ofdm_80211ag"


def test_one_ppdu_does_not_verify_two_do():
    b = tx.beacon("00:11:22:33:44:55", "NET-A", 36)
    v, _ = stages(WID, case_of([tx.nonht_ppdu(b, 6, 7)], 5180e6))
    assert not v.verified and v.measurements["passed"] == 1          # 9 SERVICE bits: (1 x 2^-9) > 1e-4
    v, d = stages(WID, case_of([tx.nonht_ppdu(b, 6, 7), tx.nonht_ppdu(b, 6, 9)], 5180e6))
    assert v.verified and d.ok and d.fields["ssids"] == ["NET-A"]


def test_fields_and_encryption_from_the_mpdus():
    rng = np.random.default_rng(1)
    b = tx.beacon("00:11:22:33:44:55", "NET-B", 36)
    d_ = tx.data_frame("00:11:22:33:44:55", "02:00:00:00:00:09", 100, rng, protected=True)
    v, d = stages(WID, case_of([tx.nonht_ppdu(b, 6, 7), tx.nonht_ppdu(d_, 24, 3), tx.nonht_ppdu(d_, 54, 5)], 5180e6))
    assert d.ok and d.integrity_bits >= 3 * 32 - 3
    assert d.payload == Payload.ENCRYPTED and "Protected bit set on 2 of 3" in d.encryption
    assert d.fields["rsn"]["00:11:22:33:44:55"]["pairwise"] == ["CCMP"]
    assert d.fields["countries"] == {"US": 1} and d.depth == "D4"


def test_ht_and_he_ppdus_are_not_non_ht():
    rng = np.random.default_rng(2)
    b = tx.beacon("00:11:22:33:44:55", "NET-C", 6)
    v, _ = stages(WID, case_of([tx.ht_ppdu(b, 0)] * 3 + [tx.he_su_ppdu(5, rng=rng)] * 3, 2437e6))
    assert not v.verified and v.measurements["in_class"] == 0
