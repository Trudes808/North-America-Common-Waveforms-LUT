"""wifi_vht_80211ac: VHT-SIG-A (BPSK then QBPSK, CRC-8); the DATA field is not read (encryption 'not read')."""
import numpy as np

from nacw.core.types import Payload
from nacw.core.wifi import tx

from tests._wifi_cases import case_of, stages

WID = "wifi_vht_80211ac"


def test_sig_fields_and_confirmation():
    rng = np.random.default_rng(6)
    ppdus = [tx.vht_ppdu(8, mcs=m, rng=rng, group_id=0, partial_aid=0x123) for m in (1, 5, 8)]
    v, d = stages(WID, case_of(ppdus, 5180e6))
    assert v.verified and d.ok and d.integrity_bits == 24.0
    assert d.fields["mcs_su"] == {1: 1, 5: 1, 8: 1} and d.fields["n_partial_aids"] == 1
    assert d.payload == Payload.UNKNOWN and d.encryption.startswith("not read") and d.depth == "D3"
    v, d = stages(WID, case_of([ppdus[0]] * 6, 5180e6))                                        # equal signalling fields: one check
    assert v.verified and not d.ok and d.integrity_bits == 8.0


def test_ht_is_not_vht():
    b = tx.beacon("00:11:22:33:44:55", "X", 36)
    v, _ = stages(WID, case_of([tx.ht_ppdu(b, 1)] * 4, 5180e6))
    assert not v.verified and v.measurements["in_class"] == 0
