"""wifi_he_80211ax: RL-SIG, LENGTH mod 3, HE-SIG-A CRC-4 (settled on air); six CRC-4 passes confirm."""
import numpy as np

from nacw.core.wifi import tx

from tests._wifi_cases import case_of, stages

WID = "wifi_he_80211ax"


def test_five_crc4_do_not_confirm_six_do():
    rng = np.random.default_rng(7)
    v, d = stages(WID, case_of([tx.he_su_ppdu(4, rng=rng, bss_color=21, txop=i) for i in range(5)], 5180e6))
    assert v.verified and not d.ok and d.integrity_bits == 20.0
    v, d = stages(WID, case_of([tx.he_su_ppdu(4, rng=rng, bss_color=21, txop=i) for i in range(6)], 5180e6))
    assert d.ok and d.integrity_bits == 24.0 and d.fields["bss_colors"] == {21: 6} and d.variant == "HE_ax"


def test_equal_signalling_fields_are_one_check():
    rng = np.random.default_rng(7)
    v, d = stages(WID, case_of([tx.he_su_ppdu(4, rng=rng, bss_color=21) for _ in range(12)], 5180e6))
    assert v.verified and not d.ok and d.integrity_bits == 4.0 and d.n_ok == 12


def test_eht_is_not_he():
    rng = np.random.default_rng(8)
    v, _ = stages(WID, case_of([tx.eht_mu_ppdu(4, rng=rng) for _ in range(6)], 5975e6))
    assert not v.verified and v.measurements["in_class"] == 0
