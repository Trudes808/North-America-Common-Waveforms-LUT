"""wifi_eht_80211be: RL-SIG, LENGTH mod 3 = 0, U-SIG CRC-4, PHY version 0 (a UHR version-1 U-SIG is not EHT)."""
import numpy as np

from nacw.core.wifi import tx

from tests._wifi_cases import case_of, stages

WID = "wifi_eht_80211be"


def test_eht_confirms_and_reports_colour():
    rng = np.random.default_rng(9)
    v, d = stages(WID, case_of([tx.eht_mu_ppdu(4, rng=rng, bss_color=44, txop=i) for i in range(6)], 5975e6))
    assert v.verified and d.ok and d.fields["bss_colors"] == {44: 6}
    v, d = stages(WID, case_of([tx.eht_mu_ppdu(4, rng=rng, bss_color=44) for _ in range(12)], 5975e6))      # equal signalling fields: one check
    assert v.verified and not d.ok and d.integrity_bits == 4.0


def test_uhr_version_and_he_are_not_eht():
    rng = np.random.default_rng(10)
    v, _ = stages(WID, case_of([tx.eht_mu_ppdu(4, rng=rng, version=1) for _ in range(6)], 5975e6))
    assert not v.verified
    v, _ = stages(WID, case_of([tx.he_su_ppdu(4, rng=rng) for _ in range(6)], 5975e6))
    assert not v.verified
