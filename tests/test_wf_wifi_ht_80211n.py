"""wifi_ht_80211n: HT-SIG CRC-8 per PPDU (three to confirm on SIGs alone), FCS of single-stream BCC PSDUs."""
import numpy as np

from nacw.core.wifi import tx

from tests._wifi_cases import case_of, stages

WID = "wifi_ht_80211n"


def test_one_ht_ppdu_verifies_three_sigs_confirm():
    rng = np.random.default_rng(3)
    big = tx.data_frame("00:11:22:33:44:55", "02:00:00:00:00:01", 400, rng)
    v, d = stages(WID, case_of([tx.ht_ppdu(big, 7)], 2437e6, snr_db=12.0))      # MCS 7 does not decode at 12 dB
    assert v.verified and not d.ok and d.integrity_bits == 8.0
    v, d = stages(WID, case_of([tx.ht_ppdu(big, 7)] * 6, 2437e6, snr_db=12.0))                   # equal signalling fields: one check
    assert v.verified and not d.ok and d.integrity_bits == 8.0
    v, d = stages(WID, case_of([tx.ht_ppdu(big + bytes(i), 7) for i in range(3)], 2437e6, snr_db=12.0))
    assert d.ok and d.integrity_bits >= 24 and d.depth == "D3"


def test_single_stream_psdus_confirm_by_fcs_and_report_mcs():
    rng = np.random.default_rng(4)
    f = tx.data_frame("00:11:22:33:44:55", "02:00:00:00:00:01", 200, rng)
    v, d = stages(WID, case_of([tx.ht_ppdu(tx.ampdu([f, f]), 4, 3, aggregation=True), tx.ht_ppdu(f, 2, 5)], 2437e6))
    assert d.ok and d.fields["mpdus_fcs_ok"] == 3 and d.fields["mcs"] == {4: 1, 2: 1} and d.depth == "D4"


def test_vht_is_not_ht():
    rng = np.random.default_rng(5)
    v, _ = stages(WID, case_of([tx.vht_ppdu(10, rng=rng)] * 4, 5180e6))
    assert not v.verified
