"""File mode decodes the Wi-Fi frames inside the detector's boxes (phase 6B round 2).

The non-HT / HT / AWDL / NAN decoders cap the PSDUs decoded per search (ofdm_demod.MAX_PSDUS, 64 for AWDL / NAN); in
file mode the verifier hands the detector boxes on its channel (ofdm_verify.box_spans, Emission.meta["boxes"]) to the
demodulator, which decodes every PSDU inside them and the cap's worth of the others (ofdm_demod.pick_in_spans). Without
boxes (the live loop, a whole-band search) the selection is the old one.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from nacw.core.wifi import ofdm_demod, ofdm_verify, ppdu


def _fe(starts_s, ends_s, rates, lengths):
    h = {"stf_start": np.array([round(a * ppdu.FS) for a in starts_s]), "end": np.array([round(b * ppdu.FS) for b in ends_s])}
    lsig = {"rate_mbps": np.array(rates), "length": np.array(lengths)}
    return SimpleNamespace(host=lambda k: h[k], hval=lambda g, k: {"lsig": lsig}[g][k], lsig=lsig)


def test_box_spans_keep_the_boxes_on_the_channel_in_the_cuts_time():
    boxes = [(1.0, 1.001, 5171e6, 5189e6), (1.0005, 1.002, 5175e6, 5176e6), (2.0, 2.001, 5195e6, 5215e6), (3.0, 3.0002, 5170.0e6, 5170.3e6)]
    assert ofdm_verify.box_spans(boxes, 5180e6, 0.5) == [(0.5, 0.502)]     # the other channel and the edge sliver are out


def test_every_ppdu_inside_a_box_is_decoded_and_the_cap_applies_to_the_rest():
    starts = [0.010, 0.020, 0.030, 0.040, 0.050]
    fe = _fe(starts, [a + 2e-4 for a in starts], [24, 6, 6, 12, 6], [100, 50, 40, 30, 20])
    idx = [0, 1, 2, 3, 4]
    assert ofdm_demod.pick_in_spans(fe, idx, 2) == ofdm_demod._pick(fe, idx, 2) == [4, 2]   # no boxes: the old cap
    spans = [(0.0099, 0.0103), (0.0400, 0.0401)]                                       # boxes over PPDUs 0 and 3
    assert ofdm_demod.in_spans(fe, idx, spans) == [True, False, False, True, False]
    assert ofdm_demod.pick_in_spans(fe, idx, 2, spans) == [0, 3, 4, 2]
    assert ofdm_demod.pick_in_spans(fe, idx, 1, spans, order=lambda f, ix, n: ix[:n]) == [0, 3, 1]
