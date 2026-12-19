"""Reference-sequence generators shared by the stage-2 verifiers and the stage-3 demodulators.

    from nacw.core.seq import lfsr, zc, gold, lte, nr, wifi, atsc

* `lfsr`: linear recurrences, Fibonacci and Galois LFSRs, m-sequences, whitening.
* `zc`: Zadoff-Chu sequences.
* `gold`: the 3GPP length-31 Gold sequence c(n) (batched over c_init) and its QPSK mapping.
* `lte`: PSS, SSS (all 504 identities), CRS values and positions, PBCH scrambling, grid helpers, numerology.
* `nr`: PSS, SSS (all 1008 identities), PBCH DM-RS values and positions, the SS/PBCH-block grid, numerology.
* `wifi`: L-STF, L-LTF, pilots and polarity, the 802.11 scrambler, Barker-11, the 802.11b self-synchronising scrambler.
* `atsc`: segment sync, PN511, PN63, the field-sync segment, 8-VSB constants.

Every table is built once on the host (cached, read-only) and handed out in the caller's namespace (`xp=None` is
NumPy; pass `cupy` or an array). Device copies are cached per device and shared: do not modify them in place.
Identities may be scalars or integer arrays (an array gives a leading batch axis). Each module's docstring names its
sources; tests/engines/test_seq.py checks every sequence against a property the standard promises or a second source.
"""
from . import atsc, gold, lfsr, lte, nr, wifi, zc  # noqa: F401
