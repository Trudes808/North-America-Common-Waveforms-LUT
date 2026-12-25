"""ACARS: the block check, what one block is worth, the same keying without ACARS in it, and that nobody is named."""
from __future__ import annotations

import numpy as np

from nacw.core import registry
from nacw.core.dsp import acars
from nacw.core.types import Level, Payload
from nacw.pipeline.confidence import ladder
from nacw.synth.waveforms import acars_vhf as sy
from nacw.synth.waveforms._base import Case, add_noise, emission

V, D = registry.verifier("acars_vhf"), registry.demodulator("acars_vhf")
FS = 50e3


def _send(chars, snr=20.0, seed=0, carrier=0.0):
    bits = np.concatenate([np.ones(160, dtype=int), [(c >> i) & 1 for c in chars for i in range(8)], [1] * 4])
    a = 1 + 0.8 * sy.audio(bits, FS)
    x = np.concatenate([np.zeros(2000), a * np.exp(2j * np.pi * carrier * np.arange(len(a)) / FS), np.zeros(4000)]).astype(np.complex64)
    return Case(add_noise(x, FS, 8e3, snr, np.random.default_rng(seed), 1.3), FS, 131.55e6, 8e3)


def _run(c):
    v = V.verify(emission(c))
    d = D.demod(emission(c), v)
    return v, d, ladder(0.5, v, d)[0]


def test_the_check():
    assert acars.crc(b"123456789") == 0x2189 == sy.block_check(list(b"123456789"))          # CRC-16/KERMIT's check value
    b = sy.block(np.random.default_rng(1), "downlink")
    assert acars.crc(bytes(b[5:-1])) == 0


def test_one_block_confirms_and_one_wrong_bit_does_not():
    for kind in ("downlink", "uplink", "squitter", "general response"):
        b = sy.block(np.random.default_rng(2), kind)
        v, d, lvl = _run(_send(b, carrier=1300.0))
        assert lvl == Level.CONFIRMED and d.fields["kinds"] == {kind: 1} and d.payload == Payload.CLEAR and 24 <= d.integrity_bits
        b[9] ^= 0x05                                                                         # two bits: the parity stays right
        v, d, lvl = _run(_send(b))
        assert lvl == Level.VERIFIED and not d.ok


def test_the_keying_alone_is_nothing():
    """Random characters behind a genuine SYN SYN SOH, and random bits in the same keying."""
    rng = np.random.default_rng(3)
    for k in range(20):
        head = [sy.parity(c) for c in (0x2B, 0x2A, 0x16, 0x16, 0x01)] if k % 2 else []
        v, d, lvl = _run(_send(head + [int(c) for c in rng.integers(0, 256, 90)], seed=k))
        assert lvl < Level.VERIFIED and not d.ok, v.evidence


def test_nobody_is_named():
    b = sy.block(np.random.default_rng(4), "downlink")
    v, d, _ = _run(_send(b))
    text = "".join(chr(c & 0x7F) for c in b[5:])
    shown = str(d.fields) + d.evidence + v.evidence + str(v.measurements) + str([(e.identity, e.stats) for e in v.events + d.events])
    assert text[2:8] not in shown and text[13:19] not in shown
    v2, _ = registry.verifier("acars_vhf"), None
    from nacw.pipeline.cascade import run_stages
    v3, _ = run_stages("acars_vhf", emission(_send(b)))
    assert "_blocks" not in v3.handoff
