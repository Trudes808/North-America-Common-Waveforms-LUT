"""Copies among words that no check has passed: noise must not make a copy a second word (core.events.alike), in the verifiers that count frames of different content."""
from __future__ import annotations

import numpy as np
import pytest

from nacw.core import registry
from nacw.core.events import alike, distinct
from nacw.core.types import Event


def test_a_copy_with_errors_is_a_copy():
    rng = np.random.default_rng(0)
    a, b = rng.integers(0, 2, (2, 96)).astype(np.uint8)
    noisy = [np.where(rng.random(96) < 0.08, 1 - a, a) for _ in range(20)]
    k = alike([a, *noisy, b, a[:80]])
    assert len(set(k[:21])) == 1 and len(set(k)) == 3
    assert len(set(alike([bytes(np.packbits(x)) for x in (a, *noisy, b)]))) == 2 and alike([]) == []
    assert len(distinct([Event(0, 1, 0, 1, group=g) for g in k])) == 3


def test_random_words_stay_apart():
    words = np.random.default_rng(1).integers(0, 2, (300, 64)).astype(np.uint8)
    assert len(set(alike(list(words)))) == 300


@pytest.mark.parametrize("wid,log10_p,stats", [("zwave_908", -12.0, {}), ("wisun_sun_fsk_900", -12.3, {}), ("landis_gyr_gridstream_900", -12.0, {"fits": True, "head_err": 0}), ("neptune_r900", None, {})])
def test_the_bound_of_noisy_copies_is_the_bound_of_one(wid, log10_p, stats):
    rng = np.random.default_rng(2)
    a = rng.integers(0, 2, 168).astype(np.uint8)
    copies = [a, *(np.where(rng.random(168) < 0.05, 1 - a, a) for _ in range(9))]
    es = [Event(i, i + 0.5, 0.0, 1.0, log10_p=log10_p, group=k, stats=stats) for i, k in enumerate(alike(copies))]
    v = registry.verifier(wid)
    assert v.bound_events(es, {"n": 10 ** 6}) == v.bound_events(es[:1], {"n": 10 ** 6})
