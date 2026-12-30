"""IEEE 802.11 reference sequences: L-STF, L-LTF, pilots and their polarity, the data scrambler, Barker-11 and the
802.11b self-synchronising scrambler.

Sources (catalog records `wifi_ofdm_80211ag` and `wifi_80211b_dsss`, docs/catalog/05_wifi_bt_154_drones.yaml, taken
there from gr-ieee802-11; checks run on 2026-12-19, see tests/engines/test_seq.py):

* L-STF: S(k) = sqrt(13/6) (1 + j) c_k on k = -24..24 step 4, c = [-24:+1, -20:-1, -16:+1, -12:-1, -8:-1, -4:+1,
  +4:-1, +8:-1, +12:+1, +16:+1, +20:+1, +24:+1]; 10 periods of 16 samples at 20 MSps.
* L-LTF: L(-26..26) (53 values, DC 0); 32-sample GI2 + two 64-sample long symbols.
  Time-domain scaling is the IEEE 802.11 Annex I one: x[n] = (1/64) sum_k S(k) exp(j 2 pi k n / 64). The first 17
  samples of both fields agree with the published Annex I tables to their 3 decimals (a second, independent source).
* Pilots: bins -21, -7, 7, 21 with base values (1, 1, 1, -1), multiplied by p_n; p_0 .. p_126 from the catalog. The
  catalog list equals the scrambler sequence below from the all-ones state with 0 -> +1, 1 -> -1, which is how 802.11
  17.3.5.10 defines it, and that sequence equals the published 127-bit sequence of 17.3.5.5 (three-way agreement).
* Data scrambler x^7 + x^4 + 1 (frame synchronous, 127-periodic): state is a 7-bit integer as in gr-ieee802-11
  (bit 6 = the oldest register stage x7, bit 3 = x4); each step: b = bit6 XOR bit3, output b, state = (state << 1 | b)
  & 0x7F. Seeds 1..127; the receiver recovers the state from the first 7 SERVICE bits (`scrambler_state`).
* Barker-11: +1 -1 +1 +1 -1 +1 +1 +1 -1 -1 -1, first chip first.
* 802.11b scrambler: self-synchronising, G(z) = z^-7 + z^-4 + 1 (catalog): s[n] = d[n] XOR s[n-4] XOR s[n-7];
  descrambler d[n] = s[n] XOR s[n-4] XOR s[n-7]. The standard's preamble seeds are marked unverified in the catalog and
  are not included (the descrambler does not need them).
* Clocked variants (catalog): the 10 and 5 MHz channels use the same 64-point sequences at 10 / 5 MSps.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from ._cache import host_ints, ns, on_xp, readonly
from ..backend import xp_of

LSTF_C = {-24: 1, -20: -1, -16: 1, -12: -1, -8: -1, -4: 1, 4: -1, 8: -1, 12: 1, 16: 1, 20: 1, 24: 1}
LLTF_VALUES = (1, 1, -1, -1, 1, 1, -1, 1, -1, 1, 1, 1, 1, 1, 1, -1, -1, 1, 1, -1, 1, -1, 1, 1, 1, 1, 0,
               1, -1, -1, 1, 1, -1, 1, -1, 1, -1, -1, -1, -1, -1, 1, 1, -1, -1, 1, -1, 1, -1, 1, 1, 1, 1)   # k = -26..26
PILOT_POLARITY = readonly(np.array(
    [1, 1, 1, 1, -1, -1, -1, 1, -1, -1, -1, -1, 1, 1, -1, 1, -1, -1, 1, 1, -1, 1, 1, -1, 1, 1, 1, 1, 1, 1, -1, 1,
     1, 1, -1, 1, 1, -1, -1, 1, 1, 1, -1, 1, -1, -1, -1, 1, -1, 1, -1, -1, 1, -1, -1, 1, 1, 1, 1, 1, -1, -1, 1, 1,
     -1, -1, 1, -1, 1, -1, 1, 1, -1, -1, -1, 1, 1, -1, -1, -1, -1, 1, -1, -1, 1, -1, 1, 1, 1, 1, -1, 1, -1, 1, -1, 1,
     -1, -1, -1, -1, -1, 1, -1, 1, 1, -1, 1, -1, 1, 1, 1, -1, -1, 1, -1, -1, -1, 1, 1, 1, -1, -1, -1, -1, -1, -1, -1],
    dtype=np.int8))
PILOT_BINS = readonly(np.array([-21, -7, 7, 21], dtype=np.int64))
PILOT_BASE = readonly(np.array([1, 1, 1, -1], dtype=np.float32))
DATA_BINS = readonly(np.array([k for k in range(-26, 27) if k != 0 and k not in (-21, -7, 7, 21)], dtype=np.int64))
USED_BINS = readonly(np.array([k for k in range(-26, 27) if k != 0], dtype=np.int64))
BARKER11 = readonly(np.array([1, -1, 1, 1, -1, 1, 1, 1, -1, -1, -1], dtype=np.float32))
NFFT, CP = 64, 16


# ------------------------------------------------------------------------------------------------- preamble
@lru_cache(maxsize=1)
def _lstf_freq() -> np.ndarray:
    S = np.zeros(NFFT, dtype=np.complex128)
    for k, c in LSTF_C.items():
        S[k % NFFT] = np.sqrt(13.0 / 6.0) * (1 + 1j) * c
    return readonly(S.astype(np.complex64))


@lru_cache(maxsize=1)
def _lltf_freq() -> np.ndarray:
    L = np.zeros(NFFT, dtype=np.float32)
    for i, v in enumerate(LLTF_VALUES):
        L[(i - 26) % NFFT] = v
    return readonly(L)


@lru_cache(maxsize=1)
def _times():
    s = np.fft.ifft(_lstf_freq().astype(np.complex128))          # (1/64) sum, Annex I scaling
    stf = np.tile(s, 3)[:160]
    l = np.fft.ifft(_lltf_freq().astype(np.complex128))
    ltf = np.concatenate([l[32:], l, l])
    return readonly(stf.astype(np.complex64)), readonly(ltf.astype(np.complex64)), readonly(l.astype(np.complex64))


def lstf_freq(xp=None):
    """L-STF frequency-domain values, (64,) complex64 in FFT order (bin k at index k mod 64)."""
    return on_xp(_lstf_freq(), xp, "wifi_lstf_f")


def lltf_freq(xp=None):
    """L-LTF frequency-domain values, (64,) float32 in FFT order."""
    return on_xp(_lltf_freq(), xp, "wifi_lltf_f")


def lstf_time(xp=None):
    """L-STF, (160,) complex64: 10 periods of 16 samples (8 us at 20 MSps), Annex I scaling, no edge window."""
    return on_xp(_times()[0], xp, "wifi_lstf_t")


def lltf_time(xp=None):
    """L-LTF, (160,) complex64: GI2 (the last 32 samples of the long symbol) + 2 long symbols."""
    return on_xp(_times()[1], xp, "wifi_lltf_t")


def ltf_symbol(xp=None):
    """One 64-sample long training symbol, (64,) complex64."""
    return on_xp(_times()[2], xp, "wifi_ltf_sym")


LTF_SYMBOL = _times()[2]


def pilots(n_sym: int, first: int = 0, xp=None, rotate: bool = False):
    """Pilot values of n_sym consecutive OFDM symbols starting at polarity index `first` (p_0 is the L-SIG
    symbol): (n_sym, 4) float32 = p_{(first + i) mod 127} x (1, 1, 1, -1) on PILOT_BINS. `rotate`: the DATA symbols of
    HT and VHT, one stream, 20 MHz: in symbol i the four values are turned by i places, so pilot j has base value
    (i + j) mod 4 (802.11-2020 19.3.11.10, 21.3.10.10)."""
    idx = (int(first) + np.arange(int(n_sym))) % 127
    turn = (np.arange(int(n_sym))[:, None] * int(rotate) + np.arange(4)) % 4
    v = (PILOT_POLARITY[idx].astype(np.float32)[:, None] * PILOT_BASE[turn]).astype(np.float32)
    X = ns(xp)
    return v if X is np else X.asarray(v)


def legacy_numerology(bw_mhz: int = 20) -> dict:
    """Non-HT OFDM numerology for 20 / 10 / 5 MHz channels (catalog clocked_variants and common_layers.wifi_mac
    timing): sample rate, FFT 64, CP 16, subcarrier spacing, durations of the preamble fields, SIFS and slot."""
    table = {20: (20e6, 16e-6, 9e-6), 10: (10e6, 32e-6, 13e-6), 5: (5e6, 64e-6, 21e-6)}
    if int(bw_mhz) not in table:
        raise ValueError("bw_mhz must be 20, 10 or 5")
    fs, sifs, slot = table[int(bw_mhz)]
    return {"bw_mhz": int(bw_mhz), "fs": fs, "nfft": NFFT, "cp": CP, "scs": fs / NFFT, "t_sym": 80 / fs,
            "gi_s": CP / fs, "stf_period_s": 16 / fs, "ltf_period_s": 64 / fs, "stf_s": 160 / fs, "ltf_s": 160 / fs,
            "lsig_s": 80 / fs, "preamble_s": 320 / fs, "sifs_s": sifs, "slot_s": slot}


# ------------------------------------------------------------------------------------------------- scramblers
@lru_cache(maxsize=1)
def _scrambler_table() -> np.ndarray:
    """(128, 127) uint8: the 127-periodic output sequence from every 7-bit state (state 0 gives zeros)."""
    T = np.zeros((128, 127), dtype=np.uint8)
    for seed in range(1, 128):
        st = seed
        for i in range(127):
            b = ((st >> 6) ^ (st >> 3)) & 1
            T[seed, i] = b
            st = ((st << 1) & 0x7E) | b
    return readonly(T)


def scrambler_sequence(seed, n: int, xp=None):
    """802.11 OFDM scrambler output from `seed` (int 0..127 or an array of seeds) -> (..., n) uint8."""
    s = host_ints(seed)
    if np.any((s < 0) | (s > 127)):
        raise ValueError("seed is a 7-bit state")
    T = on_xp(_scrambler_table(), xp, "wifi_scr")
    X = ns(xp)
    cols = X.asarray(np.arange(int(n)) % 127)
    rows = X.asarray(s)
    return T[rows[..., None], cols] if s.ndim else T[int(s)][cols]


def scrambler_state(bits7):
    """Scrambler state after it has produced the 7 bits `bits7` (..., 7) (first produced first): the receiver's
    state after the first 7 SERVICE bits, which are scrambled zeros. Returns (...,) int64 in the namespace of
    `bits7`; continue with `scrambler_sequence(state, n)` for the following bits."""
    X = xp_of(bits7)
    b = X.asarray(bits7).astype(X.int64)
    w = X.asarray(1 << np.arange(6, -1, -1, dtype=np.int64))
    return (b * w).sum(axis=-1)


def descramble_ofdm(bits):
    """Descramble an 802.11 OFDM DATA field (..., n) whose first 7 bits are the scrambled SERVICE zeros: returns
    (..., n) uint8 with the first 7 bits zero, and the recovered state (...,)."""
    X = xp_of(bits)
    b = X.asarray(bits).astype(X.uint8)
    state = scrambler_state(b[..., :7])
    n = b.shape[-1]
    T = on_xp(_scrambler_table(), X, "wifi_scr")
    cols = X.asarray(np.arange(max(n - 7, 0)) % 127)
    seqs = T[state[..., None], cols]
    out = X.zeros_like(b)
    out[..., 7:] = b[..., 7:] ^ seqs
    return out, state


def barker11(xp=None):
    """Barker-11 chips (11,) float32 (+-1), first chip first."""
    return on_xp(BARKER11, xp, "barker11")


def scramble_selfsync(bits, state: int = 0):
    """802.11b scrambler s[n] = d[n] ^ s[n-4] ^ s[n-7] over the last axis of `bits` (..., n). `state` = the 7
    previous scrambled bits as an int, bit 0 = s[-1] (most recent) .. bit 6 = s[-7]. For synthesis (a loop over
    blocks of 4 bits)."""
    X = xp_of(bits)
    d = X.asarray(bits).astype(X.uint8)
    n = d.shape[-1]
    pre = np.array([(int(state) >> (6 - i)) & 1 for i in range(7)], dtype=np.uint8)   # s[-7] .. s[-1]
    s = X.zeros(d.shape[:-1] + (n + 7,), dtype=X.uint8)
    s[..., :7] = X.asarray(pre)
    for i in range(0, n, 4):
        m = min(4, n - i)
        s[..., 7 + i: 7 + i + m] = d[..., i: i + m] ^ s[..., 3 + i: 3 + i + m] ^ s[..., i: i + m]
    return s[..., 7:]


def descramble_selfsync(bits, state=None):
    """802.11b descrambler d[n] = s[n] ^ s[n-4] ^ s[n-7] (feed-forward, any namespace). `state` as in
    `scramble_selfsync`; None assumes zeros, so the first 7 outputs are unreliable."""
    X = xp_of(bits)
    s = X.asarray(bits).astype(X.uint8)
    pre = np.zeros(7, np.uint8) if state is None else np.array([(int(state) >> (6 - i)) & 1 for i in range(7)],
                                                                dtype=np.uint8)
    full = X.concatenate([X.broadcast_to(X.asarray(pre), s.shape[:-1] + (7,)), s], axis=-1)
    return (full[..., 7:] ^ full[..., 3:-4] ^ full[..., :-7]).astype(X.uint8)
