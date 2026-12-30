"""A reference 802.11 OFDM transmitter for the test transmitters (nacw/synth/waveforms/wifi_*.py): PPDUs of the
five OFDM generations at 20 MSps on one 20 MHz channel, unit power per OFDM field.

    x = nonht_ppdu(psdu_bytes, rate_mbps=6, seed=93)            # complete PPDU, decodable to the FCS
    x = ht_ppdu(psdu_bytes, mcs=3, seed=17, aggregation=False)  # HT-mixed, one stream, BCC, 20 MHz, decodable
    x = vht_ppdu(n_data=12, mcs=4)                               # legacy preamble, VHT-SIG-A (CRC-8), VHT-SIG-B, data tones
    x = he_su_ppdu(n_data=10, bss_color=33)                      # RL-SIG, HE-SIG-A (CRC-4), HE-STF / LTF, 256-tone data
    x = eht_mu_ppdu(n_data=8, bss_color=12)                      # RL-SIG, U-SIG (CRC-4, version 0), EHT-SIG, data

The transmit chain is written from the standard's order of operations (scramble, tail, BCC, puncture, interleave,
map, pilots, IFFT, cyclic prefix) with the encoders of nacw.core.fec.convcode (checked against gr-ieee802-11 and
cloud9477 transcriptions) and the sequences of nacw.core.seq.wifi; the receiver (nacw.core.wifi.ppdu / psdu) uses
the inverse maps and a Viterbi decoder, so the round trip checks the two against each other, and the real
captures check both against the air (see the phase report).

Field constants:
  * HT-LTF (20 MHz, one stream): {1, 1, L-LTF(-26..26), -1, -1} on tones -28..28 (802.11-2020 19.3.9.4.6; the
    +-27 / +-28 signs are checked on air by the receiver's HT channel estimate, see psdu.py). HT-STF = L-STF.
  * HT / VHT data pilots (one stream, 20 MHz): (1, 1, 1, -1) on -21, -7, 7, 21, turned by a place a
    symbol, times p_{n+3} (HT) / p_{n+4} (VHT, after VHT-SIG-B) (19.3.11.10, 21.3.10.10); SIG symbols after L-SIG use p_1, p_2, ...
  * L-SIG / RL-SIG of HE and EHT PPDUs carry (-1, -1, -1, 1) on tones -28, -27, 27, 28 (27.3.11.5); HE-SIG-A and
    U-SIG use the 52 HT data tones, the HT 20 MHz interleaver and pilots p_n.
  * The HE / EHT data portion (HE-STF, HE-LTF, data at 78.125 kHz) is filled with random QPSK on the 242-tone RU
    at the right durations: the receivers here stop at the signalling fields, so it only has to occupy the time
    the L-SIG LENGTH announces.
"""
from __future__ import annotations

import math

import numpy as np

from ..dsp import qam
from ..fec import convcode as cc
from ..seq import wifi as wseq
from . import lsig, sig

FS = 20e6
NFFT = 64
DATA48 = np.asarray(wseq.DATA_BINS)
DATA52 = np.array([k for k in range(-28, 29) if k not in (0, -21, -7, 7, 21)], dtype=np.int64)
PILOT_BINS = np.asarray(wseq.PILOT_BINS)
PILOT_BASE = np.array([1, 1, 1, -1], dtype=np.float32)
HE_EXTRA_BINS = np.array([-28, -27, 27, 28])
HE_EXTRA_VALUES = np.array([-1, -1, -1, 1], dtype=np.float32)
SCHEME = {1: "bpsk", 2: "qpsk", 4: "16qam", 6: "64qam", 8: "256qam"}
HT_MOD = ((1, 1, 2), (2, 1, 2), (2, 3, 4), (4, 1, 2), (4, 3, 4), (6, 2, 3), (6, 3, 4), (6, 5, 6))   # MCS % 8


def _ifft_symbol(X: np.ndarray, cp: int = 16) -> np.ndarray:
    """Frequency values (nfft,) in FFT order -> one time symbol with its cyclic prefix (IFFT scaled 1/nfft, the
    Annex I scaling of the preamble sequences, so every 64-point field has the same mean power)."""
    x = np.fft.ifft(X)
    return np.concatenate([x[-cp:], x]).astype(np.complex64) if cp else x.astype(np.complex64)


def _grid(values: np.ndarray, bins: np.ndarray, nfft: int = NFFT) -> np.ndarray:
    X = np.zeros(nfft, dtype=np.complex128)
    X[np.asarray(bins) % nfft] = values
    return X


def _pilots(n: int, turn: int = 0) -> np.ndarray:
    """p_n x (1, 1, 1, -1); `turn`: the DATA symbol's number in HT and VHT, whose base values turn by a place a symbol."""
    return wseq.PILOT_POLARITY[n % 127] * np.roll(PILOT_BASE, -turn)


def legacy_preamble() -> np.ndarray:
    return np.concatenate([wseq.lstf_time(), wseq.lltf_time()]).astype(np.complex64)


def sig_symbol(coded48: np.ndarray, pol_index: int, qbpsk: bool = False, extra: bool = False) -> np.ndarray:
    """One 48-tone signalling symbol (L-SIG, RL-SIG, HT-SIG, VHT-SIG-A) from 48 interleaved coded bits."""
    d = qam.map_qbpsk(coded48) if qbpsk else qam.map_bits(coded48, "bpsk", "ieee80211")
    X = _grid(d, DATA48) + _grid(_pilots(pol_index), PILOT_BINS)
    if extra:
        X += _grid(HE_EXTRA_VALUES, HE_EXTRA_BINS)
    return _ifft_symbol(X)


def sig52_symbols(bits52: np.ndarray, first_pol: int) -> np.ndarray:
    """HE-SIG-A / U-SIG: 52 bits, one BCC block -> two BPSK symbols on the 52 HT data tones."""
    coded = cc.bcc_encode(bits52[None].astype(np.uint8))[0]                 # 104
    out = []
    for s in range(2):
        c = cc.ht_interleave(coded[52 * s: 52 * (s + 1)][None], 1, 1)[0]
        X = _grid(qam.map_bits(c, "bpsk", "ieee80211"), DATA52) + _grid(_pilots(first_pol + s), PILOT_BINS)
        out.append(_ifft_symbol(X))
    return np.concatenate(out)


def lsig_symbol(rate_mbps: int, length: int, extra: bool = False) -> np.ndarray:
    b = lsig.lsig_pack(rate_mbps, length)
    return sig_symbol(cc.encode_lsig_bits(b), 0, extra=extra)


def bytes_to_bits(b: bytes) -> np.ndarray:
    return np.unpackbits(np.frombuffer(bytes(b), dtype=np.uint8), bitorder="little").astype(np.uint8)


def _data_bits(psdu: bytes, n_dbps: int, seed: int) -> tuple[np.ndarray, int]:
    """SERVICE + PSDU + tail + pad, scrambled from `seed`, tail zeroed after scrambling. Returns (bits, n_sym)."""
    pb = bytes_to_bits(psdu)
    n_sym = int(math.ceil((16 + len(pb) + 6) / n_dbps))
    n = n_sym * n_dbps
    bits = np.zeros(n, dtype=np.uint8)
    bits[16: 16 + len(pb)] = pb
    scr = np.asarray(wseq.scrambler_sequence(int(seed), n))
    bits ^= scr
    bits[16 + len(pb): 16 + len(pb) + 6] = 0
    return bits, n_sym


def nonht_ppdu(psdu: bytes, rate_mbps: int = 6, seed: int = 0x5D) -> np.ndarray:
    """A complete non-HT PPDU (L-STF, L-LTF, L-SIG, DATA) carrying `psdu` (MAC header + body + FCS)."""
    nb, num, den = lsig.RATE_MODULATION[int(rate_mbps)]
    n_dbps = lsig.n_dbps_of(rate_mbps)
    n_cbps = 48 * nb
    bits, n_sym = _data_bits(psdu, n_dbps, seed)
    coded = cc.puncture(cc.bcc_encode(bits[None]), f"{num}/{den}")[0]
    inter = cc.wifi_interleave(coded[None], n_cbps, nb)[0].reshape(n_sym, n_cbps)
    syms = []
    for i in range(n_sym):
        d = qam.map_bits(inter[i], SCHEME[nb], "ieee80211")
        syms.append(_ifft_symbol(_grid(d, DATA48) + _grid(_pilots(1 + i), PILOT_BINS)))
    return np.concatenate([legacy_preamble(), lsig_symbol(rate_mbps, len(psdu))] + syms).astype(np.complex64)


def _spoofed_length(txtime_us: float, m: int) -> int:
    return int(math.ceil((txtime_us - 20) / 4.0) * 3 - 3 - m)


def ht_ltf_values() -> np.ndarray:
    """HT-LTF on tones -28..28 (57 values incl. DC 0)."""
    l = np.array(wseq.LLTF_VALUES, dtype=np.float32)
    return np.concatenate([[1, 1], l, [-1, -1]]).astype(np.float32)


def _ht_ltf_symbol() -> np.ndarray:
    v = ht_ltf_values()
    return _ifft_symbol(_grid(v, np.arange(-28, 29)))


def ht_n_dbps(mcs: int) -> int:
    nb, num, den = HT_MOD[mcs % 8]
    return 52 * nb * num // den


def ht_ppdu(psdu: bytes, mcs: int = 0, seed: int = 0x2B, aggregation: bool = False, short_gi: bool = False) -> np.ndarray:
    """HT-mixed PPDU, one spatial stream (MCS 0-7), BCC, 20 MHz, no STBC: legacy preamble, L-SIG (6 Mbps, spoofed
    LENGTH), HT-SIG (QBPSK x2, CRC-8), HT-STF, one HT-LTF, DATA with the HT interleaver and pilots p_{n+3}."""
    if not 0 <= mcs <= 7:
        raise ValueError("one spatial stream: MCS 0-7")
    nb, num, den = HT_MOD[mcs]
    n_dbps = ht_n_dbps(mcs)
    bits, n_sym = _data_bits(psdu, n_dbps, seed)
    coded = cc.puncture(cc.bcc_encode(bits[None]), f"{num}/{den}")[0]
    inter = cc.ht_interleave(coded[None], nb, 1)[0].reshape(n_sym, 52 * nb)
    cp = 8 if short_gi else 16
    syms = []
    for i in range(n_sym):
        d = qam.map_bits(inter[i], SCHEME[nb], "ieee80211")
        syms.append(_ifft_symbol(_grid(d, DATA52) + _grid(_pilots(3 + i, i), PILOT_BINS), cp))
    t_sym = 3.6 if short_gi else 4.0
    txtime = 20 + 8 + 4 + 4 + (math.ceil(n_sym * t_sym / 4.0) * 4 if short_gi else 4 * n_sym)
    L = _spoofed_length(txtime, 0)
    htsig = sig.htsig_pack(mcs, len(psdu), aggregation=int(aggregation), short_gi=int(short_gi))
    coded_sig = cc.encode_sig2_bits(htsig)
    pre = [legacy_preamble(), lsig_symbol(6, L), sig_symbol(coded_sig[:48], 1, qbpsk=True),
           sig_symbol(coded_sig[48:], 2, qbpsk=True), _ifft_symbol(np.fft.fft(wseq.lstf_time()[:64]), 16),
           _ht_ltf_symbol()]
    return np.concatenate(pre + syms).astype(np.complex64)


def _random_data_symbols(rng, n: int, first_pol: int, bins=DATA52) -> list:
    out = []
    for i in range(n):
        d = qam.map_bits(rng.integers(0, 2, 2 * len(bins), dtype=np.uint8), "qpsk", "ieee80211")
        out.append(_ifft_symbol(_grid(d, bins) + _grid(_pilots(first_pol + i, i), PILOT_BINS)))
    return out


def vht_ppdu(n_data: int = 10, mcs: int = 0, rng=None, group_id: int = 63, partial_aid: int = 0x15A,
             txop_ps_not_allowed: int = 0) -> np.ndarray:
    """VHT SU PPDU at 20 MHz: legacy preamble, L-SIG (6 Mbps, LENGTH mod 3 = 0), VHT-SIG-A (BPSK, QBPSK, CRC-8),
    VHT-STF, one VHT-LTF, VHT-SIG-B (one BPSK symbol, random bits) and `n_data` data symbols (random QPSK)."""
    rng = rng or np.random.default_rng(0)
    txtime = 20 + 8 + 4 + 4 + 4 + 4 * n_data
    L = _spoofed_length(txtime, 0)
    a = sig.vhtsiga_pack(0, mcs=mcs, nsts=1, group_id=group_id, partial_aid=partial_aid,
                         txop_ps_not_allowed=txop_ps_not_allowed)
    coded = cc.encode_sig2_bits(a)
    sigb = _random_data_symbols(rng, 1, 3)
    pre = [legacy_preamble(), lsig_symbol(6, L), sig_symbol(coded[:48], 1), sig_symbol(coded[48:], 2, qbpsk=True),
           _ifft_symbol(np.fft.fft(wseq.lstf_time()[:64]), 16), _ht_ltf_symbol()]
    return np.concatenate(pre + sigb + _random_data_symbols(rng, n_data, 4)).astype(np.complex64)


# ------------------------------------------------------------------------------------------ HE / EHT
HE_RU242 = np.array([k for k in range(-122, 123) if abs(k) >= 2], dtype=np.int64)
_HE_SCALE = math.sqrt((52 / 64 ** 2) / (len(HE_RU242) / 256 ** 2))      # same mean power as a 64-point field


def _he_symbols(rng, n: int, cp: int, every: int = 1) -> list:
    out = []
    bins = HE_RU242[HE_RU242 % every == 0]
    for _ in range(n):
        d = qam.map_bits(rng.integers(0, 2, 2 * len(bins), dtype=np.uint8), "qpsk", "ieee80211")
        X = _grid(d, bins, 256) * math.sqrt(len(HE_RU242) / len(bins))
        out.append((_ifft_symbol(X, cp) * _HE_SCALE).astype(np.complex64))
    return out


def he_siga_bits(*, mcs: int = 3, bss_color: int = 1, txop: int = 127, ul_dl: int = 0, gi_ltf: int = 1,
                 coding: int = 0, spatial_reuse: int = 0, doppler: int = 0) -> np.ndarray:
    """HE SU HE-SIG-A (52 bits) with both reserved bits 1, CRC-4 and zero tail."""
    b = sig.hesiga_su_pack(format=1, beam_change=1, ul_dl=ul_dl, mcs=mcs, dcm=0, bss_color=bss_color,
                           reserved_a1b14=1, spatial_reuse=spatial_reuse, bw=0, gi_ltf=gi_ltf, nsts=0, txop=txop,
                           coding=coding, ldpc_extra=0, stbc=0, beamformed=0, pre_fec_padding=1,
                           pe_disambiguity=0, reserved_a2b14=1, doppler=doppler)
    from .ppdu import sig_crc4
    b = np.asarray(b, dtype=np.uint8).copy()
    b[sig.CRC4_SLICE] = np.asarray(sig_crc4(b[None, :42]))[0]
    return b


def usig_bits(*, bss_color: int = 1, txop: int = 127, ul_dl: int = 0, ppdu_type: int = 1, eht_sig_mcs: int = 0,
              n_eht_sig: int = 0, version: int = 0) -> np.ndarray:
    """EHT MU U-SIG (52 bits): PHY version, BW 20 MHz, disregard ones, validate bits 1, CRC-4, zero tail."""
    b = sig.usig_pack(phy_version=version, bw=0, ul_dl=ul_dl, bss_color=bss_color, txop=txop, disregard_u1=31,
                      validate_u1b25=1, ppdu_type=ppdu_type, validate_u2b2=1, punctured_channel_info=0,
                      validate_u2b8=1, eht_sig_mcs=eht_sig_mcs, n_eht_sig_symbols=n_eht_sig)
    from .ppdu import sig_crc4
    b = np.asarray(b, dtype=np.uint8).copy()
    b[sig.CRC4_SLICE] = np.asarray(sig_crc4(b[None, :42]))[0]
    return b


def he_su_ppdu(n_data: int = 8, rng=None, **siga) -> np.ndarray:
    """HE SU PPDU at 20 MHz: legacy preamble, L-SIG and RL-SIG (6 Mbps, LENGTH mod 3 = 1), HE-SIG-A (CRC-4),
    HE-STF (4 us), one 2x HE-LTF (6.4 + 1.6 us), `n_data` data symbols of 12.8 + 1.6 us (random)."""
    rng = rng or np.random.default_rng(0)
    he_part = [x for x in _he_symbols(rng, 1, 0, every=16)][0][:80]          # 0.8 us periodic, 4 us
    he_stf = np.tile(he_part[:16], 5)
    he_ltf = _he_symbols(rng, 1, 32, every=2)[0][:160]
    data = _he_symbols(rng, n_data, 32)
    n_samp = 80 + 160 + 288 * n_data
    txtime = 20 + 4 + 8 + n_samp / 20.0
    L = _spoofed_length(txtime, 2)
    lsym = lsig_symbol(6, L, extra=True)
    pre = [legacy_preamble(), lsym, lsym, sig52_symbols(he_siga_bits(**siga), 2), he_stf, he_ltf]
    return np.concatenate(pre + data).astype(np.complex64)


def eht_mu_ppdu(n_data: int = 6, rng=None, n_eht_sig: int = 1, **usig) -> np.ndarray:
    """EHT MU PPDU at 20 MHz: L-SIG and RL-SIG (LENGTH mod 3 = 0), U-SIG (CRC-4, version 0), `n_eht_sig` EHT-SIG
    symbols (random BPSK), EHT-STF, one EHT-LTF, `n_data` data symbols (random)."""
    rng = rng or np.random.default_rng(0)
    eht_sig = []
    for i in range(n_eht_sig):
        d = qam.map_bits(rng.integers(0, 2, 52, dtype=np.uint8), "bpsk", "ieee80211")
        eht_sig.append(_ifft_symbol(_grid(d, DATA52) + _grid(_pilots(4 + i), PILOT_BINS)))
    stf_part = _he_symbols(rng, 1, 0, every=16)[0][:16]
    stf = np.tile(stf_part, 5)
    ltf = _he_symbols(rng, 1, 32, every=2)[0][:160]
    data = _he_symbols(rng, n_data, 32)
    n_samp = 80 * n_eht_sig + 80 + 160 + 288 * n_data
    txtime = 20 + 4 + 8 + n_samp / 20.0
    L = _spoofed_length(txtime, 0)
    lsym = lsig_symbol(6, L, extra=True)
    u = usig_bits(n_eht_sig=max(n_eht_sig - 1, 0), **usig)
    pre = [legacy_preamble(), lsym, lsym, sig52_symbols(u, 2)] + eht_sig + [stf, ltf]
    return np.concatenate(pre + data).astype(np.complex64)


# ------------------------------------------------------------------------------------------ MAC frames
def crc32(b: bytes) -> bytes:
    import zlib
    return (zlib.crc32(bytes(b)) & 0xFFFFFFFF).to_bytes(4, "little")


def mac_addr(s: str) -> bytes:
    return bytes(int(x, 16) for x in s.split(":"))


def beacon(bssid: str, ssid: str, channel: int, *, tsf_us: int = 0, interval_tu: int = 100, privacy: bool = True,
           country: str = "US", rsn: bool = True, seq: int = 0, extra_elements: bytes = b"") -> bytes:
    """A beacon MPDU with FCS: SSID, rates, DS channel, TIM, country, RSN (CCMP-128 + PSK / SAE) elements."""
    a = mac_addr(bssid)
    hdr = bytes([0x80, 0x00, 0x00, 0x00]) + b"\xff" * 6 + a + a + (seq << 4).to_bytes(2, "little")
    cap = 0x0001 | (0x0010 if privacy else 0)
    body = tsf_us.to_bytes(8, "little") + interval_tu.to_bytes(2, "little") + cap.to_bytes(2, "little")
    s = ssid.encode()
    body += bytes([0, len(s)]) + s
    body += bytes([1, 8, 0x8C, 0x12, 0x98, 0x24, 0xB0, 0x48, 0x60, 0x6C])
    body += bytes([3, 1, channel])
    body += bytes([5, 4, 0, 1, 0, 0])
    body += bytes([7, 6]) + country.encode()[:2] + b"\x20" + bytes([36, 4, 23])
    if rsn:
        body += bytes([48, 24, 1, 0, 0x00, 0x0F, 0xAC, 4, 1, 0, 0x00, 0x0F, 0xAC, 4, 2, 0, 0x00, 0x0F, 0xAC, 2,
                       0x00, 0x0F, 0xAC, 8, 0x8C, 0x00])
    body += extra_elements
    f = hdr + body
    return f + crc32(f)


def data_frame(bssid: str, sta: str, payload_len: int, rng, *, protected: bool = True, seq: int = 0) -> bytes:
    """A QoS data MPDU to the AP with a random (encrypted-looking) body and FCS; with `protected` the body starts
    with a CCMP header (Ext IV, key id 0)."""
    fc = 0x88 | (0x01 << 8) | ((0x40 << 8) if protected else 0)
    hdr = fc.to_bytes(2, "little") + b"\x2c\x00" + mac_addr(bssid) + mac_addr(sta) + mac_addr(bssid)
    hdr += (seq << 4).to_bytes(2, "little") + b"\x00\x00"
    body = b""
    if protected:
        pn = int(rng.integers(1, 1 << 30))
        body = bytes([pn & 0xFF, (pn >> 8) & 0xFF, 0, 0x20, (pn >> 16) & 0xFF, (pn >> 24) & 0xFF, 0, 0])
    body += bytes(rng.integers(0, 256, payload_len, dtype=np.uint8).tolist())
    f = hdr + body
    return f + crc32(f)


def ack_frame(ra: str) -> bytes:
    f = bytes([0xD4, 0x00, 0x00, 0x00]) + mac_addr(ra)
    return f + crc32(f)


def ampdu(mpdus: list) -> bytes:
    """A-MPDU of HT MPDUs: per subframe a 4-octet delimiter (length in bits 4-15, CRC-8 over bits 0-15 sent c7
    first, signature 0x4E) + the MPDU, padded to 4 octets except the last."""
    out = b""
    for i, m in enumerate(mpdus):
        n = len(m)
        d01 = (n & 0xFFF) << 4
        bits = np.array([(d01 >> k) & 1 for k in range(16)], dtype=np.uint8)
        crc = np.asarray(sig.crc8_sig(bits[None]))[0]                    # c7 first
        crc_byte = int(sum(int(crc[k]) << k for k in range(8)))         # transmitted LSB-first: c7 in bit 0
        out += bytes([d01 & 0xFF, d01 >> 8, crc_byte, 0x4E]) + m
        if i < len(mpdus) - 1:
            out += b"\x00" * ((-len(out)) % 4)
    return out


__all__ = ["FS", "legacy_preamble", "nonht_ppdu", "ht_ppdu", "vht_ppdu", "he_su_ppdu", "eht_mu_ppdu",
           "he_siga_bits", "usig_bits", "beacon", "data_frame", "ack_frame", "ampdu", "crc32", "mac_addr",
           "ht_ltf_values", "ht_n_dbps", "bytes_to_bits", "lsig_symbol"]


def scene(ppdus: list, rng, gap_us=(30.0, 400.0), lead_us: float = 50.0, levels_db=(0.0, 0.0)) -> tuple:
    """PPDUs one after another with random gaps (contention: tens to hundreds of microseconds) and random levels
    (dB, per PPDU), at 20 MSps. Returns (x complex64, start sample of every PPDU)."""
    starts, pos = [], int(lead_us * 20)
    for p in ppdus:
        starts.append(pos)
        pos += len(p) + int(rng.uniform(*gap_us) * 20)
    x = np.zeros(pos + 400, dtype=np.complex64)
    for s, p in zip(starts, ppdus):
        g = 10 ** (rng.uniform(*levels_db) / 20)
        x[s: s + len(p)] += (g * p).astype(np.complex64)
    return x, starts


def random_mac(rng, local: bool = True) -> str:
    b = [int(v) for v in rng.integers(0, 256, 6)]
    if local:
        b[0] = (b[0] & 0xFC) | 0x02
    return ":".join(f"{v:02x}" for v in b)
