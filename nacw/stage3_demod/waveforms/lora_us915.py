"""LoRa CSS: the LoRa forward error correction read back from the dechirped symbols -> explicit header (length, coding
rate, CRC flag), the payload CRC-16 when the whole frame is in the record, and, for a packet whose start is not (a record
that begins inside a packet), the Hamming parity of its codewords under every symbol-offset / coding-rate / block hypothesis.

Stage-3 demodulator. It takes the packets the verifier found (stage2_verify/waveforms/lora_us915.py: BW, SF, symbol
grid, frame sync) and, without searching again, reads:

  framed packet (preamble + sync word + SFD found): the symbols from the data start; header block (8 symbols, SF-2 bits,
      CR 4/8) -> 4 Hamming parity bits per codeword that holds as received + the 5-bit header checksum -> payload length,
      CR, CRC flag; the payload blocks (4 + CR symbols, SF bits, SF-2 with low-data-rate optimisation) -> CR parity bits
      per codeword; when the frame ends inside the record, de-whitening and the payload CRC-16 (16 bits).
  unframed packet (a run of data symbols only): values = argmax - delta for every delta in 0..2^SF-1, CR in 4/5..4/8,
      block start in 0..3+CR: the hypothesis with the most parity bits net of its codewords (log2 C(tried, passed)),
      then net of log2 of the hypotheses tried.

Codewords count uncorrected; the all-zero and all-one words (a constant symbol run) and blocks of identical symbols are
neither tried nor counted. A packet's check: c = parity bits of the codewords that hold, net of log2 C(codewords tried,
held), + 5 for a header checksum that holds, + 16 for a payload CRC that holds, tried at m hypotheses (1 for a framed
packet: its data start is fixed by the preamble and SFD before any check is read; 2^SF x 26 symbol-offset / CR / block
hypotheses for an unframed one).

Integrity, the joint form (phase 6B, nacw/stage3_demod/base.py joint_from): every packet was LOCATED by the verifier (a
run of dechirped windows at one BW / SF / grid, its own term p = the gamma tail of its window p-values, the packet event's
log10_p), so a packet whose own check reaches the floor (c - log2 m >= JOINT_MIN_CHECK_BITS = 16) is worth
c - log2 m - log2 p, and k of them sum net of log2 C(N, k), N the verifier's windows (sum over BW x SF x 8 grid offsets of
W^2). A packet below the floor counts c - log2 m alone, net of log2 C(packets tried, n) (integrity_from). Under the second
null (a genuine preamble and sync word followed by symbols that are not LoRa coding) the sync is no evidence and the
floor bounds a credited packet at 2^-16 per located packet (tests/test_joint_payload_lora.py). What one packet is worth:
a complete framed packet at SF7 CR 4/5 with PL 10 and CRC: header block 5 codewords x 4 parity bits + checksum 5 + 24
payload codewords (20 payload and 4 CRC nibbles) x 1 bit + CRC 16 = 65 bits of check at m = 1, far above the floor; the
header checksum and the CRC alone are 21.
The OTA tail packet (unframed, 87 codewords at CR 4/5): 87 - log2(128 x 26) = 75.3. Each adds -log2 p of its symbol run
(thousands of bits at 20 dB: the run's bound, as the verifier's), minus log2 C(N, k). Events (phase 5F): one per packet
with c - log2 m >= MIN_PACKET_BITS, bits = c, log10_p = the verifier's packet term, stats["check_tries"] = m; search =
{"tried": packets tried, "windows": N}.

What is read in the clear: the PHY header (payload length, coding rate, CRC flag), the sync word (network type: 0x34
LoRaWAN, 0x12 private, 0x2B Meshtastic), BW / SF / LDRO, and for a LoRaWAN frame whose CRC holds the MHDR message type.
Payload bytes are not retained. Payload state: LoRaWAN data frames carry an AES-128 FRMPayload by definition (the
message type says so); any other LoRa payload has no encryption indicator in the PHY -> unknown.

Sources: gr-lora_sdr (EPFL) lib/fft_demod_impl.cc, gray_mapping_impl.cc, deinterleaver_impl.cc, hamming_dec_impl.cc,
header_decoder_impl.cc, dewhitening_impl.cc, crc_verif_impl.cc; the catalog record lora_us915 (whitening sequence, header
checksum generator from rtl_433 lora.c); LoRaWAN 1.0.4 (MHDR).
"""
from __future__ import annotations

import math

import numpy as np

from ...core.backend import to_host, xp_of
from ...core.dsp import css
from ...core.dsp import fsk_rows as fr
from ...core.events import span_event
from ...core.fec import lora as lc
from ...core.types import DemodResult, Payload
from ...stage2_verify.waveforms import lora_us915 as s2
from ..base import Demodulator, integrity_bits, integrity_from, usable_handoff  # noqa: F401

WAVEFORM_ID = s2.WAVEFORM_ID
MIN_PACKET_BITS = 8.0
MTYPES = {0: "join-request", 1: "join-accept", 2: "unconfirmed data up", 3: "unconfirmed data down",
          4: "confirmed data up", 5: "confirmed data down", 6: "rejoin-request", 7: "proprietary"}


def _log2_comb(n: int, k: int) -> float:
    return (math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)) / math.log(2)


def _log2_fact_table(n: int, xp):
    """log2(k!) for k = 0..n on the device (lgamma on the host once, small)."""
    return xp.asarray(np.array([math.lgamma(k + 1) / math.log(2) for k in range(n + 1)]))


TIMING_SHARE_WINDOWS = 24                 # data windows that score a symbol-timing hypothesis
MAX_DATA_SYMBOLS = 8 + 768                # longest explicit-header frame read (PL 255 at SF7, CR 4/8)
FRAC_MIN = 0.1                            # a preamble fraction (bins) under this is not corrected


def _parabolic(P, xp):
    """Fractional peak position (bins) of every folded spectrum (n, M): parabolic interpolation around the argmax."""
    M = P.shape[-1]
    i = xp.argmax(P, axis=-1)
    r = xp.arange(P.shape[0])
    a, b, c = P[r, (i - 1) % M].astype(xp.float64), P[r, i].astype(xp.float64), P[r, (i + 1) % M].astype(xp.float64)
    den = a - 2 * b + c
    return xp.clip(0.5 * (a - c) / xp.where(xp.abs(den) > 0, den, 1.0), -0.5, 0.5)


def _shares(z, sf, starts, rows, ref=None):
    xp = xp_of(z)
    P = css.folded_spectra(z, sf, starts, rows, ref=ref)
    return xp.max(P, axis=-1) / xp.maximum(xp.sum(P, axis=-1), 1e-30)


def _framed_batch(state: dict, ps: list[dict], bw: float, sf: int) -> np.ndarray:
    """Every framed packet of one (bw, sf) in one device pass: symbol timing to the chip, the one-symbol ambiguity settled
    by the SFD, the preamble's fractional bin, the data symbols, the sync word, the header (5 codewords, checksum), the
    payload codewords of each coding rate and the payload CRC-16 of complete frames. Returns (n, 14) int64 on the host:
    the one transfer (module docstring); on the device the (14, n) device array, which decode_batch fetches with the
    other groups'."""
    xp = state["xp"]
    z = state["z"][bw]
    nz = state["nz"][bw]
    M = 1 << sf
    N = css.OS * M
    n = len(ps)
    low = s2.ldro(sf, bw)
    sf_app = sf - 2 if low else sf
    meta = np.array([[p["row"], p["frame"]["data_start"], p["frame"]["preamble_start"], p["frame"]["preamble_windows"]]
                     for p in ps], dtype=np.int64)
    avail_h = np.maximum((nz[meta[:, 0]] - meta[:, 1] - N // 2) // N, 0)
    L = int(min(max(int(avail_h.max()), 8), MAX_DATA_SYMBOLS))
    rows = xp.asarray(meta[:, 0])
    ds0 = xp.asarray(meta[:, 1])
    prs = xp.asarray(meta[:, 2])
    npw = xp.asarray(meta[:, 3])
    avail = xp.asarray(np.minimum(avail_h, L))
    ar = xp.arange(n)
    # 1. timing: N/64 steps over +-N/8, then one-chip steps around the best
    K = TIMING_SHARE_WINDOWS
    kmask = xp.arange(K)[None, None, :] < xp.minimum(avail, K)[:, None, None]

    def score(taus):                                                       # taus (n, T) -> (n, T)
        T = taus.shape[1]
        st = ds0[:, None, None] + taus[:, :, None] + N * xp.arange(K, dtype=xp.int64)[None, None, :]
        sh = _shares(z, sf, st.reshape(-1), xp.repeat(rows, T * K)).reshape(n, T, K)
        return xp.where(kmask, sh, 0).sum(axis=2) / xp.maximum(xp.minimum(avail, K), 1)[:, None]
    cstep = max(css.OS, N // 64)
    coarse = xp.broadcast_to(xp.arange(-(N // 8), N // 8 + 1, cstep, dtype=xp.int64)[None, :], (n, 2 * (N // 8) // cstep + 1))
    t0 = coarse[ar, xp.argmax(score(coarse), axis=1)]
    fine = t0[:, None] + xp.arange(-cstep, cstep + 1, css.OS, dtype=xp.int64)[None, :]
    tau = fine[ar, xp.argmax(score(fine), axis=1)]
    # 2. the data start ambiguous by one symbol: the two full SFD down-chirps lie 2.25 and 1.25 symbols before it
    kk = xp.arange(-1, 2, dtype=xp.int64)
    c = ds0[:, None] + tau[:, None] + kk[None, :] * N                       # (n, 3)
    st = xp.stack([c - 2 * N - N // 4, c - N - N // 4], axis=2)            # (n, 3, 2)
    sh = _shares(z, sf, st.reshape(-1), xp.repeat(rows, 6), ref=css.base_upchirp_ref(sf, xp)).reshape(n, 3, 2).sum(axis=2)
    sh = xp.where(st[:, :, 0] >= 0, sh, -1.0)
    tau = tau + kk[xp.argmax(sh, axis=1)] * N
    ds = ds0 + tau
    # 3. the preamble's fractional bin (carrier and timing) on the same grid
    m8 = xp.arange(8, dtype=xp.int64)[None, :]
    pst = prs[:, None] + tau[:, None] + N * m8
    pval = (m8 < npw[:, None]) & (pst >= 0)
    Pp = css.folded_spectra(z, sf, xp.clip(pst, 0, None).reshape(-1), xp.repeat(rows, 8))
    frb = xp.nanmedian(xp.where(pval, _parabolic(Pp, xp).reshape(n, 8), xp.nan), axis=1)
    frac = xp.where(xp.abs(frb) > FRAC_MIN, xp.nan_to_num(frb), 0.0)
    # 4. data symbols and preamble bin with the fraction removed
    dst = ds[:, None] + N * xp.arange(L, dtype=xp.int64)[None, :]
    am, _ = css.window_scores(css.folded_spectra(z, sf, dst.reshape(-1), xp.repeat(rows, L),
                                                 ref=css.base_downchirp(sf, xp, xp.repeat(frac, L))))
    am = am.reshape(n, L)
    amp, _ = css.window_scores(css.folded_spectra(z, sf, xp.clip(pst, 0, None).reshape(-1), xp.repeat(rows, 8),
                                                  ref=css.base_downchirp(sf, xp, xp.repeat(frac, 8))))
    amp = amp.reshape(n, 8)
    eq = (amp[:, :, None] == amp[:, None, :]) & pval[:, None, :] & pval[:, :, None]
    pre = amp[ar, xp.argmax(eq.sum(axis=2), axis=1)]
    # 5. sync word: 4.25 and 3.25 symbols before the data, 8 x nibble bins from the preamble bin
    sst = xp.stack([ds - 4 * N - N // 4, ds - 3 * N - N // 4], axis=1)
    ams, lps = css.window_scores(css.folded_spectra(z, sf, xp.clip(sst, 0, None).reshape(-1), xp.repeat(rows, 2),
                                                    ref=css.base_downchirp(sf, xp, xp.repeat(frac, 2))))
    s1 = (ams.reshape(n, 2)[:, 0] - pre) % M
    s2b = (ams.reshape(n, 2)[:, 1] - pre) % M
    sw_ok = (s1 % 8 == 0) & (s2b % 8 == 0) & (lps.reshape(n, 2).max(axis=1) <= s2.HIT_LOG10_P) & (sst[:, 0] >= 0)
    sync = xp.where(sw_ok, ((s1 // 8) << 4) | (s2b // 8), -1)
    # 6. header block: 8 symbols at SF-2 bits, CR 4/8
    hv = lc.rx_values(am[:, :8], pre[:, None], sf, True)
    cw = lc.deinterleave(hv, sf - 2, 8)                                    # (n, sf-2, 8)
    held = lc.hamming_ok(cw, 4)
    same = xp.all(hv == hv[:, :1], axis=1)
    counted = ~lc.constant_word(cw) & ~same[:, None]
    nib = lc.nibbles(cw)                                                    # (n, sf-2)
    pl = (nib[:, 0] << 4) | nib[:, 1]
    cr = nib[:, 2] >> 1
    crc_on = nib[:, 2] & 1
    chk = ((nib[:, 3] & 1) << 4) | nib[:, 4]
    hdr_ok = held[:, :5].all(axis=1) & (chk == lc.header_checksum_array(nib[:, 0], nib[:, 1], nib[:, 2])) & \
        (cr >= 1) & (cr <= 4) & (pl > 0) & (avail >= 8)
    tried = counted.sum(axis=1)
    ok = (held & counted).sum(axis=1)
    pbits = 4 * ok
    # 7. payload blocks, per coding rate
    num = 2 * pl - sf + 7 + 4 * crc_on
    n_sym = xp.maximum(0, -((-num) // (sf - 2 * int(low)))) * (4 + cr)
    n_read = xp.minimum(n_sym, avail - 8)
    complete = hdr_ok & (8 + n_sym <= avail)
    n_hdr_pay = sf - 2 - 5                                                   # payload nibbles in the header block
    PLmax = 255
    nib_all = xp.zeros((n, max(2 * (PLmax + 2), n_hdr_pay + (L // 5 + 1) * sf_app)), dtype=xp.int64)
    if n_hdr_pay > 0:
        nib_all[:, :n_hdr_pay] = nib[:, 5:]
    for c_ in (1, 2, 3, 4):
        sel = hdr_ok & (cr == c_)
        Lc = 4 + c_
        nb = max((L - 8) // Lc, 0)
        if nb == 0:
            continue
        g = lc.rx_values(am[:, 8: 8 + nb * Lc], pre[:, None], sf, low).reshape(n, nb, Lc)
        cwb = lc.deinterleave(g, sf_app, Lc)                                  # (n, nb, sf_app, Lc)
        hb = lc.hamming_ok(cwb, c_)
        bval = xp.arange(nb)[None, :] < (n_read // Lc)[:, None]
        cb = ~lc.constant_word(cwb) & ~xp.all(g == g[..., :1], axis=-1)[..., None] & bval[..., None]
        tried = tried + xp.where(sel, cb.sum(axis=(1, 2)), 0)
        okb = (hb & cb).sum(axis=(1, 2))
        ok = ok + xp.where(sel, okb, 0)
        pbits = pbits + xp.where(sel, c_ * okb, 0)
        nb_nib = lc.nibbles(cwb).reshape(n, nb * sf_app)
        w = min(nb * sf_app, nib_all.shape[1] - n_hdr_pay)
        nib_all[:, n_hdr_pay: n_hdr_pay + w] = xp.where(sel[:, None], nb_nib[:, :w], nib_all[:, n_hdr_pay: n_hdr_pay + w])
    # 8. payload CRC-16 of complete frames (leading zero bytes do not change a zero-init CRC: one product for all lengths)
    nb_bytes = PLmax + 2
    raw = nib_all[:, 0: 2 * nb_bytes: 2] | (nib_all[:, 1: 2 * nb_bytes: 2] << 4)          # (n, nb_bytes)
    wh = xp.asarray(lc.whitening_sequence(nb_bytes).astype(np.int64))
    bi = xp.arange(nb_bytes)[None, :]
    pay = xp.where(bi < pl[:, None], raw ^ wh[None, :], 0)
    plc = xp.clip(pl, 2, nb_bytes - 2)
    # right-align the first PL-2 payload bytes into nb_bytes - 2 columns (zeros in front)
    src = bi[:, : nb_bytes - 2] - (nb_bytes - 2 - (plc - 2))[:, None]
    pref = xp.where(src >= 0, pay[ar[:, None], xp.clip(src, 0, nb_bytes - 1)], 0)
    padded = xp.concatenate([pref, pay[ar, plc - 2][:, None], pay[ar, plc - 1][:, None]], axis=1)
    crc = lc.crc16_lora_batch(padded)
    rx = raw[ar, xp.clip(plc, 0, nb_bytes - 1)] | (raw[ar, xp.clip(plc + 1, 0, nb_bytes - 1)] << 8)
    crc_ok = complete & (crc_on == 1) & (pl >= 2) & (pl + 2 <= nb_bytes) & (crc == rx)
    res = xp.stack([hdr_ok.astype(xp.int64), pl, cr, crc_on, tried, ok, pbits, crc_ok.astype(xp.int64),
                    complete.astype(xp.int64), pay[:, 0], sync, xp.minimum(8 + n_sym, avail), (frac * 1000).astype(xp.int64),
                    tau])
    return res if xp is not np else res.T                                    # 14 ints per packet


def _blind_batch(state: dict, ps: list[dict], bw: float, sf: int) -> np.ndarray:
    """Every unframed packet of one (bw, sf) in one device pass per (coding rate, block start): the run's argmax values
    under every symbol offset delta (the carrier and the -1 of the receive chain unknown without a preamble), Gray-mapped,
    deinterleaved, Hamming parity counted; the best hypothesis by parity bits net of log2 C(tried, held). Returns (n, 6)
    int64/float on the host: net bits x 1000, CR, block start, delta, tried, held."""
    xp = state["xp"]
    M = 1 << sf
    n = len(ps)
    low = s2.ldro(sf, bw)
    sf_app = sf - 2 if low else sf
    am_all = state["am"][(bw, sf)]
    Wmax = am_all.shape[-1]
    meta = np.array([[p["row"], p["g"], p["w0"], p["n"]] for p in ps], dtype=np.int64)
    L = int(meta[:, 3].max())
    md = xp.asarray(meta)
    ar = xp.arange(L, dtype=xp.int64)[None, :]
    A = am_all[md[:, 0:1], md[:, 1:2], xp.clip(md[:, 2:3] + ar, 0, Wmax - 1)]          # (n, L)
    ln = md[:, 3]
    if xp is not np:
        return _blind_gpu(A, ln, sf, sf_app, low)
    lf = _log2_fact_table(L * sf_app + 1, xp)
    best = xp.full(n, -1e30)
    bpar = xp.zeros((n, 5), dtype=xp.int64)
    deltas = xp.arange(M, dtype=xp.int64)
    dstep = max(1, (1 << 24) // max(n * max(L, 1) * sf_app * 8, 1))
    for c_ in (1, 2, 3, 4):
        Lc = 4 + c_
        for a in range(Lc):
            nb = (L - a) // Lc
            if nb < 1:
                continue
            blk = A[:, a: a + nb * Lc].reshape(n, nb, Lc)
            bval = xp.arange(nb)[None, :] < ((ln - a) // Lc)[:, None]
            same = xp.all(blk == blk[..., :1], axis=-1)
            for d0 in range(0, M, dstep):
                dl = deltas[d0: d0 + dstep]
                sv = (blk[:, None, :, :] - dl[None, :, None, None]) % M
                if low:
                    sv = sv // 4
                g = sv ^ (sv >> 1)
                cw = lc.deinterleave(g, sf_app, Lc)                              # (n, D, nb, sf_app, Lc)
                hb = lc.hamming_ok(cw, c_)
                cb = ~lc.constant_word(cw) & (bval & ~same)[:, None, :, None]
                t = cb.sum(axis=(2, 3))
                k = (hb & cb).sum(axis=(2, 3))
                net = c_ * k - (lf[t] - lf[k] - lf[t - k])
                net = xp.where(k > 0, net, -1e30)
                j = xp.argmax(net, axis=1)
                v = net[xp.arange(n), j]
                better = v > best
                best = xp.where(better, v, best)
                cand = xp.stack([xp.full(n, c_), xp.full(n, a), dl[j], t[xp.arange(n), j], k[xp.arange(n), j]], axis=1)
                bpar = xp.where(better[:, None], cand, bpar)
    res = xp.concatenate([xp.round(best * 1000).astype(xp.int64)[:, None], bpar], axis=1)
    return to_host(res)                                                      # the one transfer: 6 numbers per packet


BLIND = tuple((c, a) for c in (1, 2, 3, 4) for a in range(4 + c))            # (CR, block start) in the order _blind_batch tries

_BLIND_SRC = r"""
/* counts of one hypothesis: codewords tried (not constant, blocks of differing symbols) and of these held. A block's Lc
   gray-mapped symbols, each rotated left by its place in the block, hold bit i of codeword r in bit r of word i
   (core.fec.lora.deinterleave), so one XOR checks a parity equation of all its codewords at once. */
template<typename T> __device__ void lora_blind(T& A, long long at, int len, int cr, int start, int delta, int M, int sf, int low, int* t, int* k) {
    const int Lc = 4 + cr;
    const unsigned int full = (1u << sf) - 1u;
    *t = 0; *k = 0;
    for (int b = 0; start + (b + 1) * Lc <= len; ++b) {
        unsigned int w[8], any = 0u, all = full;
        bool same = true;
        const int s0 = (int)A[at + start + b * Lc];
        for (int i = 0; i < Lc; ++i) {
            const int a = (int)A[at + start + b * Lc + i];
            same = same && a == s0;
            unsigned int s = (unsigned int)((a - delta + M) & (M - 1));
            if (low) s >>= 2;
            unsigned int g = s ^ (s >> 1);
            const int q = i % sf;
            g = ((g << q) | (g >> (sf - q))) & full;
            w[i] = g; any |= g; all &= g;
        }
        if (same) continue;
        const unsigned int c = any & ~all;                /* neither all zero nor all one */
        unsigned int bad;
        if (cr == 1) bad = w[0] ^ w[1] ^ w[2] ^ w[3] ^ w[4];
        else {
            bad = (w[0] ^ w[1] ^ w[2] ^ w[4]) | (w[1] ^ w[2] ^ w[3] ^ w[5]);
            if (cr >= 3) bad |= w[0] ^ w[1] ^ w[3] ^ w[6];
            if (cr >= 4) bad |= w[0] ^ w[2] ^ w[3] ^ w[7];
        }
        *t += __popc(c); *k += __popc(c & ~bad);
    }
}
"""


def _blind_gpu(A, ln, sf: int, sf_app: int, low: bool):
    """_blind_batch's search on the device: every (packet, hypothesis) counted by one thread, the first best by its net bits
    (the same float64 expression), its counts read again: (6, n) device array."""
    import cupy as cp
    n, L = A.shape
    M, H = 1 << sf, len(BLIND)
    lf = _log2_fact_table(L * sf_app + 1, cp)
    hyp = fr.device_const(("lora blind",), lambda: np.array(BLIND, dtype=np.int64).T.reshape(-1).copy())
    net = cp.empty((n, H * M), dtype=cp.float64)
    fr.kernel("lora_blind", "raw int64 A, raw int64 ln, raw int64 hyp, raw float64 lf, int64 L, int32 H, int32 M, int32 sf, int32 low", "float64 y", """
        const long long p = i / ((long long)H * M), r = i - p * H * M, h = r / M;
        int t, k;
        const int cr = (int)hyp[h];
        lora_blind(A, p * L, (int)ln[p], cr, (int)hyp[H + h], (int)(r - h * M), M, sf, low, &t, &k);
        y = k > 0 ? (double)(cr * k) - (lf[t] - lf[k] - lf[t - k]) : -1e30;""", _BLIND_SRC)(
        cp.ascontiguousarray(A), ln, hyp, lf, L, H, M, sf_app, int(low), net)
    j = cp.argmax(net, axis=1).astype(cp.int64)
    out = cp.empty((n, 6), dtype=cp.int64)
    fr.kernel("lora_blind_of", "raw int64 A, raw int64 ln, raw int64 hyp, raw int64 j, raw float64 net, int64 L, int32 H, int32 M, int32 sf, int32 low",
              "int64 y", """
        const long long p = i / 6, r = j[p], h = r / M, q = i - 6 * p;
        const double v = net[p * H * M + r];
        y = 0;
        if (q == 0) y = (long long)rint((v > -1e30 ? v : -1e30) * 1000.0);
        else if (v > -1e30) {
            int t, k;
            lora_blind(A, p * L, (int)ln[p], (int)hyp[h], (int)hyp[H + h], (int)(r - h * M), M, sf, low, &t, &k);
            y = q == 1 ? hyp[h] : q == 2 ? hyp[H + h] : q == 3 ? r - h * M : q == 4 ? t : k;
        }""", _BLIND_SRC)(cp.ascontiguousarray(A), ln, hyp, j, net, L, H, M, sf_app, int(low), out)
    return out.T


def decode_batch(state: dict, packets_rows: list[list[dict]], max_packets: int = 32) -> list[list[dict]]:
    """Stage 3 of a batch: every packet of every row (at most max_packets per row, best bound first), framed ones and
    unframed ones each batched per (bw, sf) on the device. Returns per row the per-packet results (host dicts of a few
    numbers: the checks that held and what they are worth)."""
    groups_f: dict = {}
    groups_b: dict = {}
    out: list[list[dict]] = [[] for _ in packets_rows]
    for r, ps in enumerate(packets_rows):
        for k, p in enumerate(ps[:max_packets]):
            res = {"row": r, "k": k, "bw": p["bw"], "sf": p["sf"], "preamble": p["frame"].get("preamble", 0),
                   "sync_word": p["frame"].get("sync_word"), "t0": p["t0"], "t1": p["t1"], "log10_p": float(p["log10_p"])}
            out[r].append(res)
            key = (p["bw"], p["sf"])
            (groups_f if p["frame"].get("data_start") is not None else groups_b).setdefault(key, []).append((p, res))
    got = [_framed_batch(state, [p for p, _ in items], *key) for key, items in groups_f.items()]
    got += [_blind_batch(state, [p for p, _ in items], *key) for key, items in groups_b.items()]
    if state["xp"] is not np:
        got = [v.T for v in fr.fetch(*got)]                                  # one transfer for the call
    for (bw, sf), items in groups_f.items():
        rows = got.pop(0)
        for (p, res), v in zip(items, rows):
            hdr, pl, cr, crc_on, tried, ok, pbits, crc_ok, complete, mhdr, sync, nsym, frac_m, tau = (int(x) for x in v)
            res.update(framed=True, header_ok=bool(hdr), cw_tried=tried, cw_held=ok, parity_bits=float(pbits),
                       crc_ok=(bool(crc_ok) if (hdr and complete and crc_on) else None), complete=bool(complete), hyps=1,
                       symbols=nsym, frac_bin=frac_m / 1000.0, timing_offset_samples=tau)
            if sync >= 0:
                res["sync_word"] = sync
            if hdr:
                res.update(payload_len=pl, cr=cr, crc_on=bool(crc_on))
                if crc_ok:
                    res["mhdr"] = mhdr
    for (bw, sf), items in groups_b.items():
        rows = got.pop(0)
        M = 1 << sf
        for (p, res), v in zip(items, rows):
            net_m, cr, a, dl, tried, ok = (int(x) for x in v)
            res.update(framed=False, header_ok=False, crc_ok=None, hyps=M * sum(4 + c for c in (1, 2, 3, 4)))
            if ok > 0:
                res.update(cr=cr, block_start=a, delta=dl, cw_tried=tried, cw_held=ok, parity_bits=float(lc.CHECK_BITS[cr] * ok))
            else:
                res.update(cw_tried=0, cw_held=0, parity_bits=0.0)
    for row in out:
        for res in row:
            res["bits"] = packet_bits(res)
    return out


def packet_bits(r: dict) -> float:
    """Net bits of one packet: parity bits of the codewords that held net of log2 C(tried, held), + 5 for the header
    checksum, + 16 for the payload CRC-16, - log2 of the hypotheses (alignments) tried for the packet."""
    t, k = int(r.get("cw_tried", 0)), int(r.get("cw_held", 0))
    b = (r["parity_bits"] - _log2_comb(t, k)) if k else 0.0
    b += 5.0 if r.get("header_ok") else 0.0
    b += 16.0 if r.get("crc_ok") else 0.0
    return b - math.log2(max(int(r.get("hyps", 1)), 1))


def _result(per: list[dict], f_off: float, fc: float, n_windows: float) -> DemodResult:
    """One emission's DemodResult from its per-packet results (host); n_windows: the verifier's search size N."""
    d = DemodResult(WAVEFORM_ID)
    events = []
    for r in per:
        if r["bits"] >= MIN_PACKET_BITS and r["cw_held"] > 0:
            m = max(int(r["hyps"]), 1)
            checks = {"parity": round(r["parity_bits"], 1), "header_checksum": 5 if r.get("header_ok") else 0,
                      "crc16": 16 if r.get("crc_ok") else 0}
            events.append(span_event(r["t0"], r["t1"], fc + f_off, r["bw"], "LoRa packet", bits=float(r["bits"]) + math.log2(m),
                                     log10_p=float(r["log10_p"]), group=r["k"],
                                     stats={"check_tries": m, "checks": checks, "alignments": m,
                                            "codewords": [int(r["cw_held"]), int(r["cw_tried"])]}))
    d.n_tried = len(per)
    d.n_ok = len(events)
    d.events, d.search = events, {"tried": len(per), "windows": max(float(n_windows), 1.0)}
    d.integrity_bits, ok, d.weak = DEMODULATOR.check_events(events, d.search)
    lead = max(per, key=lambda r: r["bits"]) if per else None
    if lead is not None:
        sw = lead.get("sync_word")
        d.fields.update({"bw_hz": lead["bw"], "sf": lead["sf"], "ldro": s2.ldro(lead["sf"], lead["bw"]),
                         "carrier_offset_hz": round(f_off), "packets": len(per), "packets_checked": len(events),
                         "framed": bool(lead["framed"]), "preamble_symbols": lead["preamble"],
                         "sync_word": (f"0x{sw:02X}" if sw is not None else None),
                         "network": s2.SYNC_WORDS.get(sw) if sw is not None else None,
                         "coding_rate": (f"4/{4 + lead['cr']}" if lead.get("cr") else None),
                         "payload_len": lead.get("payload_len"), "crc_on": lead.get("crc_on"), "crc_ok": lead.get("crc_ok"),
                         "header_ok": bool(lead.get("header_ok")), "codewords_held": int(lead["cw_held"]),
                         "codewords_tried": int(lead["cw_tried"]), "hypotheses": int(lead["hyps"])})
        if lead.get("mhdr") is not None and sw == 0x34:
            d.fields["lorawan_mtype"] = MTYPES[lead["mhdr"] >> 5]
    d.ok = bool(ok)
    if d.ok:
        sw = d.fields.get("sync_word")
        d.variant = f"{lead['bw'] / 1e3:g} kHz SF{lead['sf']}" + (f" sync {sw}" if sw else "")
        lw = d.fields.get("lorawan_mtype")
        if lw and "data" in lw:
            d.payload = Payload.ENCRYPTED
            d.encryption = "LoRaWAN data frame: FRMPayload AES-128 (CTR) by definition of the message type"
        else:
            d.payload = Payload.UNKNOWN
            d.encryption = "not read: the LoRa PHY has no encryption indicator; payload bytes not retained"
        d.depth = "D3" if (lead.get("header_ok") or lw) else "D2"
        d.evidence = (f"LoRa {lead['bw'] / 1e3:g} kHz SF{lead['sf']}: {len(events)}/{len(per)} packet(s) with checks; best "
                      + ("framed" if lead["framed"] else "unframed (no preamble in the record)")
                      + (f", header ok (PL {lead['payload_len']}, CR 4/{4 + lead['cr']}, CRC {'on' if lead['crc_on'] else 'off'})"
                         if lead.get("header_ok") else "")
                      + f", {lead['cw_held']}/{lead['cw_tried']} codewords hold"
                      + (", payload CRC ok" if lead.get("crc_ok") else (", payload CRC fails" if lead.get("crc_ok") is False else ""))
                      + f"; {d.integrity_bits:.1f} integrity bits")
    else:
        d.depth = "D1" if per else ""
        d.evidence = (f"{len(per)} packet(s), none with checks that hold above chance" if per else "no LoRa symbols")
    return d


def demod_batch(x, fs: float, fcs, n_valid=None, handoffs=None) -> list[DemodResult]:
    """Batched stage 3: rows of x ((R, N) or (N,), NumPy or CuPy) at fs, carriers fcs (R,); with the verifier's handoffs
    (one per row, from LoraVerifier.verify_batch, which share one device state) no search is repeated, else
    s2.search_batch runs first. One DemodResult per row."""
    x2 = x if x.ndim == 2 else x[None, :]
    R = x2.shape[0]
    fcs = np.broadcast_to(np.asarray(fcs, dtype=np.float64), (R,))
    st = handoffs[0].get("_state") if handoffs and handoffs[0] is not None else None
    if st is not None and all(h is not None and h.get("_state") is st for h in handoffs):
        packets = [h.get("_packets", []) for h in handoffs]
        srow = [int(h.get("_row", i)) for i, h in enumerate(handoffs)]
    else:
        packets, st = s2.search_batch(x2, fs, n_valid)
        srow = list(range(R))
    per = decode_batch(st, packets)
    return [_result(per[i], float(st["f_off"][srow[i]]), float(fcs[i]), float(st["n"][srow[i]])) for i in range(len(packets))]


def decode_lora(y, fs: float, handoff: dict | None = None, fc: float = 0.0) -> DemodResult:
    """One emission (demod_batch of one row)."""
    return demod_batch(y, fs, [fc], handoffs=[handoff] if handoff is not None and handoff.get("_state") is not None else None)[0]


class Lora(fr.DeviceDemodRows, Demodulator):
    """LoRa CSS: header checksum, Hamming parity, payload CRC-16."""

    waveform_id = WAVEFORM_ID
    name = "LoRa CSS (LoRaWAN US915 and other LoRa in 902-928 MHz)"
    bandwidth_hz = s2.VERIFIER.bandwidth_hz
    oversample = s2.VERIFIER.oversample
    centre_rule = s2.VERIFIER.centre_rule
    min_snr_db = -10.0
    cost = 4.0
    integrity = ("per packet: Hamming parity of every codeword as received (1-4 bits by coding rate, header block 4) net of "
                 "log2 C(tried, held), + 5-bit explicit-header checksum, + payload CRC-16 when the frame ends in the "
                 "record, - log2 of the symbol-offset / CR / block hypotheses of an unframed packet; constant words excluded; "
                 "in the joint form: a packet whose check reaches 16 bits adds its located symbol run's term, net of "
                 "log2 C(N, k) over the verifier's windows")
    open_fields = ("bw_hz", "sf", "ldro", "carrier_offset_hz", "packets", "framed", "preamble_symbols", "sync_word", "network",
                   "coding_rate", "payload_len", "crc_on", "crc_ok", "header_ok", "codewords_held", "codewords_tried",
                   "lorawan_mtype")
    encryption = ("LoRaWAN data frames: FRMPayload AES-128 by definition (message type read from MHDR); other LoRa: no "
                  "indicator in the PHY, payload unknown; payload bytes are never retained")
    sources = s2.VERIFIER.sources + ("gr-lora_sdr (EPFL): deinterleaver, hamming_dec, header_decoder, dewhitening, crc_verif",
                                      "LoRaWAN 1.0.4 MHDR")
    evidence_form = "events"            # one event per packet whose checks hold (bits = c, check_tries = m, log10_p = run term)
    joint_form = True

    stage2 = s2.VERIFIER

    def frames_of(self, batch, hs):
        return decode_batch(batch, [h["_packets"] for h in hs])

    def decode(self, iq, fs, handoff, fc, data):
        if data is None:
            return decode_lora(iq, fs, handoff, fc=fc)
        return _result(data, float(handoff["f_off"]), fc, float(handoff["_state"]["n"][handoff["_row"]]))

    def demod_iq(self, iq, fs, fc, ver=None):
        return self.demod_row(iq, fs, fc, ver)

    def demod_batch(self, x, fs: float, fcs, vers=None, n_valid=None) -> list:
        """Batched stage 3: rows of x at fs around fcs (R,); with the VerifyResults of LoraVerifier.verify_batch on the
        same rows no search is repeated. One DemodResult per row (times relative to the row's start)."""
        hs = [v.handoff if (v is not None and v.verified) else None for v in vers] if vers is not None else None
        if hs is not None and any(h is None for h in hs):
            hs = None
        return demod_batch(x, fs, fcs, n_valid=n_valid, handoffs=hs)


DEMODULATOR = Lora()
