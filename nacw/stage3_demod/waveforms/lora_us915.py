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
neither tried nor counted. A packet's bits: parity bits of the codewords that hold, net of log2 C(codewords tried,
held), + 5 for a header checksum that holds, + 16 for a payload CRC that holds, - log2 of its hypotheses. Events (phase
5F): one per packet with at least MIN_PACKET_BITS, bits = its net bits; search = packets tried; check_events: the
integrity form (sum - log2 C(tried, passed)).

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


def symbol_argmax(z, sf: int, starts, frac: float = 0.0):
    """argmax (host ints), log10 p and power of the folded dechirp spectra at `starts`, with a carrier correction of
    `frac` bins. (A coherent one-sample-per-chip dechirp at the better of the two chip phases was tried and decoded fewer
    synthetic frames: 25 / 20 / 15 of 30 at 10 / 0 / -5 dB against 30 / 22 / 17 folded.)"""
    xp = xp_of(z)
    ref = css.base_downchirp(sf, xp, frac) if frac else None
    P = css.folded_spectra(z, sf, starts, ref=ref)
    am, lp = css.window_scores(P)
    return to_host(am).astype(np.int64), to_host(lp).astype(np.float64), P


def fine_offset(P) -> float:
    """Median fractional peak position (bins) of folded spectra (parabolic interpolation)."""
    Ph = to_host(P).astype(np.float64)
    M = Ph.shape[1]
    i = Ph.argmax(axis=1)
    r = np.arange(len(i))
    a, b, c = Ph[r, (i - 1) % M], Ph[r, i], Ph[r, (i + 1) % M]
    d = 0.5 * (a - c) / np.where(np.abs(a - 2 * b + c) > 0, a - 2 * b + c, 1.0)
    return float(np.median(np.clip(d, -0.5, 0.5))) if len(d) else 0.0


def block_checks(g: np.ndarray, sf_app: int, cr: int):
    """One block of 4+cr gray-mapped values -> (nibbles, held mask, counted mask) of its sf_app codewords."""
    cw = lc.deinterleave(g, sf_app, 4 + cr)
    held = lc.hamming_ok(cw, cr)
    counted = ~lc.constant_word(cw)
    if np.all(g == g[0]):                                   # a block of identical symbols: nothing is counted
        counted[:] = False
    return lc.nibbles(cw), held, counted


def _data_timing(z, sf: int, ds: int, k: int) -> int:
    """Offset (samples, within an eighth of a symbol, one-chip steps) of the data grid that maximises the mean peak share
    of k data windows (the frame sync placed it within N/32; this takes it to the chip)."""
    xp = xp_of(z)
    M = 1 << sf
    N = css.OS * M

    def score(taus):
        st = (ds + np.asarray(taus)[:, None] + N * np.arange(k)[None, :]).reshape(-1)
        st = np.clip(st, 0, max(0, z.shape[-1] - N))
        P = css.folded_spectra(z, sf, xp.asarray(st))
        sh = to_host(xp.max(P, axis=-1) / xp.maximum(xp.sum(P, axis=-1), 1e-30)).reshape(len(taus), k)
        return sh.mean(axis=1)
    fine = np.arange(-N // 8, N // 8 + 1, css.OS)
    return int(fine[int(np.argmax(score(fine)))])


def decode_framed(z, p: dict) -> dict:
    """The frame of a packet with SFD: header, payload parity, CRC when complete."""
    sf, bw = p["sf"], p["bw"]
    M = 1 << sf
    N = css.OS * M
    fr = p["frame"]
    ds = int(fr["data_start"])
    n_avail = max(0, (z.shape[-1] - ds - N // 2) // N)
    out = {"framed": True, "header_ok": False, "cw_tried": 0, "cw_held": 0, "parity_bits": 0.0, "crc_ok": None, "hyps": 1}
    if n_avail < 8:
        return out
    # symbol timing to the chip: the offset that concentrates the first data windows best is applied to the preamble
    # windows too, so that a value is still counted from the preamble bin measured on the same grid
    tau = _data_timing(z, sf, ds, min(n_avail, 24))
    # a half-symbol timing error leaves the data start ambiguous by one symbol: the true start has the two full SFD
    # down-chirps 2.25 and 1.25 symbols before it
    xp = xp_of(z)
    best = None
    for k in (-1, 0, 1):
        c = ds + tau + k * N
        st = np.array([c - 2 * N - N // 4, c - N - N // 4])
        if st[0] < 0 or c + N > z.shape[-1]:
            continue
        Pd = css.folded_spectra(z, sf, xp.asarray(st), ref=css.base_upchirp_ref(sf, xp))
        sc = float(to_host(xp.sum(xp.max(Pd, axis=-1) / xp.maximum(xp.sum(Pd, axis=-1), 1e-30))))
        if best is None or sc > best[0]:
            best = (sc, k)
    if best is not None:
        tau += best[1] * N
    ds += tau
    n_avail = max(0, (z.shape[-1] - ds) // N)
    # the preamble's own fractional bin (carrier and timing): the data are dechirped with it removed, so that a symbol
    # value is an integer number of bins from the preamble bin
    n_pre = max(1, int(fr.get("preamble_windows", 1)))
    pre_st = int(fr["preamble_start"]) + tau + N * np.arange(n_pre)
    pre_st = pre_st[pre_st >= 0]
    if len(pre_st) == 0:
        return out
    out["timing_offset_samples"] = int(tau)
    am_pre, _, P_pre = symbol_argmax(z, sf, pre_st)
    frac = fine_offset(P_pre)
    pre = int(np.bincount(am_pre % M).argmax())
    out["frac_bin"] = round(frac, 3)
    starts = ds + N * np.arange(n_avail)
    am, lp, P = symbol_argmax(z, sf, starts, frac if abs(frac) > 0.1 else 0.0)
    if abs(frac) > 0.1:
        am_pre, _, _ = symbol_argmax(z, sf, pre_st, frac)
        pre = int(np.bincount(am_pre % M).argmax())
    # the sync word on the aligned grid: the two symbols 4.25 and 3.25 symbols before the data, 8 x nibble bins from the
    # preamble bin
    st_sync = np.array([ds - 4 * N - N // 4, ds - 3 * N - N // 4])
    if st_sync[0] >= 0:
        am_s, lp_s, _ = symbol_argmax(z, sf, st_sync, frac if abs(frac) > 0.1 else 0.0)
        s1, s2_ = int((am_s[0] - pre) % M), int((am_s[1] - pre) % M)
        if s1 % 8 == 0 and s2_ % 8 == 0 and max(lp_s) <= s2.HIT_LOG10_P:
            out["sync_word"] = ((s1 // 8) << 4) | (s2_ // 8)
    hv = lc.rx_values(am[:8], pre, sf, True)
    nib, held, counted = block_checks(hv, sf - 2, 4)
    out["cw_tried"] += int(counted.sum())
    out["cw_held"] += int((held & counted).sum())
    out["parity_bits"] += 4.0 * int((held & counted).sum())
    hdr = [int(x) for x in nib[: lc.HEADER_NIBBLES]]
    chk = ((hdr[3] & 1) << 4) | hdr[4]
    if bool(held[: lc.HEADER_NIBBLES].all()) and chk == lc.header_checksum(hdr[0], hdr[1], hdr[2]):
        pl, cr, crc_on = (hdr[0] << 4) | hdr[1], hdr[2] >> 1, bool(hdr[2] & 1)
        if 1 <= cr <= 4 and pl > 0:
            out.update(header_ok=True, payload_len=pl, cr=cr, crc_on=crc_on)
    if not out["header_ok"]:
        return out
    cr, pl, crc_on = out["cr"], out["payload_len"], out["crc_on"]
    low = s2.ldro(sf, bw)
    sf_app = sf - 2 if low else sf
    n_sym = lc.n_payload_symbols(pl, sf, cr, crc_on, low)
    nibs = [int(x) for x in nib[lc.HEADER_NIBBLES: sf - 2]]          # payload nibbles of the header block (SF > 7)
    k = 8
    complete = 8 + n_sym <= len(am)
    while k + 4 + cr <= min(len(am), 8 + n_sym):
        g = lc.rx_values(am[k: k + 4 + cr], pre, sf, low)
        nb, held, counted = block_checks(g, sf_app, cr)
        out["cw_tried"] += int(counted.sum())
        out["cw_held"] += int((held & counted).sum())
        out["parity_bits"] += lc.CHECK_BITS[cr] * int((held & counted).sum())
        nibs += [int(x) for x in nb]
        k += 4 + cr
    out["symbols"] = int(min(len(am), 8 + n_sym))
    out["complete"] = bool(complete)
    if complete and crc_on and len(nibs) >= 2 * pl + 4 and pl >= 2:
        raw = bytes(((nibs[2 * i + 1] << 4) | nibs[2 * i]) for i in range(pl + 2))
        wh = lc.whitening_sequence(pl)
        payload = bytes(b ^ int(w) for b, w in zip(raw[:pl], wh))
        rx_crc = raw[pl] | (raw[pl + 1] << 8)
        out["crc_ok"] = bool(lc.crc16_lora(payload) == rx_crc)
        if out["crc_ok"]:
            out["mhdr"] = payload[0]                       # the only payload byte read (LoRaWAN message type)
    return out


def decode_blind(am: np.ndarray, sf: int, bw: float) -> dict:
    """An unframed run of data symbols: the parity hypothesis search of the module docstring (every symbol offset of
    one CR / block start at once)."""
    M = 1 << sf
    low = s2.ldro(sf, bw)
    sf_app = sf - 2 if low else sf
    best = None
    hyps = 0
    am = np.asarray(am, dtype=np.int64)
    deltas = np.arange(M)
    for cr in (1, 2, 3, 4):
        L = 4 + cr
        for a in range(L):
            nb = (len(am) - a) // L
            if nb < 1:
                continue
            blocks = am[a: a + nb * L].reshape(nb, L)
            hyps += M
            s = (blocks[None, :, :] - deltas[:, None, None]) % M                       # (M, nb, L) values
            if low:
                s = s // 4
            g = s ^ (s >> 1)
            cw = lc.deinterleave(g, sf_app, L)                                          # (M, nb, sf_app, L)
            held = lc.hamming_ok(cw, cr)
            counted = ~lc.constant_word(cw)
            same = np.all(blocks == blocks[:, :1], axis=1)                              # identical-symbol blocks
            counted &= ~same[None, :, None]
            tried = counted.sum(axis=(1, 2))
            ok = (held & counted).sum(axis=(1, 2))
            for di in np.argsort(-ok)[:4]:
                t, k = int(tried[di]), int(ok[di])
                if k == 0:
                    continue
                net = lc.CHECK_BITS[cr] * k - _log2_comb(t, k)
                if best is None or net > best["net"]:
                    best = {"net": net, "cr": cr, "block_start": a, "delta": int(di), "cw_tried": t, "cw_held": k,
                            "parity_bits": float(lc.CHECK_BITS[cr] * k)}
    out = {"framed": False, "hyps": hyps, "cw_tried": 0, "cw_held": 0, "parity_bits": 0.0, "crc_ok": None, "header_ok": False}
    if best is not None:
        out.update(best)
    return out


def packet_bits(r: dict) -> float:
    """Net bits of one packet (module docstring)."""
    t, k = int(r.get("cw_tried", 0)), int(r.get("cw_held", 0))
    b = (r["parity_bits"] - _log2_comb(t, k)) if k else 0.0
    b += 5.0 if r.get("header_ok") else 0.0
    b += 16.0 if r.get("crc_ok") else 0.0
    return b - math.log2(max(int(r.get("hyps", 1)), 1))


def decode_lora(y, fs: float, handoff: dict | None = None, fc: float = 0.0) -> DemodResult:
    d = DemodResult(WAVEFORM_ID)
    if handoff is not None and "_packets" in handoff and "_z" in handoff:
        packets, f_off, zs = handoff["_packets"], handoff["f_off"], handoff["_z"]
    else:
        packets, size = s2.search(y, fs)
        f_off, zs = size["f_off"], size["_z"]
    events, per = [], []
    for k, p in enumerate(packets[:32]):
        z = zs[p["bw"]][0]
        fr = p["frame"]
        if fr.get("data_start") is not None:
            r = decode_framed(z, p)
        else:
            r = decode_blind(p["am"], p["sf"], p["bw"])
        r["bits"] = packet_bits(r)
        r.update(bw=p["bw"], sf=p["sf"], sync_word=r.get("sync_word", fr.get("sync_word")), preamble=fr.get("preamble", 0))
        per.append(r)
        if r["bits"] >= MIN_PACKET_BITS and r["cw_held"] > 0:
            events.append(span_event(p["t0"], p["t1"], fc + f_off, p["bw"], "LoRa packet", bits=float(r["bits"]), group=k))
    d.n_tried = len(per)
    d.n_ok = len(events)
    d.events, d.search = events, {"tried": len(per)}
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


class Lora(Demodulator):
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
                 "record, - log2 of the symbol-offset / CR / block hypotheses of an unframed packet; constant words excluded")
    open_fields = ("bw_hz", "sf", "ldro", "carrier_offset_hz", "packets", "framed", "preamble_symbols", "sync_word", "network",
                   "coding_rate", "payload_len", "crc_on", "crc_ok", "header_ok", "codewords_held", "codewords_tried",
                   "lorawan_mtype")
    encryption = ("LoRaWAN data frames: FRMPayload AES-128 by definition (message type read from MHDR); other LoRa: no "
                  "indicator in the PHY, payload unknown; payload bytes are never retained")
    sources = s2.VERIFIER.sources + ("gr-lora_sdr (EPFL): deinterleaver, hamming_dec, header_decoder, dewhitening, crc_verif",
                                      "LoRaWAN 1.0.4 MHDR")
    evidence_form = "events"            # one event per packet whose checks hold (bits = its net bits)

    def demod_iq(self, iq, fs, fc, ver=None):
        return decode_lora(iq, fs, usable_handoff(ver, fc, fs), fc=fc)


DEMODULATOR = Lora()
