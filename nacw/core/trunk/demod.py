"""Stage 3 of the trunked control channels: the words of the locks stage 2 found, checked by the format's own code. Counts and kinds come out, and an identity of the system where the format
announces one; never what a word grants, nor to whom (no field of a word but its kind and the system's own number is kept)."""
from __future__ import annotations

import math
import time

from ..events import span_event
from ..types import DemodResult, Payload
from ...stage3_demod.base import CONFIRM_BITS, Demodulator, integrity_from, usable_handoff


class TrunkControlDemodulator(Demodulator):
    stage2 = None
    suffix: str = ""                   # of the label
    word_bits: float = 0.0             # check bits of one word net of what was put right in it
    min_checks = 2                     # distinct words: one that comes back is one
    min_share = 0.0                    # of the words located on the carrier that must pass (a wrong generator lets a fixed share of genuine words through)
    pays_places = True                 # the words were read where stage 2 locked: the places it chose from are paid for here
    evidence_form = "events"
    open_fields = ("carrier_offset_hz", "bit_rate_hz", "words", "words_ok", "distinct_words", "share_ok", "kinds")
    encryption = "a control channel is sent in the clear; what its words grant is not read"

    def read(self, lock) -> tuple[list, int]:
        """([(first bit, last bit from the lock's frame k, k, key, kind)] of the words that pass, words tried)."""
        raise NotImplementedError

    def located(self, lock, tried: int) -> int:
        """Words on the carrier at this lock's frames, passed or not."""
        return tried

    def search(self, iq, fs):
        return self.stage2.locks(iq, fs)

    def about(self, words: list) -> dict:
        return {}

    def check_events(self, events, search):
        new = [e.bits for e in events if e.bits > 0]
        if not new:
            return 0.0, False, False
        bits = integrity_from(new, int(search.get("tried", len(new)))) - (math.log2(max(search.get("n", 1.0), 1.0)) if self.pays_places else 0.0)
        bits = max(0.0, bits)
        enough = search.get("passed", 0) >= self.min_share * search.get("located", 0)
        return bits, enough and len(new) >= self.min_checks and bits >= CONFIRM_BITS, False

    def demod_iq(self, iq, fs, fc, ver=None):
        t0 = time.time()
        d = DemodResult(self.waveform_id, attempted=True)
        s2 = self.stage2
        h = usable_handoff(ver, fc, fs)
        if h is not None and "_locks" in h:
            locks, n, f_off = h["_locks"], float(ver.search.get("n", 1.0)), h["_f_off"]
        else:
            locks, n, f_off = self.search(iq, fs)
            locks = [k for k in locks if k["log10_pfa"] < 0.0]
        seen, ev, words, tried, located, kinds = set(), [], [], 0, 0, {}
        fr = s2.frame.length
        for i, k in enumerate(locks):
            got, m = self.read(k)
            tried += m
            located += self.located(k, m)
            for a, b, j, key, kind in got:
                t = float(k["t"][j]) / (s2.rate * s2.sps)
                first = key not in seen
                seen.add(key)
                words.append((i * 10000 + j, key, kind))
                kinds[kind] = kinds.get(kind, 0) + 1
                ev.append(span_event(t + a / s2.rate, t + b / s2.rate, fc + f_off + k["dc"], s2.occupied_hz, "word", bits=self.word_bits if first else 0.0, group=i, stats={"new": first}))
        d.n_ok, d.n_tried, d.events, d.search = len(words), tried, ev, {"tried": tried, "n": n, "passed": len(words), "located": located}
        d.integrity_bits, d.ok, d.weak = self.check_events(ev, d.search)
        d.fields.update({"carrier_offset_hz": round(f_off + (locks[0]["dc"] if locks else 0.0)), "bit_rate_hz": s2.rate, "words": tried, "words_ok": len(words), "distinct_words": len(seen), "share_ok": round(len(words) / located, 3) if located else None,
                         "kinds": kinds, "frames": int(sum(len(k["t"]) for k in locks)), "frame_bits": fr})
        if d.ok:
            d.fields.update(self.about(words))
            d.variant, d.depth, d.payload = self.suffix, "D2", Payload.CLEAR
            d.encryption = self.encryption
        few = f", fewer than {100 * self.min_share:.0f} % of them: not this format's check" if located and len(words) < self.min_share * located else ""
        d.evidence = (f"{s2.what}: {len(words)} of {located} words located ({100 * len(words) / max(located, 1):.0f} %) pass their check{few}, {len(seen)} differ, {d.integrity_bits:.0f} integrity bits" if locks else f"no {s2.what} frames")
        d.seconds = time.time() - t0
        return d
