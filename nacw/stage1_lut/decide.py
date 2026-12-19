"""Stage 1, decision: the band score x the descriptor score of every entry, and the rules that turn them into a label.

decide_v2() scores every library entry against one track and its SDW, applies the tier thresholds, the required
features and descriptor fields, the weak-signal and weak-field rules and the ambiguity margin, and picks the variant
(P25 vs DMR, LTE vs NR, ...) when exactly one is verified. Moved unchanged from lut_classify.py.
"""
from __future__ import annotations

from dataclasses import dataclass

from ..core.tracks import Track
from .band_score import THRESH, Match, score_entry
from .descriptor_score import WEAK_FIELDS, combine, descriptor_score

LOW_SNR_DB = 6.0        # below this a label needs verified descriptor evidence (or a decode): no band-only guesses on weak signals


@dataclass
class Match2:
    entry: dict
    v1: Match
    conf: float
    factor: float
    support: float
    verified: list
    contradictions: list
    variant: str = ""
    variant_evidence: str = ""
    decode: object = None

    @property
    def label(self) -> str:
        return self.entry["label"] + (f"/{self.variant}" if self.variant else "")


def pick_variant(e: dict, s: dict, band: dict) -> tuple[str, str]:
    cands = []
    for v in e.get("variants", []):
        f, support, ver, contra = descriptor_score(v.get("descriptor", {}), s, band, e.get("weights", {}))
        # a variant needs more than the coarse modulation class: a rate, numerology, tone, timing field or two weak ones
        if ver and sum(r.weight for r in ver) >= 2.5 and not any(c.membership < 0.5 for c in contra):
            cands.append((support, v.get("suffix", v.get("id", "")), "; ".join(r.evidence for r in ver)))
    if not cands:
        return "", ""
    cands.sort(reverse=True)
    if len(cands) == 1 or cands[0][0] >= cands[1][0] + 0.2:
        return cands[0][1], cands[0][2]
    return "", ""


def decide_v2(t: Track, s: dict, band: dict, library: dict, margin: float) -> tuple[Match2 | None, list[Match2], str]:
    if t.forced_label:
        e = next(x for x in library["entries"] if x.get("kind") == "cross_track")
        fake = dict(e)
        fake["label"] = t.forced_label
        m1 = Match(fake, 0.95, {"comb"}, [t.forced_evidence], True)
        return Match2(fake, m1, 0.95, 1.0, 0.0, [], []), [], "ok"
    matches = []
    for e in library["entries"]:
        m1 = score_entry(t, e)
        if m1 is None:
            continue
        f, support, ver, contra = descriptor_score(e.get("descriptor", {}), s, band, e.get("weights", {}))
        matches.append(Match2(e, m1, combine(m1.conf, f, support), f, support, ver, contra))
    matches.sort(key=lambda m: -m.conf)
    def _fields_ok(m):
        need = set(m.entry.get("requires_fields", []))
        return need <= {r.name for r in m.verified}

    def _strong(m):
        # physical-layer evidence that can stand in for an unresolvable channel raster: rates, numerology, timing, tones
        return sum(r.weight for r in m.verified if r.name not in WEAK_FIELDS)

    mm = s.get("mod", {}) if s.get("measured") else {}
    snr = max(mm.get("snr_db", 0.0) or 0.0, mm.get("snr_tight_db", 0.0) or 0.0) if mm else None
    def _weak_unverified(m):
        # a weak emission with nothing but band / width evidence is left as "signal": false labels cost more than misses
        return snr is not None and snr < LOW_SNR_DB and not m.verified and not m.entry.get("catch_all") and m.entry.get("kind") != "cross_track"

    def _n_strong(m):
        # the verified descriptor fields an entry in a shared band must show: rates, numerology, timing, tones, chirp,
        # hop or a decode. Modulation class, deviation, duty, burst length and a carrier line are too easy to share
        # (an OOK remote looks like narrow FM with a small deviation to the class test)
        return sum(1 for r in m.verified if r.name not in WEAK_FIELDS)

    def _eligible(m):
        if m.entry["tier"] not in THRESH or _weak_unverified(m):
            return False
        if _n_strong(m) == 0 and m.v1.conf < 0.5:
            return False                    # weak fields may confirm a plausible band score, never rescue a poor one
        thr = THRESH[m.entry["tier"]] - (0.05 if m.verified else 0.0)
        return (m.v1.requires_ok or (_strong(m) >= 3.0 and not any(r.membership < 0.6 for r in m.contradictions))) \
            and m.conf >= thr and _n_strong(m) >= int(m.entry.get("requires_descriptors", 0)) and _fields_ok(m)
    eligible = [m for m in matches if _eligible(m)]
    if not eligible:
        if not matches:
            return None, matches, "no entry passes"
        b = matches[0]
        why = f"best {b.entry['label']} {b.conf:.2f}"
        if _weak_unverified(b):
            why += f" (weak signal {snr:.0f} dB, no verified descriptor)"
        elif not b.v1.requires_ok:
            why += " (required features unverified)"
        elif _n_strong(b) < int(b.entry.get("requires_descriptors", 0)):
            why += " (no strong verified descriptor)"
        elif not _fields_ok(b):
            why += f" (needs {', '.join(b.entry.get('requires_fields', []))})"
        return None, matches, why
    eligible.sort(key=lambda m: (m.entry.get("catch_all", False), -m.conf))
    best = eligible[0]
    for m in matches:
        if m.entry["id"] == best.entry["id"]:
            continue
        if best.entry.get("catch_all") or not m.entry.get("catch_all"):
            if m.conf >= best.conf - margin and m.entry["tier"] in THRESH:
                # verified evidence breaks ties: clearly more verified descriptor weight wins
                if best.support >= m.support + 0.15:
                    continue
                if m.support >= best.support + 0.15 and m in eligible:
                    best = m
                    continue
                return None, matches, f"ambiguous: {best.entry['label']} {best.conf:.2f} vs {m.entry['label']} {m.conf:.2f}"
    best.variant, best.variant_evidence = pick_variant(best.entry, s, band)
    return best, matches, "ok"
