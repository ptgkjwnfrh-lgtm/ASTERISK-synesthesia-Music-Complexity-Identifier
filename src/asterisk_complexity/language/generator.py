"""Grounded sensory and literary language (spec §14).

Text is assembled only from approved clauses attached to tags whose evidence
rules pass. No generative model is used here; a later language-model polish
step may only re-order and smooth these clauses and must not add instruments,
chords, meters, sections, emotions, intentions, or quality judgements. The
``verify_polish`` guard enforces that contract on any polished output.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .lexicon import DISABLED_TERMS, LEXICON_VERSION, RULES, Evidence


@dataclass
class Tag:
    tag: str
    family: str
    confidence: float
    evidence: dict[str, float]
    blockers: list[str]
    literal: str
    locale: str = "en"
    lexicon_version: str = LEXICON_VERSION

    def to_dict(self) -> dict:
        return dict(self.__dict__)


@dataclass
class SensoryDescription:
    tags: list[Tag]
    blocked: list[Tag] = field(default_factory=list)
    summary: str | None = None
    literal_summary: str | None = None
    metaphorical: bool = True

    def to_api(self) -> dict:
        return {"metaphorical": True, "tags": [t.tag for t in self.tags], "summary": self.summary,
                "literal_summary": self.literal_summary, "lexicon_version": LEXICON_VERSION,
                "tag_details": [t.to_dict() for t in self.tags]}


def describe(evidence: Evidence, *, enable_optional: frozenset[str] = frozenset(), max_tags: int = 3,
             min_confidence: float = 0.1, locale: str = "en") -> SensoryDescription:
    passed, blocked = [], []
    for rule in RULES:
        if not rule.default_enabled and rule.tag not in enable_optional:
            continue
        missing = [k for k in rule.needs if evidence.get(k) is None]
        ev = {k: evidence.get(k) for k in rule.needs if evidence.get(k) is not None}
        if missing:
            blocked.append(Tag(rule.tag, rule.family, 0.0, ev, [f"unavailable:{m}" for m in missing], rule.literal, locale))
            continue
        if not rule.predicate(evidence):
            continue
        conf = float(rule.strength(evidence))
        if conf < min_confidence:
            blocked.append(Tag(rule.tag, rule.family, conf, ev, ["below_confidence"], rule.literal, locale))
            continue
        passed.append((rule, Tag(rule.tag, rule.family, conf, ev, [], rule.literal, locale)))
    # at most one tag per family, strongest first; contradictory pairs resolved by confidence
    passed.sort(key=lambda rt: -rt[1].confidence)
    chosen, families = [], set()
    for rule, tag in passed:
        if rule.family in families:
            continue
        families.add(rule.family)
        chosen.append((rule, tag))
        if len(chosen) >= max_tags:
            break
    if not chosen:
        return SensoryDescription([], blocked, None, None)
    order = {"texture": 0, "color": 1, "space": 2, "motion": 3, "flavor": 4}
    chosen.sort(key=lambda rt: order[rt[0].family])
    summary = _compose([r for r, _ in chosen])
    literal = " ".join(t.literal for _, t in chosen)
    return SensoryDescription([t for _, t in chosen], blocked, summary, literal)


PLURAL_MAIN = frozenset({"braided", "woven"})


def _and(parts: list[str]) -> str:
    return parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]


def _compose(rules) -> str:
    """Main clause from the first tag; later tags attach as verb phrases with
    "the sound" as subject: "<main> as the sound <vp2> and <vp3>."."""
    main = rules[0]
    vps = [(r.vp_plural if main.tag in PLURAL_MAIN and r.vp_plural else r.vp) for r in rules[1:]]
    if vps and not main.clause.startswith(("it ", "the sound ")):
        s = main.clause + " as the sound " + _and(vps)
    elif vps:
        # the main clause already has the sound as subject: coordinate instead
        s = "the sound " + _and([main.vp] + vps)
    else:
        s = main.clause
    s = s[0].upper() + s[1:]
    return s.rstrip(".") + "."


_FORBIDDEN_ADDITIONS = re.compile(
    r"\b(guitar|piano|drums?|violin|synth|bass|vocals?|singer|choir|orchestra|chord|major|minor|key of|"
    r"time signature|\d+/\d+|verse|chorus|bridge|intro|outro|sad|happy|angry|joyful|melanchol\w*|"
    r"genius|masterpiece|best|worst|brilliant|intended|wanted to|tries to)\b",
    re.IGNORECASE,
)


def verify_polish(original: SensoryDescription, polished: str) -> list[str]:
    """Return violations if polished text adds forbidden content or uses
    disabled terms. An empty list means the polish is acceptable."""
    v = []
    for m in _FORBIDDEN_ADDITIONS.finditer(polished):
        if original.summary is None or m.group(0).lower() not in original.summary.lower():
            v.append(f"added:{m.group(0)}")
    for t in DISABLED_TERMS:
        if re.search(rf"\b{t}\b", polished, re.IGNORECASE):
            v.append(f"disabled_term:{t}")
    return v
