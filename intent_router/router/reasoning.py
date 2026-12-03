"""How much reasoning a request needs, so the caller can pick a weak or strong model.

Deterministic and cheap (a few regexes over the message): no extra model runs.
The score starts at the intent's declared baseline (``"reasoning"`` in the intent
JSON: a job search is low, writing or debugging code is high) and each signal in
the message adds to it once:

- asks for analysis or justification ("why", "pros and cons", "step by step")
- asks for design or optimization ("design", "optimize", "algorithm", "strategy")
- conditions to weigh ("if", "unless", "depending on", "assuming")
- several constraints (4+ extracted entities/filters)
- a long request (40+ words), long pasted text, or code
- several tasks where later ones depend on earlier ones (whole-request score only)

Cue words inside recognised entity values ("UI design jobs", a "Strategy Manager"
role) are ignored, so a job title does not make a job search "complex". This is a
heuristic for model choice, not a measurement of difficulty.
"""

from __future__ import annotations

import re
from typing import Iterable, Literal

from intent_router.core.schemas import Reasoning, Task
from intent_router.router.registry import IntentDefinition

Level = Literal["low", "medium", "high"]

BASE: dict[str, float] = {"low": 0.15, "medium": 0.45, "high": 0.75}
_RANK = {"low": 0, "medium": 1, "high": 2}

_ANALYSIS = re.compile(
    r"\b(?:why|analy[sz]e|analysis|justify|prove|proof|derive|evaluate|assess|critique|trade-?offs?|"
    r"pros\s+and\s+cons|implications?|root\s+cause|step[-\s]by[-\s]step|in\s+depth|in\s+detail|thoroughly|"
    r"deep[-\s]dive|reason(?:ing)?\s+(?:about|through)|explain\s+(?:how|why)|best\s+(?:way|approach|option)|"
    r"which\s+is\s+better|should\s+I)\b", re.IGNORECASE)
# Not when the word names a job or field ("UI design jobs", "strategy manager role").
_JOBLIKE = (r"(?!\s+(?:jobs?|roles?|openings?|positions?|vacanc\w+|internships?|engineers?|managers?|leads?|"
            r"consultants?|analysts?|interns?|work|careers?|courses?|degree)\b)")
_DESIGN = re.compile(
    r"\b(?:design|architect(?:ure)?|optimi[sz]e|optimi[sz]ation|scalab\w*|algorithm\w*|strateg(?:y|ies)|"
    r"efficient(?:ly)?|time\s+complexity|concurren\w+|edge\s+cases?)\b" + _JOBLIKE, re.IGNORECASE)
_CONDITIONS = re.compile(
    r"\b(?:if|unless|depending\s+on|given\s+that|assuming|whether|otherwise|only\s+if|as\s+long\s+as|"
    r"provided\s+that|in\s+case)\b", re.IGNORECASE)

# Entity values come from these sources; their words are not instructions.
_VALUE_SOURCES = {"gazetteer", "fuzzy", "pattern", "overlay"}


def level_of(score: float) -> Level:
    return "low" if score < 0.35 else "medium" if score < 0.65 else "high"


def _tier(level: Level, strong_from: Level) -> Literal["weak", "strong"]:
    return "strong" if _RANK[level] >= _RANK[strong_from] else "weak"


def _without_values(text: str, spans: Iterable) -> str:
    out = list(text)
    for s in spans:
        if getattr(s, "source", None) in _VALUE_SOURCES and 0 <= s.start < s.end <= len(text):
            out[s.start:s.end] = " " * (s.end - s.start)
    return "".join(out)


def _constraint_count(entities: dict, filters: dict) -> int:
    n = 0
    for key, value in [*entities.items(), *filters.items()]:
        if key == "other" or value in (None, "", [], {}):
            continue
        n += len(value) if isinstance(value, list) else 1
    return n


def estimate(text: str, *, intent: IntentDefinition | None, spans=(), entities: dict | None = None,
             filters: dict | None = None, content: str | None = None, code_blocks: list[str] | None = None,
             fallback_intents: Iterable[IntentDefinition] = (), strong_from: Level = "high") -> Reasoning:
    """``fallback_intents``: candidates to take the baseline from when no intent was
    resolved (an ambiguous request between "debug code" and "explain code")."""
    signals: list[str] = []
    if intent is not None:
        base_level: Level = intent.reasoning
        signals.append(f"{intent.id} is a {base_level}-reasoning task")
    else:
        candidates = list(fallback_intents)
        base_level = max((c.reasoning for c in candidates), key=_RANK.__getitem__, default="low")
        signals.append("no single intent resolved" + (f"; candidates are up to {base_level}" if candidates else ""))
    score = BASE[base_level]

    def add(amount: float, why: str) -> None:
        nonlocal score
        score += amount
        signals.append(why)

    cue_text = _without_values(text, spans)
    if _ANALYSIS.search(cue_text):
        add(0.20, "asks for analysis or justification")
    if _DESIGN.search(cue_text):
        add(0.20, "asks for design or optimization")
    if _CONDITIONS.search(cue_text):
        add(0.10, "has conditions to weigh")
    n = _constraint_count(entities or {}, filters or {})
    if n >= 4:
        add(0.10, f"{n} constraints to satisfy")
    words = len(text.split())
    if words > 100:
        add(0.20, f"long request ({words} words)")
    elif words > 40:
        add(0.10, f"long request ({words} words)")
    if content and len(content) > 1500:
        add(0.10, f"long pasted text ({len(content)} characters)")
    if code_blocks:
        add(0.10, "includes code")

    score = round(min(max(score, 0.0), 1.0), 2)
    level = level_of(score)
    return Reasoning(level=level, score=score, model_tier=_tier(level, strong_from), signals=signals)


def combine(tasks: list[Task], *, strong_from: Level = "high") -> Reasoning | None:
    """Whole-request reasoning for a multi-intent result: the hardest task, plus a
    step when later tasks build on earlier ones."""
    scored = [t.reasoning for t in tasks if t.reasoning is not None]
    if not scored:
        return None
    hardest = max(scored, key=lambda r: r.score)
    score = hardest.score
    signals = [f"{len(tasks)} tasks; hardest is {hardest.level}"]
    dependent = sum(1 for t in tasks if t.depends_on)
    if dependent:
        score += 0.10
        signals.append(f"{dependent} task(s) must run after an earlier one")
    score = round(min(score, 1.0), 2)
    level = level_of(score)
    return Reasoning(level=level, score=score, model_tier=_tier(level, strong_from), signals=signals)
