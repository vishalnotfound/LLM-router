"""The reasoning signal: how much reasoning a request needs, to pick a weak or strong model."""

from __future__ import annotations

import pytest

from intent_router.core.schemas import Reasoning, Status, Task
from intent_router.router.reasoning import combine, estimate, level_of


def test_every_intent_declares_a_level(service):
    assert all(i.reasoning in ("low", "medium", "high") for i in service.registry.intents)


@pytest.mark.parametrize("text, intent, level, tier", [
    ("Find Python jobs in Noida", "jobs.search", "low", "weak"),
    ("Cancel my order 4421", "ecommerce.cancel_or_return", "low", "weak"),
    ("Translate hello to French", "text.translate", "low", "weak"),
    ("Write a Python function to reverse a linked list", "programming.write_code", "high", "strong"),
    ("Plan a 5 day trip to Goa for 4 people under 50000", "planning.create_plan", "high", "strong"),
])
def test_level_follows_the_intent(route, text, intent, level, tier):
    r = route(text)
    assert r.status is Status.success and r.intent == intent
    assert r.reasoning.level == level and r.reasoning.model_tier == tier
    assert r.reasoning.signals[0].startswith(intent)


def test_code_and_analysis_raise_the_score(route):
    plain = route("Fix this error: NameError: name 'x' is not defined").reasoning
    with_code = route("Fix this error:\n```python\nprint(x)\n```\nNameError: name 'x' is not defined").reasoning
    assert with_code.score > plain.score and "includes code" in with_code.signals
    assert with_code.model_tier == "strong"


def test_job_titles_are_not_design_requests(route):
    r = route("Find UI design jobs in Delhi")
    assert r.intent == "jobs.search" and "asks for design or optimization" not in r.reasoning.signals
    assert r.reasoning.model_tier == "weak"


def test_follow_up_keeps_the_intent_level(route):
    ctx = route("Find Python jobs in Noida").context
    r = route("Only remote ones", ctx)
    assert r.is_follow_up and r.reasoning.level == "low"


def test_multi_intent_uses_the_hardest_task(route):
    r = route("Find Python jobs in Noida and compare their salaries")
    assert r.status is Status.multi_intent
    assert all(t.reasoning is not None for t in r.tasks)
    assert r.reasoning.score >= max(t.reasoning.score for t in r.tasks)


def test_invalid_input_has_no_reasoning(route):
    r = route("   ???  ")
    assert r.status is Status.invalid_input and r.reasoning is None


def test_payload_shape(route):
    payload = route("Find Python jobs in Noida").model_dump(mode="json")["reasoning"]
    assert set(payload) == {"level", "score", "model_tier", "signals"}
    assert payload["model_tier"] in ("weak", "strong") and 0 <= payload["score"] <= 1


# --------------------------------------------------------------------------- unit level
def test_signals_add_up(service):
    intent = service.registry.get("general.question")
    r = estimate("Why is the sky blue? Explain step by step, and if possible design an experiment",
                 intent=intent, strong_from="high")
    assert {"asks for analysis or justification", "asks for design or optimization",
            "has conditions to weigh"} <= set(r.signals)
    assert r.score == pytest.approx(0.15 + 0.2 + 0.2 + 0.1)


def test_strong_from_medium_moves_the_cut(service):
    intent = service.registry.get("document.summarize")
    assert estimate("Summarize this article", intent=intent, strong_from="high").model_tier == "weak"
    assert estimate("Summarize this article", intent=intent, strong_from="medium").model_tier == "strong"


def test_unresolved_request_uses_its_candidates(service):
    debug = service.registry.get("programming.debug")
    r = estimate("my code", intent=None, fallback_intents=[debug])
    assert r.level == "high" and "candidates" in r.signals[0]


def test_dependent_tasks_add_a_step():
    def task(i, score, depends):
        return Task(index=i, text="x", status=Status.success, intent=None, action=None, target=None, domain=None,
                    confidence=1.0, depends_on=depends,
                    reasoning=Reasoning(level=level_of(score), score=score, model_tier="weak"))
    assert combine([task(0, 0.45, []), task(1, 0.15, [])]).score == 0.45
    assert combine([task(0, 0.45, []), task(1, 0.15, [0])]).score == 0.55
    assert combine([]) is None
