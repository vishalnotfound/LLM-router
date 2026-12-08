"""Batch routing service and POST /route/batch endpoint tests."""

from __future__ import annotations

import asyncio
from datetime import date

import httpx
import pytest

from intent_router.core.schemas import Status
from intent_router.services.intent_service import BatchRouteItem, BatchTooLargeError, MessageTooLongError


def _post_batch(app, payload):
    async def _call():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            return await client.post("/route/batch", json=payload)

    return asyncio.run(_call())


@pytest.fixture
def api_app(service):
    from intent_router.main import app

    had_service = hasattr(app.state, "service")
    previous = getattr(app.state, "service", None)
    app.state.service = service
    try:
        yield app
    finally:
        if had_service:
            app.state.service = previous
        elif hasattr(app.state, "service"):
            delattr(app.state, "service")


def test_service_route_batch_mixed_items(service):
    first = service.route("Find Python jobs in Noida", reference_date=date(2026, 10, 22))
    results = service.route_batch([
        "Find Python jobs in Noida",
        BatchRouteItem(message="Only remote ones", context=first.context, include_debug=True),
        BatchRouteItem(message="Book a flight to Mumbai tomorrow", reference_date=date(2026, 10, 22)),
    ])
    assert len(results) == 3
    assert results[0].intent == "jobs.search" and results[0].debug is None
    assert results[1].context_used and results[1].filters["work_mode"] == "remote"
    assert results[1].debug is not None and results[1].debug.model
    assert results[2].intent == "travel.book"
    assert results[2].entities["date"]["date"] == "2026-10-23"


def test_service_route_batch_rejects_empty_and_oversized(service):
    with pytest.raises(ValueError):
        service.route_batch([])

    oversized = ["hi"] * (service.settings.max_batch_size + 1)
    with pytest.raises(BatchTooLargeError):
        service.route_batch(oversized)

    too_long = ["ok", "x" * (service.settings.max_message_chars + 1)]
    with pytest.raises(MessageTooLongError):
        service.route_batch(too_long)


def test_http_route_batch_success(api_app):
    res = _post_batch(api_app, {
        "requests": [
            {"message": "Find Python jobs in Noida", "options": {"reference_date": "2026-10-22"}},
            {"message": "Cancel my order 4421", "options": {"include_debug": True}},
        ]
    })
    assert res.status_code == 200
    body = res.json()
    assert body["version"] == "1.0"
    assert body["count"] == 2
    assert body["total_time_ms"] >= 0
    assert len(body["results"]) == 2
    assert body["results"][0]["intent"] == "jobs.search"
    assert body["results"][0]["entities"] == {"skills": ["Python"], "location": "Noida"}
    assert body["results"][0]["debug"] is None
    assert body["results"][1]["status"] == Status.success.value
    assert body["results"][1]["intent"] == "ecommerce.cancel_or_return"
    assert body["results"][1]["requires_confirmation"] is True
    assert body["results"][1]["debug"]["model"]


def test_http_route_batch_validation_and_limits(api_app, service):
    empty = _post_batch(api_app, {"requests": []})
    assert empty.status_code == 422
    assert empty.json()["error"]["code"] == "validation_error"

    extra = _post_batch(api_app, {"requests": [{"message": "hi"}], "unexpected": True})
    assert extra.status_code == 422
    assert all("input" not in d for d in extra.json()["error"]["details"])

    too_many = _post_batch(api_app, {"requests": [{"message": "hi"}] * (service.settings.max_batch_size + 1)})
    assert too_many.status_code == 413
    assert too_many.json()["error"]["code"] == "batch_too_large"

    too_long = _post_batch(api_app, {"requests": [{"message": "x" * (service.settings.max_message_chars + 1)}]})
    assert too_long.status_code == 413
    assert too_long.json()["error"]["code"] == "message_too_long"


def test_http_route_batch_returns_503_when_not_ready():
    from intent_router.main import app

    had_service = hasattr(app.state, "service")
    previous = getattr(app.state, "service", None)
    if had_service:
        delattr(app.state, "service")
    try:
        res = _post_batch(app, {"requests": [{"message": "hello"}]})
        assert res.status_code == 503
        assert res.json()["error"]["code"] == "unavailable"
    finally:
        if had_service:
            app.state.service = previous
