"""HTTP endpoints. Routing only: nothing here executes the predicted intent."""

from __future__ import annotations

import time

from fastapi import APIRouter, HTTPException, Request

from intent_router.api.schemas import (
    BatchRouteRequest,
    BatchRouteResponse,
    ErrorResponse,
    HealthResponse,
    RouteRequest,
)
from intent_router.core.schemas import RouteResult
from intent_router.services.intent_service import BatchRouteItem, IntentService, MessageTooLongError

router = APIRouter()


def _service(request: Request) -> IntentService:
    service = getattr(request.app.state, "service", None)
    if service is None:
        raise HTTPException(status_code=503, detail="Router is still starting")
    return service


@router.post(
    "/route",
    response_model=RouteResult,
    responses={413: {"model": ErrorResponse}, 422: {"model": ErrorResponse}, 503: {"model": ErrorResponse}},
)
def route(body: RouteRequest, request: Request) -> RouteResult:
    # A sync endpoint runs in FastAPI's thread pool, so CPU-bound inference never
    # blocks the event loop; the embedder serializes model access internally.
    service = _service(request)
    try:
        return service.route(
            body.message,
            body.context,
            include_debug=body.options.include_debug,
            reference_date=body.options.reference_date,
        )
    except MessageTooLongError as exc:
        raise HTTPException(status_code=413, detail=str(exc)) from exc


@router.post(
    "/route/batch",
    response_model=BatchRouteResponse,
    responses={413: {"model": ErrorResponse}, 422: {"model": ErrorResponse}, 503: {"model": ErrorResponse}},
)
def route_batch(body: BatchRouteRequest, request: Request) -> BatchRouteResponse:
    service = _service(request)
    t0 = time.perf_counter()
    items = [
        BatchRouteItem(
            message=item.message,
            context=item.context,
            include_debug=item.options.include_debug,
            reference_date=item.options.reference_date,
        )
        for item in body.requests
    ]
    try:
        results = service.route_batch(items)
    except MessageTooLongError as exc:
        raise HTTPException(status_code=413, detail=str(exc)) from exc
    total_ms = round((time.perf_counter() - t0) * 1000, 2)
    return BatchRouteResponse(count=len(results), total_time_ms=total_ms, results=results)


@router.get("/health", response_model=HealthResponse)
def health(request: Request) -> HealthResponse:
    return HealthResponse(**_service(request).health())
