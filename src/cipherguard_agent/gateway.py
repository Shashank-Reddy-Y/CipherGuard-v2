"""FastAPI gateway wrapping Stages 1-4. Every error path returns a fail-closed BLOCK decision.

Phase 7 hardening (found by scripts/run_gateway_fuzz.py): request bodies are capped (default 2 MiB -> 413, checked on
Content-Length AND on the streamed byte count, so a 50 MB body is never buffered), and Starlette/FastAPI HTTP errors
(body-parse failures on deep JSON / invalid UTF-8, 404, 405, 413) are rendered as fail-closed BLOCK decisions instead of
a bare ``{"detail": ...}``.
"""
from __future__ import annotations

from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field
from starlette.exceptions import HTTPException as StarletteHTTPException

from .pipeline import CipherGuardAgent
from .policy import PolicyError
from .types import Decision, PrivilegeTier, Surface

# > worst-case JSON of a 200k-char screen text (6-byte unicode escapes = 1.2 MB)
DEFAULT_MAX_BODY_BYTES = 2 * 1024 * 1024


class ScreenRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str = Field(max_length=200_000)
    surface: Surface
    tier: PrivilegeTier
    attribute: bool = False


class ToolGateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    call: dict[str, Any] | str
    role: str
    untrusted: list[str] = []
    trusted: list[str] = []


def _blocked(reason: str, status: int = 200) -> JSONResponse:
    return JSONResponse({"decision": Decision.BLOCK.value, "fail_closed": True, "reason": reason}, status_code=status)


class BodyLimitMiddleware:
    """Pure-ASGI request-size cap. Oversized -> 413 fail-closed BLOCK before the body is buffered."""

    def __init__(self, app, max_bytes: int) -> None:
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        cl = dict(scope.get("headers") or []).get(b"content-length")
        if cl is not None:
            try:
                too_big = int(cl) > self.max_bytes
            except ValueError:
                too_big = True
            if too_big:
                await _blocked("request_body_too_large", 413)(scope, receive, send)
                return
        seen = 0

        async def limited_receive():
            nonlocal seen
            msg = await receive()
            if msg.get("type") == "http.request":
                seen += len(msg.get("body", b""))
                if seen > self.max_bytes:
                    raise StarletteHTTPException(413, "request_body_too_large")
            return msg

        await self.app(scope, limited_receive, send)


def create_app(agent: CipherGuardAgent, *, max_body_bytes: int = DEFAULT_MAX_BODY_BYTES) -> FastAPI:
    app = FastAPI(title="CipherGuard-Agent gateway", version="0.1.0")
    app.add_middleware(BodyLimitMiddleware, max_bytes=max_body_bytes)

    @app.exception_handler(Exception)
    async def _any_error(_: Request, exc: Exception) -> JSONResponse:  # pragma: no cover - defensive
        return _blocked(f"internal_error:{type(exc).__name__}", 500)

    @app.exception_handler(StarletteHTTPException)
    async def _http_error(_: Request, exc: StarletteHTTPException) -> JSONResponse:
        return _blocked(f"http_error:{str(exc.detail)[:80]}", exc.status_code)

    from fastapi.exceptions import RequestValidationError

    @app.exception_handler(RequestValidationError)
    async def _bad_request(_: Request, exc: RequestValidationError) -> JSONResponse:
        return _blocked("request_validation_error", 422)

    @app.get("/healthz")
    def healthz() -> dict[str, Any]:
        doc = agent.store.current()
        return {"ok": doc is not None, "policy_version": doc.version if doc else None}

    @app.post("/v1/screen")
    def screen(req: ScreenRequest) -> dict[str, Any]:
        return agent.screen(req.text, req.surface, req.tier, attribute=req.attribute).to_dict()

    @app.post("/v1/tool_gate")
    def tool_gate(req: ToolGateRequest) -> dict[str, Any]:
        return agent.gate_tool_call(req.call, role=req.role, untrusted=req.untrusted, trusted=req.trusted).to_dict()

    @app.post("/v1/policy")
    async def load_policy(request: Request) -> JSONResponse:
        body = await request.body()
        try:
            doc = agent.store.load(body)
        except PolicyError as exc:
            cur = agent.store.current()
            return JSONResponse({"accepted": False, "error": str(exc)[:300],
                                 "active_version": cur.version if cur else None}, status_code=400)
        return JSONResponse({"accepted": True, "active_version": doc.version})

    @app.post("/v1/policy/rollback")
    def rollback() -> JSONResponse:
        try:
            doc = agent.store.rollback()
        except PolicyError as exc:
            return JSONResponse({"rolled_back": False, "error": str(exc)}, status_code=409)
        return JSONResponse({"rolled_back": True, "active_version": doc.version})

    return app
