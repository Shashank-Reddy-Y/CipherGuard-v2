"""FastAPI gateway wrapping Stages 1-4. Every error path returns a fail-closed BLOCK decision."""
from __future__ import annotations

from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from .pipeline import CipherGuardAgent
from .policy import PolicyError
from .types import Decision, PrivilegeTier, Surface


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


def create_app(agent: CipherGuardAgent) -> FastAPI:
    app = FastAPI(title="CipherGuard-Agent gateway", version="0.1.0")

    @app.exception_handler(Exception)
    async def _any_error(_: Request, exc: Exception) -> JSONResponse:  # pragma: no cover - defensive
        return _blocked(f"internal_error:{type(exc).__name__}", 500)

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
