"""inkwell — the tinytale writing room.

Run:  ../inkwell/run.sh            (or: python -m uvicorn server.main:app)

Production switches (all optional, all documented in ../docs/DEPLOY.md):
  INKWELL_API_TOKEN     bearer token required for /api/* (except /api/health)
  INKWELL_RATE_LIMIT    max /api/generate calls per INKWELL_RATE_WINDOW (default 30/60s)
  INKWELL_RATE_WINDOW   rate-limit window in seconds (default 60)
  INKWELL_ALLOWED_HOSTS comma-separated Host header allow-list (empty = any)

Bind address is chosen by the launcher (run.sh / uvicorn --host / Docker).
"""

from __future__ import annotations

import hmac
import json
import os
import threading
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .engine import ENGINE, MAX_NEW_TOKENS, REPO_ROOT

STATIC_DIR = Path(__file__).resolve().parents[1] / "static"

INKWELL_API_TOKEN = os.environ.get("INKWELL_API_TOKEN", "").strip()
RATE_LIMIT = int(os.environ.get("INKWELL_RATE_LIMIT", "30"))
RATE_WINDOW = int(os.environ.get("INKWELL_RATE_WINDOW", "60"))
ALLOWED_HOSTS = [
    host.strip().lower()
    for host in os.environ.get("INKWELL_ALLOWED_HOSTS", "").split(",")
    if host.strip()
]

SECURITY_HEADERS = {
    b"x-content-type-options": b"nosniff",
    b"x-frame-options": b"DENY",
    b"referrer-policy": b"strict-origin-when-cross-origin",
    b"permissions-policy": b"camera=(), microphone=(), geolocation=()",
    b"content-security-policy": (
        b"default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
        b"img-src 'self' data:; font-src 'self'; connect-src 'self'; "
        b"object-src 'none'; base-uri 'self'; frame-ancestors 'none'"
    ),
}


class RateLimiter:
    """Fixed-window per-client rate limiter (single-process, in memory)."""

    def __init__(self, limit: int, window: int):
        self.limit = max(1, limit)
        self.window = max(1, window)
        self._hits: dict[str, deque] = defaultdict(deque)
        self._lock = threading.Lock()

    def allow(self, key: str):
        now = time.time()
        with self._lock:
            hits = self._hits[key]
            while hits and hits[0] <= now - self.window:
                hits.popleft()
            if len(hits) >= self.limit:
                retry = int(self.window - (now - hits[0])) + 1
                return False, retry
            hits.append(now)
            # Bound memory if many distinct clients appear.
            if len(self._hits) > 10_000:
                for stale in [k for k, dq in self._hits.items() if not dq or dq[-1] <= now - self.window]:
                    del self._hits[stale]
            return True, 0


_GENERATE_LIMITER = RateLimiter(RATE_LIMIT, RATE_WINDOW)
_API_LIMITER = RateLimiter(RATE_LIMIT * 4, RATE_WINDOW)


def _json_response(status: int, payload: dict, extra_headers: dict[str, str] | None = None):
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    headers = [(b"content-type", b"application/json")]
    for name, value in (extra_headers or {}).items():
        headers.append((name.lower().encode(), value.encode()))
    headers.append((b"content-length", str(len(body)).encode()))
    return status, headers, body


class InkwellASGIMiddleware:
    """Pure-ASGI envelope: Host allow-list, rate limiting, optional bearer auth,
    and security headers on every response. SSE streams pass through untouched."""

    def __init__(self, app, token: str, allowed_hosts: list[str]):
        self.app = app
        self.token = token
        self.allowed_hosts = allowed_hosts

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        path = scope.get("path", "/")
        headers = {k.lower(): v for k, v in scope.get("headers", [])}
        host = (headers.get(b"host", b"").decode("latin-1").split(":")[0]).lower()

        if self.allowed_hosts and host and host not in self.allowed_hosts:
            status, hdrs, body = _json_response(400, {"error": "bad_host"})
            await self._send_raw(send, status, hdrs, body)
            return

        client = scope.get("client")
        client_key = client[0] if client else "unknown"

        if path.startswith("/api") and path != "/api/health":
            if path.startswith("/api/generate"):
                allowed, retry = _GENERATE_LIMITER.allow(client_key)
            else:
                allowed, retry = _API_LIMITER.allow(client_key)
            if not allowed:
                status, hdrs, body = _json_response(
                    429,
                    {"error": "rate_limited", "retry_after": retry},
                    {"Retry-After": str(retry)},
                )
                await self._send_raw(send, status, hdrs, body)
                return

        if self.token and path.startswith("/api") and path != "/api/health":
            provided = headers.get(b"authorization", b"").decode("latin-1")
            expected = f"Bearer {self.token}"
            if not hmac.compare_digest(provided.encode("utf-8"), expected.encode("utf-8")):
                status, hdrs, body = _json_response(401, {"error": "unauthorized"})
                await self._send_raw(send, status, hdrs, body)
                return

        async def send_wrapper(message):
            if message["type"] == "http.response.start":
                out = list(message.get("headers", []))
                present = {k.lower() for k, _ in out}
                for name, value in SECURITY_HEADERS.items():
                    if name not in present:
                        out.append((name, value))
                message["headers"] = out
            await send(message)

        await self.app(scope, receive, send_wrapper)

    @staticmethod
    async def _send_raw(send, status, headers, body):
        await send(
            {
                "type": "http.response.start",
                "status": status,
                "headers": headers,
            }
        )
        await send({"type": "http.response.body", "body": body})


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Wake the chosen ink in the background; the UI polls /api/status.
    def preload():
        try:
            ENGINE.load("best")
        except Exception as exc:
            import sys

            print(f"[inkwell] preload of best.pt failed: {exc}", file=sys.stderr)

    threading.Thread(target=preload, daemon=True).start()
    yield


app = FastAPI(
    title="inkwell", version="2.0.0", lifespan=lifespan, docs_url=None, redoc_url=None
)
app.add_middleware(InkwellASGIMiddleware, token=INKWELL_API_TOKEN, allowed_hosts=ALLOWED_HOSTS)
app.mount("/assets", StaticFiles(directory=STATIC_DIR / "assets"), name="assets")


class GenerateRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=8000)
    checkpoint: Literal["best", "latest"] = "best"
    temperature: float = Field(0.8, ge=0.0, le=2.0)  # 0 → greedy
    top_k: int = Field(40, ge=0, le=8192)  # 0 → disabled
    top_p: float = Field(0.95, ge=0.01, le=1.0)
    repetition_penalty: float = Field(1.1, ge=1.0, le=2.0)
    max_new_tokens: int = Field(600, ge=16, le=MAX_NEW_TOKENS)
    seed: int = Field(42, ge=0, le=2**32 - 1)
    tidy_ending: bool = True
    halt_phrase: str = Field("", max_length=200)
    continue_draft: bool = False


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(
        STATIC_DIR / "index.html", headers={"Cache-Control": "no-cache"}
    )


@app.get("/app.js", include_in_schema=False)
def app_js():
    return FileResponse(
        STATIC_DIR / "app.js", headers={"Cache-Control": "no-cache"}
    )


@app.get("/styles.css", include_in_schema=False)
def styles_css():
    return FileResponse(
        STATIC_DIR / "styles.css", headers={"Cache-Control": "no-cache"}
    )


@app.get("/healthz", include_in_schema=False)
def healthz():
    return {"ok": True}


@app.get("/api/health")
def health():
    return {"ok": True}


@app.get("/api/status")
def status():
    return ENGINE.status()


@app.post("/api/cancel")
def cancel():
    ENGINE.cancel()
    return {"ok": True}


@app.post("/api/wake")
def wake():
    """Re-trigger the warm-up of best.pt in the background (e.g. after a failed preload)."""

    def preload():
        try:
            ENGINE.load("best")
        except Exception:
            pass

    threading.Thread(target=preload, daemon=True).start()
    return {"ok": True}


def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


@app.post("/api/generate")
def generate(req: GenerateRequest):
    if not ENGINE._busy.acquire(blocking=False):
        raise HTTPException(
            status_code=409,
            detail="inkwell is still weaving the current tale. Stop it or wait for the ending.",
        )

    def event_stream():
        try:
            for ev in ENGINE.generate_stream(req.model_dump()):
                kind = ev.pop("type")
                yield _sse(kind, ev)
        except Exception:  # last-resort guard; UI shows a toast
            yield _sse("error", {"message": "generation failed; check server logs"})
        finally:
            ENGINE._busy.release()

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        },
    )
