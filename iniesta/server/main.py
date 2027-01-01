"""iniesta — local story-writing studio for the TinyTale checkpoints.

Run:  ../iniesta/run.sh            (or: python -m uvicorn server.main:app)
"""

from __future__ import annotations

import json
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .engine import ENGINE, MAX_NEW_TOKENS, REPO_ROOT

STATIC_DIR = Path(__file__).resolve().parents[1] / "static"


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Wake the chosen ink in the background; the UI polls /api/status.
    def preload():
        try:
            ENGINE.load("best")
        except Exception as exc:
            import sys

            print(f"[iniesta] preload of best.pt failed: {exc}", file=sys.stderr)

    threading.Thread(target=preload, daemon=True).start()
    yield


app = FastAPI(
    title="iniesta", version="1.0.0", lifespan=lifespan, docs_url=None, redoc_url=None
)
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


@app.get("/api/health")
def health():
    return {"ok": True, "repo": str(REPO_ROOT)}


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
            detail="iniesta is still weaving the current tale. Stop it or wait for the ending.",
        )

    def event_stream():
        try:
            for ev in ENGINE.generate_stream(req.model_dump()):
                kind = ev.pop("type")
                yield _sse(kind, ev)
        except Exception as exc:  # last-resort guard; UI shows a toast
            yield _sse("error", {"message": f"{type(exc).__name__}: {exc}"})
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
