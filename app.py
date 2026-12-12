"""Minimal Starlette web UI for Talent Market Scout with LangGraph HITL pause/resume."""

import json
import os
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import anyio
import uvicorn
from dotenv import load_dotenv
from langchain_core.runnables import RunnableConfig
from langgraph.types import Command
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, Response
from starlette.routing import Route

import scout
from models import active_backend

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
STATIC_INDEX = BASE_DIR / "static" / "index.html"
SAMPLES_DIR = BASE_DIR / "samples"
RUNS_DIR = BASE_DIR / "runs"

# Single shared compiled graph with InMemorySaver so paused threads resume cleanly.
GRAPH_APP = scout.graph()


def _config(thread_id: str) -> RunnableConfig:
    return {"configurable": {"thread_id": thread_id}, "recursion_limit": 100}


def _extract_interrupt(state: dict[str, Any]) -> list[str] | None:
    interrupts = state.get("__interrupt__")
    if not interrupts:
        return None
    value = interrupts[0].value
    if isinstance(value, list):
        return [str(x) for x in value]
    return [str(value)]


def _completed_payload(thread_id: str, state: dict[str, Any]) -> dict[str, Any]:
    out = RUNS_DIR / thread_id
    brief = scout.save_outputs(state, out)
    return {
        "status": "completed",
        "thread_id": thread_id,
        "brief": brief.model_dump(),
        "evidence": {
            k: state[k]
            for k in ("as_of", "request", "history", "queries", "target", "evidence")
        },
        "download_base": f"/api/runs/{thread_id}/download",
    }


async def index(request: Request) -> Response:
    return FileResponse(STATIC_INDEX)


async def api_info(request: Request) -> JSONResponse:
    samples = []
    for name in ("clear", "clarified"):
        folder = SAMPLES_DIR / name
        if (folder / "brief.json").exists():
            samples.append(name)
    return JSONResponse(
        {
            "backend": active_backend(),
            "adzuna_configured": all(
                os.getenv(k, "").strip() for k in ("ADZUNA_APP_ID", "ADZUNA_APP_KEY")
            ),
            "samples": samples,
        }
    )


async def api_sample(request: Request) -> JSONResponse:
    name = request.path_params["name"]
    if name not in {"clear", "clarified"}:
        return JSONResponse({"error": "Sample not found."}, status_code=404)
    folder = SAMPLES_DIR / name
    brief_path = folder / "brief.json"
    evidence_path = folder / "evidence.json"
    if not brief_path.exists() or not evidence_path.exists():
        return JSONResponse({"error": "Sample files missing."}, status_code=404)
    return JSONResponse(
        {
            "status": "sample",
            "sample_name": name,
            "brief": json.loads(brief_path.read_text()),
            "evidence": json.loads(evidence_path.read_text()),
            "download_base": f"/api/samples/{name}/download",
        }
    )


async def api_sample_download(request: Request) -> Response:
    name = request.path_params["name"]
    filename = request.path_params["filename"]
    if name not in {"clear", "clarified"} or filename not in {
        "brief.md",
        "brief.json",
        "evidence.json",
    }:
        return JSONResponse({"error": "File not found."}, status_code=404)
    path = SAMPLES_DIR / name / filename
    if not path.exists():
        return JSONResponse({"error": "File not found."}, status_code=404)
    return FileResponse(path, filename=f"{name}-{filename}")


_progress: dict[str, str] = {}


async def api_progress(request: Request) -> JSONResponse:
    key = request.path_params["key"]
    return JSONResponse(
        {"stage": _progress.get(key)}, headers={"Cache-Control": "no-store"}
    )


async def invoke_graph(request, value, thread_id):
    # One short-lived token per HTTP call, independent of the checkpoint's thread ID.
    key = request.headers.get("X-Progress-ID")
    if not key:
        return await anyio.to_thread.run_sync(
            lambda: GRAPH_APP.invoke(value, _config(thread_id))
        )
    try:
        key = str(UUID(key))
    except ValueError:
        # Optional progress metadata must never prevent a search.
        return await anyio.to_thread.run_sync(
            lambda: GRAPH_APP.invoke(value, _config(thread_id))
        )
    token = scout.progress.set(lambda stage: _progress.__setitem__(key, stage))
    try:
        return await anyio.to_thread.run_sync(
            lambda: GRAPH_APP.invoke(value, _config(thread_id))
        )
    finally:
        scout.progress.reset(token)
        _progress.pop(key, None)


async def api_start_run(request: Request) -> JSONResponse:
    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"error": "Invalid JSON body."}, status_code=400)
    if not isinstance(body, dict) or not isinstance(body.get("request"), str):
        return JSONResponse({"error": "A text request is required."}, status_code=400)
    prompt = body["request"].strip()
    if not prompt:
        return JSONResponse(
            {"error": "Enter a hiring request with role and location."}, status_code=400
        )
    try:
        target = int(body.get("target", 12))
    except (TypeError, ValueError):
        return JSONResponse({"error": "Target must be an integer."}, status_code=400)
    if target < 1 or target > 100:
        return JSONResponse(
            {"error": "Target must be between 1 and 100."}, status_code=400
        )
    thread_id = str(uuid4())
    try:
        state = await invoke_graph(
            request,
            scout.initial(prompt, target, quick=body.get("quick", True) is True),
            thread_id,
        )
    except Exception as exc:
        return JSONResponse(
            {
                "error": f"Run stopped ({type(exc).__name__}). Check model credentials, login, or quota."
            },
            status_code=500,
        )
    questions = _extract_interrupt(state)
    if questions:
        return JSONResponse(
            {
                "status": "paused",
                "thread_id": thread_id,
                "questions": questions,
                "request": prompt,
                "target": target,
            }
        )
    return JSONResponse(_completed_payload(thread_id, state))


async def api_resume_run(request: Request) -> JSONResponse:
    thread_id = request.path_params["thread_id"]
    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"error": "Invalid JSON body."}, status_code=400)
    if not isinstance(body, dict) or not isinstance(body.get("answer"), str):
        return JSONResponse({"error": "A text answer is required."}, status_code=400)
    if "clarify" not in GRAPH_APP.get_state(_config(thread_id)).next:
        return JSONResponse(
            {"error": "This pause has expired or already resumed. Start a new search."},
            status_code=409,
        )
    answer = body["answer"].strip()
    if not answer:
        return JSONResponse({"error": "Provide an answer to resume."}, status_code=400)
    try:
        state = await invoke_graph(request, Command(resume=answer), thread_id)
    except Exception as exc:
        return JSONResponse(
            {
                "error": f"Resume failed ({type(exc).__name__}). Start a new run if the server restarted."
            },
            status_code=500,
        )
    questions = _extract_interrupt(state)
    if questions:
        return JSONResponse(
            {
                "status": "paused",
                "thread_id": thread_id,
                "questions": questions,
            }
        )
    return JSONResponse(_completed_payload(thread_id, state))


async def api_run_download(request: Request) -> Response:
    thread_id = request.path_params["thread_id"]
    filename = request.path_params["filename"]
    if filename not in {"brief.md", "brief.json", "evidence.json"}:
        return JSONResponse({"error": "File not found."}, status_code=404)
    # Prevent path traversal
    safe_dir = (RUNS_DIR / Path(thread_id).name).resolve()
    if safe_dir.parent != RUNS_DIR.resolve():
        return JSONResponse({"error": "Invalid run ID."}, status_code=400)
    path = safe_dir / filename
    if not path.exists():
        return JSONResponse({"error": "File not found."}, status_code=404)
    return FileResponse(path, filename=filename)


app = Starlette(
    routes=[
        Route("/", index),
        Route("/api/info", api_info),
        Route("/api/progress/{key}", api_progress),
        Route("/api/samples/{name}", api_sample),
        Route("/api/samples/{name}/download/{filename}", api_sample_download),
        Route("/api/runs", api_start_run, methods=["POST"]),
        Route("/api/runs/{thread_id}/resume", api_resume_run, methods=["POST"]),
        Route("/api/runs/{thread_id}/download/{filename}", api_run_download),
    ]
)

if __name__ == "__main__":
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=False)
