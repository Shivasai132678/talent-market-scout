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
    if isinstance(value, dict):
        return None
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


def profile(request):
    try:
        return str(UUID(request.cookies.get("scout_profile", "")))
    except ValueError:
        return str(uuid4())


def saved_settings(user):
    item = scout.preferences.get(("settings", user), "search")
    if item:
        return item.value
    try:
        values = json.loads((RUNS_DIR / "preferences" / f"{user}.json").read_text())
    except (OSError, ValueError):
        return {}
    if (
        not isinstance(values, dict)
        or type(values.get("target")) is not int
        or not 1 <= values["target"] <= 100
    ):
        return {}
    clean = dict(
        target=values["target"],
        quick=values.get("quick") is True,
        review_plan=values.get("review_plan") is True,
    )
    scout.preferences.put(("settings", user), "search", clean)
    return clean


def remember_settings(user, values):
    # Mirror only the three opted-in controls for the next local server session.
    path = RUNS_DIR / "preferences" / f"{user}.json"
    if values is None:
        scout.preferences.delete(("settings", user), "search")
        path.unlink(missing_ok=True)
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix(f".{uuid4()}.tmp")
        temp.write_text(json.dumps(values))
        temp.replace(path)
        scout.preferences.put(("settings", user), "search", values)


def pending_plan(state, thread_id):
    paused = state.get("__interrupt__")
    if paused and isinstance(paused[0].value, dict):
        return JSONResponse(
            {"status": "plan", "thread_id": thread_id, **paused[0].value}
        )
    return None


async def api_info(request: Request) -> JSONResponse:
    user = profile(request)
    samples = []
    for name in ("clear", "clarified"):
        folder = SAMPLES_DIR / name
        if (folder / "brief.json").exists():
            samples.append(name)
    response = JSONResponse(
        {
            "preferences": saved_settings(user),
            "backend": active_backend(),
            "adzuna_configured": all(
                os.getenv(k, "").strip() for k in ("ADZUNA_APP_ID", "ADZUNA_APP_KEY")
            ),
            "samples": samples,
        }
    )

    response.set_cookie(
        "scout_profile", user, httponly=True, samesite="strict", max_age=31536000
    )
    response.headers["Cache-Control"] = "no-store"
    return response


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
    user = profile(request)
    defaults = saved_settings(user)
    quick = body.get("quick", defaults.get("quick", True)) is True
    review = body.get("review_plan", defaults.get("review_plan", False)) is True
    try:
        target = int(body.get("target", defaults.get("target", 12)))
    except (TypeError, ValueError):
        return JSONResponse({"error": "Target must be an integer."}, status_code=400)
    if target < 1 or target > 100:
        return JSONResponse(
            {"error": "Target must be between 1 and 100."}, status_code=400
        )
    if body.get("remember") is True:
        remember_settings(user, dict(target=target, quick=quick, review_plan=review))
    elif body.get("remember") is False:
        remember_settings(user, None)
    thread_id = str(uuid4())
    try:
        state = await invoke_graph(
            request,
            scout.initial(prompt, target, quick=quick, review_plan=review),
            thread_id,
        )
    except Exception as exc:
        return JSONResponse(
            {
                "error": f"Run stopped ({type(exc).__name__}). Check model credentials, login, or quota."
            },
            status_code=500,
        )
    if state.get("blocked") and state["notes"][-1].startswith("Search cancelled"):
        return JSONResponse({"status": "cancelled"})
    if pending := pending_plan(state, thread_id):
        return pending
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
    if not isinstance(body, dict):
        return JSONResponse({"error": "Invalid response."}, status_code=400)
    pending_nodes = GRAPH_APP.get_state(_config(thread_id)).next
    if "approve" in pending_nodes:
        plan = body.get("plan")
        if not isinstance(plan, dict):
            return JSONResponse({"error": "Review the proposed plan."}, status_code=400)
        if plan.get("cancel") is True:
            answer = {"cancel": True}
        else:
            title = plan.get("title")
            days = plan.get("days")
            if (
                not isinstance(title, str)
                or not 2 <= len(title.strip()) <= 80
                or type(days) is not int
                or not 1 <= days <= 365
            ):
                return JSONResponse(
                    {"error": "Use a title of 2–80 characters and 1–365 whole days."},
                    status_code=400,
                )
            answer = {"title": title.strip(), "days": days}
    elif "clarify" in pending_nodes:
        answer = body.get("answer")
        if not isinstance(answer, str) or not answer.strip():
            return JSONResponse(
                {"error": "Provide an answer to resume."}, status_code=400
            )
        answer = answer.strip()
    else:
        return JSONResponse(
            {"error": "This pause has expired or already resumed. Start a new search."},
            status_code=409,
        )
    try:
        state = await invoke_graph(request, Command(resume=answer), thread_id)
    except Exception as exc:
        return JSONResponse(
            {
                "error": f"Resume failed ({type(exc).__name__}). Start a new run if the server restarted."
            },
            status_code=500,
        )
    if state.get("blocked") and state["notes"][-1].startswith("Search cancelled"):
        return JSONResponse({"status": "cancelled"})
    if pending := pending_plan(state, thread_id):
        return pending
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
