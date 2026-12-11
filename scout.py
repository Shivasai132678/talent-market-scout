import argparse
import json
import os
import sys
from datetime import date
from pathlib import Path
from uuid import uuid4
from typing import TypedDict

from dotenv import load_dotenv
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import START, END, StateGraph
from langchain_core.runnables import RunnableConfig
from langgraph.types import Command, interrupt

from jobs import CURRENCIES, search_jobs
from models import Intake, Batch, choose_query, structured
from report import build_brief, markdown


class State(TypedDict, total=False):
    request: str
    intake: dict
    history: list[dict]
    queries: list[dict]
    target: int
    as_of: str
    seen: list[str]
    evidence: dict[str, dict]
    notes: list[str]
    brief: dict
    blocked: bool


def intake(state):
    result = structured(
        Intake,
        "Resolve role, location, ISO country and optional constraints using the conversation. "
        "If materially ambiguous ask 1–3 focused questions. Accept explicit broad scopes. Never invent a specialty or city. "
        "Specific title and city should pass without questions. Use New York City for NYC.",
        [state["request"], state["history"]],
    )
    if result.questions and len(state["history"]) >= 3:
        return {
            "intake": result.model_dump(),
            "blocked": True,
            "notes": state["notes"]
            + [
                "Request remained ambiguous after three clarification rounds. No search performed."
            ],
        }
    return {"intake": result.model_dump()}


def clarify(state):
    questions = state["intake"]["questions"]
    answers = interrupt(questions)
    return {
        "history": state["history"] + [dict(questions=questions, answers=answers)],
        "notes": state["notes"] + [f"Clarification: {' / '.join(questions)} — {answers}"],
    }


def fetch(state):
    req = state["intake"]
    source = (
        "nyc"
        if req["location"].casefold()
        in {"new york city", "nyc", "new york, ny", "new york city, ny"}
        else "adzuna"
    )
    notes = list(state["notes"])
    if source == "adzuna" and (
        req["country"].lower() not in CURRENCIES
        or not all(os.getenv(k) for k in ("ADZUNA_APP_ID", "ADZUNA_APP_KEY"))
    ):
        return {
            "blocked": True,
            "notes": notes
            + [
                "Regional search unavailable. Check Adzuna credentials and supported countries."
            ],
        }
    try:
        q = choose_query(
            "Choose one searchable title phrase and lookback window. First use the specific role, then broaden title synonyms or dates. "
            "Keep location and role intent. Target %s relevant postings. Prior queries are provided."
            % state["target"],
            [req, source, state["queries"]],
        )
    except Exception as exc:
        return {
            "blocked": True,
            "notes": notes
            + [
                f"Search planning stopped ({type(exc).__name__}). Reporting previously collected postings."
            ],
        }
    q = q.model_copy(
        update={
            "source": source,
            "country": req["country"].lower(),
            "location": "New York City" if source == "nyc" else req["location"],
        }
    )
    queries = state["queries"] + [q.model_dump()]
    notes.append(
        f"{source}: searched ‘{q.title}’ in {q.location}, previous {q.days} days."
    )
    try:
        rows = search_jobs.invoke(q.model_dump())
    except Exception as exc:
        return {
            "queries": queries,
            "blocked": True,
            "notes": notes
            + [
                f"Source unavailable ({type(exc).__name__}). Reporting available evidence."
            ],
        }
    seen = set(state["seen"])
    evidence = dict(state["evidence"])
    fresh = {}
    for row in rows:
        if row["id"] not in seen:
            fresh[row["id"]] = row
    aliases = {
        "postgres": "postgresql",
        "ms excel": "excel",
        "microsoft excel": "excel",
        "structured query language": "sql",
    }
    items = list(fresh.values())
    for idx in range(0, len(items), 12):
        group = items[idx : idx + 12]
        try:
            result = structured(
                Batch,
                "Assess role relevance and explicit constraints for each posting. Return one item per input ID. "
                "Extract up to 8 specific skills explicitly named in the description as verbatim substrings. Exclude duties and guessed skills.",
                [
                    req,
                    [
                        {k: r[k] for k in ("id", "title", "location", "text")}
                        for r in group
                    ],
                ],
            )
        except Exception as exc:
            notes.append(
                f"Model extraction unavailable for {len(group)} records ({type(exc).__name__}). No inferred evidence included."
            )
            continue
        by_id = {r.id: r for r in result.postings}
        for row in group:
            i = row["id"]
            decision = by_id.get(i)
            if decision is None:
                notes.append(f"Posting {i} omitted by extraction model.")
                continue
            seen.add(i)
            if decision.relevant:
                skills = [
                    x.strip().casefold()
                    for x in decision.skills
                    if x.strip() and x.casefold() in row["text"].casefold()
                ]
                evidence[i] = dict(
                    row, skills=sorted({aliases.get(x, x) for x in skills})
                )
    notes.append(
        f"Retrieved {len(rows)} records, {len(items)} new IDs, {len(evidence)} cumulative relevant postings."
    )
    return {
        "queries": queries,
        "notes": notes,
        "seen": sorted(seen),
        "evidence": evidence,
    }


def finish(state):
    notes = list(state["notes"])
    if len(state["evidence"]) < state["target"]:
        notes.append(
            f"Below target of {state['target']} postings. Treat results as directional."
        )
    return {"brief": build_brief(dict(state, notes=notes)).model_dump()}


def graph():
    g = StateGraph(State)
    g.add_node("intake", intake)
    g.add_node("clarify", clarify)
    g.add_node("fetch", fetch)
    g.add_node("finish", finish)
    g.add_edge(START, "intake")
    g.add_conditional_edges(
        "intake",
        lambda s: "finish"
        if s.get("blocked")
        else "clarify"
        if s["intake"]["questions"]
        else "fetch",
        {"clarify": "clarify", "fetch": "fetch", "finish": "finish"},
    )
    g.add_edge("clarify", "intake")
    g.add_conditional_edges(
        "fetch",
        lambda s: "fetch"
        if not s.get("blocked")
        and len(s["queries"]) < 3
        and len(s["evidence"]) < s["target"]
        else "finish",
        {"fetch": "fetch", "finish": "finish"},
    )
    g.add_edge("finish", END)
    return g.compile(checkpointer=InMemorySaver())


def initial(request, target):
    return State(
        request=request,
        target=target,
        history=[],
        queries=[],
        as_of=date.today().isoformat(),
        seen=[],
        evidence={},
        notes=[],
    )


def main():
    from report import Brief

    load_dotenv()
    parser = argparse.ArgumentParser()
    parser.add_argument("request")
    parser.add_argument("--target", type=int, default=12)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.target < 1:
        parser.error("target must be positive")
    app = graph()
    thread = str(uuid4())
    config: RunnableConfig = {"configurable": {"thread_id": thread}, "recursion_limit": 100}
    state = app.invoke(initial(args.request, args.target), config)
    while state.get("__interrupt__"):
        print("\n".join(state["__interrupt__"][0].value), flush=True)
        state = app.invoke(Command(resume=input("Your answer: ")), config)
    out = args.output or Path("runs") / thread
    out.mkdir(parents=True, exist_ok=True)
    brief = Brief.model_validate(state["brief"])
    (out / "brief.md").write_text(markdown(brief))
    (out / "brief.json").write_text(brief.model_dump_json(indent=2))
    audit = {
        k: state[k]
        for k in ("as_of", "request", "history", "queries", "target", "evidence")
    }
    (out / "evidence.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False))
    print(markdown(brief))
    print("Saved to", out)


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        sys.exit("Run cancelled.")
    except Exception as exc:
        sys.exit(
            f"Run stopped ({type(exc).__name__}). Check model login, connectivity and available quota."
        )
