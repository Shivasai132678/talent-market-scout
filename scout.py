import argparse
from contextvars import ContextVar
from collections.abc import Callable
import json
import os
import sys
import re
from datetime import date
from pathlib import Path
from typing import TypedDict, Annotated
from operator import add
from langgraph.store.memory import InMemoryStore
from uuid import uuid4

from dotenv import load_dotenv
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt, Send

from jobs import Query, CURRENCIES, is_nyc_location, search_jobs
from models import Batch, Intake, active_backend, choose_query, structured
from report import Brief, build_brief, markdown

# Optional web progress callback. Never store a callable in a checkpoint.
progress: ContextVar[Callable[[str], None]] = ContextVar(
    "progress", default=lambda _: None
)

SKILL_ALIASES = {
    "postgres": "postgresql",
    "sql programming": "sql",
    "ms excel": "excel",
    "microsoft excel": "excel",
    "structured query language": "sql",
    "js": "javascript",
    "ts": "typescript",
    "py": "python",
    "k8s": "kubernetes",
    "powerbi": "power bi",
    "amazon web services": "aws",
    "google cloud platform": "gcp",
    "cicd": "ci/cd",
    "reactjs": "react",
    "react.js": "react",
    "nodejs": "node.js",
    "auto cad": "autocad",
    "arc gis": "arcgis",
    "ms word": "microsoft word",
    "tableau desktop": "tableau",
    "scikit learn": "scikit-learn",
    "sklearn": "scikit-learn",
}

NOISE_SKILLS = {
    "acrobat",
    "attention to detail",
    "ms office suite",
    "microsoft office suite",
    "adobe acrobat",
    "analytical skills",
    "communication",
    "communication skills",
    "interpersonal skills",
    "organizational skills",
    "problem solving",
    "problem-solving",
    "teamwork",
    "time management",
    "microsoft office",
    "ms office",
    "written communication",
    "verbal communication",
}


# Titles too broad to search without a specialty.
GENERIC_ROLES = {
    "engineer",
    "analyst",
    "developer",
    "manager",
    "consultant",
    "specialist",
    "associate",
    "technician",
    "designer",
}
# A state alone can mean statewide or one city, so it still needs a question.
US_STATES = {
    "alabama", "alaska", "arizona", "arkansas", "california", "colorado",
    "connecticut", "delaware", "florida", "georgia", "hawaii", "idaho",
    "illinois", "indiana", "iowa", "kansas", "kentucky", "louisiana", "maine",
    "maryland", "massachusetts", "michigan", "minnesota", "mississippi",
    "missouri", "montana", "nebraska", "nevada", "new hampshire", "new jersey",
    "new mexico", "new york", "north carolina", "north dakota", "ohio",
    "oklahoma", "oregon", "pennsylvania", "rhode island", "south carolina",
    "south dakota", "tennessee", "texas", "utah", "vermont", "virginia",
    "washington", "west virginia", "wisconsin", "wyoming",
}


def specific_request(result: Intake) -> bool:
    """A named title plus a city is clear enough to search without questions."""
    role = result.role.strip().casefold()
    place = result.location.strip().casefold()
    return bool(
        role
        and role not in GENERIC_ROLES
        and place
        and place not in US_STATES
        and len(result.country.strip()) == 2
    )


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
    quick: bool
    review_plan: bool
    plan: dict


def batch_size() -> int:
    raw = os.getenv("SCOUT_BATCH_SIZE", "").strip()
    if raw.isdigit() and int(raw) > 0:
        return min(20, int(raw))
    return 20 if active_backend() == "gemini" else 12


def normalize_skills(raw_skills: list[str], text: str) -> list[str]:
    lowered = text.casefold()
    cleaned = []
    for raw in raw_skills:
        skill = raw.strip().casefold()
        if not skill or not re.search(
            r"(?<!\w)" + re.escape(skill) + r"(?!\w)", lowered
        ):
            continue
        canonical = SKILL_ALIASES.get(skill, skill)
        if canonical in NOISE_SKILLS:
            continue
        cleaned.append(canonical)
    return sorted(set(cleaned))


def intake(state):
    progress.get()("Checking role and location")
    result = structured(
        Intake,
        "Resolve role, location, ISO country and optional constraints using the conversation. "
        "If materially ambiguous ask 1–3 focused questions. Accept explicit broad scopes. Never invent a specialty or city. "
        "Do not ask optional questions for specific titles such as Civil Engineer or Software Developer. A specific title and city must pass without questions. Use New York City for NYC. Ask about specialty for a generic title like Engineer or Analyst and city versus statewide for Texas unless already answered. Use empty strings for unresolved fields. Use two-letter country codes and keep the city or region in location without the country.",
        [state["request"], state["history"]],
    )
    # The model sometimes asks optional questions about a clear request. Code decides.
    if result.questions and not state["history"] and specific_request(result):
        result.questions = []
    if not result.questions:
        if (
            not result.role.strip()
            or result.role.strip().casefold() in {"engineer", "analyst"}
            and not state["history"]
        ):
            result.questions.append("Which role or specialty should I search for?")
        if not result.location.strip() or len(result.country.strip()) != 2:
            result.questions.append("Which city or region and country should I use?")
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
        "notes": state["notes"]
        + [f"Clarification: {' / '.join(questions)} — {answers}"],
    }


def plan_search(state):
    req = state["intake"]
    source = "nyc" if is_nyc_location(req["location"]) else "adzuna"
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
    progress.get()(
        "Planning search"
        if not state["queries"]
        else f"Broadening search · retry {len(state['queries'])} of 2"
    )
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
                f"Search planning stopped ({type(exc).__name__}). Check provider availability and quota before retrying. Reporting previously collected postings."
            ],
        }
    q = q.model_copy(
        update={
            "source": source,
            "country": req["country"].lower(),
            "location": "New York City" if source == "nyc" else req["location"],
        }
    )
    # A repeated phrase must widen the window, even if the planner repeats a call.
    previous = [
        x["days"]
        for x in state["queries"]
        if x["title"].strip().casefold() == q.title.strip().casefold()
    ]
    if previous and q.days <= max(previous):
        if max(previous) == 365:
            return {
                "blocked": True,
                "notes": notes
                + ["Planner repeated a full-year search. No duplicate request sent."],
            }
        q = q.model_copy(update={"days": min(365, max(previous) * 2)})
    return {"plan": q.model_dump()}


def approve(state):
    # The proposal is checkpointed before this node so replay never calls the planner twice.
    proposal = state["plan"]
    answer = interrupt({"plan": proposal, "target": state["target"]})
    if answer.get("cancel") is True:
        return {
            "blocked": True,
            "notes": state["notes"] + ["Search cancelled before fetching."],
        }
    approved = Query.model_validate(
        {**proposal, "title": answer["title"].strip(), "days": answer["days"]}
    )
    action = "Edited and approved" if approved.model_dump() != proposal else "Approved"
    return {
        "plan": approved.model_dump(),
        "notes": state["notes"]
        + [
            f"{action} initial search. Proposed {proposal['title']} over {proposal['days']} days. Approved {approved.title} over {approved.days} days."
        ],
    }


class Wave(TypedDict):
    groups: list[list[dict]]
    intake: dict
    results: Annotated[list, add]


def dispatch(wave):
    return [
        Send("analyse", {"index": i, "group": group, "intake": wave["intake"]})
        for i, group in enumerate(wave["groups"])
    ]


def analyse(task):
    req, group = task["intake"], task["group"]
    notes = []
    try:
        result = structured(
            Batch,
            "Assess role relevance and explicit constraints for each posting. Return one item per input ID. "
            "Mark a posting relevant only when the requested role is its main job. Mark gig, freelance AI-training, data-labelling, survey or unrelated roles that merely mention the role as not relevant. "
            "Extract up to 8 concrete technical, domain, tool, or certification skills explicitly named in the description as verbatim substrings. "
            "Exclude generic soft skills, duties, document viewers, and guessed skills.",
            [
                req,
                [{k: r[k] for k in ("id", "title", "location", "text")} for r in group],
            ],
        )
    except Exception as exc:
        notes.append(
            f"Model extraction unavailable for {len(group)} records ({type(exc).__name__}). No inferred evidence included."
        )
        return {"results": [(task["index"], None, notes[0])]}
    return {"results": [(task["index"], result, None)]}


def analysis_graph():
    builder = StateGraph(Wave)
    builder.add_node("analyse", analyse)
    builder.add_conditional_edges(START, dispatch, ["analyse"])
    builder.add_edge("analyse", END)
    return builder.compile(checkpointer=False)


ANALYSIS = analysis_graph()


def fetch(state):
    req = state["intake"]
    q = Query.model_validate(state["plan"])
    source = q.source
    notes = list(state["notes"])
    queries = state["queries"] + [q.model_dump()]
    notes.append(
        f"{source}: searched ‘{q.title}’ in {q.location}, previous {q.days} days."
    )
    try:
        progress.get()(
            f"Searching {source.upper() if source == 'nyc' else 'Adzuna'} for {q.title} in {q.location}"
        )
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
    items = list(fresh.values())
    size = batch_size()
    # Quick mode evaluates one batch at a time. Full review fans out in pairs.
    width = 1 if state.get("quick") else 2
    for idx in range(0, len(items), size * width):
        if state.get("quick") and len(evidence) >= state["target"]:
            notes.append(
                f"Target reached. Left {len(items) - idx} retrieved ads unevaluated. Results reflect only the reviewed sample."
            )
            break
        wave = items[idx : idx + size * width]
        progress.get()(
            f"Reviewing ads {idx + 1}–{idx + len(wave)} of {len(items)} · {len(evidence)} matches so far"
        )
        groups = [wave[j : j + size] for j in range(0, len(wave), size)]
        results = ANALYSIS.invoke({"groups": groups, "intake": req})["results"]
        for index, result, error in sorted(results):
            if error:
                notes.append(error)
                continue
            group = groups[index]
            by_id = {r.id: r for r in result.postings}
            for row in group:
                i = row["id"]
                decision = by_id.get(i)
                if decision is None:
                    notes.append(f"Posting {i} omitted by extraction model.")
                    continue
                seen.add(i)
                if decision.relevant:
                    evidence[i] = dict(
                        row, skills=normalize_skills(decision.skills, row["text"])
                    )
    notes.append(
        f"Retrieved records: {len(rows)}. New IDs: {len(items)}. Relevant postings so far: {len(evidence)}."
    )
    return {
        "queries": queries,
        "notes": notes,
        "seen": sorted(seen),
        "evidence": evidence,
    }


def finish(state):
    progress.get()("Calculating pay and writing the brief")
    notes = list(state["notes"])
    if len(state["evidence"]) < state["target"]:
        notes.append(
            f"Below target of {state['target']} postings. Treat results as directional."
        )
    notes.append(
        f"Analysed {len(state['evidence'])} relevant postings from {len(state['seen'])} evaluated IDs. Target {state['target']}."
    )
    if state["queries"]:
        notes.append(
            "NYC Open Data covers municipal agencies only. Worksites may be outside the city."
            if state["queries"][0]["source"] == "nyc"
            else "Adzuna sample only. Predicted salaries excluded. Pay uses local currency without FX conversion."
        )
    if state["intake"].get("constraints"):
        notes.append("Requested preferences: " + state["intake"]["constraints"])
    return {"brief": build_brief(dict(state, notes=notes)).model_dump()}


preferences = InMemoryStore()


def graph():
    g = StateGraph(State)
    g.add_node("intake", intake)
    g.add_node("clarify", clarify)
    g.add_node("plan_search", plan_search)
    g.add_node("approve", approve)
    g.add_node("fetch", fetch)
    g.add_node("finish", finish)
    g.add_edge(START, "intake")
    g.add_conditional_edges(
        "intake",
        lambda s: "finish"
        if s.get("blocked")
        else "clarify"
        if s["intake"]["questions"]
        else "plan_search",
        ["clarify", "plan_search", "finish"],
    )
    g.add_edge("clarify", "intake")
    g.add_conditional_edges(
        "plan_search",
        lambda s: "finish"
        if s.get("blocked")
        else "approve"
        if s.get("review_plan") and not s["queries"]
        else "fetch",
        ["finish", "approve", "fetch"],
    )
    g.add_conditional_edges(
        "approve",
        lambda s: "finish" if s.get("blocked") else "fetch",
        ["finish", "fetch"],
    )
    g.add_conditional_edges(
        "fetch",
        lambda s: "plan_search"
        if not s.get("blocked")
        and len(s["queries"]) < 3
        and len(s["evidence"]) < s["target"]
        else "finish",
        ["plan_search", "finish"],
    )
    g.add_edge("finish", END)
    return g.compile(checkpointer=InMemorySaver(), store=preferences)


def initial(request, target, quick=False, review_plan=False):
    return State(
        request=request,
        quick=quick,
        review_plan=review_plan,
        target=target,
        history=[],
        queries=[],
        as_of=date.today().isoformat(),
        seen=[],
        evidence={},
        notes=[],
    )


def save_outputs(state: dict, out: Path) -> Brief:
    out.mkdir(parents=True, exist_ok=True)
    brief = Brief.model_validate(state["brief"])
    (out / "brief.md").write_text(markdown(brief))
    (out / "brief.json").write_text(brief.model_dump_json(indent=2))
    audit = {
        k: state[k]
        for k in ("as_of", "request", "history", "queries", "target", "evidence")
    }
    (out / "evidence.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False))
    return brief


def main():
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
    config: RunnableConfig = {
        "configurable": {"thread_id": thread},
        "recursion_limit": 100,
    }
    state = app.invoke(initial(args.request, args.target), config)
    while state.get("__interrupt__"):
        print("\n".join(state["__interrupt__"][0].value), flush=True)
        state = app.invoke(Command(resume=input("Your answer: ")), config)
    out = args.output or Path("runs") / thread
    brief = save_outputs(state, out)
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
