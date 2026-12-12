import os
from uuid import uuid4
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from langchain_core.runnables import RunnableConfig
from langgraph.types import Command
from starlette.testclient import TestClient

import app as web_app
import jobs
import models
import scout
from jobs import Query, is_nyc_location
from models import Batch, Evaluation, Intake
from report import build_brief


def request(questions=()):
    return Intake(
        role="Data Analyst",
        location="New York City",
        country="us",
        constraints="",
        questions=list(questions),
    )


def vague(questions):
    """An unresolved first answer: a generic title and no market yet."""
    return Intake(
        role="Analyst",
        location="",
        country="",
        constraints="",
        questions=list(questions),
    )


def row(i):
    return dict(
        id=str(i),
        title="Analyst",
        date="2026-10-01",
        employer="Agency",
        location="NYC",
        url="https://example.org",
        low=20,
        high=40,
        period="Hourly",
        currency="USD",
        text="Postgres and PostgreSQL and Acrobat and analytical skills",
    )


class GraphTests(unittest.TestCase):
    def setUp(self):
        self.query = patch(
            "scout.choose_query",
            return_value=Query(
                source="nyc",
                location="New York City",
                country="us",
                title="analyst",
                days=30,
            ),
        ).start()
        self.addCleanup(patch.stopall)
        self.config: RunnableConfig = {"configurable": {"thread_id": "test"}}

    def test_resume_broaden_and_deduplicate(self):
        def analyze(schema, prompt, data):
            if schema is Intake:
                return request() if data[1] else vague(["Which city?"])
            return Batch(
                postings=[
                    Evaluation(
                        id=r["id"],
                        relevant=True,
                        skills=[
                            "Postgres",
                            "PostgreSQL",
                            "Acrobat",
                            "analytical skills",
                            "invented",
                        ],
                    )
                    for r in data[1]
                ]
            )

        with (
            patch("scout.structured", side_effect=analyze),
            patch.object(type(scout.search_jobs), "invoke", return_value=[row(1)]),
        ):
            app = scout.graph()
            state = app.invoke(scout.initial("analyst", 6), self.config)
            self.assertTrue(state["__interrupt__"])
            self.query.assert_not_called()
            state = app.invoke(Command(resume="NYC"), self.config)
        self.assertEqual(len(state["queries"]), 3)
        self.assertEqual([q["days"] for q in state["queries"]], [30, 60, 120])
        self.assertEqual(state["evidence"]["1"]["skills"], ["postgresql"])
        self.assertEqual(state["brief"]["skills"], ["postgresql"])
        findings = " ".join(x["finding"] for x in state["brief"]["insights"])
        self.assertIn("62,400", findings)
        self.assertIn("listed 1 posting.", findings)
        self.assertIn("appeared in 1 posting.", findings)
        self.assertNotIn("1 postings", findings)

    def test_source_failure(self):
        with (
            patch("scout.structured", return_value=request()),
            patch.object(type(scout.search_jobs), "invoke", side_effect=TimeoutError),
        ):
            state = scout.graph().invoke(scout.initial("analyst NYC", 3), self.config)
        self.assertTrue(state["blocked"])
        self.assertIn("Insufficient", state["brief"]["salary_band"])

    def test_large_result(self):
        sizes = []

        def analyze(schema, prompt, data):
            if schema is Intake:
                return request()
            sizes.append(len(data[1]))
            return Batch(
                postings=[
                    Evaluation(id=r["id"], relevant=True, skills=[]) for r in data[1]
                ]
            )

        with (
            patch("scout.structured", side_effect=analyze),
            patch.object(
                type(scout.search_jobs),
                "invoke",
                return_value=[row(i) for i in range(205)],
            ),
        ):
            state = scout.graph().invoke(scout.initial("analyst NYC", 6), self.config)
        self.assertEqual(sum(sizes), 205)
        self.assertLessEqual(max(sizes), 20)
        self.assertEqual(len(state["evidence"]), 205)

    def test_quick_review_stops_after_target_batch(self):
        def analyze(schema, prompt, data):
            if schema is Intake:
                return request()
            return Batch(
                postings=[
                    Evaluation(id=r["id"], relevant=int(r["id"]) % 2 == 0, skills=[])
                    for r in data[1]
                ]
            )

        with (
            patch.dict(os.environ, SCOUT_BATCH_SIZE="12"),
            patch("scout.structured", side_effect=analyze),
            patch.object(
                type(scout.search_jobs),
                "invoke",
                return_value=[row(i) for i in range(100)],
            ),
        ):
            state = scout.graph().invoke(
                scout.initial("Data Analyst NYC", 12, quick=True), self.config
            )
        self.assertEqual(len(state["seen"]), 24)
        self.assertEqual(len(state["evidence"]), 12)
        self.assertEqual(len(state["queries"]), 1)
        self.assertIn("Left 76", " ".join(state["brief"]["notes"]))

    def test_quick_review_does_not_skip_sparse_batches(self):
        def analyze(schema, prompt, data):
            if schema is Intake:
                return request()
            return Batch(
                postings=[
                    Evaluation(id=r["id"], relevant=r["id"] == "23", skills=[])
                    for r in data[1]
                ]
            )

        with (
            patch("scout.structured", side_effect=analyze),
            patch.object(
                type(scout.search_jobs),
                "invoke",
                return_value=[row(i) for i in range(24)],
            ),
        ):
            state = scout.graph().invoke(
                scout.initial("Data Analyst NYC", 6, quick=True), self.config
            )
        self.assertEqual(len(state["seen"]), 24)
        self.assertEqual(list(state["evidence"]), ["23"])
        self.assertEqual(len(state["queries"]), 3)
        self.assertIn("Below target", " ".join(state["brief"]["notes"]))

    def test_web_full_review_and_progress_cleanup(self):
        key = str(uuid4())
        stages = []

        def analyze(schema, prompt, data):
            stages.append(web_app._progress.get(key))
            if schema is Intake:
                return request()
            return Batch(
                postings=[
                    Evaluation(id=r["id"], relevant=True, skills=[]) for r in data[1]
                ]
            )

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(web_app, "RUNS_DIR", Path(tmp)),
            patch.object(web_app, "GRAPH_APP", scout.graph()),
            patch("scout.structured", side_effect=analyze),
            patch.object(
                type(scout.search_jobs),
                "invoke",
                return_value=[row(i) for i in range(25)],
            ),
            TestClient(web_app.app) as client,
        ):
            response = client.post(
                "/api/runs",
                headers={"X-Progress-ID": key},
                json={"request": "Data Analyst NYC", "target": 1, "quick": False},
            )
            self.assertEqual(len(response.json()["evidence"]["evidence"]), 25)
            self.assertEqual(stages[0], "Checking role and location")
            self.assertTrue(stages[-1].startswith("Reviewing ads"))
            self.assertIsNone(client.get("/api/progress/" + key).json()["stage"])
            self.assertNotIn(key, web_app._progress)

    def test_unresolved_clarification(self):
        with patch("scout.structured", return_value=vague(["Which specialty?"])):
            app = scout.graph()
            state = app.invoke(scout.initial("analyst", 3), self.config)
            for _ in range(3):
                state = app.invoke(Command(resume="unsure"), self.config)
            self.assertTrue(state["blocked"])
            self.query.assert_not_called()

    def test_planning_failure_preserves_evidence(self):
        self.query.side_effect = [
            self.query.return_value,
            RuntimeError("planner unavailable"),
        ]
        batch = Batch(postings=[Evaluation(id="1", relevant=True, skills=[])])
        with (
            patch("scout.structured", side_effect=[request(), batch]),
            patch.object(type(scout.search_jobs), "invoke", return_value=[row(1)]),
        ):
            state = scout.graph().invoke(scout.initial("analyst NYC", 6), self.config)
        self.assertTrue(state["blocked"])
        self.assertEqual(list(state["evidence"]), ["1"])
        self.assertTrue(
            any("Search planning stopped" in note for note in state["brief"]["notes"])
        )

    def test_empty_intake_labels(self):
        intake = request().model_dump()
        intake.update(role=" ", location="")
        brief = build_brief(dict(scout.initial("Engineer", 3), intake=intake))
        self.assertIn("Engineer in unspecified location", brief.summary)

    def test_failed_batch_keeps_next_batch(self):
        batch = Batch(postings=[Evaluation(id="12", relevant=True, skills=[])])

        def one_timeout(schema, prompt, data):
            if schema is Intake:
                return request()
            if data[1][0]["id"] == "0":
                raise subprocess.TimeoutExpired("codex", 180)
            return batch

        with (
            patch.dict(os.environ, {"SCOUT_BATCH_SIZE": "12"}),
            patch(
                "scout.structured",
                side_effect=one_timeout,
            ),
            patch.object(
                type(scout.search_jobs),
                "invoke",
                return_value=[row(i) for i in range(13)],
            ),
        ):
            state = scout.graph().invoke(scout.initial("analyst NYC", 1), self.config)
        self.assertEqual(list(state["evidence"]), ["12"])
        self.assertTrue(
            any("TimeoutExpired" in note for note in state["brief"]["notes"])
        )

    def test_anthropic_empty_tool_call_retried(self):
        expected = self.query.return_value
        with (
            patch.dict(os.environ, SCOUT_BACKEND="anthropic"),
            patch("models.model") as model,
        ):
            bound = model.return_value.bind_tools.return_value
            bound.invoke.side_effect = [
                Mock(tool_calls=[]),
                Mock(
                    tool_calls=[{"name": "search_jobs", "args": expected.model_dump()}]
                ),
            ]
            self.assertEqual(models.choose_query("search", {}), expected)
            self.assertEqual(bound.invoke.call_count, 2)

    def test_partial_salary(self):
        r = dict(row(1), high=None, skills=[])
        s = dict(
            scout.initial("analyst", 1),
            intake=request().model_dump(),
            evidence={"1": r},
        )
        brief = build_brief(s)
        self.assertIn("Insufficient", brief.salary_band)
        self.assertTrue(any("100%" in x.finding for x in brief.insights))

    def test_auto_backend_selection(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(models.active_backend(), "codex")
        with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "sk-test"}, clear=True):
            self.assertEqual(models.active_backend(), "anthropic")
        with patch.dict(os.environ, {"GOOGLE_API_KEY": "g-test"}, clear=True):
            self.assertEqual(models.active_backend(), "gemini")
        with patch.dict(
            os.environ,
            {"SCOUT_BACKEND": "codex", "ANTHROPIC_API_KEY": "sk-test"},
            clear=True,
        ):
            self.assertEqual(models.active_backend(), "codex")

    def test_nyc_locations_and_adzuna_pagination(self):
        self.assertTrue(is_nyc_location("Manhattan"))
        self.assertTrue(is_nyc_location("New York"))
        self.assertFalse(is_nyc_location("Austin, TX"))
        page1 = {
            "results": [
                {
                    "id": str(i),
                    "title": "Data Analyst",
                    "company": {"display_name": "Acme"},
                    "location": {"display_name": "Bangalore"},
                    "created": "2026-12-01T00:00:00Z",
                    "description": "SQL and Python",
                    "redirect_url": "https://example.org",
                    "salary_is_predicted": "0",
                    "salary_min": 800000,
                    "salary_max": 1200000,
                }
                for i in range(50)
            ]
        }
        page2 = {
            "results": [
                {
                    "id": "51",
                    "title": "Data Analyst",
                    "company": {"display_name": "Beta"},
                    "location": {"display_name": "Bangalore"},
                    "created": "2026-12-02T00:00:00Z",
                    "description": "SQL",
                    "redirect_url": "https://example.org",
                    "salary_is_predicted": "1",
                }
            ]
        }
        with (
            patch.dict(os.environ, {"ADZUNA_APP_ID": "id", "ADZUNA_APP_KEY": "key"}),
            patch("jobs.get_json", side_effect=[page1, page2]) as mock_get,
        ):
            rows = jobs.search_jobs.invoke(
                dict(
                    source="adzuna",
                    title="Data Analyst",
                    location="Bangalore",
                    country="in",
                    days=30,
                )
            )
        self.assertEqual(mock_get.call_count, 2)
        self.assertEqual(len(rows), 51)
        self.assertIsNone(rows[-1]["low"])

    def test_web_ui_pause_and_resume(self):
        def analyze(schema, prompt, data):
            if schema is Intake:
                return request() if data[1] else vague(["Which specialty?"])
            return Batch(
                postings=[
                    Evaluation(id=r["id"], relevant=True, skills=["Postgres"])
                    for r in data[1]
                ]
            )

        with tempfile.TemporaryDirectory() as tmp:
            with (
                patch.object(web_app, "RUNS_DIR", Path(tmp)),
                patch.object(web_app, "GRAPH_APP", scout.graph()),
                patch("scout.structured", side_effect=analyze),
                patch.object(type(scout.search_jobs), "invoke", return_value=[row(1)]),
            ):
                client = TestClient(web_app.app)
                self.assertEqual(client.get("/").status_code, 200)
                self.assertEqual(client.get("/api/info").status_code, 200)
                self.assertEqual(client.get("/api/samples/clear").status_code, 200)

                started = client.post(
                    "/api/runs", json={"request": "Analyst", "target": 1}
                )
                self.assertEqual(started.status_code, 200)
                body = started.json()
                self.assertEqual(body["status"], "paused")
                self.assertEqual(body["questions"], ["Which specialty?"])

                resumed = client.post(
                    f"/api/runs/{body['thread_id']}/resume",
                    json={"answer": "Data analyst in NYC"},
                )
                self.assertEqual(resumed.status_code, 200)
                done = resumed.json()
                self.assertEqual(done["status"], "completed")
                self.assertEqual(done["brief"]["skills"], ["postgresql"])


if __name__ == "__main__":
    unittest.main()
