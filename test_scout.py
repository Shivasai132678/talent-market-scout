import os
import subprocess
import unittest
from unittest.mock import Mock, patch
from langchain_core.runnables import RunnableConfig
from langgraph.types import Command

import models
import scout
from jobs import Query
from models import Batch, Evaluation, Intake
from report import build_brief


def request(questions=()):
    return Intake(
        role="Analyst",
        location="New York City",
        country="us",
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
        text="Postgres and PostgreSQL",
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
                return request([] if data[1] else ["Which city?"])
            return Batch(
                postings=[
                    Evaluation(
                        id=r["id"],
                        relevant=True,
                        skills=["Postgres", "PostgreSQL", "invented"],
                    )
                    for r in data[1]
                ]
            )

        with patch("scout.structured", side_effect=analyze), patch.object(
            type(scout.search_jobs), "invoke", return_value=[row(1)]
        ):
            app = scout.graph()
            state = app.invoke(scout.initial("analyst", 6), self.config)
            self.assertTrue(state["__interrupt__"])
            self.query.assert_not_called()
            state = app.invoke(Command(resume="NYC"), self.config)
        self.assertEqual(len(state["queries"]), 3)
        self.assertEqual(state["evidence"]["1"]["skills"], ["postgresql"])
        self.assertEqual(state["brief"]["skills"], ["postgresql"])
        self.assertIn(
            "62,400", " ".join(x["finding"] for x in state["brief"]["insights"])
        )

    def test_source_failure(self):
        with patch("scout.structured", return_value=request()), patch.object(
            type(scout.search_jobs), "invoke", side_effect=TimeoutError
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

        with patch("scout.structured", side_effect=analyze), patch.object(
            type(scout.search_jobs), "invoke", return_value=[row(i) for i in range(205)]
        ):
            state = scout.graph().invoke(scout.initial("analyst NYC", 6), self.config)
        self.assertEqual(sum(sizes), 205)
        self.assertLessEqual(max(sizes), 12)
        self.assertEqual(len(state["evidence"]), 205)

    def test_unresolved_clarification(self):
        with patch("scout.structured", return_value=request(["Which specialty?"])):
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
        with patch("scout.structured", side_effect=[request(), batch]), patch.object(
            type(scout.search_jobs), "invoke", return_value=[row(1)]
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
        with patch(
            "scout.structured",
            side_effect=[request(), subprocess.TimeoutExpired("codex", 180), batch],
        ), patch.object(
            type(scout.search_jobs), "invoke", return_value=[row(i) for i in range(13)]
        ):
            state = scout.graph().invoke(scout.initial("analyst NYC", 1), self.config)
        self.assertEqual(list(state["evidence"]), ["12"])
        self.assertTrue(
            any("TimeoutExpired" in note for note in state["brief"]["notes"])
        )

    def test_anthropic_empty_tool_call_retried(self):
        expected = self.query.return_value
        with patch.dict(os.environ, SCOUT_BACKEND="anthropic"), patch(
            "models.model"
        ) as model:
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


if __name__ == "__main__":
    unittest.main()
