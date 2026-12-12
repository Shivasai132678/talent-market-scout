import tempfile
import unittest
import os
from pathlib import Path
from threading import Barrier
from unittest.mock import patch, Mock

from starlette.testclient import TestClient
from langgraph.store.memory import InMemoryStore

import app
import models
import scout
from test_scout import request, row, vague


class InterviewTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.enterContext(patch.object(app, "RUNS_DIR", Path(tmp.name)))
        self.enterContext(patch.object(app, "GRAPH_APP", scout.graph()))
        self.client = self.enterContext(TestClient(app.app))
        self.client.get("/api/info")
        self.query = scout.Query(
            source="nyc",
            title="Analyst",
            country="us",
            location="New York City",
            days=30,
        )
        self.plan = self.enterContext(
            patch("scout.choose_query", return_value=self.query)
        )
        self.jobs = self.enterContext(
            patch.object(type(scout.search_jobs), "invoke", return_value=[row(1)])
        )
        self.llm = self.enterContext(patch("scout.structured", return_value=request()))

    def start(self):
        response = self.client.post(
            "/api/runs",
            json={
                "request": "Data Analyst NYC",
                "review_plan": True,
                "target": 1,
                "remember": True,
            },
        )
        return response.json()

    def test_edit_after_clarification(self):
        self.llm.side_effect = [
            vague(["Which role?"]),
            request(),
            models.Batch(
                postings=[models.Evaluation(id="1", relevant=True, skills=[])]
            ),
        ]
        paused = self.start()
        self.assertEqual(paused["status"], "paused")
        url = "/api/runs/" + paused["thread_id"] + "/resume"
        plan = self.client.post(url, json={"answer": "Data analyst"}).json()
        self.assertEqual(plan["status"], "plan")
        self.assertEqual(plan["thread_id"], paused["thread_id"])
        self.assertEqual(
            self.client.post(
                url, json={"plan": {"days": 400, "title": "Test"}}
            ).status_code,
            400,
        )
        self.jobs.assert_not_called()
        result = self.client.post(
            url,
            json={"plan": {"title": "Data Analyst", "days": 15, "location": "Boston"}},
        ).json()
        self.assertEqual(result["status"], "completed")
        self.plan.assert_called_once()
        self.jobs.assert_called_once_with(
            dict(self.query.model_dump(), title="Data Analyst", days=15)
        )
        self.assertEqual(
            self.client.post(url, json={"plan": {"cancel": True}}).status_code, 409
        )

    def test_cancel(self):
        url = "/api/runs/" + self.start()["thread_id"] + "/resume"
        self.assertEqual(
            self.client.post(url, json={"plan": {"cancel": True}}).json()["status"],
            "cancelled",
        )
        self.jobs.assert_not_called()

    def test_memory_isolation_restart_and_reset(self):
        self.start()
        with patch.object(scout, "preferences", InMemoryStore()):
            self.assertTrue(
                self.client.get("/api/info").json()["preferences"]["review_plan"]
            )
            with TestClient(app.app) as other:
                self.assertFalse(other.get("/api/info").json()["preferences"])
            self.llm.return_value = vague(["Which role?"])
            self.client.post(
                "/api/runs", json={"request": "Analyst", "remember": False}
            )
            self.assertFalse(self.client.get("/api/info").json()["preferences"])

    def test_parallel_send_and_merge(self):
        sync = Barrier(2, timeout=3)

        def analyse(schema, prompt, data):
            if schema is models.Intake:
                return request()
            sync.wait()
            return models.Batch(
                postings=[
                    models.Evaluation(id=r["id"], relevant=True, skills=[])
                    for r in data[1]
                ]
            )

        self.llm.side_effect = analyse
        self.jobs.return_value = [row(i) for i in range(4)]
        with patch.dict(os.environ, SCOUT_BATCH_SIZE="2"):
            state = scout.graph().invoke(
                scout.initial("Data analyst NYC", 1),
                {"configurable": {"thread_id": "parallel"}},
            )
        self.assertEqual(list(state["evidence"]), ["0", "1", "2", "3"])

    def test_google_tool_retry(self):
        with (
            patch.dict(os.environ, SCOUT_BACKEND="gemini"),
            patch("models.chat_model") as model,
        ):
            bound = model.return_value.bind_tools.return_value
            bound.invoke.side_effect = [
                TimeoutError(),
                Mock(
                    tool_calls=[
                        {"name": "search_jobs", "args": self.query.model_dump()}
                    ]
                ),
            ]
            self.assertEqual(models.choose_query("Plan", []), self.query)
            self.assertEqual(bound.invoke.call_count, 2)
