"""Repeatable checks on provider boundaries and saved evidence, without API calls."""

import json
import os
import unittest
from pathlib import Path
from statistics import median, quantiles
from unittest.mock import Mock, patch

import httpx
from starlette.testclient import TestClient

import app
import jobs
import report
import scout
from models import Intake


class EvidenceTests(unittest.TestCase):
    def test_samples_are_auditable(self):
        for name in ("clear", "clarified"):
            folder = Path(__file__).parent / "samples" / name
            audit = json.loads((folder / "evidence.json").read_text())
            brief = report.Brief.model_validate_json(
                (folder / "brief.json").read_text()
            )
            self.assertEqual(report.markdown(brief), (folder / "brief.md").read_text())
            self.assertEqual(bool(audit["history"]), name == "clarified")
            rows = audit["evidence"]
            self.assertEqual(set(brief.insights[0].ids), set(rows))
            for item in brief.insights:
                self.assertEqual(item.count, len(set(item.ids)))
                self.assertTrue(set(item.ids) <= rows.keys())
            salaries = [
                (r["low"] + r["high"]) / 2
                for r in rows.values()
                if r["period"].lower() == "annual" and r["low"] and r["high"]
            ]
            q1, _, q3 = quantiles(salaries, method="inclusive")
            self.assertEqual(brief.salary_band, f"USD {q1:,.0f}–{q3:,.0f} per year")
            self.assertIn(f"USD {median(salaries):,.0f}", brief.model_dump_json())

    def test_skill_boundaries(self):
        self.assertEqual(
            scout.normalize_skills(
                ["R", "JS", "SQL", "Postgres", "PostgreSQL"],
                "Require Postgres or PostgreSQL",
            ),
            ["postgresql"],
        )

    def test_malformed_pay_keeps_the_ad(self):
        ad = jobs.Posting(
            id="1",
            title="Analyst",
            employer="City",
            date="2026-11-01",
            location="NYC",
            text="",
            url="",
            currency="USD",
            low="N/A",
            high="120,000",
        )
        self.assertIsNone(ad.low)
        self.assertEqual(ad.high, 120000)

    def test_equivalent_hourly_and_annual_ranges(self):
        rows = {
            str(i): dict(
                title="Engineer",
                employer="City",
                date="2026-12-10",
                skills=[],
                currency="USD",
                period=period,
                low=value,
                high=value,
            )
            for i, (period, value) in enumerate(
                [("Hourly", 50), ("Annual", 104000), ("Monthly", 9000), ("Daily", 400)]
            )
        }
        state = dict(
            scout.initial("Engineer", 4),
            as_of="2026-12-12",
            evidence=rows,
            intake={"role": "Engineer", "location": "NYC"},
        )
        self.assertEqual(
            report.build_brief(state).salary_band, "USD 104,000–105,000 per year"
        )

    def test_rate_limit_then_success(self):
        response = Mock(status_code=200)
        response.json.return_value = []
        with (
            patch(
                "jobs.httpx.get",
                side_effect=[
                    Mock(status_code=429, headers={"Retry-After": "2"}),
                    response,
                ],
            ) as get,
            patch("jobs.time.sleep") as sleep,
        ):
            self.assertEqual(jobs.get_json("https://example.org", {}), [])
            self.assertEqual(get.call_count, 2)
            sleep.assert_called_once_with(2)

    def test_timeout_bounded(self):
        with patch("jobs.httpx.get", side_effect=httpx.ReadTimeout("timeout")) as get:
            with self.assertRaises(httpx.ReadTimeout):
                jobs.get_json("https://example.org", {})
            self.assertEqual(get.call_count, 2)

    def test_generic_request_never_fetches_without_clarification(self):
        unresolved = Intake(
            role="Engineer",
            location="Texas",
            country="us",
            constraints="",
            questions=[],
        )
        with (
            patch("scout.structured", return_value=unresolved),
            patch("scout.choose_query") as plan,
        ):
            result = scout.graph().invoke(
                scout.initial("Engineer, Texas", 6),
                {"configurable": {"thread_id": "generic"}},
            )
            self.assertTrue(result["__interrupt__"])
            plan.assert_not_called()

    def test_missing_session_and_invalid_request(self):
        with TestClient(app.app) as client:
            self.assertEqual(
                client.post(
                    "/api/runs/expired/resume", json={"answer": "NYC"}
                ).status_code,
                409,
            )
            self.assertEqual(client.post("/api/runs", json=[]).status_code, 400)

    def test_batch_limit(self):
        with patch.dict(os.environ, SCOUT_BATCH_SIZE="500"):
            self.assertEqual(scout.batch_size(), 20)
