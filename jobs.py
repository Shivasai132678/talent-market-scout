"""Public postings adapters. Only validated search parameters reach the providers."""
import os
import re
import time
from datetime import date, timedelta
from typing import Literal

import httpx
from langchain_core.tools import tool
from pydantic import BaseModel, Field

NYC = "https://data.cityofnewyork.us/resource/kpav-sd4t.json"
CURRENCIES = {
    "us": "USD",
    "gb": "GBP",
    "in": "INR",
    "ca": "CAD",
    "au": "AUD",
    "de": "EUR",
    "fr": "EUR",
}


class Posting(BaseModel):
    id: str
    title: str
    employer: str
    date: str
    location: str
    text: str
    url: str
    low: float | None = None
    high: float | None = None
    period: str = ""
    currency: str


class Query(BaseModel):
    source: Literal["nyc", "adzuna"]
    title: str = Field(min_length=2, max_length=80)
    location: str = Field(min_length=2)
    country: str = Field(pattern="^[a-z]{2}$")
    days: int = Field(ge=1, le=365)


def get_json(url, params):
    for attempt in range(2):
        try:
            response = httpx.get(url, params=params, timeout=20)
            if attempt == 0 and response.status_code in (429, 500, 502, 503, 504):
                time.sleep(
                    min(5, int(response.headers.get("Retry-After", "1")))
                    if response.headers.get("Retry-After", "1").isdigit()
                    else 1
                )
                continue
            response.raise_for_status()
            return response.json()
        except httpx.TransportError:
            if attempt:
                raise


@tool(args_schema=Query)
def search_jobs(
    source: str, title: str, location: str, country: str, days: int
) -> list[dict]:
    """Search recent real job postings. NYC covers municipal agencies only. Adzuna covers configured countries."""
    rows = []
    if source == "nyc":
        if location.lower().strip() not in {"nyc", "new york city", "new york, ny"}:
            raise ValueError("NYC municipal search requires New York City as location.")
        phrase = re.sub(r"[^\w -]", "", title).lower().strip()
        if not phrase:
            raise ValueError("Use a searchable title.")
        cutoff = (date.today() - timedelta(days=days)).isoformat()
        where = f"posting_type='External' AND contains(lower(business_title), '{phrase}') AND posting_date >= '{cutoff}'"
        for r in get_json(
            NYC, {"$where": where, "$limit": 250, "$order": "posting_date DESC,job_id"}
        ):
            rows.append(
                Posting(
                    id=r["job_id"],
                    title=r["business_title"],
                    employer=r["agency"],
                    date=r["posting_date"][:10],
                    location=r.get("work_location", ""),
                    currency="USD",
                    low=r.get("salary_range_from"),
                    high=r.get("salary_range_to"),
                    period=r.get("salary_frequency", ""),
                    text=r.get("preferred_skills", "")[:1500]
                    + " "
                    + r.get("job_description", "")[:1500],
                    url=NYC + "?job_id=" + r["job_id"],
                )
            )
    else:
        if not all(os.getenv(k) for k in ("ADZUNA_APP_ID", "ADZUNA_APP_KEY")):
            raise ValueError("Configure Adzuna credentials for this market.")
        if country not in CURRENCIES:
            raise ValueError("Country outside supported currency coverage.")
        params = dict(
            app_id=os.environ["ADZUNA_APP_ID"],
            app_key=os.environ["ADZUNA_APP_KEY"],
            what=title,
            where=location,
            max_days_old=days,
            results_per_page=50,
        )
        for r in get_json(
            f"https://api.adzuna.com/v1/api/jobs/{country}/search/1", params
        )["results"]:
            disclosed = str(r.get("salary_is_predicted", "1")) == "0"
            rows.append(
                Posting(
                    id=str(r["id"]),
                    title=r["title"],
                    employer=r.get("company", {}).get("display_name", "Unknown"),
                    location=r.get("location", {}).get("display_name", ""),
                    date=r["created"][:10],
                    text=r.get("description", "")[:3000],
                    url=r["redirect_url"],
                    low=r.get("salary_min") if disclosed else None,
                    high=r.get("salary_max") if disclosed else None,
                    period="Annual",
                    currency=CURRENCIES[country],
                )
            )
    return [row.model_dump() for row in rows]
