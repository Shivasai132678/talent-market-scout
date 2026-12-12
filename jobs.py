"""Public postings adapters. Only validated search parameters reach the providers."""

import math
import os
import re
import time
from datetime import date, timedelta
from typing import Literal

import httpx
from langchain_core.tools import tool
from pydantic import BaseModel, Field, field_validator

NYC = "https://data.cityofnewyork.us/resource/kpav-sd4t.json"
NYC_LOCATIONS = {
    "nyc",
    "new york",
    "new york city",
    "new york, ny",
    "new york city, ny",
    "manhattan",
    "brooklyn",
    "queens",
    "bronx",
    "staten island",
}
CURRENCIES = {
    "us": "USD",
    "gb": "GBP",
    "in": "INR",
    "ca": "CAD",
    "au": "AUD",
    "de": "EUR",
    "fr": "EUR",
}


def is_nyc_location(location: str) -> bool:
    return location.strip().casefold() in NYC_LOCATIONS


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

    @field_validator("low", "high", mode="before")
    @classmethod
    def clean_amount(cls, value):
        try:
            number = float(str(value).replace(",", ""))
        except (ValueError, TypeError):
            return None
        return number if math.isfinite(number) and number > 0 else None


class Query(BaseModel):
    source: Literal["nyc", "adzuna"]
    title: str = Field(min_length=2, max_length=80)
    location: str = Field(min_length=2)
    country: str = Field(pattern="^[a-z]{2}$")
    days: int = Field(ge=1, le=365)


def get_json(url, params):
    try:
        response = httpx.get(url, params=params, timeout=20)
    except httpx.TransportError:
        response = None
    if response is not None and response.status_code in (429, 500, 502, 503, 504):
        delay = response.headers.get("Retry-After", "1")
        time.sleep(min(5, int(delay)) if delay.isdigit() else 1)
        response = None
    if response is None:
        response = httpx.get(url, params=params, timeout=20)
    response.raise_for_status()
    return response.json()


@tool(args_schema=Query)
def search_jobs(
    source: str, title: str, location: str, country: str, days: int
) -> list[dict]:
    """Search recent real job postings. NYC covers municipal agencies only. Adzuna covers configured countries."""
    rows = []
    if source == "nyc":
        if not is_nyc_location(location):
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
                    location=(r.get("work_location") or ""),
                    currency="USD",
                    low=r.get("salary_range_from"),
                    high=r.get("salary_range_to"),
                    period=(r.get("salary_frequency") or ""),
                    text=(r.get("preferred_skills") or "")[:1500]
                    + " "
                    + (r.get("job_description") or "")[:1500],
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
        for page in (1, 2):
            results = get_json(
                f"https://api.adzuna.com/v1/api/jobs/{country}/search/{page}", params
            ).get("results", [])
            for r in results:
                disclosed = str(r.get("salary_is_predicted", "1")) == "0"
                rows.append(
                    Posting(
                        id=str(r["id"]),
                        title=r["title"],
                        employer=(r.get("company") or {}).get(
                            "display_name", "Unknown"
                        ),
                        location=(r.get("location") or {}).get("display_name", ""),
                        date=r["created"][:10],
                        text=(r.get("description") or "")[:3000],
                        url=r["redirect_url"],
                        low=r.get("salary_min") if disclosed else None,
                        high=r.get("salary_max") if disclosed else None,
                        period="Annual",
                        currency=CURRENCIES[country],
                    )
                )
            if len(results) < 50:
                break
    return [row.model_dump() for row in rows]
