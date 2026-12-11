from collections import Counter
from datetime import date, timedelta
from statistics import median
from typing import Literal

from pydantic import BaseModel


class Insight(BaseModel):
    finding: str
    confidence: Literal["High", "Medium", "Low"]
    count: int
    ids: list[str]


class Brief(BaseModel):
    summary: str
    insights: list[Insight]
    title: str
    salary_band: str
    skills: list[str]
    outlook: Literal["Competitive", "Hard to fill", "Favourable"]
    reason: str
    notes: list[str]


def insight(finding, ids):
    return Insight(
        finding=finding,
        ids=ids,
        count=len(ids),
        confidence="High" if len(ids) >= 30 else "Medium" if len(ids) >= 10 else "Low",
    )


def percentile(values, fraction):
    pos = (len(values) - 1) * fraction
    i = int(pos)
    return values[i] + (values[min(i + 1, len(values) - 1)] - values[i]) * (pos - i)


def build_brief(s):
    rows = s["evidence"]
    ids = list(rows)
    n = len(ids)
    findings = [
        insight(f"{n} distinct relevant postings in the retrieved sample.", ids)
    ]
    recent = (date.fromisoformat(s["as_of"]) - timedelta(days=30)).isoformat()
    last_month = [i for i in ids if rows[i]["date"] >= recent]
    findings.append(
        insight(
            f"{len(last_month)} postings dated within the last 30 days.", last_month
        )
    )
    employers = Counter(r["employer"] for r in rows.values())
    for name, count in employers.most_common(3):
        findings.append(
            insight(
                f"{name} listed {count} postings.",
                [i for i in ids if rows[i]["employer"] == name],
            )
        )
    factors = {"annual": 1, "hourly": 2080, "daily": 260, "monthly": 12}
    salaries = {}
    disclosed = []
    for i, r in rows.items():
        lo, hi = r["low"], r["high"]
        if any(v is not None and v > 0 for v in (lo, hi)):
            disclosed.append(i)
        factor = factors.get(r["period"].lower())
        if factor and lo and hi and 0 < lo <= hi:
            salaries[i] = (lo + hi) * factor / 2
    findings.append(
        insight(
            f"Pay disclosed in {len(disclosed)}/{n} postings ({len(disclosed)/n:.0%})."
            if n
            else "Pay disclosure rate unavailable.",
            disclosed,
        )
    )
    pay = "Insufficient comparable pay evidence"
    if salaries:
        values = sorted(salaries.values())
        currency = rows[next(iter(salaries))]["currency"]
        interval = f"{currency} {percentile(values,.25):,.0f}–{percentile(values,.75):,.0f} per year"
        findings.append(
            insight(
                f"Median annualised midpoint {currency} {median(values):,.0f}. Middle 50% {interval}.",
                list(salaries),
            )
        )
        if len(values) >= 4:
            pay = interval
    skills = Counter(skill for r in rows.values() for skill in r["skills"])
    for skill, count in skills.most_common(5):
        findings.append(
            insight(
                f"{skill} appeared in {count} postings.",
                [i for i in ids if skill in rows[i]["skills"]],
            )
        )
    role = s["intake"]["role"].strip() or s["request"].strip() or "unspecified role"
    location = s["intake"]["location"].strip() or "unspecified location"
    title = Counter(r["title"] for r in rows.values()).most_common(1)
    outlook = (
        "Hard to fill"
        if len(employers) >= 10 and len(last_month) >= 20
        else "Competitive"
    )
    reason = (
        "Recent demand spans at least ten employers."
        if outlook == "Hard to fill"
        else "Several employers advertise this profile."
        if len(employers) >= 3
        else "Provisional category only. This sample gives too little evidence to assess competition."
    )
    return Brief(
        summary=f"The search for {role} in {location} found {n} relevant postings across {len(employers)} employers. {len(salaries)} postings contributed comparable pay ranges.",
        insights=findings,
        title=title[0][0] if title and title[0][1] > 1 else role,
        salary_band=pay,
        skills=[x for x, _ in skills.most_common(5)],
        outlook=outlook,
        reason=reason,
        notes=s["notes"]
        + [
            f"As of {s['as_of']}. Annualisation assumes 2,080 hours or 260 workdays. Figures use posting range midpoints.",
            "Outlook measures demand proxies only. Candidate supply and time to fill are unobserved.",
        ],
    )


def markdown(b):
    lines = ["# Talent market brief", "", b.summary, "", "## Evidence", ""]
    lines += [
        f"- **{i.confidence}** · {i.finding} (supporting postings: {i.count})"
        for i in b.insights
    ]
    lines += [
        "",
        "## Hiring recommendation",
        "",
        f"- Title: {b.title}",
        f"- Annual salary band: {b.salary_band}",
        "- Lead skills: " + (", ".join(b.skills) or "Insufficient evidence"),
        f"- Outlook: **{b.outlook}**. {b.reason}",
        "",
        "## Run notes",
        "",
    ] + ["- " + x for x in b.notes]
    return "\n".join(lines) + "\n"
