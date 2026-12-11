# Talent Market Scout

Turn a hiring request into a market brief with demand, salary, skill and hiring recommendations. Each insight lists the IDs of the postings behind it. For a quick review, open the [clear request](samples/clear/brief.md), the [clarified request](samples/clarified/brief.md) or the [design write-up](WRITEUP.md).

## Run it

Use Python 3.12 with either an Anthropic API key or a signed-in Codex CLI. For API-only setup, copy `.env.example` to `.env`, set `SCOUT_BACKEND=anthropic` and `ANTHROPIC_API_KEY`, and skip `codex login`. Development used Codex 0.175.0. The CLI backend uses your account's model quota. The NYC municipal source requires no jobs API key.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
codex login
python scout.py "Civil Engineer, New York City municipal agencies" --target 6
python scout.py "Analyst"
```

For the second command, try “Data analyst roles at New York City municipal agencies” when prompted. Each invocation has its own thread. Leave the process running while answering a clarification.

To use the native LangChain model binding, copy `.env.example` to `.env`, set `SCOUT_BACKEND=anthropic` and supply `ANTHROPIC_API_KEY` and an accessible `ANTHROPIC_MODEL`. For locations outside NYC, add an Adzuna app ID and key. The adapter maps US, GB, IN, CA, AU, DE and FR to local currencies. For example, run `python scout.py "Data Analyst, Bangalore, India"`. The submitted live samples use Codex and NYC Open Data.

## Outputs and evidence

Use `--output PATH` to choose the directory, or look in `runs/<thread-id>/`. Reusing an output directory replaces its three files.

| File | What to inspect |
| --- | --- |
| brief.md | Client-facing summary, evidence, recommendations and run notes |
| brief.json | The same Pydantic brief with evidence IDs for each insight |
| evidence.json | Request, clarification transcript, dated queries, target and the relevant records indexed by ID, including source links and text excerpts |

To audit a salary finding, look up its IDs, take the midpoint of each valid disclosed range, convert to annual pay, and compute the median and interpolated 25th and 75th percentiles. A salary band requires four usable ranges. Disclosure includes partial ranges. Adzuna predictions are excluded. Each run stays in its source currency. The NYC source covers **city agency recruitment** and some agency jobs have worksites outside the five boroughs. The sample sizes count distinct ads, regardless of how many positions an ad lists.

## Graph and limits

```mermaid
flowchart LR
    A[Intake] -->|unclear| B[Ask and pause]
    B -->|answer on same thread| A
    A -->|clear| C[Plan search, call tool, classify new ads]
    C -->|below target and retries remain| C
    C -->|enough evidence or exhausted| D[Compute and render brief]
    A -->|still unclear after three answers| D
```

The default target is 12 relevant ads. The model picks a title phrase and date window, then sees previous queries before broadening. Each fetch receives at most 250 NYC records or 50 Adzuna records. Exact source IDs deduplicate across searches. Reposted ads with new IDs may survive. Groups of 12 go to the model for relevance and explicit skills. Short excerpts limit recall. Skill counts collapse known aliases and count each skill once per ad.

Confidence measures the number of supporting ads. Fewer than 10 is Low, 10–29 is Medium and 30 or more is High. These simple thresholds flag fragile findings without suggesting statistical calibration. Many postings from a single agency can still skew a result. The outlook uses recent demand and employer counts. The program reserves Favourable for future use with credible supply evidence. In a thin or empty sample the required category carries an explicit caveat.

Provider errors trigger a limited retry for transient transport errors, throttling and common upstream failures. A persistent source error ends collection with a run note. Checkpoints live in process memory. A restart begins a fresh run. Live data and model decisions can change between runs.

## Verify locally

```sh
python -m unittest -v
```

Tests use controlled postings to exercise batching, deduplication, sparse pay, clarification and source failures. The files under `samples/` were produced using live data. The project reads individual ads from [NYC Open Data](https://data.cityofnewyork.us/resource/kpav-sd4t.json) or [Adzuna](https://developer.adzuna.com/overview).
