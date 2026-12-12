# Talent Market Scout

Turn a hiring request into a market brief with demand, salary, skill and hiring recommendations. Each insight lists the IDs of the postings behind it. For a quick review, open the [clear request](samples/clear/brief.md), the [clarified request](samples/clarified/brief.md) or the [design write-up](WRITEUP.md).

## Run locally

Use Python 3.12. The saved examples work without provider keys.

```sh
git clone https://github.com/Shivasai132678/talent-market-scout.git
cd talent-market-scout
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
python app.py
```

Open [the desktop UI](http://127.0.0.1:8000). The header opens saved results. The example buttons below the input only fill the form. **Generate brief** runs the graph. Answer any questions in the same tab, then select **Resume run**. Use **Inspect** to see the ads behind a finding. The displayed provider indicates configuration, not a connection test.

### Interview controls

- **Review plan first** pauses the graph before the first jobs API request. Approve or edit the title and lookback (1–365 days), or cancel. The role and location remain fixed. A retry may widen dates or change the search phrase without repeating approval.
- **Review all ads (parallel)** sends up to two batches at once through LangGraph Send. The default quick mode reviews one batch at a time so it can stop at the target.
- **Remember settings** saves target, plan review and full review for this browser on the next search. The server uses LangGraph InMemoryStore with a local JSON backup in the ignored runs/preferences folder. Uncheck and start another search to clear it. A restart loses interrupted runs but restores these settings.

### Live demo

The web UI checks ads in batches and stops after the first batch that meets the target. The final batch can take the count above the target. The brief discloses skipped ads. API ranking can bias this smaller sample, especially the pay disclosure and employer mix. Select **Review all retrieved ads** before starting to evaluate every batch for each query, as the CLI does. The target still controls whether the graph broadens its search.

The UI displays the current step and elapsed time. A temporary request ID lets the browser poll a per-request status endpoint. Progress is cleared on completion, pause or failure. Only the LangGraph thread ID controls resume. If the model is slow, a search can still take several minutes. Run notes distinguish retrieved, evaluated and relevant ads.

### Live searches

Choose one model backend in the local `.env` and restart the server. Do not commit credentials. Live requests use provider quota and send request details and public posting excerpts to the selected model.

| Backend | Configuration |
| --- | --- |
| Anthropic | Set `SCOUT_BACKEND=anthropic`, `ANTHROPIC_API_KEY` and an accessible `ANTHROPIC_MODEL`. Uses LangChain tool binding. |
| Gemini | Set `SCOUT_BACKEND=gemini`, `GOOGLE_API_KEY` and an available `GEMINI_MODEL`. Uses LangChain tool binding. |
| Codex CLI | Install the Codex CLI separately, run `codex login` and set `SCOUT_BACKEND=codex`. The CLI requests a typed search via a local MCP bridge. The graph executes the same LangChain tool. This path produced the earlier NYC examples in `samples/nyc/`. |

With `auto`, an Anthropic key takes precedence over a Google key, then the CLI is used. NYC municipal postings need no jobs key. For other locations configure both `ADZUNA_APP_ID` and `ADZUNA_APP_KEY`. The adapter supports US, GB, IN, CA, AU, DE and FR. It reports local currency without foreign exchange conversion.

### Terminal examples

```sh
python scout.py "Data Analyst, Bangalore"
python scout.py "Engineer, Texas"
python scout.py "Civil Engineer, New York City municipal agencies" --target 6
```

The first request is specific, so it runs without questions. The second asks for the engineering specialty and whether all of Texas is acceptable. The saved sample answered “Software engineer roles anywhere in Texas, United States. The whole state is fine, not one city.” Each invocation gets its own thread. Keep the process running while answering.

## Sample runs

| Folder | Request | Questions asked | Result |
| --- | --- | --- | --- |
| [samples/clear](samples/clear/brief.md) | Data Analyst, Bangalore | None | 58 relevant ads of 100 reviewed, 50 employers, INR pay band from 6 disclosed ranges |
| [samples/clarified](samples/clarified/brief.md) | Engineer, Texas | Specialty, and statewide or one city | 85 relevant ads of 100 reviewed, 30 employers, USD pay band from 7 disclosed ranges |
| [samples/nyc](samples/nyc) | Civil Engineer NYC, and Analyst | Analyst run asked specialty and market | Earlier runs on NYC Open Data, kept for comparison |

Each folder holds `brief.md`, `brief.json` and `evidence.json`. Questions and answers appear in the brief's run notes and in the `history` field of `evidence.json`. Both main samples were produced live with Gemini on 12 December 2026 through the `bind_tools` path.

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
flowchart TD
    A[Intake] -->|unclear| B[Clarify]
    B -->|resume| A
    A -->|clear| C[Plan search]
    C -->|review enabled on first search| E[Approve or edit]
    C -->|automatic| F[Fetch and analyse]
    E -->|approved| F
    F -->|below target with retries left| C
    F -->|done| D[Build brief]
    A -->|still unclear after three answers| D
```

The default target is 12 relevant ads. The model picks a title phrase and date window, then sees previous queries before broadening. Each fetch receives at most 250 NYC records or 100 Adzuna records across two pages. Exact source IDs deduplicate across searches. Reposted ads with new IDs may survive. Groups of 12 (20 on Gemini, configurable via `SCOUT_BATCH_SIZE` up to 20) go to the model for relevance and explicit skills. Short excerpts limit recall. Skill counts collapse known aliases and count each skill once per ad.

Confidence measures the number of supporting ads. Fewer than 10 is Low, 10–29 is Medium and 30 or more is High. These simple thresholds flag fragile findings without suggesting statistical calibration. Many postings from a single agency can still skew a result. Hard to fill requires at least 20 recent ads across at least ten identified recent employers. Otherwise the category is Competitive, explicitly provisional for fewer than three employers. These are transparent screening rules, not calibrated predictions. The program reserves Favourable for future use with credible supply evidence. In a thin or empty sample the required category carries an explicit caveat.

Provider errors trigger a limited retry for transient transport errors, throttling and common upstream failures. A persistent source error ends collection with a run note. Checkpoints live in process memory. A restart begins a fresh run. Live data and model decisions can change between runs. Large searches can still be slow or hit provider quotas. Switch SCOUT_BACKEND manually and restart to change providers. This is a local, single-process demo. Do not expose the unauthenticated server publicly.

## Verify locally

```sh
python -m unittest -v
```

Tests use controlled postings to exercise batching, deduplication, sparse pay, clarification and source failures. They independently recompute the salary band of every saved sample and check that every insight's IDs exist in its evidence file. The project reads individual ads from [NYC Open Data](https://data.cityofnewyork.us/resource/kpav-sd4t.json) or [Adzuna](https://developer.adzuna.com/overview).
