# Talent Market Scout | Write-up

## Architecture

A client should be able to ask which ads support any number in the brief. So I designed the graph around evidence. The model makes judgement calls, and Python does the counting and the pay arithmetic.

The graph in `scout.py` has six nodes:

- **intake** resolves the role, location, country and preferences. It writes up to three questions if the request is unclear.
- **clarify** pauses for the user's answers.
- **plan_search** has the model call the `search_jobs` tool. The tool is bound with `bind_tools`, and code locks the location so the model can only change the title and the date window.
- **approve** is an optional second pause where the user approves or edits the search plan.
- **fetch** calls the jobs API, removes IDs it has already seen and sends the new ads to the model in batches. The model marks each ad relevant or not and lists the skills it names. Full review sends two batches in parallel with LangGraph `Send`.
- **finish** builds the Pydantic `Brief`, which is saved as JSON and Markdown along with an evidence file.

Two conditional edges make the routing decisions. After intake, the graph goes to clarify if questions remain, or to plan_search if not. After fetch, it loops back to plan_search to broaden the search while there are fewer relevant ads than the target and fewer than three searches. Otherwise it goes to finish, and the brief states any shortfall.

The state is a `TypedDict`. `request` and `intake` hold what the user asked for. `history` holds each question set and its answer. `queries` records every search, and `seen` holds every evaluated ID, so a repeat never counts twice. `evidence` holds only relevant ads, keyed by ID, with pay, excerpt and skills. `notes` becomes the run notes. `target`, `quick`, `review_plan` and `plan` control the search, `blocked` stops routing after an unrecoverable error, and `brief` holds the result. Every insight stores the IDs behind it, and its confidence comes from that count: under 10 is Low, 10–29 is Medium and 30 or more is High.

## Human-in-the-loop

The main pause is clarify. Intake writes the questions first, then clarify calls `interrupt(questions)`. LangGraph replays an interrupted node from the start when it resumes, so keeping the model call out of clarify means questions are never generated twice. `InMemorySaver` checkpoints the thread. The web app or CLI sends `Command(resume=answer)` on the same `thread_id`, the answer is added to `history`, and intake checks the request again. A vague answer gets new questions, and after three unresolved rounds the run stops without searching.

Code also decides when not to ask. A specific title with a city, such as "Data Analyst, Bangalore", goes straight through even if the model wants to ask about industry. A generic title such as "Engineer", or a state alone such as "Texas", still triggers the pause. The optional approve pause happens before the first API call, so a bad plan costs nothing.

## Failure modes

- **One employer can skew a sample.** In the Texas sample, Elastic posted 18 of 85 ads, so search skills such as Elasticsearch and Lucene lead the skill list. Counts are honest, but they do not reflect the wider market.
- **Pay evidence is thin on Adzuna.** Only 7 of 85 Texas ads and 6 of 58 Bangalore ads disclose pay. I exclude Adzuna's predicted salaries, so those bands rest on a few ads and are tagged Low.
- **Relevance depends on the model and short excerpts.** Before a prompt fix, Gemini counted AI-trainer gig ads as software engineering jobs. Skills missing from an excerpt are missed.
- **The outlook only measures demand.** Hard to fill means at least 20 recent ads from at least 10 employers. Ads cannot measure candidate supply, so Favourable is never inferred.
- **Reposts with new IDs are counted twice**, and pay stays in local currency without conversion.
- **Paused runs live in memory**, so restarting the server loses them. The app is a single-process local demo.

## What's next

- Persist checkpoints in SQLite or Postgres so pauses survive restarts.
- Label around 200 ads by hand to measure relevance and skill accuracy.
- Cap each employer's weight in skill and pay findings.
- Detect reposts by matching title, employer and text.
- Add a candidate-supply source before inferring Favourable.

A LangGraph Store already remembers each browser's search settings across runs.
