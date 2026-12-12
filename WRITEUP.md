# Talent Market Scout | Design notes

### How the graph makes decisions

A hiring manager should be able to ask which ads support a salary recommendation. I used a typed LangGraph state to preserve that evidence across six main nodes. Intake resolves the role, location and constraints. Clarify collects missing details. Plan search selects a query. An optional approval node lets the user edit its phrase or dates before Fetch retrieves and checks ads. Finish builds one Pydantic brief for the web view, Markdown and JSON.

Two decisions guide the run. The first sends unclear requests to clarification. The second compares relevant, unique ads with the target. Filtering before this decision prevents an unrelated search result from counting toward the goal. The query history lets the model broaden titles or dates without changing the requested market. Collection stops after at most three searches.

### How a paused request resumes

Intake generates up to three questions before the separate clarify node calls `interrupt()`. LangGraph replays the interrupted node on resume, so this separation avoids paying to regenerate questions. The app passes `Command(resume=answer)` with the original thread ID. An in-memory checkpointer restores the conversation. Intake reassesses the answer and stops after three unresolved rounds.

### How I checked the output

Anthropic and Gemini use LangChain tool binding. The Codex CLI uses a typed MCP bridge to request the same search. Full review uses LangGraph Send to analyse two batches concurrently and merges them in source order. Quick mode checks one batch at a time and stops once it meets the target. Python merges skill aliases, counts each skill once per ad and calculates annualised salary midpoints. At least four comparable ranges are required to recommend the middle 50%. Each insight carries its supporting IDs and a confidence label based on their count.

The clear NYC example returned eight civil engineering ads on the first search. The clarified analyst example reached four unique matches after three searches. Its brief flags the shortfall. Counting returned rows across all three calls would have overstated demand.

### Failure modes and next steps

NYC data covers municipal agencies. Employers can repost a vacancy under a new ID. Excerpts may omit skills, and a few employers can dominate a sample. The outlook measures advertised demand without observing candidate supply. A source failure preserves earlier evidence, while restarting the server loses paused sessions.

A LangGraph Store remembers opted-in review settings across runs, backed by a local file per browser. Next I would validate relevance against labelled ads, account for employer concentration and persist interrupted runs.
