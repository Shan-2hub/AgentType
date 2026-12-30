# Topic 7 — Agent Types

A deterministic Python grid-world comparison of four agent architectures: reactive, goal-based, autonomous, and multi-agent.

## Architectures
- **Reactive:** selects actions from the current percept without a full plan.
- **Goal-based:** computes and executes a plan for an explicit goal.
- **Autonomous:** monitors execution, critiques state changes, and replans within a bounded retry budget.
- **Multi-agent:** separates Scout, Planner, and Actor roles with explicit message passing.

## Environment
Shared grid-world with keys, locked doors, limited energy, parcel delivery, and deterministic sensor/tool faults. Three seeded scenarios are used.

## Setup
Python 3.11+. The deterministic benchmark uses pytest; the optional model-backed
API installs OpenAI, LangGraph, FastAPI, and Chroma dependencies from
`requirements.txt`.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Run
```powershell
python a1_reactive.py
python a2_goal.py
python a3_autonomous.py
python a4_multi.py
python changed_goal_demo.py
python compare.py
python -m pytest -v
python -m compileall -q .
```

## Optional OpenAI agent API

The original deterministic benchmark remains usable without an API key. To run
the model-backed API, copy `.env.example` to `.env`, set `OPENAI_API_KEY`, and
set `AGENT_API_TOKEN` to a random secret of at least 32 characters. Keep `.env`
private; it is excluded from Git and Docker build contexts.

```powershell
python -m pip install -r requirements.txt
python -m knowledge
uvicorn api:app --host 127.0.0.1 --port 8000
```

`GET /health` is public. `POST /agent/run` and
`GET /sessions/{session_id}/runs` require
`Authorization: Bearer <AGENT_API_TOKEN>`. The OpenAI chat model is orchestrated
with LangGraph and has only validated simulator-action and documentation-search
tools. OpenAI embeddings index project documentation in a persistent Chroma
collection; SQLite stores run inputs, answers, and execution state/results.
Configure `AGENT_DB_PATH` and `VECTOR_DB_DIR` to change storage paths. Model and
embedding calls can incur provider charges; the deterministic benchmark does not.

## Container and cloud deployment

Build and run locally:
```powershell
docker build -t topic7-agent-types .
docker run --env-file .env -p 8000:8000 -v agent-data:/var/data `
  -e AGENT_DB_PATH=/var/data/agent.sqlite3 -e VECTOR_DB_DIR=/var/data/chroma `
  topic7-agent-types
```

`render.yaml` defines a Docker web service, health check, secret variables, and
persistent disk. The configured Render Starter service and disk are paid
resources; set the secrets in Render before deployment. GitHub Actions tests the
code and builds the container. To enable deployment from pushes to `main`, set
the `RENDER_DEPLOY_HOOK` Actions secret and `RENDER_DEPLOY_ENABLED` repository
variable to `true`. A live URL is assigned by Render after an account owner
creates the service.

## Recorded validation
Local Windows run: 6/6 automated tests passed. Benchmark: 120 runs (4 agents × 3 seeds × 10 repetitions). Reactive success was 0%; goal-based, autonomous, and multi-agent success was 100% in the supplied scenarios. Multi-agent recovered from all injected faults in seeds 2 and 3. Changed-goal demo completed successfully in 19 steps with one replan.

## Limitations
These are deterministic local Python policies and role-based components, not LLM/API-powered agents. USD 0/task means no external model API calls were made; it is not a production cost estimate. Results apply to this small deterministic benchmark only.

See `REPORT.md` and `Topic7_Agent_Types_Report.pdf` for the report. `outputs/` and `traces/` contain benchmark outputs and structured JSON traces.