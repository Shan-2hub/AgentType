import hmac
import os
import re
from contextlib import asynccontextmanager
from uuid import uuid4

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field, field_validator

from agent import AgentConfigurationError, run_agent
from env import SCENARIOS
from storage import get_session_runs, initialize_database, save_run

load_dotenv()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    initialize_database()
    yield


app = FastAPI(title="Agent Types API", version="1.0.0", lifespan=lifespan)
security = HTTPBearer(auto_error=False)


class AgentRequest(BaseModel):
    task: str = Field(min_length=1, max_length=1000)
    scenario_id: int = Field(default=1, ge=1, le=3)
    session_id: str | None = Field(default=None, min_length=1, max_length=64)

    @field_validator("task")
    @classmethod
    def task_must_not_be_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Task must not be blank.")
        return value.strip()


def require_auth(
    credentials: HTTPAuthorizationCredentials | None = Depends(security),
) -> None:
    expected = os.getenv("AGENT_API_TOKEN")
    if not expected or len(expected) < 32:
        raise HTTPException(
            status_code=503,
            detail="API authentication requires an AGENT_API_TOKEN of at least 32 characters.",
        )
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise HTTPException(status_code=401, detail="Bearer token required.")
    if not hmac.compare_digest(credentials.credentials, expected):
        raise HTTPException(status_code=401, detail="Invalid bearer token.")


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/agent/run", dependencies=[Depends(require_auth)])
def create_agent_run(request: AgentRequest) -> dict:
    if request.scenario_id not in SCENARIOS:
        raise HTTPException(status_code=422, detail="Unknown scenario.")
    if request.session_id and not re.fullmatch(r"[A-Za-z0-9._-]{1,64}", request.session_id):
        raise HTTPException(status_code=422, detail="Invalid session_id.")
    session_id = request.session_id or str(uuid4())
    run_id = str(uuid4())
    try:
        result = run_agent(request.task, request.scenario_id)
    except AgentConfigurationError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    save_run(run_id, session_id, request.task, result)
    return {"run_id": run_id, "session_id": session_id, **result}


@app.get(
    "/sessions/{session_id}/runs",
    dependencies=[Depends(require_auth)],
)
def session_runs(session_id: str, limit: int = 20) -> dict:
    if not re.fullmatch(r"[A-Za-z0-9._-]{1,64}", session_id):
        raise HTTPException(status_code=422, detail="Invalid session_id.")
    if not 1 <= limit <= 100:
        raise HTTPException(status_code=422, detail="limit must be between 1 and 100.")
    return {"session_id": session_id, "runs": get_session_runs(session_id, limit)}
