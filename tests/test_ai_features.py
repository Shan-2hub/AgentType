import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

import api
import agent
from agent import AgentConfigurationError, run_agent
from storage import get_session_runs, initialize_database, save_run


def test_llm_agent_requires_api_key(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(AgentConfigurationError, match="OPENAI_API_KEY"):
        run_agent("deliver the parcel")


def test_langgraph_agent_executes_only_validated_world_tools(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")

    class FakeModel:
        actions = iter(
            ["move down"] * 4
            + ["move right", "pick"]
            + ["move right"] * 3
            + ["move up"] * 4
            + ["pick"]
            + ["move down"] * 4
            + ["drop"]
        )

        def bind_tools(self, _tools, **_kwargs):
            return self

        def invoke(self, messages):
            last = messages[-1]
            if getattr(last, "type", None) == "tool":
                if last.content.startswith("{'agent'"):
                    action = next(self.actions)
                    name, _, argument = action.partition(" ")
                    args = {"operation": "act", "action": name, "direction": argument}
                elif last.content == "DELIVERED":
                    return AIMessage(content="Parcel delivered.")
                else:
                    args = {"operation": "observe"}
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "world_tool",
                            "args": args,
                            "id": f"call-{len(messages)}",
                            "type": "tool_call",
                        }
                    ],
                )
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "world_tool",
                        "args": {"operation": "observe"},
                        "id": "call-initial",
                        "type": "tool_call",
                    }
                ],
            )

    monkeypatch.setattr(agent, "ChatOpenAI", lambda **_kwargs: FakeModel())

    result = run_agent("Deliver the parcel.", scenario_id=1)

    assert result["ok"] is True
    assert result["answer"] == "Parcel delivered."
    assert result["steps"] > 0


def test_run_history_persists_in_sqlite(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENT_DB_PATH", str(tmp_path / "history.sqlite3"))
    initialize_database()
    result = {"ok": True, "answer": "Delivered", "steps": 4, "state": {"agent": [4, 4]}}
    save_run("run-1", "session-1", "deliver", result)

    runs = get_session_runs("session-1")

    assert len(runs) == 1
    assert runs[0]["task"] == "deliver"
    assert runs[0]["result"] == result
    assert get_session_runs("session-2") == []


def test_agent_api_requires_bearer_token(monkeypatch, tmp_path):
    monkeypatch.setenv("AGENT_API_TOKEN", "t" * 32)
    monkeypatch.setenv("AGENT_DB_PATH", str(tmp_path / "api.sqlite3"))
    with TestClient(api.app) as client:
        response = client.post("/agent/run", json={"task": "deliver"})

    assert response.status_code == 401


def test_agent_api_rejects_weak_token_configuration(monkeypatch, tmp_path):
    monkeypatch.setenv("AGENT_API_TOKEN", "too-short")
    monkeypatch.setenv("AGENT_DB_PATH", str(tmp_path / "api.sqlite3"))
    with TestClient(api.app) as client:
        response = client.post(
            "/agent/run",
            headers={"Authorization": "Bearer too-short"},
            json={"task": "deliver"},
        )

    assert response.status_code == 503


def test_authenticated_api_run_is_saved(monkeypatch, tmp_path):
    token = "t" * 32
    monkeypatch.setenv("AGENT_API_TOKEN", token)
    monkeypatch.setenv("AGENT_DB_PATH", str(tmp_path / "api.sqlite3"))
    monkeypatch.setattr(
        api,
        "run_agent",
        lambda task, scenario_id: {
            "ok": True,
            "answer": "Delivered",
            "steps": 1,
            "state": {"agent": [4, 4]},
        },
    )
    with TestClient(api.app) as client:
        response = client.post(
            "/agent/run",
            headers={"Authorization": f"Bearer {token}"},
            json={"task": "deliver", "session_id": "test-session"},
        )
        history = client.get(
            "/sessions/test-session/runs",
            headers={"Authorization": f"Bearer {token}"},
        )

    assert response.status_code == 200
    assert response.json()["ok"] is True
    assert len(history.json()["runs"]) == 1
