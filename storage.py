import json
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path


def _database_path() -> Path:
    path = Path(os.getenv("AGENT_DB_PATH", "data/agent.sqlite3"))
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _connect() -> sqlite3.Connection:
    connection = sqlite3.connect(_database_path(), timeout=10)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA busy_timeout = 10000")
    return connection


def initialize_database() -> None:
    with _connect() as connection:
        connection.execute(
            """CREATE TABLE IF NOT EXISTS agent_runs (
                run_id TEXT PRIMARY KEY,
                session_id TEXT NOT NULL,
                task TEXT NOT NULL,
                answer TEXT NOT NULL,
                result_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            )"""
        )
        connection.execute(
            "CREATE INDEX IF NOT EXISTS idx_agent_runs_session ON agent_runs(session_id, created_at)"
        )


def save_run(run_id: str, session_id: str, task: str, result: dict) -> None:
    with _connect() as connection:
        connection.execute(
            """INSERT INTO agent_runs
               (run_id, session_id, task, answer, result_json, created_at)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (
                run_id,
                session_id,
                task,
                result["answer"],
                json.dumps(result, separators=(",", ":")),
                datetime.now(timezone.utc).isoformat(),
            ),
        )


def get_session_runs(session_id: str, limit: int = 20) -> list[dict]:
    with _connect() as connection:
        rows = connection.execute(
            """SELECT run_id, session_id, task, answer, result_json, created_at
               FROM agent_runs WHERE session_id = ?
               ORDER BY created_at DESC LIMIT ?""",
            (session_id, limit),
        ).fetchall()
    return [
        {
            "run_id": row["run_id"],
            "session_id": row["session_id"],
            "task": row["task"],
            "answer": row["answer"],
            "result": json.loads(row["result_json"]),
            "created_at": row["created_at"],
        }
        for row in rows
    ]
