"""Buffered logging into the Feature Store.

Hopsworks inserts launch a materialisation job, so rows are buffered during one pipeline run and
written with ONE insert per feature group in `flush()`.

Logs: forecast ledger, agent call log, failure log, drift log (+ alerts and reports).
"""
from __future__ import annotations

import uuid
from collections import defaultdict
from datetime import datetime, timezone

import pandas as pd

from src import config as C
from src.store import get_store


def utcnow() -> pd.Timestamp:
    return pd.Timestamp(datetime.now(timezone.utc)).tz_localize(None)


def new_id() -> str:
    return uuid.uuid4().hex


class LogBuffer:
    def __init__(self):
        self.rows: dict[str, list[dict]] = defaultdict(list)

    def add(self, fg: str, row: dict) -> None:
        self.rows[fg].append(row)

    def add_df(self, fg: str, df: pd.DataFrame) -> None:
        self.rows[fg].extend(df.to_dict("records"))

    def flush(self) -> dict[str, int]:
        store = get_store()
        counts = {}
        for fg, rows in list(self.rows.items()):
            if not rows:
                continue
            try:
                store.upsert(fg, pd.DataFrame(rows))
                counts[fg] = len(rows)
            except Exception as e:  # never let logging crash the pipeline
                print(f"[log] could not write {fg}: {type(e).__name__}: {e}")
        self.rows.clear()
        return counts


BUFFER = LogBuffer()


def log_llm_call(agent: str, prompt: str, response: str, latency_s: float, status: str,
                 attempt: int, error: str = "") -> None:
    row = {
        "call_id": new_id(), "logged_at": utcnow(), "agent": agent, "model": C.GROQ_MODEL,
        "prompt": prompt[:6000], "response": (response or "")[:6000],
        "latency_s": round(latency_s, 3), "status": status, "attempt": attempt, "error": error[:500],
    }
    BUFFER.add(C.LLM_FG, row)
    if status != "success":
        BUFFER.add(C.FAIL_FG, row | {"call_id": new_id()})


def log_drift(metric: str, drift_type: str, score: float, threshold: float, drifted: bool,
              action: str, detail: str = "") -> dict:
    row = {
        "event_id": new_id(), "logged_at": utcnow(), "city": C.CITY, "metric": metric,
        "drift_type": drift_type, "score": float(score), "threshold": float(threshold),
        "drifted": int(drifted), "action": action, "detail": detail,
    }
    BUFFER.add(C.DRIFT_FG, row)
    return row
