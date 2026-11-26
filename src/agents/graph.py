"""One LangGraph graph with four agent nodes sharing a state that is persisted in the Forecast Ledger.

    forecast -> alert -> (report | END)
        +-----> drift -> END

Run hourly after ingestion:  python -m src.agents.graph
"""
from __future__ import annotations

from typing import Any, TypedDict

import pandas as pd

from src import config as C
from src.agents.alert import alert_node
from src.agents.drift import drift_node
from src.agents.forecast import forecast_node
from src.agents.report import report_node
from src.logging_utils import BUFFER, utcnow
from src.store import get_store, load_features, load_recent


class State(TypedDict, total=False):
    features: Any          # DataFrame of feature rows
    forecast_df: Any       # wide 24h forecast
    ledger: Any            # Forecast Ledger (recent rows, loaded from the store at start)
    alerts: list
    new_alert: bool
    run_report: bool
    report: str
    report_source: str
    drift_events: list
    train_requested: bool
    warnings: list
    issued_at: Any


def should_report(state: State) -> str:
    return "report" if state.get("run_report") else "end"


def build_graph():
    from langgraph.graph import END, StateGraph

    g = StateGraph(State)
    g.add_node("forecast", forecast_node)
    g.add_node("alert", alert_node)
    g.add_node("report", report_node)
    g.add_node("drift", drift_node)
    g.set_entry_point("forecast")
    g.add_edge("forecast", "alert")
    g.add_edge("forecast", "drift")
    g.add_conditional_edges("alert", should_report, {"report": "report", "end": END})
    g.add_edge("report", END)
    g.add_edge("drift", END)
    return g.compile()


def initial_state() -> State:
    store = get_store()
    ledger = load_recent(C.FORECAST_FG, hours=96, time_col="issued_at", store=store)
    return {"features": load_features(store), "ledger": ledger, "warnings": []}


def run() -> State:
    try:
        out = build_graph().invoke(initial_state())
    finally:
        counts = BUFFER.flush()  # ledger, call log, failure log, drift log, alerts, reports
        print(f"[graph] logs written: {counts}")
    return out


if __name__ == "__main__":
    final = run()
    print("[graph] done:", {k: (len(v) if hasattr(v, "__len__") and not isinstance(v, str) else v)
                            for k, v in final.items() if k not in ("features", "ledger", "forecast_df")})
