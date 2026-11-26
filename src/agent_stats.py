"""Computes the 'agent performance' numbers needed for the final report from the stored logs.

Run:  python -m src.agent_stats      ->  reports/agent_stats.md
"""
from __future__ import annotations

import pandas as pd

from src import config as C
from src.store import get_store


def md(df: pd.DataFrame) -> str:
    if df is None or df.empty:
        return "_no data yet_\n"
    df = df.round(3)
    head = "| " + " | ".join(map(str, df.columns)) + " |\n|" + "---|" * len(df.columns) + "\n"
    return head + "\n".join("| " + " | ".join(map(str, r)) + " |" for r in df.values) + "\n"


def build() -> str:
    s = get_store()
    calls, fails = s.read(C.LLM_FG), s.read(C.FAIL_FG)
    alerts, drift = s.read(C.ALERT_FG), s.read(C.DRIFT_FG)
    reports, comp = s.read(C.REPORT_FG), s.read(C.COMPARE_FG)
    out = ["# Agent performance (auto-generated)\n"]

    out.append("## LLM calls\n")
    if len(calls):
        ok = (calls["status"] == "success")
        out.append(f"* total attempts: **{len(calls)}**, successful: **{ok.sum()}** "
                   f"({ok.mean() * 100:.1f}%), failed: **{(~ok).sum()}**\n")
        out.append(f"* latency (successful): mean {calls.loc[ok, 'latency_s'].mean():.2f}s, "
                   f"p95 {calls.loc[ok, 'latency_s'].quantile(0.95):.2f}s\n")
        by = calls.groupby(["agent", "status"]).size().reset_index(name="count")
        out.append(md(by))
    else:
        out.append("_no LLM calls logged yet_\n")
    out.append(f"\nFailure log rows: {len(fails)}\n")

    out.append("\n## Alerts\n")
    if len(alerts):
        out.append(f"* total alerts: {len(alerts)}; worded by LLM: "
                   f"{(alerts['source'] == 'llm').mean() * 100:.0f}%, template fallback: "
                   f"{(alerts['source'] == 'template').mean() * 100:.0f}%\n")
        out.append(md(alerts.groupby(["metric", "hazard", "level"]).size().reset_index(name="count")))
    else:
        out.append("_no alerts yet_\n")

    out.append("\n## Weather reports\n")
    if len(reports):
        out.append(md(reports.groupby(["source", "trigger"]).size().reset_index(name="count")))
    else:
        out.append("_no reports yet_\n")

    out.append("\n## Drift detection\n")
    if len(drift):
        g = drift.groupby("drift_type").agg(checks=("drifted", "size"), drifted=("drifted", "sum"),
                                            mean_score=("score", "mean")).reset_index()
        out.append(md(g))
        trig = drift["action"].astype(str).str.contains("training_triggered").sum()
        out.append(f"\nTraining runs triggered by drift: **{trig}**\n")
    else:
        out.append("_no drift checks yet_\n")

    out.append("\n## Latest model comparison (validation)\n")
    if len(comp):
        last = comp[comp["run_id"] == comp.sort_values("trained_at")["run_id"].iloc[-1]]
        out.append(md(last[["metric", "model", "family", "val_rmse", "val_mae", "val_r2", "beats_baseline", "promoted"]]))
    return "\n".join(out)


if __name__ == "__main__":
    C.REPORT_DIR.mkdir(parents=True, exist_ok=True)
    text = build()
    (C.REPORT_DIR / "agent_stats.md").write_text(text)
    print(text)
