"""Gradio dashboard: weather report + 24h forecasts, agent activity, EDA/SHAP, drift & monitoring.

Reads everything from the Feature Store (or ./data when running offline).
Run locally:  python app.py     ->  http://127.0.0.1:7860
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import gradio as gr
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config as C
from src.store import get_store

_CACHE: dict = {}
TTL = 300


def read(name: str) -> pd.DataFrame:
    hit = _CACHE.get(name)
    if hit and time.time() - hit[0] < TTL:
        return hit[1]
    try:
        df = get_store().read(name)
    except Exception as e:  # keep the dashboard alive even if the store is unreachable
        print(f"[dashboard] read {name} failed: {e}")
        df = pd.DataFrame()
    if len(df):  # never cache an empty/failed read, so "Refresh data" really retries
        _CACHE[name] = (time.time(), df)
    return df


def latest_forecast() -> pd.DataFrame | None:
    led = read(C.FORECAST_FG)
    if led.empty:
        return None
    led = led[led["issued_at"] == led["issued_at"].max()]
    wide = led.pivot_table(index="forecast_for", columns="metric", values="forecast").reset_index()
    wide["rain_prob"] = (wide["rain_flag"] * 100).round(1)
    wide["wind_dir"] = (np.rad2deg(np.arctan2(wide["wind_dir_sin"], wide["wind_dir_cos"])) % 360).round(0)
    wide["issued_at"] = led["issued_at"].iloc[0]
    return wide


def _empty_fig(msg: str):
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.text(0.5, 0.5, msg, ha="center", va="center")
    ax.axis("off")
    return fig


def _plot(fc: pd.DataFrame, obs: pd.DataFrame, col: str, title: str, color: str, twin: str | None = None,
          twin_label: str = ""):
    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    if obs is not None and len(obs):
        ax.plot(obs["timestamp"], obs[col], color="#9ca3af", lw=1.2, label="observed")
    if twin == "rain_prob":
        ax.bar(fc["forecast_for"], fc[col], width=0.03, color=color, label="precip mm")
        ax2 = ax.twinx()
        ax2.plot(fc["forecast_for"], fc[twin], color="#f59e0b", label="rain prob %")
        ax2.set_ylim(0, 100)
        ax2.set_ylabel("rain probability (%)")
    elif twin == "wind_dir":
        ax.plot(fc["forecast_for"], fc[col], color=color, label="speed km/h")
        ax2 = ax.twinx()
        ax2.scatter(fc["forecast_for"], fc[twin], s=10, color="#f59e0b")
        ax2.set_ylim(0, 360)
        ax2.set_ylabel("direction (°)")
    else:
        ax.plot(fc["forecast_for"], fc[col], color=color, lw=2, label="forecast")
    ax.set_title(title)
    ax.legend(loc="upper left", fontsize=8)
    ax.tick_params(axis="x", rotation=30, labelsize=7)
    fig.tight_layout()
    return fig


def _gallery(sub: str) -> list[str]:
    return sorted(str(p) for p in (C.REPORT_DIR / sub).glob("*.png"))


def load_all():
    fc = latest_forecast()
    feats = read(C.FEATURE_FG)
    # the store returns rows unordered: sort by time first, otherwise the line zig-zags across months
    obs = (feats[feats["city"] == C.CITY].drop_duplicates("timestamp").sort_values("timestamp").tail(24)
           if len(feats) else None)

    if fc is None:
        status = "No forecasts yet. Run the backfill, train the models and run the agent graph first."
        figs = [_empty_fig("no data")] * 6
        table = pd.DataFrame()
    else:
        age = (pd.Timestamp.utcnow().tz_localize(None) - fc["issued_at"].iloc[0]) / pd.Timedelta(hours=1)
        status = (f"### {C.CITY}: next 24 hours\nForecast issued **{fc['issued_at'].iloc[0]:%Y-%m-%d %H:%M} UTC** "
                  f"({age:.1f} h ago)")
        figs = [
            _plot(fc, obs, "aqi", "AQI (US scale)", "#ef4444"),
            _plot(fc, obs, "temp_c", "Temperature (°C)", "#f97316"),
            _plot(fc, obs, "precip_mm", "Precipitation (mm) & rain probability", "#3b82f6", twin="rain_prob"),
            _plot(fc, obs, "humidity", "Relative humidity (%)", "#06b6d4"),
            _plot(fc, obs, "uv_index", "UV index", "#a855f7"),
            _plot(fc, obs, "wind_speed", "Wind speed (km/h) & direction", "#10b981", twin="wind_dir"),
        ]
        table = fc[["forecast_for", "aqi", "temp_c", "precip_mm", "rain_prob", "humidity", "uv_index",
                    "wind_speed", "wind_dir"]].round(1)

    rep = read(C.REPORT_FG)
    if len(rep):
        r = rep.sort_values("logged_at").iloc[-1]
        report = f"### Weather report\n_{r['logged_at']:%Y-%m-%d %H:%M} UTC · source: {r['source']} · trigger: {r['trigger']}_\n\n{r['report']}"
    else:
        report = "_No weather report has been generated yet._"

    al = read(C.ALERT_FG)
    if len(al):
        last = al.sort_values("logged_at")["batch_id"].iloc[-1]
        alerts = al[al["batch_id"] == last][["level", "metric", "hazard", "value", "peak_time",
                                              "message_general", "message_sensitive", "message_workers", "source"]]
    else:
        alerts = pd.DataFrame({"info": ["No active alerts"]})

    calls, fails = read(C.LLM_FG), read(C.FAIL_FG)
    if len(calls):
        ok = calls["status"] == "success"
        stats = (f"**LLM calls:** {len(calls)} · success {ok.mean() * 100:.1f}% · failed {(~ok).sum()} · "
                 f"mean latency {calls.loc[ok, 'latency_s'].mean():.2f}s")
        recent = calls.sort_values("logged_at", ascending=False).head(30)[
            ["logged_at", "agent", "status", "latency_s", "attempt", "prompt", "response"]]
    else:
        stats, recent = "No LLM calls logged yet.", pd.DataFrame()
    failed = fails.sort_values("logged_at", ascending=False).head(50)[
        ["logged_at", "agent", "status", "latency_s", "attempt", "error"]] if len(fails) else pd.DataFrame()

    drift = read(C.DRIFT_FG)
    drift_tbl = drift.sort_values("logged_at", ascending=False).head(200)[
        ["logged_at", "metric", "drift_type", "score", "threshold", "drifted", "action"]] if len(drift) else pd.DataFrame()
    comp = read(C.COMPARE_FG)
    if len(comp):
        latest_run = comp.sort_values("trained_at")["run_id"].iloc[-1]
        comp = comp[comp["run_id"] == latest_run][["metric", "model", "family", "val_rmse", "val_mae", "val_r2",
                                                   "beats_baseline", "promoted"]].round(3)
    return [status, report, table, *figs, alerts, stats, recent, failed, _gallery("eda"), _gallery("shap"),
            drift_tbl, comp]


def build_app():
    with gr.Blocks(title=f"{C.CITY} weather & AQI forecast") as demo:
        gr.Markdown(f"# {C.CITY}: weather & air-quality forecast\n"
                    "Hourly pipeline · LangGraph agents · Hopsworks feature store")
        refresh = gr.Button("Refresh data", variant="primary")
        with gr.Tabs():
            with gr.Tab("Weather report"):
                status, report = gr.Markdown(), gr.Markdown()
                plots = []
                for _ in range(3):
                    with gr.Row():
                        plots += [gr.Plot(), gr.Plot()]
                table = gr.Dataframe(label="24-hour forecast table", wrap=True)
            with gr.Tab("Agent activity"):
                gr.Markdown("### Active alerts (general public / sensitive groups / outdoor workers)")
                alerts = gr.Dataframe(wrap=True)
                stats = gr.Markdown()
                gr.Markdown("### Recent LLM calls")
                recent = gr.Dataframe(wrap=True)
            with gr.Tab("EDA & explainability"):
                gr.Markdown("### Exploratory data analysis (per metric)")
                eda = gr.Gallery(columns=2, height=700)
                gr.Markdown("### SHAP / LIME explanations")
                shap = gr.Gallery(columns=2, height=700)
            with gr.Tab("Drift & monitoring"):
                gr.Markdown("### Drift checks and events (data: PSI, model: error ratio)")
                drift = gr.Dataframe(wrap=True)
                gr.Markdown("### Model comparison (latest training run, validation split; naive = value 24h ago)")
                comp = gr.Dataframe(wrap=True)
                gr.Markdown("### Failed agent (LLM) calls")
                failed = gr.Dataframe(wrap=True)
        outs = [status, report, table, *plots, alerts, stats, recent, failed, eda, shap, drift, comp]
        demo.load(load_all, None, outs)
        refresh.click(load_all, None, outs)
    return demo


demo = build_app()