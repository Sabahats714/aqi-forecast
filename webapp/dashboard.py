"""Presentation helpers for the dashboard. No Gradio import here, so everything is easy to test.

All HTML uses inline styles only (works in every Gradio version, in light and dark mode, and in the
stand-alone report file that people can download).
"""
from __future__ import annotations

import base64
import html
import io
import os
import re
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from src import config as C

TZ = os.getenv("TIMEZONE", "Asia/Karachi")  # display time zone (data is stored in UTC)

LABELS = {
    "aqi": "AQI", "temp_c": "Temperature (°C)", "precip_mm": "Precipitation (mm)",
    "rain_flag": "Rain probability", "humidity": "Humidity (%)", "uv_index": "UV index",
    "wind_speed": "Wind speed (km/h)", "wind_dir_sin": "Wind direction (sin)",
    "wind_dir_cos": "Wind direction (cos)",
}

# ------------------------------------------------------------------ time
def _utc(ts) -> pd.Timestamp:
    t = pd.Timestamp(ts)
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


def local(ts) -> pd.Timestamp:
    return _utc(ts).tz_convert(TZ)


def fmt_time(ts, with_date: bool = True) -> str:
    t = local(ts)
    return t.strftime("%d %b, %H:%M %Z") if with_date else t.strftime("%H:%M")


def local_naive(series) -> pd.Series:
    s = pd.to_datetime(series)
    s = s.dt.tz_localize("UTC") if s.dt.tz is None else s.dt.tz_convert("UTC")
    return s.dt.tz_convert(TZ).dt.tz_localize(None)


# ------------------------------------------------------------ categories
AQI_BANDS = [(50, "Good", "#22c55e"), (100, "Moderate", "#eab308"),
             (150, "Unhealthy for sensitive groups", "#f97316"), (200, "Unhealthy", "#ef4444"),
             (300, "Very unhealthy", "#a855f7"), (10_000, "Hazardous", "#be123c")]
UV_BANDS = [(2.99, "Low", "#22c55e"), (5.99, "Moderate", "#eab308"), (7.99, "High", "#f97316"),
            (10.99, "Very high", "#ef4444"), (99, "Extreme", "#a855f7")]
LEVEL_COLORS = {"watch": "#eab308", "warning": "#f97316", "severe": "#dc2626"}
LEVEL_ORDER = {"severe": 3, "warning": 2, "watch": 1}


def _band(value: float, bands) -> tuple[str, str]:
    for hi, label, color in bands:
        if value <= hi:
            return label, color
    return bands[-1][1], bands[-1][2]


def aqi_cat(v: float):
    return _band(v, AQI_BANDS)


def uv_cat(v: float):
    return _band(v, UV_BANDS)


def temp_cat(v: float):
    for lim, label, color in [(40, "Extreme heat", "#dc2626"), (35, "Hot", "#ef4444"), (28, "Warm", "#f97316"),
                              (20, "Pleasant", "#22c55e"), (10, "Cool", "#38bdf8")]:
        if v >= lim:
            return label, color
    return "Cold", "#3b82f6"


def humid_cat(v: float):
    for lim, label, color in [(85, "Very humid", "#0ea5e9"), (60, "Humid", "#06b6d4"), (30, "Comfortable", "#22c55e")]:
        if v >= lim:
            return label, color
    return "Dry", "#eab308"


def wind_cat(v: float):
    for lim, label, color in [(60, "Very strong", "#dc2626"), (40, "Strong", "#f97316"), (20, "Moderate", "#eab308")]:
        if v >= lim:
            return label, color
    return "Light", "#22c55e"


def rain_cat(p: float):
    for lim, label, color in [(70, "Rain likely", "#3b82f6"), (40, "Chance of rain", "#38bdf8")]:
        if p >= lim:
            return label, color
    return "Mostly dry", "#22c55e"


_COMPASS = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]


def compass(deg: float) -> str:
    return _COMPASS[int(((float(deg) % 360) + 11.25) // 22.5) % 16]


# ----------------------------------------------------------- data tidy
def sanitize(fc: pd.DataFrame) -> pd.DataFrame:
    """Models can overshoot physical limits (e.g. negative rain). Clip for display."""
    fc = fc.copy()
    for col, lo, hi in (("aqi", 0, 500), ("temp_c", -30, 60), ("precip_mm", 0, 200), ("rain_prob", 0, 100),
                        ("humidity", 0, 100), ("uv_index", 0, 16), ("wind_speed", 0, 250)):
        if col in fc.columns:
            fc[col] = fc[col].clip(lo, hi)
    return fc


def dominant_wind_dir(fc: pd.DataFrame) -> float:
    w = fc["wind_speed"].clip(lower=0.1) if "wind_speed" in fc else 1.0
    s = (np.sin(np.deg2rad(fc["wind_dir"])) * w).mean()
    c = (np.cos(np.deg2rad(fc["wind_dir"])) * w).mean()
    return float(np.rad2deg(np.arctan2(s, c)) % 360)


# ----------------------------------------------------------- HTML blocks
_WRAP = "font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;"
_CARD = ("border:1px solid rgba(128,128,128,.30);border-radius:14px;padding:14px 16px;"
         "background:rgba(128,128,128,.07);box-sizing:border-box;")
_MUTED = "opacity:.72;"


def _chip(text: str, color: str) -> str:
    return (f'<span style="display:inline-block;padding:2px 10px;border-radius:999px;font-size:12px;'
            f'font-weight:600;background:{color}33;border:1px solid {color};">{html.escape(text)}</span>')


def _stat_card(icon: str, title: str, big: str, label: str, color: str, sub: str) -> str:
    return (f'<div style="{_CARD}border-top:5px solid {color};flex:1 1 150px;min-width:140px;">'
            f'<div style="font-size:12px;letter-spacing:.04em;text-transform:uppercase;{_MUTED}">{icon} {title}</div>'
            f'<div style="font-size:30px;font-weight:700;line-height:1.25;margin:4px 0 6px;">{big}</div>'
            f'<div>{_chip(label, color)}</div>'
            f'<div style="font-size:12.5px;margin-top:8px;{_MUTED}">{sub}</div></div>')


def _row(cards: list[str]) -> str:
    return f'<div style="{_WRAP}display:flex;flex-wrap:wrap;gap:12px;margin:6px 0;">{"".join(cards)}</div>'


def summary_sentence(fc: pd.DataFrame) -> str:
    a_lab, _ = aqi_cat(fc["aqi"].max())
    parts = [f"Air quality up to <b>{fc['aqi'].max():.0f}</b> ({a_lab.lower()})",
             f"temperature <b>{fc['temp_c'].min():.0f}–{fc['temp_c'].max():.0f} °C</b>",
             rain_cat(fc["rain_prob"].max())[0].lower() + f" (max {fc['rain_prob'].max():.0f}%)",
             f"UV peaks at <b>{fc['uv_index'].max():.0f}</b> ({uv_cat(fc['uv_index'].max())[0].lower()})",
             f"wind up to <b>{fc['wind_speed'].max():.0f} km/h</b> from the {compass(dominant_wind_dir(fc))}"]
    return "Next 24 hours: " + "; ".join(parts) + "."


def summary_cards(fc: pd.DataFrame) -> str:
    t = lambda col, fn="idxmax": fmt_time(fc.loc[getattr(fc[col], fn)(), "forecast_for"], with_date=False)  # noqa: E731
    a, tmp, hum, uv, ws = fc["aqi"], fc["temp_c"], fc["humidity"], fc["uv_index"], fc["wind_speed"]
    al, ac = aqi_cat(a.max())
    tl, tc = temp_cat(tmp.max())
    rl, rc = rain_cat(fc["rain_prob"].max())
    hl, hc = humid_cat(hum.mean())
    ul, uc = uv_cat(uv.max())
    wl, wc = wind_cat(ws.max())
    d = dominant_wind_dir(fc)
    tzl = local(fc["forecast_for"].iloc[0]).strftime("%Z")
    return _row([
        _stat_card("🌫️", "Air quality (AQI)", f"{a.max():.0f}", al, ac,
                   f"peak around {t('aqi')} {tzl} · average {a.mean():.0f}"),
        _stat_card("🌡️", "Temperature", f"{tmp.min():.0f}–{tmp.max():.0f}°C", tl, tc,
                   f"warmest around {t('temp_c')} {tzl}"),
        _stat_card("🌧️", "Rain", f"{fc['rain_prob'].max():.0f}%", rl, rc,
                   f"max chance · about {fc['precip_mm'].sum():.1f} mm in total"),
        _stat_card("💧", "Humidity", f"{hum.min():.0f}–{hum.max():.0f}%", hl, hc, f"average {hum.mean():.0f}%"),
        _stat_card("☀️", "UV index", f"{uv.max():.0f}", ul, uc, f"peak around {t('uv_index')} {tzl}"),
        _stat_card("💨", "Wind", f"{ws.max():.0f} km/h", wl, wc, f"mostly from the {compass(d)} ({d:.0f}°)"),
    ])


def header_html(city: str, issued, age_h: float | None, latest_obs, n_alerts: int | None, llm_ok: float | None) -> str:
    chips = []
    if issued is not None:
        stale = age_h is not None and age_h > 3
        chips.append(_chip(f"Forecast issued {fmt_time(issued)} · {age_h:.1f} h ago", "#f97316" if stale else "#22c55e"))
    else:
        chips.append(_chip("No forecast yet", "#f97316"))
    if latest_obs is not None:
        chips.append(_chip(f"Latest observation {fmt_time(latest_obs)}", "#38bdf8"))
    if n_alerts is not None:
        chips.append(_chip(f"{n_alerts} active alert(s)" if n_alerts else "No active alerts",
                           "#ef4444" if n_alerts else "#22c55e"))
    if llm_ok is not None:
        chips.append(_chip(f"LLM success {llm_ok:.0f}%", "#22c55e" if llm_ok >= 90 else "#f97316"))
    return (f'<div style="{_WRAP}padding:6px 2px 2px;">'
            f'<div style="font-size:28px;font-weight:800;line-height:1.2;">🌤️ {html.escape(city)}: Weather &amp; Air-Quality Forecast</div>'
            f'<div style="{_MUTED}margin:4px 0 10px;font-size:14px;">24-hour forecast for AQI, temperature, rain, humidity, '
            f'UV and wind. Updated every hour by an automated pipeline. All times are local ({TZ}).</div>'
            f'<div style="display:flex;flex-wrap:wrap;gap:8px;">{"".join(chips)}</div></div>')


def md_to_html(text: str) -> str:
    out, in_ul = [], False
    for raw in str(text).splitlines():
        line = raw.strip()
        if not line:
            if in_ul:
                out.append("</ul>")
                in_ul = False
            continue
        esc = re.sub(r"(?<![\w*])\*(?!\s)([^*]+?)\*(?![\w*])", r"<i>\1</i>", re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", html.escape(line)))
        if line.startswith(("- ", "* ")):
            if not in_ul:
                out.append("<ul style='margin:4px 0 4px 18px;padding:0;'>")
                in_ul = True
            out.append(f"<li>{esc[2:]}</li>")
            continue
        if in_ul:
            out.append("</ul>")
            in_ul = False
        out.append(f"<h4 style='margin:10px 0 4px;'>{esc.lstrip('#').strip()}</h4>" if line.startswith("#")
                   else f"<p style='margin:6px 0;line-height:1.55;'>{esc}</p>")
    if in_ul:
        out.append("</ul>")
    return "".join(out)


def report_card(report_row: pd.Series | None) -> str:
    if report_row is None:
        return (f'<div style="{_WRAP}{_CARD}">📝 <b>Weather report</b><br>'
                f'<span style="{_MUTED}">No written report yet. The Weather Report agent writes one every morning and '
                f'whenever a new alert appears.</span></div>')
    src = "written by the LLM" if str(report_row.get("source")) == "llm" else "template (LLM was unavailable)"
    trig = "new alert" if str(report_row.get("trigger")) == "new_alert" else "daily report"
    return (f'<div style="{_WRAP}{_CARD}border-left:5px solid #3b82f6;">'
            f'<div style="font-weight:700;font-size:16px;">📝 Weather report</div>'
            f'<div style="font-size:12.5px;{_MUTED}margin-bottom:6px;">{fmt_time(report_row["logged_at"])} · {src} · trigger: {trig}</div>'
            f'{md_to_html(report_row["report"])}</div>')


def alerts_html(alerts: pd.DataFrame | None) -> str:
    if alerts is None or alerts.empty:
        return (f'<div style="{_WRAP}{_CARD}border-left:5px solid #22c55e;"><b>✅ No active alerts</b><br>'
                f'<span style="{_MUTED}">No hazard threshold is expected to be crossed in the next 24 hours.</span></div>')
    alerts = alerts.copy()
    alerts["_o"] = alerts["level"].map(LEVEL_ORDER).fillna(0)
    cards = []
    for _, a in alerts.sort_values("_o", ascending=False).iterrows():
        color = LEVEL_COLORS.get(str(a["level"]), "#eab308")
        unit = C.FAMILY_UNIT.get(str(a.get("family", "")), "")
        src = "LLM wording" if str(a.get("source")) == "llm" else "template wording"
        box = lambda icon, who, msg: (f'<div style="flex:1 1 220px;min-width:200px;"><div style="font-weight:600;'  # noqa: E731
                                      f'font-size:13px;">{icon} {who}</div><div style="font-size:13.5px;line-height:1.5;'
                                      f'{_MUTED}">{html.escape(str(msg))}</div></div>')
        cards.append(
            f'<div style="{_CARD}border-left:6px solid {color};margin:10px 0;">'
            f'<div style="display:flex;flex-wrap:wrap;gap:8px;align-items:center;">{_chip(str(a["level"]).upper(), color)}'
            f'<span style="font-weight:700;font-size:16px;">{html.escape(str(a["hazard"]))}</span>'
            f'<span style="{_MUTED}font-size:13px;">· {html.escape(str(a["metric"]))} peaks at '
            f'<b>{float(a["value"]):.1f} {unit}</b> around {fmt_time(a["peak_time"], with_date=False)}'
            f' · {src}</span></div>'
            f'<div style="display:flex;flex-wrap:wrap;gap:16px;margin-top:10px;">'
            f'{box("👥", "General public", a["message_general"])}'
            f'{box("🧒", "Sensitive groups", a["message_sensitive"])}'
            f'{box("👷", "Outdoor workers", a["message_workers"])}</div></div>')
    return f'<div style="{_WRAP}">{"".join(cards)}</div>'


ALERT_LEGEND = (
    f'<div style="{_WRAP}{_MUTED}font-size:13px;line-height:1.6;">'
    "<b>How alerts work.</b> Fixed, transparent rules compare the 24-hour forecast with health thresholds "
    "(for example AQI ≥ 150 is <i>Unhealthy</i>, temperature ≥ 40 °C is <i>Extreme heat</i>). "
    "The LLM never decides whether an alert exists; it only rewrites the message for three audiences, "
    "and falls back to a template if the LLM fails. Levels: "
    f'{_chip("WATCH", LEVEL_COLORS["watch"])} {_chip("WARNING", LEVEL_COLORS["warning"])} '
    f'{_chip("SEVERE", LEVEL_COLORS["severe"])}</div>')

AGENTS_HTML = _row([
    f'<div style="{_CARD}flex:1 1 220px;"><b>🔮 Forecast Agent</b><div style="font-size:13px;{_MUTED}margin-top:6px;">'
    "Loads the newest features and the best registered model for each metric and writes the next 24 hourly "
    "values to the forecast ledger.</div></div>",
    f'<div style="{_CARD}flex:1 1 220px;"><b>🚨 Alert Agent</b><div style="font-size:13px;{_MUTED}margin-top:6px;">'
    "Applies fixed hazard rules to the forecast, then asks the LLM to word the alert for the public, "
    "sensitive groups and outdoor workers.</div></div>",
    f'<div style="{_CARD}flex:1 1 220px;"><b>📝 Weather Report Agent</b><div style="font-size:13px;{_MUTED}margin-top:6px;">'
    "Writes a short plain-language report every morning and whenever a new alert appears.</div></div>",
    f'<div style="{_CARD}flex:1 1 220px;"><b>📉 Drift Agent</b><div style="font-size:13px;{_MUTED}margin-top:6px;">'
    "Checks whether incoming data or model error has shifted, alerts the team and can trigger retraining.</div></div>",
])


def stat_row(items: list[tuple[str, str, str]]) -> str:
    """items = (title, value, color)"""
    return _row([f'<div style="{_CARD}border-top:5px solid {c};flex:1 1 150px;min-width:140px;">'
                 f'<div style="font-size:12px;text-transform:uppercase;letter-spacing:.04em;{_MUTED}">{t}</div>'
                 f'<div style="font-size:26px;font-weight:700;margin-top:4px;">{v}</div></div>' for t, v, c in items])


# -------------------------------------------------------------- tables
def forecast_table(fc: pd.DataFrame) -> pd.DataFrame:
    t = fc.copy()
    return pd.DataFrame({
        "Time": local_naive(t["forecast_for"]).dt.strftime("%a %H:%M"),
        "AQI": t["aqi"].round(0).astype(int),
        "Category": t["aqi"].map(lambda v: aqi_cat(v)[0]),
        "Temp (°C)": t["temp_c"].round(1),
        "Rain chance (%)": t["rain_prob"].round(0).astype(int),
        "Rain (mm)": t["precip_mm"].round(2),
        "Humidity (%)": t["humidity"].round(0).astype(int),
        "UV": t["uv_index"].round(1),
        "Wind (km/h)": t["wind_speed"].round(1),
        "Wind from": t["wind_dir"].map(lambda d: f"{compass(d)} ({d:.0f}°)"),
    })


def alerts_table_clean(alerts: pd.DataFrame) -> pd.DataFrame:
    return alerts[["level", "hazard", "metric", "value"]].rename(columns=str.title)


def llm_tables(calls: pd.DataFrame, fails: pd.DataFrame):
    """-> (stat cards html, per-agent table, recent calls, failed calls)"""
    if calls.empty:
        return stat_row([("LLM calls", "0", "#9ca3af")]), pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    ok = calls["status"] == "success"
    cards = stat_row([("LLM calls logged", f"{len(calls)}", "#3b82f6"),
                      ("Success rate", f"{ok.mean() * 100:.1f}%", "#22c55e" if ok.mean() >= .9 else "#f97316"),
                      ("Failed calls", f"{int((~ok).sum())}", "#ef4444" if (~ok).any() else "#22c55e"),
                      ("Mean latency", f"{calls.loc[ok, 'latency_s'].mean():.2f} s" if ok.any() else "n/a", "#a855f7")])
    g = calls.groupby("agent").agg(Calls=("status", "size"), Success=("status", lambda s: (s == "success").mean() * 100),
                                   Latency_s=("latency_s", "mean")).reset_index()
    per_agent = g.rename(columns={"agent": "Agent", "Success": "Success (%)", "Latency_s": "Mean latency (s)"}).round(2)

    def clip(s, n=110):
        s = str(s).replace("\n", " ")
        return s if len(s) <= n else s[:n] + "…"

    recent = calls.sort_values("logged_at", ascending=False).head(25)
    recent = pd.DataFrame({"Time": local_naive(recent["logged_at"]).dt.strftime("%d %b %H:%M"), "Agent": recent["agent"],
                           "Status": recent["status"], "Try": recent["attempt"], "Latency (s)": recent["latency_s"].round(2),
                           "Prompt (start)": recent["prompt"].map(clip), "Response (start)": recent["response"].map(clip)})
    if len(fails):
        f = fails.sort_values("logged_at", ascending=False).head(40)
        failed = pd.DataFrame({"Time": local_naive(f["logged_at"]).dt.strftime("%d %b %H:%M"), "Agent": f["agent"],
                               "Status": f["status"], "Try": f["attempt"], "Error": f["error"].map(lambda s: clip(s, 140))})
    else:
        failed = pd.DataFrame({"Info": ["No failed LLM calls logged."]})
    return cards, per_agent, recent, failed


def model_summary(comp: pd.DataFrame):
    """One row per metric: best model vs the naive baseline, in plain words."""
    rows = []
    for metric, g in comp.groupby("metric"):
        best = g.loc[g["val_rmse"].idxmin()]
        naive = g[g["model"] == "naive"]
        base = float(naive["val_rmse"].iloc[0]) if len(naive) else np.nan
        imp = (base - float(best["val_rmse"])) / base * 100 if base and base > 0 else np.nan
        if best["model"] == "naive":
            verdict = "⚠️ Naive baseline is still the best"
        else:
            verdict = f"✅ Beats naive by {imp:.0f}%" if imp == imp else "✅ Better than naive"
        rows.append({"Metric": LABELS.get(metric, metric), "Best model": best["model"], "Family": best.get("family", ""),
                     "Error (RMSE)": round(float(best["val_rmse"]), 3), "Naive error": round(base, 3),
                     "Improvement": f"{imp:.0f}%" if imp == imp else "n/a", "R²": round(float(best["val_r2"]), 3),
                     "Verdict": verdict})
    out = pd.DataFrame(rows)
    fams = sorted({str(f) for f in comp.get("family", pd.Series(dtype=str)).dropna()})
    return out, fams


MODEL_HELP = (
    f'<div style="{_WRAP}{_MUTED}font-size:13px;line-height:1.6;">'
    "<b>How to read this.</b> Every metric is forecast 24 hours ahead. The <b>naive baseline</b> simply repeats the value "
    "from 24 hours earlier. <b>RMSE</b> is the typical error (lower is better), <b>R²</b> tells how much variation the "
    "model explains (1 = perfect, 0 = no better than the average, negative = worse). The split is chronological: the "
    "newest 20% of hours are held out for validation. A model enters the registry only if it improves validation RMSE.</div>")


def drift_view(drift: pd.DataFrame):
    """-> (cards html, table of the most recent check)"""
    if drift.empty:
        return stat_row([("Drift checks", "none yet", "#9ca3af")]), pd.DataFrame()
    last = drift["logged_at"].max()
    cur = drift[drift["logged_at"] >= last - pd.Timedelta(minutes=15)].copy()
    data = cur[cur["drift_type"].isin(["data_psi", "data_ks"])]
    model = cur[cur["drift_type"] == "model_error_ratio"]
    n_data = int(data.loc[data["drift_type"] == "data_psi", "drifted"].sum()) if len(data) else 0
    n_psi = int((data["drift_type"] == "data_psi").sum())
    n_model = int(model["drifted"].sum()) if len(model) else 0
    acts = ", ".join(sorted({a for a in cur["action"].astype(str) if a != "none"})) or "none"
    cards = stat_row([("Last check", fmt_time(last), "#3b82f6"),
                      ("Data drift (PSI > 0.25)", f"{n_data} of {n_psi} features", "#ef4444" if n_data else "#22c55e"),
                      ("Model drift (error ×1.5)", f"{n_model} of {len(model)} models" if len(model) else "n/a",
                       "#ef4444" if n_model else "#22c55e"),
                      ("Action taken", acts, "#a855f7")])
    names = {"data_psi": "Data shift (PSI)", "data_ks": "Data shift (KS test)", "model_error_ratio": "Model error ratio"}
    t = cur.sort_values(["drifted", "score"], ascending=[False, False])
    table = pd.DataFrame({"Metric": t["metric"].map(lambda m: LABELS.get(m, m)),
                          "Check": t["drift_type"].map(lambda d: names.get(d, d)),
                          "Score": t["score"].round(3), "Threshold": t["threshold"].round(3),
                          "Drifted?": t["drifted"].map(lambda v: "⚠️ yes" if v else "no"), "Action": t["action"]})
    return cards, table


DRIFT_HELP = (
    f'<div style="{_WRAP}{_MUTED}font-size:13px;line-height:1.6;">'
    "<b>What is drift?</b> Data drift means today's inputs look different from the data the model was trained on "
    "(PSI &lt; 0.1 stable, 0.1 to 0.25 moderate, &gt; 0.25 significant; a KS test is the second opinion). "
    "Model drift means the live forecast error has become more than 1.5× the validation error. When drift is found "
    "the Drift Agent alerts the team and requests retraining (at most once every 12 hours).</div>")


def gallery_items(folder: Path, prefix_map: dict[str, str]) -> list[tuple[str, str]]:
    items = []
    for p in sorted(folder.glob("*.png")):
        name = p.stem
        cap = name.replace("_", " ")
        for pre, label in prefix_map.items():
            if name.startswith(pre):
                cap = f"{label}: " + LABELS.get(name[len(pre):].strip("_"), name[len(pre):].strip("_").replace("_", " "))
        items.append((str(p), cap))
    return items


# --------------------------------------------------------------- charts
def _new_fig(w=6.4, h=3.5):
    fig = Figure(figsize=(w, h), dpi=100)
    ax = fig.subplots()
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(alpha=.25, lw=.6)
    ax.tick_params(labelsize=8)
    return fig, ax


def empty_fig(msg: str):
    fig = Figure(figsize=(6.4, 3.5))
    ax = fig.subplots()
    ax.text(.5, .5, msg, ha="center", va="center", color="#6b7280")
    ax.axis("off")
    return fig


def _finish(fig, ax, title, ylabel, fx, issued):
    ax.set_title(title, loc="left", fontsize=11, fontweight="bold", pad=14)
    ax.set_ylabel(ylabel, fontsize=8.5)
    ax.xaxis.set_major_locator(mdates.HourLocator(interval=6))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M\n%d %b"))
    if issued is not None:
        now = local_naive(pd.Series([issued])).iloc[0]
        ax.axvline(now, color="#6b7280", ls="--", lw=1)
        ax.annotate("now", (now, 1), xycoords=("data", "axes fraction"), xytext=(3, -11), textcoords="offset points",
                    fontsize=8, color="#6b7280")
    fig.tight_layout()
    return fig


def _observed(ax, obs, col):
    if obs is not None and len(obs) and col in obs.columns:
        ax.plot(local_naive(obs["timestamp"]), obs[col], color="#9ca3af", lw=1.4, label="observed (last 24 h)")


def _peak(ax, fx, y, fmt="{:.0f}"):
    i = int(np.argmax(np.asarray(y)))
    ax.plot(fx.iloc[i], np.asarray(y)[i], "o", color="black", ms=4, zorder=5)
    ax.annotate(fmt.format(np.asarray(y)[i]), (fx.iloc[i], np.asarray(y)[i]), xytext=(0, 7), textcoords="offset points",
                ha="center", fontsize=8, fontweight="bold")


def line_chart(fc, obs, col, title, ylabel, color, issued, ylim=None, peak=True):
    fig, ax = _new_fig()
    fx = local_naive(fc["forecast_for"])
    _observed(ax, obs, col)
    ax.plot(fx, fc[col], color=color, lw=2.2, label="forecast (next 24 h)")
    ax.fill_between(fx, fc[col], alpha=.10, color=color)
    if peak:
        _peak(ax, fx, fc[col], "{:.0f}" if col != "temp_c" else "{:.1f}")
    if ylim:
        ax.set_ylim(*ylim)
    ax.legend(loc="lower right", bbox_to_anchor=(1, 1.01), ncol=3, fontsize=7.5, frameon=False)
    return _finish(fig, ax, title, ylabel, fx, issued)


def aqi_chart(fc, obs, issued):
    fig, ax = _new_fig()
    fx = local_naive(fc["forecast_for"])
    ymax = max(120, float(fc["aqi"].max()) * 1.2, float(obs["aqi"].max()) * 1.1 if obs is not None and len(obs) else 0)
    lo = 0
    for hi, label, color in AQI_BANDS:
        if lo >= ymax:
            break
        ax.axhspan(lo, min(hi, ymax), color=color, alpha=.11, lw=0)
        ax.text(1.005, (lo + min(hi, ymax)) / 2, label.replace("Unhealthy for sensitive groups", "Sensitive"), fontsize=6.5,
                va="center", transform=ax.get_yaxis_transform(), color="#6b7280")
        lo = hi
    _observed(ax, obs, "aqi")
    ax.plot(fx, fc["aqi"], color="#ef4444", lw=2.2, label="forecast (next 24 h)")
    _peak(ax, fx, fc["aqi"])
    ax.set_ylim(0, ymax)
    ax.legend(loc="lower right", bbox_to_anchor=(1, 1.01), ncol=3, fontsize=7.5, frameon=False)
    fig = _finish(fig, ax, "Air quality (AQI, US scale)", "AQI", fx, issued)
    fig.subplots_adjust(right=.86)
    return fig


def rain_chart(fc, obs, issued):
    fig, ax = _new_fig()
    fx = local_naive(fc["forecast_for"])
    ax.bar(fx, fc["precip_mm"], width=0.03, color="#3b82f6", label="rain (mm)")
    ax.set_ylim(0, max(1.0, float(fc["precip_mm"].max()) * 1.3))
    ax2 = ax.twinx()
    ax2.plot(fx, fc["rain_prob"], color="#f59e0b", lw=2, label="rain chance (%)")
    ax2.set_ylim(0, 100)
    ax2.set_ylabel("rain chance (%)", fontsize=8.5)
    ax2.tick_params(labelsize=8)
    ax2.spines["top"].set_visible(False)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="lower right", bbox_to_anchor=(1, 1.01), ncol=3, fontsize=7.5, frameon=False)
    return _finish(fig, ax, "Rain: amount and chance", "mm per hour", fx, issued)


def wind_chart(fc, obs, issued):
    fig, ax = _new_fig()
    fx = local_naive(fc["forecast_for"])
    _observed(ax, obs, "wind_speed")
    ax.plot(fx, fc["wind_speed"], color="#10b981", lw=2.2, label="forecast speed")
    ax.fill_between(fx, fc["wind_speed"], alpha=.10, color="#10b981")
    top = float(fc["wind_speed"].max())
    ax.set_ylim(0, max(10.0, top * 1.35))
    for i in range(0, len(fc), 4):
        ax.annotate(compass(fc["wind_dir"].iloc[i]), (fx.iloc[i], fc["wind_speed"].iloc[i]), xytext=(0, 7),
                    textcoords="offset points", ha="center", fontsize=7.5, color="#047857", fontweight="bold")
    ax.legend(loc="lower right", bbox_to_anchor=(1, 1.01), ncol=3, fontsize=7.5, frameon=False)
    return _finish(fig, ax, "Wind (letters = direction it blows from)", "km/h", fx, issued)


def make_charts(fc: pd.DataFrame, obs, issued) -> list:
    return [
        aqi_chart(fc, obs, issued),
        line_chart(fc, obs, "temp_c", "Temperature", "°C", "#f97316", issued),
        rain_chart(fc, obs, issued),
        line_chart(fc, obs, "humidity", "Relative humidity", "%", "#06b6d4", issued, ylim=(0, 100), peak=False),
        line_chart(fc, obs, "uv_index", "UV index", "index", "#a855f7", issued,
                   ylim=(0, max(8.0, float(fc["uv_index"].max()) * 1.25))),
        wind_chart(fc, obs, issued),
    ]


# ------------------------------------------------------------ downloads
def _png_b64(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=105, bbox_inches="tight")
    return base64.b64encode(buf.getvalue()).decode()


def build_downloads(city, fc, report_row, alerts, model_tbl, figs, issued) -> tuple[str, str]:
    """Write a stand-alone HTML report and a CSV with the 24 hourly values. Returns (html_path, csv_path)."""
    out_dir = Path(tempfile.mkdtemp(prefix="forecast_report_"))
    stamp = local(issued).strftime("%Y%m%d_%H%M") if issued is not None else "empty"
    base = f"{city.lower().replace(' ', '_')}_forecast_{stamp}"
    html_path, csv_path = out_dir / f"{base}.html", out_dir / f"{base}.csv"

    if fc is None:
        body = "<p>No forecast has been generated yet.</p>"
        pd.DataFrame({"info": ["no forecast yet"]}).to_csv(csv_path, index=False)
    else:
        tbl = forecast_table(fc)
        tbl.to_csv(csv_path, index=False)
        imgs = "".join(f'<img style="width:49%;min-width:320px;margin:4px 0;" src="data:image/png;base64,{_png_b64(f)}">'
                       for f in figs)
        model_html = model_tbl.to_html(index=False, border=0) if model_tbl is not None and len(model_tbl) else \
            "<p>No model comparison available.</p>"
        body = (f'<p style="font-size:16px;">{summary_sentence(fc)}</p>{summary_cards(fc)}'
                f'<h2>Weather report</h2>{report_card(report_row)}'
                f'<h2>Alerts</h2>{alerts_html(alerts)}<h2>Charts</h2><div>{imgs}</div>'
                f'<h2>Hourly forecast</h2>{tbl.to_html(index=False, border=0)}'
                f'<h2>Model performance (validation)</h2>{model_html}')
    doc = (f'<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
           f'<title>{html.escape(city)} forecast report</title><style>body{{max-width:1100px;margin:24px auto;padding:0 16px;'
           f'font-family:system-ui,sans-serif;color:#111827;background:#fff}}table{{border-collapse:collapse;font-size:13px;'
           f'width:100%}}th,td{{padding:6px 10px;border-bottom:1px solid #e5e7eb;text-align:left}}th{{background:#f3f4f6}}'
           f'h2{{margin-top:28px;border-bottom:2px solid #e5e7eb;padding-bottom:4px}}</style></head><body>'
           f'<h1>🌤️ {html.escape(city)}: Weather &amp; Air-Quality Forecast</h1>'
           f'<p style="color:#6b7280">Report generated {fmt_time(pd.Timestamp.now("UTC"))}. Times are local ({TZ}).</p>'
           f'{body}</body></html>')
    html_path.write_text(doc, encoding="utf-8")
    return str(html_path), str(csv_path)