"""Weather Report Agent: one news-style report from forecasts + alerts (LLM, with template fallback).

Runs daily and whenever a new alert appears (decided by the Alert Agent / graph router).
"""
from __future__ import annotations

import pandas as pd

from src import config as C
from src.agents.llm import logged_llm_call
from src.logging_utils import BUFFER, new_id, utcnow


def digest(fc: pd.DataFrame) -> dict:
    def rng(col, nd=0):
        i_max, i_min = fc[col].idxmax(), fc[col].idxmin()
        return {"min": round(float(fc[col].min()), nd), "max": round(float(fc[col].max()), nd),
                "peak_time": fc.loc[i_max, "forecast_for"].strftime("%H:%M UTC"),
                "low_time": fc.loc[i_min, "forecast_for"].strftime("%H:%M UTC")}
    mean_dir = float(fc["wind_dir"].iloc[len(fc) // 2])
    return {"temp_c": rng("temp_c", 1), "aqi": rng("aqi"), "humidity": rng("humidity"),
            "uv_index": rng("uv_index", 1), "wind_kmh": rng("wind_speed"), "wind_dir_deg": round(mean_dir),
            "rain_prob_max_pct": round(float(fc["rain_prob"].max())),
            "rain_total_mm": round(float(fc["precip_mm"].sum()), 1),
            "window": f"{fc['forecast_for'].iloc[0]:%d %b %H:%M} to {fc['forecast_for'].iloc[-1]:%d %b %H:%M} UTC"}


def _compass(deg: float) -> str:
    return ["N", "NE", "E", "SE", "S", "SW", "W", "NW"][int(((deg % 360) + 22.5) // 45) % 8]


def template_report(d: dict, alerts: list[dict]) -> str:
    lines = [
        f"{C.CITY} 24-hour outlook ({d['window']}).",
        f"Temperatures will range from {d['temp_c']['min']}°C to {d['temp_c']['max']}°C, peaking around "
        f"{d['temp_c']['peak_time']}. Humidity stays between {d['humidity']['min']}% and {d['humidity']['max']}%.",
        f"Air quality is forecast between AQI {d['aqi']['min']} and {d['aqi']['max']} (worst around {d['aqi']['peak_time']}). "
        f"UV index reaches {d['uv_index']['max']} near {d['uv_index']['peak_time']}.",
        f"Winds will blow from the {_compass(d['wind_dir_deg'])} at {d['wind_kmh']['min']}-{d['wind_kmh']['max']} km/h. "
        f"Chance of rain peaks at {d['rain_prob_max_pct']}% with about {d['rain_total_mm']} mm expected in total.",
    ]
    if alerts:
        lines.append("Active alerts: " + "; ".join(f"{a['hazard']} ({a['level']})" for a in alerts) + ".")
    else:
        lines.append("No weather or air-quality alerts are active.")
    return "\n\n".join(lines)


def report_node(state: dict) -> dict:
    d = digest(state["forecast_df"])
    alerts = state.get("alerts", [])
    prompt = (
        f"Write a news-style weather report (120-170 words, plain text, no markdown) for {C.CITY}, covering the "
        "next 24 hours. Start with a headline line. Use only the data below; do not invent numbers. "
        "Mention every active alert.\n"
        f"FORECAST DIGEST: {d}\n"
        f"ACTIVE ALERTS: {[{k: str(a[k]) for k in ('metric', 'hazard', 'level', 'value', 'peak_time')} for a in alerts]}"
    )
    text = logged_llm_call("weather_report_agent", prompt,
                           system="You are a concise broadcast weather journalist.", max_tokens=450, temperature=0.4)
    source = "llm"
    if not text or len(text) < 60:
        text, source = template_report(d, alerts), "template"
    row = {"report_id": new_id(), "logged_at": utcnow(), "city": C.CITY, "report": text, "source": source,
           "n_alerts": len(alerts), "trigger": "new_alert" if state.get("new_alert") else "daily"}
    BUFFER.add(C.REPORT_FG, row)
    print(f"[report] written (source={source}, trigger={row['trigger']})")
    return {"report": text, "report_source": source}
