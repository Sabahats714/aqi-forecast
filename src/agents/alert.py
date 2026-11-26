"""Alert Agent: FIXED rules decide the hazards; the LLM only rewords the messages.

Messages are written for three audiences: general public, sensitive groups, outdoor workers.
If the LLM fails (no key, timeout, bad JSON) every alert falls back to a rule-based template.
"""
from __future__ import annotations

import json

import pandas as pd

from src import config as C
from src.agents.llm import logged_llm_call, parse_json_block
from src.logging_utils import BUFFER, new_id, utcnow
from src.store import get_store

LEVEL_ORDER = {"watch": 1, "warning": 2, "severe": 3}
METRIC_GROUP = {"aqi": "AQI", "heat": "Temperature", "cold": "Temperature", "rain": "Precipitation",
                "flood": "Precipitation", "humid": "Humidity", "dry": "Humidity", "uv": "UV Index",
                "wind": "Wind"}

TEMPLATES = {
    "aqi": ("{hazard} air quality expected (AQI up to {value:.0f} around {time}). Reduce long outdoor exercise.",
            "Children, older adults and people with asthma or heart/lung disease should stay indoors and keep medication handy.",
            "Outdoor workers: wear an N95 mask, take frequent breaks in clean indoor air."),
    "heat": ("{hazard}: temperatures up to {value:.0f}°C around {time}. Drink water and avoid midday sun.",
             "Older adults, infants and people with chronic illness are at higher risk of heat stroke; stay in cool rooms.",
             "Outdoor workers: schedule heavy work for early morning/evening, rest in shade every hour, hydrate."),
    "cold": ("{hazard}: temperatures down to {value:.0f}°C around {time}. Dress in layers.",
             "Older adults and infants should stay warm indoors; check on vulnerable neighbours.",
             "Outdoor workers: wear insulated clothing and limit time exposed to the cold."),
    "rain": ("{hazard}: rain probability up to {value:.0f}% around {time}. Carry an umbrella.",
             "Plan safe, dry travel; wet roads increase fall risk for older adults.",
             "Outdoor workers: protect equipment and prepare for slippery surfaces."),
    "flood": ("{hazard}: up to {value:.1f} mm/h around {time}. Avoid flooded roads and underpasses.",
              "Stay indoors; people with mobility needs should avoid travel during heavy rain.",
              "Outdoor workers: stop work near drains, excavations and electrical equipment."),
    "humid": ("{hazard}: humidity up to {value:.0f}% around {time}; it will feel hotter than the thermometer says.",
              "People with breathing problems and the elderly should limit exertion.",
              "Outdoor workers: take extra cooling breaks and drink water regularly."),
    "dry": ("{hazard}: humidity down to {value:.0f}% around {time}. Stay hydrated.",
            "People with asthma or dry skin conditions should use moisturiser/humidifier and avoid dust.",
            "Outdoor workers: drink water often and protect eyes/skin from dust."),
    "uv": ("{hazard}: UV index up to {value:.0f} around {time}. Use sunscreen and sunglasses.",
           "Children and fair-skinned people burn faster; keep them in shade at midday.",
           "Outdoor workers: wear a hat, long sleeves and SPF 30+, rest in shade between 11:00 and 16:00."),
    "wind": ("{hazard}: gusts around {value:.0f} km/h at {time}. Secure loose objects.",
             "Avoid unnecessary travel; strong wind can carry dust that affects asthma.",
             "Outdoor workers: avoid ladders, scaffolds and cranes; secure materials."),
}


def evaluate_rules(forecast_df: pd.DataFrame) -> list[dict]:
    """Return the highest triggered tier per rule family, with the peak value/time within 24 h."""
    best: dict[str, dict] = {}
    for family, col, op, thr, level, label in C.ALERT_RULES:
        if col not in forecast_df.columns:
            continue
        s = forecast_df[col]
        idx = s.idxmax() if op == ">=" else s.idxmin()
        val = float(s.loc[idx])
        hit = val >= thr if op == ">=" else val <= thr
        if hit and (family not in best or thr_rank(op, thr) > best[family]["rank"]):
            best[family] = {"rank": thr_rank(op, thr), "family": family, "metric": METRIC_GROUP[family],
                            "column": col, "level": level, "hazard": label, "value": round(val, 2),
                            "threshold": thr, "peak_time": forecast_df.loc[idx, "forecast_for"]}
    return [{k: v for k, v in a.items() if k != "rank"} for a in best.values()]


def thr_rank(op: str, thr: float) -> float:
    return thr if op == ">=" else -thr  # lower threshold = more severe for "<=" rules


def template_messages(alert: dict) -> dict:
    g, s, w = TEMPLATES[alert["family"]]
    fmt = {"hazard": alert["hazard"], "value": alert["value"],
           "time": pd.Timestamp(alert["peak_time"]).strftime("%H:%M UTC")}
    return {"general": g.format(**fmt), "sensitive": s, "workers": w}


def _llm_messages(alerts: list[dict], city: str) -> dict | None:
    items = [{"id": i, "hazard": a["hazard"], "metric": a["metric"], "level": a["level"],
              "peak_value": a["value"], "peak_time": str(a["peak_time"])} for i, a in enumerate(alerts)]
    prompt = (
        f"City: {city}. Write short public-safety alert messages (max 30 words each) for each hazard below. "
        "For every hazard write three messages: 'general' (general public), 'sensitive' (children, elderly, "
        "asthma/heart patients), 'workers' (outdoor workers). Use only the facts given, no invented numbers. "
        'Reply with JSON only: {"<id>": {"general": "...", "sensitive": "...", "workers": "..."}}.\n'
        f"Hazards: {json.dumps(items)}"
    )
    return parse_json_block(logged_llm_call("alert_agent", prompt, system="You write clear, calm safety alerts.",
                                            max_tokens=900))


def alert_node(state: dict) -> dict:
    store = get_store()
    now = utcnow()
    alerts = evaluate_rules(state["forecast_df"])
    batch_id = new_id()

    llm = _llm_messages(alerts, C.CITY) if alerts else None
    rows = []
    for i, a in enumerate(alerts):
        msgs, source = template_messages(a), "template"
        cand = (llm or {}).get(str(i))
        if isinstance(cand, dict) and all(isinstance(cand.get(k), str) and cand.get(k) for k in msgs):
            msgs, source = {k: cand[k] for k in msgs}, "llm"
        a |= {"alert_id": new_id(), "batch_id": batch_id, "logged_at": now, "city": C.CITY,
              "message_general": msgs["general"], "message_sensitive": msgs["sensitive"],
              "message_workers": msgs["workers"], "source": source,
              "signature": f"{a['family']}:{a['level']}:{a['hazard']}"}
        rows.append(a)

    # new alert? compare with the previous run's alert batch (state shared between runs via the store)
    prev = store.read(C.ALERT_FG)
    prev_sigs = set()
    if len(prev) and "batch_id" in prev.columns:
        last_batch = prev.sort_values("logged_at")["batch_id"].iloc[-1]
        prev_sigs = set(prev.loc[prev["batch_id"] == last_batch, "signature"])
    new_alert = any(r["signature"] not in prev_sigs for r in rows)

    reports = store.read(C.REPORT_FG)
    last_report = reports["logged_at"].max() if len(reports) else None
    daily_due = (now.hour == C.REPORT_HOUR_UTC) or last_report is None or \
                (now - last_report) > pd.Timedelta(hours=24)
    if rows:
        BUFFER.add_df(C.ALERT_FG, pd.DataFrame(rows))
    print(f"[alert] {len(rows)} alert(s), new={new_alert}, daily_report_due={daily_due}")
    return {"alerts": rows, "new_alert": new_alert, "run_report": bool(new_alert or daily_due)}
