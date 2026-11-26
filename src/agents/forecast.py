"""Forecast Agent: latest features + best registered model -> 24 hour-ahead forecast for every metric.

The model for metric m maps the features at hour t to the value at hour t+24. The newest 24 feature
rows (which have no target yet) therefore produce the forecasts for the next 24 hours.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import config as C
from src.logging_utils import BUFFER, utcnow
from src.models import postprocess, predict_last
from src.store import get_store, load_features


def forecast_node(state: dict) -> dict:
    store = get_store()
    feats = state.get("features")
    if feats is None or len(feats) == 0:
        feats = load_features(store)
    if len(feats) < C.HORIZON + 1:
        raise RuntimeError("Not enough feature rows - run the backfill first.")

    warnings = list(state.get("warnings", []))
    latest = feats["timestamp"].iloc[-1]
    age_h = (utcnow() - latest) / pd.Timedelta(hours=1)
    if age_h > C.STALE_DATA_HOURS:
        warnings.append(f"Features are {age_h:.1f}h old (latest {latest}); forecasts may be stale.")

    tail_ts = feats["timestamp"].tail(C.HORIZON).tolist()
    forecast_for = [t + pd.Timedelta(hours=C.HORIZON) for t in tail_ts]
    wide = pd.DataFrame({"forecast_for": forecast_for})
    long_rows = []
    issued_at = latest

    for metric in C.MODEL_TARGETS:
        bundle, _ = store.load_model(f"forecast_{metric}")
        if bundle is None:  # no model yet -> persistence fallback so the system still answers
            preds = feats[metric].tail(C.HORIZON).values
            model_name = "persistence_fallback"
            warnings.append(f"No registered model for {metric}; used persistence.")
        else:
            preds = predict_last(bundle, feats, C.HORIZON)
            model_name = bundle["model_type"]
        preds = postprocess(metric, preds)
        wide[metric] = preds
        for ts, v in zip(forecast_for, preds):
            long_rows.append({"city": C.CITY, "issued_at": issued_at, "forecast_for": ts,
                              "metric": metric, "forecast": float(v), "model": model_name})

    wide["rain_prob"] = (wide["rain_flag"] * 100).round(1)
    wide["wind_dir"] = (np.rad2deg(np.arctan2(wide["wind_dir_sin"], wide["wind_dir_cos"])) % 360).round(0)

    ledger_new = pd.DataFrame(long_rows)
    BUFFER.add_df(C.FORECAST_FG, ledger_new)  # Forecast Ledger: every forecast is logged
    ledger = state.get("ledger")
    ledger = ledger_new if ledger is None or len(ledger) == 0 else pd.concat([ledger, ledger_new], ignore_index=True)
    print(f"[forecast] issued_at={issued_at} rows={len(ledger_new)} warnings={len(warnings)}")
    return {"features": feats, "forecast_df": wide, "ledger": ledger, "warnings": warnings,
            "issued_at": issued_at}
