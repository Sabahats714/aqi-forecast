"""Drift Agent.

* Data drift  : live features (last 72h) vs training features (older rows) -> PSI (+ KS test p-value)
* Model drift : RMSE of matured 24h-ahead forecasts (last 48h) vs the validation RMSE in the registry
* Action      : log -> alert the team (webhook) -> trigger an extra training run (GitHub repository_dispatch),
                with a cooldown so a persistent drift does not retrain every hour.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import requests

from src import config as C
from src.features import BASE_COLS
from src.logging_utils import BUFFER, log_drift, utcnow
from src.store import get_store

DATA_DRIFT_COLS = BASE_COLS


# ------------------------------------------------------------------ scores
def psi(reference: np.ndarray, live: np.ndarray, bins: int = 10) -> float:
    reference, live = np.asarray(reference, float), np.asarray(live, float)
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    if len(edges) < 4:  # (almost) constant reference, e.g. precipitation = 0 most of the time
        return float("nan")
    edges[0], edges[-1] = -np.inf, np.inf
    ref_p = np.histogram(reference, edges)[0] / len(reference)
    live_p = np.histogram(live, edges)[0] / len(live)
    ref_p, live_p = np.clip(ref_p, 1e-4, None), np.clip(live_p, 1e-4, None)
    return float(np.sum((live_p - ref_p) * np.log(live_p / ref_p)))


def check_data_drift(feats: pd.DataFrame) -> list[dict]:
    from scipy.stats import ks_2samp

    latest = feats["timestamp"].max()
    live = feats[feats["timestamp"] > latest - pd.Timedelta(hours=C.DRIFT_LIVE_HOURS)]
    ref = feats[feats["timestamp"] <= latest - pd.Timedelta(days=7)]
    out = []
    if len(ref) < 200 or len(live) < 24:
        return out
    for col in DATA_DRIFT_COLS:
        score = psi(ref[col].dropna().values, live[col].dropna().values)
        p = float(ks_2samp(ref[col].dropna(), live[col].dropna()).pvalue)
        if np.isnan(score):  # fall back to the KS statistic alone
            out.append({"metric": col, "drift_type": "data_ks", "score": 1 - p, "threshold": 1 - C.KS_ALPHA,
                        "drifted": p < C.KS_ALPHA, "detail": f"ks_p={p:.4f}"})
        else:
            out.append({"metric": col, "drift_type": "data_psi", "score": score, "threshold": C.PSI_THRESHOLD,
                        "drifted": score > C.PSI_THRESHOLD and p < C.KS_ALPHA,
                        "detail": f"psi={score:.3f} ks_p={p:.4f}"})
    return out


def check_model_drift(store, feats: pd.DataFrame, ledger: pd.DataFrame | None) -> list[dict]:
    out = []
    if ledger is None or len(ledger) == 0:
        return out
    led = ledger.copy()
    led["horizon"] = (led["forecast_for"] - led["issued_at"]) / pd.Timedelta(hours=1)
    led = led[np.isclose(led["horizon"], C.HORIZON)]  # forecasts that really were issued 24h earlier
    latest = feats["timestamp"].max()
    led = led[(led["forecast_for"] <= latest) &
              (led["forecast_for"] > latest - pd.Timedelta(hours=C.DRIFT_RECENT_ERR_HOURS))]
    led = led.sort_values("issued_at").drop_duplicates(["metric", "forecast_for"], keep="last")
    actual = feats.set_index("timestamp")
    for metric in C.MODEL_TARGETS:
        m = led[led["metric"] == metric]
        m = m[m["forecast_for"].isin(actual.index)]
        if len(m) < C.DRIFT_MIN_POINTS:
            continue
        err = m["forecast"].values - actual.loc[m["forecast_for"], metric].values
        rmse = float(np.sqrt(np.mean(err ** 2)))
        cur = store.get_metrics(f"forecast_{metric}")
        if not cur or float(cur.get("val_rmse", 0)) <= 0:
            continue
        ratio = rmse / float(cur["val_rmse"])
        out.append({"metric": metric, "drift_type": "model_error_ratio", "score": ratio,
                    "threshold": C.MODEL_DRIFT_RATIO, "drifted": ratio > C.MODEL_DRIFT_RATIO,
                    "detail": f"recent_rmse={rmse:.3f} val_rmse={float(cur['val_rmse']):.3f} n={len(m)}"})
    return out


# ----------------------------------------------------------------- actions
def notify_team(text: str) -> bool:
    if not C.TEAM_WEBHOOK_URL:
        print(f"[drift] (no TEAM_WEBHOOK_URL) team alert: {text}")
        return False
    try:
        r = requests.post(C.TEAM_WEBHOOK_URL, json={"text": text, "content": text}, timeout=15)
        return r.ok
    except Exception as e:
        print(f"[drift] webhook failed: {e}")
        return False


def trigger_training(reason: str) -> bool:
    """GitHub repository_dispatch -> .github/workflows/daily_train.yml (type: drift-detected)."""
    if not (C.GH_DISPATCH_TOKEN and C.GITHUB_REPOSITORY):
        print("[drift] GITHUB_REPOSITORY / token not set - cannot dispatch training")
        return False
    try:
        r = requests.post(
            f"https://api.github.com/repos/{C.GITHUB_REPOSITORY}/dispatches",
            headers={"Authorization": f"Bearer {C.GH_DISPATCH_TOKEN}", "Accept": "application/vnd.github+json"},
            json={"event_type": "drift-detected", "client_payload": {"reason": reason}}, timeout=15)
        return r.status_code == 204
    except Exception as e:
        print(f"[drift] dispatch failed: {e}")
        return False


def _recently_triggered(store) -> bool:
    d = store.read(C.DRIFT_FG)
    if d.empty or "action" not in d.columns:
        return False
    cutoff = utcnow() - pd.Timedelta(hours=C.TRAIN_COOLDOWN_HOURS)
    return bool(((d["logged_at"] >= cutoff) & d["action"].astype(str).str.contains("training_triggered")).any())


def drift_node(state: dict) -> dict:
    store = get_store()
    feats = state["features"]
    checks = check_data_drift(feats) + check_model_drift(store, feats, state.get("ledger"))
    drifted = [c for c in checks if c["drifted"]]
    train_requested = False
    action = "none"
    if drifted:
        summary = "; ".join(f"{c['metric']}/{c['drift_type']}={c['score']:.2f}" for c in drifted[:8])
        notified = notify_team(f":warning: Drift detected in {C.CITY} pipeline: {summary}")
        action = "team_alerted" if notified else "team_alert_logged"
        if _recently_triggered(store):
            action += "+training_cooldown"
        elif trigger_training(summary):
            action += "+training_triggered"
            train_requested = True
        else:
            action += "+training_dispatch_failed"
    events = []
    for c in checks:
        events.append(log_drift(c["metric"], c["drift_type"], c["score"], c["threshold"], c["drifted"],
                                action if c["drifted"] else "none", c.get("detail", "")))
    print(f"[drift] {len(checks)} checks, {len(drifted)} drifted, action={action}")
    return {"drift_events": events, "train_requested": train_requested}
