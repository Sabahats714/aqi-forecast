"""Offline smoke tests (local store, no network, no API keys).

Run:  python -m tests.test_core
Optional parts (SARIMAX, LSTM, LangGraph) are skipped automatically when their package is missing.
"""
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
TMP = tempfile.mkdtemp()
os.environ.update(FORCE_LOCAL="1", DATA_DIR=f"{TMP}/data", MODEL_DIR=f"{TMP}/models",
                  REPORT_DIR=f"{TMP}/reports", GROQ_API_KEY="", HOPSWORKS_API_KEY="")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src import config as C  # noqa: E402
from src.agents import alert as alert_mod  # noqa: E402
from src.agents import drift as drift_mod  # noqa: E402
from src.agents import report as report_mod  # noqa: E402
from src.agents.forecast import forecast_node  # noqa: E402
from src.features import build_feature_table, get_feature_cols  # noqa: E402
from src.ingest import pm25_to_us_aqi  # noqa: E402
from src.logging_utils import BUFFER  # noqa: E402
from src.store import get_store, load_features  # noqa: E402
from src import train  # noqa: E402

rng = np.random.default_rng(0)


def synthetic_raw(days=30) -> pd.DataFrame:
    ts = pd.date_range("2026-10-01", periods=days * 24, freq="h")
    h = ts.hour.values
    raw = pd.DataFrame({
        "city": C.CITY, "timestamp": ts,
        "temp_c_om": 28 + 6 * np.sin((h - 9) / 24 * 2 * np.pi) + rng.normal(0, 0.8, len(ts)),
        "humidity_om": np.clip(60 - 15 * np.sin((h - 9) / 24 * 2 * np.pi) + rng.normal(0, 4, len(ts)), 5, 100),
        "precip_mm_om": np.where(rng.random(len(ts)) < 0.05, rng.exponential(2, len(ts)), 0.0),
        "wind_speed_om": np.clip(15 + 6 * np.sin(h / 24 * 2 * np.pi) + rng.normal(0, 3, len(ts)), 0, None),
        "wind_dir_om": (200 + rng.normal(0, 40, len(ts))) % 360,
        "uv_index_om": np.clip(9 * np.sin((h - 6) / 12 * np.pi), 0, None),
        "aqi_om": 110 + 30 * np.sin(h / 24 * 2 * np.pi) + rng.normal(0, 8, len(ts)),
        "pm25_om": 40 + 10 * np.sin(h / 24 * 2 * np.pi) + rng.normal(0, 4, len(ts)),
    })
    raw.loc[100:101, ["temp_c_om", "aqi_om"]] = np.nan           # 2h gap  -> interpolated
    raw.loc[300:309, ["temp_c_om", "humidity_om"]] = np.nan      # 10h gap -> ffill + hour median
    return raw


def test_helpers():
    assert pm25_to_us_aqi(9.0) == 50 and abs(pm25_to_us_aqi(35.4) - 100) < 1
    print("ok helpers")


def test_features():
    raw = synthetic_raw()
    ft = build_feature_table(raw)
    fused = ["aqi", "temp_c", "humidity", "wind_speed", "precip_mm", "uv_index", "pm25"]
    assert not ft[fused].isna().any().any(), "imputation left NaNs"
    assert ft["is_imputed"].sum() >= 12
    assert ft["target_aqi"].tail(24).isna().all() and ft["target_aqi"].iloc[:-24].notna().all()
    assert np.allclose(ft["target_aqi"].iloc[:-24].values, ft["aqi"].iloc[24:].values)  # shifted 24h ahead
    for col in ("hour", "day", "month", "aqi_diff1", "aqi_roll24", "aqi_lag24"):
        assert col in ft.columns
    print(f"ok features: {len(ft)} rows, {len(get_feature_cols(ft))} feature columns")
    return ft


def test_train(ft):
    store = get_store()
    store.upsert(C.FEATURE_FG, ft)
    skip = {"sarimax", "lstm"}
    try:
        import statsmodels  # noqa: F401
        skip.discard("sarimax")
    except ImportError:
        print("skip sarimax (statsmodels missing)")
    try:
        import torch  # noqa: F401
        skip.discard("lstm")
    except ImportError:
        print("skip lstm (torch missing)")
    comp = train.run(skip=skip, reason="test")
    assert {"naive", "ridge", "random_forest"} <= set(comp["model"])
    assert set(C.MODEL_TARGETS) == set(comp["metric"])
    assert comp["promoted"].sum() == len(C.MODEL_TARGETS)  # first run registers everything
    comp2 = train.run(skip=skip, reason="test-again")      # identical data -> not strictly better -> keep old
    assert comp2["promoted"].sum() == 0, "registry must keep the current model unless the new one is better"
    print("ok training + registry rule\n", comp[comp.metric == "aqi"][["model", "val_rmse", "val_mae", "val_r2"]].round(3))


def test_forecast_alert_report():
    store = get_store()
    feats = load_features(store)
    st = forecast_node({"features": feats, "warnings": []})
    fc = st["forecast_df"]
    assert len(fc) == 24 and {"aqi", "temp_c", "rain_prob", "wind_dir", "uv_index", "humidity"} <= set(fc.columns)
    assert fc["rain_prob"].between(0, 100).all()
    assert fc["forecast_for"].iloc[-1] == feats["timestamp"].iloc[-1] + pd.Timedelta(hours=24)

    hot = fc.copy()
    hot.loc[5, ["temp_c", "aqi", "uv_index", "rain_prob", "wind_speed", "precip_mm"]] = [41, 180, 9, 85, 65, 9]
    alerts = alert_mod.evaluate_rules(hot)
    fams = {a["family"]: a for a in alerts}
    assert fams["heat"]["level"] == "warning" and fams["aqi"]["hazard"] == "Unhealthy"
    assert fams["uv"]["level"] == "warning" and "rain" in fams and fams["wind"]["level"] == "warning"
    assert "flood" in fams
    # same data twice -> second run must not count as a *new* alert
    s1 = alert_mod.alert_node({"forecast_df": hot})
    assert s1["new_alert"] and all(a["source"] == "template" for a in s1["alerts"])  # no LLM key -> fallback
    BUFFER.flush()
    s2 = alert_mod.alert_node({"forecast_df": hot})
    assert not s2["new_alert"], "unchanged alerts must not retrigger the report"
    r = report_mod.report_node({"forecast_df": hot, "alerts": s1["alerts"], "new_alert": True})
    assert r["report_source"] == "template" and len(r["report"]) > 100
    counts = BUFFER.flush()
    assert counts.get(C.LLM_FG, 0) >= 2 and counts.get(C.FAIL_FG, 0) >= 2  # no_api_key calls are logged as failures
    print("ok forecast/alert/report (fallbacks logged)")
    return feats, st


def test_drift(feats, st):
    ref = np.random.default_rng(1).normal(100, 10, 2000)
    assert drift_mod.psi(ref, np.random.default_rng(2).normal(100, 10, 200)) < 0.1
    assert drift_mod.psi(ref, np.random.default_rng(3).normal(160, 10, 200)) > C.PSI_THRESHOLD

    shifted = feats.copy()
    shifted.loc[shifted["timestamp"] > shifted["timestamp"].max() - pd.Timedelta(hours=72), "aqi"] += 80
    ev = drift_mod.check_data_drift(shifted)
    assert any(e["metric"] == "aqi" and e["drifted"] for e in ev), "data drift not detected"
    assert not any(e["metric"] == "temp_c" and e["drifted"] for e in ev), "false positive on temp"

    latest = feats["timestamp"].max()
    stamps = pd.date_range(latest - pd.Timedelta(hours=30), latest, freq="h")
    actual = feats.set_index("timestamp")["aqi"]
    led = pd.DataFrame({"city": C.CITY, "issued_at": stamps - pd.Timedelta(hours=24), "forecast_for": stamps,
                        "metric": "aqi", "forecast": actual.loc[stamps].values + 60.0, "model": "x"})
    mev = drift_mod.check_model_drift(get_store(), feats, led)
    assert mev and mev[0]["drifted"] and mev[0]["score"] > C.MODEL_DRIFT_RATIO
    print(f"ok drift: model error ratio {mev[0]['score']:.1f}x validation RMSE")


def test_graph_optional():
    try:
        from src.agents.graph import build_graph
        build_graph()
        print("ok langgraph graph compiles")
    except ImportError:
        print("skip langgraph (package missing)")


if __name__ == "__main__":
    test_helpers()
    ft_ = test_features()
    test_train(ft_)
    f_, st_ = test_forecast_alert_report()
    test_drift(f_, st_)
    test_graph_optional()
    print("\nALL TESTS PASSED")
