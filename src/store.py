"""Storage layer.

* HopsworksStore  -> Hopsworks Feature Store (feature groups) + Model Registry   (production)
* LocalStore      -> CSV files in ./data and joblib models in ./models            (offline dev / tests)

`get_store()` picks Hopsworks when HOPSWORKS_API_KEY is set (and FORCE_LOCAL != 1).
"""
from __future__ import annotations

import json
import os
import tempfile
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src import config as C

# name -> (primary key, event time)
FG_SPECS = {
    C.RAW_FG: (["city", "timestamp"], "timestamp"),
    C.FEATURE_FG: (["city", "timestamp"], "timestamp"),
    C.FORECAST_FG: (["city", "metric", "forecast_for", "issued_at"], "issued_at"),
    C.LLM_FG: (["call_id"], "logged_at"),
    C.FAIL_FG: (["call_id"], "logged_at"),
    C.DRIFT_FG: (["event_id"], "logged_at"),
    C.ALERT_FG: (["alert_id"], "logged_at"),
    C.REPORT_FG: (["report_id"], "logged_at"),
    C.COMPARE_FG: (["run_id", "metric", "model"], "trained_at"),
}
TIME_COLS = ("timestamp", "issued_at", "forecast_for", "logged_at", "trained_at", "peak_time")


def _parse_times(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for c in TIME_COLS:
        if c in df.columns:
            df[c] = pd.to_datetime(df[c], errors="coerce", utc=True).dt.tz_localize(None)
    return df


def _prepare(df: pd.DataFrame) -> pd.DataFrame:
    df = _parse_times(df)
    df.columns = [c.lower() for c in df.columns]
    for c in df.columns:
        if df[c].dtype == bool:
            df[c] = df[c].astype(int)
    return df.reset_index(drop=True)


class _BaseStore:
    name = "base"

    def save_model(self, name, bundle, metrics):  # pragma: no cover
        raise NotImplementedError

    def load_model(self, name):  # pragma: no cover
        raise NotImplementedError

    def get_metrics(self, name):  # pragma: no cover
        raise NotImplementedError


# ------------------------------------------------------------------ local
class LocalStore(_BaseStore):
    name = "local"

    def __init__(self):
        C.DATA_DIR.mkdir(parents=True, exist_ok=True)
        C.MODEL_DIR.mkdir(parents=True, exist_ok=True)

    def _path(self, name):
        return C.DATA_DIR / f"{name}.csv"

    def read(self, name: str) -> pd.DataFrame:
        p = self._path(name)
        if not p.exists():
            return pd.DataFrame()
        return _parse_times(pd.read_csv(p))

    def upsert(self, name: str, df: pd.DataFrame, keys=None) -> None:
        if df is None or len(df) == 0:
            return
        keys = keys or FG_SPECS[name][0]
        new = _prepare(df)
        old = self.read(name)
        both = pd.concat([old, new], ignore_index=True) if len(old) else new
        both = both.drop_duplicates(subset=keys, keep="last")
        sort_col = FG_SPECS[name][1]
        if sort_col in both.columns:
            both = both.sort_values(sort_col)
        both.to_csv(self._path(name), index=False)

    append = upsert

    def save_model(self, name, bundle, metrics):
        d = C.MODEL_DIR / name
        d.mkdir(parents=True, exist_ok=True)
        joblib.dump(bundle, d / "model.joblib")
        (d / "metrics.json").write_text(json.dumps(metrics, indent=2))

    def load_model(self, name):
        d = C.MODEL_DIR / name
        if not (d / "model.joblib").exists():
            return None, None
        return joblib.load(d / "model.joblib"), json.loads((d / "metrics.json").read_text())

    def get_metrics(self, name):
        f = C.MODEL_DIR / name / "metrics.json"
        return json.loads(f.read_text()) if f.exists() else None


# ------------------------------------------------------------- hopsworks
class HopsworksStore(_BaseStore):
    name = "hopsworks"

    def __init__(self):
        import hopsworks

        self.project = hopsworks.login(project=C.HOPSWORKS_PROJECT, api_key_value=C.HOPSWORKS_API_KEY)
        self.fs = self.project.get_feature_store()
        self._mr = None
        self._fgs: dict = {}

    @property
    def mr(self):
        if self._mr is None:
            self._mr = self.project.get_model_registry()
        return self._mr

    def _fg(self, name):
        if name not in self._fgs:
            pk, et = FG_SPECS[name]
            self._fgs[name] = self.fs.get_or_create_feature_group(
                name=name, version=C.FG_VERSION, primary_key=pk, event_time=et,
                description=f"{name} for the weather/AQI forecasting pipeline", online_enabled=False,
                time_travel_format=C.TIME_TRAVEL_FORMAT,
            )
            try:  # statistics jobs are extra Spark jobs; the free tier quota cannot run many at once
                self._fgs[name].statistics_config = False
                self._fgs[name].update_statistics_config()
            except Exception as e:
                print(f"[store] could not disable statistics for {name}: {type(e).__name__}")
        return self._fgs[name]

    def read(self, name: str) -> pd.DataFrame:
        last = None
        for attempt in range(2):  # the query service can time out on a cold start -> retry once
            try:
                return _parse_times(self._fg(name).read())
            except Exception as e:  # empty / not materialised yet / timeout
                last = e
                time.sleep(3)
        print(f"[store] read({name}) -> empty ({type(last).__name__}: {last})")
        return pd.DataFrame()

    def upsert(self, name: str, df: pd.DataFrame, keys=None) -> None:
        if df is None or len(df) == 0:
            return
        df = _prepare(df)
        for c in df.columns:  # one stable numeric type (double) so batches never clash
            if pd.api.types.is_integer_dtype(df[c]) or pd.api.types.is_bool_dtype(df[c]):
                df[c] = df[c].astype("float64")
        if name == C.RAW_FG:  # fixed raw schema: every source column always present, as double
            for c in C.RAW_VALUE_COLS:
                if c not in df.columns:
                    df[c] = np.nan
                df[c] = pd.to_numeric(df[c], errors="coerce").astype("float64")
        fg = self._fg(name)
        for f in fg.features:  # columns known to the feature group but absent in this batch
            if f.name not in df.columns:
                df[f.name] = np.nan
        # wait for each materialization job: they then run one after another, because the free
        # Hopsworks tier has a small Spark quota and rejects jobs started in parallel
        fg.insert(df, write_options={"wait_for_job": True})

    append = upsert

    def save_model(self, name, bundle, metrics):
        with tempfile.TemporaryDirectory() as d:
            joblib.dump(bundle, os.path.join(d, "model.joblib"))
            m = self.mr.python.create_model(
                name=name, metrics={k: float(v) for k, v in metrics.items()},
                description=f"{bundle.get('model_type')} for {bundle.get('metric')} (24h ahead)",
            )
            m.save(d)

    def _best(self, name):
        try:
            return self.mr.get_best_model(name, "val_rmse", "min")
        except Exception:
            return None

    def load_model(self, name):
        m = self._best(name)
        if m is None:
            return None, None
        path = m.download()
        return joblib.load(os.path.join(path, "model.joblib")), dict(m.training_metrics or {})

    def get_metrics(self, name):
        m = self._best(name)
        return dict(m.training_metrics or {}) if m is not None else None


# ----------------------------------------------------------------- helpers
_STORE = None


def get_store():
    global _STORE
    if _STORE is None:
        if C.HOPSWORKS_API_KEY and not C.FORCE_LOCAL:
            _STORE = HopsworksStore()
        else:
            _STORE = LocalStore()
        print(f"[store] backend = {_STORE.name}")
    return _STORE


def reset_store():  # used by tests
    global _STORE
    _STORE = None


def register_if_better(name: str, bundle: dict, metrics: dict, key: str = "val_rmse"):
    """Model Registry rule: replace the current model ONLY when the new one scores better on validation."""
    store = get_store()
    cur = store.get_metrics(name)
    if cur and key in cur and float(cur[key]) <= float(metrics[key]):
        return False, cur
    store.save_model(name, bundle, metrics)
    return True, cur


def load_features(store=None, city: str | None = None) -> pd.DataFrame:
    store = store or get_store()
    df = store.read(C.FEATURE_FG)
    if df.empty:
        return df
    df = df[df["city"] == (city or C.CITY)]
    return df.sort_values("timestamp").reset_index(drop=True)


def load_recent(name: str, hours: int, time_col: str = "logged_at", store=None) -> pd.DataFrame:
    store = store or get_store()
    df = store.read(name)
    if df.empty or time_col not in df.columns:
        return df
    cutoff = pd.Timestamp.utcnow().tz_localize(None) - pd.Timedelta(hours=hours)
    return df[df[time_col] >= cutoff].reset_index(drop=True)