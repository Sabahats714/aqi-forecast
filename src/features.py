"""Fusion, imputation, feature engineering and target creation.

The SAME `build_feature_table` is used by the hourly pipeline and the historical backfill,
so training and inference features can never diverge.

Fusion strategy (documented for the report)
-------------------------------------------
* temp_c, humidity, wind_speed, wind_dir, precip_mm : source PRIORITY  OpenWeather -> Open-Meteo
* uv_index                                           : Open-Meteo only
* aqi, pm25                                          : MEAN of every source that has a value
                                                       (AQICN, OpenWeather-derived, Open-Meteo CAMS)
* every raw per-source column is also kept in `raw_observations`.

Imputation strategy
-------------------
1. gaps <= 3 h             -> linear interpolation
2. longer gaps (<= 6 h)    -> forward fill
3. anything still missing  -> median of the same hour-of-day, then global median, then 0
4. wind direction is imputed through its sin/cos components (circular variable)
5. every row gets `is_imputed` (0/1) and `n_imputed` (count of imputed fields)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import config as C

BASE_COLS = ["aqi", "temp_c", "humidity", "wind_speed", "precip_mm", "uv_index", "pm25"]
FUSED_COLS = BASE_COLS + ["wind_dir"]

FUSION = {
    "temp_c": ("priority", ["temp_c_ow", "temp_c_om"]),
    "humidity": ("priority", ["humidity_ow", "humidity_om"]),
    "wind_speed": ("priority", ["wind_speed_ow", "wind_speed_om"]),
    "wind_dir": ("priority", ["wind_dir_ow", "wind_dir_om"]),
    "precip_mm": ("priority", ["precip_mm_ow", "precip_mm_om"]),
    "uv_index": ("priority", ["uv_index_om"]),
    "pm25": ("mean", ["pm25_aq", "pm25_ow", "pm25_om"]),
    "aqi": ("mean", ["aqi_aq", "aqi_ow", "aqi_om"]),
}


# ------------------------------------------------------------------ fusion
def fuse(raw: pd.DataFrame) -> pd.DataFrame:
    """Time-align all sources to one record per hour."""
    raw = raw.copy()
    raw["timestamp"] = pd.to_datetime(raw["timestamp"])
    raw["timestamp"] = raw["timestamp"].dt.floor("h")
    raw = raw.sort_values("timestamp").drop_duplicates("timestamp", keep="last").set_index("timestamp")
    full = pd.date_range(raw.index.min(), raw.index.max(), freq="h")
    raw = raw.reindex(full)

    out = pd.DataFrame(index=full)
    for col, (mode, sources) in FUSION.items():
        present = [s for s in sources if s in raw.columns]
        if not present:
            out[col] = np.nan
            continue
        block = raw[present].apply(pd.to_numeric, errors="coerce")
        out[col] = block.mean(axis=1) if mode == "mean" else block.bfill(axis=1).iloc[:, 0]
    out.index.name = "timestamp"
    return out


# --------------------------------------------------------------- imputation
def _interp_short_gaps(s: pd.Series, max_gap: int = 3) -> pd.Series:
    """Linear interpolation, but only for gaps of at most `max_gap` consecutive NaNs."""
    filled = s.interpolate(method="linear", limit_area="inside")
    isna = s.isna()
    grp = (isna != isna.shift()).cumsum()
    run = isna.groupby(grp).transform("sum")
    out = s.copy()
    mask = isna & (run <= max_gap) & filled.notna()
    out[mask] = filled[mask]
    return out


def impute(fused: pd.DataFrame) -> pd.DataFrame:
    df = fused.copy()
    rad = np.deg2rad(df["wind_dir"])
    df["wind_dir_sin"] = np.sin(rad)
    df["wind_dir_cos"] = np.cos(rad)
    cols = BASE_COLS + ["wind_dir_sin", "wind_dir_cos"]

    missing = df[cols].isna()
    for c in cols:
        df[c] = _interp_short_gaps(df[c], 3)
    df[cols] = df[cols].ffill(limit=6)
    hod_median = df[cols].groupby(df.index.hour).transform("median")
    df[cols] = df[cols].fillna(hod_median)
    df[cols] = df[cols].fillna(df[cols].median())
    df[cols] = df[cols].fillna(0.0)

    df["humidity"] = df["humidity"].clip(0, 100)
    for c in ("precip_mm", "uv_index", "wind_speed", "aqi", "pm25"):
        df[c] = df[c].clip(lower=0)
    df["wind_dir"] = (np.rad2deg(np.arctan2(df["wind_dir_sin"], df["wind_dir_cos"])) % 360).round(1)
    df["is_imputed"] = missing.any(axis=1).astype(int)
    df["n_imputed"] = missing.sum(axis=1).astype(int)
    return df


# ------------------------------------------------------- feature engineering
def build_features(imp: pd.DataFrame, city: str) -> pd.DataFrame:
    f = pd.DataFrame(index=imp.index)
    for c in BASE_COLS + ["wind_dir", "wind_dir_sin", "wind_dir_cos"]:
        f[c] = imp[c]
    f["rain_flag"] = (imp["precip_mm"] > C.PRECIP_RAIN_THRESHOLD_MM).astype(float)

    # time features (cyclical encodings + plain ints as the task asks)
    idx = imp.index
    f["hour"] = idx.hour
    f["day"] = idx.day
    f["month"] = idx.month
    f["dayofweek"] = idx.dayofweek
    f["hour_sin"] = np.sin(2 * np.pi * idx.hour / 24)
    f["hour_cos"] = np.cos(2 * np.pi * idx.hour / 24)
    f["dow_sin"] = np.sin(2 * np.pi * idx.dayofweek / 7)
    f["dow_cos"] = np.cos(2 * np.pi * idx.dayofweek / 7)
    f["month_sin"] = np.sin(2 * np.pi * (idx.month - 1) / 12)
    f["month_cos"] = np.cos(2 * np.pi * (idx.month - 1) / 12)

    # derived features: rate of change, rolling means, lags
    for c in BASE_COLS:
        s = imp[c]
        f[f"{c}_diff1"] = s.diff(1)
        f[f"{c}_roll3"] = s.rolling(3, min_periods=1).mean()
        f[f"{c}_roll6"] = s.rolling(6, min_periods=1).mean()
        f[f"{c}_roll24"] = s.rolling(24, min_periods=1).mean()
        f[f"{c}_lag1"] = s.shift(1)
        f[f"{c}_lag3"] = s.shift(3)
        f[f"{c}_lag24"] = s.shift(24)

    f["is_imputed"] = imp["is_imputed"]
    f.insert(0, "city", city)
    f.insert(1, "timestamp", f.index)
    return f.reset_index(drop=True)


def add_targets(feat: pd.DataFrame) -> pd.DataFrame:
    """target_<m> = value of <m> 24 hours ahead. The newest 24 rows get NaN (forecast-only rows)."""
    feat = feat.sort_values("timestamp").reset_index(drop=True)
    for m in C.MODEL_TARGETS:
        feat[f"target_{m}"] = feat[m].shift(-C.HORIZON)
    return feat


def build_feature_table(raw: pd.DataFrame, city: str | None = None) -> pd.DataFrame:
    """raw observations -> fused -> imputed -> features -> targets."""
    city = city or C.CITY
    return add_targets(build_features(impute(fuse(raw)), city))


def get_feature_cols(df: pd.DataFrame) -> list[str]:
    skip = {"city", "timestamp", "wind_dir"}
    return [c for c in df.columns if c not in skip and not c.startswith("target_")]
