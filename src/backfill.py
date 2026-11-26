"""Historical backfill (same feature code as the hourly pipeline).

OpenWeather history is paid, so history comes from the free Open-Meteo archive / forecast(past_days) /
air-quality APIs. Those columns are stored with the `_om` suffix so they fuse exactly like live data.

Run:  python -m src.backfill --days 120
"""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone

import pandas as pd

from src import config as C
from src.features import build_feature_table
from src.ingest import _get
from src.store import get_store

WEATHER_VARS = "temperature_2m,relative_humidity_2m,precipitation,wind_speed_10m,wind_direction_10m"
WEATHER_MAP = {"temperature_2m": "temp_c_om", "relative_humidity_2m": "humidity_om",
               "precipitation": "precip_mm_om", "wind_speed_10m": "wind_speed_om",
               "wind_direction_10m": "wind_dir_om"}
AQ_MAP = {"us_aqi": "aqi_om", "pm2_5": "pm25_om", "uv_index": "uv_index_om"}


def _hourly(j: dict, mapping: dict) -> pd.DataFrame:
    h = j["hourly"]
    df = pd.DataFrame({"timestamp": pd.to_datetime(h["time"])})
    for src, dst in mapping.items():
        df[dst] = h.get(src)
    return df


def fetch_weather_history(start: datetime, end: datetime) -> pd.DataFrame:
    parts = []
    # ERA5 archive lags ~5 days; recent days come from the forecast API's past_days (<= 92)
    archive_end = min(end, datetime.now(timezone.utc) - timedelta(days=6))
    if start < archive_end:
        j = _get("https://archive-api.open-meteo.com/v1/archive", {
            "latitude": C.LAT, "longitude": C.LON, "start_date": start.date().isoformat(),
            "end_date": archive_end.date().isoformat(), "hourly": WEATHER_VARS, "timezone": "UTC"})
        parts.append(_hourly(j, WEATHER_MAP))
    j = _get("https://api.open-meteo.com/v1/forecast", {
        "latitude": C.LAT, "longitude": C.LON, "hourly": WEATHER_VARS, "timezone": "UTC",
        "past_days": 14, "forecast_days": 1})
    parts.append(_hourly(j, WEATHER_MAP))
    df = pd.concat(parts).drop_duplicates("timestamp", keep="last")  # recent API wins on overlap
    return df


def fetch_air_quality_history(start: datetime, end: datetime) -> pd.DataFrame:
    parts, cur = [], start
    while cur < end:  # chunks of 60 days keep responses small
        stop = min(cur + timedelta(days=60), end)
        j = _get("https://air-quality-api.open-meteo.com/v1/air-quality", {
            "latitude": C.LAT, "longitude": C.LON, "hourly": "us_aqi,pm2_5,uv_index", "timezone": "UTC",
            "start_date": cur.date().isoformat(), "end_date": stop.date().isoformat()})
        parts.append(_hourly(j, AQ_MAP))
        cur = stop + timedelta(days=1)
    return pd.concat(parts).drop_duplicates("timestamp", keep="last")


def run(days: int = 120) -> pd.DataFrame:
    end = datetime.now(timezone.utc)
    start = end - timedelta(days=days)
    wx = fetch_weather_history(start, end)
    aq = fetch_air_quality_history(start, end)
    raw = wx.merge(aq, on="timestamp", how="outer").sort_values("timestamp")
    raw = raw[raw["timestamp"] <= pd.Timestamp(end).tz_localize(None).floor("h")]
    raw = raw.dropna(subset=[c for c in raw.columns if c != "timestamp"], how="all")
    raw.insert(0, "city", C.CITY)
    print(f"[backfill] raw rows: {len(raw)}  ({raw['timestamp'].min()} -> {raw['timestamp'].max()})")

    store = get_store()
    store.upsert(C.RAW_FG, raw)
    feats = build_feature_table(raw, C.CITY)  # targets = value 24h ahead; newest 24 rows have none
    store.upsert(C.FEATURE_FG, feats)
    n_fc = feats[[f"target_{C.MODEL_TARGETS[0]}"]].isna().sum().iloc[0]
    print(f"[backfill] feature rows: {len(feats)}  (forecast-only rows without target: {n_fc})")
    return feats


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=120)
    run(ap.parse_args().days)
