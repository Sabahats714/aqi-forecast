"""Hourly feature pipeline: fetch -> raw store -> fuse/impute/features -> feature store.

Run:  python -m src.ingest
"""
from __future__ import annotations

import sys
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import requests

from src import config as C
from src.features import build_feature_table
from src.store import get_store

TIMEOUT = 20
_PM25_BREAKPOINTS = [  # US EPA (2024 revision): (c_lo, c_hi, aqi_lo, aqi_hi)
    (0.0, 9.0, 0, 50), (9.1, 35.4, 51, 100), (35.5, 55.4, 101, 150),
    (55.5, 125.4, 151, 200), (125.5, 225.4, 201, 300), (225.5, 325.4, 301, 500),
]


def pm25_to_us_aqi(pm25: float) -> float:
    """Convert PM2.5 (ug/m3) to the US AQI scale (used for the OpenWeather-derived AQI)."""
    if pm25 is None or np.isnan(pm25):
        return np.nan
    c = np.floor(pm25 * 10) / 10
    for lo, hi, a_lo, a_hi in _PM25_BREAKPOINTS:
        if c <= hi:
            return round((a_hi - a_lo) / (hi - lo) * (max(c, lo) - lo) + a_lo, 1)
    return 500.0


def _get(url: str, params: dict, tries: int = 3) -> dict:
    last = None
    for i in range(tries):
        try:
            r = requests.get(url, params=params, timeout=TIMEOUT)
            r.raise_for_status()
            return r.json()
        except Exception as e:  # network error, 4xx/5xx, bad json
            last = e
            time.sleep(1.5 * (i + 1))
    raise RuntimeError(f"GET {url.split('?')[0]} failed after {tries} tries: {last}")


# ------------------------------------------------------------------ sources
def fetch_openweather() -> dict:
    if not C.OPENWEATHER_KEY:
        raise RuntimeError("OPENWEATHER_KEY not set")
    base = {"lat": C.LAT, "lon": C.LON, "appid": C.OPENWEATHER_KEY}
    w = _get("https://api.openweathermap.org/data/2.5/weather", base | {"units": "metric"})
    out = {
        "temp_c_ow": w["main"]["temp"],
        "humidity_ow": w["main"]["humidity"],
        "wind_speed_ow": w.get("wind", {}).get("speed", 0.0) * 3.6,  # m/s -> km/h
        "wind_dir_ow": w.get("wind", {}).get("deg", np.nan),
        "precip_mm_ow": w.get("rain", {}).get("1h", 0.0) + w.get("snow", {}).get("1h", 0.0),
    }
    try:  # pollution is a separate endpoint; a failure here must not lose the weather fields
        p = _get("https://api.openweathermap.org/data/2.5/air_pollution", base)["list"][0]
        out["pm25_ow"] = p["components"]["pm2_5"]
        out["aqi_ow"] = pm25_to_us_aqi(out["pm25_ow"])
    except Exception as e:
        print(f"[ingest] OpenWeather pollution failed: {e}", file=sys.stderr)
    return out


def fetch_aqicn() -> dict:
    if not C.AQICN_TOKEN:
        raise RuntimeError("AQICN_TOKEN not set")
    j = _get(f"https://api.waqi.info/feed/geo:{C.LAT};{C.LON}/", {"token": C.AQICN_TOKEN})
    if j.get("status") != "ok":
        raise RuntimeError(f"AQICN status={j.get('status')} data={j.get('data')}")
    d = j["data"]
    out = {}
    aqi = pd.to_numeric(d.get("aqi"), errors="coerce")  # sometimes "-"
    if pd.notna(aqi):
        out["aqi_aq"] = float(aqi)
    pm25 = d.get("iaqi", {}).get("pm25", {}).get("v")
    if pm25 is not None:
        out["pm25_aq"] = float(pm25)
    return out


def fetch_open_meteo() -> dict:
    """Keyless source: weather + CAMS air quality + UV index."""
    out = {}
    try:
        w = _get("https://api.open-meteo.com/v1/forecast", {
            "latitude": C.LAT, "longitude": C.LON, "timezone": "UTC",
            "current": "temperature_2m,relative_humidity_2m,precipitation,wind_speed_10m,wind_direction_10m",
        })["current"]
        out |= {"temp_c_om": w["temperature_2m"], "humidity_om": w["relative_humidity_2m"],
                "precip_mm_om": w["precipitation"], "wind_speed_om": w["wind_speed_10m"],
                "wind_dir_om": w["wind_direction_10m"]}
    except Exception as e:
        print(f"[ingest] Open-Meteo weather failed: {e}", file=sys.stderr)
    try:
        a = _get("https://air-quality-api.open-meteo.com/v1/air-quality", {
            "latitude": C.LAT, "longitude": C.LON, "timezone": "UTC", "current": "us_aqi,pm2_5,uv_index",
        })["current"]
        out |= {"aqi_om": a.get("us_aqi"), "pm25_om": a.get("pm2_5"), "uv_index_om": a.get("uv_index")}
    except Exception as e:
        print(f"[ingest] Open-Meteo air quality failed: {e}", file=sys.stderr)
    return out


# --------------------------------------------------------------------- main
def collect_observation() -> dict:
    now = pd.Timestamp(datetime.now(timezone.utc)).tz_localize(None).floor("h")
    row = {"city": C.CITY, "timestamp": now}
    for name, fn in (("openweather", fetch_openweather), ("aqicn", fetch_aqicn), ("open-meteo", fetch_open_meteo)):
        try:
            row |= fn()
            print(f"[ingest] {name}: ok")
        except Exception as e:  # API downtime -> gap, handled later by imputation
            print(f"[ingest] {name}: FAILED -> {e}", file=sys.stderr)
    return row


def run(history_days: int = 14, upsert_rows: int = 36) -> pd.DataFrame:
    store = get_store()
    row = collect_observation()
    if len(row) <= 2:
        raise SystemExit("No source returned data; nothing to store.")
    new = pd.DataFrame([row])
    store.upsert(C.RAW_FG, new)

    old = store.read(C.RAW_FG)
    if len(old):
        old = old[(old["city"] == C.CITY) & (old["timestamp"] >= row["timestamp"] - pd.Timedelta(days=history_days))]
    raw = pd.concat([old, new], ignore_index=True).drop_duplicates(["city", "timestamp"], keep="last")

    feats = build_feature_table(raw, C.CITY)
    # re-upsert the newest rows: rows from 24h ago now receive their target
    store.upsert(C.FEATURE_FG, feats.tail(upsert_rows))
    print(f"[ingest] stored {len(feats.tail(upsert_rows))} feature rows, latest={feats['timestamp'].iloc[-1]}")
    return feats


if __name__ == "__main__":
    run()
