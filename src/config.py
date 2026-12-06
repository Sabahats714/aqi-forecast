"""Central configuration: city, feature-group names, metrics, alert rules, thresholds.

Everything secret comes from environment variables (.env locally, GitHub Secrets in CI).
"""
from __future__ import annotations

import os
from pathlib import Path

try:  # python-dotenv is optional (CI uses real env vars)
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # pragma: no cover
    pass

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.getenv("DATA_DIR", ROOT / "data"))
MODEL_DIR = Path(os.getenv("MODEL_DIR", ROOT / "models"))
REPORT_DIR = Path(os.getenv("REPORT_DIR", ROOT / "reports"))

# ----------------------------------------------------------------- location
CITY = os.getenv("CITY", "Karachi")
LAT = float(os.getenv("LAT", "24.8607"))
LON = float(os.getenv("LON", "67.0011"))

# --------------------------------------------------------------- credentials
OPENWEATHER_KEY = os.getenv("OPENWEATHER_KEY", "")
AQICN_TOKEN = os.getenv("AQICN_TOKEN", "")
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")  # check console.groq.com/docs/models
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
HOPSWORKS_API_KEY = os.getenv("HOPSWORKS_API_KEY", "")
HOPSWORKS_PROJECT = os.getenv("HOPSWORKS_PROJECT") or None
FORCE_LOCAL = os.getenv("FORCE_LOCAL", "0") == "1"  # 1 = ignore Hopsworks, use ./data CSVs
TEAM_WEBHOOK_URL = os.getenv("TEAM_WEBHOOK_URL", "")  # Slack/Discord-style webhook (optional)
GH_DISPATCH_TOKEN = os.getenv("GH_DISPATCH_TOKEN") or os.getenv("GITHUB_TOKEN", "")
GITHUB_REPOSITORY = os.getenv("GITHUB_REPOSITORY", "")  # "user/repo" (set automatically in Actions)

# ------------------------------------------------------- feature group names
RAW_FG = "raw_observations"
FEATURE_FG = "weather_features"
FORECAST_FG = "forecast_ledger"
LLM_FG = "agent_call_log"
FAIL_FG = "failure_log"
DRIFT_FG = "drift_log"
ALERT_FG = "agent_alerts"
REPORT_FG = "weather_reports"
COMPARE_FG = "model_comparison"

# ------------------------------------------------------------------- metrics
FG_VERSION = int(os.getenv("FG_VERSION", "3"))
TIME_TRAVEL_FORMAT = os.getenv("TIME_TRAVEL_FORMAT", "HUDI")  # HUDI | DELTA | NONE

# every raw source column, always stored as double (stable Hopsworks schema)
RAW_VALUE_COLS = [
    "temp_c_ow", "humidity_ow", "wind_speed_ow", "wind_dir_ow", "precip_mm_ow", "pm25_ow", "aqi_ow",
    "aqi_aq", "pm25_aq",
    "temp_c_om", "humidity_om", "precip_mm_om", "wind_speed_om", "wind_dir_om", "aqi_om", "pm25_om",
    "uv_index_om",
]

HORIZON = 24  # hours ahead

# columns that are forecast (each gets its own model). rain_flag -> rain probability,
# wind_dir_sin/cos -> wind direction.
MODEL_TARGETS = [
    "aqi", "temp_c", "precip_mm", "rain_flag", "humidity",
    "uv_index", "wind_speed", "wind_dir_sin", "wind_dir_cos",
]

# the six user-facing metrics (precip = mm + probability, wind = speed + direction)
DISPLAY_METRICS = {
    "AQI": ["aqi"],
    "Temperature (°C)": ["temp_c"],
    "Precipitation": ["precip_mm", "rain_prob"],
    "Humidity (%)": ["humidity"],
    "UV Index": ["uv_index"],
    "Wind": ["wind_speed", "wind_dir"],
}

# ----------------------------------------------------------------- thresholds
PRECIP_RAIN_THRESHOLD_MM = 0.1   # rain_flag = precip > 0.1 mm
PSI_THRESHOLD = 0.25             # data drift
KS_ALPHA = 0.01
MODEL_DRIFT_RATIO = 1.5          # recent RMSE / validation RMSE
DRIFT_MIN_POINTS = 12
DRIFT_LIVE_HOURS = 72
DRIFT_RECENT_ERR_HOURS = 48
TRAIN_COOLDOWN_HOURS = 12
REPORT_HOUR_UTC = int(os.getenv("REPORT_HOUR_UTC", "4"))  # daily report hour (04:00 UTC = 09:00 PKT)
STALE_DATA_HOURS = 3
MIN_TRAIN_ROWS = 200

# Alert rules: (family, column, direction, threshold, level, hazard label).
# Within a family the highest triggered tier wins.
ALERT_RULES = [
    ("aqi", "aqi", ">=", 100, "watch", "Unhealthy for sensitive groups"),
    ("aqi", "aqi", ">=", 150, "warning", "Unhealthy"),
    ("aqi", "aqi", ">=", 200, "warning", "Very unhealthy"),
    ("aqi", "aqi", ">=", 300, "severe", "Hazardous"),
    ("heat", "temp_c", ">=", 35, "watch", "Hot weather"),
    ("heat", "temp_c", ">=", 40, "warning", "Extreme heat"),
    ("heat", "temp_c", ">=", 45, "severe", "Dangerous heat"),
    ("cold", "temp_c", "<=", 5, "watch", "Cold weather"),
    ("cold", "temp_c", "<=", 0, "warning", "Freezing"),
    ("rain", "rain_prob", ">=", 70, "watch", "Rain likely"),
    ("flood", "precip_mm", ">=", 7.5, "warning", "Heavy rain"),
    ("flood", "precip_mm", ">=", 30, "severe", "Extreme rainfall"),
    ("humid", "humidity", ">=", 85, "watch", "Very humid"),
    ("dry", "humidity", "<=", 20, "watch", "Very dry air"),
    ("uv", "uv_index", ">=", 6, "watch", "High UV"),
    ("uv", "uv_index", ">=", 8, "warning", "Very high UV"),
    ("uv", "uv_index", ">=", 11, "severe", "Extreme UV"),
    ("wind", "wind_speed", ">=", 40, "watch", "Strong wind"),
    ("wind", "wind_speed", ">=", 60, "warning", "Damaging wind"),
    ("wind", "wind_speed", ">=", 90, "severe", "Storm-force wind"),
]
FAMILY_UNIT = {"aqi": "AQI", "heat": "°C", "cold": "°C", "rain": "%", "flood": "mm/h",
               "humid": "%", "dry": "%", "uv": "", "wind": "km/h"}