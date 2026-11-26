# Project report: 24-hour weather & AQI forecasting

Repository: `<GitHub URL>` · Dashboard: `<public dashboard URL>` · City: Karachi

> Fill the `<...>` parts after running the pipeline. Numbers for sections 5–6 come from
> `python -m src.agent_stats` (→ `reports/agent_stats.md`) and `reports/models_comparison.csv`.

## 1. Data sources
| Source | Used for | Frequency | Notes |
|---|---|---|---|
| OpenWeather current + air pollution | temp, humidity, wind, rain, PM2.5 (→ US AQI) | hourly (live) | free tier, no history |
| AQICN geo feed | station AQI, PM2.5 | hourly (live) | nearest station; non-commercial use |
| Open-Meteo forecast / archive / air-quality | UV, backup weather/AQI, **historical backfill** | hourly | CAMS-based AQI, keyless; data since 2022-08 |

Fusion rule per metric: see README ("Design decisions"). Backfill window: `<days>` days, `<n>` rows.

## 2. Imputation
Strategy (≤3 h linear, ≤6 h ffill, hour-of-day median, circular handling for wind direction) and measured share of imputed rows: `<x>%` (see `reports/eda/summary.csv`, column `imputed_row_pct`). Why: `<justify>`.

## 3. Exploratory analysis (highlights)
`<daily cycle of temp/UV, AQI seasonality, correlations, outliers - cite images in reports/eda/>`

## 4. Model choices
Families: statistical (SARIMAX), classical ML (Ridge, Random Forest), deep learning (LSTM), naive baseline (value 24 h ago).
Time-based 80/20 split. Metrics: RMSE, MAE, R².

| Metric | Naive RMSE | Best model | Best RMSE | MAE | R² | Beats baseline |
|---|---|---|---|---|---|---|
| AQI | | | | | | |
| Temperature | | | | | | |
| Precipitation (mm) | | | | | | |
| Rain probability | | | | | | |
| Humidity | | | | | | |
| UV index | | | | | | |
| Wind speed | | | | | | |
| Wind direction (sin/cos) | | | | | | |

SHAP findings: `<top features per metric>`; LIME example: `<...>`.

## 5. Agent performance
* **Forecast Agent**: runs/hour, latency, share of persistence fallbacks: `<...>`
* **Alert Agent**: alerts raised by family/level, share worded by LLM vs template, manual quality review of `<n>` alerts (correct hazard? correct audience advice?): `<...>`
* **Weather Report Agent**: reports generated, LLM vs template share, factual consistency check against forecast digest: `<...>`
* **Drift Agent**: checks run, drift events (data / model), trainings triggered, false positives: `<...>`
* **LLM calls**: total `<n>`, success rate `<x>%`, mean/p95 latency `<..>`, failures by status `<429/timeouts/...>` and how the fallbacks behaved.

## 6. Issues and fixes
| Issue | Impact | Fix |
|---|---|---|
| OpenWeather history is paid | no training data from the primary source | backfill from Open-Meteo archive/air-quality |
| Hopsworks inserts are asynchronous | newest rows not readable immediately | merge new rows in memory, `wait_for_job=False` |
| API downtime / missing fields | gaps in hourly data | per-source try/except + imputation + `is_imputed` flag |
| Groq rate limits / errors | missing alert text | 3 retries with back-off, template fallback, failure log |
| Persistent drift would retrain hourly | wasted CI minutes | 12 h cooldown in Drift Agent |
| `<your own issues>` | | |

## 7. Limitations and future work
`<historical/live source shift, single city, SARIMAX simplification, ...>`
