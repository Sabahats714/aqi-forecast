---
title: Weather & AQI Forecast
emoji: 🌤️
sdk: gradio
app_file: app.py
pinned: false
---

# 24-hour Weather & Air-Quality Forecasting (Hopsworks + LangGraph + Gradio)

End-to-end, serverless ML system that forecasts **six metrics 24 hours ahead** for one city
(default **Karachi**; change `CITY/LAT/LON`): **AQI, temperature, precipitation (mm + rain probability),
humidity, UV index, wind (speed + direction)**.

```
OpenWeather ┐                                     ┌─ Forecast Agent ─┬─ Alert Agent ──► Weather Report Agent
AQICN       ├─► fuse ─► impute ─► features ─► Hopsworks FS ─► (LangGraph, hourly)   └─ Drift Agent ─► Slack/webhook
Open-Meteo  ┘      (src/ingest.py, hourly GitHub Action)       │                          └─► repository_dispatch ─► training
                                                               ▼
                          train.py (daily + on drift): naive / SARIMAX / Ridge / RF / LSTM ─► Model Registry (only if better)
                                                               ▼
                                   Gradio dashboard (Hugging Face Space) reads the Feature Store
```

## Repository map

| Path | What it does |
|---|---|
| `src/ingest.py` | hourly fetch (OpenWeather, AQICN, Open-Meteo), raw + feature storage |
| `src/features.py` | fusion, imputation, time/derived features, 24h-ahead targets (shared by live + backfill) |
| `src/backfill.py` | historical backfill from Open-Meteo archive / air-quality APIs |
| `src/train.py`, `src/models.py` | 4 model families + naive baseline, time split, RMSE/MAE/R², registry rule |
| `src/agents/` | `graph.py` (LangGraph), `forecast.py`, `alert.py`, `report.py`, `drift.py`, `llm.py` |
| `src/logging_utils.py` | forecast ledger, LLM call log, failure log, drift log (all in the Feature Store) |
| `src/explain.py` | EDA per metric, SHAP + LIME |
| `src/agent_stats.py` | numbers for the report: LLM failure rate, alert quality, drift counts |
| `webapp/dashboard.py`, `app.py` | Gradio dashboard (deploy `app.py`) |
| `.github/workflows/` | `hourly.yml` (ingest + agents), `daily_train.yml` (daily + drift-triggered training) |
| `tests/test_core.py` | offline smoke tests (no network / keys needed) |
| `REPORT.md` | report template to fill in |

## Quick start (VS Code)

```bash
python -m venv .venv                      # Python 3.11 recommended (Hopsworks wheels)
# Windows: .venv\Scripts\activate         # macOS/Linux: source .venv/bin/activate
pip install -r requirements-pipeline.txt
pip install -r requirements.txt           # adds gradio for the dashboard
cp .env.example .env                      # fill in your keys

python -m tests.test_core                 # 1. offline sanity check (no keys needed)
python -m src.backfill --days 120         # 2. historical features + targets -> Hopsworks
python -m src.train                       # 3. train 4 model families x 9 targets, register best
python -m src.ingest                      # 4. one live hourly run
python -m src.agents.graph                # 5. forecast -> alerts -> report / drift
python -m src.explain                     # 6. EDA + SHAP/LIME images in reports/
python app.py                             # 7. dashboard on http://127.0.0.1:7860
```

No Hopsworks key yet? Set `FORCE_LOCAL=1` in `.env` and everything runs on CSV files in `./data`.

## Design decisions (for the report)

* **Fusion**: priority OpenWeather → Open-Meteo for weather; AQI and PM2.5 are the *mean* of AQICN, OpenWeather-derived (PM2.5→US AQI) and Open-Meteo CAMS; UV from Open-Meteo. Per-source columns are kept in `raw_observations`.
* **Imputation**: gaps ≤3 h linear, ≤6 h forward-fill, else same-hour median → global median; wind direction through sin/cos; every row carries `is_imputed`.
* **Targets**: `target_x = x shifted -24 h`. The newest 24 rows have no target and are used only for forecasting: row *t* → forecast for *t+24*, so the 24 newest rows give the whole next-24-hour curve.
* **Models** (per target): naive (value 24 h ago), SARIMAX (regression with AR(1) errors on current/lag-24/rolling/hour features), Ridge, Random Forest, LSTM (24-step window, PyTorch). Chronological 80/20 split. The winner is re-fit on all data and registered **only if its validation RMSE beats the registered model**.
* **Agents**: Alert rules are fixed (`config.ALERT_RULES`); the LLM only rewords. Report is LLM-written. Both retry 3× and fall back to templates; every attempt is logged (prompt, response, latency, status) and failures go to the failure log.
* **Drift**: data drift = PSI (>0.25) + KS test on live 72 h vs training rows; model drift = RMSE of matured 24 h forecasts vs registry validation RMSE (>1.5×). Drift → webhook alert → `repository_dispatch` (`drift-detected`) → `daily_train.yml`, with a 12 h cooldown.
* **Explainability**: SHAP TreeExplainer on a Random Forest per target (a surrogate when another family wins) and LIME for the latest AQI prediction.

## Deployment

1. **GitHub secrets**: `HOPSWORKS_API_KEY`, `HOPSWORKS_PROJECT`, `OPENWEATHER_KEY`, `AQICN_TOKEN`, `GROQ_API_KEY`; optional `TEAM_WEBHOOK_URL`, `GH_DISPATCH_TOKEN`. Optional repo *variables*: `CITY`, `LAT`, `LON`.
2. Run `hourly-ingest-and-agents` and `train-models` once manually from the Actions tab.
3. **Hugging Face Space** (SDK = Gradio): link or push this repo, add `HOPSWORKS_API_KEY` (+ `HOPSWORKS_PROJECT`) as Space secrets. The Space uses `requirements.txt` and `app.py`.

## Known limitations

* Historical data comes only from Open-Meteo (OpenWeather history is paid, AQICN has no free history), so training rows contain Open-Meteo values while live rows are fused with the other sources. Drift monitoring is the safety net for this shift.
* GitHub's scheduled workflows can start several minutes late and are paused after 60 days without repository activity on public repos.
* Open-Meteo requires attribution (CAMS / Open-Meteo) and AQICN data is for non-commercial use.
