# Setup guide (Roman Urdu): VS Code + Gradio

## Step 1: Tools
1. Python **3.11** install karein (python.org), VS Code install karein, VS Code mein "Python" extension lagayein.
2. Git install karein, GitHub par naya **public** repo banayein (jaise `aqi-forecast`).

## Step 2: Free accounts aur keys
| Service | Kahan se | Kya milega |
|---|---|---|
| OpenWeather | openweathermap.org/api (sign up) | `OPENWEATHER_KEY` (activate hone mein ~1-2 ghante lag sakte hain) |
| AQICN | aqicn.org/data-platform/token | `AQICN_TOKEN` |
| Hopsworks | app.hopsworks.ai, phir Account Settings -> API Keys | `HOPSWORKS_API_KEY` aur project ka naam |
| Groq | console.groq.com -> API Keys | `GROQ_API_KEY` |
| Hugging Face | huggingface.co (dashboard deploy ke liye) | free Space |

## Step 3: Project VS Code mein kholein
1. Is poore folder `aqi-forecast-pipeline` ko VS Code mein kholein (File -> Open Folder).
2. Terminal (Ctrl+`) mein:
```powershell
python -m venv .venv
.venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-pipeline.txt
pip install -r requirements.txt
copy .env.example .env
```
3. `.env` file kholein aur apni keys paste karein. `.env` kabhi GitHub par push nahi hoti (`.gitignore` mein hai).
4. VS Code ke niche right side par interpreter `.venv` select karein.

## Step 4: Pehle offline test (keys ki zaroorat nahi)
```powershell
python -m tests.test_core
```
Aakhir mein `ALL TESTS PASSED` aana chahiye.

## Step 5: Poora pipeline ek ek step karke chalayein
VS Code mein **Run and Debug** panel (Ctrl+Shift+D) mein 1-6 ke naam ki ready configurations hain, ya terminal se:
```powershell
python -m src.backfill --days 120   # 1. purana data + targets Hopsworks mein
python -m src.train                 # 2. models train, best Model Registry mein
python -m src.ingest                # 3. live data ka ek hourly run
python -m src.agents.graph          # 4. forecast + alerts + report + drift
python -m src.explain               # 5. EDA aur SHAP/LIME images (reports/ folder)
python app.py                       # 6. Gradio dashboard: http://127.0.0.1:7860
```
Agar abhi Hopsworks key nahi hai to `.env` mein `FORCE_LOCAL=1` likh dein; sab kuch `data/` folder ki CSV files par chalega.

Training mein LSTM aur SARIMAX ki wajah se kuch minute lag sakte hain. Jaldi test ke liye: `python -m src.train --skip lstm,sarimax`.

## Step 6: GitHub par push
```powershell
git init
git add .
git commit -m "Initial commit"
git branch -M main
git remote add origin https://github.com/<username>/<repo>.git
git push -u origin main
```

## Step 7: GitHub Actions (automation)
1. Repo -> Settings -> Secrets and variables -> Actions -> **Secrets**: `HOPSWORKS_API_KEY`, `HOPSWORKS_PROJECT`, `OPENWEATHER_KEY`, `AQICN_TOKEN`, `GROQ_API_KEY` (optional: `TEAM_WEBHOOK_URL`).
2. Settings -> Actions -> General -> Workflow permissions -> **Read and write permissions**.
3. Actions tab mein `train-models` aur `hourly-ingest-and-agents` ko ek ek baar **Run workflow** se chalayein. Uske baad `hourly.yml` har ghante khud chalegi, `daily_train.yml` roz aur drift milne par.

## Step 8: Dashboard deploy (Hugging Face Spaces)
1. huggingface.co -> New Space -> SDK **Gradio** -> public.
2. Space Settings -> Secrets: `HOPSWORKS_API_KEY`, `HOPSWORKS_PROJECT`.
3. Repo ki files Space mein push karein (ya Space ko GitHub repo se sync karein). `README.md` ke upar ka front-matter aur `app.py` Space khud pehchan leta hai.
4. Space ka public URL final submission aur report mein likhein.

## Step 9: Report aur submission
1. Kuch din (kam az kam 1-2 din) pipeline chalne dein taake LLM calls, alerts aur drift logs ban jayein.
2. `python -m src.agent_stats` chalayein -> `reports/agent_stats.md` ke numbers `REPORT.md` mein daalein.
3. `reports/models_comparison.csv` se model table bharein, SHAP/EDA images se findings likhein.
4. Submit karein: **sirf GitHub repo URL** (README mein dashboard URL aur report link hona chahiye).

## Aam masle
| Masla | Hal |
|---|---|
| OpenWeather `401` | key abhi activate nahi hui, 1-2 ghante intezar |
| `Feature store is empty` | pehle `src.backfill` chalayein |
| Hopsworks login fail | API key / project name check karein |
| Groq `429` / model error | `GROQ_MODEL` ko console.groq.com/docs/models ke mutabiq badlein; fallback template khud kaam karega |
| Dashboard khali | pehle `src.train` aur `src.agents.graph` chalna zaroori hai |
| Pehli baar import mein dair | Hopsworks aur torch bade packages hain, sabr karein |
