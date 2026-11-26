"""EDA + explainability. Writes PNG/CSV files into reports/eda and reports/shap (the dashboard shows them).

* EDA per metric: distribution, time series (+24h rolling mean), hourly profile, ACF, correlation heatmap,
  missing/outlier summary.
* SHAP (TreeExplainer) on a Random Forest fitted per target, plus LIME for one AQI prediction.
  The explained model is a Random Forest of the same features (a surrogate when another family won),
  so explanations are available for every metric. Falls back to RF feature importances if `shap` is missing.

Run:  python -m src.explain
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config as C
from src.features import get_feature_cols
from src.store import get_store, load_features

EDA_COLS = ["aqi", "pm25", "temp_c", "precip_mm", "humidity", "uv_index", "wind_speed", "wind_dir"]


def acf(x: np.ndarray, nlags: int = 72) -> np.ndarray:
    x = np.asarray(x, float) - np.nanmean(x)
    denom = float((x * x).sum()) or 1.0
    return np.array([1.0] + [float((x[:-k] * x[k:]).sum() / denom) for k in range(1, nlags + 1)])


def eda(feats: pd.DataFrame) -> None:
    out = C.REPORT_DIR / "eda"
    out.mkdir(parents=True, exist_ok=True)
    f = feats.set_index("timestamp")
    summary = []
    for col in EDA_COLS:
        s = f[col].astype(float)
        fig, ax = plt.subplots(2, 2, figsize=(11, 7))
        ax[0, 0].hist(s.dropna(), bins=40, color="#3b82f6")
        ax[0, 0].set_title(f"{col}: distribution")
        ax[0, 1].plot(s.index, s.values, lw=0.4, color="#9ca3af")
        ax[0, 1].plot(s.index, s.rolling(24, min_periods=1).mean(), lw=1.2, color="#ef4444")
        ax[0, 1].set_title(f"{col}: time series + 24h mean")
        prof = s.groupby(s.index.hour).agg(["mean", "std"])
        ax[1, 0].plot(prof.index, prof["mean"], color="#10b981")
        ax[1, 0].fill_between(prof.index, prof["mean"] - prof["std"], prof["mean"] + prof["std"], alpha=0.2, color="#10b981")
        ax[1, 0].set_title(f"{col}: mean ± sd by hour of day (UTC)")
        ax[1, 1].bar(range(73), acf(s.values, 72), color="#8b5cf6")
        ax[1, 1].set_title(f"{col}: autocorrelation (72 lags)")
        fig.tight_layout()
        fig.savefig(out / f"eda_{col}.png", dpi=85)
        plt.close(fig)
        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        iqr = q3 - q1
        outliers = ((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).mean() * 100
        summary.append({"metric": col, "rows": int(s.notna().sum()), "mean": s.mean(), "std": s.std(),
                        "min": s.min(), "median": s.median(), "max": s.max(),
                        "outlier_pct_iqr": round(outliers, 2),
                        "imputed_row_pct": round(float(f["is_imputed"].mean() * 100), 2)})
    corr = f[["aqi", "pm25", "temp_c", "precip_mm", "humidity", "uv_index", "wind_speed"]].corr()
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(corr.values, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)), corr.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(corr)), corr.columns)
    for i in range(len(corr)):
        for j in range(len(corr)):
            ax.text(j, i, f"{corr.values[i, j]:.2f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im)
    ax.set_title("Correlation heatmap")
    fig.tight_layout()
    fig.savefig(out / "correlation.png", dpi=85)
    plt.close(fig)
    pd.DataFrame(summary).round(3).to_csv(out / "summary.csv", index=False)
    print(f"[explain] EDA written to {out}")


def shap_and_lime(feats: pd.DataFrame, metrics: list[str] | None = None) -> None:
    from sklearn.ensemble import RandomForestRegressor

    out = C.REPORT_DIR / "shap"
    out.mkdir(parents=True, exist_ok=True)
    cols = get_feature_cols(feats)
    try:
        import shap
    except ImportError:
        shap = None
        print("[explain] shap not installed - using RF feature importances")
    for metric in metrics or C.MODEL_TARGETS:
        d = feats.dropna(subset=cols + [f"target_{metric}"])
        if len(d) < C.MIN_TRAIN_ROWS:
            continue
        rf = RandomForestRegressor(n_estimators=100, max_depth=10, n_jobs=-1, random_state=0)
        rf.fit(d[cols], d[f"target_{metric}"])
        sample = d[cols].tail(400)
        if shap is not None:
            sv = shap.TreeExplainer(rf).shap_values(sample)
            imp = pd.Series(np.abs(sv).mean(0), index=cols)
            plt.figure()
            shap.summary_plot(sv, sample, show=False, max_display=15)
            plt.title(f"SHAP summary - {metric} (24h ahead)")
            plt.tight_layout()
            plt.savefig(out / f"shap_{metric}.png", dpi=85, bbox_inches="tight")
            plt.close("all")
        else:
            imp = pd.Series(rf.feature_importances_, index=cols)
            top = imp.sort_values().tail(15)
            plt.figure(figsize=(7, 5))
            plt.barh(top.index, top.values, color="#3b82f6")
            plt.title(f"RF feature importance - {metric}")
            plt.tight_layout()
            plt.savefig(out / f"shap_{metric}.png", dpi=85)
            plt.close("all")
        imp.sort_values(ascending=False).head(20).rename("importance").to_csv(out / f"{metric}_importance.csv")

    try:  # LIME: explain the latest AQI prediction
        from lime.lime_tabular import LimeTabularExplainer

        d = feats.dropna(subset=cols + ["target_aqi"])
        rf = RandomForestRegressor(n_estimators=100, max_depth=10, n_jobs=-1, random_state=0).fit(d[cols], d["target_aqi"])
        ex = LimeTabularExplainer(d[cols].values, feature_names=cols, mode="regression", random_state=0)
        row = feats[cols].ffill().bfill().fillna(0).iloc[-1].values
        exp = ex.explain_instance(row, rf.predict, num_features=10)
        exp.as_pyplot_figure()
        plt.tight_layout()
        plt.savefig(out / "lime_aqi_latest.png", dpi=85)
        plt.close("all")
    except ImportError:
        print("[explain] lime not installed - skipped")
    print(f"[explain] SHAP/LIME written to {out}")


if __name__ == "__main__":
    data = load_features(get_store())
    if data.empty:
        raise SystemExit("Feature store empty - run the backfill first.")
    eda(data)
    shap_and_lime(data)
