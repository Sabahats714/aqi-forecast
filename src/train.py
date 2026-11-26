"""Training pipeline.

For every target metric: naive baseline (value 24h ago) + SARIMAX + Ridge + Random Forest + LSTM,
time-based 80/20 split, RMSE / MAE / R2, best model -> Model Registry (only if it beats the
currently registered model on validation RMSE).

Run:  python -m src.train [--skip lstm,sarimax] [--metrics aqi,temp_c] [--reason daily|drift]
"""
from __future__ import annotations

import argparse
import sys
import traceback

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src import config as C
from src.features import get_feature_cols
from src.logging_utils import new_id, utcnow
from src.models import FAMILY, make_model, predict_val
from src.store import get_store, load_features, register_if_better

ALL_MODELS = ["sarimax", "ridge", "random_forest", "lstm"]


def score(y, p) -> dict:
    y, p = np.asarray(y, float), np.asarray(p, float)
    return {
        "val_rmse": float(np.sqrt(mean_squared_error(y, p))),
        "val_mae": float(mean_absolute_error(y, p)),
        "val_r2": float(r2_score(y, p)) if len(y) > 1 and np.var(y) > 0 else 0.0,
    }


def time_split(df: pd.DataFrame, frac: float = 0.8):
    """Chronological split - never shuffled (no leakage from the future)."""
    cut = int(len(df) * frac)
    return df.iloc[:cut], df.iloc[cut:]


def train_metric(metric: str, feats: pd.DataFrame, feature_cols: list[str], skip: set, run_id: str,
                 reason: str, refit_full: bool = True):
    target = f"target_{metric}"
    d = feats.dropna(subset=feature_cols + [target]).reset_index(drop=True)
    if len(d) < C.MIN_TRAIN_ROWS:
        print(f"[train] {metric}: only {len(d)} labelled rows (< {C.MIN_TRAIN_ROWS}) - skipped")
        return []
    tr, va = time_split(d)
    Xtr, ytr, Xva, yva = tr[feature_cols], tr[target].values, va[feature_cols], va[target].values
    trained_at = utcnow()

    rows = []

    def add(name, sc, extra=None):
        rows.append({"run_id": run_id, "trained_at": trained_at, "metric": metric, "model": name,
                     "family": FAMILY[name], "n_train": len(tr), "n_val": len(va), "reason": reason,
                     **sc, **(extra or {})})

    base = score(yva, va[metric].values)  # naive: the observation 24h before the target hour
    add("naive", base)

    fitted = {}
    for kind in ALL_MODELS:
        if kind in skip:
            continue
        try:
            m = make_model(kind, metric, feature_cols)
            m.fit(Xtr, ytr)
            sc = score(yva, predict_val(m, Xtr, Xva))
            fitted[kind] = sc
            add(kind, sc)
        except ImportError as e:
            print(f"[train] {metric}/{kind}: package missing ({e}) - skipped", file=sys.stderr)
        except Exception:
            print(f"[train] {metric}/{kind}: FAILED\n{traceback.format_exc()}", file=sys.stderr)

    for r in rows:
        r["beats_baseline"] = int(r["val_rmse"] < base["val_rmse"]) if r["model"] != "naive" else 0
        r["promoted"] = 0

    if not fitted:
        return rows
    best = min(fitted, key=lambda k: fitted[k]["val_rmse"])
    final = make_model(best, metric, feature_cols)
    if refit_full:  # re-fit the winning model type on train+validation before registering
        final.fit(d[feature_cols], d[target].values)
    else:
        final.fit(Xtr, ytr)
    bundle = {"model": final, "feature_cols": feature_cols, "model_type": best, "metric": metric,
              "trained_rows": len(d), "trained_at": str(trained_at)}
    metrics = fitted[best] | {"baseline_rmse": base["val_rmse"], "n_val": len(va)}
    promoted, cur = register_if_better(f"forecast_{metric}", bundle, metrics)
    for r in rows:
        if r["model"] == best:
            r["promoted"] = int(promoted)
    old = f"{cur['val_rmse']:.3f}" if cur and "val_rmse" in cur else "none"
    print(f"[train] {metric:13s} best={best:14s} rmse={metrics['val_rmse']:.3f} "
          f"(naive {base['val_rmse']:.3f}, registered before: {old}) -> "
          f"{'REGISTERED' if promoted else 'kept existing model'}")
    return rows


def run(metrics: list[str] | None = None, skip: set | None = None, reason: str = "manual",
        refit_full: bool = True) -> pd.DataFrame:
    store = get_store()
    feats = load_features(store)
    if feats.empty:
        raise SystemExit("Feature store is empty - run `python -m src.backfill` first.")
    feature_cols = get_feature_cols(feats)
    run_id = new_id()
    all_rows = []
    for m in metrics or C.MODEL_TARGETS:
        all_rows += train_metric(m, feats, feature_cols, skip or set(), run_id, reason, refit_full)
    comp = pd.DataFrame(all_rows)
    if comp.empty:
        raise SystemExit("Nothing was trained.")
    store.upsert(C.COMPARE_FG, comp)
    C.REPORT_DIR.mkdir(parents=True, exist_ok=True)
    comp.to_csv(C.REPORT_DIR / "models_comparison.csv", index=False)
    print(f"[train] comparison table -> {C.REPORT_DIR / 'models_comparison.csv'}")
    return comp


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics", default="")
    ap.add_argument("--skip", default="", help="comma list: sarimax,ridge,random_forest,lstm")
    ap.add_argument("--reason", default="manual")
    ap.add_argument("--no-refit", action="store_true")
    a = ap.parse_args()
    run([m for m in a.metrics.split(",") if m] or None, {s for s in a.skip.split(",") if s},
        a.reason, not a.no_refit)
