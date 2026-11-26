"""Model zoo: naive baseline, SARIMAX (statistical), Ridge / Random Forest (classical ML), LSTM (deep learning).

All models expose fit(X, y) / predict(X). The LSTM additionally exposes predict_seq(X) because it
needs the previous `window-1` rows as context.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from src import config as C

FAMILY = {
    "naive": "baseline",
    "sarimax": "statistical",
    "ridge": "classical_ml",
    "random_forest": "classical_ml",
    "lstm": "deep_learning",
}


# ---------------------------------------------------------------- SARIMAX
class SarimaxModel:
    """Regression with AR(1) errors: SARIMAX(endog=target_24h_ahead, exog=[current value, lag24, hour sin/cos]).

    A plain univariate SARIMAX cannot give a 24h-ahead forecast for every row cheaply, so the
    seasonal / persistence information enters through the exogenous columns.
    """

    def __init__(self, exog_cols: list[str], max_rows: int = 2000):
        self.exog_cols = exog_cols
        self.max_rows = max_rows

    def fit(self, X: pd.DataFrame, y):
        from statsmodels.tsa.statespace.sarimax import SARIMAX

        X = X[self.exog_cols].tail(self.max_rows)
        y = np.asarray(y, dtype=float)[-len(X):]
        self.mu, self.sd = X.mean(), X.std().replace(0, 1.0).fillna(1.0)
        Z = ((X - self.mu) / self.sd).values
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.res = SARIMAX(y, exog=Z, order=(1, 0, 0), trend="c").fit(disp=False, maxiter=60)
        return self

    def predict(self, X: pd.DataFrame):
        Z = ((X[self.exog_cols] - self.mu) / self.sd).values
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return np.asarray(self.res.forecast(steps=len(Z), exog=Z), dtype=float)


# ------------------------------------------------------------------- LSTM
def _make_net(n_features: int, hidden: int):
    import torch.nn as nn

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.lstm = nn.LSTM(n_features, hidden, batch_first=True)
            self.head = nn.Linear(hidden, 1)

        def forward(self, x):
            out, _ = self.lstm(x)
            return self.head(out[:, -1, :]).squeeze(-1)

    return Net()


class LSTMModel:
    def __init__(self, window: int = 24, hidden: int = 48, epochs: int = 12, lr: float = 1e-3,
                 batch: int = 64, seed: int = 0):
        self.window, self.hidden, self.epochs, self.lr, self.batch, self.seed = window, hidden, epochs, lr, batch, seed

    def _windows(self, Xs: np.ndarray) -> np.ndarray:
        pad = np.repeat(Xs[:1], self.window - 1, axis=0)
        Xp = np.concatenate([pad, Xs], axis=0)
        win = np.lib.stride_tricks.sliding_window_view(Xp, (self.window, Xs.shape[1]))
        return np.ascontiguousarray(win[:, 0]).astype(np.float32)

    def fit(self, X: pd.DataFrame, y):
        import torch

        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        Xv = np.asarray(X, dtype=np.float32)
        yv = np.asarray(y, dtype=np.float32)
        self.mu, self.sd = Xv.mean(0), Xv.std(0) + 1e-6
        self.ymu, self.ysd = float(yv.mean()), float(yv.std() + 1e-6)
        W = torch.tensor(self._windows((Xv - self.mu) / self.sd))
        t = torch.tensor((yv - self.ymu) / self.ysd)
        net = _make_net(Xv.shape[1], self.hidden)
        opt = torch.optim.Adam(net.parameters(), lr=self.lr)
        loss_fn = torch.nn.MSELoss()
        n = len(W)
        for _ in range(self.epochs):
            perm = torch.randperm(n)
            for i in range(0, n, self.batch):
                b = perm[i:i + self.batch]
                opt.zero_grad()
                loss = loss_fn(net(W[b]), t[b])
                loss.backward()
                opt.step()
        self.n_features = Xv.shape[1]
        self.state = {k: v.detach().cpu() for k, v in net.state_dict().items()}
        return self

    def predict_seq(self, X: pd.DataFrame):
        import torch

        Xv = (np.asarray(X, dtype=np.float32) - self.mu) / self.sd
        net = _make_net(self.n_features, self.hidden)
        net.load_state_dict(self.state)
        net.eval()
        with torch.no_grad():
            out = net(torch.tensor(self._windows(Xv))).numpy()
        return out * self.ysd + self.ymu

    def predict(self, X: pd.DataFrame):
        return self.predict_seq(X)


# ---------------------------------------------------------------- factory
def sarimax_cols(metric: str, feature_cols: list[str]) -> list[str]:
    wanted = [metric, f"{metric}_lag24", f"{metric}_roll24", "hour_sin", "hour_cos"]
    return [c for c in wanted if c in feature_cols]


def make_model(kind: str, metric: str, feature_cols: list[str]):
    if kind == "ridge":
        from sklearn.linear_model import Ridge
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        return make_pipeline(StandardScaler(), Ridge(alpha=10.0))
    if kind == "random_forest":
        from sklearn.ensemble import RandomForestRegressor

        return RandomForestRegressor(n_estimators=200, max_depth=12, min_samples_leaf=3,
                                     n_jobs=-1, random_state=0)
    if kind == "sarimax":
        return SarimaxModel(sarimax_cols(metric, feature_cols))
    if kind == "lstm":
        return LSTMModel()
    raise ValueError(kind)


# -------------------------------------------------------------- inference
def predict_val(model, X_train: pd.DataFrame, X_val: pd.DataFrame):
    """Validation predictions; the LSTM gets the tail of the training set as context."""
    if hasattr(model, "predict_seq"):
        ctx = model.window - 1
        return model.predict_seq(pd.concat([X_train.tail(ctx), X_val]))[ctx:]
    return np.asarray(model.predict(X_val), dtype=float)


def predict_last(bundle: dict, feats: pd.DataFrame, n: int = C.HORIZON):
    """Predictions for the newest `n` feature rows. Row at hour t forecasts hour t+24."""
    cols = bundle["feature_cols"]
    X = feats[cols].ffill().bfill().fillna(0.0)
    m = bundle["model"]
    if hasattr(m, "predict_seq"):
        return np.asarray(m.predict_seq(X.tail(n + m.window - 1)))[-n:]
    return np.asarray(m.predict(X.tail(n)), dtype=float)


def postprocess(metric: str, values) -> np.ndarray:
    v = np.asarray(values, dtype=float)
    if metric == "rain_flag":
        return np.clip(v, 0, 1)
    if metric == "humidity":
        return np.clip(v, 0, 100)
    if metric in ("aqi", "precip_mm", "uv_index", "wind_speed"):
        return np.clip(v, 0, None)
    if metric in ("wind_dir_sin", "wind_dir_cos"):
        return np.clip(v, -1, 1)
    return v
