"""Walk-forward machine-learning signal engine for Gieldowy Analityk PRO.

The model is trained only on historical rows whose forward label is already known.
A chronological holdout is used for out-of-sample diagnostics before the final model
is refit on all eligible historical observations.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, precision_score
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

FEATURES = [
    "rsi14", "sma20_gap", "sma50_gap", "sma20_sma50_gap",
    "return1", "return5", "return10", "return20",
    "volatility20", "atr14_pct", "volume_ratio",
]
FORWARD_SESSIONS = 10
MIN_TRAIN_ROWS = 180


def build_features(data: pd.DataFrame) -> pd.DataFrame:
    """Create point-in-time technical features from OHLCV history."""
    if data is None or data.empty or "Close" not in data:
        return pd.DataFrame(columns=FEATURES)
    d = data.copy()
    close = pd.to_numeric(d["Close"], errors="coerce")
    sma20 = close.rolling(20).mean()
    sma50 = close.rolling(50).mean()
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = -delta.clip(upper=0).rolling(14).mean()
    rs = gain / loss.replace(0, np.nan)
    rsi = 100 - 100 / (1 + rs)
    rsi = rsi.mask((loss == 0) & (gain > 0), 100)
    rsi = rsi.mask((gain == 0) & (loss > 0), 0)
    returns = close.pct_change()
    if {"High", "Low"}.issubset(d.columns):
        high = pd.to_numeric(d["High"], errors="coerce")
        low = pd.to_numeric(d["Low"], errors="coerce")
        prev = close.shift(1)
        tr = pd.concat([(high-low), (high-prev).abs(), (low-prev).abs()], axis=1).max(axis=1)
        atr = tr.rolling(14).mean()
    else:
        atr = close * np.nan
    if "Volume" in d.columns:
        volume = pd.to_numeric(d["Volume"], errors="coerce")
        volume_ratio = volume / volume.rolling(20).mean().replace(0, np.nan)
    else:
        volume_ratio = close * np.nan
    out = pd.DataFrame(index=d.index)
    out["rsi14"] = rsi
    out["sma20_gap"] = close / sma20 - 1
    out["sma50_gap"] = close / sma50 - 1
    out["sma20_sma50_gap"] = sma20 / sma50 - 1
    for n in (1, 5, 10, 20):
        out[f"return{n}"] = close.pct_change(n)
    out["volatility20"] = returns.rolling(20).std() * np.sqrt(252)
    out["atr14_pct"] = atr / close
    out["volume_ratio"] = volume_ratio
    return out.replace([np.inf, -np.inf], np.nan)


def _model() -> Pipeline:
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
        ("forest", RandomForestClassifier(
            n_estimators=250, max_depth=5, min_samples_leaf=8,
            max_features="sqrt", class_weight="balanced_subsample",
            random_state=42, n_jobs=-1,
        )),
    ])


def train_and_signal(data: pd.DataFrame, horizon: int = FORWARD_SESSIONS) -> dict:
    """Return a current BUY/HOLD/SELL/NO_TRADE signal plus chronological diagnostics."""
    empty = {"signal": "BRAK DANYCH", "probability_up": None, "validation_accuracy": None,
             "validation_balanced_accuracy": None, "validation_precision": None,
             "training_rows": 0, "validation_rows": 0, "horizon": horizon,
             "reason": "Za mało poprawnych danych do trenowania modelu."}
    if data is None or len(data) < MIN_TRAIN_ROWS + horizon + 60:
        return empty
    features = build_features(data)
    close = pd.to_numeric(data["Close"], errors="coerce")
    forward_return = close.shift(-horizon) / close - 1
    labelled = features.copy()
    labelled["target"] = (forward_return > 0.005).astype(float)
    labelled.loc[forward_return.isna(), "target"] = np.nan
    labelled = labelled.dropna(subset=["target"])
    if len(labelled) < MIN_TRAIN_ROWS + 40 or labelled["target"].nunique() < 2:
        return {**empty, "reason": "Za mało zróżnicowanych obserwacji do wiarygodnego treningu."}

    split = int(len(labelled) * 0.8)
    train, valid = labelled.iloc[:split], labelled.iloc[split:]
    if train["target"].nunique() < 2 or valid.empty:
        return {**empty, "reason": "Dane nie pozwalają na chronologiczny test modelu."}

    validation_model = _model()
    validation_model.fit(train[FEATURES], train["target"].astype(int))
    y_true = valid["target"].astype(int)
    y_pred = validation_model.predict(valid[FEATURES])
    accuracy = float(accuracy_score(y_true, y_pred))
    balanced = float(balanced_accuracy_score(y_true, y_pred))
    precision = float(precision_score(y_true, y_pred, zero_division=0))

    # Refit after out-of-sample evaluation; only past labels are included.
    final_model = _model()
    final_model.fit(labelled[FEATURES], labelled["target"].astype(int))
    latest = features.iloc[[-1]]
    if latest[FEATURES].isna().all(axis=None):
        return {**empty, "reason": "Bieżące wskaźniki są niekompletne."}
    probability = float(final_model.predict_proba(latest[FEATURES])[0][
        list(final_model.classes_).index(1)
    ])
    if probability >= 0.62:
        signal, reason = "KUP", "Model ocenia prawdopodobieństwo dodatniego ruchu jako podwyższone."
    elif probability <= 0.38:
        signal, reason = "SPRZEDAJ / UNIKAJ", "Model ocenia prawdopodobieństwo dodatniego ruchu jako niskie."
    else:
        signal, reason = "TRZYMAJ / CZEKAJ", "Brak wystarczającej przewagi statystycznej dla nowego wejścia."
    return {
        "signal": signal, "probability_up": probability,
        "validation_accuracy": accuracy, "validation_balanced_accuracy": balanced,
        "validation_precision": precision, "training_rows": len(labelled),
        "validation_rows": len(valid), "horizon": horizon, "reason": reason,
        "model": "RandomForestClassifier", "threshold": 0.62,
    }
