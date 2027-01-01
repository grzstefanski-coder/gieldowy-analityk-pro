"""Purged expanding-window ML signal engine for Gieldowy Analityk PRO.

Validation folds are chronological and separated from training labels by a
horizon-sized gap, preventing forward-return labels from crossing into a
validation period. Signals remain experimental, not investment advice.
"""
from __future__ import annotations

import inspect

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, brier_score_loss, precision_score,
)
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

FEATURES = [
    "rsi14", "sma20_gap", "sma50_gap", "sma20_sma50_gap",
    "return1", "return5", "return10", "return20",
    "volatility20", "atr14_pct", "volume_ratio",
]
FORWARD_SESSIONS = 10
MIN_TRAIN_ROWS = 180
VALIDATION_FOLDS = 3
TARGET_RETURN_THRESHOLD = 0.005
MIN_CALIBRATION_SAMPLES = 40
MIN_CALIBRATION_CLASS_SAMPLES = 10


def _logistic_regression(c_value: float, **kwargs) -> LogisticRegression:
    """Bridge scikit-learn's C-to-alpha API transition without changing L2 strength."""
    try:
        regularization = float(c_value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("c_value must be finite and positive") from exc
    if not np.isfinite(regularization) or regularization <= 0:
        raise ValueError("c_value must be finite and positive")
    parameters = inspect.signature(LogisticRegression).parameters
    if "alpha" in parameters:
        kwargs["alpha"] = 1.0 / regularization
    else:
        kwargs["C"] = regularization
    return LogisticRegression(**kwargs)


def build_features(data: pd.DataFrame) -> pd.DataFrame:
    """Create point-in-time technical features from OHLCV history."""
    if not isinstance(data, pd.DataFrame) or data.empty or "Close" not in data:
        return pd.DataFrame(columns=FEATURES)
    d = data.copy()
    close = pd.to_numeric(d["Close"], errors="coerce").where(lambda values: values > 0)
    sma20 = close.rolling(20).mean()
    sma50 = close.rolling(50).mean()
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = -delta.clip(upper=0).rolling(14).mean()
    rs = gain / loss.replace(0, np.nan)
    rsi = 100 - 100 / (1 + rs)
    rsi = rsi.mask((loss == 0) & (gain > 0), 100)
    rsi = rsi.mask((gain == 0) & (loss > 0), 0)
    rsi = rsi.mask((gain == 0) & (loss == 0), 50)
    returns = close.pct_change()
    if {"High", "Low"}.issubset(d.columns):
        high = pd.to_numeric(d["High"], errors="coerce").where(lambda v: np.isfinite(v) & (v > 0))
        low = pd.to_numeric(d["Low"], errors="coerce").where(lambda v: np.isfinite(v) & (v > 0))
        invalid_range = high < low
        high, low = high.mask(invalid_range), low.mask(invalid_range)
        prev = close.shift(1)
        tr = pd.concat([(high-low), (high-prev).abs(), (low-prev).abs()], axis=1).max(axis=1)
        tr = tr.mask((high <= 0) | (low <= 0) | (high < low))
        atr = tr.rolling(14).mean()
    else:
        atr = close * np.nan
    if "Volume" in d.columns:
        volume = pd.to_numeric(d["Volume"], errors="coerce").where(lambda values: np.isfinite(values) & (values >= 0))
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


def _model(n_estimators: int = 250, max_depth: int | None = 5,
           min_samples_leaf: int = 8) -> Pipeline:
    """Build a reproducible forest; optional parameters support shadow experiments."""
    trees = int(n_estimators)
    leaf = int(min_samples_leaf)
    if isinstance(n_estimators, bool) or trees < 50 or trees > 500 or float(n_estimators) != trees:
        raise ValueError("n_estimators must be an integer between 50 and 500")
    if isinstance(min_samples_leaf, bool) or leaf < 2 or leaf > 30 or float(min_samples_leaf) != leaf:
        raise ValueError("min_samples_leaf must be an integer between 2 and 30")
    if max_depth is not None and (isinstance(max_depth, bool) or int(max_depth) < 2 or int(max_depth) > 20 or float(max_depth) != int(max_depth)):
        raise ValueError("max_depth must be None or an integer between 2 and 20")
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)),
        ("forest", RandomForestClassifier(
            n_estimators=trees, max_depth=max_depth, min_samples_leaf=leaf,
            max_features="sqrt", class_weight="balanced_subsample",
            random_state=42, n_jobs=-1,
        )),
    ])


def passes_signal_quality_gate(balanced_accuracy: float, brier_score: float,
                              baseline_brier: float | None = None,
                              min_balanced_accuracy: float = 0.52,
                              max_brier_score: float = 0.25) -> bool:
    """Require useful discrimination and Brier improvement over the training-prior baseline."""
    try:
        balanced, brier = float(balanced_accuracy), float(brier_score)
        minimum, maximum = float(min_balanced_accuracy), float(max_brier_score)
        baseline = None if baseline_brier is None else float(baseline_brier)
    except (TypeError, ValueError, OverflowError):
        return False
    values = (balanced, brier, minimum, maximum) + (() if baseline is None else (baseline,))
    if not all(np.isfinite(v) for v in values):
        return False
    if baseline is not None and not 0 <= baseline <= 1:
        return False
    return (0 <= balanced <= 1 and 0 <= brier <= 1
            and 0 <= minimum <= 1 and 0 < maximum <= 1
            and balanced >= minimum and brier < maximum
            and (baseline is None or brier < baseline))


def classify_signal_quality_tier(balanced_accuracy: float, brier_score: float,
                                baseline_brier: float | None = None,
                                validation_rows: int = 0) -> str:
    """Classify model quality for shadow monitoring; tier B never authorizes orders.

    Tier A retains the production gate. Tier B is diagnostic only: it modestly
    relaxes thresholds but still requires beating baseline and 90 OOS rows.
    """
    try:
        rows = int(validation_rows)
        if isinstance(validation_rows, bool) or float(validation_rows) != rows or rows < 0:
            return "C_ODRZUCENIE"
        if passes_signal_quality_gate(balanced_accuracy, brier_score, baseline_brier):
            return "A_PRODUKCYJNA"
        if rows < 90:
            return "C_ZA_MALO_DANYCH"
        if passes_signal_quality_gate(balanced_accuracy, brier_score, baseline_brier,
                                      min_balanced_accuracy=0.50, max_brier_score=0.27):
            return "B_OBSERWACJA"
    except (TypeError, ValueError, OverflowError):
        return "C_ODRZUCENIE"
    return "C_ODRZUCENIE"

def train_and_signal(data: pd.DataFrame, horizon: int = FORWARD_SESSIONS,
                     n_estimators: int = 250) -> dict:
    """Return a current signal and purged expanding-window out-of-sample metrics."""
    empty = {
        "signal": "BRAK DANYCH", "probability_up": None,
        "validation_accuracy": None, "validation_balanced_accuracy": None,
        "validation_precision": None, "validation_brier": None,
        "baseline_accuracy": None, "baseline_balanced_accuracy": None,
        "baseline_brier": None, "training_rows": 0, "validation_rows": 0,
        "validation_folds": 0, "horizon": horizon, "oos_predictions": [],
        "reason": "Za mało poprawnych danych do trenowania modelu.",
    }
    try:
        horizon_value = int(horizon)
        valid_horizon = not isinstance(horizon, bool) and float(horizon) == horizon_value and horizon_value >= 1
    except (TypeError, ValueError, OverflowError):
        valid_horizon = False
        horizon_value = FORWARD_SESSIONS
    if not valid_horizon:
        return {**empty, "reason": "Horyzont musi być dodatnią liczbą całkowitą sesji."}
    if not isinstance(data, pd.DataFrame) or data.empty or "Close" not in data:
        return empty
    if len(data) < MIN_TRAIN_ROWS + horizon_value + 60:
        return empty
    data = data.reset_index(drop=True).copy()
    close = pd.to_numeric(data["Close"], errors="coerce")
    if close.isna().any() or not np.isfinite(close).all() or (close <= 0).any():
        return {**empty, "reason": "Ceny zamknięcia muszą być dodatnie i skończone."}
    required_ohlc = {"Open", "High", "Low", "Close"}
    if not required_ohlc.issubset(data.columns):
        return {**empty, "reason": "Model wymaga kompletnych danych OHLC; wolumen może być opcjonalny."}
    if "Date" in data.columns:
        dates = pd.to_datetime(data["Date"], errors="coerce", utc=True)
        if dates.isna().any() or dates.duplicated().any() or not dates.is_monotonic_increasing:
            return {**empty, "reason": "Daty notowań muszą być poprawne, unikalne i rosnące."}
    integrity = validate_market_data(data)
    if not integrity.get("valid", False):
        return {**empty, "reason": "Nieprawidłowe dane OHLC: " + "; ".join(integrity.get("issues", []))}

    features = build_features(data)
    empty["horizon"] = horizon_value
    forward_return = close.shift(-horizon_value) / close - 1
    labelled = features.copy()
    labelled["target"] = (forward_return > TARGET_RETURN_THRESHOLD).astype(float)
    labelled.loc[forward_return.isna(), "target"] = np.nan
    labelled = labelled.dropna(subset=["target"])
    if len(labelled) < MIN_TRAIN_ROWS + 90 or labelled["target"].nunique() < 2:
        return {**empty, "reason": "Za mało zróżnicowanych obserwacji do walidacji kroczącej."}

    # Expanding-window validation. gap=horizon_value purges training observations
    # whose forward-return labels would otherwise overlap the validation set.
    test_size = max(30, len(labelled) // 8)
    splitter = TimeSeriesSplit(n_splits=VALIDATION_FOLDS, test_size=test_size, gap=horizon_value)
    fold_metrics = []
    challenger_fold_metrics = []
    # Shadow-only hyperparameter candidates; never promoted from these folds.
    tuning_candidates = {
        "depth3_leaf5": {"max_depth": 3, "min_samples_leaf": 5},
        "depth5_leaf12": {"max_depth": 5, "min_samples_leaf": 12},
        "depth7_leaf8": {"max_depth": 7, "min_samples_leaf": 8},
    }
    tuning_fold_metrics = {name: [] for name in tuning_candidates}
    oos_predictions = []
    validation_count = 0
    last_train_count = 0
    try:
        splits = list(splitter.split(labelled))
    except ValueError:
        return {**empty, "reason": "Historia jest zbyt krótka dla walidacji kroczącej."}

    for train_idx, valid_idx in splits:
        train = labelled.iloc[train_idx]
        valid = labelled.iloc[valid_idx]
        if len(train) < MIN_TRAIN_ROWS or train["target"].nunique() < 2 or valid["target"].nunique() < 2:
            continue
        model = _model(n_estimators=n_estimators)
        model.fit(train[FEATURES], train["target"].astype(int))
        y_true = valid["target"].astype(int)
        probabilities = model.predict_proba(valid[FEATURES])[:, list(model.classes_).index(1)]
        y_pred = (probabilities >= 0.5).astype(int)

        # Challenger is evaluated on exactly the same purged chronological folds.
        # It is diagnostic only and never supplies production or paper orders.
        challenger = Pipeline([
            ("imputer", SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)),
            ("scaler", StandardScaler()),
            ("logistic", _logistic_regression(
                0.1, class_weight="balanced", max_iter=1000,
                solver="lbfgs", random_state=42,
            )),
        ])
        challenger.fit(train[FEATURES], train["target"].astype(int))
        challenger_probabilities = challenger.predict_proba(valid[FEATURES])[
            :, list(challenger.classes_).index(1)
        ]
        challenger_predictions = (challenger_probabilities >= 0.5).astype(int)
        challenger_fold_metrics.append({
            "balanced": float(balanced_accuracy_score(y_true, challenger_predictions)),
            "brier": float(brier_score_loss(y_true, challenger_probabilities)),
        })

        # Predeclared RF grid, evaluated on the same purged chronological folds.
        # It is diagnostic only: selecting a winner on these folds would overfit.
        for candidate_name, candidate_params in tuning_candidates.items():
            candidate = _model(n_estimators=50, **candidate_params)
            candidate.fit(train[FEATURES], train["target"].astype(int))
            candidate_probabilities = candidate.predict_proba(valid[FEATURES])[:, list(candidate.classes_).index(1)]
            candidate_predictions = (candidate_probabilities >= 0.5).astype(int)
            tuning_fold_metrics[candidate_name].append({
                "balanced": float(balanced_accuracy_score(y_true, candidate_predictions)),
                "brier": float(brier_score_loss(y_true, candidate_probabilities)),
            })

        for row_position, probability_value, target_value in zip(
                valid.index.to_list(), probabilities, y_true.to_numpy()):
            session_value = (pd.Timestamp(data.iloc[int(row_position)]["Date"]).isoformat()
                             if "Date" in data.columns else int(row_position))
            oos_predictions.append({
                "signal_date": session_value,
                "probability_up": float(probability_value),
                "target": int(target_value),
            })
        majority_probability = float(train["target"].mean())
        majority = int(majority_probability >= 0.5)
        baseline_predictions = np.full(len(y_true), majority)
        baseline_probabilities = np.full(len(y_true), majority_probability)
        fold_metrics.append({
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "balanced": float(balanced_accuracy_score(y_true, y_pred)),
            "precision": float(precision_score(y_true, y_pred, zero_division=0)),
            "brier": float(brier_score_loss(y_true, probabilities)),
            "baseline": float(accuracy_score(y_true, baseline_predictions)),
            "baseline_balanced": float(balanced_accuracy_score(y_true, baseline_predictions)),
            "baseline_brier": float(brier_score_loss(y_true, baseline_probabilities)),
        })
        validation_count += len(valid)
        last_train_count = len(train)

    if len(fold_metrics) < 2:
        return {**empty, "reason": "Nie udało się uzyskać co najmniej dwóch poprawnych, purged foldów."}

    mean = lambda key: float(np.mean([m[key] for m in fold_metrics]))
    final_model = _model(n_estimators=n_estimators)
    final_model.fit(labelled[FEATURES], labelled["target"].astype(int))
    latest = features.iloc[[-1]]
    if latest[FEATURES].isna().all(axis=None):
        return {**empty, "reason": "Bieżące wskaźniki są niekompletne."}
    probability = float(final_model.predict_proba(latest[FEATURES])[0][
        list(final_model.classes_).index(1)
    ])
    balanced_score = mean("balanced")
    brier_score = mean("brier")
    baseline_brier_score = mean("baseline_brier")
    quality_gate_passed = passes_signal_quality_gate(
        balanced_score, brier_score, baseline_brier_score
    )
    quality_tier = classify_signal_quality_tier(
        balanced_score, brier_score, baseline_brier_score, validation_count
    )
    if not quality_gate_passed:
        signal = "OMIŃ / NISKA JAKOŚĆ"
        reason = (
            f"Blokada jakości: balanced accuracy {balanced_score:.3f} "
            f"(wymagane ≥0.520) lub Brier {brier_score:.3f} nie pokonuje baseline "
            f"{baseline_brier_score:.3f} albo przekracza 0.250."
        )
    elif probability >= 0.62:
        signal, reason = "KUP", "Model ocenia prawdopodobieństwo dodatniego ruchu jako podwyższone; walidacja przeszła bramkę jakości."
    elif probability <= 0.38:
        signal, reason = "SPRZEDAJ / UNIKAJ", "Model ocenia prawdopodobieństwo dodatniego ruchu jako niskie; walidacja przeszła bramkę jakości."
    else:
        signal, reason = "TRZYMAJ / CZEKAJ", "Brak wystarczającej przewagi statystycznej dla nowego wejścia."
    return {
        "signal": signal, "probability_up": probability,
        "quality_gate_passed": quality_gate_passed,
        "quality_tier": quality_tier,
        "quality_tier_is_shadow_only": quality_tier == "B_OBSERWACJA",
        "quality_min_balanced_accuracy": 0.52, "quality_max_brier": 0.25,
        "validation_accuracy": mean("accuracy"),
        "validation_balanced_accuracy": balanced_score,
        "validation_precision": mean("precision"),
        "validation_brier": brier_score,
        "baseline_accuracy": mean("baseline"),
        "baseline_balanced_accuracy": mean("baseline_balanced"),
        "baseline_brier": baseline_brier_score,
        "training_rows": len(labelled), "validation_rows": validation_count,
        "validation_folds": len(fold_metrics), "last_fold_training_rows": last_train_count,
        "horizon": horizon_value, "reason": reason,
        "model": "RandomForestClassifier", "threshold": 0.62,
        "hyperparameter_shadow": {
            "status": "ok",
            "production_configuration": {"max_depth": 5, "min_samples_leaf": 8, "n_estimators": n_estimators},
            "candidates": {
                name: {
                    "max_depth": params["max_depth"],
                    "min_samples_leaf": params["min_samples_leaf"],
                    "folds": len(tuning_fold_metrics[name]),
                    "balanced_accuracy_mean": float(np.mean([m["balanced"] for m in tuning_fold_metrics[name]])) if tuning_fold_metrics[name] else None,
                    "balanced_accuracy_worst": float(min(m["balanced"] for m in tuning_fold_metrics[name])) if tuning_fold_metrics[name] else None,
                    "brier_mean": float(np.mean([m["brier"] for m in tuning_fold_metrics[name]])) if tuning_fold_metrics[name] else None,
                    "brier_worst": float(max(m["brier"] for m in tuning_fold_metrics[name])) if tuning_fold_metrics[name] else None,
                }
                for name, params in tuning_candidates.items()
            },
            "diagnostic_only": True,
            "promotion_allowed": False,
            "promotion_note": "Wymagana walidacja zagnieżdżona lub osobny nietknięty okres OOS.",
        },
        "fold_stability": {
            "folds": [
                {
                    "fold": index + 1,
                    "random_forest_balanced_accuracy": metric["balanced"],
                    "random_forest_brier": metric["brier"],
                    "baseline_balanced_accuracy": metric["baseline_balanced"],
                    "baseline_brier": metric["baseline_brier"],
                    "logistic_balanced_accuracy": challenger_fold_metrics[index]["balanced"],
                    "logistic_brier": challenger_fold_metrics[index]["brier"],
                }
                for index, metric in enumerate(fold_metrics)
            ],
            "random_forest_balanced_accuracy_std": float(np.std([m["balanced"] for m in fold_metrics])),
            "random_forest_balanced_accuracy_worst": float(min(m["balanced"] for m in fold_metrics)),
            "random_forest_brier_worst": float(max(m["brier"] for m in fold_metrics)),
            "logistic_balanced_accuracy_std": float(np.std([m["balanced"] for m in challenger_fold_metrics])) if challenger_fold_metrics else None,
            "logistic_balanced_accuracy_worst": float(min(m["balanced"] for m in challenger_fold_metrics)) if challenger_fold_metrics else None,
            "logistic_brier_worst": float(max(m["brier"] for m in challenger_fold_metrics)) if challenger_fold_metrics else None,
            "diagnostic_only": True,
        },
        "model_comparison": {
            "status": "ok" if challenger_fold_metrics else "insufficient_folds",
            "production_model": "RandomForestClassifier",
            "challenger_model": "LogisticRegression",
            "production_balanced_accuracy": balanced_score,
            "production_brier": brier_score,
            "challenger_balanced_accuracy": float(np.mean([m["balanced"] for m in challenger_fold_metrics])) if challenger_fold_metrics else None,
            "challenger_brier": float(np.mean([m["brier"] for m in challenger_fold_metrics])) if challenger_fold_metrics else None,
            "same_chronological_purged_folds": True,
            "challenger_is_diagnostic_only": True,
        },
        "validation_method": "3-fold expanding window; purged gap = forecast horizon",
        "oos_predictions": oos_predictions,
    }




def train_horizon_suite(data: pd.DataFrame, primary_result: dict | None = None,
                       horizons=(1, 5, 10, 20),
                       diagnostic_estimators: int = 100) -> dict:
    """Train independent historical models for several forward horizons.

    The primary 10-session result can be reused so the production scanner does
    not fit the same model twice. Auxiliary horizons use smaller forests and
    are diagnostic only: they do not create extra paper-trading orders.
    """
    try:
        raw_horizons = tuple(horizons)
        normalized = tuple(int(value) for value in raw_horizons)
        if (not normalized or len(set(normalized)) != len(normalized)
                or any(isinstance(value, bool) or float(value) != int(value)
                       or int(value) < 1 for value in raw_horizons)):
            raise ValueError
        trees = int(diagnostic_estimators)
        if isinstance(diagnostic_estimators, bool) or float(diagnostic_estimators) != trees or not 50 <= trees <= 500:
            raise ValueError
    except (TypeError, ValueError, OverflowError):
        return {"status": "invalid_configuration", "models": {},
                "reason": "Nieprawidłowa lista horyzontów lub liczba drzew."}

    models = {}
    for horizon in normalized:
        if (isinstance(primary_result, dict)
                and primary_result.get("horizon") == horizon):
            result = primary_result
        else:
            result = train_and_signal(
                data, horizon=horizon, n_estimators=trees
            )
        models[str(horizon)] = {
            "horizon": horizon,
            "signal": result.get("signal", "BRAK DANYCH"),
            "probability_up": result.get("probability_up"),
            "quality_gate_passed": bool(result.get("quality_gate_passed", False)),
            "validation_accuracy": result.get("validation_accuracy"),
            "validation_balanced_accuracy": result.get("validation_balanced_accuracy"),
            "validation_brier": result.get("validation_brier"),
            "baseline_brier": result.get("baseline_brier"),
            "training_rows": result.get("training_rows", 0),
            "validation_rows": result.get("validation_rows", 0),
            "validation_folds": result.get("validation_folds", 0),
            "reason": result.get("reason"),
            "model": result.get("model", "RandomForestClassifier"),
            "diagnostic_only": horizon != FORWARD_SESSIONS,
        }
    valid_models = [item for item in models.values()
                    if item.get("probability_up") is not None]
    return {
        "status": "trained" if valid_models else "insufficient_history",
        "models": models,
        "horizons": list(normalized),
        "trained_models": len(valid_models),
        "diagnostic_estimators": trees,
        "note": "Horyzonty pomocnicze są diagnostyczne; tylko model 10-sesyjny zasila obecny portfel testowy.",
    }


def backtest_oos_probabilities(data: pd.DataFrame, predictions,
                               horizon: int = FORWARD_SESSIONS,
                               entry_threshold: float = 0.62,
                               round_trip_cost_pct: float = 0.20) -> pd.DataFrame:
    """Backtest held-out model probabilities with next-session-open execution."""
    columns = ["signal_date", "entry_date", "exit_date", "entry_price",
               "exit_price", "model_probability", "gross_return_pct", "net_return_pct"]
    try:
        holding = int(horizon)
        threshold, cost = float(entry_threshold), float(round_trip_cost_pct)
        if (isinstance(horizon, bool) or isinstance(entry_threshold, bool)
                or isinstance(round_trip_cost_pct, bool)
                or float(horizon) != holding or holding < 1
                or not np.isfinite(threshold) or not 0.5 < threshold <= 1
                or not np.isfinite(cost) or not 0 <= cost < 100):
            raise ValueError
    except (TypeError, ValueError, OverflowError):
        return pd.DataFrame(columns=columns)
    if (not isinstance(data, pd.DataFrame) or data.empty
            or not {"Date", "Open", "High", "Low", "Close"}.issubset(data.columns)
            or not isinstance(predictions, (list, pd.DataFrame))):
        return pd.DataFrame(columns=columns)
    history = data.reset_index(drop=True).copy()
    if not validate_market_data(history).get("valid", False):
        return pd.DataFrame(columns=columns)
    dates = pd.to_datetime(history["Date"], errors="coerce", utc=True)
    if dates.isna().any() or dates.duplicated().any() or not dates.is_monotonic_increasing:
        return pd.DataFrame(columns=columns)
    rows = predictions.to_dict("records") if isinstance(predictions, pd.DataFrame) else predictions
    normalized = []
    for item in rows:
        if not isinstance(item, dict):
            continue
        stamp = pd.to_datetime(item.get("signal_date"), errors="coerce", utc=True)
        raw_probability = item.get("probability_up")
        if isinstance(raw_probability, bool):
            continue
        try:
            probability = float(raw_probability)
        except (TypeError, ValueError, OverflowError):
            continue
        if pd.isna(stamp) or not np.isfinite(probability) or not 0 <= probability <= 1:
            continue
        normalized.append((stamp.normalize(), probability))
    if not normalized:
        return pd.DataFrame(columns=columns)
    date_to_position = {stamp.normalize(): idx for idx, stamp in enumerate(dates)}
    normalized.sort(key=lambda item: item[0])
    trades, last_exit = [], -1
    opens = pd.to_numeric(history["Open"], errors="coerce")
    closes = pd.to_numeric(history["Close"], errors="coerce")
    for signal_date, probability in normalized:
        if probability < threshold:
            continue
        signal_position = date_to_position.get(signal_date)
        if signal_position is None:
            continue
        entry_position, exit_position = signal_position + 1, signal_position + holding
        if entry_position <= last_exit or exit_position >= len(history):
            continue
        entry_price, exit_price = float(opens.iloc[entry_position]), float(closes.iloc[exit_position])
        if (not np.isfinite(entry_price) or entry_price <= 0
                or not np.isfinite(exit_price) or exit_price <= 0):
            continue
        gross = (exit_price / entry_price - 1) * 100
        trades.append({
            "signal_date": dates.iloc[signal_position],
            "entry_date": dates.iloc[entry_position],
            "exit_date": dates.iloc[exit_position],
            "entry_price": entry_price, "exit_price": exit_price,
            "model_probability": probability, "gross_return_pct": gross,
            "net_return_pct": gross - cost,
        })
        last_exit = exit_position
    return pd.DataFrame(trades, columns=columns)


def detect_breakout_setup(data: pd.DataFrame, lookback: int = 20,
                          breakout_buffer_pct: float = 0.5,
                          near_resistance_pct: float = 2.0,
                          breakout_volume_ratio: float = 1.5,
                          watch_volume_ratio: float = 1.2) -> dict:
    """Detect confirmed close-through-resistance and pre-breakout watch setups.

    Resistance is the rolling high of prior sessions only (shifted by one row),
    so today's high/close cannot leak into its own resistance level.
    Uses daily OHLCV; it is a screening heuristic, not a prediction guarantee.
    """
    empty = {
        "breakout_status": "BRAK DANYCH", "resistance": None,
        "distance_to_resistance_pct": None, "volume_ratio": None,
        "atr": None, "entry_reference": None, "stop_reference": None,
        "target_reference": None, "breakout_strength": 0.0, "reason": "Brak kompletnych danych OHLCV.",
    }
    required = {"High", "Low", "Close", "Volume"}
    if data is None or data.empty or not required.issubset(data.columns):
        return empty
    try:
        n = int(lookback)
        if isinstance(lookback, bool) or float(lookback) != n or n < 5:
            raise ValueError
        buffer = float(breakout_buffer_pct)
        near = float(near_resistance_pct)
        breakout_vol = float(breakout_volume_ratio)
        watch_vol = float(watch_volume_ratio)
        if not all(np.isfinite(v) for v in (buffer, near, breakout_vol, watch_vol)):
            raise ValueError
        if buffer < 0 or near <= 0 or breakout_vol <= 0 or watch_vol <= 0:
            raise ValueError
    except (TypeError, ValueError, OverflowError):
        return {**empty, "reason": "Nieprawidłowe parametry detekcji wybicia."}

    high = pd.to_numeric(data["High"], errors="coerce")
    low = pd.to_numeric(data["Low"], errors="coerce")
    close = pd.to_numeric(data["Close"], errors="coerce")
    volume = pd.to_numeric(data["Volume"], errors="coerce")
    if len(data) < n + 15:
        return {**empty, "reason": "Za krótka historia do wyznaczenia oporu i wolumenu."}
    values = pd.concat([high, low, close, volume], axis=1)
    if (not np.isfinite(values.to_numpy(dtype=float)).all()
            or (high <= 0).any() or (low <= 0).any() or (close <= 0).any()
            or (volume < 0).any() or (high < low).any()
            or (high < close).any() or (low > close).any()):
        return {**empty, "reason": "Niepoprawne lub niekompletne OHLCV."}

    resistance_series = high.shift(1).rolling(n, min_periods=n).max()
    support_series = low.shift(1).rolling(n, min_periods=n).min()
    volume_average = volume.shift(1).rolling(20, min_periods=15).mean()
    previous_close = close.shift(1)
    true_range = pd.concat([
        high - low, (high - previous_close).abs(), (low - previous_close).abs()
    ], axis=1).max(axis=1)
    atr_series = true_range.rolling(14, min_periods=14).mean()
    resistance = float(resistance_series.iloc[-1]) if pd.notna(resistance_series.iloc[-1]) else np.nan
    support = float(support_series.iloc[-1]) if pd.notna(support_series.iloc[-1]) else np.nan
    avg_volume = float(volume_average.iloc[-1]) if pd.notna(volume_average.iloc[-1]) else np.nan
    atr = float(atr_series.iloc[-1]) if pd.notna(atr_series.iloc[-1]) else np.nan
    last_close, last_high, last_volume = float(close.iloc[-1]), float(high.iloc[-1]), float(volume.iloc[-1])
    if not all(np.isfinite(v) and v > 0 for v in (resistance, support, avg_volume, atr)) or support >= resistance:
        return {**empty, "reason": "Nie można wiarygodnie wyznaczyć oporu, wsparcia, średniego wolumenu lub ATR."}
    # Independent measured-move objective: project the prior range above resistance.
    # Unlike a fixed 2R target, this can fail the R/R gate when the breakout is extended. 
    projected_target = resistance + (resistance - support)

    distance = (resistance / last_close - 1.0) * 100.0
    vol_ratio = last_volume / avg_volume if avg_volume > 0 else np.nan
    confirmed = last_close > resistance * (1 + buffer / 100.0) and vol_ratio >= breakout_vol
    near_level = (last_close <= resistance * (1 + buffer / 100.0)
                  and distance >= -buffer and distance <= near)
    if confirmed:
        status = "WYBICIE POTWIERDZONE"
        reason = "Zamknięcie ponad oporem z wymaganym wzrostem wolumenu; możliwy retest, ryzyko fałszywego wybicia nadal istnieje."
        entry = last_close
        stop = resistance - atr
        target = projected_target
        strength = min(100.0, 60.0 + max(0.0, vol_ratio - breakout_vol) * 10.0)
    elif near_level and vol_ratio >= watch_vol:
        status = "PRZED WYBICIEM – OBSERWUJ"
        reason = "Kurs blisko oporu, a wolumen podwyższony; wybicie nie jest jeszcze potwierdzone."
        entry = resistance * (1 + buffer / 100.0)
        stop = resistance - atr
        target = projected_target
        strength = min(59.0, 35.0 + max(0.0, vol_ratio - watch_vol) * 10.0)
    else:
        status = "BRAK SETUPU"
        reason = "Brak jednoczesnego zbliżenia do oporu lub wybicia z potwierdzeniem wolumenem."
        entry = stop = target = None
        strength = 0.0

    return {
        "breakout_status": status, "resistance": resistance,
        "distance_to_resistance_pct": round(distance, 3),
        "volume_ratio": round(vol_ratio, 3), "atr": round(atr, 6),
        "entry_reference": None if entry is None else round(float(entry), 6),
        "stop_reference": None if stop is None else round(float(stop), 6),
        "target_reference": None if target is None else round(float(target), 6),
        "breakout_strength": round(float(strength), 1), "reason": reason,
    }



def score_breakout_candidate(breakout: dict, probability_up: float | None = None,
                             quality_gate_passed: bool = False,
                             balanced_accuracy: float | None = None) -> dict:
    """Rank breakout setups from 0-100 using transparent, bounded components."""
    empty = {"breakout_rank_score": 0.0, "breakout_rank_label": "POZA RANKINGIEM"}
    if not isinstance(breakout, dict):
        return empty
    status = breakout.get("breakout_status")
    if status not in ("WYBICIE POTWIERDZONE", "PRZED WYBICIEM – OBSERWUJ"):
        return empty
    try:
        strength = float(breakout.get("breakout_strength", 0))
        volume = float(breakout.get("volume_ratio"))
        distance = float(breakout.get("distance_to_resistance_pct"))
        probability = float(probability_up) if probability_up is not None else 0.5
        balanced = float(balanced_accuracy) if balanced_accuracy is not None else 0.5
        if not all(np.isfinite(v) for v in (strength, volume, distance, probability, balanced)):
            return empty
    except (TypeError, ValueError, OverflowError):
        return empty
    if volume < 0 or not 0 <= probability <= 1 or not 0 <= balanced <= 1:
        return empty
    proximity = max(0.0, 1.0 - abs(distance) / 2.0) * 100.0
    volume_component = min(100.0, max(0.0, volume / 2.0 * 100.0))
    ml_component = max(0.0, min(100.0, (probability * 0.65 + balanced * 0.35) * 100.0))
    quality_multiplier = 1.0 if quality_gate_passed else 0.75
    status_bonus = 10.0 if status == "WYBICIE POTWIERDZONE" else 0.0
    score = (0.35 * min(100.0, max(0.0, strength))
             + 0.25 * volume_component + 0.20 * proximity
             + 0.20 * ml_component + status_bonus)
    score = float(np.clip(score * quality_multiplier, 0.0, 100.0))
    label = "A – WYSOKI" if score >= 75 else "B – ŚREDNI" if score >= 55 else "C – NISKI"
    return {"breakout_rank_score": round(score, 1), "breakout_rank_label": label}



def analyze_breakout_context(data: pd.DataFrame, lookback: int = 20,
                             recent_sessions: int = 5) -> dict:
    """Classify recent breakout follow-through, failed breakouts, retests and accumulation.

    All resistance levels are computed from prior bars only. This is a daily-bar
    context filter; intraday confirmation and order-book data are not available.
    """
    empty = {
        "breakout_context": "BRAK DANYCH", "failed_breakout": False,
        "retest_holding": False, "volume_accumulation": False,
        "context_reason": "Brak wystarczających danych OHLCV.",
    }
    required = {"High", "Low", "Close", "Volume"}
    if data is None or data.empty or not required.issubset(data.columns):
        return empty
    try:
        n, recent = int(lookback), int(recent_sessions)
        if (isinstance(lookback, bool) or isinstance(recent_sessions, bool)
                or float(lookback) != n or float(recent_sessions) != recent
                or n < 5 or recent < 2):
            raise ValueError
    except (TypeError, ValueError, OverflowError):
        return {**empty, "context_reason": "Nieprawidłowe parametry analizy kontekstu."}
    if len(data) < n + max(20, recent) + 2:
        return empty

    d = data.reset_index(drop=True)
    high = pd.to_numeric(d["High"], errors="coerce")
    low = pd.to_numeric(d["Low"], errors="coerce")
    close = pd.to_numeric(d["Close"], errors="coerce")
    volume = pd.to_numeric(d["Volume"], errors="coerce")
    vals = pd.concat([high, low, close, volume], axis=1)
    if (not np.isfinite(vals.to_numpy(dtype=float)).all()
            or (high <= 0).any() or (low <= 0).any() or (close <= 0).any()
            or (volume < 0).any() or (high < low).any()
            or (close > high).any() or (close < low).any()):
        return {**empty, "context_reason": "Niepoprawne lub niekompletne OHLCV."}

    resistance = high.shift(1).rolling(n, min_periods=n).max()
    avg_volume = volume.shift(1).rolling(20, min_periods=15).mean()
    breakout = (close > resistance * 1.005) & (volume >= avg_volume * 1.5)
    recent_start = max(0, len(d) - recent - 1)
    breakout_indices = [i for i in range(recent_start, len(d) - 1)
                        if bool(breakout.iloc[i]) and pd.notna(resistance.iloc[i])]
    latest_close = float(close.iloc[-1])
    latest_low = float(low.iloc[-1])
    latest_volume = float(volume.iloc[-1])
    latest_avg = float(avg_volume.iloc[-1]) if pd.notna(avg_volume.iloc[-1]) else np.nan

    if breakout_indices:
        last_i = breakout_indices[-1]
        level = float(resistance.iloc[last_i])
        if latest_close < level * 0.995:
            return {
                "breakout_context": "FAŁSZYWE WYBICIE – OSTRZEŻENIE",
                "failed_breakout": True, "retest_holding": False,
                "volume_accumulation": False,
                "context_resistance": round(level, 6),
                "context_reason": "Po wybiciu kurs wrócił poniżej przełamanego oporu; ryzyko pułapki na kupujących.",
            }
        if latest_low <= level * 1.01 and latest_close >= level * 0.995:
            return {
                "breakout_context": "RETEST OPORU – UTRZYMANIE",
                "failed_breakout": False, "retest_holding": True,
                "volume_accumulation": False,
                "context_resistance": round(level, 6),
                "context_reason": "Kurs wrócił w okolice przełamanego poziomu i zamknął się przy/powyżej niego; retest wymaga dalszego potwierdzenia.",
            }

    # Accumulation proxy: elevated volume, close in upper 30% of daily range,
    # and positive 5-session OBV change. It is not institutional-flow data.
    spread = (high - low).replace(0, np.nan)
    close_location = (close - low) / spread
    signed_volume = np.sign(close.diff()).fillna(0) * volume
    obv = signed_volume.cumsum()
    accumulation = (
        (latest_avg > 0) and (latest_volume >= latest_avg * 1.2)
        and pd.notna(close_location.iloc[-1]) and close_location.iloc[-1] >= 0.70
        and len(obv) >= 6 and float(obv.iloc[-1] - obv.iloc[-6]) > 0
    )
    if accumulation:
        return {
            "breakout_context": "AKUMULACJA – SYGNAŁ WSTĘPNY",
            "failed_breakout": False, "retest_holding": False,
            "volume_accumulation": True,
            "context_reason": "Podwyższony wolumen, zamknięcie w górnej części świecy i dodatnia zmiana OBV; wskaźnik pośredni, nie dowód zakupów instytucji.",
        }
    return {
        "breakout_context": "BRAK POTWIERDZENIA",
        "failed_breakout": False, "retest_holding": False,
        "volume_accumulation": False,
        "context_reason": "Brak świeżego potwierdzenia retestu lub warunków akumulacji.",
    }



def analyze_trend_momentum(data: pd.DataFrame) -> dict:
    """Assess trend alignment, momentum and short-term extension using daily OHLC."""
    empty = {
        "trend_state": "BRAK DANYCH", "trend_strength": 0.0,
        "momentum_20_pct": None, "rsi14": None, "atr14_pct": None, "overextended": False,
        "trend_buy_filter": False, "trend_reason": "Za mało danych do oceny trendu.",
    }
    if data is None or data.empty or not {"Close", "High", "Low"}.issubset(data.columns):
        return empty
    close = pd.to_numeric(data["Close"], errors="coerce")
    high = pd.to_numeric(data["High"], errors="coerce")
    low = pd.to_numeric(data["Low"], errors="coerce")
    if len(data) < 220 or not all(np.isfinite(x.to_numpy(dtype=float)).all() for x in (close, high, low)):
        return empty
    if (close <= 0).any() or (high < low).any() or (close > high).any() or (close < low).any():
        return {**empty, "trend_reason": "Niepoprawne dane OHLC."}

    sma20, sma50, sma200 = close.rolling(20).mean(), close.rolling(50).mean(), close.rolling(200).mean()
    delta = close.diff()
    gain, loss = delta.clip(lower=0).rolling(14).mean(), -delta.clip(upper=0).rolling(14).mean()
    rs = gain / loss.replace(0, np.nan)
    rsi = 100 - 100 / (1 + rs)
    rsi = rsi.mask((loss == 0) & (gain > 0), 100)
    rsi = rsi.mask((gain == 0) & (loss > 0), 0)
    rsi = rsi.mask((gain == 0) & (loss == 0), 50)
    prev = close.shift(1)
    tr = pd.concat([high-low, (high-prev).abs(), (low-prev).abs()], axis=1).max(axis=1)
    atr = tr.rolling(14).mean()
    latest = float(close.iloc[-1])
    v20, v50, v200 = float(sma20.iloc[-1]), float(sma50.iloc[-1]), float(sma200.iloc[-1])
    latest_rsi, latest_atr = float(rsi.iloc[-1]), float(atr.iloc[-1])
    momentum = float(close.iloc[-1] / close.iloc[-21] - 1) * 100
    slope50 = float(sma50.iloc[-1] / sma50.iloc[-21] - 1) * 100
    bullish = latest > v200 and v20 > v50 > v200 and slope50 > 0
    bearish = latest < v200 and v20 < v50 < v200 and slope50 < 0
    components = [
        latest > v200, v20 > v50, v50 > v200,
        slope50 > 0, momentum > 0,
    ]
    strength = float(sum(bool(x) for x in components) * 20)
    overextended = latest > v20 + 2.5 * latest_atr or latest_rsi >= 78
    if bullish:
        state, reason = "TREND WZROSTOWY", "Kurs powyżej SMA200, średnie ułożone wzrostowo i dodatnie nachylenie SMA50."
    elif bearish:
        state, reason = "TREND SPADKOWY", "Kurs poniżej SMA200, średnie ułożone spadkowo i ujemne nachylenie SMA50."
    else:
        state, reason = "TREND MIESZANY / BOCZNY", "Brak pełnego potwierdzenia trendu przez SMA20, SMA50, SMA200 i momentum."
    if overextended:
        reason += " Kurs krótkoterminowo rozciągnięty względem SMA20/ATR lub RSI; ryzyko gonienia ceny."
    return {
        "trend_state": state, "trend_strength": strength,
        "momentum_20_pct": round(momentum, 3), "rsi14": round(latest_rsi, 2),
        "sma20": round(v20, 6), "sma50": round(v50, 6), "sma200": round(v200, 6),
        "sma50_slope_20_pct": round(slope50, 3),
        "atr14_pct": round(latest_atr / latest * 100.0, 3),
        "overextended": bool(overextended),
        "trend_buy_filter": bool(bullish and not overextended),
        "trend_reason": reason,
    }



def apply_trend_buy_filter(signal: str, trend: dict) -> str:
    """Block fresh long entries unless the long-term trend filter is confirmed."""
    if signal != "KUP":
        return signal
    if not isinstance(trend, dict) or not bool(trend.get("trend_buy_filter", False)):
        return "OMIŃ / FILTR TRENDU"
    return signal




def apply_market_regime_buy_filter(signal: str, benchmark_trend: dict) -> str:
    """Block fresh buys only when the broad-market benchmark is in a confirmed bear trend."""
    if signal != "KUP":
        return signal
    if isinstance(benchmark_trend, dict) and benchmark_trend.get("trend_state") == "TREND SPADKOWY":
        return "OMIŃ / REŻIM RYNKU"
    return signal


def apply_volatility_buy_filter(signal: str, trend: dict,
                                max_atr_pct: float = 7.5) -> str:
    """Block fresh buys when daily ATR is too large relative to price or unavailable."""
    if signal != "KUP":
        return signal
    try:
        limit = float(max_atr_pct)
        atr_pct = float(trend.get("atr14_pct")) if isinstance(trend, dict) else float("nan")
    except (TypeError, ValueError, OverflowError):
        return "OMIŃ / ZMIENNOŚĆ"
    if not np.isfinite(limit) or limit <= 0 or not np.isfinite(atr_pct) or atr_pct <= 0:
        return "OMIŃ / ZMIENNOŚĆ"
    if atr_pct > limit:
        return "OMIŃ / ZMIENNOŚĆ"
    return signal


def assess_breakout_risk_reward(breakout: dict, min_reward_risk: float = 1.5,
                                max_stop_distance_pct: float = 8.0) -> dict:
    """Validate reference entry/stop/target levels and calculate reward-to-risk."""
    empty = {
        "reward_risk_ratio": None, "stop_distance_pct": None,
        "risk_reward_passed": False, "risk_reward_label": "BRAK POZIOMÓW",
        "risk_reward_reason": "Brak kompletnych poziomów wejścia, stop loss lub celu.",
    }
    if not isinstance(breakout, dict):
        return empty
    try:
        entry = float(breakout.get("entry_reference"))
        stop = float(breakout.get("stop_reference"))
        target = float(breakout.get("target_reference"))
        minimum = float(min_reward_risk)
        max_stop = float(max_stop_distance_pct)
        if not all(np.isfinite(v) for v in (entry, stop, target, minimum, max_stop)):
            raise ValueError
        if (any(isinstance(v, bool) for v in
                (breakout.get("entry_reference"), breakout.get("stop_reference"),
                 breakout.get("target_reference"), min_reward_risk, max_stop_distance_pct))
                or entry <= 0 or stop <= 0 or target <= entry or stop >= entry
                or minimum <= 0 or max_stop <= 0):
            raise ValueError
    except (TypeError, ValueError, OverflowError):
        return empty
    risk = entry - stop
    reward = target - entry
    ratio = reward / risk
    stop_pct = risk / entry * 100.0
    passed = ratio >= minimum and stop_pct <= max_stop
    if passed:
        label, reason = "AKCEPTOWALNE R/R", "Potencjał celu spełnia minimalny stosunek zysku do ryzyka, a odległość stop loss mieści się w limicie."
    elif ratio < minimum:
        label, reason = "ODRZUĆ – ZA NISKIE R/R", f"R/R {ratio:.2f} jest poniżej wymaganego minimum {minimum:.2f}."
    else:
        label, reason = "ODRZUĆ – ZA SZEROKI STOP", f"Stop loss oddalony o {stop_pct:.2f}% przekracza limit {max_stop:.2f}%."
    return {
        "reward_risk_ratio": round(ratio, 3),
        "stop_distance_pct": round(stop_pct, 3),
        "risk_reward_passed": bool(passed),
        "risk_reward_label": label, "risk_reward_reason": reason,
    }



def assess_liquidity_quality(data: pd.DataFrame, market: str = "USA",
                             lookback: int = 20, ticker: str | None = None) -> dict:
    """Estimate tradability from daily turnover and zero-volume frequency.

    Turnover is measured in the instrument's quote currency; thresholds differ
    by market. Intraday high-low range is only a volatility proxy, not a quoted spread.
    """
    empty = {
        "liquidity_label": "BRAK DANYCH", "median_turnover": None,
        "zero_volume_days_pct": None, "median_intraday_range_pct": None,
        "liquidity_factor": 0.80,
        "liquidity_reason": "Brak wystarczających danych do oceny płynności.",
    }
    required = {"High", "Low", "Close", "Volume"}
    if data is None or data.empty or not required.issubset(data.columns):
        return empty
    try:
        n = int(lookback)
        if (isinstance(lookback, bool) or float(lookback) != n or n < 5
                or len(data) < n or market not in {"GPW", "USA", "Europa", "Japonia"}):
            return {**empty, "liquidity_reason": "Nieprawidłowy rynek lub zakres danych do oceny płynności."}
        currency = {"GPW": "PLN", "USA": "USD", "Europa": "EUR", "Japonia": "JPY"}[market]
        if ticker:
            symbol = str(ticker).strip().upper()
            if symbol.endswith(".WA"):
                currency = "PLN"
            elif symbol.endswith(".T"):
                currency = "JPY"
            elif symbol.endswith((".DE", ".AS", ".PA", ".BR", ".LS", ".IR", ".MI")):
                currency = "EUR"
            elif symbol.endswith(".L"):
                currency = "GBP"
            elif symbol.endswith(".SW"):
                currency = "CHF"
            elif symbol.endswith(".OL"):
                currency = "NOK"
            elif "." in symbol:
                currency = "UNKNOWN"
        recent = data.tail(n)
        high = pd.to_numeric(recent["High"], errors="coerce")
        low = pd.to_numeric(recent["Low"], errors="coerce")
        close = pd.to_numeric(recent["Close"], errors="coerce")
        volume = pd.to_numeric(recent["Volume"], errors="coerce")
        values = pd.concat([high, low, close, volume], axis=1)
        if not np.isfinite(values.to_numpy(dtype=float)).all():
            return empty
        if ((close <= 0).any() or (low <= 0).any() or (high < low).any()
                or (close < low).any() or (close > high).any() or (volume < 0).any()):
            return {**empty, "liquidity_reason": "Niepoprawne dane OHLCV."}
        turnover = close * volume
        median_turnover = float(turnover.median())
        zero_pct = float((volume <= 0).mean() * 100.0)
        range_pct = float(((high - low) / close * 100.0).median())
        thresholds = {
            "PLN": (1_000_000.0, 250_000.0),
            "USD": (5_000_000.0, 1_000_000.0),
            "EUR": (2_000_000.0, 500_000.0),
            "JPY": (300_000_000.0, 75_000_000.0),
            "GBP": (2_000_000.0, 500_000.0),
            "CHF": (2_000_000.0, 500_000.0),
        }
        if currency not in thresholds:
            return {**empty, "liquidity_reason": f"Nieobsługiwana waluta notowania: {currency}; sygnał zablokowany."}
        strong, acceptable = thresholds[currency]
        if zero_pct >= 10 or median_turnover < acceptable:
            label, factor = "NISKA PŁYNNOŚĆ", 0.50
        elif median_turnover < strong or zero_pct > 0:
            label, factor = "ŚREDNIA PŁYNNOŚĆ", 0.80
        else:
            label, factor = "WYSOKA PŁYNNOŚĆ", 1.0
        return {
            "liquidity_label": label,
            "median_turnover": round(median_turnover, 2),
            "zero_volume_days_pct": round(zero_pct, 2),
            "median_intraday_range_pct": round(range_pct, 3),
            "liquidity_factor": factor,
            "liquidity_reason": (
                f"Mediana obrotu z {n} sesji: {median_turnover:,.0f} w walucie notowania; "
                f"sesje bez wolumenu: {zero_pct:.1f}%. Zakres High-Low nie jest rzeczywistym spreadem."
            ),
        }
    except (TypeError, ValueError, OverflowError, ZeroDivisionError):
        return empty


def calibrate_probability(raw_probability: float, forecasts: list,
                          min_samples: int = MIN_CALIBRATION_SAMPLES) -> dict:
    """Fit a conservative Platt calibrator using valid, matured ML forecasts only.

    The calibrator is deployed only when it beats raw probabilities on a
    chronological holdout. Invalid records never enter the fit or score.
    """
    from sklearn.linear_model import LogisticRegression

    try:
        raw = float(raw_probability)
        minimum = int(min_samples)
        if isinstance(min_samples, bool) or float(min_samples) != minimum or minimum < 20:
            raise ValueError
    except (TypeError, ValueError, OverflowError):
        return {"probability": None, "applied": False, "samples": 0,
                "reason": "Nieprawidłowe prawdopodobieństwo lub minimalna liczba próbek (minimum 20)."}
    if not np.isfinite(raw) or not 0 <= raw <= 1:
        return {"probability": None, "applied": False, "samples": 0,
                "reason": "Prawdopodobieństwo musi być skończoną wartością 0–1."}
    raw = float(np.clip(raw, 1e-5, 1 - 1e-5))

    history = []
    records = forecasts if isinstance(forecasts, list) else []
    for item in records:
        if not isinstance(item, dict) or item.get("source") != "ML Agent":
            continue
        if item.get("status") not in ("Trafna", "Nietrafna"):
            continue
        try:
            probability = float(item.get("raw_probability"))
            target_value = float(item.get("ml_target"))
            created = pd.to_datetime(item.get("created"), errors="coerce", utc=True)
        except (TypeError, ValueError, OverflowError):
            continue
        if (target_value not in (0.0, 1.0) or not np.isfinite(probability)
                or not 0 <= probability <= 1 or pd.isna(created)):
            continue
        history.append((created, probability, int(target_value)))

    if len(history) < minimum:
        return {"probability": raw, "applied": False, "samples": len(history),
                "reason": f"Potrzeba co najmniej {minimum} poprawnych, zamkniętych prognoz ML."}
    history.sort(key=lambda row: row[0])
    x = np.array([row[1] for row in history], dtype=float)
    y = np.array([row[2] for row in history], dtype=int)
    split = max(10, int(len(y) * 0.8))
    train_y, holdout_y = y[:split], y[split:]
    if (min(np.sum(train_y == 0), np.sum(train_y == 1)) < MIN_CALIBRATION_CLASS_SAMPLES
            or min(np.sum(holdout_y == 0), np.sum(holdout_y == 1)) < 2):
        return {"probability": raw, "applied": False, "samples": len(history),
                "reason": "Za mało przykładów obu klas w treningu lub holdoucie chronologicznym."}

    clipped = np.clip(x, 1e-5, 1 - 1e-5)
    logits = np.log(clipped / (1 - clipped)).reshape(-1, 1)
    try:
        candidate = _logistic_regression(0.5, solver="lbfgs", random_state=42)
        candidate.fit(logits[:split], train_y)
        holdout = candidate.predict_proba(logits[split:])[:, 1]
        baseline_brier = float(np.mean((x[split:] - holdout_y) ** 2))
        candidate_brier = float(np.mean((holdout - holdout_y) ** 2))
    except (ValueError, FloatingPointError):
        return {"probability": raw, "applied": False, "samples": len(history),
                "reason": "Kalibracja nie powiodła się numerycznie; zachowano prawdopodobieństwo bazowe."}
    if not np.isfinite(baseline_brier) or not np.isfinite(candidate_brier):
        return {"probability": raw, "applied": False, "samples": len(history),
                "reason": "Wynik kalibracji jest niefinitywny; zachowano model bazowy.",
                "baseline_brier": baseline_brier, "candidate_brier": candidate_brier}
    if candidate_brier >= baseline_brier - 0.002:
        return {"probability": raw, "applied": False, "samples": len(history),
                "reason": "Kalibracja nie poprawia wyniku na niezależnym fragmencie; zachowano model bazowy.",
                "baseline_brier": baseline_brier, "candidate_brier": candidate_brier}
    try:
        final = _logistic_regression(0.5, solver="lbfgs", random_state=42)
        final.fit(logits, y)
        calibrated = float(final.predict_proba([[np.log(raw / (1 - raw))]])[0, 1])
    except (ValueError, FloatingPointError):
        return {"probability": raw, "applied": False, "samples": len(history),
                "reason": "Końcowa kalibracja nie powiodła się; zachowano model bazowy.",
                "baseline_brier": baseline_brier, "candidate_brier": candidate_brier}
    if not np.isfinite(calibrated):
        return {"probability": raw, "applied": False, "samples": len(history),
                "reason": "Kalibracja zwróciła nieprawidłową wartość; zachowano model bazowy."}
    calibrated = float(np.clip(calibrated, 0.0, 1.0))
    return {"probability": calibrated, "applied": True, "samples": len(history),
            "reason": "Kalibracja zaakceptowana po poprawie Brier score na chronologicznym holdoucie.",
            "baseline_brier": baseline_brier, "candidate_brier": candidate_brier}



def backtest_long_signals(data: pd.DataFrame, horizon: int = 10,
                          round_trip_cost_pct: float = 0.20) -> pd.DataFrame:
    """Non-overlapping long-only technical signals, entered next session at Open.

    Cost is a user-supplied round-trip percentage covering estimated fees,
    spread and slippage. No look-ahead: signal is formed at close, entry is
    next session, and exit is at the close after the requested holding period.
    """
    columns = ["signal_date", "entry_date", "exit_date", "entry_price",
               "exit_price", "gross_return_pct", "net_return_pct"]
    try:
        horizon_value = int(horizon)
        cost_value = float(round_trip_cost_pct)
        valid_params = (not isinstance(horizon, bool)
                        and not isinstance(round_trip_cost_pct, bool)
                        and float(horizon) == horizon_value
                        and horizon_value >= 1 and np.isfinite(cost_value)
                        and 0 <= cost_value < 100)
    except (TypeError, ValueError, OverflowError):
        valid_params = False
        horizon_value, cost_value = 0, 0.0
    if not isinstance(data, pd.DataFrame) or data.empty or not valid_params:
        return pd.DataFrame(columns=columns)
    required = {"Close", "Open"}
    if not required.issubset(data.columns):
        return pd.DataFrame(columns=columns)
    d = data.reset_index(drop=True).copy()
    close = pd.to_numeric(d["Close"], errors="coerce")
    open_price = pd.to_numeric(d["Open"], errors="coerce")
    valid_prices = np.isfinite(close) & np.isfinite(open_price) & (close > 0) & (open_price > 0)
    if not valid_prices.all():
        return pd.DataFrame(columns=columns)
    if {"High", "Low"}.issubset(d.columns):
        integrity = validate_market_data(d)
        if not integrity.get("valid", False):
            return pd.DataFrame(columns=columns)
    if "Date" in d:
        parsed_dates = pd.to_datetime(d["Date"], errors="coerce", utc=True)
        if parsed_dates.isna().any() or parsed_dates.duplicated().any() or not parsed_dates.is_monotonic_increasing:
            return pd.DataFrame(columns=columns)
    sma20 = close.rolling(20).mean()
    sma50 = close.rolling(50).mean()
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = -delta.clip(upper=0).rolling(14).mean()
    rs = gain / loss.replace(0, np.nan)
    rsi = 100 - 100 / (1 + rs)
    rsi = rsi.mask((loss == 0) & (gain > 0), 100)
    rsi = rsi.mask((gain == 0) & (loss > 0), 0)
    rsi = rsi.mask((gain == 0) & (loss == 0), 50)
    signal = (close > sma20) & (sma20 > sma50) & rsi.between(50, 70)
    date_values = pd.to_datetime(d["Date"], errors="coerce") if "Date" in d else pd.Series(d.index)
    trades = []
    last_exit = -1
    for i in np.flatnonzero(signal.fillna(False).to_numpy()):
        entry_i, exit_i = int(i) + 1, int(i) + horizon_value
        if entry_i <= last_exit or exit_i >= len(d):
            continue
        entry = float(open_price.iloc[entry_i]) if pd.notna(open_price.iloc[entry_i]) else np.nan
        exit_price = float(close.iloc[exit_i]) if pd.notna(close.iloc[exit_i]) else np.nan
        if not np.isfinite(entry) or not np.isfinite(exit_price) or entry <= 0 or exit_price <= 0:
            continue
        gross = (exit_price / entry - 1) * 100
        trades.append({
            "signal_date": date_values.iloc[i],
            "entry_date": date_values.iloc[entry_i],
            "exit_date": date_values.iloc[exit_i],
            "entry_price": entry,
            "exit_price": exit_price,
            "gross_return_pct": gross,
            "net_return_pct": gross - cost_value,
        })
        last_exit = exit_i
    return pd.DataFrame(trades, columns=columns)




def compare_backtest_horizons(data_by_ticker: dict, horizons=(5, 10, 20),
                              round_trip_cost_pct: float = 0.20) -> dict:
    """Compare fixed technical rules across holding periods on identical ticker histories.

    Returns trade-level diagnostics and the underlying trades by horizon. It
    does not select a single winner: holding periods produce different samples,
    and these statistics are not portfolio returns.
    """
    columns = ["Horyzont (sesje)", "Transakcje", "Liczba tickerów",
               "Zyskowne netto (%)", "Średni zwrot netto (%)",
               "Mediana netto (%)", "Profit Factor"]
    try:
        cost = float(round_trip_cost_pct)
        if isinstance(round_trip_cost_pct, bool) or not np.isfinite(cost) or not 0 <= cost < 100:
            raise ValueError
        normalized = []
        for value in horizons:
            horizon = int(value)
            if isinstance(value, bool) or float(value) != horizon or horizon < 1:
                raise ValueError
            if horizon not in normalized:
                normalized.append(horizon)
        if not normalized:
            raise ValueError
    except (TypeError, ValueError, OverflowError):
        return {"summary": pd.DataFrame(columns=columns), "trades": {},
                "reason": "Horyzonty i koszt transakcji mają nieprawidłowe wartości."}
    if not isinstance(data_by_ticker, dict):
        return {"summary": pd.DataFrame(columns=columns), "trades": {},
                "reason": "Dane muszą być słownikiem tickerów i historii."}

    by_horizon, rows = {}, []
    for horizon in normalized:
        collected = []
        for ticker, history in data_by_ticker.items():
            symbol = str(ticker).strip().upper()
            if not symbol or not isinstance(history, pd.DataFrame):
                continue
            trades = backtest_long_signals(history, horizon=horizon,
                                           round_trip_cost_pct=cost)
            if not trades.empty:
                trades = trades.copy()
                trades["Ticker"] = symbol
                collected.append(trades)
        combined = (pd.concat(collected, ignore_index=True) if collected else
                    pd.DataFrame(columns=["Ticker", "net_return_pct"]))
        by_horizon[horizon] = combined
        returns = pd.to_numeric(combined["net_return_pct"], errors="coerce")
        returns = returns[np.isfinite(returns)]
        wins, losses = returns[returns > 0], -returns[returns < 0]
        loss_total = float(losses.sum())
        factor = (float(wins.sum()) / loss_total if loss_total > 0 else
                  (float("inf") if len(wins) else 0.0))
        rows.append({
            "Horyzont (sesje)": horizon, "Transakcje": int(len(returns)),
            "Liczba tickerów": int(combined["Ticker"].nunique()) if len(combined) else 0,
            "Zyskowne netto (%)": float((returns > 0).mean() * 100) if len(returns) else np.nan,
            "Średni zwrot netto (%)": float(returns.mean()) if len(returns) else np.nan,
            "Mediana netto (%)": float(returns.median()) if len(returns) else np.nan,
            "Profit Factor": factor,
        })
    return {"summary": pd.DataFrame(rows, columns=columns), "trades": by_horizon,
            "reason": "Porównanie diagnostyczne; różne horyzonty generują różne próbki transakcji."}


def calculate_position_size(entry_price: float, atr: float, equity: float,
                            risk_pct: float = 1.0, stop_atr: float = 2.0,
                            max_allocation_pct: float = 20.0) -> dict:
    """ATR-based long position sizing constrained by risk budget and allocation cap."""
    values = (entry_price, atr, equity, risk_pct, stop_atr, max_allocation_pct)
    try:
        entry, volatility, capital, risk, multiple, allocation = map(float, values)
    except (TypeError, ValueError):
        return {"quantity": 0.0, "stop_price": None, "risk_budget": 0.0,
                "position_value": 0.0, "risk_amount": 0.0, "reason": "Nieprawidłowe dane wejściowe."}
    if any(isinstance(v, bool) for v in values) or not all(np.isfinite(v) for v in (entry, volatility, capital, risk, multiple, allocation)):
        return {"quantity": 0.0, "stop_price": None, "risk_budget": 0.0,
                "position_value": 0.0, "risk_amount": 0.0, "reason": "Dane muszą być skończonymi liczbami."}
    if (entry <= 0 or volatility <= 0 or capital <= 0 or not 0 < risk <= 5
            or multiple <= 0 or not 0 < allocation <= 100):
        return {"quantity": 0.0, "stop_price": None, "risk_budget": 0.0,
                "position_value": 0.0, "risk_amount": 0.0, "reason": "Parametry muszą być dodatnie, a limit alokacji <=100%."}
    stop = max(0.0, entry - multiple * volatility)
    per_unit_risk = entry - stop
    if per_unit_risk <= 0:
        return {"quantity": 0.0, "stop_price": stop, "risk_budget": capital * risk / 100,
                "position_value": 0.0, "risk_amount": 0.0, "reason": "Odległość stop-loss jest zerowa."}
    risk_budget = capital * risk / 100
    risk_limited_qty = risk_budget / per_unit_risk
    allocation_limited_qty = capital * allocation / 100 / entry
    quantity = max(0.0, min(risk_limited_qty, allocation_limited_qty))
    value = quantity * entry
    risk_amount = quantity * per_unit_risk
    return {
        "quantity": quantity, "stop_price": stop, "risk_budget": risk_budget,
        "position_value": value, "risk_amount": risk_amount,
        "allocation_pct": value / capital * 100,
        "risk_pct_equity": risk_amount / capital * 100,
        "reason": "Wielkość ograniczona budżetem ryzyka i limitem alokacji.",
    }


def simulate_portfolio_backtest(trades: pd.DataFrame, starting_cash: float = 2000.0,
                                max_positions: int = 5,
                                max_allocation_pct: float = 20.0,
                                market_data: dict | None = None,
                                max_market_exposure_pct: float = 40.0,
                                max_drawdown_stop_pct: float = 15.0) -> dict:
    """Simulate concurrent long positions with daily close-to-market equity.

    market_data maps ticker symbols to frames containing Date and Close.
    Without it, drawdown falls back to realized-only equity.
    """
    try:
        if any(isinstance(value, bool) for value in
               (starting_cash, max_positions, max_allocation_pct,
                max_market_exposure_pct, max_drawdown_stop_pct)):
            raise ValueError("Parametry portfela nie mogą być wartościami logicznymi.")
        cash0, allocation = float(starting_cash), float(max_allocation_pct)
        slots = int(max_positions)
        if isinstance(max_positions, bool) or float(max_positions) != slots:
            raise ValueError("Liczba pozycji musi być całkowita.")
        market_cap = float(max_market_exposure_pct)
        drawdown_stop = float(max_drawdown_stop_pct)
    except (TypeError, ValueError):
        return {"trades": pd.DataFrame(), "starting_cash": 0.0, "ending_equity": 0.0,
                "total_return_pct": 0.0, "max_drawdown_pct": 0.0, "executed": 0,
                "rejected": 0, "reason": "Nieprawidłowe parametry portfela."}
    empty = {"trades": pd.DataFrame(), "starting_cash": cash0, "ending_equity": cash0,
             "total_return_pct": 0.0, "max_drawdown_pct": 0.0, "executed": 0, "rejected": 0}
    if (not np.isfinite(cash0) or cash0 <= 0 or not 1 <= slots <= 100
            or not 0 < allocation <= 100 or not np.isfinite(market_cap)
            or not 0 < market_cap <= 100 or not np.isfinite(drawdown_stop)
            or not 0 < drawdown_stop <= 100):
        return {**empty, "reason": "Kapitał musi być dodatni, liczba pozycji 1–100, limity alokacji 0–100%."}
    required = {"entry_date", "exit_date", "net_return_pct"}
    if not isinstance(trades, pd.DataFrame) or trades.empty or not required.issubset(trades.columns):
        return {**empty, "reason": "Brak transakcji lub wymaganych kolumn."}
    d = trades.copy()
    # Legacy test inputs may omit execution prices; only daily MTM requires them.
    if "entry_price" not in d:
        d["entry_price"] = 1.0
    if "exit_price" not in d:
        d["exit_price"] = 1.0
    d["_entry"] = pd.to_datetime(d["entry_date"], errors="coerce", utc=True)
    d["_exit"] = pd.to_datetime(d["exit_date"], errors="coerce", utc=True)
    d["_return"] = pd.to_numeric(d["net_return_pct"], errors="coerce")
    d["_entry_price"] = pd.to_numeric(d["entry_price"], errors="coerce")
    d["_exit_price"] = pd.to_numeric(d["exit_price"], errors="coerce")
    d = d.dropna(subset=["_entry", "_exit", "_return", "_entry_price", "_exit_price"])
    d = d[(d["_exit"] >= d["_entry"]) & (d["_entry_price"] > 0) & (d["_exit_price"] > 0)
          & np.isfinite(d["_return"]) & np.isfinite(d["_entry_price"]) & np.isfinite(d["_exit_price"])
          & (d["_return"] >= -100)]
    d = d.sort_values(["_entry", "_exit"], kind="stable")
    if "Ticker" in d.columns:
        d["Ticker"] = d["Ticker"].where(d["Ticker"].notna(), "").astype(str).str.strip().str.upper()
    prices = {}
    if isinstance(market_data, dict):
        for ticker, frame in market_data.items():
            if (not isinstance(frame, pd.DataFrame) or frame.empty
                    or not {"Date", "Close"}.issubset(frame.columns)):
                continue
            q = frame[["Date", "Close"]].copy()
            q["Date"] = pd.to_datetime(q["Date"], errors="coerce", utc=True).dt.normalize()
            q["Close"] = pd.to_numeric(q["Close"], errors="coerce")
            if (q["Date"].isna().any() or q["Date"].duplicated().any()
                    or q["Close"].isna().any() or not np.isfinite(q["Close"]).all()
                    or (q["Close"] <= 0).any()):
                continue
            q = q.sort_values("Date")
            prices[str(ticker).strip().upper()] = {
                row.Date: float(row.Close) for row in q.itertuples(index=False)
            }
    rows = [row for _, row in d.iterrows()]
    enforce_market_cap = "Rynek" in d.columns
    effective_market_cap = market_cap if enforce_market_cap else 100.0
    events = sorted(set(d["_entry"].dt.normalize()).union(set(d["_exit"].dt.normalize())))
    if prices:
        for series in prices.values():
            events.extend(series.keys())
        events = sorted(set(events))
    cash, active, results, curve, rejected = cash0, [], [], [cash0], 0
    peak_equity, halted, halt_date, stopped_entries = cash0, False, None, 0
    required_tickers = set(d["Ticker"].dropna().astype(str).str.strip().str.upper()) if "Ticker" in d.columns else set()
    use_mtm = bool(required_tickers) and required_tickers.issubset(prices.keys())
    last_prices = {}
    for day in events:
        # Update last known closes before measuring daily equity.
        for ticker, series in prices.items():
            if day in series and np.isfinite(series[day]) and series[day] > 0:
                last_prices[ticker.strip().upper()] = series[day]
        # Close positions at the day's close before admitting new entries.
        remaining = []
        for pos in active:
            if pos["exit"].normalize() <= day:
                proceeds = pos["capital"] * (1 + pos["return_pct"] / 100)
                cash += proceeds
                results.append({**pos["row"], "allocated_capital": pos["capital"],
                                "pnl": proceeds - pos["capital"], "status": "Zamknięta"})
            else:
                remaining.append(pos)
        active = remaining
        equity_before_entries = cash + sum(
            p["capital"] * (last_prices.get(p["ticker"], p["entry_price"]) / p["entry_price"])
            for p in active
        )
        peak_equity = max(peak_equity, equity_before_entries)
        current_drawdown = (equity_before_entries / peak_equity - 1) * 100 if peak_equity else 0.0
        if not halted and current_drawdown <= -drawdown_stop:
            halted, halt_date = True, day
        for trade in rows:
            if trade["_entry"].normalize() != day:
                continue
            if halted:
                rejected += 1
                stopped_entries += 1
                continue
            equity_now = cash + sum(
                p["capital"] * (last_prices.get(p["ticker"], p["entry_price"]) / p["entry_price"])
                for p in active
            )
            if len(active) >= slots or cash <= 0:
                rejected += 1
                continue
            raw_ticker = trade.get("Ticker", "")
            if "Ticker" in d.columns and (pd.isna(raw_ticker) or not str(raw_ticker).strip()):
                rejected += 1
                continue
            candidate_ticker = str(raw_ticker).strip().upper()
            if "Ticker" in d.columns and not candidate_ticker:
                rejected += 1
                continue
            if candidate_ticker and any(p["ticker"].upper() == candidate_ticker for p in active):
                rejected += 1
                continue
            row = trade.drop(labels=["_entry", "_exit", "_return", "_entry_price", "_exit_price"]).to_dict()
            market = str(row.get("Rynek", "Nieokreślony"))
            market_used = sum(p["capital"] for p in active if p["market"] == market)
            market_room = max(0.0, equity_now * effective_market_cap / 100 - market_used)
            capital = min(cash, equity_now * allocation / 100, market_room)
            if capital <= 0:
                rejected += 1
                continue
            ticker = str(row.get("Ticker", "")).strip().upper()
            active.append({"exit": trade["_exit"], "capital": capital, "market": market,
                           "return_pct": float(trade["_return"]), "entry_price": float(trade["_entry_price"]),
                           "ticker": ticker, "row": row})
            cash -= capital
        equity = cash
        for pos in active:
            mark = last_prices.get(pos["ticker"], pos["entry_price"]) if use_mtm else pos["entry_price"]
            equity += pos["capital"] * (mark / pos["entry_price"])
        curve.append(equity)
    # Any malformed/undated residue is settled conservatively at the modeled exit return.
    for pos in sorted(active, key=lambda p: p["exit"]):
        proceeds = pos["capital"] * (1 + pos["return_pct"] / 100)
        cash += proceeds
        results.append({**pos["row"], "allocated_capital": pos["capital"],
                        "pnl": proceeds - pos["capital"], "status": "Zamknięta"})
        curve.append(cash)
    ending = float(cash)
    values = pd.Series(curve, dtype=float)
    drawdown = float(((values / values.cummax()) - 1).min() * 100) if len(values) else 0.0
    return {"trades": pd.DataFrame(results), "starting_cash": cash0, "ending_equity": ending,
            "total_return_pct": (ending / cash0 - 1) * 100, "max_drawdown_pct": drawdown,
            "executed": len(results), "rejected": rejected,
            "mark_to_market": use_mtm, "max_market_exposure_pct": effective_market_cap,
            "max_drawdown_stop_pct": drawdown_stop, "entries_halted": halted,
            "halt_date": halt_date, "stopped_entries": stopped_entries,
            "reason": "Codzienna wycena po cenach zamknięcia." if use_mtm else "Brak pełnych notowań dziennych — obsunięcie tylko zrealizowane."}


def chronological_backtest_split(trades: pd.DataFrame, train_fraction: float = 0.70) -> dict:
    """Split completed backtest trades chronologically into exploratory and OOS sets."""
    empty = {"in_sample": pd.DataFrame(), "out_of_sample": pd.DataFrame(),
             "cutoff": None, "reason": "Brak transakcji do podziału."}
    try:
        fraction = float(train_fraction)
    except (TypeError, ValueError):
        return {**empty, "reason": "Udział części historycznej musi być liczbą."}
    if not np.isfinite(fraction) or not 0.5 <= fraction <= 0.9:
        return {**empty, "reason": "Udział części historycznej musi mieścić się w zakresie 50–90%."}
    if trades is None or trades.empty or "signal_date" not in trades:
        return empty
    d = trades.copy()
    d["_date"] = pd.to_datetime(d["signal_date"], errors="coerce", utc=True)
    if d["_date"].isna().any():
        return {**empty, "reason": "Transakcje zawierają nieprawidłowe daty sygnału."}
    if ("entry_date" in d.columns) != ("exit_date" in d.columns):
        return {**empty, "reason": "Daty wejścia i wyjścia muszą występować razem."}
    if {"entry_date", "exit_date"}.issubset(d.columns):
        d["_entry_check"] = pd.to_datetime(d["entry_date"], errors="coerce", utc=True)
        d["_exit_check"] = pd.to_datetime(d["exit_date"], errors="coerce", utc=True)
        if (d["_entry_check"].isna().any() or d["_exit_check"].isna().any()
                or (d["_exit_check"] < d["_entry_check"]).any()
                or (d["_date"] > d["_entry_check"]).any()):
            return {**empty, "reason": "Transakcje zawierają nieprawidłowe daty wejścia lub wyjścia; daty sygnału muszą poprzedzać wejście."}
        d = d.drop(columns=["_entry_check", "_exit_check"])
    if "net_return_pct" in d.columns:
        returns = pd.to_numeric(d["net_return_pct"], errors="coerce")
        if returns.isna().any() or not np.isfinite(returns).all() or (returns < -100).any():
            return {**empty, "reason": "Transakcje zawierają nieprawidłowe zwroty netto."}
    d = d.sort_values("_date", kind="stable")
    if len(d) < 4:
        return {**empty, "reason": "Potrzeba co najmniej czterech poprawnych transakcji."}
    split_at = int(np.floor(len(d) * fraction))
    split_at = min(max(split_at, 2), len(d) - 2)
    cutoff = d.iloc[split_at]["_date"]
    first_raw = d.iloc[:split_at].copy()
    later_raw = d.iloc[split_at:].copy()
    # Purge earlier trades whose holding period overlaps the first OOS entry.
    if "exit_date" in first_raw and "entry_date" in later_raw:
        first_exit = pd.to_datetime(first_raw["exit_date"], errors="coerce", utc=True)
        later_entry = pd.to_datetime(later_raw["entry_date"], errors="coerce", utc=True)
        first_oos_entry = later_entry.min()
        if pd.notna(first_oos_entry):
            first_raw = first_raw[first_exit < first_oos_entry]
    first = first_raw.drop(columns=["_date"])
    later = later_raw.drop(columns=["_date"])
    if len(first) < 2 or len(later) < 2:
        return {**empty, "cutoff": cutoff,
                "reason": "Po usunięciu nakładających się transakcji zostało za mało danych w jednej z części."}
    return {"in_sample": first, "out_of_sample": later, "cutoff": cutoff,
            "reason": "Podział chronologiczny z purgingiem transakcji nachodzących na okres OOS."}


def validate_market_data(data: pd.DataFrame) -> dict:
    """Check common OHLCV integrity issues without silently repairing market data."""
    if not isinstance(data, pd.DataFrame) or data.empty:
        return {"valid": False, "rows": 0, "issues": ["Brak danych lub nieprawidłowy typ."], "invalid_ohlc_rows": 0}
    issues = []
    required = {"Open", "High", "Low", "Close"}
    missing = sorted(required - set(data.columns))
    if missing:
        issues.append("Brak kolumn OHLC: " + ", ".join(missing))
        return {"valid": False, "rows": len(data), "issues": issues, "invalid_ohlc_rows": 0}
    d = data.copy()
    if not d.columns.is_unique:
        return {"valid": False, "rows": len(d), "issues": ["Nazwy kolumn nie są unikalne."], "invalid_ohlc_rows": 0}
    prices = {col: pd.to_numeric(d[col], errors="coerce") for col in required}
    invalid_price = pd.Series(False, index=d.index)
    for col, values in prices.items():
        invalid_price |= values.isna() | ~np.isfinite(values) | (values <= 0)
    invalid_ohlc = (
        (prices["High"] < prices["Low"]) |
        (prices["High"] < prices["Open"]) |
        (prices["High"] < prices["Close"]) |
        (prices["Low"] > prices["Open"]) |
        (prices["Low"] > prices["Close"])
    )
    invalid_rows = int((invalid_price | invalid_ohlc).sum())
    if invalid_price.any():
        issues.append(f"Nieprawidłowe lub puste ceny w {int(invalid_price.sum())} wierszach.")
    if invalid_ohlc.any():
        issues.append(f"Niespójny zakres OHLC w {int(invalid_ohlc.sum())} wierszach.")
    if "Date" in d:
        dates = pd.to_datetime(d["Date"], errors="coerce", utc=True).dt.normalize()
        if dates.isna().any():
            issues.append(f"Nieprawidłowe daty w {int(dates.isna().sum())} wierszach.")
        if dates.duplicated().any():
            issues.append(f"Powielone daty: {int(dates.duplicated().sum())}.")
        if not dates.dropna().is_monotonic_increasing:
            issues.append("Daty nie są uporządkowane rosnąco.")
    if "Volume" in d:
        if pd.api.types.is_bool_dtype(d["Volume"]):
            issues.append("Wolumen nie może mieć typu logicznego.")
        volume = pd.to_numeric(d["Volume"], errors="coerce")
        bad_volume = volume.isna() | ~np.isfinite(volume) | (volume < 0)
        if bad_volume.any():
            issues.append(f"Ujemny wolumen lub nieprawidłowa albo niefinitywna wartość wolumenu w {int(bad_volume.sum())} wierszach.")
    return {"valid": len(issues) == 0, "rows": len(d), "issues": issues,
            "invalid_ohlc_rows": invalid_rows}


def benchmark_buy_hold_return(data: pd.DataFrame, start_date, end_date) -> dict:
    """Calculate adjusted-close buy-and-hold return over a requested date window."""
    empty = {"return_pct": None, "start_date": None, "end_date": None, "reason": "Brak danych benchmarku."}
    if data is None or data.empty or not {"Date", "Close"}.issubset(data.columns):
        return empty
    d = data[["Date", "Close"]].copy()
    d["Date"] = pd.to_datetime(d["Date"], errors="coerce", utc=True).dt.normalize()
    d["Close"] = pd.to_numeric(d["Close"], errors="coerce")
    d = d.dropna().drop_duplicates("Date", keep="last").sort_values("Date")
    d = d[np.isfinite(d["Close"]) & (d["Close"] > 0)]
    start = pd.to_datetime(start_date, errors="coerce", utc=True)
    end = pd.to_datetime(end_date, errors="coerce", utc=True)
    if pd.isna(start) or pd.isna(end) or end <= start or d.empty:
        return {**empty, "reason": "Nieprawidłowy zakres dat benchmarku."}
    window = d[(d["Date"] >= start) & (d["Date"] <= end)]
    if len(window) < 2:
        return {**empty, "reason": "Za mało notowań benchmarku w porównywanym okresie."}
    first, last = float(window.iloc[0]["Close"]), float(window.iloc[-1]["Close"])
    if first <= 0:
        return {**empty, "reason": "Nieprawidłowa cena początkowa benchmarku."}
    return {"return_pct": (last / first - 1) * 100,
            "start_date": window.iloc[0]["Date"], "end_date": window.iloc[-1]["Date"],
            "reason": "Zwrot buy-and-hold z cen Close skorygowanych przez źródło danych."}


def label_trades_by_market_regime(trades: pd.DataFrame, benchmark_data: pd.DataFrame,
                                   signal_date_col: str = "signal_date",
                                   sma_days: int = 200, momentum_days: int = 63,
                                   momentum_threshold_pct: float = 5.0) -> pd.DataFrame:
    """Label each trade using benchmark data available on its signal date only.

    Bull: close above full SMA and momentum >= +threshold.
    Bear: close below full SMA and momentum <= -threshold.
    Sideways: all other valid observations. Earlier trades without sufficient
    history are labeled 'Brak klasyfikacji'.
    """
    if trades is None or trades.empty or signal_date_col not in trades:
        return pd.DataFrame() if trades is None else trades.copy()
    if (benchmark_data is None or benchmark_data.empty
            or not {"Date", "Close"}.issubset(benchmark_data.columns)
            or isinstance(sma_days, bool) or isinstance(momentum_days, bool)
            or not isinstance(sma_days, (int, np.integer)) or not isinstance(momentum_days, (int, np.integer))
            or sma_days < 2 or momentum_days < 1):
        out = trades.copy()
        out["Reżim rynku"] = "Brak klasyfikacji"
        return out
    try:
        threshold = float(momentum_threshold_pct)
    except (TypeError, ValueError):
        threshold = 5.0
    if not np.isfinite(threshold) or threshold < 0 or threshold > 100:
        threshold = 5.0
    prices = benchmark_data[["Date", "Close"]].copy()
    prices["Date"] = pd.to_datetime(prices["Date"], errors="coerce", utc=True).dt.normalize()
    prices["Close"] = pd.to_numeric(prices["Close"], errors="coerce")
    prices = prices.dropna().drop_duplicates("Date", keep="last").sort_values("Date")
    prices = prices[np.isfinite(prices["Close"]) & (prices["Close"] > 0)].copy()
    prices["SMA"] = prices["Close"].rolling(sma_days, min_periods=sma_days).mean()
    prices["Momentum"] = (prices["Close"] / prices["Close"].shift(momentum_days) - 1) * 100
    prices["Reżim rynku"] = "Boczny"
    bull = (prices["Close"] > prices["SMA"]) & (prices["Momentum"] >= threshold)
    bear = (prices["Close"] < prices["SMA"]) & (prices["Momentum"] <= -threshold)
    prices.loc[bull, "Reżim rynku"] = "Hossa"
    prices.loc[bear, "Reżim rynku"] = "Bessa"
    prices.loc[prices["SMA"].isna() | prices["Momentum"].isna(), "Reżim rynku"] = "Brak klasyfikacji"
    left = trades.copy()
    left["_original_order"] = np.arange(len(left))
    left["_signal_date"] = pd.to_datetime(left[signal_date_col], errors="coerce", utc=True).dt.normalize()
    right = prices[["Date", "Reżim rynku"]].sort_values("Date")
    valid = left[left["_signal_date"].notna()].sort_values("_signal_date")
    if valid.empty:
        left["Reżim rynku"] = "Brak klasyfikacji"
    else:
        mapped = pd.merge_asof(valid, right, left_on="_signal_date", right_on="Date", direction="backward")
        regime_map = mapped.set_index("_original_order")["Reżim rynku"]
        left["Reżim rynku"] = left["_original_order"].map(regime_map).fillna("Brak klasyfikacji")
    return left.sort_values("_original_order").drop(columns=["_original_order", "_signal_date"], errors="ignore")


def simulate_buy_hold_benchmark(data: pd.DataFrame, start_date, end_date,
                                  starting_cash: float = 2200.0,
                                  allocation_pct: float = 20.0,
                                  round_trip_cost_pct: float = 0.20) -> dict:
    """Mark a fixed-allocation buy-and-hold benchmark to market over an exact date window."""
    empty = {"ending_equity": None, "return_pct": None, "max_drawdown_pct": None,
             "start_date": None, "end_date": None, "reason": "Brak danych benchmarku."}
    try:
        cash0, allocation, cost = float(starting_cash), float(allocation_pct), float(round_trip_cost_pct)
    except (TypeError, ValueError):
        return {**empty, "reason": "Nieprawidłowe parametry benchmarku."}
    if (not np.isfinite(cash0) or cash0 <= 0 or not np.isfinite(allocation)
            or not 0 < allocation <= 100 or not np.isfinite(cost) or cost < 0 or cost >= 100):
        return {**empty, "reason": "Kapitał, alokacja lub koszt benchmarku są nieprawidłowe."}
    if data is None or data.empty or not {"Date", "Close"}.issubset(data.columns):
        return empty
    d = data[["Date", "Close"]].copy()
    d["Date"] = pd.to_datetime(d["Date"], errors="coerce", utc=True).dt.normalize()
    d["Close"] = pd.to_numeric(d["Close"], errors="coerce")
    d = d.dropna().drop_duplicates("Date", keep="last").sort_values("Date")
    d = d[np.isfinite(d["Close"]) & (d["Close"] > 0)]
    start = pd.to_datetime(start_date, errors="coerce", utc=True)
    end = pd.to_datetime(end_date, errors="coerce", utc=True)
    if pd.isna(start) or pd.isna(end) or end < start:
        return {**empty, "reason": "Nieprawidłowy zakres dat benchmarku."}
    window = d[(d["Date"] >= start.normalize()) & (d["Date"] <= end.normalize())]
    if len(window) < 2:
        return {**empty, "reason": "Za mało notowań benchmarku w porównywanym okresie."}
    first, last = float(window.iloc[0]["Close"]), float(window.iloc[-1]["Close"])
    invested = cash0 * allocation / 100
    invested_after_cost = invested * (1 - cost / 100)
    units = invested_after_cost / first
    equity = cash0 - invested + units * window["Close"].astype(float)
    peak = equity.cummax()
    drawdown = (equity / peak - 1) * 100
    ending = float(equity.iloc[-1])
    return {"ending_equity": ending, "return_pct": (ending / cash0 - 1) * 100,
            "max_drawdown_pct": float(drawdown.min()),
            "start_date": window.iloc[0]["Date"], "end_date": window.iloc[-1]["Date"],
            "allocation_pct": allocation, "round_trip_cost_pct": cost,
            "reason": "Buy-and-hold z tą samą początkową alokacją i kosztem modelowym; reszta kapitału pozostaje w gotówce."}


def assess_backtest_robustness(trades: pd.DataFrame, min_trades: int = 30,
                              min_tickers: int = 5,
                              max_ticker_trade_share_pct: float = 40.0,
                              max_ticker_profit_share_pct: float = 60.0) -> dict:
    """Diagnose sample size, dispersion, ticker breadth and chronological decay."""
    empty = {
        "trade_count": 0, "ticker_count": 0, "top_ticker": None,
        "top_ticker_trade_share_pct": None, "top_ticker_profit_share_pct": None,
        "first_half_mean_pct": None, "second_half_mean_pct": None, "mean_change_pp": None,
        "return_std_pct": None, "return_q25_pct": None, "return_median_pct": None,
        "return_q75_pct": None, "positive_ticker_share_pct": None, "positive_ticker_count": 0,
        "sample_ok": False, "breadth_ok": False, "concentration_ok": False,
        "degradation_warning": False, "warnings": ["Brak transakcji do oceny odporności."],
        "by_ticker": pd.DataFrame(),
    }
    required = {"Ticker", "net_return_pct"}
    if trades is None or trades.empty or not required.issubset(trades.columns):
        return empty
    try:
        minimum_trades = int(min_trades)
        minimum_tickers = int(min_tickers)
        trade_limit = float(max_ticker_trade_share_pct)
        profit_limit = float(max_ticker_profit_share_pct)
        if (isinstance(min_trades, bool) or float(min_trades) != minimum_trades
                or isinstance(min_tickers, bool) or float(min_tickers) != minimum_tickers
                or minimum_trades < 1 or minimum_tickers < 1
                or not np.isfinite(trade_limit) or not 0 <= trade_limit <= 100
                or not np.isfinite(profit_limit) or not 0 <= profit_limit <= 100):
            raise ValueError
    except (TypeError, ValueError, OverflowError):
        return {**empty, "warnings": ["Nieprawidłowe progi oceny odporności strategii."]}
    d = trades.copy()
    d["net_return_pct"] = pd.to_numeric(d["net_return_pct"], errors="coerce")
    d = d.dropna(subset=["Ticker", "net_return_pct"])
    if d.empty or (d["net_return_pct"] < -100).any() or not np.isfinite(d["net_return_pct"]).all():
        return {**empty, "warnings": ["Brak poprawnych zwrotów transakcji."]}
    d["Ticker"] = d["Ticker"].astype(str).str.strip().str.upper()
    d = d[d["Ticker"] != ""]
    if d.empty:
        return {**empty, "warnings": ["Brak poprawnych tickerów do oceny."]}
    by_ticker = d.groupby("Ticker").agg(
        Transakcje=("net_return_pct", "size"),
        Sredni_zwrot=("net_return_pct", "mean"),
        Mediana=("net_return_pct", "median"),
        Suma_zyskow=("net_return_pct", lambda x: float(x[x > 0].sum())),
    ).reset_index()
    count, ticker_count = int(len(d)), int(d["Ticker"].nunique())
    top = by_ticker.sort_values(["Transakcje", "Ticker"], ascending=[False, True]).iloc[0]
    trade_share = float(top["Transakcje"] / count * 100)
    total_gains = float(d.loc[d["net_return_pct"] > 0, "net_return_pct"].sum())
    top_gain = float(by_ticker["Suma_zyskow"].max())
    profit_share = top_gain / total_gains * 100 if total_gains > 0 else 0.0
    values = d["net_return_pct"]
    positive_tickers = int((by_ticker["Sredni_zwrot"] > 0).sum())
    positive_share = positive_tickers / ticker_count * 100
    date_col = next((name for name in ("exit_date", "signal_date", "Date") if name in d.columns), None)
    first_mean = second_mean = change = None
    if date_col:
        d["_date"] = pd.to_datetime(d[date_col], errors="coerce", utc=True)
        dated = d.dropna(subset=["_date"]).sort_values("_date")
        midpoint = len(dated) // 2
        if midpoint >= 1 and len(dated) - midpoint >= 1:
            first_mean = float(dated.iloc[:midpoint]["net_return_pct"].mean())
            second_mean = float(dated.iloc[midpoint:]["net_return_pct"].mean())
            change = second_mean - first_mean
    sample_ok, breadth_ok = count >= minimum_trades, ticker_count >= minimum_tickers
    concentration_ok = (trade_share <= trade_limit and profit_share <= profit_limit)
    degradation = change is not None and change < -1.0
    warnings = []
    if not sample_ok:
        warnings.append(f"Mała próba: {count}/{min_trades} transakcji.")
    if not breadth_ok:
        warnings.append(f"Wąska dywersyfikacja: {ticker_count}/{min_tickers} tickerów.")
    if not concentration_ok:
        warnings.append(f"Koncentracja: największy ticker odpowiada za {trade_share:.1f}% transakcji i {profit_share:.1f}% sumy zysków.")
    if degradation:
        warnings.append(f"Pogorszenie w drugiej połowie chronologicznej próby: średni zwrot zmienił się o {change:+.2f} p.p.")
    if positive_share < 50:
        warnings.append(f"Dodatni średni wynik ma tylko {positive_tickers}/{ticker_count} tickerów.")
    if not warnings:
        warnings.append("Nie wykryto przekroczenia ustawionych progów diagnostycznych.")
    return {
        "trade_count": count, "ticker_count": ticker_count, "top_ticker": str(top["Ticker"]),
        "top_ticker_trade_share_pct": trade_share, "top_ticker_profit_share_pct": profit_share,
        "first_half_mean_pct": first_mean, "second_half_mean_pct": second_mean, "mean_change_pp": change,
        "return_std_pct": float(values.std(ddof=1)) if count > 1 else 0.0,
        "return_q25_pct": float(values.quantile(0.25)), "return_median_pct": float(values.median()),
        "return_q75_pct": float(values.quantile(0.75)),
        "positive_ticker_share_pct": positive_share, "positive_ticker_count": positive_tickers,
        "sample_ok": sample_ok, "breadth_ok": breadth_ok, "concentration_ok": concentration_ok,
        "degradation_warning": degradation, "warnings": warnings,
        "by_ticker": by_ticker.rename(columns={
            "Sredni_zwrot": "Średni zwrot netto (%)", "Mediana": "Mediana netto (%)",
            "Suma_zyskow": "Suma dodatnich zwrotów (%)",
        }),
    }




def summarize_forecast_performance(forecasts, min_samples: int = 10) -> pd.DataFrame:
    """Summarize matured ML forecast quality by market; small samples stay explicitly provisional."""
    columns = ["Rynek", "Ocenione", "Trafność (%)", "Średni zwrot (%)",
               "Brier", "Średnie P(wzrost)", "Próba"]
    try:
        minimum = int(min_samples)
        if isinstance(min_samples, bool) or float(min_samples) != minimum or minimum < 1:
            return pd.DataFrame(columns=columns)
    except (TypeError, ValueError, OverflowError):
        return pd.DataFrame(columns=columns)
    rows = []
    for item in forecasts if isinstance(forecasts, list) else []:
        if not isinstance(item, dict) or item.get("source") != "ML Agent":
            continue
        if item.get("status") not in ("Trafna", "Nietrafna"):
            continue
        market = str(item.get("market") or "Nieznany").strip()
        if not market:
            market = "Nieznany"
        try:
            probability = float(item.get("probability_up"))
            target = int(item.get("ml_target"))
            result_pct = float(item.get("result_pct"))
        except (TypeError, ValueError, OverflowError):
            continue
        if (not np.isfinite(probability) or not 0 <= probability <= 1
                or target not in (0, 1) or not np.isfinite(result_pct)):
            continue
        rows.append({"Rynek": market, "Trafna": item["status"] == "Trafna",
                     "Zwrot": result_pct, "Brier": (probability - target) ** 2,
                     "P": probability})
    if not rows:
        return pd.DataFrame(columns=columns)
    d = pd.DataFrame(rows)
    out = d.groupby("Rynek", sort=True).agg(
        Ocenione=("Trafna", "size"),
        **{"Trafność (%)": ("Trafna", lambda values: float(values.mean() * 100)),
           "Średni zwrot (%)": ("Zwrot", "mean"),
           "Brier": ("Brier", "mean"),
           "Średnie P(wzrost)": ("P", "mean")}
    ).reset_index()
    out["Próba"] = np.where(out["Ocenione"] >= minimum, "Wstępnie użyteczna", "Za mała")
    return out[columns].sort_values(["Ocenione", "Rynek"], ascending=[False, True]).reset_index(drop=True)


def assess_strategy_deterioration(forecasts, min_recent: int = 10,
                                  min_prior: int = 20,
                                  brier_worsening: float = 0.05,
                                  accuracy_drop_pp: float = 10.0) -> pd.DataFrame:
    """Compare recent matured ML outcomes with the preceding window per market.

    This is an early-warning diagnostic only; it never changes or blocks signals.
    """
    columns = ["Rynek", "Starsze n", "Nowsze n", "Trafność starsze (%)",
               "Trafność nowsze (%)", "Brier starsze", "Brier nowsze",
               "Zmiana Brier", "Alarm pogorszenia"]
    try:
        recent_n, prior_n = int(min_recent), int(min_prior)
        brier_limit, accuracy_limit = float(brier_worsening), float(accuracy_drop_pp)
        if (isinstance(min_recent, bool) or isinstance(min_prior, bool)
                or float(min_recent) != recent_n or float(min_prior) != prior_n
                or recent_n < 2 or prior_n < 2
                or not np.isfinite(brier_limit) or brier_limit <= 0
                or not np.isfinite(accuracy_limit) or accuracy_limit <= 0):
            return pd.DataFrame(columns=columns)
    except (TypeError, ValueError, OverflowError):
        return pd.DataFrame(columns=columns)

    grouped = {}
    for index, item in enumerate(forecasts if isinstance(forecasts, list) else []):
        if not isinstance(item, dict) or item.get("source") != "ML Agent":
            continue
        if item.get("status") not in ("Trafna", "Nietrafna"):
            continue
        try:
            probability = float(item.get("probability_up"))
            target = int(item.get("ml_target"))
        except (TypeError, ValueError, OverflowError):
            continue
        if not np.isfinite(probability) or not 0 <= probability <= 1 or target not in (0, 1):
            continue
        market = str(item.get("market") or "Nieznany").strip() or "Nieznany"
        stamp = item.get("created_at", item.get("created", item.get("date", item.get("signal_date"))))
        parsed = pd.to_datetime(stamp, errors="coerce", utc=True)
        order = parsed.value if not pd.isna(parsed) else index
        grouped.setdefault(market, []).append(
            (order, index, int(item.get("status") == "Trafna"), (probability-target)**2)
        )

    rows = []
    for market, observations in grouped.items():
        observations.sort(key=lambda row: (row[0], row[1]))
        if len(observations) < recent_n + prior_n:
            rows.append({"Rynek": market, "Starsze n": max(0, len(observations)-recent_n),
                         "Nowsze n": min(len(observations), recent_n),
                         "Trafność starsze (%)": np.nan, "Trafność nowsze (%)": np.nan,
                         "Brier starsze": np.nan, "Brier nowsze": np.nan,
                         "Zmiana Brier": np.nan, "Alarm pogorszenia": "ZA MAŁO DANYCH"})
            continue
        prior = observations[-(recent_n+prior_n):-recent_n]
        recent = observations[-recent_n:]
        prior_accuracy = float(np.mean([x[2] for x in prior]) * 100)
        recent_accuracy = float(np.mean([x[2] for x in recent]) * 100)
        prior_brier = float(np.mean([x[3] for x in prior]))
        recent_brier = float(np.mean([x[3] for x in recent]))
        delta = recent_brier - prior_brier
        alarm = ("ALARM" if delta >= brier_limit
                 and prior_accuracy - recent_accuracy >= accuracy_limit else "BRAK ALARMU")
        rows.append({"Rynek": market, "Starsze n": len(prior), "Nowsze n": len(recent),
                     "Trafność starsze (%)": prior_accuracy,
                     "Trafność nowsze (%)": recent_accuracy,
                     "Brier starsze": prior_brier, "Brier nowsze": recent_brier,
                     "Zmiana Brier": delta, "Alarm pogorszenia": alarm})
    return pd.DataFrame(rows, columns=columns).sort_values("Rynek").reset_index(drop=True)

def equal_weight_strategy_return(trades: pd.DataFrame) -> dict:
    """Compound each ticker's sequential net trades, then equal-weight ticker returns."""
    empty = {"return_pct": None, "tickers": 0, "reason": "Brak transakcji strategii."}
    if not isinstance(trades, pd.DataFrame) or trades.empty or not {"Ticker", "net_return_pct"}.issubset(trades.columns):
        return empty
    d = trades[["Ticker", "net_return_pct"]].copy()
    d["Ticker"] = d["Ticker"].where(d["Ticker"].notna(), "").astype(str).str.strip().str.upper()
    d["net_return_pct"] = pd.to_numeric(d["net_return_pct"], errors="coerce")
    d = d.dropna(subset=["net_return_pct"])
    d = d[(d["Ticker"] != "") & np.isfinite(d["net_return_pct"])]
    if d.empty or (d["net_return_pct"] < -100).any():
        return {**empty, "reason": "Nieprawidłowe zwroty transakcji."}
    if "exit_date" in trades.columns:
        d["exit_date"] = pd.to_datetime(trades.loc[d.index, "exit_date"], errors="coerce", utc=True)
        if d["exit_date"].isna().any():
            return {**empty, "reason": "Brak poprawnych dat wyjścia — nie można ustalić kolejności transakcji."}
        d = d.sort_values(["Ticker", "exit_date"], kind="stable")
    ticker_returns = (d.groupby("Ticker")["net_return_pct"]
                      .apply(lambda values: float(((1 + values / 100).prod() - 1) * 100)))
    if ticker_returns.empty:
        return empty
    return {"return_pct": float(ticker_returns.mean()), "tickers": int(len(ticker_returns)),
            "reason": "Średnia równo ważona skumulowanych zwrotów tickerów; transakcje każdego tickera są sekwencyjne."}



def analyze_market_regime_performance(trades: pd.DataFrame, benchmark_history: pd.DataFrame,
                                     sma_window: int = 50, return_window: int = 20) -> dict:
    """Attribute OOS trade returns to bull/bear/sideways regimes known on signal date.

    Regime inputs use only benchmark observations dated on or before each signal,
    avoiding look-ahead. This is diagnostic and never changes trading eligibility.
    """
    empty = {"status": "insufficient_data", "regimes": {}, "assigned_trades": pd.DataFrame(),
             "paper_trading_eligible": False, "reason": "Za mało danych do analizy faz rynku."}
    required_trades = {"signal_date", "net_return_pct"}
    required_benchmark = {"Date", "Close"}
    if (not isinstance(trades, pd.DataFrame) or trades.empty
            or not required_trades.issubset(trades.columns)
            or not isinstance(benchmark_history, pd.DataFrame) or benchmark_history.empty
            or not required_benchmark.issubset(benchmark_history.columns)):
        return empty
    try:
        sma_n, return_n = int(sma_window), int(return_window)
        if (isinstance(sma_window, bool) or float(sma_window) != sma_n or sma_n < 2
                or isinstance(return_window, bool) or float(return_window) != return_n or return_n < 2):
            raise ValueError
    except (TypeError, ValueError, OverflowError):
        return {**empty, "reason": "Nieprawidłowe okna klasyfikacji reżimu."}
    benchmark = benchmark_history[["Date", "Close"]].copy()
    benchmark["Date"] = pd.to_datetime(benchmark["Date"], errors="coerce", utc=True)
    benchmark["Close"] = pd.to_numeric(benchmark["Close"], errors="coerce")
    benchmark = benchmark.dropna().sort_values("Date").drop_duplicates("Date", keep="last").reset_index(drop=True)
    if len(benchmark) < max(sma_n, return_n + 1) or (benchmark["Close"] <= 0).any():
        return empty
    benchmark["sma"] = benchmark["Close"].rolling(sma_n, min_periods=sma_n).mean()
    benchmark["momentum"] = benchmark["Close"] / benchmark["Close"].shift(return_n) - 1
    benchmark["regime"] = pd.Series(pd.NA, index=benchmark.index, dtype="object")
    ready = benchmark["sma"].notna() & benchmark["momentum"].notna()
    benchmark.loc[ready, "regime"] = "SIDEWAYS"
    benchmark.loc[ready & (benchmark["Close"] > benchmark["sma"]) & (benchmark["momentum"] > 0.02), "regime"] = "BULL"
    benchmark.loc[ready & (benchmark["Close"] < benchmark["sma"]) & (benchmark["momentum"] < -0.02), "regime"] = "BEAR"
    d = trades.copy()
    d["signal_date"] = pd.to_datetime(d["signal_date"], errors="coerce", utc=True)
    d["net_return_pct"] = pd.to_numeric(d["net_return_pct"], errors="coerce")
    d = d.dropna(subset=["signal_date", "net_return_pct"]).copy()
    d = d[np.isfinite(d["net_return_pct"]) & (d["net_return_pct"] >= -100)]
    if d.empty:
        return empty
    regime_dates = benchmark["Date"].astype("int64").to_numpy()
    trade_dates = d["signal_date"].astype("int64").to_numpy()
    positions = np.searchsorted(regime_dates, trade_dates, side="right") - 1
    valid = positions >= 0
    d = d.loc[valid].copy()
    positions = positions[valid]
    if d.empty:
        return empty
    known_regime = benchmark.iloc[positions]["regime"].notna().to_numpy()
    d = d.loc[known_regime].copy()
    positions = positions[known_regime]
    if d.empty:
        return {**empty, "reason": "Daty sygnałów poprzedzają dostępny okres klasyfikacji benchmarku."}
    d["market_regime"] = benchmark.iloc[positions]["regime"].to_numpy()
    summaries = {}
    for regime, group in d.groupby("market_regime"):
        returns = group["net_return_pct"].astype(float)
        gains = float(returns[returns > 0].sum())
        losses = float(-returns[returns < 0].sum())
        summaries[str(regime)] = {
            "trades": int(len(group)),
            "win_rate_pct": float((returns > 0).mean() * 100),
            "mean_net_return_pct": float(returns.mean()),
            "median_net_return_pct": float(returns.median()),
            "profit_factor": gains / losses if losses > 0 else (float("inf") if gains > 0 else None),
        }
    return {"status": "ok", "regimes": summaries, "assigned_trades": d,
            "paper_trading_eligible": False,
            "reason": "Reżim wyznaczony wyłącznie z danych benchmarku dostępnych w dniu sygnału."}


def _backtest_rule_on_oos_dates(history: pd.DataFrame, oos_dates: set,
                                rule: str, horizon: int, cost: float) -> list[dict]:
    """Evaluate a predeclared technical rule only on ML's held-out signal dates.

    Signals use information available at that session close. Execution is next
    session Open and exit is horizon sessions later at Close. Positions do not
    overlap. The helper is diagnostic only and never feeds paper trading.
    """
    required = {"Date", "Open", "High", "Low", "Close"}
    if not isinstance(history, pd.DataFrame) or history.empty or not required.issubset(history.columns):
        return []
    frame = history.reset_index(drop=True).copy()
    if not validate_market_data(frame).get("valid", False):
        return []
    dates = pd.to_datetime(frame["Date"], errors="coerce", utc=True)
    if dates.isna().any() or dates.duplicated().any() or not dates.is_monotonic_increasing:
        return []
    close = pd.to_numeric(frame["Close"], errors="coerce")
    high = pd.to_numeric(frame["High"], errors="coerce")
    open_price = pd.to_numeric(frame["Open"], errors="coerce")
    if rule == "breakout":
        if "Volume" not in frame.columns:
            return []
        volume = pd.to_numeric(frame["Volume"], errors="coerce")
        resistance = high.shift(1).rolling(20, min_periods=20).max()
        average_volume = volume.shift(1).rolling(20, min_periods=15).mean()
        signal = (close > resistance * 1.005) & (volume >= average_volume * 1.5)
        rule_name = "breakout_close_0.5pct_above_prior_20d_high_volume_1.5x"
    elif rule == "mean_reversion":
        delta = close.diff()
        gain = delta.clip(lower=0).rolling(14, min_periods=14).mean()
        loss = -delta.clip(upper=0).rolling(14, min_periods=14).mean()
        rs = gain / loss.replace(0, np.nan)
        rsi = 100 - 100 / (1 + rs)
        rsi = rsi.mask((loss == 0) & (gain > 0), 100)
        rsi = rsi.mask((gain == 0) & (loss > 0), 0)
        rsi = rsi.mask((gain == 0) & (loss == 0), 50)
        sma20 = close.rolling(20, min_periods=20).mean()
        signal = (rsi <= 30) & (close < sma20)
        rule_name = "mean_reversion_RSI14_le_30_and_close_below_SMA20"
    else:
        return []
    date_positions = {stamp.normalize(): idx for idx, stamp in enumerate(dates)}
    candidates = sorted(
        ((date_positions[stamp], stamp) for stamp in oos_dates if stamp in date_positions),
        key=lambda item: item[0],
    )
    trades, last_exit = [], -1
    for signal_position, signal_stamp in candidates:
        if not bool(signal.iloc[signal_position]) or signal_position + horizon >= len(frame):
            continue
        entry_position = signal_position + 1
        exit_position = signal_position + horizon
        if entry_position <= last_exit:
            continue
        entry = float(open_price.iloc[entry_position])
        exit_price = float(close.iloc[exit_position])
        if not np.isfinite(entry) or not np.isfinite(exit_price) or entry <= 0 or exit_price <= 0:
            continue
        gross = (exit_price / entry - 1) * 100
        trades.append({
            "signal_date": dates.iloc[signal_position],
            "entry_date": dates.iloc[entry_position],
            "exit_date": dates.iloc[exit_position],
            "entry_price": entry, "exit_price": exit_price,
            "gross_return_pct": gross, "net_return_pct": gross - cost,
            "rule": rule_name,
        })
        last_exit = exit_position
    return trades


def compare_oos_strategy_benchmarks(data_by_ticker: dict, predictions_by_ticker: dict,
                                   horizon: int = FORWARD_SESSIONS,
                                   entry_threshold: float = 0.62,
                                   round_trip_cost_pct: float = 0.20) -> dict:
    """Compare ML, momentum, breakout, mean reversion and buy-and-hold over identical OOS windows.

    Predictions must be chronological out-of-sample predictions produced without
    fitting on their own labels. Momentum entries are restricted to the exact
    signal dates available to ML; buy-and-hold spans the same OOS signal window.
    All strategies use next-session execution and the same round-trip cost.
    This is diagnostic only and never changes paper-trading eligibility.
    """
    empty = {
        "status": "invalid_input", "strategies": {}, "horizon": None,
        "round_trip_cost_pct": None, "oos_signal_count": 0,
        "reason": "Nieprawidłowe dane lub prognozy OOS.",
        "paper_trading_eligible": False,
    }
    try:
        holding = int(horizon)
        threshold, cost = float(entry_threshold), float(round_trip_cost_pct)
        if (isinstance(horizon, bool) or float(horizon) != holding or holding < 1
                or isinstance(entry_threshold, bool) or not np.isfinite(threshold)
                or not 0.5 < threshold <= 1
                or isinstance(round_trip_cost_pct, bool) or not np.isfinite(cost)
                or not 0 <= cost < 100):
            raise ValueError
    except (TypeError, ValueError, OverflowError):
        return {**empty, "reason": "Nieprawidłowy horyzont, próg wejścia lub koszt transakcyjny."}
    if not isinstance(data_by_ticker, dict) or not isinstance(predictions_by_ticker, dict):
        return empty

    strategy_trades = {"ml": [], "momentum": [], "breakout": [], "mean_reversion": [], "buy_and_hold": []}
    signal_count, window_dates = 0, []
    for ticker, predictions in predictions_by_ticker.items():
        symbol = str(ticker).strip().upper()
        history = data_by_ticker.get(ticker)
        if (not symbol or not isinstance(history, pd.DataFrame) or history.empty
                or not {"Date", "Open", "Close"}.issubset(history.columns)):
            continue
        if not isinstance(predictions, (list, pd.DataFrame)):
            continue
        rows = predictions.to_dict("records") if isinstance(predictions, pd.DataFrame) else predictions
        valid_rows = []
        for item in rows:
            if not isinstance(item, dict):
                continue
            stamp = pd.to_datetime(item.get("signal_date"), errors="coerce", utc=True)
            probability = item.get("probability_up")
            if isinstance(probability, bool):
                continue
            try:
                probability = float(probability)
            except (TypeError, ValueError, OverflowError):
                continue
            if pd.isna(stamp) or not np.isfinite(probability) or not 0 <= probability <= 1:
                continue
            valid_rows.append({"signal_date": stamp, "probability_up": probability})
        if not valid_rows:
            continue
        valid_rows.sort(key=lambda row: row["signal_date"])
        dates = pd.to_datetime(history.reset_index(drop=True)["Date"], errors="coerce", utc=True)
        if dates.isna().any() or dates.duplicated().any() or not dates.is_monotonic_increasing:
            continue
        date_positions = {stamp.normalize(): idx for idx, stamp in enumerate(dates)}
        valid_rows = [row for row in valid_rows if row["signal_date"].normalize() in date_positions]
        if not valid_rows:
            continue
        oos_dates = {row["signal_date"].normalize() for row in valid_rows}
        signal_count += len(oos_dates)
        window_dates.extend(oos_dates)

        ml = backtest_oos_probabilities(
            history, valid_rows, horizon=holding, entry_threshold=threshold,
            round_trip_cost_pct=cost,
        )
        if not ml.empty:
            ml = ml.copy()
            ml["Ticker"] = symbol
            strategy_trades["ml"].extend(ml.to_dict("records"))

        momentum = backtest_long_signals(
            history, horizon=holding, round_trip_cost_pct=cost
        )
        if not momentum.empty:
            momentum = momentum.copy()
            momentum_dates = pd.to_datetime(momentum["signal_date"], errors="coerce", utc=True).dt.normalize()
            momentum = momentum[momentum_dates.isin(oos_dates)].copy()
            if not momentum.empty:
                momentum["Ticker"] = symbol
                strategy_trades["momentum"].extend(momentum.to_dict("records"))

        for rule_name in ("breakout", "mean_reversion"):
            rule_trades = _backtest_rule_on_oos_dates(
                history, oos_dates, rule_name, holding, cost,
            )
            for trade in rule_trades:
                trade["Ticker"] = symbol
            strategy_trades[rule_name].extend(rule_trades)

        # One passive position per ticker, from the first OOS signal to the
        # final OOS signal's horizon. Both endpoints are based only on OOS dates.
        ordered_positions = sorted(
            date_positions[stamp] for stamp in oos_dates if stamp in date_positions
        )
        if not ordered_positions:
            continue
        entry_position = ordered_positions[0] + 1
        exit_position = ordered_positions[-1] + holding
        frame = history.reset_index(drop=True)
        if entry_position >= len(frame) or exit_position >= len(frame):
            continue
        opens = pd.to_numeric(frame["Open"], errors="coerce")
        closes = pd.to_numeric(frame["Close"], errors="coerce")
        entry_price, exit_price = float(opens.iloc[entry_position]), float(closes.iloc[exit_position])
        if (not np.isfinite(entry_price) or not np.isfinite(exit_price)
                or entry_price <= 0 or exit_price <= 0):
            continue
        gross = (exit_price / entry_price - 1) * 100
        strategy_trades["buy_and_hold"].append({
            "Ticker": symbol,
            "signal_date": dates.iloc[ordered_positions[0]],
            "entry_date": dates.iloc[entry_position],
            "exit_date": dates.iloc[exit_position],
            "gross_return_pct": gross,
            "net_return_pct": gross - cost,
        })

    def summarize(trades):
        if not trades:
            return {
                "trades": 0, "tickers": 0, "win_rate_pct": None,
                "mean_net_return_pct": None, "median_net_return_pct": None,
                "profit_factor": None, "equal_weight_compounded_return_pct": None,
            }
        frame = pd.DataFrame(trades)
        returns = pd.to_numeric(frame["net_return_pct"], errors="coerce")
        returns = returns[np.isfinite(returns)]
        if returns.empty:
            return {
                "trades": 0, "tickers": 0, "win_rate_pct": None,
                "mean_net_return_pct": None, "median_net_return_pct": None,
                "profit_factor": None, "equal_weight_compounded_return_pct": None,
            }
        wins, losses = returns[returns > 0], -returns[returns < 0]
        profit_factor = float(wins.sum() / losses.sum()) if losses.sum() > 0 else None
        ticker_returns = []
        for _ticker, group in frame.assign(_net=returns).dropna(subset=["_net"]).groupby("Ticker"):
            ordered = group
            if "exit_date" in group:
                ordered = group.sort_values("exit_date", kind="stable")
            values = pd.to_numeric(ordered["_net"], errors="coerce")
            if (values < -100).any():
                continue
            ticker_returns.append(float(((1 + values / 100).prod() - 1) * 100))
        equal_weight = float(np.mean(ticker_returns)) if ticker_returns else None
        return {
            "trades": int(len(returns)), "tickers": int(frame["Ticker"].nunique()),
            "win_rate_pct": float((returns > 0).mean() * 100),
            "mean_net_return_pct": float(returns.mean()),
            "median_net_return_pct": float(returns.median()),
            "profit_factor": profit_factor,
            "equal_weight_compounded_return_pct": equal_weight,
        }

    summaries = {name: summarize(trades) for name, trades in strategy_trades.items()}
    return {
        "status": "ok" if signal_count else "insufficient_oos_predictions",
        "strategies": summaries,
        "trades": strategy_trades,
        "horizon": holding,
        "entry_threshold": threshold,
        "round_trip_cost_pct": cost,
        "oos_signal_count": signal_count,
        "oos_window_start": min(window_dates).isoformat() if window_dates else None,
        "oos_window_end": max(window_dates).isoformat() if window_dates else None,
        "momentum_rule": "Close > SMA20 > SMA50 and RSI14 in [50, 70], evaluated at signal close",
        "execution": "Sygnał po zamknięciu; wejście na następnym Open; wyjście na Close po horyzoncie",
        "reason": "Porównanie diagnostyczne na wspólnych datach OOS; koszty round-trip odjęte od każdej transakcji.",
        "paper_trading_eligible": False,
    }
