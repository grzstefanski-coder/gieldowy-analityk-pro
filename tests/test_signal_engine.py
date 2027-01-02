"""Tests for the purged expanding-window ML signal engine."""
import unittest
import numpy as np
import pandas as pd

from signal_engine import build_features, train_and_signal, calibrate_probability, passes_signal_quality_gate


def sample_prices(rows=620, seed=7):
    rng = np.random.default_rng(seed)
    returns = rng.normal(0.0007, 0.015, rows)
    close = 100 * np.cumprod(1 + returns)
    return pd.DataFrame({
        "Close": close,
        "Open": close.copy(),
        "High": close * (1 + rng.uniform(0.002, 0.02, rows)),
        "Low": close * (1 - rng.uniform(0.002, 0.02, rows)),
        "Volume": rng.integers(100000, 500000, rows),
    })


class LogisticRegressionCompatibilityTests(unittest.TestCase):
    def test_regularization_factory_uses_supported_api_with_equivalent_strength(self):
        import inspect
        from signal_engine import _logistic_regression
        model = _logistic_regression(0.5, solver="lbfgs", random_state=42)
        params = model.get_params()
        if "alpha" in inspect.signature(type(model)).parameters:
            self.assertAlmostEqual(params["alpha"], 2.0)
        else:
            self.assertAlmostEqual(params["C"], 0.5)

    def test_regularization_factory_rejects_invalid_values(self):
        from signal_engine import _logistic_regression
        for value in (0, -1, float("nan"), float("inf"), "bad"):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    _logistic_regression(value)


class SignalEngineTests(unittest.TestCase):
    def test_flat_price_series_has_neutral_rsi(self):
        data = pd.DataFrame({"Close": np.full(120, 100.0)})
        features = build_features(data)
        self.assertAlmostEqual(float(features["rsi14"].iloc[-1]), 50.0)

    def test_features_are_point_in_time_and_expected_columns_exist(self):
        features = build_features(sample_prices())
        self.assertIn("rsi14", features.columns)
        self.assertIn("return20", features.columns)
        self.assertTrue(features.iloc[-1].notna().any())

    def test_train_rejects_non_integer_or_non_positive_horizon(self):
        for horizon in (0, -1, 2.5, True, "bad"):
            result = train_and_signal(sample_prices(), horizon=horizon)
            self.assertEqual(result["signal"], "BRAK DANYCH")
            self.assertIn("Horyzont", result["reason"])

    def test_train_rejects_non_finite_or_non_positive_close(self):
        data = sample_prices()
        data.loc[10, "Close"] = np.inf
        self.assertIn("dodatnie i skończone", train_and_signal(data)["reason"])
        data.loc[10, "Close"] = 0
        self.assertIn("dodatnie i skończone", train_and_signal(data)["reason"])

    def test_train_rejects_duplicate_or_unordered_dates(self):
        data = sample_prices()
        data["Date"] = pd.date_range("2025-01-01", periods=len(data), freq="D")
        data.loc[20, "Date"] = data.loc[19, "Date"]
        self.assertIn("unikalne i rosnące", train_and_signal(data)["reason"])
        data.loc[20, "Date"] = data.loc[19, "Date"] - pd.Timedelta(days=1)
        self.assertIn("unikalne i rosnące", train_and_signal(data)["reason"])

    def test_insufficient_data_does_not_make_up_a_signal(self):
        result = train_and_signal(sample_prices(100))
        self.assertEqual(result["signal"], "BRAK DANYCH")
        self.assertIsNone(result["probability_up"])

    def test_trained_model_returns_bounded_probability_and_purged_oos_metrics(self):
        result = train_and_signal(sample_prices())
        self.assertIn(result["signal"], {"KUP", "TRZYMAJ / CZEKAJ", "SPRZEDAJ / UNIKAJ", "OMIŃ / NISKA JAKOŚĆ"})
        self.assertIsInstance(result["quality_gate_passed"], bool)
        if not result["quality_gate_passed"]:
            self.assertEqual(result["signal"], "OMIŃ / NISKA JAKOŚĆ")
        self.assertGreaterEqual(result["probability_up"], 0.0)
        self.assertLessEqual(result["probability_up"], 1.0)
        self.assertGreater(result["training_rows"], 0)
        self.assertGreater(result["validation_rows"], 0)
        self.assertEqual(result["validation_folds"], 3)
        self.assertEqual(result["validation_method"], "3-fold expanding window; purged gap = forecast horizon")
        self.assertIsInstance(result.get("oos_predictions"), list)
        self.assertGreater(len(result["oos_predictions"]), 0)
        self.assertTrue(all(0 <= row["probability_up"] <= 1 for row in result["oos_predictions"]))
        self.assertTrue(all("signal_date" in row and row["target"] in (0, 1)
                            for row in result["oos_predictions"]))
        for metric in ("validation_accuracy", "validation_balanced_accuracy",
                       "validation_precision", "validation_brier", "baseline_accuracy",
                       "baseline_balanced_accuracy", "baseline_brier"):
            self.assertGreaterEqual(result[metric], 0.0)
            self.assertLessEqual(result[metric], 1.0)

    def test_signal_quality_gate_requires_both_metrics(self):
        self.assertTrue(passes_signal_quality_gate(0.55, 0.20))
        self.assertFalse(passes_signal_quality_gate(0.51, 0.20))
        self.assertFalse(passes_signal_quality_gate(0.60, 0.25))
        self.assertFalse(passes_signal_quality_gate(float("nan"), 0.20))

    def test_signal_quality_gate_requires_brier_to_beat_naive_baseline(self):
        self.assertTrue(passes_signal_quality_gate(0.55, 0.18, 0.20))
        self.assertFalse(passes_signal_quality_gate(0.60, 0.21, 0.20))
        self.assertFalse(passes_signal_quality_gate(0.60, 0.20, 0.20))

    def test_calibration_rejects_non_finite_or_out_of_range_input(self):
        for value in (float("nan"), float("inf"), -0.1, 1.1, None):
            result = calibrate_probability(value, [])
            self.assertFalse(result["applied"])
            self.assertIsNone(result["probability"])

    def test_calibration_rejects_invalid_minimum_sample_setting(self):
        for minimum in (0, 10, 20.5, "invalid", True):
            result = calibrate_probability(0.7, [], min_samples=minimum)
            self.assertFalse(result["applied"])
            self.assertIsNone(result["probability"])

    def test_calibration_ignores_malformed_forecast_records(self):
        forecasts = [
            {"source": "ML Agent", "status": "Trafna", "ml_target": 1,
             "raw_probability": float("nan"), "created": "2026-01-01"},
            {"source": "ML Agent", "status": "Trafna", "ml_target": 1,
             "raw_probability": 0.8, "created": "not-a-date"},
            {"source": "ML Agent", "status": "Trafna", "ml_target": 1,
             "raw_probability": 1.5, "created": "2026-01-01"},
            {"source": "ML Agent", "status": "Trafna", "ml_target": 1,
             "raw_probability": 0.8, "created": "2026-01-01"},
        ]
        result = calibrate_probability(0.7, forecasts)
        self.assertFalse(result["applied"])
        self.assertEqual(result["samples"], 1)

    def test_calibration_waits_for_enough_closed_ml_forecasts(self):
        result = calibrate_probability(0.7, [])
        self.assertFalse(result["applied"])
        self.assertEqual(result["probability"], 0.7)
        self.assertEqual(result["samples"], 0)

    def test_calibration_ignores_manual_forecasts(self):
        manual = [{"source": "Ręczna", "status": "Trafna", "ml_target": 1, "raw_probability": 0.9, "created": "2026-01-01"} for _ in range(60)]
        result = calibrate_probability(0.7, manual)
        self.assertFalse(result["applied"])
        self.assertEqual(result["samples"], 0)

    def test_calibration_is_only_applied_when_holdout_brier_improves(self):
        forecasts = []
        for i in range(100):
            high_probability = (i % 2 == 0)
            raw_probability = 0.8 if high_probability else 0.2
            # True frequencies are less extreme than raw probabilities.
            positive = (i % 5 in (0, 1, 2)) if high_probability else (i % 5 in (0, 1))
            forecasts.append({
                "source": "ML Agent",
                "status": "Trafna" if positive else "Nietrafna",
                "ml_target": int(positive),
                "raw_probability": raw_probability,
                "created": f"2026-01-01T00:{i // 60:02d}:{i % 60:02d}",
            })
        result = calibrate_probability(0.8, forecasts)
        self.assertEqual(result["samples"], 100)
        self.assertTrue(result["applied"], result["reason"])
        self.assertLess(result["candidate_brier"], result["baseline_brier"] - 0.002)
        self.assertGreater(result["probability"], 0.5)
        self.assertLess(result["probability"], 0.8)
        self.assertGreaterEqual(result["probability"], 0.0)
        self.assertLessEqual(result["probability"], 1.0)

    def test_position_sizing_respects_risk_budget_and_allocation_cap(self):
        from signal_engine import calculate_position_size

        result = calculate_position_size(
            entry_price=100, atr=5, equity=10000,
            risk_pct=1, stop_atr=2, max_allocation_pct=20,
        )
        self.assertAlmostEqual(result["stop_price"], 90)
        self.assertAlmostEqual(result["risk_budget"], 100)
        self.assertAlmostEqual(result["quantity"], 10)
        self.assertAlmostEqual(result["position_value"], 1000)
        self.assertLessEqual(result["risk_amount"], result["risk_budget"])

    def test_position_sizing_rejects_invalid_inputs(self):
        from signal_engine import calculate_position_size

        result = calculate_position_size(100, 0, 10000)
        self.assertEqual(result["quantity"], 0)
        self.assertIn("reason", result)

    def test_missing_volume_is_supported(self):
        data = sample_prices()
        data = data.drop(columns=["Volume"])
        result = train_and_signal(data)
        self.assertNotEqual(result["signal"], "BRAK DANYCH")
    def test_backtest_enters_next_open_and_applies_costs_without_overlap(self):
        from signal_engine import backtest_long_signals

        rows = 320
        close = [100.0]
        for i in range(1, rows):
            close.append(close[-1] * (1.01 if i % 2 else 0.995))
        data = pd.DataFrame({
            "Date": pd.bdate_range("2025-01-01", periods=rows),
            "Close": close,
            "Open": [close[0]] + close[:-1],
            "High": np.array(close) * 1.01,
            "Low": np.array(close) * 0.99,
        })
        trades = backtest_long_signals(data, horizon=10, round_trip_cost_pct=0.25)
        self.assertGreater(len(trades), 0)
        self.assertTrue((trades["entry_date"] > trades["signal_date"]).all())
        np.testing.assert_allclose(trades["net_return_pct"], trades["gross_return_pct"] - 0.25)
        self.assertTrue((trades["entry_date"].iloc[1:].reset_index(drop=True)
                         > trades["exit_date"].iloc[:-1].reset_index(drop=True)).all())


    def test_portfolio_backtest_enforces_cash_and_concurrent_position_limit(self):
        from signal_engine import simulate_portfolio_backtest

        trades = pd.DataFrame([
            {"Ticker": "AAA", "entry_date": "2026-01-02", "exit_date": "2026-01-06", "net_return_pct": 10.0},
            {"Ticker": "BBB", "entry_date": "2026-01-02", "exit_date": "2026-01-07", "net_return_pct": -20.0},
        ])
        result = simulate_portfolio_backtest(trades, starting_cash=2200, max_positions=1, max_allocation_pct=50)
        self.assertEqual(result["executed"], 1)
        self.assertEqual(result["rejected"], 1)
        self.assertAlmostEqual(result["ending_equity"], 2310.0)
        self.assertAlmostEqual(result["total_return_pct"], 5.0)
        self.assertAlmostEqual(result["trades"].iloc[0]["allocated_capital"], 1100.0)

    def test_portfolio_backtest_releases_cash_after_exit_for_later_trade(self):
        from signal_engine import simulate_portfolio_backtest

        trades = pd.DataFrame([
            {"Ticker": "AAA", "entry_date": "2026-01-02", "exit_date": "2026-01-05", "net_return_pct": 10.0},
            {"Ticker": "BBB", "entry_date": "2026-01-06", "exit_date": "2026-01-09", "net_return_pct": 0.0},
        ])
        result = simulate_portfolio_backtest(trades, starting_cash=1000, max_positions=1, max_allocation_pct=100)
        self.assertEqual(result["executed"], 2)
        self.assertEqual(result["rejected"], 0)
        self.assertAlmostEqual(result["ending_equity"], 1100.0)


    def test_portfolio_backtest_enforces_market_exposure_cap(self):
        from signal_engine import simulate_portfolio_backtest

        trades = pd.DataFrame([
            {"Ticker": "AAA", "Rynek": "USA", "entry_date": "2026-01-02", "exit_date": "2026-01-06",
             "entry_price": 100.0, "exit_price": 110.0, "net_return_pct": 10.0},
            {"Ticker": "BBB", "Rynek": "USA", "entry_date": "2026-01-02", "exit_date": "2026-01-07",
             "entry_price": 100.0, "exit_price": 110.0, "net_return_pct": 10.0},
            {"Ticker": "CCC", "Rynek": "GPW", "entry_date": "2026-01-02", "exit_date": "2026-01-08",
             "entry_price": 100.0, "exit_price": 110.0, "net_return_pct": 10.0},
        ])
        result = simulate_portfolio_backtest(
            trades, starting_cash=1000, max_positions=5, max_allocation_pct=40,
            max_market_exposure_pct=40,
        )
        self.assertEqual(result["executed"], 2)
        self.assertEqual(result["rejected"], 1)
        self.assertEqual(set(result["trades"]["Ticker"]), {"AAA", "CCC"})

    def test_portfolio_backtest_halts_new_entries_after_drawdown_limit(self):
        from signal_engine import simulate_portfolio_backtest

        trades = pd.DataFrame([
            {"Ticker": "AAA", "Rynek": "USA", "entry_date": "2026-01-02", "exit_date": "2026-01-06",
             "entry_price": 100.0, "exit_price": 70.0, "net_return_pct": -30.0},
            {"Ticker": "BBB", "Rynek": "GPW", "entry_date": "2026-01-05", "exit_date": "2026-01-08",
             "entry_price": 100.0, "exit_price": 110.0, "net_return_pct": 10.0},
        ])
        prices = {"AAA": pd.DataFrame({
            "Date": pd.to_datetime(["2026-01-02", "2026-01-03", "2026-01-04", "2026-01-05", "2026-01-06"]),
            "Close": [100.0, 70.0, 70.0, 70.0, 70.0],
        })}
        result = simulate_portfolio_backtest(
            trades, starting_cash=1000, max_positions=3, max_allocation_pct=50,
            market_data=prices, max_market_exposure_pct=100, max_drawdown_stop_pct=10,
        )
        self.assertTrue(result["entries_halted"])
        self.assertEqual(result["executed"], 1)
        self.assertEqual(result["stopped_entries"], 1)
        self.assertEqual(result["halt_date"].strftime("%Y-%m-%d"), "2026-01-03")

    def test_portfolio_backtest_marks_open_positions_to_daily_market_prices(self):
        from signal_engine import simulate_portfolio_backtest

        trades = pd.DataFrame([{
            "Ticker": "AAA", "entry_date": "2026-01-02", "exit_date": "2026-01-04",
            "entry_price": 100.0, "exit_price": 90.0, "net_return_pct": -10.0,
        }])
        prices = {"AAA": pd.DataFrame({
            "Date": pd.to_datetime(["2026-01-02", "2026-01-03", "2026-01-04"]),
            "Close": [100.0, 80.0, 90.0],
        })}
        result = simulate_portfolio_backtest(
            trades, starting_cash=1000, max_positions=1,
            max_allocation_pct=100, market_data=prices,
        )
        self.assertTrue(result["mark_to_market"])
        self.assertAlmostEqual(result["ending_equity"], 900.0)
        self.assertAlmostEqual(result["max_drawdown_pct"], -20.0)

    def test_chronological_backtest_split_keeps_later_trades_out_of_sample(self):
        from signal_engine import chronological_backtest_split

        trades = pd.DataFrame({
            "signal_date": pd.date_range("2026-01-01", periods=10, freq="D"),
            "net_return_pct": np.arange(10, dtype=float),
        })
        result = chronological_backtest_split(trades, 0.7)
        self.assertEqual(len(result["in_sample"]), 7)
        self.assertEqual(len(result["out_of_sample"]), 3)
        self.assertLess(result["in_sample"]["signal_date"].max(),
                        result["out_of_sample"]["signal_date"].min())

    def test_chronological_backtest_split_rejects_invalid_fraction(self):
        from signal_engine import chronological_backtest_split

        result = chronological_backtest_split(pd.DataFrame({"signal_date": pd.date_range("2026-01-01", periods=5)}), 0.2)
        self.assertTrue(result["out_of_sample"].empty)
        self.assertIn("50–90%", result["reason"])


    def test_chronological_backtest_split_purges_trades_crossing_oos_boundary(self):
        from signal_engine import chronological_backtest_split

        trades = pd.DataFrame({
            "signal_date": pd.date_range("2026-01-01", periods=10, freq="D"),
            "entry_date": pd.date_range("2026-01-02", periods=10, freq="D"),
            "exit_date": pd.date_range("2026-01-04", periods=10, freq="D"),
            "net_return_pct": np.arange(10, dtype=float),
        })
        result = chronological_backtest_split(trades, 0.7)
        if not result["out_of_sample"].empty:
            first_oos_entry = pd.to_datetime(result["out_of_sample"]["entry_date"], utc=True).min()
            prior_exits = pd.to_datetime(result["in_sample"]["exit_date"], utc=True)
            self.assertTrue((prior_exits < first_oos_entry).all())


    def test_market_data_validator_accepts_consistent_ohlc_and_flags_bad_ranges(self):
        from signal_engine import validate_market_data

        good = pd.DataFrame({
            "Date": pd.date_range("2026-01-01", periods=3),
            "Open": [10.0, 11.0, 12.0],
            "High": [11.0, 12.0, 13.0],
            "Low": [9.0, 10.0, 11.0],
            "Close": [10.5, 11.5, 12.5],
            "Volume": [100, 200, 300],
        })
        self.assertTrue(validate_market_data(good)["valid"])
        bad = good.copy()
        bad.loc[1, "High"] = 8.0
        result = validate_market_data(bad)
        self.assertFalse(result["valid"])
        self.assertEqual(result["invalid_ohlc_rows"], 1)

    def test_market_data_validator_rejects_infinite_prices_and_non_numeric_volume(self):
        from signal_engine import validate_market_data

        data = pd.DataFrame({
            "Open": [10.0, 11.0],
            "High": [11.0, 12.0],
            "Low": [9.0, 10.0],
            "Close": [10.5, 11.5],
            "Volume": [100, "bad"],
        })
        data.loc[0, "Close"] = np.inf
        result = validate_market_data(data)
        self.assertFalse(result["valid"])
        self.assertEqual(result["invalid_ohlc_rows"], 1)
        self.assertTrue(any("ceny" in issue for issue in result["issues"]))
        self.assertTrue(any("wolumen" in issue for issue in result["issues"]))

    def test_market_data_validator_rejects_infinite_volume(self):
        from signal_engine import validate_market_data

        data = pd.DataFrame({
            "Open": [10.0], "High": [11.0], "Low": [9.0],
            "Close": [10.5], "Volume": [np.inf],
        })
        result = validate_market_data(data)
        self.assertFalse(result["valid"])
        self.assertTrue(any("wolumen" in issue for issue in result["issues"]))

    def test_market_data_validator_rejects_missing_ohlc_columns(self):
        from signal_engine import validate_market_data

        result = validate_market_data(pd.DataFrame({"Close": [10.0]}))
        self.assertFalse(result["valid"])
        self.assertIn("Brak kolumn OHLC", result["issues"][0])


    def test_market_data_validator_flags_duplicate_dates_and_negative_volume(self):
        from signal_engine import validate_market_data

        data = pd.DataFrame({
            "Date": pd.to_datetime(["2026-01-02", "2026-01-02", "2026-01-03"]),
            "Open": [10.0, 11.0, 12.0],
            "High": [11.0, 12.0, 13.0],
            "Low": [9.0, 10.0, 11.0],
            "Close": [10.5, 11.5, 12.5],
            "Volume": [100, -1, 300],
        })
        result = validate_market_data(data)
        self.assertTrue(any("Powielone daty" in issue for issue in result["issues"]))
        self.assertTrue(any("Ujemny wolumen" in issue for issue in result["issues"]))
        self.assertFalse(result["valid"])


    def test_benchmark_buy_hold_return_uses_requested_window(self):
        from signal_engine import benchmark_buy_hold_return

        data = pd.DataFrame({
            "Date": pd.date_range("2026-01-01", periods=5, freq="D"),
            "Close": [100.0, 105.0, 110.0, 120.0, 125.0],
        })
        result = benchmark_buy_hold_return(data, "2026-01-02", "2026-01-04")
        self.assertAlmostEqual(result["return_pct"], (120 / 105 - 1) * 100)
        self.assertIsNotNone(result["start_date"])
        self.assertIsNotNone(result["end_date"])

    def test_benchmark_buy_hold_return_rejects_insufficient_window(self):
        from signal_engine import benchmark_buy_hold_return

        data = pd.DataFrame({
            "Date": pd.date_range("2026-01-01", periods=2, freq="D"),
            "Close": [100.0, 105.0],
        })
        result = benchmark_buy_hold_return(data, "2026-01-01", "2026-01-01")
        self.assertIsNone(result["return_pct"])


    def test_market_regime_labels_are_point_in_time_and_cover_three_regimes(self):
        from signal_engine import label_trades_by_market_regime

        dates = pd.date_range("2020-01-01", periods=500, freq="D")
        close = np.concatenate([
            np.full(220, 100.0),
            np.linspace(100.0, 200.0, 100),
            np.full(80, 200.0),
            np.linspace(200.0, 100.0, 80),
            np.full(20, 100.0),
        ])
        benchmark = pd.DataFrame({"Date": dates, "Close": close})
        trades = pd.DataFrame({
            "signal_date": [dates[210], dates[300], dates[460], dates[10]],
            "net_return_pct": [1.0, 2.0, -2.0, 0.5],
        })
        result = label_trades_by_market_regime(trades, benchmark)
        self.assertEqual(result["Reżim rynku"].tolist(),
                         ["Boczny", "Hossa", "Bessa", "Brak klasyfikacji"])

        changed_future = benchmark.copy()
        changed_future.loc[changed_future["Date"] > dates[300], "Close"] *= 0.5
        revised = label_trades_by_market_regime(trades.iloc[[1]], changed_future)
        self.assertEqual(revised.iloc[0]["Reżim rynku"], "Hossa")

    def test_market_regime_handles_missing_benchmark_data(self):
        from signal_engine import label_trades_by_market_regime

        trades = pd.DataFrame({"signal_date": ["2026-01-01"], "net_return_pct": [1.0]})
        result = label_trades_by_market_regime(trades, pd.DataFrame())
        self.assertEqual(result.iloc[0]["Reżim rynku"], "Brak klasyfikacji")

    def test_fixed_allocation_buy_hold_benchmark_uses_same_capital_and_cost(self):
        from signal_engine import simulate_buy_hold_benchmark

        data = pd.DataFrame({
            "Date": pd.date_range("2026-01-01", periods=3, freq="D"),
            "Close": [100.0, 105.0, 110.0],
        })
        result = simulate_buy_hold_benchmark(
            data, "2026-01-01", "2026-01-03",
            starting_cash=2200.0, allocation_pct=20.0, round_trip_cost_pct=0.20
        )
        invested_after_cost = 2200.0 * 0.20 * (1 - 0.002)
        expected_ending = 2200.0 - 440.0 + invested_after_cost * 1.10
        self.assertAlmostEqual(result["ending_equity"], expected_ending)
        self.assertAlmostEqual(result["return_pct"], (expected_ending / 2200.0 - 1) * 100)
        self.assertLessEqual(result["max_drawdown_pct"], 0.0)

    def test_fixed_allocation_buy_hold_benchmark_rejects_bad_inputs(self):
        from signal_engine import simulate_buy_hold_benchmark

        data = pd.DataFrame({
            "Date": pd.date_range("2026-01-01", periods=2, freq="D"),
            "Close": [100.0, 105.0],
        })
        result = simulate_buy_hold_benchmark(
            data, "2026-01-01", "2026-01-02", allocation_pct=0
        )
        self.assertIsNone(result["return_pct"])

    def test_backtest_robustness_flags_small_sample_concentration_and_decay(self):
        from signal_engine import assess_backtest_robustness

        trades = pd.DataFrame({
            "Ticker": ["AAA"] * 8 + ["BBB", "CCC"],
            "net_return_pct": [3.0, 2.0, 1.0, 1.0, -1.0, -2.0, -1.0, -1.0, 0.5, -0.5],
            "exit_date": pd.date_range("2025-01-01", periods=10, freq="D"),
        })
        result = assess_backtest_robustness(trades, min_trades=12, min_tickers=4)
        self.assertEqual(result["trade_count"], 10)
        self.assertEqual(result["ticker_count"], 3)
        self.assertFalse(result["sample_ok"])
        self.assertFalse(result["breadth_ok"])
        self.assertFalse(result["concentration_ok"])
        self.assertTrue(result["degradation_warning"])
        self.assertEqual(result["top_ticker"], "AAA")
        self.assertGreater(result["top_ticker_trade_share_pct"], 70)

    def test_backtest_robustness_reports_clean_broad_sample(self):
        from signal_engine import assess_backtest_robustness

        tickers = ["A", "B", "C", "D", "E"] * 8
        trades = pd.DataFrame({
            "Ticker": tickers,
            "net_return_pct": [1.0] * 40,
            "exit_date": pd.date_range("2025-01-01", periods=40, freq="D"),
        })
        result = assess_backtest_robustness(trades)
        self.assertTrue(result["sample_ok"])
        self.assertTrue(result["breadth_ok"])
        self.assertTrue(result["concentration_ok"])
        self.assertFalse(result["degradation_warning"])

    def test_backtest_robustness_handles_empty_and_invalid_data(self):
        from signal_engine import assess_backtest_robustness

        self.assertEqual(assess_backtest_robustness(pd.DataFrame())["trade_count"], 0)
        invalid = pd.DataFrame({"Ticker": ["A"], "net_return_pct": [-101.0]})
        self.assertEqual(assess_backtest_robustness(invalid)["trade_count"], 0)

    def test_equal_weight_strategy_return_compounds_ticker_trades(self):
        from signal_engine import equal_weight_strategy_return

        trades = pd.DataFrame({
            "Ticker": ["AAA", "AAA", "BBB"],
            "net_return_pct": [10.0, 10.0, -10.0],
        })
        result = equal_weight_strategy_return(trades)
        expected = (((1.1 * 1.1 - 1) * 100) + (-10.0)) / 2
        self.assertAlmostEqual(result["return_pct"], expected)
        self.assertEqual(result["tickers"], 2)

    def test_equal_weight_strategy_return_rejects_loss_below_100_percent(self):
        from signal_engine import equal_weight_strategy_return

        trades = pd.DataFrame({"Ticker": ["AAA"], "net_return_pct": [-101.0]})
        self.assertIsNone(equal_weight_strategy_return(trades)["return_pct"])


class DefensiveInputRegressionTests(unittest.TestCase):
    def test_features_ignore_nonpositive_close_and_negative_volume(self):
        from signal_engine import build_features
        data = pd.DataFrame({"Close": [10.0] * 60, "High": [11.0] * 60,
                             "Low": [9.0] * 60, "Volume": [100.0] * 59 + [-1.0]})
        data.loc[10, "Close"] = 0.0
        result = build_features(data)
        self.assertTrue(pd.isna(result.loc[10, "sma20_gap"]))
        self.assertTrue(pd.isna(result.iloc[-1]["volume_ratio"]))

    def test_backtest_rejects_fractional_horizon_and_invalid_cost(self):
        from signal_engine import backtest_long_signals
        data = pd.DataFrame({"Date": pd.date_range("2025-01-01", periods=80),
                             "Open": [10.0] * 80, "Close": [10.0] * 80})
        self.assertTrue(backtest_long_signals(data, horizon=2.5).empty)
        self.assertTrue(backtest_long_signals(data, round_trip_cost_pct=float("inf")).empty)
        self.assertTrue(backtest_long_signals(data, round_trip_cost_pct=100).empty)

    def test_backtest_rejects_bad_price_or_nonchronological_dates(self):
        from signal_engine import backtest_long_signals
        data = pd.DataFrame({"Date": pd.date_range("2025-01-01", periods=80),
                             "Open": [10.0] * 80, "Close": [10.0] * 80})
        bad = data.copy(); bad.loc[20, "Open"] = np.inf
        self.assertTrue(backtest_long_signals(bad).empty)
        reversed_dates = data.copy(); reversed_dates.loc[10, "Date"] = reversed_dates.loc[9, "Date"]
        self.assertTrue(backtest_long_signals(reversed_dates).empty)

    def test_position_sizing_rejects_risk_above_equity(self):
        from signal_engine import calculate_position_size
        result = calculate_position_size(100, 2, 2000, risk_pct=101)
        self.assertEqual(result["quantity"], 0)

    def test_position_sizing_rejects_boolean_numeric_inputs(self):
        from signal_engine import calculate_position_size
        result = calculate_position_size(True, 2, 2000)
        self.assertEqual(result["quantity"], 0)

    def test_portfolio_rejects_fractional_position_count(self):
        from signal_engine import simulate_portfolio_backtest
        result = simulate_portfolio_backtest(pd.DataFrame(), max_positions=2.5)
        self.assertIn("Nieprawidłowe", result["reason"])

    def test_portfolio_rejects_nonfinite_or_total_loss_below_minus_100(self):
        from signal_engine import simulate_portfolio_backtest
        trades = pd.DataFrame({"entry_date": ["2025-01-01", "2025-01-02"],
                               "exit_date": ["2025-01-03", "2025-01-04"],
                               "net_return_pct": [np.inf, -101.0]})
        result = simulate_portfolio_backtest(trades)
        self.assertEqual(result["executed"], 0)

    def test_portfolio_does_not_stack_overlapping_positions_in_same_ticker(self):
        from signal_engine import simulate_portfolio_backtest
        trades = pd.DataFrame({"Ticker": ["AAA", "AAA"], "entry_date": ["2025-01-01", "2025-01-02"],
                               "exit_date": ["2025-01-05", "2025-01-06"],
                               "entry_price": [10.0, 10.0], "exit_price": [11.0, 11.0],
                               "net_return_pct": [10.0, 10.0]})
        result = simulate_portfolio_backtest(trades, starting_cash=2000, max_allocation_pct=50)
        self.assertEqual(result["executed"], 1)
        self.assertEqual(result["rejected"], 1)

    def test_market_validator_normalizes_timezone_before_duplicate_check(self):
        from signal_engine import validate_market_data
        data = pd.DataFrame({"Date": ["2025-01-01T00:00:00Z", "2025-01-01T12:00:00Z"],
                             "Open": [10, 10], "High": [11, 11], "Low": [9, 9],
                             "Close": [10, 10], "Volume": [100, 100]})
        result = validate_market_data(data)
        self.assertFalse(result["valid"])
        self.assertTrue(any("Powielone daty" in issue for issue in result["issues"]))

    def test_benchmark_ignores_duplicate_dates_and_infinite_prices(self):
        from signal_engine import benchmark_buy_hold_return
        data = pd.DataFrame({"Date": ["2025-01-01", "2025-01-01", "2025-01-02", "2025-01-03"],
                             "Close": [100.0, 101.0, np.inf, 110.0]})
        result = benchmark_buy_hold_return(data, "2025-01-01", "2025-01-03")
        self.assertAlmostEqual(result["return_pct"], (110 / 101 - 1) * 100)

    def test_equal_weight_rejects_blank_tickers_and_nonfinite_returns(self):
        from signal_engine import equal_weight_strategy_return
        data = pd.DataFrame({"Ticker": ["AAA", "   "], "net_return_pct": [1.0, np.inf]})
        result = equal_weight_strategy_return(data)
        self.assertEqual(result["tickers"], 1)
        self.assertAlmostEqual(result["return_pct"], 1.0)


class MarketDataAndPortfolioEdgeCaseTests(unittest.TestCase):
    def test_features_mask_nonfinite_volume_and_invalid_high_low(self):
        from signal_engine import build_features
        data = pd.DataFrame({"Close": [10.0] * 60, "High": [11.0] * 60,
                             "Low": [9.0] * 60, "Volume": [100.0] * 60})
        data.loc[59, "Volume"] = np.inf
        data.loc[59, "High"] = 8.0
        result = build_features(data)
        self.assertTrue(pd.isna(result.iloc[-1]["volume_ratio"]))
        self.assertTrue(pd.isna(result.iloc[-1]["atr14_pct"]))

    def test_position_sizing_caps_risk_percent_at_five(self):
        from signal_engine import calculate_position_size
        result = calculate_position_size(100, 2, 2000, risk_pct=5.1)
        self.assertEqual(result["quantity"], 0)

    def test_portfolio_ticker_comparison_is_case_insensitive(self):
        from signal_engine import simulate_portfolio_backtest
        trades = pd.DataFrame({"Ticker": ["aaa", "AAA"],
                               "entry_date": ["2025-01-01", "2025-01-02"],
                               "exit_date": ["2025-01-05", "2025-01-06"],
                               "entry_price": [10.0, 10.0], "exit_price": [11.0, 11.0],
                               "net_return_pct": [10.0, 10.0]})
        result = simulate_portfolio_backtest(trades, starting_cash=2000, max_allocation_pct=50)
        self.assertEqual(result["executed"], 1)
        self.assertEqual(result["rejected"], 1)

    def test_portfolio_rejects_blank_ticker_when_ticker_column_exists(self):
        from signal_engine import simulate_portfolio_backtest
        trades = pd.DataFrame({"Ticker": ["   "], "entry_date": ["2025-01-01"],
                               "exit_date": ["2025-01-03"], "entry_price": [10.0],
                               "exit_price": [11.0], "net_return_pct": [10.0]})
        result = simulate_portfolio_backtest(trades)
        self.assertEqual(result["executed"], 0)
        self.assertEqual(result["rejected"], 1)

    def test_portfolio_market_data_ignores_infinite_closes(self):
        from signal_engine import simulate_portfolio_backtest
        trades = pd.DataFrame({"Ticker": ["AAA"], "entry_date": ["2025-01-01"],
                               "exit_date": ["2025-01-04"], "entry_price": [10.0],
                               "exit_price": [11.0], "net_return_pct": [10.0]})
        market = {"aaa": pd.DataFrame({"Date": pd.date_range("2025-01-01", periods=4),
                                       "Close": [10.0, np.inf, 10.5, 11.0]})}
        result = simulate_portfolio_backtest(trades, market_data=market)
        self.assertTrue(np.isfinite(result["ending_equity"]))
        self.assertFalse(result["mark_to_market"])

    def test_benchmark_buy_hold_ignores_infinite_prices(self):
        from signal_engine import benchmark_buy_hold_return
        data = pd.DataFrame({"Date": pd.date_range("2025-01-01", periods=3),
                             "Close": [100.0, np.inf, 110.0]})
        result = benchmark_buy_hold_return(data, "2025-01-01", "2025-01-03")
        self.assertAlmostEqual(result["return_pct"], 10.0)

    def test_market_regime_falls_back_to_last_finite_benchmark_price(self):
        from signal_engine import label_trades_by_market_regime
        dates = pd.date_range("2024-01-01", periods=280)
        benchmark = pd.DataFrame({"Date": dates, "Close": np.linspace(50, 100, 280)})
        benchmark.loc[270, "Close"] = np.inf
        trades = pd.DataFrame({"signal_date": [dates[270]]})
        result = label_trades_by_market_regime(trades, benchmark)
        # The invalid current close is excluded; as-of mapping uses the last
        # earlier valid benchmark observation.
        self.assertEqual(result.iloc[0]["Reżim rynku"], "Hossa")

    def test_market_regime_rejects_noninteger_lookback(self):
        from signal_engine import label_trades_by_market_regime
        benchmark = pd.DataFrame({"Date": pd.date_range("2024-01-01", periods=250),
                                  "Close": np.linspace(50, 100, 250)})
        trades = pd.DataFrame({"signal_date": ["2024-09-01"]})
        result = label_trades_by_market_regime(trades, benchmark, sma_days=200.5)
        self.assertEqual(result.iloc[0]["Reżim rynku"], "Brak klasyfikacji")

    def test_robustness_ignores_blank_tickers(self):
        from signal_engine import assess_backtest_robustness
        trades = pd.DataFrame({"Ticker": ["  "], "net_return_pct": [2.0]})
        result = assess_backtest_robustness(trades)
        self.assertEqual(result["trade_count"], 0)


class BacktestHorizonComparisonTests(unittest.TestCase):
    def test_comparison_returns_each_horizon_and_summary(self):
        from signal_engine import compare_backtest_horizons
        dates = pd.date_range("2024-01-01", periods=180, freq="B")
        close = np.linspace(20, 45, len(dates))
        history = pd.DataFrame({"Date": dates, "Open": close * 0.999, "Close": close})
        result = compare_backtest_horizons({"aaa": history, "BBB": history},
                                           horizons=(5, 10, 20), round_trip_cost_pct=0.2)
        self.assertEqual(list(result["summary"]["Horyzont (sesje)"]), [5, 10, 20])
        self.assertEqual(set(result["trades"]), {5, 10, 20})
        self.assertTrue((result["summary"]["Liczba tickerów"] <= 2).all())
        for trades in result["trades"].values():
            if not trades.empty:
                self.assertTrue(trades["Ticker"].str.isupper().all())
                self.assertTrue(np.isfinite(trades["net_return_pct"]).all())

    def test_comparison_rejects_invalid_horizons_and_costs(self):
        from signal_engine import compare_backtest_horizons
        data = {"AAA": pd.DataFrame()}
        self.assertIn("nieprawidłowe", compare_backtest_horizons(data, (5, 2.5))["reason"])
        self.assertIn("nieprawidłowe", compare_backtest_horizons(data, (5,), np.inf)["reason"])
        self.assertTrue(compare_backtest_horizons(data, ())["summary"].empty)

    def test_comparison_deduplicates_horizons_and_handles_no_trades(self):
        from signal_engine import compare_backtest_horizons
        flat = pd.DataFrame({"Date": pd.date_range("2025-01-01", periods=90),
                             "Open": [10.0] * 90, "Close": [10.0] * 90})
        result = compare_backtest_horizons({" aaa ": flat}, horizons=(5, 5))
        self.assertEqual(list(result["summary"]["Horyzont (sesje)"]), [5])
        self.assertEqual(result["summary"].iloc[0]["Transakcje"], 0)
        self.assertTrue(result["trades"][5].empty)

    
class ExpandedRobustnessDiagnosticsTests(unittest.TestCase):
    def test_robustness_reports_dispersion_and_positive_ticker_breadth(self):
        from signal_engine import assess_backtest_robustness
        trades = pd.DataFrame({
            "Ticker": ["AAA", "AAA", "BBB", "BBB", "CCC", "CCC"],
            "net_return_pct": [2.0, -1.0, 1.0, 3.0, -2.0, -1.0],
            "exit_date": pd.date_range("2026-01-01", periods=6, freq="D"),
        })
        result = assess_backtest_robustness(trades, min_trades=6, min_tickers=3)
        self.assertAlmostEqual(result["return_median_pct"], 0.0)
        self.assertAlmostEqual(result["return_q25_pct"], -1.0)
        self.assertAlmostEqual(result["return_q75_pct"], 1.75)
        self.assertEqual(result["positive_ticker_count"], 2)
        self.assertAlmostEqual(result["positive_ticker_share_pct"], 200 / 3)
        self.assertGreater(result["return_std_pct"], 0)
        self.assertIn("Mediana netto (%)", result["by_ticker"].columns)

    def test_robustness_handles_single_trade_without_nan_dispersion(self):
        from signal_engine import assess_backtest_robustness
        result = assess_backtest_robustness(pd.DataFrame({"Ticker": ["AAA"], "net_return_pct": [1.25]}))
        self.assertEqual(result["return_std_pct"], 0.0)
        self.assertEqual(result["return_median_pct"], 1.25)
        self.assertEqual(result["positive_ticker_count"], 1)




class BreakoutDetectionTests(unittest.TestCase):
    def make_history(self, last_close=105.0, last_high=106.0, last_volume=2000):
        rows = 60
        close = np.full(rows, 95.0)
        high = np.full(rows, 100.0)
        low = np.full(rows, 90.0)
        volume = np.full(rows, 1000.0)
        close[-1], high[-1], volume[-1] = last_close, last_high, last_volume
        return pd.DataFrame({"High": high, "Low": low, "Close": close, "Volume": volume})

    def test_confirms_breakout_only_above_prior_resistance_with_volume(self):
        from signal_engine import detect_breakout_setup
        result = detect_breakout_setup(self.make_history())
        self.assertEqual(result["breakout_status"], "WYBICIE POTWIERDZONE")
        self.assertEqual(result["resistance"], 100.0)
        self.assertGreaterEqual(result["volume_ratio"], 1.5)
        self.assertGreater(result["target_reference"], result["entry_reference"])
        self.assertLess(result["stop_reference"], result["entry_reference"])

    def test_breakout_target_is_independent_measured_move_not_fixed_two_r(self):
        from signal_engine import detect_breakout_setup, assess_breakout_risk_reward
        result = detect_breakout_setup(self.make_history())
        self.assertEqual(result["target_reference"], 110.0)
        risk = assess_breakout_risk_reward(result)
        self.assertFalse(risk["risk_reward_passed"])
        self.assertNotEqual(risk["reward_risk_ratio"], 2.0)

    def test_flags_pre_breakout_watch_but_not_confirmed(self):
        from signal_engine import detect_breakout_setup
        result = detect_breakout_setup(self.make_history(last_close=99.0, last_high=100.0, last_volume=1400))
        self.assertEqual(result["breakout_status"], "PRZED WYBICIEM – OBSERWUJ")
        self.assertGreater(result["entry_reference"], 99.0)

    def test_does_not_confirm_breakout_without_volume_confirmation(self):
        from signal_engine import detect_breakout_setup
        result = detect_breakout_setup(self.make_history(last_volume=1100))
        self.assertEqual(result["breakout_status"], "BRAK SETUPU")


    def test_breakout_ranking_prioritizes_confirmed_high_quality_setup(self):
        from signal_engine import score_breakout_candidate
        confirmed = {
            "breakout_status": "WYBICIE POTWIERDZONE",
            "breakout_strength": 90, "volume_ratio": 2.2,
            "distance_to_resistance_pct": -1.0,
        }
        watch = {
            "breakout_status": "PRZED WYBICIEM – OBSERWUJ",
            "breakout_strength": 45, "volume_ratio": 1.3,
            "distance_to_resistance_pct": 1.0,
        }
        high = score_breakout_candidate(confirmed, 0.75, True, 0.60)
        low = score_breakout_candidate(watch, 0.55, False, 0.53)
        self.assertGreater(high["breakout_rank_score"], low["breakout_rank_score"])
        self.assertEqual(high["breakout_rank_label"], "A – WYSOKI")

    def test_breakout_ranking_excludes_no_setup_and_invalid_probability(self):
        from signal_engine import score_breakout_candidate
        none = score_breakout_candidate({"breakout_status": "BRAK SETUPU"})
        invalid = score_breakout_candidate({
            "breakout_status": "WYBICIE POTWIERDZONE",
            "breakout_strength": 80, "volume_ratio": 2,
            "distance_to_resistance_pct": 0,
        }, float("nan"), True, 0.6)
        self.assertEqual(none["breakout_rank_score"], 0.0)
        self.assertEqual(invalid["breakout_rank_score"], 0.0)

    def test_rejects_missing_or_invalid_ohlcv(self):
        from signal_engine import detect_breakout_setup
        self.assertEqual(detect_breakout_setup(pd.DataFrame())["breakout_status"], "BRAK DANYCH")
        data = self.make_history()
        data.loc[10, "High"] = np.nan
        self.assertEqual(detect_breakout_setup(data)["breakout_status"], "BRAK DANYCH")


class BreakoutContextTests(unittest.TestCase):
    def make_context_history(self):
        rows = 90
        close = np.full(rows, 95.0)
        high = np.full(rows, 100.0)
        low = np.full(rows, 90.0)
        volume = np.full(rows, 1000.0)
        close[-2], high[-2], low[-2], volume[-2] = 106.0, 108.0, 104.0, 2000.0
        close[-1], high[-1], low[-1], volume[-1] = 101.0, 102.0, 100.5, 900.0
        return pd.DataFrame({"High": high, "Low": low, "Close": close, "Volume": volume})

    def test_detects_failed_breakout_and_retest_hold(self):
        from signal_engine import analyze_breakout_context
        data = self.make_context_history()
        retest = analyze_breakout_context(data)
        self.assertEqual(retest["breakout_context"], "RETEST OPORU – UTRZYMANIE")
        self.assertTrue(retest["retest_holding"])
        data.loc[len(data)-1, ["High", "Low", "Close", "Volume"]] = [99.0, 97.0, 98.0, 1200.0]
        failed = analyze_breakout_context(data)
        self.assertEqual(failed["breakout_context"], "FAŁSZYWE WYBICIE – OSTRZEŻENIE")
        self.assertTrue(failed["failed_breakout"])

    def test_accumulation_proxy_requires_volume_and_strong_close(self):
        from signal_engine import analyze_breakout_context
        rows = 90
        close = np.linspace(80.0, 100.0, rows)
        data = pd.DataFrame({
            "High": close + 2.0, "Low": close - 2.0, "Close": close,
            "Volume": np.full(rows, 1000.0),
        })
        data.loc[rows-1, "Volume"] = 1500.0
        data.loc[rows-1, "Close"] = 101.5
        data.loc[rows-1, "High"] = 102.0
        result = analyze_breakout_context(data)
        self.assertEqual(result["breakout_context"], "AKUMULACJA – SYGNAŁ WSTĘPNY")
        self.assertTrue(result["volume_accumulation"])

    def test_context_rejects_bad_ohlcv(self):
        from signal_engine import analyze_breakout_context
        data = self.make_context_history()
        data.loc[0, "Volume"] = -1
        result = analyze_breakout_context(data)
        self.assertEqual(result["breakout_context"], "BRAK DANYCH")



class TrendMomentumTests(unittest.TestCase):
    def make_trend_data(self, trend="up"):
        rows = 260
        if trend == "up":
            close = np.linspace(50.0, 130.0, rows) + np.sin(np.arange(rows) / 4.0) * 4.0
        elif trend == "down":
            close = np.linspace(130.0, 50.0, rows) - np.sin(np.arange(rows) / 4.0) * 4.0
        else:
            close = 100.0 + np.sin(np.arange(rows) / 5.0)
        if trend == "up":
            # Keep the long-term bullish structure while avoiding an artificially
            # overbought final 14-session run in the test fixture.
            close[-14:] = close[-14:] + np.tile([2.0, -2.0], 7)
        return pd.DataFrame({
            "Close": close, "High": close * 1.01, "Low": close * 0.99,
        })

    def test_detects_bullish_and_bearish_trends(self):
        from signal_engine import analyze_trend_momentum
        up = analyze_trend_momentum(self.make_trend_data("up"))
        down = analyze_trend_momentum(self.make_trend_data("down"))
        self.assertEqual(up["trend_state"], "TREND WZROSTOWY")
        self.assertTrue(up["trend_buy_filter"])
        self.assertEqual(down["trend_state"], "TREND SPADKOWY")
        self.assertFalse(down["trend_buy_filter"])

    def test_detects_short_term_overextension(self):
        from signal_engine import analyze_trend_momentum
        data = self.make_trend_data("up")
        data.loc[len(data)-1, ["Close", "High", "Low"]] = [180.0, 181.0, 179.0]
        result = analyze_trend_momentum(data)
        self.assertTrue(result["overextended"])
        self.assertFalse(result["trend_buy_filter"])

    def test_trend_analysis_rejects_insufficient_and_invalid_data(self):
        from signal_engine import analyze_trend_momentum
        self.assertEqual(analyze_trend_momentum(self.make_trend_data() .head(100))["trend_state"], "BRAK DANYCH")
        data = self.make_trend_data()
        data.loc[10, "High"] = np.nan
        self.assertEqual(analyze_trend_momentum(data)["trend_state"], "BRAK DANYCH")



class TrendBuyFilterTests(unittest.TestCase):
    def test_blocks_buy_when_trend_is_not_confirmed(self):
        from signal_engine import apply_trend_buy_filter
        self.assertEqual(apply_trend_buy_filter("KUP", {"trend_buy_filter": False}), "OMIŃ / FILTR TRENDU")
        self.assertEqual(apply_trend_buy_filter("KUP", {}), "OMIŃ / FILTR TRENDU")

    def test_allows_buy_only_when_bullish_filter_passes(self):
        from signal_engine import apply_trend_buy_filter
        self.assertEqual(apply_trend_buy_filter("KUP", {"trend_buy_filter": True}), "KUP")

    def test_does_not_change_non_buy_signals(self):
        from signal_engine import apply_trend_buy_filter
        self.assertEqual(apply_trend_buy_filter("TRZYMAJ / CZEKAJ", {"trend_buy_filter": False}), "TRZYMAJ / CZEKAJ")
        self.assertEqual(apply_trend_buy_filter("SPRZEDAJ / UNIKAJ", {}), "SPRZEDAJ / UNIKAJ")


class BreakoutRiskRewardTests(unittest.TestCase):
    def test_accepts_reasonable_reward_risk_and_stop_distance(self):
        from signal_engine import assess_breakout_risk_reward
        result = assess_breakout_risk_reward({"entry_reference": 100, "stop_reference": 95, "target_reference": 110})
        self.assertEqual(result["reward_risk_ratio"], 2.0)
        self.assertTrue(result["risk_reward_passed"])

    def test_rejects_low_reward_risk_or_wide_stop(self):
        from signal_engine import assess_breakout_risk_reward
        low = assess_breakout_risk_reward({"entry_reference": 100, "stop_reference": 95, "target_reference": 105})
        wide = assess_breakout_risk_reward({"entry_reference": 100, "stop_reference": 90, "target_reference": 120})
        self.assertFalse(low["risk_reward_passed"])
        self.assertFalse(wide["risk_reward_passed"])

    def test_rejects_invalid_risk_reward_levels(self):
        from signal_engine import assess_breakout_risk_reward
        result = assess_breakout_risk_reward({"entry_reference": 100, "stop_reference": 101, "target_reference": 110})
        self.assertFalse(result["risk_reward_passed"])


class LiquidityQualityTests(unittest.TestCase):
    def make_data(self, volume, rows=20):
        close = np.full(rows, 100.0)
        return pd.DataFrame({"Close": close, "High": close * 1.01, "Low": close * 0.99, "Volume": np.full(rows, volume)})

    def test_classifies_high_and_low_turnover(self):
        from signal_engine import assess_liquidity_quality
        high = assess_liquidity_quality(self.make_data(100_000), market="USA")
        low = assess_liquidity_quality(self.make_data(100), market="USA")
        self.assertEqual(high["liquidity_label"], "WYSOKA PŁYNNOŚĆ")
        self.assertEqual(low["liquidity_label"], "NISKA PŁYNNOŚĆ")
        self.assertEqual(low["liquidity_factor"], 0.5)

    def test_zero_volume_sessions_reduce_liquidity(self):
        from signal_engine import assess_liquidity_quality
        close = np.full(20, 100.0)
        data = pd.DataFrame({"Close": close, "High": close * 1.01, "Low": close * 0.99, "Volume": np.full(20, 100_000)})
        data.loc[:2, "Volume"] = 0
        result = assess_liquidity_quality(data, market="USA")
        self.assertGreater(result["zero_volume_days_pct"], 0)
        self.assertNotEqual(result["liquidity_label"], "WYSOKA PŁYNNOŚĆ")

    def test_rejects_insufficient_and_invalid_data(self):
        from signal_engine import assess_liquidity_quality
        data = self.make_data(100_000)
        self.assertEqual(assess_liquidity_quality(data.head(5))["liquidity_label"], "BRAK DANYCH")
        data.loc[0, "Close"] = np.nan
        self.assertEqual(assess_liquidity_quality(data)["liquidity_label"], "BRAK DANYCH")


class EmptyFeatureImputationTests(unittest.TestCase):
    def test_all_missing_volume_feature_is_kept_without_imputer_warning(self):
        import warnings
        import numpy as np
        import pandas as pd
        from signal_engine import FEATURES, _model

        rng = np.random.default_rng(42)
        features = pd.DataFrame(rng.normal(size=(80, len(FEATURES))), columns=FEATURES)
        features["volume_ratio"] = np.nan
        labels = np.array([0, 1] * 40)

        model = _model(n_estimators=50)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model.fit(features, labels)

        self.assertEqual(len(model.named_steps["imputer"].statistics_), len(FEATURES))
        self.assertTrue(model.named_steps["imputer"].keep_empty_features)
        self.assertFalse(any(
            "Skipping features without any observed values" in str(item.message)
            for item in caught
        ))

if __name__ == "__main__":
    unittest.main(verbosity=2)


class MarketForecastPerformanceTests(unittest.TestCase):
    def test_summarizes_metrics_separately_for_each_market(self):
        from signal_engine import summarize_forecast_performance
        forecasts = [
            {"source": "ML Agent", "market": "GPW", "status": "Trafna",
             "probability_up": 0.8, "ml_target": 1, "result_pct": 2.0},
            {"source": "ML Agent", "market": "GPW", "status": "Nietrafna",
             "probability_up": 0.7, "ml_target": 0, "result_pct": -1.0},
            {"source": "ML Agent", "market": "USA", "status": "Trafna",
             "probability_up": 0.6, "ml_target": 1, "result_pct": 3.0},
            {"source": "Ręczna", "market": "USA", "status": "Trafna",
             "probability_up": 0.9, "ml_target": 1, "result_pct": 9.0},
            {"source": "ML Agent", "market": "USA", "status": "Oczekuje",
             "probability_up": 0.9, "ml_target": None, "result_pct": None},
        ]
        result = summarize_forecast_performance(forecasts, min_samples=2)
        self.assertEqual(set(result["Rynek"]), {"GPW", "USA"})
        gpw = result[result["Rynek"] == "GPW"].iloc[0]
        self.assertEqual(gpw["Ocenione"], 2)
        self.assertAlmostEqual(gpw["Trafność (%)"], 50.0)
        self.assertAlmostEqual(gpw["Średni zwrot (%)"], 0.5)
        self.assertAlmostEqual(gpw["Brier"], ((0.8-1)**2 + (0.7-0)**2)/2)
        self.assertEqual(gpw["Próba"], "Wstępnie użyteczna")
        usa = result[result["Rynek"] == "USA"].iloc[0]
        self.assertEqual(usa["Ocenione"], 1)
        self.assertEqual(usa["Próba"], "Za mała")

    def test_ignores_malformed_forecasts_and_invalid_minimum(self):
        from signal_engine import summarize_forecast_performance
        forecasts = [
            {"source": "ML Agent", "market": "GPW", "status": "Trafna",
             "probability_up": 1.2, "ml_target": 1, "result_pct": 1.0},
            {"source": "ML Agent", "market": "GPW", "status": "Trafna",
             "probability_up": 0.8, "ml_target": 1, "result_pct": float("nan")},
        ]
        self.assertTrue(summarize_forecast_performance(forecasts).empty)
        self.assertTrue(summarize_forecast_performance(forecasts, min_samples=0).empty)


class VolatilityBuyFilterTests(unittest.TestCase):
    def test_blocks_buy_when_atr_is_too_high_or_missing(self):
        from signal_engine import apply_volatility_buy_filter
        self.assertEqual(apply_volatility_buy_filter("KUP", {"atr14_pct": 9.0}),
                         "OMIŃ / ZMIENNOŚĆ")
        self.assertEqual(apply_volatility_buy_filter("KUP", {}),
                         "OMIŃ / ZMIENNOŚĆ")
        self.assertEqual(apply_volatility_buy_filter("KUP", {"atr14_pct": float("nan")}),
                         "OMIŃ / ZMIENNOŚĆ")

    def test_allows_buy_when_atr_is_within_limit(self):
        from signal_engine import apply_volatility_buy_filter
        self.assertEqual(apply_volatility_buy_filter("KUP", {"atr14_pct": 3.5}), "KUP")
        self.assertEqual(apply_volatility_buy_filter("KUP", {"atr14_pct": 7.5}), "KUP")

    def test_does_not_change_non_buy_signals(self):
        from signal_engine import apply_volatility_buy_filter
        self.assertEqual(apply_volatility_buy_filter("TRZYMAJ / CZEKAJ", {}), "TRZYMAJ / CZEKAJ")
        self.assertEqual(apply_volatility_buy_filter("SPRZEDAJ / UNIKAJ", {}), "SPRZEDAJ / UNIKAJ")


class MarketRegimeBuyFilterTests(unittest.TestCase):
    def test_blocks_buy_only_in_confirmed_bear_market(self):
        from signal_engine import apply_market_regime_buy_filter
        self.assertEqual(apply_market_regime_buy_filter(
            "KUP", {"trend_state": "TREND SPADKOWY"}), "OMIŃ / REŻIM RYNKU")
        self.assertEqual(apply_market_regime_buy_filter(
            "KUP", {"trend_state": "TREND WZROSTOWY"}), "KUP")
        self.assertEqual(apply_market_regime_buy_filter(
            "KUP", {"trend_state": "TREND MIESZANY / BOCZNY"}), "KUP")
        self.assertEqual(apply_market_regime_buy_filter("KUP", {}), "KUP")

    def test_preserves_non_buy_signals_in_bear_market(self):
        from signal_engine import apply_market_regime_buy_filter
        self.assertEqual(apply_market_regime_buy_filter(
            "TRZYMAJ / CZEKAJ", {"trend_state": "TREND SPADKOWY"}), "TRZYMAJ / CZEKAJ")
        self.assertEqual(apply_market_regime_buy_filter(
            "SPRZEDAJ / UNIKAJ", {"trend_state": "TREND SPADKOWY"}), "SPRZEDAJ / UNIKAJ")


class StrategyDeteriorationTests(unittest.TestCase):
    def _forecast(self, market, correct, probability, date):
        return {"source":"ML Agent","status":"Trafna" if correct else "Nietrafna",
                "probability_up":probability,"ml_target":1 if correct else 0,
                "market":market,"created_at":date}

    def test_detects_joint_brier_and_accuracy_deterioration(self):
        from signal_engine import assess_strategy_deterioration
        rows=[]
        for i in range(20):
            rows.append(self._forecast("USA", True, 0.9, f"2026-01-{i+1:02d}"))
        for i in range(10):
            rows.append(self._forecast("USA", False, 0.9, f"2026-02-{i+1:02d}"))
        result=assess_strategy_deterioration(rows)
        self.assertEqual(result.iloc[0]["Alarm pogorszenia"], "ALARM")

    def test_small_sample_is_not_alarm(self):
        from signal_engine import assess_strategy_deterioration
        rows=[self._forecast("GPW", True, 0.8, f"2026-01-{i+1:02d}") for i in range(12)]
        result=assess_strategy_deterioration(rows)
        self.assertEqual(result.iloc[0]["Alarm pogorszenia"], "ZA MAŁO DANYCH")

    def test_markets_are_separated_and_manual_forecasts_excluded(self):
        from signal_engine import assess_strategy_deterioration
        rows=[self._forecast("USA", True, 0.8, f"2026-01-{i+1:02d}") for i in range(30)]
        rows += [{"source":"Manual","status":"Nietrafna","probability_up":0.99,
                  "ml_target":0,"market":"USA","created_at":"2026-03-01"}]
        result=assess_strategy_deterioration(rows)
        self.assertEqual(len(result),1)
        self.assertEqual(result.iloc[0]["Alarm pogorszenia"],"BRAK ALARMU")


class BacktestIntegrityTests(unittest.TestCase):
    def _history(self, rows=360):
        rng = np.random.default_rng(91)
        close = 100 * np.cumprod(1 + rng.normal(0.001, 0.012, rows))
        return pd.DataFrame({
            "Date": pd.bdate_range("2025-01-01", periods=rows),
            "Open": np.r_[close[0], close[:-1]],
            "Close": close,
            "High": close * 1.015,
            "Low": close * 0.985,
        })

    def test_backtest_rejects_duplicate_and_unordered_dates(self):
        from signal_engine import backtest_long_signals
        data = self._history()
        data.loc[20, "Date"] = data.loc[19, "Date"]
        self.assertTrue(backtest_long_signals(data).empty)
        data = self._history()
        data.loc[20, "Date"] = data.loc[19, "Date"] - pd.Timedelta(days=1)
        self.assertTrue(backtest_long_signals(data).empty)

    def test_future_price_changes_do_not_rewrite_completed_past_trades(self):
        from signal_engine import backtest_long_signals
        original = self._history()
        changed = original.copy()
        cutoff = 280
        changed.loc[cutoff + 1:, ["Open", "High", "Low", "Close"]] *= 3.0
        baseline_trades = backtest_long_signals(original, horizon=10)
        changed_trades = backtest_long_signals(changed, horizon=10)
        baseline_past = baseline_trades[pd.to_datetime(baseline_trades["exit_date"]) <= original.loc[cutoff, "Date"]]
        changed_past = changed_trades[pd.to_datetime(changed_trades["exit_date"]) <= original.loc[cutoff, "Date"]]
        pd.testing.assert_frame_equal(
            baseline_past.reset_index(drop=True),
            changed_past.reset_index(drop=True),
        )


class ChronologicalSplitIntegrityTests(unittest.TestCase):
    def test_rejects_malformed_signal_entry_and_exit_dates(self):
        from signal_engine import chronological_backtest_split
        trades = pd.DataFrame({
            "signal_date": pd.Series(pd.date_range("2026-01-01", periods=6, freq="D"), dtype="object"),
            "entry_date": pd.date_range("2026-01-02", periods=6, freq="D"),
            "exit_date": pd.date_range("2026-01-04", periods=6, freq="D"),
            "net_return_pct": [1.0] * 6,
        })
        trades.loc[2, "signal_date"] = "not-a-date"
        result = chronological_backtest_split(trades)
        self.assertTrue(result["out_of_sample"].empty)
        self.assertIn("daty sygnału", result["reason"])
        trades.loc[2, "signal_date"] = pd.Timestamp("2026-01-03")
        trades.loc[3, "exit_date"] = pd.Timestamp("2026-01-01")
        result = chronological_backtest_split(trades)
        self.assertTrue(result["out_of_sample"].empty)
        self.assertIn("daty wejścia lub wyjścia", result["reason"])

    def test_rejects_non_finite_or_impossible_trade_returns(self):
        from signal_engine import chronological_backtest_split
        trades = pd.DataFrame({
            "signal_date": pd.date_range("2026-01-01", periods=6, freq="D"),
            "net_return_pct": [1.0, 2.0, 3.0, 4.0, 5.0, float("inf")],
        })
        result = chronological_backtest_split(trades)
        self.assertTrue(result["out_of_sample"].empty)
        self.assertIn("zwroty netto", result["reason"])

    def test_portfolio_backtest_rejects_boolean_numeric_limits(self):
        from signal_engine import simulate_portfolio_backtest
        result = simulate_portfolio_backtest(pd.DataFrame(), starting_cash=True)
        self.assertIn("Nieprawidłowe parametry", result["reason"])

    def test_portfolio_backtest_ignores_non_dataframe_market_data(self):
        from signal_engine import simulate_portfolio_backtest
        trades = pd.DataFrame([{"Ticker":"AAA","entry_date":"2026-01-02",
                                "exit_date":"2026-01-03","net_return_pct":1.0}])
        result = simulate_portfolio_backtest(trades, market_data={"AAA":{"Close":[1]}})
        self.assertFalse(result["mark_to_market"])

    def test_portfolio_backtest_rejects_missing_ticker_when_ticker_column_exists(self):
        from signal_engine import simulate_portfolio_backtest
        trades = pd.DataFrame([{"Ticker":None,"entry_date":"2026-01-02",
                                "exit_date":"2026-01-03","net_return_pct":1.0}])
        result = simulate_portfolio_backtest(trades)
        self.assertEqual(result["executed"], 0)
        self.assertEqual(result["rejected"], 1)

    def test_robustness_rejects_invalid_minimum_sample_thresholds(self):
        from signal_engine import assess_backtest_robustness
        trades = pd.DataFrame({"Ticker":["AAA"],"net_return_pct":[1.0]})
        for value in (0,-1,1.5,True,"bad"):
            result = assess_backtest_robustness(trades,min_trades=value)
            self.assertFalse(result["sample_ok"])
            self.assertIn("Nieprawidłowe progi", result["warnings"][0])

    def test_robustness_rejects_invalid_concentration_limits(self):
        from signal_engine import assess_backtest_robustness
        trades = pd.DataFrame({"Ticker":["AAA"],"net_return_pct":[1.0]})
        for value in (-1,101,float("nan"),"bad"):
            result = assess_backtest_robustness(trades,max_ticker_trade_share_pct=value)
            self.assertIn("Nieprawidłowe progi", result["warnings"][0])

class RandomForestConfigurationTests(unittest.TestCase):
    def test_shadow_forest_configuration_bounds_are_enforced(self):
        from signal_engine import _model
        for kwargs in (
            {"n_estimators": True},
            {"n_estimators": 49},
            {"n_estimators": 501},
            {"max_depth": True},
            {"max_depth": 21},
            {"min_samples_leaf": True},
            {"min_samples_leaf": 31},
        ):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    _model(**kwargs)

    def test_shadow_forest_accepts_declared_candidate_configurations(self):
        from signal_engine import _model
        for depth, leaf in ((3, 5), (5, 12), (7, 8)):
            model = _model(n_estimators=50, max_depth=depth, min_samples_leaf=leaf)
            self.assertEqual(model.named_steps["forest"].max_depth, depth)
            self.assertEqual(model.named_steps["forest"].min_samples_leaf, leaf)


class QualityTierShadowTests(unittest.TestCase):
    def test_train_reports_same_fold_logistic_challenger_without_promoting_it(self):
        result = train_and_signal(sample_prices(620, seed=19))
        self.assertIn("model_comparison", result)
        comparison = result["model_comparison"]
        self.assertEqual(comparison["production_model"], "RandomForestClassifier")
        self.assertEqual(comparison["challenger_model"], "LogisticRegression")
        self.assertTrue(comparison["same_chronological_purged_folds"])
        self.assertTrue(comparison["challenger_is_diagnostic_only"])
        self.assertIn(comparison["status"], ("ok", "insufficient_folds"))
        stability = result["fold_stability"]
        self.assertTrue(stability["diagnostic_only"])
        self.assertGreaterEqual(len(stability["folds"]), 2)
        self.assertGreaterEqual(stability["random_forest_balanced_accuracy_std"], 0.0)
        self.assertGreaterEqual(stability["random_forest_balanced_accuracy_worst"], 0.0)
        self.assertLessEqual(stability["random_forest_balanced_accuracy_worst"], 1.0)
        self.assertEqual(len(stability["folds"]), result["validation_folds"])
        shadow = result["hyperparameter_shadow"]
        self.assertTrue(shadow["diagnostic_only"])
        self.assertFalse(shadow["promotion_allowed"])
        self.assertEqual(len(shadow["candidates"]), 3)
        for candidate in shadow["candidates"].values():
            self.assertEqual(candidate["folds"], result["validation_folds"])
            self.assertGreaterEqual(candidate["balanced_accuracy_mean"], 0.0)
            self.assertLessEqual(candidate["balanced_accuracy_mean"], 1.0)
            self.assertGreaterEqual(candidate["brier_mean"], 0.0)

    def test_tier_a_preserves_existing_production_gate(self):
        from signal_engine import classify_signal_quality_tier
        self.assertEqual(classify_signal_quality_tier(0.54, 0.20, 0.22, 120),
                         "A_PRODUKCYJNA")

    def test_tier_b_is_shadow_only_and_requires_baseline_improvement(self):
        from signal_engine import classify_signal_quality_tier
        self.assertEqual(classify_signal_quality_tier(0.51, 0.26, 0.27, 120),
                         "B_OBSERWACJA")
        self.assertEqual(classify_signal_quality_tier(0.51, 0.26, 0.25, 120),
                         "C_ODRZUCENIE")

    def test_tier_b_requires_minimum_oos_sample(self):
        from signal_engine import classify_signal_quality_tier
        self.assertEqual(classify_signal_quality_tier(0.51, 0.26, 0.27, 89),
                         "C_ZA_MALO_DANYCH")

    def test_invalid_metrics_are_rejected(self):
        from signal_engine import classify_signal_quality_tier
        self.assertEqual(classify_signal_quality_tier(float("nan"), 0.2, 0.3, 120),
                         "C_ODRZUCENIE")
        self.assertEqual(classify_signal_quality_tier(0.6, 0.2, 0.3, True),
                         "C_ODRZUCENIE")

class CriticalHardeningRoundTwoTests(unittest.TestCase):
    def test_quality_gate_rejects_out_of_range_thresholds(self):
        self.assertFalse(passes_signal_quality_gate(0.8,0.1,0.2,min_balanced_accuracy=1.1))
        self.assertFalse(passes_signal_quality_gate(0.8,0.1,0.2,max_brier_score=1.1))
        self.assertFalse(passes_signal_quality_gate(0.8,0.1,0.2,max_brier_score=0))

    def test_train_requires_valid_ohlc_but_allows_missing_volume(self):
        data=sample_prices()
        result=train_and_signal(data.drop(columns=["Volume"]))
        self.assertNotEqual(result["reason"],"Model wymaga kompletnych danych OHLC; wolumen może być opcjonalny.")
        bad=data.copy(); bad.loc[20,"High"]=bad.loc[20,"Close"]*0.5
        self.assertIn("Nieprawidłowe dane OHLC",train_and_signal(bad)["reason"])

    def test_train_rejects_close_only_history(self):
        result=train_and_signal(pd.DataFrame({"Close":sample_prices()["Close"]}))
        self.assertIn("kompletnych danych OHLC",result["reason"])

    def test_calibration_handles_non_list_forecasts(self):
        result=calibrate_probability(0.7,{"source":"ML Agent"})
        self.assertFalse(result["applied"])
        self.assertEqual(result["samples"],0)

    def test_breakout_risk_reward_rejects_boolean_levels(self):
        from signal_engine import assess_breakout_risk_reward
        result=assess_breakout_risk_reward({"entry_reference":True,"stop_reference":90,"target_reference":120})
        self.assertFalse(result["risk_reward_passed"])

    def test_liquidity_uses_quote_currency_for_european_venues(self):
        from signal_engine import assess_liquidity_quality
        close = np.full(20, 100.0)
        data = pd.DataFrame({"Close": close, "High": close * 1.01, "Low": close * 0.99, "Volume": np.full(20, 100_000)})
        for ticker in ("SAP.DE", "ASML.AS", "MC.PA", "BPOST.BR", "EDP.LS", "RYA.IR", "ENI.MI"):
            with self.subTest(ticker=ticker):
                result = assess_liquidity_quality(data, market="Europa", ticker=ticker)
                self.assertEqual(result["liquidity_label"], "WYSOKA PŁYNNOŚĆ")
        self.assertEqual(
            assess_liquidity_quality(data, market="Europa", ticker="HSBA.L")["liquidity_label"],
            "WYSOKA PŁYNNOŚĆ",
        )
        self.assertEqual(
            assess_liquidity_quality(data, market="Europa", ticker="NESN.SW")["liquidity_label"],
            "WYSOKA PŁYNNOŚĆ",
        )

    def test_unsupported_nok_turnover_fails_closed(self):
        from signal_engine import assess_liquidity_quality
        close = np.full(20, 100.0)
        data = pd.DataFrame({"Close": close, "High": close * 1.01, "Low": close * 0.99, "Volume": np.full(20, 100_000)})
        result = assess_liquidity_quality(data, market="Europa", ticker="EQNR.OL")
        self.assertEqual(result["liquidity_label"], "BRAK DANYCH")
        self.assertIn("Nieobsługiwana waluta", result["liquidity_reason"])

    def test_liquidity_rejects_unknown_market(self):
        from signal_engine import assess_liquidity_quality
        data=pd.DataFrame({"High":[12.0]*20,"Low":[9.0]*20,"Close":[10.0]*20,"Volume":[1000]*20})
        result=assess_liquidity_quality(data,market="UNKNOWN")
        self.assertEqual(result["liquidity_label"],"BRAK DANYCH")

    def test_liquidity_rejects_close_outside_daily_range(self):
        from signal_engine import assess_liquidity_quality
        data=pd.DataFrame({"High":[12.0]*20,"Low":[9.0]*20,"Close":[13.0]*20,"Volume":[1000]*20})
        result=assess_liquidity_quality(data,market="USA")
        self.assertIn("Niepoprawne",result["liquidity_reason"])

    def test_backtest_rejects_non_dataframe(self):
        from signal_engine import backtest_long_signals
        self.assertTrue(backtest_long_signals({"Close":[1],"Open":[1]}).empty)

    def test_backtest_rejects_invalid_ohlc_even_when_open_close_valid(self):
        from signal_engine import backtest_long_signals
        data=pd.DataFrame({"Open":[100.0]*60,"Close":[100.0]*60,"High":[90.0]*60,"Low":[95.0]*60})
        self.assertTrue(backtest_long_signals(data).empty)

    def test_portfolio_backtest_rejects_non_dataframe_trades(self):
        from signal_engine import simulate_portfolio_backtest
        result=simulate_portfolio_backtest([{"entry_date":"2026-01-01"}])
        self.assertIn("Brak transakcji",result["reason"])

    def test_portfolio_mtm_requires_price_history_for_every_ticker(self):
        from signal_engine import simulate_portfolio_backtest
        trades=pd.DataFrame([
            {"Ticker":"AAA","entry_date":"2026-01-02","exit_date":"2026-01-03","net_return_pct":1.0},
            {"Ticker":"BBB","entry_date":"2026-01-02","exit_date":"2026-01-03","net_return_pct":2.0},
        ])
        prices={"AAA":pd.DataFrame({"Date":pd.to_datetime(["2026-01-02","2026-01-03"],utc=True),"Close":[10,11]})}
        result=simulate_portfolio_backtest(trades,market_data=prices)
        self.assertFalse(result["mark_to_market"])

    def test_portfolio_ignores_price_series_with_duplicate_dates(self):
        from signal_engine import simulate_portfolio_backtest
        trades=pd.DataFrame([{"Ticker":"AAA","entry_date":"2026-01-02","exit_date":"2026-01-03","net_return_pct":1.0}])
        prices={"AAA":pd.DataFrame({"Date":pd.to_datetime(["2026-01-02","2026-01-02"],utc=True),"Close":[10,11]})}
        result=simulate_portfolio_backtest(trades,market_data=prices)
        self.assertFalse(result["mark_to_market"])

    def test_portfolio_ignores_non_dataframe_price_series(self):
        from signal_engine import simulate_portfolio_backtest
        trades=pd.DataFrame([{"Ticker":"AAA","entry_date":"2026-01-02","exit_date":"2026-01-03","net_return_pct":1.0}])
        result=simulate_portfolio_backtest(trades,market_data={"AAA":{"Close":[10]}})
        self.assertFalse(result["mark_to_market"])

    def test_oos_split_rejects_signal_after_entry(self):
        from signal_engine import chronological_backtest_split
        dates=pd.date_range("2026-01-01",periods=6,freq="D")
        trades=pd.DataFrame({"signal_date":dates+pd.Timedelta(days=2),
                             "entry_date":dates+pd.Timedelta(days=1),
                             "exit_date":dates+pd.Timedelta(days=3),"net_return_pct":[1.0]*6})
        result=chronological_backtest_split(trades)
        self.assertTrue(result["out_of_sample"].empty)
        self.assertIn("daty sygnału",result["reason"])

    def test_oos_split_requires_entry_and_exit_dates_together(self):
        from signal_engine import chronological_backtest_split
        trades=pd.DataFrame({"signal_date":pd.date_range("2026-01-01",periods=6,freq="D"),
                             "entry_date":pd.date_range("2026-01-02",periods=6,freq="D"),
                             "net_return_pct":[1.0]*6})
        result=chronological_backtest_split(trades)
        self.assertTrue(result["out_of_sample"].empty)
        self.assertIn("występować razem",result["reason"])

    def test_robustness_ignores_missing_tickers(self):
        from signal_engine import assess_backtest_robustness
        result=assess_backtest_robustness(pd.DataFrame({"Ticker":[None],"net_return_pct":[1.0]}))
        self.assertEqual(result["ticker_count"],0)

    def test_equal_weight_rejects_missing_ticker(self):
        from signal_engine import equal_weight_strategy_return
        result=equal_weight_strategy_return(pd.DataFrame({"Ticker":[None],"net_return_pct":[1.0]}))
        self.assertIsNone(result["return_pct"])

    def test_equal_weight_orders_sequential_trades_by_exit_date(self):
        from signal_engine import equal_weight_strategy_return
        trades=pd.DataFrame({"Ticker":["AAA","AAA"],"net_return_pct":[10.0,-10.0],
                             "exit_date":pd.to_datetime(["2026-01-03","2026-01-02"])})
        result=equal_weight_strategy_return(trades)
        self.assertAlmostEqual(result["return_pct"],-1.0)

    def test_validate_market_data_rejects_non_dataframe(self):
        from signal_engine import validate_market_data
        result=validate_market_data([{"Open":1}])
        self.assertFalse(result["valid"])



class OOSProbabilityBacktestTests(unittest.TestCase):
    def _history(self, rows=30):
        dates = pd.bdate_range("2026-01-05", periods=rows, tz="UTC")
        close = np.linspace(100.0, 120.0, rows)
        return pd.DataFrame({
            "Date": dates, "Open": close - 0.5, "High": close + 1.0,
            "Low": close - 1.0, "Close": close,
        })

    def test_oos_probabilities_enter_next_open_and_exit_after_horizon(self):
        from signal_engine import backtest_oos_probabilities
        history = self._history()
        predictions = [{"signal_date": history.loc[2, "Date"].isoformat(),
                        "probability_up": 0.8, "target": 1}]
        result = backtest_oos_probabilities(history, predictions, horizon=5, round_trip_cost_pct=0.2)
        self.assertEqual(len(result), 1)
        self.assertEqual(result.iloc[0]["entry_date"], history.loc[3, "Date"])
        self.assertEqual(result.iloc[0]["exit_date"], history.loc[7, "Date"])
        self.assertAlmostEqual(result.iloc[0]["net_return_pct"],
                               result.iloc[0]["gross_return_pct"] - 0.2)

    def test_oos_backtest_rejects_bad_probabilities_and_thresholds(self):
        from signal_engine import backtest_oos_probabilities
        history = self._history()
        predictions = [
            {"signal_date": history.loc[2, "Date"], "probability_up": True},
            {"signal_date": history.loc[3, "Date"], "probability_up": float("nan")},
        ]
        self.assertTrue(backtest_oos_probabilities(history, predictions).empty)
        self.assertTrue(backtest_oos_probabilities(history, predictions, entry_threshold=0.5).empty)
        self.assertTrue(backtest_oos_probabilities(history, predictions, horizon=True).empty)
        self.assertTrue(backtest_oos_probabilities(history, [], entry_threshold=True).empty)
        self.assertTrue(backtest_oos_probabilities(history, [], round_trip_cost_pct=False).empty)

    def test_oos_backtest_prevents_overlapping_positions(self):
        from signal_engine import backtest_oos_probabilities
        history = self._history()
        predictions = [
            {"signal_date": history.loc[2, "Date"], "probability_up": 0.9},
            {"signal_date": history.loc[3, "Date"], "probability_up": 0.95},
            {"signal_date": history.loc[15, "Date"], "probability_up": 0.9},
        ]
        result = backtest_oos_probabilities(history, predictions, horizon=5)
        self.assertEqual(len(result), 2)
        self.assertGreater(pd.Timestamp(result.iloc[1]["entry_date"]),
                           pd.Timestamp(result.iloc[0]["exit_date"]))

    def test_oos_backtest_rejects_invalid_history(self):
        from signal_engine import backtest_oos_probabilities
        history = self._history()
        history.loc[5, "High"] = history.loc[5, "Low"] - 1
        predictions = [{"signal_date": history.loc[2, "Date"], "probability_up": 0.9}]
        self.assertTrue(backtest_oos_probabilities(history, predictions).empty)


class BacktestBooleanCostValidationTests(unittest.TestCase):
    def test_long_backtest_rejects_boolean_cost(self):
        from signal_engine import backtest_long_signals
        self.assertTrue(backtest_long_signals(sample_prices(), round_trip_cost_pct=True).empty)

    def test_horizon_comparison_rejects_boolean_cost(self):
        from signal_engine import compare_backtest_horizons
        result = compare_backtest_horizons({"AAA": sample_prices()}, round_trip_cost_pct=True)
        self.assertIn("nieprawidłowe", result["reason"].lower())


class MultiHorizonLearningTests(unittest.TestCase):
    def test_horizon_suite_reuses_primary_and_reports_multiple_horizons(self):
        from signal_engine import train_horizon_suite

        data = sample_prices(620)
        primary = train_and_signal(data, horizon=10)
        suite = train_horizon_suite(
            data, primary_result=primary, horizons=(5, 10),
            diagnostic_estimators=50,
        )
        self.assertEqual(suite["status"], "trained")
        self.assertEqual(suite["horizons"], [5, 10])
        self.assertEqual(suite["trained_models"], 2)
        self.assertEqual(suite["models"]["10"]["probability_up"], primary["probability_up"])
        self.assertTrue(suite["models"]["5"]["diagnostic_only"])
        self.assertFalse(suite["models"]["10"]["diagnostic_only"])
        self.assertNotIn("oos_predictions", suite["models"]["5"])

    def test_horizon_suite_rejects_invalid_configuration(self):
        from signal_engine import train_horizon_suite

        result = train_horizon_suite(sample_prices(), horizons=(1, 1))
        self.assertEqual(result["status"], "invalid_configuration")

    def test_horizon_suite_validates_generator_values(self):
        from signal_engine import train_horizon_suite

        horizons = (value for value in (1, True))
        result = train_horizon_suite(sample_prices(), horizons=horizons)
        self.assertEqual(result["status"], "invalid_configuration")


    def test_oos_strategy_benchmark_compares_same_dates_and_applies_costs(self):
        from signal_engine import compare_oos_strategy_benchmarks

        rows = 360
        rng = np.random.default_rng(42)
        returns = rng.normal(0.001, 0.008, rows)
        close = 100 * np.cumprod(1 + returns)
        open_prices = np.r_[close[0], close[:-1]]
        data = pd.DataFrame({
            "Date": pd.bdate_range("2025-01-01", periods=rows),
            "Open": open_prices,
            "High": np.maximum(open_prices, close) * 1.01,
            "Low": np.minimum(open_prices, close) * 0.99,
            "Close": close,
            "Volume": np.full(rows, 100000),
        })
        predictions = [{
            "signal_date": data.loc[i, "Date"].isoformat(),
            "probability_up": 0.90,
            "target": 1,
        } for i in range(230, 300, 10)]
        result = compare_oos_strategy_benchmarks(
            {"AAA": data}, {"AAA": predictions}, horizon=5,
            entry_threshold=0.62, round_trip_cost_pct=0.30,
        )
        self.assertEqual(result["status"], "ok")
        self.assertFalse(result["paper_trading_eligible"])
        self.assertEqual(result["round_trip_cost_pct"], 0.30)
        self.assertGreater(result["strategies"]["ml"]["trades"], 0)
        ml_trades = pd.DataFrame(result["trades"]["ml"])
        np.testing.assert_allclose(
            ml_trades["net_return_pct"],
            ml_trades["gross_return_pct"] - 0.30,
        )
        bh = result["trades"]["buy_and_hold"]
        self.assertEqual(len(bh), 1)
        self.assertAlmostEqual(bh[0]["net_return_pct"], bh[0]["gross_return_pct"] - 0.30)
        ml_dates = set(pd.to_datetime(ml_trades["signal_date"], utc=True).dt.normalize())
        self.assertTrue(ml_dates.issubset(set(pd.to_datetime(
            [row["signal_date"] for row in predictions], utc=True
        ).normalize())))

    def test_market_regime_attribution_uses_only_data_available_on_signal_date(self):
        from signal_engine import analyze_market_regime_performance

        dates = pd.bdate_range("2024-01-01", periods=100)
        close = np.r_[np.linspace(100, 140, 50), np.linspace(140, 80, 50)]
        benchmark = pd.DataFrame({"Date": dates, "Close": close})
        trades = pd.DataFrame({
            "signal_date": [dates[10], dates[60], dates[90]],
            "net_return_pct": [0.5, 2.0, -1.0],
        })
        result = analyze_market_regime_performance(trades, benchmark)
        self.assertEqual(result["status"], "ok")
        self.assertFalse(result["paper_trading_eligible"])
        self.assertEqual(sum(v["trades"] for v in result["regimes"].values()), 2)  # early signal excluded during SMA warm-up
        self.assertEqual(len(result["assigned_trades"]), 2)
        assigned = result["assigned_trades"]
        self.assertEqual(len(assigned), 2)
        self.assertTrue(set(assigned["market_regime"]).issubset({"BULL", "BEAR", "SIDEWAYS"}))

    def test_market_regime_attribution_rejects_short_benchmark(self):
        from signal_engine import analyze_market_regime_performance

        trades = pd.DataFrame({"signal_date": [pd.Timestamp("2025-01-01")], "net_return_pct": [1.0]})
        benchmark = pd.DataFrame({"Date": pd.bdate_range("2025-01-01", periods=20), "Close": np.arange(100, 120)})
        result = analyze_market_regime_performance(trades, benchmark)
        self.assertEqual(result["status"], "insufficient_data")
        self.assertFalse(result["paper_trading_eligible"])

    def test_oos_strategy_benchmark_rejects_invalid_cost_and_horizon(self):
        from signal_engine import compare_oos_strategy_benchmarks

        for kwargs in ({"horizon": 0}, {"horizon": True},
                       {"round_trip_cost_pct": -0.1},
                       {"round_trip_cost_pct": float("nan")}):
            result = compare_oos_strategy_benchmarks({}, {}, **kwargs)
            self.assertEqual(result["status"], "invalid_input")
            self.assertFalse(result["paper_trading_eligible"])


class OOSRuleStrategyTests(unittest.TestCase):
    def test_breakout_rule_uses_only_requested_oos_dates_and_next_open(self):
        from signal_engine import _backtest_rule_on_oos_dates

        rows = 60
        dates = pd.bdate_range("2026-01-01", periods=rows, tz="UTC")
        data = pd.DataFrame({
            "Date": dates,
            "Open": np.full(rows, 100.0),
            "High": np.full(rows, 101.0),
            "Low": np.full(rows, 99.0),
            "Close": np.full(rows, 100.0),
            "Volume": np.full(rows, 1000.0),
        })
        data.loc[40, ["Open", "High", "Low", "Close", "Volume"]] = [100, 112, 99, 110, 2000]
        data.loc[41, ["Open", "High", "Low", "Close", "Volume"]] = [111, 113, 110, 112, 1200]
        data.loc[50, ["Open", "High", "Low", "Close", "Volume"]] = [114, 116, 113, 115, 1100]
        data.loc[52, ["Open", "High", "Low", "Close", "Volume"]] = [100, 120, 99, 118, 3000]

        trades = _backtest_rule_on_oos_dates(
            data, {dates[40]}, "breakout", horizon=10, cost=0.20,
        )
        self.assertEqual(len(trades), 1)
        self.assertEqual(pd.Timestamp(trades[0]["signal_date"]), dates[40])
        self.assertEqual(pd.Timestamp(trades[0]["entry_date"]), dates[41])
        self.assertEqual(pd.Timestamp(trades[0]["exit_date"]), dates[50])
        self.assertAlmostEqual(trades[0]["net_return_pct"], (115 / 111 - 1) * 100 - 0.20)

    def test_mean_reversion_rule_is_available_as_separate_diagnostic(self):
        from signal_engine import _backtest_rule_on_oos_dates

        rows = 70
        dates = pd.bdate_range("2026-01-01", periods=rows, tz="UTC")
        close = np.r_[np.full(30, 120.0), np.linspace(119.0, 80.0, 40)]
        data = pd.DataFrame({
            "Date": dates, "Open": close,
            "High": close * 1.01, "Low": close * 0.99,
            "Close": close, "Volume": np.full(rows, 1000.0),
        })
        trades = _backtest_rule_on_oos_dates(
            data, {dates[60]}, "mean_reversion", horizon=5, cost=0.20,
        )
        self.assertTrue(all(pd.Timestamp(row["signal_date"]) == dates[60] for row in trades))
        self.assertTrue(all(pd.Timestamp(row["entry_date"]) > pd.Timestamp(row["signal_date"]) for row in trades))
