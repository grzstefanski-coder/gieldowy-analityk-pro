import json
import tempfile
import unittest
from unittest.mock import Mock, patch
from datetime import datetime, timezone, timedelta
from zoneinfo import ZoneInfo

import pandas as pd

from market_worker import history_is_fresh, normalize_history, validate_signal_history, evaluate_matured, market_is_open, market_scan_window


class SelfTestReadinessTests(unittest.TestCase):
    def test_self_test_requires_all_persistent_services_and_smtp(self):
        from market_worker import self_test_ready
        self.assertTrue(self_test_ready(True, True, 4, True))
        self.assertTrue(self_test_ready(True, True, 3, True))
        self.assertFalse(self_test_ready(False, True, 4, True))
        self.assertFalse(self_test_ready(True, False, 4, True))
        self.assertFalse(self_test_ready(True, True, 4, False))
        self.assertFalse(self_test_ready(True, True, 2, True))

    def test_self_test_rejects_invalid_quote_counts(self):
        from market_worker import self_test_ready
        for count in (True, -1, 5, 2.5, "invalid"):
            with self.subTest(count=count):
                self.assertFalse(self_test_ready(True, True, count, True))


class SessionRetrainingGuardTests(unittest.TestCase):
    def test_same_session_forecast_is_not_retrained(self):
        from market_worker import forecast_already_scanned_for_session
        existing = {"last_scanned_session": "2026-12-28"}
        self.assertTrue(forecast_already_scanned_for_session(existing, pd.Timestamp("2026-12-28T00:00:00Z")))

    def test_new_or_unrecorded_session_can_be_trained(self):
        from market_worker import forecast_already_scanned_for_session
        self.assertFalse(forecast_already_scanned_for_session(None, "2026-12-28"))
        self.assertFalse(forecast_already_scanned_for_session({}, "2026-12-28"))
        self.assertFalse(forecast_already_scanned_for_session(
            {"last_scanned_session": "2026-12-27"}, "2026-12-28"
        ))
        self.assertFalse(forecast_already_scanned_for_session(
            {"last_scanned_session": "invalid"}, "2026-12-28"
        ))


class MarketUniverseCoverageTests(unittest.TestCase):
    def test_all_four_markets_have_unique_benchmarks_and_symbols(self):
        from market_worker import UNIVERSE

        self.assertEqual(set(UNIVERSE), {"GPW", "USA", "Europa", "Japonia"})
        all_symbols = []
        for market, config in UNIVERSE.items():
            with self.subTest(market=market):
                symbols = config["symbols"]
                self.assertGreaterEqual(len(symbols), 8)
                self.assertEqual(len(symbols), len(set(symbols)))
                self.assertTrue(config["benchmark"])
                self.assertNotIn(config["benchmark"], symbols)
                self.assertTrue(config["tz"])
                all_symbols.extend(symbols)
        self.assertEqual(len(all_symbols), len(set(all_symbols)))
        self.assertIn("EBP.WA", UNIVERSE["GPW"]["symbols"])
        self.assertNotIn("SPL.WA", UNIVERSE["GPW"]["symbols"])



class BroadCoverageCandidateQueueTests(unittest.TestCase):
    def test_only_fresh_high_score_candidates_are_rotated_into_daily_ml_queue(self):
        from market_worker import load_coverage_candidates
        now = datetime(2026, 12, 29, 12, 0, tzinfo=timezone.utc)
        snapshot = {
            "generated_at": now.isoformat(),
            "markets": {
                "USA": {
                    "fresh_quotes": 90, "scope_complete": True,
                    "top_candidates": [
                        {"ticker": "AAA", "direction": "LONG", "score": 5},
                        {"ticker": "BBB", "direction": "SHORT", "score": 4},
                        {"ticker": "CCC", "direction": "LONG", "score": 3},
                        {"ticker": "AAA", "direction": "LONG", "score": 5},
                    ],
                },
                "Europa": {
                    "fresh_quotes": 50, "scope_complete": False,
                    "top_candidates": [{"ticker": "SAP.DE", "direction": "LONG", "score": 5}],
                },
            },
        }
        with tempfile.TemporaryDirectory() as directory:
            path = f"{directory}/coverage.json"
            with open(path, "w", encoding="utf-8") as handle:
                json.dump(snapshot, handle)
            result = load_coverage_candidates(path, now_utc=now, per_market=4)
        self.assertEqual(set(result), {"USA", "Europa"})
        self.assertEqual(set(result["USA"]), {"AAA", "BBB"})
        self.assertEqual(result["Europa"], ["SAP.DE"])

    def test_candidate_queue_rejects_unbounded_rotation_and_snapshot_age(self):
        from market_worker import load_coverage_candidates
        now = datetime(2026, 12, 29, 12, 0, tzinfo=timezone.utc)
        snapshot = {
            "generated_at": now.isoformat(),
            "markets": {"USA": {
                "fresh_quotes": 90, "scope_complete": True,
                "top_candidates": [{"ticker": "AAA", "direction": "LONG", "score": 5}],
            }},
        }
        with tempfile.TemporaryDirectory() as directory:
            path = f"{directory}/coverage.json"
            with open(path, "w", encoding="utf-8") as handle:
                json.dump(snapshot, handle)
            self.assertEqual(load_coverage_candidates(path, now_utc=now, per_market=21), {})
            self.assertEqual(load_coverage_candidates(path, now_utc=now, per_market=True), {})
            self.assertEqual(load_coverage_candidates(path, now_utc=now, max_age_hours=169), {})
            self.assertEqual(load_coverage_candidates(path, now_utc=now, max_age_hours=float("inf")), {})

    def test_stale_coverage_snapshot_is_ignored(self):
        from market_worker import load_coverage_candidates
        now = datetime(2026, 12, 29, 12, 0, tzinfo=timezone.utc)
        snapshot = {
            "generated_at": (now - timedelta(days=4)).isoformat(),
            "markets": {"USA": {
                "fresh_quotes": 90, "scope_complete": True,
                "top_candidates": [{"ticker": "AAA", "direction": "LONG", "score": 5}],
            }},
        }
        with tempfile.TemporaryDirectory() as directory:
            path = f"{directory}/coverage.json"
            with open(path, "w", encoding="utf-8") as handle:
                json.dump(snapshot, handle)
            result = load_coverage_candidates(path, now_utc=now)
        self.assertEqual(result, {})


class YahooDownloadRetryTests(unittest.TestCase):
    def test_download_retries_after_empty_provider_response(self):
        from unittest.mock import patch
        from market_worker import download_yahoo_history

        good = pd.DataFrame({"Close": [100.0]})
        with patch("market_worker.yf.download", side_effect=[pd.DataFrame(), good]) as download, \
             patch("market_worker.time_module.sleep") as wait:
            result = download_yahoo_history("AAPL", retries=1)
        self.assertEqual(float(result["Close"].iloc[0]), 100.0)
        self.assertEqual(download.call_count, 2)
        wait.assert_called_once_with(1.0)

    def test_download_retries_transient_exceptions_then_raises(self):
        from unittest.mock import patch
        from market_worker import download_yahoo_history

        with patch("market_worker.yf.download", side_effect=TimeoutError("temporary")) as download, \
             patch("market_worker.time_module.sleep") as wait:
            with self.assertRaisesRegex(RuntimeError, "AAPL"):
                download_yahoo_history("AAPL", retries=2)
        self.assertEqual(download.call_count, 3)
        self.assertEqual(wait.call_count, 2)

    def test_download_rejects_unsafe_retry_configuration(self):
        from market_worker import download_yahoo_history

        for kwargs in ({"retries": -1}, {"retries": 5}, {"retries": True},
                       {"timeout": 0}, {"timeout": 61}, {"symbol": " "}):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    download_yahoo_history(**({"symbol": "AAPL"} | kwargs))


class ModelDiagnosticsPersistenceTests(unittest.TestCase):
    def test_snapshot_keeps_all_model_validation_layers(self):
        from market_worker import model_diagnostics_snapshot

        result = {
            "quality_tier": "B_OBSERWACJA",
            "quality_gate_passed": False,
            "validation_balanced_accuracy": 0.53,
            "validation_brier": 0.21,
            "baseline_balanced_accuracy": 0.50,
            "baseline_brier": 0.24,
            "training_rows": 400,
            "validation_rows": 120,
            "validation_folds": 3,
            "model_comparison": {"status": "ok", "challenger_is_diagnostic_only": True},
            "fold_stability": {"random_forest_balanced_accuracy_worst": 0.51},
            "hyperparameter_shadow": {"diagnostic_only": True, "promotion_allowed": False},
            "oos_predictions": [{"signal_date": "2026-01-01", "probability_up": 0.6}],
            "internal_debug": "must not be persisted",
        }
        snapshot = model_diagnostics_snapshot(result)
        self.assertEqual(snapshot["quality_tier"], "B_OBSERWACJA")
        self.assertEqual(snapshot["model_comparison"]["status"], "ok")
        self.assertEqual(snapshot["fold_stability"]["random_forest_balanced_accuracy_worst"], 0.51)
        self.assertFalse(snapshot["hyperparameter_shadow"]["promotion_allowed"])
        self.assertNotIn("oos_predictions", snapshot)
        self.assertNotIn("internal_debug", snapshot)

    def test_snapshot_handles_invalid_result_without_crashing(self):
        from market_worker import model_diagnostics_snapshot
        self.assertEqual(model_diagnostics_snapshot(None), {})
        self.assertEqual(model_diagnostics_snapshot([]), {})




class MarketHistoryQualityTests(unittest.TestCase):
    def test_normalize_history_sorts_and_deduplicates_sessions(self):
        raw = pd.DataFrame(
            {"Close": [101.0, 100.0, 102.0, float("nan"), -1.0],
             "Volume": [1000, 900, 1100, 500, 300]},
            index=pd.to_datetime([
                "2026-12-24", "2026-12-23", "2026-12-24",
                "2026-12-22", "2026-12-21",
            ]),
        )
        result = normalize_history(raw, "AAPL")
        self.assertEqual(len(result), 2)
        self.assertTrue(result["Date"].is_monotonic_increasing)
        self.assertEqual(float(result.iloc[-1]["Close"]), 102.0)
        self.assertEqual(result["Date"].nunique(), 2)

    def test_normalize_history_drops_only_isolated_incoherent_ohlc_rows(self):
        dates = pd.date_range("2026-01-01", periods=80, tz="UTC")
        raw = pd.DataFrame({
            "Open": [10.0] * 80, "High": [11.0] * 80,
            "Low": [9.0] * 80, "Close": [10.5] * 80,
            "Volume": [1000] * 80,
        }, index=dates)
        raw.loc[dates[20], "High"] = 8.0
        raw.loc[dates[55], "Low"] = 12.0
        result = normalize_history(raw, "TEST")
        self.assertEqual(len(result), 78)
        self.assertEqual(result.attrs["dropped_invalid_ohlc_rows"], 2)
        self.assertTrue(validate_signal_history(result)["valid"])

    def test_normalize_history_does_not_hide_widespread_ohlc_corruption(self):
        dates = pd.date_range("2026-01-01", periods=80, tz="UTC")
        raw = pd.DataFrame({
            "Open": [10.0] * 80, "High": [11.0] * 80,
            "Low": [9.0] * 80, "Close": [10.5] * 80,
            "Volume": [1000] * 80,
        }, index=dates)
        raw.loc[dates[:5], "High"] = 8.0
        result = normalize_history(raw, "TEST")
        self.assertEqual(len(result), 80)
        self.assertEqual(result.attrs["dropped_invalid_ohlc_rows"], 0)
        self.assertFalse(validate_signal_history(result)["valid"])

    def test_freshness_accepts_recent_daily_bar(self):
        now = datetime(2026, 12, 27, 12, tzinfo=timezone.utc)
        hist = pd.DataFrame({"Date": [pd.Timestamp("2026-12-24", tz="UTC")]})
        self.assertTrue(history_is_fresh(hist, now_utc=now))

    def test_freshness_rejects_stale_missing_and_future_bars(self):
        now = datetime(2026, 12, 27, 12, tzinfo=timezone.utc)
        stale = pd.DataFrame({"Date": [pd.Timestamp("2026-12-10", tz="UTC")]})
        future = pd.DataFrame({"Date": [pd.Timestamp("2026-12-28", tz="UTC")]})
        self.assertFalse(history_is_fresh(stale, now_utc=now))
        self.assertFalse(history_is_fresh(future, now_utc=now))
        self.assertFalse(history_is_fresh(pd.DataFrame(), now_utc=now))

    def test_freshness_rejects_invalid_age_limit(self):
        now = datetime(2026, 12, 27, 12, tzinfo=timezone.utc)
        hist = pd.DataFrame({"Date": [pd.Timestamp("2026-12-24", tz="UTC")]})
        self.assertFalse(history_is_fresh(hist, now_utc=now, max_age_days=-1))

    def test_signal_history_requires_complete_ohlcv(self):
        valid = pd.DataFrame({
            "Open": [100.0] * 6, "High": [102.0] * 6,
            "Low": [99.0] * 6, "Close": [101.0] * 6,
            "Volume": [1000] * 6,
        })
        self.assertTrue(validate_signal_history(valid)["valid"])
        self.assertFalse(validate_signal_history(valid.drop(columns=["Volume"]))["valid"])

    def test_signal_history_rejects_impossible_ohlc_and_bad_volume(self):
        invalid_range = pd.DataFrame({
            "Open": [100.0] * 6, "High": [98.0] * 6,
            "Low": [99.0] * 6, "Close": [100.0] * 6,
            "Volume": [1000] * 6,
        })
        negative_volume = invalid_range.copy()
        negative_volume["High"] = 102.0
        negative_volume["Volume"] = 1000
        negative_volume.loc[2, "Volume"] = -1
        self.assertFalse(validate_signal_history(invalid_range)["valid"])
        self.assertFalse(validate_signal_history(negative_volume)["valid"])


class ExchangeCalendarScanWindowTests(unittest.TestCase):
    def test_japanese_exchange_holiday_does_not_open_scan_window(self):
        import exchange_calendars

        calendar = Mock()
        calendar.is_session.return_value = False
        with patch.object(exchange_calendars, "get_calendar", return_value=calendar):
            now = datetime(2026, 12, 31, 9, 0, tzinfo=timezone.utc)
            self.assertFalse(market_scan_window("Japonia", now))
        calendar.session_close.assert_not_called()

    def test_scan_window_uses_official_session_close_plus_settlement_buffer(self):
        import exchange_calendars

        calendar = Mock()
        calendar.is_session.return_value = True
        calendar.session_close.return_value = pd.Timestamp("2026-12-30 06:30:00", tz="UTC")
        with patch.object(exchange_calendars, "get_calendar", return_value=calendar):
            before_buffer = datetime(2026, 12, 30, 6, 34, tzinfo=timezone.utc)
            after_buffer = datetime(2026, 12, 30, 6, 36, tzinfo=timezone.utc)
            self.assertFalse(market_scan_window("Japonia", before_buffer))
            self.assertTrue(market_scan_window("Japonia", after_buffer))

    def test_europe_scan_window_accepts_any_configured_open_venue(self):
        import exchange_calendars

        def calendar_for(name):
            calendar = Mock()
            calendar.is_session.return_value = name == "XLON"
            calendar.session_close.return_value = pd.Timestamp("2026-12-30 16:30:00", tz="UTC")
            return calendar

        with patch.object(exchange_calendars, "get_calendar", side_effect=calendar_for):
            now = datetime(2026, 12, 30, 17, 0, tzinfo=timezone.utc)
            self.assertTrue(market_scan_window("Europa", now))


if __name__ == "__main__":
    unittest.main(verbosity=2)


class MaturedForecastEvaluationTests(unittest.TestCase):
    def _history(self, sessions=10, final_close=101.0):
        closes = [100.0] * sessions
        closes[-1] = final_close
        return pd.DataFrame({
            "Date": pd.bdate_range("2026-01-05", periods=sessions, tz="UTC"),
            "Close": closes,
        })

    def _forecast(self, **overrides):
        item = {
            "source": "ML Agent", "ticker": "AAPL", "status": "Oczekuje",
            "created": "2026-01-02T18:00:00Z", "entry_price": 100.0,
            "probability_up": 0.8, "horizon": 10,
        }
        item.update(overrides)
        return item

    def test_scores_only_after_full_configured_horizon(self):
        forecast = self._forecast()
        self.assertFalse(evaluate_matured([forecast], "AAPL", self._history(9)))
        self.assertEqual(forecast["status"], "Oczekuje")
        self.assertTrue(evaluate_matured([forecast], "AAPL", self._history(10, 101.0)))
        self.assertEqual(forecast["status"], "Trafna")
        self.assertEqual(forecast["ml_target"], 1)

    def test_rejects_missing_or_invalid_probability_instead_of_defaulting(self):
        for probability in (None, float("nan"), float("inf"), -0.1, 1.1):
            forecast = self._forecast(probability_up=probability)
            self.assertFalse(evaluate_matured([forecast], "AAPL", self._history()))
            self.assertEqual(forecast["status"], "Oczekuje")

    def test_uses_forecast_horizon_and_skips_malformed_horizon(self):
        forecast = self._forecast(horizon=5)
        self.assertTrue(evaluate_matured([forecast], "AAPL", self._history(10, 101.0)))
        malformed = self._forecast(horizon=2.5)
        self.assertFalse(evaluate_matured([malformed], "AAPL", self._history()))
        self.assertEqual(malformed["status"], "Oczekuje")

    def test_rejects_unsorted_or_duplicate_history_before_scoring(self):
        forecast = self._forecast()
        history = self._history()
        history.loc[1, "Date"] = history.loc[0, "Date"]
        self.assertFalse(evaluate_matured([forecast], "AAPL", history))
        self.assertEqual(forecast["status"], "Oczekuje")

class MarketWorkerHardeningTests(unittest.TestCase):
    def _forecast(self, **overrides):
        item = {"source":"ML Agent","ticker":"AAPL","status":"Oczekuje",
                "created":"2026-01-02T18:00:00Z","entry_price":100.0,
                "probability_up":0.8,"horizon":10}
        item.update(overrides)
        return item

    def _history(self, sessions=10):
        return pd.DataFrame({"Date":pd.bdate_range("2026-01-05",periods=sessions,tz="UTC"),
                             "Close":[100.0]*sessions})

    def test_normalize_rejects_missing_close_column(self):
        raw=pd.DataFrame({"Open":[1.0]},index=pd.to_datetime(["2026-01-01"]))
        self.assertTrue(normalize_history(raw,"AAPL").empty)

    def test_normalize_rejects_non_dataframe_input(self):
        self.assertTrue(normalize_history({"Close":[1]},"AAPL").empty)

    def test_normalize_rejects_multiindex_for_another_symbol(self):
        cols=pd.MultiIndex.from_product([["MSFT"],["Close","Volume"]])
        raw=pd.DataFrame([[100,10]],columns=cols,index=pd.to_datetime(["2026-01-01"]))
        self.assertTrue(normalize_history(raw,"AAPL").empty)

    def test_freshness_rejects_boolean_age_limit(self):
        self.assertFalse(history_is_fresh(self._history(),max_age_days=True))

    def test_freshness_rejects_fractional_age_limit(self):
        self.assertFalse(history_is_fresh(self._history(),max_age_days=2.5))

    def test_freshness_rejects_string_age_limit(self):
        self.assertFalse(history_is_fresh(self._history(),max_age_days="bad"))

    def test_freshness_rejects_nat_inside_history(self):
        hist=self._history(); hist.loc[0,"Date"]=pd.NaT
        self.assertFalse(history_is_fresh(hist))

    def test_freshness_rejects_duplicate_sessions(self):
        hist=self._history(); hist.loc[1,"Date"]=hist.loc[0,"Date"]
        self.assertFalse(history_is_fresh(hist))

    def test_freshness_rejects_out_of_order_sessions(self):
        hist=self._history(); hist.loc[1,"Date"]=pd.Timestamp("2026-01-08",tz="UTC")
        self.assertFalse(history_is_fresh(hist))

    def test_market_is_open_returns_false_for_unknown_market(self):
        self.assertFalse(market_is_open("UNKNOWN",datetime(2026,12,28,12,tzinfo=timezone.utc)))

    def test_market_is_open_treats_naive_datetime_as_utc(self):
        naive=datetime(2026,12,28,10,0); aware=naive.replace(tzinfo=timezone.utc)
        self.assertEqual(market_is_open("USA",naive),market_is_open("USA",aware))

    def test_evaluate_matured_skips_non_dictionary_entries(self):
        forecast=self._forecast()
        self.assertTrue(evaluate_matured([None,"bad",forecast],"AAPL",self._history()))
        self.assertEqual(forecast["status"],"Nietrafna")

    def test_evaluate_matured_rejects_non_list_forecasts(self):
        self.assertFalse(evaluate_matured({"ticker":"AAPL"},"AAPL",self._history()))

    def test_evaluate_matured_rejects_forecast_created_after_last_bar(self):
        forecast=self._forecast(created="2026-02-01T00:00:00Z")
        self.assertFalse(evaluate_matured([forecast],"AAPL",self._history()))
        self.assertEqual(forecast["status"],"Oczekuje")

    def test_evaluate_matured_rejects_malformed_created_timestamp(self):
        forecast=self._forecast(created="not-a-date")
        self.assertFalse(evaluate_matured([forecast],"AAPL",self._history()))

    def test_evaluate_matured_rejects_zero_entry_price(self):
        self.assertFalse(evaluate_matured([self._forecast(entry_price=0)],"AAPL",self._history()))

    def test_evaluate_matured_rejects_negative_entry_price(self):
        self.assertFalse(evaluate_matured([self._forecast(entry_price=-10)],"AAPL",self._history()))

    def test_evaluate_matured_rejects_boolean_horizon(self):
        self.assertFalse(evaluate_matured([self._forecast(horizon=True)],"AAPL",self._history()))

    def test_evaluate_matured_ignores_other_tickers_and_sources(self):
        other=self._forecast(ticker="MSFT"); manual=self._forecast(source="Ręczna")
        self.assertFalse(evaluate_matured([other,manual],"AAPL",self._history()))
        self.assertEqual(other["status"],"Oczekuje")
        self.assertEqual(manual["status"],"Oczekuje")

    def test_safe_duplicate_detection_ignores_malformed_records(self):
        from market_worker import has_forecast_for_session
        forecasts=[None,{"ticker":"AAPL","horizon":"bad"},self._forecast()]
        self.assertTrue(has_forecast_for_session(forecasts,"AAPL","2026-01-02",10))

    def test_safe_duplicate_detection_requires_matching_ticker_date_and_horizon(self):
        from market_worker import has_forecast_for_session
        forecasts=[self._forecast()]
        self.assertFalse(has_forecast_for_session(forecasts,"MSFT","2026-01-02",10))
        self.assertFalse(has_forecast_for_session(forecasts,"AAPL","2026-01-03",10))
        self.assertFalse(has_forecast_for_session(forecasts,"AAPL","2026-01-02",5))

    def test_safe_duplicate_detection_rejects_invalid_horizon(self):
        from market_worker import has_forecast_for_session
        self.assertFalse(has_forecast_for_session([self._forecast()],"AAPL","2026-01-02",True))



class NextSessionOpenForecastTests(unittest.TestCase):
    def test_enters_next_open_and_exits_after_horizon_sessions(self):
        dates = pd.bdate_range("2026-01-05", periods=12, tz="UTC")
        history = pd.DataFrame({
            "Date": dates,
            "Open": [100.0, 101.0, 102.0, 103.0, 104.0, 105.0, 106.0, 107.0, 108.0, 109.0, 110.0, 111.0],
            "Close": [100.5, 101.5, 102.5, 103.5, 104.5, 105.5, 106.5, 107.5, 108.5, 109.5, 110.5, 111.5],
        })
        forecast = {
            "source": "ML Agent", "ticker": "AAPL", "status": "Oczekuje",
            "created": "2026-01-05T18:00:00Z", "signal_date": dates[0].isoformat(),
            "entry_mode": "next_session_open", "entry_reference_price": 100.5,
            "entry_price": None, "probability_up": 0.8, "horizon": 5,
        }
        self.assertTrue(evaluate_matured([forecast], "AAPL", history))
        self.assertEqual(forecast["entry_price"], 101.0)
        self.assertEqual(forecast["entry_date"], dates[1].isoformat())
        self.assertEqual(forecast["exit_date"], dates[5].isoformat())
        self.assertEqual(forecast["exit_price"], 105.5)
        self.assertAlmostEqual(forecast["result_pct"], (105.5 / 101.0 - 1) * 100, places=3)

    def test_waits_until_full_horizon_from_entry_session(self):
        dates = pd.bdate_range("2026-01-05", periods=5, tz="UTC")
        history = pd.DataFrame({"Date": dates, "Open": [100.0] * 5, "Close": [101.0] * 5})
        forecast = {
            "source": "ML Agent", "ticker": "AAPL", "status": "Oczekuje",
            "created": "2026-01-05T18:00:00Z", "signal_date": dates[0].isoformat(),
            "entry_mode": "next_session_open", "entry_price": None,
            "probability_up": 0.8, "horizon": 5,
        }
        self.assertFalse(evaluate_matured([forecast], "AAPL", history))
        self.assertEqual(forecast["status"], "Oczekuje")

    def test_rejects_missing_next_open_without_scoring(self):
        dates = pd.bdate_range("2026-01-05", periods=6, tz="UTC")
        history = pd.DataFrame({"Date": dates, "Open": [100.0] * 6, "Close": [101.0] * 6})
        history.loc[1, "Open"] = float("nan")
        forecast = {
            "source": "ML Agent", "ticker": "AAPL", "status": "Oczekuje",
            "created": "2026-01-05T18:00:00Z", "signal_date": dates[0].isoformat(),
            "entry_mode": "next_session_open", "entry_price": None,
            "probability_up": 0.8, "horizon": 5,
        }
        self.assertFalse(evaluate_matured([forecast], "AAPL", history))
        self.assertEqual(forecast["status"], "Oczekuje")


class ForecastEvaluationInputHardeningTests(unittest.TestCase):
    def _forecast(self, **overrides):
        dates = pd.bdate_range("2026-02-02", periods=7, tz="UTC")
        item = {
            "source": "ML Agent", "ticker": "AAPL", "status": "Oczekuje",
            "created": "2026-02-02T18:00:00Z", "signal_date": dates[0].isoformat(),
            "entry_mode": "next_session_open", "entry_price": None,
            "probability_up": 0.8, "horizon": 5,
        }
        item.update(overrides)
        history = pd.DataFrame({
            "Date": dates, "Open": [100.0] * len(dates), "Close": [101.0] * len(dates)
        })
        return item, history

    def test_rejects_boolean_probability(self):
        item, history = self._forecast(probability_up=True)
        self.assertFalse(evaluate_matured([item], "AAPL", history))
        self.assertEqual(item["status"], "Oczekuje")

    def test_rejects_unknown_entry_mode(self):
        item, history = self._forecast(entry_mode="future_close")
        self.assertFalse(evaluate_matured([item], "AAPL", history))
        self.assertEqual(item["status"], "Oczekuje")

    def test_rejects_invalid_signal_date(self):
        item, history = self._forecast(signal_date="not-a-date")
        self.assertFalse(evaluate_matured([item], "AAPL", history))
        self.assertEqual(item["status"], "Oczekuje")

    def test_rejects_future_signal_date(self):
        item, history = self._forecast(signal_date="2027-01-01T00:00:00Z")
        self.assertFalse(evaluate_matured([item], "AAPL", history))
        self.assertEqual(item["status"], "Oczekuje")

    def test_rejects_non_dataframe_and_duplicate_columns(self):
        item, history = self._forecast()
        self.assertFalse(evaluate_matured([item], "AAPL", None))
        duplicate = pd.concat([history, history[["Close"]]], axis=1)
        self.assertFalse(evaluate_matured([item], "AAPL", duplicate))
        self.assertEqual(item["status"], "Oczekuje")

    def test_rejects_non_list_forecasts_and_ignores_other_tickers(self):
        item, history = self._forecast()
        self.assertFalse(evaluate_matured({}, "AAPL", history))
        self.assertFalse(evaluate_matured([item], "MSFT", history))
        self.assertEqual(item["status"], "Oczekuje")

    def test_does_not_rescore_completed_forecast(self):
        item, history = self._forecast(status="Trafna")
        self.assertFalse(evaluate_matured([item], "AAPL", history))

    def test_ticker_matching_is_case_and_whitespace_insensitive(self):
        item, history = self._forecast(ticker=" aapl ")
        self.assertTrue(evaluate_matured([item], "AAPL", history))
        self.assertEqual(item["status"], "Trafna")


class MarketClosedEvaluationSchedulingTests(unittest.TestCase):
    def test_worker_evaluates_matured_forecasts_even_when_all_markets_closed(self):
        import inspect
        import market_worker
        source = inspect.getsource(market_worker.run)
        self.assertIn("for market in UNIVERSE:", source)
        self.assertIn("if evaluate_matured(forecasts, symbol, hist):", source)
        self.assertIn("if not market_scan_window(market, ticker=symbol) or not has_current_session_bar(hist, market, ticker=symbol):", source)
        self.assertNotIn("if not active:\n", source)


class ForecastSessionDeduplicationTests(unittest.TestCase):
    def test_deduplicates_by_signal_session_not_utc_creation_day(self):
        from market_worker import has_forecast_for_session
        forecasts = [{
            "source": "ML Agent", "ticker": "AAPL",
            "created": "2026-12-28T00:30:00Z",
            "signal_date": "2026-12-27T21:00:00Z",
            "horizon": 10,
        }]
        self.assertTrue(has_forecast_for_session(forecasts, "AAPL", "2026-12-27", 10))
        self.assertFalse(has_forecast_for_session(forecasts, "AAPL", "2026-12-28", 10))

    def test_legacy_forecast_falls_back_to_creation_date(self):
        from market_worker import has_forecast_for_session
        forecasts = [{
            "source": "ML Agent", "ticker": "AAPL",
            "created": "2026-12-27T18:00:00Z", "horizon": 10,
        }]
        self.assertTrue(has_forecast_for_session(forecasts, "AAPL", "2026-12-27", 10))


class CurrentExchangeSessionBarTests(unittest.TestCase):
    def test_requires_bar_on_exchange_local_date(self):
        from market_worker import has_current_session_bar
        now = datetime(2026, 12, 28, 12, 0, tzinfo=timezone.utc)
        today_bar = pd.DataFrame({"Date": [pd.Timestamp("2026-12-28T00:00:00Z")]})
        previous_bar = pd.DataFrame({"Date": [pd.Timestamp("2026-12-24T00:00:00Z")]})
        self.assertTrue(has_current_session_bar(today_bar, "GPW", now))
        self.assertFalse(has_current_session_bar(previous_bar, "GPW", now))

    def test_rejects_unknown_market_and_invalid_history(self):
        from market_worker import has_current_session_bar
        now = datetime(2026, 12, 28, 12, 0, tzinfo=timezone.utc)
        today_bar = pd.DataFrame({"Date": [pd.Timestamp("2026-12-28T00:00:00Z")]})
        self.assertFalse(has_current_session_bar(today_bar, "UNKNOWN", now))
        self.assertFalse(has_current_session_bar(pd.DataFrame(), "GPW", now))
        self.assertFalse(has_current_session_bar(pd.DataFrame({"Date": ["bad"]}), "GPW", now))


class ForecastUtcDateBoundaryTests(unittest.TestCase):
    def test_next_open_scoring_uses_signal_session_not_utc_created_date(self):
        dates = pd.bdate_range("2026-12-24", periods=7, tz="UTC")
        history = pd.DataFrame({
            "Date": dates, "Open": [100.0] * 7, "Close": [101.0] * 7,
        })
        forecast = {
            "source": "ML Agent", "ticker": "AAPL", "status": "Oczekuje",
            # UTC timestamp crosses into the next calendar date, but the
            # signal was generated from the prior exchange session.
            "created": "2026-12-25T00:30:00Z",
            "signal_date": dates[0].isoformat(),
            "entry_mode": "next_session_open", "entry_price": None,
            "probability_up": 0.8, "horizon": 5,
        }
        self.assertTrue(evaluate_matured([forecast], "AAPL", history))
        self.assertEqual(forecast["entry_price"], 100.0)
        self.assertEqual(forecast["status"], "Trafna")


class ForecastEvaluationIndexRobustnessTests(unittest.TestCase):
    def test_scoring_does_not_depend_on_unique_dataframe_index(self):
        dates = pd.bdate_range("2026-03-02", periods=7, tz="UTC")
        history = pd.DataFrame({
            "Date": dates, "Open": [100.0] * 7, "Close": [101.0] * 7,
        }, index=[0, 0, 1, 1, 2, 2, 3])
        forecast = {
            "source": "ML Agent", "ticker": "AAPL", "status": "Oczekuje",
            "created": "2026-03-02T18:00:00Z",
            "signal_date": dates[0].isoformat(),
            "entry_mode": "next_session_open", "entry_price": None,
            "probability_up": 0.8, "horizon": 5,
        }
        self.assertTrue(evaluate_matured([forecast], "AAPL", history))
        self.assertEqual(forecast["entry_date"], dates[1].isoformat())


class MarketHistoryTypeAndSchemaTests(unittest.TestCase):
    def test_freshness_and_validation_reject_non_dataframe_inputs(self):
        self.assertFalse(history_is_fresh([{"Date": "2026-12-28"}]))
        self.assertFalse(validate_signal_history([{"Close": 100}] )["valid"])

    def test_freshness_and_validation_reject_duplicate_columns(self):
        duplicate = pd.DataFrame([[100, 101]], columns=["Date", "Date"])
        self.assertFalse(history_is_fresh(duplicate))
        self.assertFalse(validate_signal_history(duplicate)["valid"])

    def test_normalize_rejects_case_colliding_duplicate_columns(self):
        raw = pd.DataFrame(
            [[100.0, 101.0]], columns=["Close", "close"],
            index=pd.to_datetime(["2026-12-28"]),
        )
        self.assertTrue(normalize_history(raw, "AAPL").empty)

    def test_current_session_guard_rejects_non_dataframe(self):
        from market_worker import has_current_session_bar
        now = datetime(2026, 12, 28, 12, 0, tzinfo=timezone.utc)
        self.assertFalse(has_current_session_bar([{"Date": "2026-12-28"}], "GPW", now))


class FreshFxRateTests(unittest.TestCase):
    def test_accepts_recent_dated_fx_close(self):
        from market_worker import latest_fresh_fx_rate
        frame = pd.DataFrame(
            {"Close": [4.01, 4.02]},
            index=pd.to_datetime(["2026-12-24", "2026-12-28"], utc=True),
        )
        self.assertAlmostEqual(
            latest_fresh_fx_rate(frame, as_of="2026-12-28T15:00:00Z"), 4.02
        )

    def test_rejects_stale_undated_and_future_fx_quotes(self):
        from market_worker import latest_fresh_fx_rate
        stale = pd.DataFrame(
            {"Close": [4.0]},
            index=pd.to_datetime(["2026-12-20"], utc=True),
        )
        undated = pd.DataFrame({"Close": [4.0]})
        future = pd.DataFrame(
            {"Close": [4.0]},
            index=pd.to_datetime(["2026-12-29"], utc=True),
        )
        cutoff = "2026-12-28T15:00:00Z"
        self.assertIsNone(latest_fresh_fx_rate(stale, as_of=cutoff, max_age_days=5))
        self.assertIsNone(latest_fresh_fx_rate(undated, as_of=cutoff))
        self.assertIsNone(latest_fresh_fx_rate(future, as_of=cutoff))


class SummerDstScanWindowTests(unittest.TestCase):
    def test_scanner_windows_follow_summer_dst_offsets(self):
        from market_worker import market_scan_window
        self.assertTrue(market_scan_window("USA", datetime(2026, 7, 6, 20, 15, tzinfo=timezone.utc)))
        self.assertTrue(market_scan_window("GPW", datetime(2026, 7, 6, 15, 15, tzinfo=timezone.utc)))
        self.assertTrue(market_scan_window("Europa", datetime(2026, 7, 6, 15, 45, tzinfo=timezone.utc)))
        self.assertTrue(market_scan_window("Japonia", datetime(2026, 7, 6, 6, 45, tzinfo=timezone.utc)))


class ScannerWorkloadControlTests(unittest.TestCase):
    def test_closed_markets_only_download_tickers_with_pending_forecasts(self):
        import inspect
        import market_worker
        source = inspect.getsource(market_worker.run)
        self.assertIn("pending_tickers = {", source)
        self.assertIn("coverage_candidates.get(market, [])", source)
        self.assertIn("symbols_to_scan = sorted(pending_market_symbols[market] | {", source)
        self.assertIn("if not market_active and not symbols_to_scan:", source)
        self.assertIn("if market_active and benchmark_symbol:", source)

    def test_market_data_downloads_have_finite_timeout(self):
        import inspect
        import market_worker
        source = inspect.getsource(market_worker.download_yahoo_history)
        self.assertIn("timeout: int = 20", source)
        self.assertIn("timeout=timeout_value", source)
        self.assertIn("timeout_value < 1 or timeout_value > 60", source)


class SupabaseOptimisticConcurrencyTests(unittest.TestCase):
    def test_worker_patch_uses_expected_updated_at_and_checks_returned_row(self):
        from unittest.mock import Mock, patch
        from market_worker import save_forecasts
        response = Mock()
        response.raise_for_status.return_value = None
        response.json.return_value = [{"id": 1}]
        with patch("market_worker.requests.patch", return_value=response) as request:
            save_forecasts("https://example.supabase.co", "secret", [], 
                           expected_updated_at="2026-12-27T10:00:00+00:00")
        self.assertEqual(request.call_args.kwargs["params"]["updated_at"],
                         "eq.2026-12-27T10:00:00+00:00")
        self.assertEqual(request.call_args.kwargs["headers"]["Prefer"], "return=representation")

    def test_worker_detects_concurrent_write_instead_of_silent_overwrite(self):
        from unittest.mock import Mock, patch
        from market_worker import save_forecasts
        response = Mock()
        response.raise_for_status.return_value = None
        response.json.return_value = []
        with patch("market_worker.requests.patch", return_value=response):
            with self.assertRaises(RuntimeError):
                save_forecasts("https://example.supabase.co", "secret", [],
                               expected_updated_at="2026-12-27T10:00:00+00:00")


class SupabaseStateRevisionValidationTests(unittest.TestCase):
    def test_worker_refuses_to_save_without_expected_revision(self):
        from market_worker import save_forecasts
        with self.assertRaises(RuntimeError):
            save_forecasts("https://example.supabase.co", "secret", [], None)

    def test_worker_state_loader_rejects_non_list_response(self):
        from unittest.mock import Mock, patch
        from market_worker import load_forecast_state
        response = Mock()
        response.raise_for_status.return_value = None
        response.json.return_value = {"forecasts": []}
        with patch("market_worker.requests.get", return_value=response):
            with self.assertRaises(RuntimeError):
                load_forecast_state("https://example.supabase.co", "secret")

    def test_worker_state_loader_requires_revision(self):
        from unittest.mock import Mock, patch
        from market_worker import load_forecast_state
        response = Mock()
        response.raise_for_status.return_value = None
        response.json.return_value = [{"forecasts": []}]
        with patch("market_worker.requests.get", return_value=response):
            with self.assertRaises(RuntimeError):
                load_forecast_state("https://example.supabase.co", "secret")


class ExchangeLocalDateNormalizationTests(unittest.TestCase):
    def test_timezone_aware_tokyo_daily_bars_keep_exchange_session_date(self):
        dates = pd.date_range("2026-12-28", periods=1, freq="D", tz="Asia/Tokyo")
        raw = pd.DataFrame({
            "Open": [100.0], "High": [102.0],
            "Low": [99.0], "Close": [101.0],
            "Volume": [1000],
        }, index=dates)
        normalized = normalize_history(raw, "8031.T")
        self.assertEqual(normalized.iloc[0]["Date"].date().isoformat(), "2026-12-28")
        from market_worker import has_current_session_bar
        now = datetime(2026, 12, 28, 1, 0, tzinfo=timezone.utc)
        self.assertTrue(has_current_session_bar(normalized, "Japonia", now))

    def test_timezone_aware_new_york_daily_bars_keep_exchange_session_date(self):
        dates = pd.date_range("2026-12-28", periods=1, freq="D", tz="America/New_York")
        raw = pd.DataFrame({
            "Open": [100.0], "High": [102.0],
            "Low": [99.0], "Close": [101.0],
            "Volume": [1000],
        }, index=dates)
        normalized = normalize_history(raw, "AAPL")
        self.assertEqual(normalized.iloc[0]["Date"].date().isoformat(), "2026-12-28")
        from market_worker import has_current_session_bar
        now = datetime(2026, 12, 28, 15, 0, tzinfo=timezone.utc)
        self.assertTrue(has_current_session_bar(normalized, "USA", now))


class ExchangeSessionHoursTests(unittest.TestCase):
    def test_japan_session_includes_extended_close_and_lunch_break(self):
        from market_worker import market_is_open
        self.assertTrue(market_is_open("Japonia", datetime(2026, 12, 28, 6, 20, tzinfo=timezone.utc)))
        self.assertFalse(market_is_open("Japonia", datetime(2026, 12, 28, 3, 0, tzinfo=timezone.utc)))
        self.assertTrue(market_is_open("Japonia", datetime(2026, 12, 28, 6, 29, tzinfo=timezone.utc)))
        self.assertFalse(market_is_open("Japonia", datetime(2026, 12, 28, 6, 30, tzinfo=timezone.utc)))

    def test_gpw_session_ends_at_1705_local(self):
        from market_worker import market_is_open
        self.assertTrue(market_is_open("GPW", datetime(2026, 12, 28, 16, 4, tzinfo=timezone.utc)))
        self.assertFalse(market_is_open("GPW", datetime(2026, 12, 28, 16, 5, tzinfo=timezone.utc)))


class WarsawDailyWorkReportWindowTests(unittest.TestCase):
    def test_report_window_tracks_cet_and_cest(self):
        from market_worker import is_work_report_window
        self.assertTrue(is_work_report_window(datetime(2026, 12, 28, 14, 0, tzinfo=timezone.utc)))
        self.assertTrue(is_work_report_window(datetime(2026, 7, 6, 13, 0, tzinfo=timezone.utc)))
        self.assertFalse(is_work_report_window(datetime(2026, 12, 28, 13, 0, tzinfo=timezone.utc)))
        self.assertTrue(is_work_report_window(datetime(2026, 7, 6, 14, 0, tzinfo=timezone.utc)))
        self.assertTrue(is_work_report_window(datetime(2026, 12, 28, 16, 30, tzinfo=timezone.utc)))
        self.assertFalse(is_work_report_window(datetime(2026, 12, 28, 13, 59, tzinfo=timezone.utc)))


class DailyWorkReportDeliveryTests(unittest.TestCase):
    def _state(self):
        return {
            "forecasts": [], "updated_at": "2026-12-28T12:00:00+00:00",
            "notification_state": {"work_activity": {"date": "2026-12-28", "runs": 1}},
            "notifications_enabled": True,
        }

    @patch("market_worker.is_work_report_window", return_value=True)
    @patch("market_worker.supabase_config", return_value=("https://db.example", "key"))
    @patch("market_worker.load_forecast_state")
    @patch("market_worker.load_paper_state", return_value=({"cash": 2000, "positions": [], "closed_trades": []}, "rev", True))
    @patch("market_worker.email_settings", return_value={"host": "smtp.example"})
    @patch("market_worker.format_work_report", return_value=("subject", "body"))
    @patch("market_worker.save_forecasts")
    @patch("market_worker.send_email", return_value=(False, "smtp unavailable"))
    def test_failed_delivery_does_not_mark_report_as_sent(
        self, send, save, formatter, settings, paper, load, config, window
    ):
        from market_worker import send_work_report
        load.return_value = self._state()
        with patch("market_worker.time_module.sleep"):
            self.assertEqual(send_work_report(), 1)
        self.assertEqual(send.call_count, 3)
        save.assert_not_called()
        self.assertNotIn("work_report_date", load.return_value["notification_state"])

    @patch("market_worker.is_work_report_window", return_value=True)
    @patch("market_worker.supabase_config", return_value=("https://db.example", "key"))
    @patch("market_worker.load_forecast_state")
    @patch("market_worker.load_paper_state", return_value=({"cash": 2000, "positions": [], "closed_trades": []}, "rev", True))
    @patch("market_worker.email_settings", return_value={"host": "smtp.example"})
    @patch("market_worker.format_work_report", return_value=("subject", "body"))
    @patch("market_worker.save_forecasts")
    @patch("market_worker.send_email", side_effect=[(False, "temporary"), (True, "sent")])
    def test_successful_delivery_is_marked_only_after_smtp_accepts(
        self, send, save, formatter, settings, paper, load, config, window
    ):
        from market_worker import send_work_report
        load.return_value = self._state()
        with patch("market_worker.time_module.sleep"):
            self.assertEqual(send_work_report(), 0)
        self.assertEqual(send.call_count, 2)
        save.assert_called_once()
        self.assertEqual(
            save.call_args.kwargs["notification_state"]["work_report_date"],
            datetime.now(timezone.utc).astimezone(ZoneInfo("Europe/Warsaw")).date().isoformat(),
        )


class PostCloseSignalWindowTests(unittest.TestCase):
    def test_scanner_window_starts_after_close_and_allows_late_cron_runs(self):
        from market_worker import market_scan_window
        # Winter local times: NY 16:15, Tokyo 15:45, Warsaw 17:15, Berlin 17:45.
        self.assertTrue(market_scan_window("USA", datetime(2026, 12, 28, 21, 15, tzinfo=timezone.utc)))
        self.assertTrue(market_scan_window("Japonia", datetime(2026, 12, 28, 6, 45, tzinfo=timezone.utc)))
        self.assertTrue(market_scan_window("GPW", datetime(2026, 12, 28, 16, 15, tzinfo=timezone.utc)))
        self.assertTrue(market_scan_window("Europa", datetime(2026, 12, 28, 16, 45, tzinfo=timezone.utc)))
        # A later scheduled run must still scan if the first post-close run was missed.
        self.assertTrue(market_scan_window("USA", datetime(2026, 12, 29, 2, 0, tzinfo=timezone.utc)))
        self.assertFalse(market_scan_window("USA", datetime(2026, 12, 28, 20, 0, tzinfo=timezone.utc)))

    def test_scanner_window_rejects_weekends_and_unknown_markets(self):
        from market_worker import market_scan_window
        self.assertFalse(market_scan_window("USA", datetime(2026, 12, 26, 21, 15, tzinfo=timezone.utc)))
        self.assertFalse(market_scan_window("UNKNOWN", datetime(2026, 12, 28, 21, 15, tzinfo=timezone.utc)))


class SupabaseNotificationStateCompatibilityTests(unittest.TestCase):
    def test_loader_enables_notifications_when_column_exists(self):
        from unittest.mock import Mock, patch
        from market_worker import load_forecast_state
        response = Mock()
        response.status_code = 200
        response.text = ""
        response.raise_for_status.return_value = None
        response.json.return_value = [{
            "forecasts": [], "updated_at": "2026-12-28T00:00:00+00:00",
            "notification_state": {"alert_date": "2026-12-28", "alerts_sent": 1},
        }]
        with patch("market_worker.requests.get", return_value=response):
            state = load_forecast_state("https://example.supabase.co", "secret")
        self.assertTrue(state["notifications_enabled"])
        self.assertEqual(state["notification_state"]["alerts_sent"], 1)

    def test_loader_falls_back_when_notification_migration_is_missing(self):
        from unittest.mock import Mock, patch
        from market_worker import load_forecast_state
        missing = Mock()
        missing.status_code = 400
        missing.text = "column app_state.notification_state does not exist"
        fallback = Mock()
        fallback.status_code = 200
        fallback.text = ""
        fallback.raise_for_status.return_value = None
        fallback.json.return_value = [{
            "forecasts": [], "updated_at": "2026-12-28T00:00:00+00:00",
        }]
        with patch("market_worker.requests.get", side_effect=[missing, fallback]) as request:
            state = load_forecast_state("https://example.supabase.co", "secret")
        self.assertFalse(state["notifications_enabled"])
        self.assertEqual(state["notification_state"]["alerts_sent"], 0)
        self.assertEqual(request.call_count, 2)

    def test_notification_state_is_included_in_compare_and_swap_payload(self):
        from unittest.mock import Mock, patch
        from market_worker import save_forecasts
        response = Mock()
        response.raise_for_status.return_value = None
        response.json.return_value = [{"id": 1}]
        state = {"alert_date": "2026-12-28", "alerts_sent": 2, "daily_report_date": None}
        with patch("market_worker.requests.patch", return_value=response) as request:
            save_forecasts("https://example.supabase.co", "secret", [],
                           "2026-12-28T00:00:00+00:00", notification_state=state)
        self.assertEqual(request.call_args.kwargs["json"]["notification_state"], state)


class AutomatedMarketIntelligenceTests(unittest.TestCase):
    def test_rotating_refresh_updates_only_due_symbols_and_cursor(self):
        from market_worker import update_market_intelligence
        state = {"market_intelligence": {
            "cursor": 0,
            "symbols": {
                "A": {"status": "OK", "last_attempt_at": "2026-12-28T08:00:00+00:00"},
                "B": {"status": "BŁĄD", "last_attempt_at": "2026-12-28T11:00:00+00:00"},
                "C": {"status": "OK", "last_attempt_at": "2026-12-27T08:00:00+00:00"},
            },
        }}
        calls = []
        def fake_fetch(symbol, now=None):
            calls.append(symbol)
            return {
                "fundamentals": {"sector": "Technology"},
                "news": [{"title": f"{symbol} headline"}],
                "last_attempt_at": "2026-12-28T12:00:00+00:00",
                "status": "OK", "errors": {},
            }
        now = datetime(2026, 12, 28, 12, tzinfo=timezone.utc)
        changed = update_market_intelligence(state, ["A", "B", "C", "D"], now, limit=2, fetcher=fake_fetch)
        self.assertEqual(changed, 2)
        self.assertEqual(calls, ["C", "D"])
        self.assertEqual(state["market_intelligence"]["cursor"], 0)
        self.assertEqual(state["market_intelligence"]["symbols"]["D"]["news"][0]["title"], "D headline")

    def test_failed_refresh_is_recorded_without_throwing(self):
        from market_worker import update_market_intelligence
        state = {}
        def broken_fetch(symbol, now=None):
            raise TimeoutError("provider unavailable")
        now = datetime(2026, 12, 28, 12, tzinfo=timezone.utc)
        changed = update_market_intelligence(state, ["AAPL"], now, limit=1, fetcher=broken_fetch)
        self.assertEqual(changed, 1)
        record = state["market_intelligence"]["symbols"]["AAPL"]
        self.assertEqual(record["status"], "BŁĄD")
        self.assertEqual(record["errors"]["provider"], "TimeoutError")
        self.assertEqual(record["fundamentals"], {})

    def test_successful_cache_is_not_refetched_before_daily_ttl(self):
        from market_worker import update_market_intelligence
        state = {"market_intelligence": {"cursor": 0, "symbols": {
            "AAPL": {"status": "OK", "last_attempt_at": "2026-12-28T08:00:00+00:00"},
        }}}
        def should_not_run(*args, **kwargs):
            raise AssertionError("cache entry is not due")
        now = datetime(2026, 12, 28, 12, tzinfo=timezone.utc)
        changed = update_market_intelligence(state, ["AAPL"], now, fetcher=should_not_run)
        self.assertEqual(changed, 0)


class OOSStrategyBenchmarkWorkerTests(unittest.TestCase):
    def test_builds_compact_diagnostic_benchmark_without_raw_trades(self):
        from market_worker import build_oos_strategy_benchmark
        import numpy as np

        rows = 360
        rng = np.random.default_rng(77)
        returns = rng.normal(0.001, 0.008, rows)
        close = 100 * np.cumprod(1 + returns)
        opens = np.r_[close[0], close[:-1]]
        history = pd.DataFrame({
            "Date": pd.bdate_range("2025-01-01", periods=rows, tz="UTC"),
            "Open": opens,
            "High": np.maximum(opens, close) * 1.01,
            "Low": np.minimum(opens, close) * 0.99,
            "Close": close,
            "Volume": [100000] * rows,
        })
        predictions = [{
            "signal_date": history.loc[i, "Date"].isoformat(),
            "probability_up": 0.90,
            "target": 1,
        } for i in range(230, 300, 10)]
        result = build_oos_strategy_benchmark("AAPL", history, predictions)
        self.assertEqual(result["status"], "ok")
        self.assertFalse(result["paper_trading_eligible"])
        self.assertEqual(result["round_trip_cost_pct"], 0.20)
        self.assertEqual(set(result["strategies"]), {"ml", "momentum", "breakout", "mean_reversion", "buy_and_hold"})
        self.assertNotIn("trades", result)
        self.assertGreater(result["oos_signal_count"], 0)

    def test_benchmark_without_predictions_is_non_actionable(self):
        from market_worker import build_oos_strategy_benchmark

        result = build_oos_strategy_benchmark("AAPL", pd.DataFrame(), [])
        self.assertNotEqual(result["status"], "ok")
        self.assertFalse(result["paper_trading_eligible"])
        self.assertEqual(result["oos_signal_count"], 0)



class ScannerExitCodeTests(unittest.TestCase):
    def test_isolated_invalid_symbol_does_not_fail_successful_scan(self):
        from market_worker import scanner_exit_code
        self.assertEqual(scanner_exit_code(
            errors=0, added=0, evaluated=0, valid_histories=14, quality_skips=1
        ), 0)

    def test_scan_fails_when_all_histories_fail_quality_checks(self):
        from market_worker import scanner_exit_code
        self.assertEqual(scanner_exit_code(
            errors=0, added=0, evaluated=0, valid_histories=0, quality_skips=8
        ), 1)

    def test_operational_errors_still_fail_when_no_useful_work_completed(self):
        from market_worker import scanner_exit_code
        self.assertEqual(scanner_exit_code(
            errors=1, added=0, evaluated=0, valid_histories=0, quality_skips=0
        ), 1)

    def test_valid_history_does_not_hide_unrelated_operational_errors(self):
        from market_worker import scanner_exit_code
        self.assertEqual(scanner_exit_code(
            errors=1, added=0, evaluated=0, valid_histories=3, quality_skips=0
        ), 1)
