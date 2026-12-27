import unittest
from datetime import datetime, timezone

import pandas as pd

from market_worker import history_is_fresh, normalize_history, validate_signal_history, evaluate_matured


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
