import unittest
import pandas as pd

from market_safety import (
    liquidity_assessment, update_daily_loss_guard,
    corporate_action_gap_check, exchange_session_open,
)


class LiquiditySafetyTests(unittest.TestCase):
    def test_missing_volume_fails_closed(self):
        frame = pd.DataFrame({"Close": [10] * 20})
        self.assertFalse(liquidity_assessment(frame, "PLN")["passed"])

    def test_liquid_daily_series_passes(self):
        frame = pd.DataFrame({"Close": [10.0] * 20, "Volume": [10000] * 20})
        result = liquidity_assessment(frame, "PLN")
        self.assertTrue(result["passed"])
        self.assertEqual(result["median_turnover"], 100000.0)

    def test_low_turnover_fails(self):
        frame = pd.DataFrame({"Close": [10.0] * 20, "Volume": [10] * 20})
        self.assertFalse(liquidity_assessment(frame, "USD")["passed"])


class DailyLossGuardTests(unittest.TestCase):
    def test_daily_loss_halts_and_next_session_resets(self):
        state = {}
        self.assertTrue(update_daily_loss_guard(state, 2000, "2026-12-29")["allowed"])
        result = update_daily_loss_guard(state, 1950, "2026-12-29")
        self.assertFalse(result["allowed"])
        self.assertEqual(result["reason"], "daily_loss_limit")
        self.assertTrue(update_daily_loss_guard(state, 1950, "2026-12-30")["allowed"])

    def test_invalid_equity_fails_closed(self):
        self.assertFalse(update_daily_loss_guard({}, 0, "2026-12-29")["allowed"])


class CorporateActionGuardTests(unittest.TestCase):
    def test_normal_price_series_is_clear(self):
        frame = pd.DataFrame({"Close": [100, 101, 102, 101]})
        self.assertTrue(corporate_action_gap_check(frame)["clear"])

    def test_split_like_gap_is_flagged(self):
        frame = pd.DataFrame({"Close": [100, 101, 50, 51]})
        result = corporate_action_gap_check(frame)
        self.assertFalse(result["clear"])
        self.assertEqual(result["status"], "possible_corporate_action_or_extreme_gap")


class ExchangeCalendarTests(unittest.TestCase):
    def test_unknown_market_returns_unavailable(self):
        self.assertIsNone(exchange_session_open("unknown", pd.Timestamp("2026-12-29T12:00:00Z")))


if __name__ == "__main__":
    unittest.main()
