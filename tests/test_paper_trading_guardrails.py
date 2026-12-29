"""Regression checks for paper-trading input boundaries and state creation."""
import unittest

import numpy as np
import pandas as pd

from paper_trading import _currency, _history_frame, empty_paper_state, advance_paper_portfolio


class PaperTradingInputGuardrailTests(unittest.TestCase):
    def _history(self):
        dates = pd.bdate_range("2026-01-05", periods=16, tz="UTC")
        return pd.DataFrame({
            "Date": dates,
            "Open": [100.0] * 16,
            "High": [102.0] * 16,
            "Low": [98.0] * 16,
            "Close": [100.0] * 16,
        })

    def test_currency_mapping_boundary_cases(self):
        cases = [
            (None, None),
            ("", None),
            ("   ", None),
            ("AAPL", "USD"),
            ("pkn.wa", "PLN"),
            ("8031.t", "JPY"),
            ("SAP.DE", "EUR"),
            ("HSBA.L", "GBP"),
            ("NESN.SW", "CHF"),
            ("BPOST.BR", "EUR"),
            ("EDP.LS", "EUR"),
            ("RYA.IR", "EUR"),
            ("ENI.MI", "EUR"),
            ("EQNR.OL", "NOK"),
            ("UNKNOWN.XY", None),
        ]
        for ticker, expected in cases:
            with self.subTest(ticker=ticker):
                self.assertEqual(_currency(ticker), expected)

    def test_history_rejects_thirteen_malformed_inputs(self):
        cases = []

        cases.append(("empty frame", pd.DataFrame()))
        for column in ("Date", "Open", "High", "Low", "Close"):
            cases.append((f"missing {column}", self._history().drop(columns=[column])))

        invalid_dates = self._history()
        invalid_dates["Date"] = "not-a-date"
        cases.append(("invalid dates", invalid_dates))

        zero_price = self._history()
        zero_price.loc[0, "Open"] = 0.0
        cases.append(("zero price", zero_price))

        negative_price = self._history()
        negative_price.loc[0, "Open"] = -1.0
        cases.append(("negative price", negative_price))

        infinite_price = self._history()
        infinite_price.loc[0, "Open"] = np.inf
        cases.append(("infinite price", infinite_price))

        impossible_high = self._history()
        impossible_high["High"] = 90.0
        cases.append(("high below open and close", impossible_high))

        impossible_low = self._history()
        impossible_low["Low"] = 110.0
        cases.append(("low above open and close", impossible_low))

        duplicate_dates = self._history()
        duplicate_dates.loc[1, "Date"] = duplicate_dates.loc[0, "Date"]
        cases.append(("duplicate dates", duplicate_dates))

        self.assertEqual(len(cases), 13)
        for label, frame in cases:
            with self.subTest(case=label):
                self.assertIsNone(_history_frame(frame))

    def test_empty_state_rejects_seven_invalid_starting_cash_values(self):
        invalid_values = [None, 0, -1, float("nan"), float("inf"), True, "not-a-number"]
        self.assertEqual(len(invalid_values), 7)
        for value in invalid_values:
            with self.subTest(starting_cash=value):
                with self.assertRaises(ValueError):
                    empty_paper_state(value)

    def test_probability_above_one_never_opens_a_paper_position(self):
        history = self._history()
        forecast = {
            "id": "invalid-probability",
            "ticker": "AAPL",
            "market": "USA",
            "source": "ML Agent",
            "status": "Oczekuje",
            "signal": "KUP",
            "quality_gate_passed": True,
            "probability_up": 1.01,
            "signal_date": history.loc[14, "Date"].isoformat(),
        }
        state, _ = advance_paper_portfolio(
            empty_paper_state(), [forecast], {"AAPL": history}, {"USD": 4.0},
            as_of=history.loc[15, "Date"],
        )
        self.assertEqual(state["positions"], [])
        self.assertEqual(state["closed_trades"], [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
