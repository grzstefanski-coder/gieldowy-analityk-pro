import unittest

import numpy as np
import pandas as pd

from intraday_trading import (
    advance_intraday_portfolio, empty_intraday_state, _score, update_intraday_learning,
)


def make_bars(direction="up", periods=60):
    idx = pd.date_range("2026-12-29 14:00", periods=periods, freq="5min", tz="UTC")
    x = np.arange(periods, dtype=float)
    wave = np.sin(x * 1.7) * 0.12
    if direction == "up":
        close = 100 + x * 0.035 + wave
        close[-1] = max(close[-2] + 0.35, np.max(close[-13:-1]) + 0.25)
    else:
        close = 110 - x * 0.035 + wave
        close[-1] = min(close[-2] - 0.35, np.min(close[-13:-1]) - 0.25)
    open_ = np.r_[close[0] - 0.02, close[:-1]]
    high = np.maximum(open_, close) + 0.08
    low = np.minimum(open_, close) - 0.08
    volume = np.full(periods, 1000.0)
    volume[-1] = 2200.0
    return pd.DataFrame({
        "Date": idx, "Open": open_, "High": high, "Low": low,
        "Close": close, "Volume": volume,
    })


def make_micro(direction, as_of):
    frame = make_bars(direction)
    frame["Date"] = pd.date_range(
        end=as_of - pd.Timedelta(minutes=1), periods=len(frame),
        freq="1min", tz="UTC",
    )
    return frame


class IntradayTradingTests(unittest.TestCase):
    def test_intraday_score_detects_bullish_and_bearish_directions(self):
        bullish = _score(make_bars("up"))
        bearish = _score(make_bars("down"))
        self.assertIsNotNone(bullish)
        self.assertIsNotNone(bearish)
        self.assertEqual(bullish["direction"], "LONG")
        self.assertEqual(bearish["direction"], "SHORT")
        self.assertGreaterEqual(bullish["confidence"], 0.8)
        self.assertGreaterEqual(bearish["confidence"], 0.8)

    def test_intraday_opens_isolated_virtual_position_on_fresh_signal(self):
        bars = make_bars("up")
        as_of = bars.iloc[-1]["Date"] + pd.Timedelta(minutes=6)
        state, events = advance_intraday_portfolio(
            empty_intraday_state(), {"AAPL": bars}, {"USD": 4.0},
            markets_open={"USA"}, ticker_markets={"AAPL": "USA"}, as_of=as_of,
            one_minute_histories={"AAPL": make_micro("up", as_of)},
        )
        self.assertEqual(len(state["positions"]), 1)
        self.assertEqual(state["positions"][0]["side"], "LONG")
        self.assertLess(state["cash"], 2000)
        self.assertTrue(any("OTWARCIE LONG" in event for event in events))

    def test_intraday_stale_bars_do_not_create_new_positions(self):
        bars = make_bars("up")
        as_of = bars.iloc[-1]["Date"] + pd.Timedelta(minutes=45)
        state, _ = advance_intraday_portfolio(
            empty_intraday_state(), {"AAPL": bars}, {"USD": 4.0},
            markets_open={"USA"}, ticker_markets={"AAPL": "USA"}, as_of=as_of,
        )
        self.assertEqual(state["positions"], [])

    def test_intraday_short_position_is_supported_in_paper_ledger(self):
        bars = make_bars("down")
        as_of = bars.iloc[-1]["Date"] + pd.Timedelta(minutes=6)
        state, events = advance_intraday_portfolio(
            empty_intraday_state(), {"AAPL": bars}, {"USD": 4.0},
            markets_open={"USA"}, ticker_markets={"AAPL": "USA"}, as_of=as_of,
            one_minute_histories={"AAPL": make_micro("down", as_of)},
        )
        self.assertEqual(len(state["positions"]), 1)
        self.assertEqual(state["positions"][0]["side"], "SHORT")
        self.assertTrue(any("OTWARCIE SHORT" in event for event in events))

    def test_closed_venue_ticker_cannot_enter_while_other_european_venue_is_open(self):
        bars = make_bars("up")
        as_of = bars.iloc[-1]["Date"] + pd.Timedelta(minutes=6)
        state, _ = advance_intraday_portfolio(
            empty_intraday_state(), {"ASML.AS": bars}, {"EUR": 1.0},
            markets_open={"Europa"}, ticker_markets={"ASML.AS": "Europa"},
            as_of=as_of, one_minute_histories={"ASML.AS": make_micro("up", as_of)},
            open_tickers=set(),
        )
        self.assertEqual(state["positions"], [])

    def test_intraday_signal_is_processed_only_once_per_bar(self):
        bars = make_bars("up")
        as_of = bars.iloc[-1]["Date"] + pd.Timedelta(minutes=6)
        first, _ = advance_intraday_portfolio(
            empty_intraday_state(), {"AAPL": bars}, {"USD": 4.0},
            markets_open={"USA"}, ticker_markets={"AAPL": "USA"}, as_of=as_of,
            one_minute_histories={"AAPL": make_micro("up", as_of)},
        )
        second, events = advance_intraday_portfolio(
            first, {"AAPL": bars}, {"USD": 4.0},
            markets_open={"USA"}, ticker_markets={"AAPL": "USA"}, as_of=as_of,
            one_minute_histories={"AAPL": make_micro("up", as_of)},
        )
        self.assertEqual(len(second["positions"]), 1)
        self.assertEqual(len(second["signals"]), len(first["signals"]))
        self.assertFalse(any("OTWARCIE" in event for event in events))

    def test_intraday_does_not_trade_on_still_forming_last_candle(self):
        bars = make_bars("up")
        as_of = bars.iloc[-1]["Date"] + pd.Timedelta(minutes=2)
        state, _ = advance_intraday_portfolio(
            empty_intraday_state(), {"AAPL": bars}, {"USD": 4.0},
            markets_open={"USA"}, ticker_markets={"AAPL": "USA"}, as_of=as_of,
        )
        self.assertEqual(state["positions"], [])

    def test_intraday_learning_reviews_closed_trades_idempotently(self):
        state = empty_intraday_state()
        state["closed_trades"] = [
            {"ticker": "AAPL", "side": "LONG", "market": "USA",
             "entry_date": "2026-12-29T14:00:00+00:00",
             "exit_date": "2026-12-29T15:00:00+00:00",
             "exit_reason": "TARGET", "pnl_pln": 12.5, "return_pct": 4.1},
            {"ticker": "TSLA", "side": "SHORT", "market": "USA",
             "entry_date": "2026-12-29T14:00:00+00:00",
             "exit_date": "2026-12-29T15:00:00+00:00",
             "exit_reason": "STOP", "pnl_pln": -8.0, "return_pct": -2.6},
        ]
        update_intraday_learning(state)
        first_count = len(state["learning_log"])
        update_intraday_learning(state)
        self.assertEqual(first_count, 2)
        self.assertEqual(len(state["learning_log"]), 2)
        self.assertEqual(state["learning_summary"]["net_pnl_pln"], 4.5)
        self.assertEqual(state["learning_summary"]["assessment"], "DESCRIPTIVE_ONLY")
        self.assertFalse(state["learning_summary"]["parameter_change"])

    def test_intraday_requires_fresh_one_minute_confirmation(self):
        bars = make_bars("up")
        as_of = bars.iloc[-1]["Date"] + pd.Timedelta(minutes=6)
        state, events = advance_intraday_portfolio(
            empty_intraday_state(), {"AAPL": bars}, {"USD": 4.0},
            markets_open={"USA"}, ticker_markets={"AAPL": "USA"}, as_of=as_of,
            one_minute_histories={},
        )
        self.assertEqual(state["positions"], [])
        self.assertTrue(any("brak potwierdzenia 1m" in event for event in events))


if __name__ == "__main__":
    unittest.main()
