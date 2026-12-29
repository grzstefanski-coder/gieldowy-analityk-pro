import unittest

import pandas as pd

from paper_trading import empty_paper_state, advance_paper_portfolio


class ForwardPaperTradingTests(unittest.TestCase):
    def _history(self, ticker="AAPL", sessions=20):
        dates = pd.bdate_range("2026-01-05", periods=sessions, tz="UTC")
        close = [100.0] * sessions
        return pd.DataFrame({
            "Date": dates, "Open": close, "High": [102.0] * sessions,
            "Low": [98.0] * sessions, "Close": close,
            "Volume": [10000] * sessions,
        })

    def _forecast(self, history, **updates):
        item = {
            "id": "forecast-1", "ticker": "AAPL", "market": "USA",
            "source": "ML Agent", "status": "Oczekuje", "signal": "KUP",
            "latest_signal": "KUP", "quality_gate_passed": True,
            "probability_up": 0.75, "signal_date": history.iloc[14]["Date"].isoformat(),
        }
        item.update(updates)
        return item

    def test_opens_only_on_next_session_open_and_reserves_cash(self):
        history = self._history()
        state, events = advance_paper_portfolio(
            empty_paper_state(), [self._forecast(history)], {"AAPL": history},
            {"USD": 4.0}, as_of=history.iloc[15]["Date"],
        )
        self.assertEqual(len(state["positions"]), 1)
        self.assertEqual(state["positions"][0]["entry_price"], 100.0)
        self.assertEqual(state["positions"][0]["entry_date"], history.iloc[15]["Date"].isoformat())
        self.assertLess(state["cash"], 2000.0)
        self.assertTrue(any("otwarcie paper" in event for event in events))

    def test_checks_stop_on_the_entry_session_after_open_fill(self):
        history = self._history()
        history.loc[15, "Low"] = 90.0
        state, events = advance_paper_portfolio(
            empty_paper_state(), [self._forecast(history)], {"AAPL": history},
            {"USD": 4.0}, as_of=history.iloc[15]["Date"],
        )
        self.assertEqual(state["positions"], [])
        self.assertEqual(state["closed_trades"][-1]["exit_reason"], "STOP")
        self.assertTrue(any("świecy wejścia" in event for event in events))

    def test_missing_fx_skips_instead_of_mixing_currencies(self):
        history = self._history()
        state, events = advance_paper_portfolio(
            empty_paper_state(), [self._forecast(history)], {"AAPL": history},
            {}, as_of=history.iloc[15]["Date"],
        )
        self.assertEqual(state["positions"], [])
        self.assertTrue(state["processed_forecast_ids"])
        self.assertTrue(any("brak kursu" in event for event in events))

    def test_stop_wins_when_stop_and_target_hit_same_daily_bar(self):
        history = self._history()
        state, _ = advance_paper_portfolio(
            empty_paper_state(), [self._forecast(history)], {"AAPL": history},
            {"USD": 4.0}, as_of=history.iloc[15]["Date"],
        )
        # The next candle after entry touches both stop and target. Conservative rule: stop first.
        history.loc[16, "Low"] = 90.0
        history.loc[16, "High"] = 120.0
        state, events = advance_paper_portfolio(
            state, [self._forecast(history)], {"AAPL": history},
            {"USD": 4.0}, as_of=history.iloc[16]["Date"],
        )
        self.assertEqual(len(state["positions"]), 0)
        self.assertEqual(state["closed_trades"][-1]["exit_reason"], "STOP")

    def test_gap_below_stop_fills_at_worse_open(self):
        history = self._history()
        state, _ = advance_paper_portfolio(
            empty_paper_state(), [self._forecast(history)], {"AAPL": history},
            {"USD": 4.0}, as_of=history.iloc[15]["Date"],
        )
        history.loc[16, "Open"] = 85.0
        history.loc[16, "Low"] = 80.0
        history.loc[16, "High"] = 90.0
        history.loc[16, "Close"] = 88.0
        state, _ = advance_paper_portfolio(
            state, [self._forecast(history)], {"AAPL": history},
            {"USD": 4.0}, as_of=history.iloc[16]["Date"],
        )
        self.assertEqual(state["closed_trades"][-1]["exit_reason"], "STOP")
        self.assertEqual(state["closed_trades"][-1]["exit_price"], 85.0)

    def test_trailing_stop_activates_after_one_atr_gain_and_closes_position(self):
        history = self._history(sessions=22)
        state, _ = advance_paper_portfolio(
            empty_paper_state(), [self._forecast(history)], {"AAPL": history},
            {"USD": 4.0}, as_of=history.iloc[15]["Date"],
        )
        history.loc[16, ["High", "Low", "Close"]] = [111.0, 99.0, 110.0]
        state, _ = advance_paper_portfolio(
            state, [], {"AAPL": history}, {"USD": 4.0},
            as_of=history.iloc[16]["Date"],
        )
        self.assertEqual(len(state["positions"]), 1)
        self.assertAlmostEqual(state["positions"][0]["trailing_stop_price"], 102.0)
        history.loc[17, ["Open", "High", "Low", "Close"]] = [103.0, 104.0, 101.0, 102.0]
        state, _ = advance_paper_portfolio(
            state, [], {"AAPL": history}, {"USD": 4.0},
            as_of=history.iloc[17]["Date"],
        )
        self.assertEqual(state["positions"], [])
        self.assertEqual(state["closed_trades"][-1]["exit_reason"], "TRAILING_STOP")
        self.assertAlmostEqual(state["closed_trades"][-1]["exit_price"], 102.0)

    def test_trailing_stop_never_moves_down(self):
        history = self._history(sessions=22)
        state, _ = advance_paper_portfolio(
            empty_paper_state(), [self._forecast(history)], {"AAPL": history},
            {"USD": 4.0}, as_of=history.iloc[15]["Date"],
        )
        history.loc[16, ["High", "Low", "Close"]] = [111.0, 99.0, 110.0]
        state, _ = advance_paper_portfolio(
            state, [], {"AAPL": history}, {"USD": 4.0},
            as_of=history.iloc[16]["Date"],
        )
        self.assertAlmostEqual(state["positions"][0]["trailing_stop_price"], 102.0)
        history.loc[17, ["Open", "High", "Low", "Close"]] = [104.0, 106.0, 103.0, 105.0]
        state, _ = advance_paper_portfolio(
            state, [], {"AAPL": history}, {"USD": 4.0},
            as_of=history.iloc[17]["Date"],
        )
        self.assertAlmostEqual(state["positions"][0]["trailing_stop_price"], 102.0)

    def test_correlated_positions_share_a_portfolio_exposure_cap(self):
        dates = pd.bdate_range("2026-01-05", periods=90, tz="UTC")
        daily_returns = [0.004, -0.003, 0.008, -0.005, 0.002] * 18
        close = [100.0]
        for change in daily_returns[1:]:
            close.append(close[-1] * (1.0 + change))

        def make_history(scale):
            closes = [value * scale for value in close]
            opens = [closes[0]] + closes[:-1]
            return pd.DataFrame({
                "Date": dates,
                "Open": opens,
                "High": [max(o, c) * 1.015 for o, c in zip(opens, closes)],
                "Low": [min(o, c) * 0.985 for o, c in zip(opens, closes)],
                "Close": closes,
                "Volume": [10000] * len(closes),
            })

        aapl = make_history(1.0)
        msft = make_history(1.5)
        signal_date = dates[75].isoformat()
        forecasts = [
            self._forecast(aapl, id="aapl-1", signal_date=signal_date),
            self._forecast(msft, id="msft-1", ticker="MSFT", signal_date=signal_date),
        ]
        state, events = advance_paper_portfolio(
            empty_paper_state(), forecasts, {"AAPL": aapl, "MSFT": msft},
            {"USD": 4.0}, as_of=dates[76],
        )
        self.assertEqual({p["ticker"] for p in state["positions"]}, {"AAPL", "MSFT"})
        total_exposure = sum(p["market_value_pln"] for p in state["positions"])
        self.assertLessEqual(total_exposure, state["equity_pln"] * 0.305)

    def test_sell_signal_exits_at_next_session_open_not_signal_close(self):
        history = self._history(sessions=22)
        initial = self._forecast(history)
        state, _ = advance_paper_portfolio(
            empty_paper_state(), [initial], {"AAPL": history},
            {"USD": 4.0}, as_of=history.iloc[15]["Date"],
        )
        self.assertEqual(len(state["positions"]), 1)

        sell_update = dict(initial)
        sell_update["latest_signal"] = "SPRZEDAJ / UNIKAJ"
        sell_update["last_scanned_session"] = history.iloc[16]["Date"].isoformat()
        state, _ = advance_paper_portfolio(
            state, [sell_update], {"AAPL": history}, {"USD": 4.0},
            as_of=history.iloc[16]["Date"],
        )
        self.assertEqual(len(state["positions"]), 1)
        self.assertEqual(state["closed_trades"], [])

        history.loc[17, "Open"] = 103.0
        history.loc[17, "High"] = 104.0
        history.loc[17, "Low"] = 101.0
        history.loc[17, "Close"] = 102.0
        state, _ = advance_paper_portfolio(
            state, [sell_update], {"AAPL": history}, {"USD": 4.0},
            as_of=history.iloc[17]["Date"],
        )
        self.assertEqual(state["positions"], [])
        self.assertEqual(state["closed_trades"][-1]["exit_reason"], "SIGNAL_EXIT")
        self.assertEqual(state["closed_trades"][-1]["exit_price"], 103.0)

    def test_rejects_bad_price_history(self):
        history = self._history()
        history.loc[5, "High"] = 50.0
        state, _ = advance_paper_portfolio(
            empty_paper_state(), [self._forecast(history)], {"AAPL": history},
            {"USD": 4.0}, as_of=history.iloc[15]["Date"],
        )
        self.assertEqual(state["positions"], [])

    def test_stale_pending_forecast_expires_after_seven_days(self):
        history = self._history()
        forecast = self._forecast(history, signal_date="2026-01-05T00:00:00Z")
        state, events = advance_paper_portfolio(
            empty_paper_state(), [forecast], {"AAPL": history.iloc[:1].copy()},
            {"USD": 4.0}, as_of=pd.Timestamp("2026-01-14T00:00:00Z"),
        )
        self.assertIn("forecast-1", state["processed_forecast_ids"])
        self.assertEqual(state["positions"], [])
        self.assertTrue(any("wygasł" in event for event in events))

    def test_daily_loss_halt_consumes_pending_ml_entry(self):
        history = self._history()
        forecast = self._forecast(history)
        state = empty_paper_state()
        state["daily_session_key"] = history.iloc[15]["Date"].date().isoformat()
        state["daily_session_start_equity"] = 2000.0
        state["daily_halted"] = True
        state, events = advance_paper_portfolio(
            state, [forecast], {"AAPL": history}, {"USD": 4.0},
            as_of=history.iloc[15]["Date"],
        )
        self.assertIn("forecast-1", state["processed_forecast_ids"])
        self.assertEqual(state["positions"], [])
        self.assertTrue(any("blokada ryzyka" in event for event in events))

    def test_never_opens_on_or_before_signal_session(self):
        history = self._history()
        state, _ = advance_paper_portfolio(
            empty_paper_state(), [self._forecast(history)], {"AAPL": history},
            {"USD": 4.0}, as_of=history.iloc[14]["Date"],
        )
        self.assertEqual(state["positions"], [])




class ExperimentalPaperPortfolioTests(unittest.TestCase):
    def _history(self, breakout=False, sessions=70):
        dates = pd.bdate_range("2026-01-05", periods=sessions, tz="UTC")
        close = [100.0 + i * 0.15 for i in range(sessions)]
        high = [value + 1.0 for value in close]
        low = [value - 1.0 for value in close]
        volume = [10000] * sessions
        if breakout:
            close[-1] = max(high[-21:-1]) + 2.0
            high[-1] = close[-1] + 1.0
            low[-1] = close[-1] - 1.0
            volume[-1] = 20000
        return pd.DataFrame({
            "Date": dates, "Open": close, "High": high, "Low": low,
            "Close": close, "Volume": volume,
        })

    def test_creates_breakout_signal_but_waits_for_next_session_open(self):
        from paper_trading import empty_experimental_state, advance_experimental_portfolio
        history = self._history(breakout=True)
        state, events = advance_experimental_portfolio(
            empty_experimental_state(), {"AAPL": history}, {"USD": 4.0},
            as_of=history.iloc[-1]["Date"],
        )
        self.assertEqual(len(state["positions"]), 0)
        self.assertEqual(len(state["pending_entries"]), 1)
        self.assertTrue(any("SYGNAŁ BREAKOUT_20D" in event for event in events))

    def test_opens_pending_breakout_at_next_session_open(self):
        from paper_trading import empty_experimental_state, advance_experimental_portfolio
        history = self._history(breakout=True, sessions=71)
        initial = empty_experimental_state()
        initial, _ = advance_experimental_portfolio(
            initial, {"AAPL": history.iloc[:-1].copy()}, {"USD": 4.0},
            as_of=history.iloc[-2]["Date"],
        )
        self.assertEqual(len(initial["pending_entries"]), 1)
        state, events = advance_experimental_portfolio(
            initial, {"AAPL": history}, {"USD": 4.0},
            as_of=history.iloc[-1]["Date"],
        )
        self.assertEqual(len(state["positions"]), 1)
        self.assertLess(state["cash"], 2000.0)
        self.assertTrue(any("OTWARCIE" in event for event in events))


    def test_only_explicitly_closed_market_tickers_can_create_signals(self):
        from paper_trading import empty_experimental_state, advance_experimental_portfolio
        aapl = self._history(breakout=True)
        msft = self._history(breakout=True)
        state, _ = advance_experimental_portfolio(
            empty_experimental_state(), {"AAPL": aapl, "MSFT": msft},
            {"USD": 4.0}, as_of=aapl.iloc[-1]["Date"], signal_tickers={"AAPL"},
        )
        self.assertEqual([item["ticker"] for item in state["pending_entries"]], ["AAPL"])

    def test_pending_signal_is_not_duplicated_when_same_session_is_rescanned(self):
        from paper_trading import empty_experimental_state, advance_experimental_portfolio
        history = self._history(breakout=True)
        state, _ = advance_experimental_portfolio(
            empty_experimental_state(), {"AAPL": history}, {"USD": 4.0},
            as_of=history.iloc[-1]["Date"],
        )
        state, _ = advance_experimental_portfolio(
            state, {"AAPL": history}, {"USD": 4.0},
            as_of=history.iloc[-1]["Date"],
        )
        self.assertEqual(len(state["pending_entries"]), 1)
        self.assertEqual(len(state["processed_sessions"]), 1)

    def test_stop_loss_closes_position_and_books_fee_adjusted_pnl(self):
        from paper_trading import empty_experimental_state, advance_experimental_portfolio
        history = self._history(sessions=71)
        history.loc[70, "Open"] = 110.0
        history.loc[70, "High"] = 111.0
        history.loc[70, "Low"] = 105.0
        history.loc[70, "Close"] = 108.0
        state = empty_experimental_state()
        state["cash"] = 1600.0
        state["positions"] = [{
            "ticker": "AAPL", "market": "USA", "currency": "USD",
            "strategy": "TEST", "quantity": 1.0, "entry_price": 100.0,
            "entry_cost_pln": 400.0, "stop_price": 106.0, "target_price": 120.0,
            "last_processed_date": history.iloc[69]["Date"].isoformat(),
            "market_value_pln": 440.0,
        }]
        state, events = advance_experimental_portfolio(
            state, {"AAPL": history}, {"USD": 4.0},
            as_of=history.iloc[70]["Date"],
        )
        self.assertEqual(len(state["positions"]), 0)
        trade = state["closed_trades"][-1]
        self.assertEqual(trade["exit_reason"], "STOP")
        self.assertEqual(trade["exit_price"], 106.0)
        self.assertAlmostEqual(trade["pnl_pln"], 23.576, places=3)
        self.assertGreater(state["cash"], 1600.0)

    def test_drawdown_halt_discards_pending_entries_without_opening(self):
        from paper_trading import empty_experimental_state, advance_experimental_portfolio
        history = self._history(breakout=True, sessions=71)
        state = empty_experimental_state()
        state["halted"] = True
        state["pending_entries"] = [{
            "ticker": "AAPL", "market": "USA", "currency": "USD",
            "signal_date": history.iloc[-2]["Date"].isoformat(),
            "atr": 1.0, "setup": "BREAKOUT_20D",
        }]
        state, events = advance_experimental_portfolio(
            state, {"AAPL": history}, {"USD": 4.0},
            as_of=history.iloc[-1]["Date"],
        )
        self.assertEqual(state["positions"], [])
        self.assertEqual(state["pending_entries"], [])
        self.assertTrue(state["halted"])

    def test_experimental_portfolio_is_isolated_and_starts_with_2000_pln(self):
        from paper_trading import empty_experimental_state
        state = empty_experimental_state()
        self.assertEqual(state["cash"], 2000.0)
        self.assertEqual(state["positions"], [])
        self.assertEqual(state["closed_trades"], [])
        self.assertEqual(state["strategy"], "MOMENTUM_BREAKOUT_PULLBACK_V1")

    def test_target_exit_books_fee_adjusted_profit(self):
        from paper_trading import empty_experimental_state, advance_experimental_portfolio
        history = self._history(sessions=71)
        history.loc[70, "Open"] = 110.0
        history.loc[70, "High"] = 125.0
        history.loc[70, "Low"] = 109.0
        history.loc[70, "Close"] = 123.0
        state = empty_experimental_state()
        state["cash"] = 1600.0
        state["positions"] = [{
            "ticker": "AAPL", "market": "USA", "currency": "USD",
            "strategy": "TEST", "quantity": 1.0, "entry_price": 100.0,
            "entry_cost_pln": 400.0, "stop_price": 90.0, "target_price": 120.0,
            "last_processed_date": history.iloc[69]["Date"].isoformat(),
            "market_value_pln": 440.0,
        }]
        state, events = advance_experimental_portfolio(
            state, {"AAPL": history}, {"USD": 4.0},
            as_of=history.iloc[70]["Date"],
        )
        self.assertEqual(state["positions"], [])
        trade = state["closed_trades"][-1]
        self.assertEqual(trade["exit_reason"], "TARGET")
        self.assertEqual(trade["exit_price"], 120.0)
        self.assertAlmostEqual(trade["pnl_pln"], 79.52, places=2)
        self.assertGreater(state["cash"], 1600.0)

    def test_stale_pending_experimental_entry_expires_even_when_history_is_missing(self):
        from datetime import timedelta
        from paper_trading import empty_experimental_state, advance_experimental_portfolio

        signal_date = pd.Timestamp("2026-01-05", tz="UTC")
        state = empty_experimental_state()
        state["pending_entries"] = [{
            "ticker": "AAPL", "market": "USA", "currency": "USD",
            "signal_date": signal_date.isoformat(), "atr": 1.0,
            "setup": "BREAKOUT_20D",
        }]
        state, events = advance_experimental_portfolio(
            state, {}, {"USD": 4.0},
            as_of=signal_date + timedelta(days=8),
        )
        self.assertEqual(state["pending_entries"], [])
        self.assertEqual(state["positions"], [])
        self.assertTrue(any("sygnał wygasł" in event for event in events))

    def test_fresh_pending_experimental_entry_waits_when_history_is_temporarily_missing(self):
        from paper_trading import empty_experimental_state, advance_experimental_portfolio

        signal_date = pd.Timestamp("2026-01-05", tz="UTC")
        state = empty_experimental_state()
        state["pending_entries"] = [{
            "ticker": "AAPL", "market": "USA", "currency": "USD",
            "signal_date": signal_date.isoformat(), "atr": 1.0,
            "setup": "BREAKOUT_20D",
        }]
        state, events = advance_experimental_portfolio(
            state, {}, {"USD": 4.0},
            as_of=signal_date + pd.Timedelta(days=2),
        )
        self.assertEqual(len(state["pending_entries"]), 1)
        self.assertEqual(state["positions"], [])
        self.assertFalse(any("sygnał wygasł" in event for event in events))

    def test_pending_entry_waits_when_fx_rate_is_unavailable(self):
        from paper_trading import empty_experimental_state, advance_experimental_portfolio
        history = self._history(sessions=71)
        state = empty_experimental_state()
        state["pending_entries"] = [{
            "ticker": "AAPL", "market": "USA", "currency": "USD",
            "signal_date": history.iloc[-2]["Date"].isoformat(),
            "atr": 1.0, "setup": "BREAKOUT_20D",
        }]
        state, events = advance_experimental_portfolio(
            state, {"AAPL": history}, {},
            as_of=history.iloc[-1]["Date"],
        )
        self.assertEqual(state["positions"], [])
        self.assertEqual(state["pending_entries"], [])
        self.assertEqual(state["cash"], 2000.0)
        self.assertTrue(any("sygnał wygasł" in event for event in events))
        self.assertFalse(any("OTWARCIE" in event for event in events))

if __name__ == "__main__":
    unittest.main(verbosity=2)
