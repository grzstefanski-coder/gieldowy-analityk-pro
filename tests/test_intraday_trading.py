import numpy as np
import pandas as pd

from intraday_trading import (
    advance_intraday_portfolio, empty_intraday_state, _score,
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


def test_intraday_score_detects_bullish_and_bearish_directions():
    bullish = _score(make_bars("up"))
    bearish = _score(make_bars("down"))
    assert bullish is not None and bullish["direction"] == "LONG"
    assert bearish is not None and bearish["direction"] == "SHORT"
    assert bullish["confidence"] >= 0.8
    assert bearish["confidence"] >= 0.8


def test_intraday_opens_isolated_virtual_position_on_fresh_signal():
    bars = make_bars("up")
    as_of = bars.iloc[-1]["Date"] + pd.Timedelta(minutes=6)
    state, events = advance_intraday_portfolio(
        empty_intraday_state(), {"AAPL": bars}, {"USD": 4.0},
        markets_open={"USA"}, ticker_markets={"AAPL": "USA"}, as_of=as_of,
        one_minute_histories={"AAPL": make_micro("up", as_of)},
    )
    assert len(state["positions"]) == 1
    assert state["positions"][0]["side"] == "LONG"
    assert state["cash"] < 2000
    assert any("OTWARCIE LONG" in event for event in events)


def test_intraday_stale_bars_do_not_create_new_positions():
    bars = make_bars("up")
    as_of = bars.iloc[-1]["Date"] + pd.Timedelta(minutes=45)
    state, _ = advance_intraday_portfolio(
        empty_intraday_state(), {"AAPL": bars}, {"USD": 4.0},
        markets_open={"USA"}, ticker_markets={"AAPL": "USA"}, as_of=as_of,
    )
    assert state["positions"] == []


def test_intraday_short_position_is_supported_in_paper_ledger():
    bars = make_bars("down")
    as_of = bars.iloc[-1]["Date"] + pd.Timedelta(minutes=6)
    state, events = advance_intraday_portfolio(
        empty_intraday_state(), {"AAPL": bars}, {"USD": 4.0},
        markets_open={"USA"}, ticker_markets={"AAPL": "USA"}, as_of=as_of,
        one_minute_histories={"AAPL": make_micro("down", as_of)},
    )
    assert len(state["positions"]) == 1
    assert state["positions"][0]["side"] == "SHORT"
    assert any("OTWARCIE SHORT" in event for event in events)


def test_intraday_signal_is_processed_only_once_per_bar():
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
    assert len(second["positions"]) == 1
    assert len(second["signals"]) == len(first["signals"])
    assert not any("OTWARCIE" in event for event in events)

def test_intraday_does_not_trade_on_still_forming_last_candle():
    bars = make_bars("up")
    as_of = bars.iloc[-1]["Date"] + pd.Timedelta(minutes=2)
    state, _ = advance_intraday_portfolio(
        empty_intraday_state(), {"AAPL": bars}, {"USD": 4.0},
        markets_open={"USA"}, ticker_markets={"AAPL": "USA"}, as_of=as_of,
    )
    assert state["positions"] == []


def test_intraday_requires_fresh_one_minute_confirmation():
    bars = make_bars("up")
    as_of = bars.iloc[-1]["Date"] + pd.Timedelta(minutes=6)
    state, events = advance_intraday_portfolio(
        empty_intraday_state(), {"AAPL": bars}, {"USD": 4.0},
        markets_open={"USA"}, ticker_markets={"AAPL": "USA"}, as_of=as_of,
        one_minute_histories={},
    )
    assert state["positions"] == []
    assert any("brak potwierdzenia 1m" in event for event in events)
