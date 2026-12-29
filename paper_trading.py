"""Forward-only, long-only paper trading ledger. Never connects to a broker."""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from trade_learning import review_closed_trades, learning_summary
from market_safety import update_daily_loss_guard, liquidity_assessment, corporate_action_gap_check

INITIAL_CASH_PLN = 2000.0
MAX_POSITIONS = 5
MAX_POSITION_EQUITY = 0.20
MAX_MARKET_EQUITY = 0.40
MAX_CORRELATED_EXPOSURE = 0.30
CORRELATION_THRESHOLD = 0.85
CORRELATION_WINDOW = 60
MIN_CORRELATION_OBSERVATIONS = 30
RISK_PER_TRADE = 0.01
STOP_ATR = 2.0
TARGET_ATR = 3.0
FEE_RATE = 0.001


def empty_paper_state(starting_cash: float = INITIAL_CASH_PLN) -> dict:
    """Create a PLN-denominated, unlevered virtual portfolio."""
    cash = _positive(starting_cash)
    if cash is None:
        raise ValueError("starting_cash must be finite and positive")
    return {
        "version": 1,
        "currency": "PLN",
        "starting_cash": cash,
        "cash": cash,
        "positions": [],
        "closed_trades": [],
        "processed_forecast_ids": [],
        "peak_equity": cash,
        "halted": False,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }


def _positive(value):
    try:
        if isinstance(value, bool):
            return None
        number = float(value)
        return number if np.isfinite(number) and number > 0 else None
    except (TypeError, ValueError, OverflowError):
        return None


def _currency(ticker: str | None) -> str | None:
    if ticker is None:
        return None
    symbol = str(ticker).strip().upper()
    if not symbol:
        return None
    if symbol.endswith(".WA"):
        return "PLN"
    if symbol.endswith(".T"):
        return "JPY"
    if symbol.endswith((".DE", ".AS", ".PA", ".BR", ".LS", ".IR", ".MI")):
        return "EUR"
    if symbol.endswith(".OL"):
        return "NOK"
    if symbol.endswith(".L"):
        return "GBP"
    if symbol.endswith(".SW"):
        return "CHF"
    if symbol and "." not in symbol:
        return "USD"
    return None


def _history_frame(frame):
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        return None
    required = {"Date", "Open", "High", "Low", "Close"}
    if not required.issubset(frame.columns):
        return None
    data = frame.copy()
    data["Date"] = pd.to_datetime(data["Date"], errors="coerce", utc=True)
    for col in ("Open", "High", "Low", "Close"):
        data[col] = pd.to_numeric(data[col], errors="coerce")
    data = data.dropna(subset=list(required)).sort_values("Date")
    if data.empty or data["Date"].duplicated().any():
        return None
    prices = data[["Open", "High", "Low", "Close"]].to_numpy(dtype=float)
    if not np.isfinite(prices).all() or (prices <= 0).any():
        return None
    if (data["High"] < data[["Open", "Close", "Low"]].max(axis=1)).any():
        return None
    if (data["Low"] > data[["Open", "Close", "High"]].min(axis=1)).any():
        return None
    return data.reset_index(drop=True)


def _atr_before(data: pd.DataFrame, signal_date: pd.Timestamp) -> float | None:
    prior = data.loc[data["Date"] <= signal_date].tail(15)
    if len(prior) < 15:
        return None
    high, low, close = prior["High"], prior["Low"], prior["Close"]
    previous = close.shift(1)
    true_range = pd.concat(
        [(high - low), (high - previous).abs(), (low - previous).abs()], axis=1
    ).max(axis=1)
    value = float(true_range.iloc[1:].mean())
    return value if np.isfinite(value) and value > 0 else None


def _equity(state: dict, marks: dict[str, tuple[float, float]]) -> float:
    total = float(state["cash"])
    for position in state["positions"]:
        mark = marks.get(position["ticker"])
        if mark:
            price, fx = mark
            total += float(position["quantity"]) * price * fx
        else:
            total += float(position.get("market_value_pln", 0.0))
    return total


def _correlated_exposure_pln(candidate_ticker: str, frames: dict,
                               positions: list[dict]) -> tuple[float, list[str]]:
    """Measure existing exposure highly correlated with a candidate using point-in-time returns."""
    candidate = frames.get(str(candidate_ticker).upper())
    if candidate is None or len(candidate) < MIN_CORRELATION_OBSERVATIONS + 1:
        return 0.0, []
    candidate_returns = candidate.set_index("Date")["Close"].pct_change()
    exposure, correlated = 0.0, []
    for position in positions:
        ticker = str(position.get("ticker", "")).upper()
        frame = frames.get(ticker)
        if not ticker or frame is None:
            continue
        other_returns = frame.set_index("Date")["Close"].pct_change()
        paired = pd.concat(
            [candidate_returns.rename("candidate"), other_returns.rename("position")],
            axis=1,
        ).dropna().tail(CORRELATION_WINDOW)
        if len(paired) < MIN_CORRELATION_OBSERVATIONS:
            continue
        correlation = paired["candidate"].corr(paired["position"])
        if not np.isfinite(correlation) or correlation < CORRELATION_THRESHOLD:
            continue
        value = _positive(position.get("market_value_pln")) or _positive(position.get("entry_cost_pln")) or 0.0
        exposure += value
        correlated.append(ticker)
    return exposure, correlated


def _update_trailing_stop(position: dict, close: float) -> None:
    """Ratchet a close-confirmed ATR trailing stop; never loosen the active stop."""
    atr = _positive(position.get("atr_at_entry"))
    entry = _positive(position.get("entry_price"))
    if atr is None or entry is None or not np.isfinite(close) or close <= 0:
        return
    high_water = max(_positive(position.get("high_water_price")) or entry, float(close))
    position["high_water_price"] = high_water
    if high_water < entry + atr:
        return
    candidate = high_water - 2.0 * atr
    initial_stop = _positive(position.get("stop_price"))
    current_stop = _positive(position.get("trailing_stop_price")) or initial_stop
    if initial_stop is not None and current_stop is not None:
        position["trailing_stop_price"] = max(initial_stop, current_stop, candidate)


def advance_paper_portfolio(
    state: dict | None,
    forecasts: list[dict],
    histories: dict[str, pd.DataFrame],
    fx_rates: dict[str, float],
    as_of=None,
) -> tuple[dict, list[str]]:
    """Apply new daily bars in chronological order and open eligible next-session positions.

    FX rates are PLN per one unit of quote currency. If a rate is unavailable,
    the trade is skipped rather than mixing currencies or inventing a conversion.
    If stop and target are both touched in one daily candle, stop is assumed first.
    """
    current = empty_paper_state() if state is None else deepcopy(state)
    if not isinstance(current, dict):
        raise ValueError("paper state must be an object")
    current.setdefault("positions", [])
    current.setdefault("closed_trades", [])
    current.setdefault("processed_forecast_ids", [])
    current.setdefault("cash", current.get("starting_cash", INITIAL_CASH_PLN))
    current.setdefault("starting_cash", INITIAL_CASH_PLN)
    current.setdefault("peak_equity", current["starting_cash"])
    current.setdefault("halted", False)
    if not all(isinstance(current.get(key), list) for key in
               ("positions", "closed_trades", "processed_forecast_ids")):
        raise ValueError("paper state lists are malformed")
    if any(not isinstance(item, dict) for item in current["positions"] + current["closed_trades"]):
        raise ValueError("paper state contains a malformed position or trade")
    if not isinstance(current.get("halted"), bool):
        raise ValueError("paper state halted flag is malformed")
    if _positive(current.get("starting_cash")) is None or _positive(current.get("peak_equity")) is None:
        raise ValueError("paper state capital values are malformed")
    try:
        cutoff = pd.Timestamp(as_of or datetime.now(timezone.utc))
        cutoff = cutoff.tz_localize("UTC") if cutoff.tzinfo is None else cutoff.tz_convert("UTC")
        cash = float(current["cash"])
        if not np.isfinite(cash) or cash < 0:
            raise ValueError
    except (TypeError, ValueError, OverflowError):
        raise ValueError("paper state cash or as_of is invalid")

    rates = {"PLN": 1.0}
    for currency, raw_rate in (fx_rates or {}).items():
        rate = _positive(raw_rate)
        if rate is not None:
            rates[str(currency).upper()] = rate

    frames = {}
    marks = {}
    for ticker, raw in (histories or {}).items():
        frame = _history_frame(raw)
        if frame is None:
            continue
        frame = frame.loc[frame["Date"] <= cutoff].copy()
        if frame.empty:
            continue
        frames[str(ticker).upper()] = frame
        currency = _currency(ticker)
        fx = rates.get(currency)
        if fx:
            last = frame.iloc[-1]
            marks[str(ticker).upper()] = (float(last["Close"]), fx)

    forecasts = forecasts if isinstance(forecasts, list) else []
    exit_signals = {}
    for forecast in forecasts:
        if not isinstance(forecast, dict) or forecast.get("source") != "ML Agent":
            continue
        signal = str(forecast.get("latest_signal") or forecast.get("signal") or "").strip().upper()
        if not signal.startswith("SPRZEDAJ"):
            continue
        signal_date = pd.to_datetime(
            forecast.get("last_scanned_session") or forecast.get("signal_date"),
            errors="coerce", utc=True,
        )
        ticker = str(forecast.get("ticker", "")).strip().upper()
        if not ticker or pd.isna(signal_date):
            continue
        previous = exit_signals.get(ticker)
        if previous is None or signal_date > previous:
            exit_signals[ticker] = signal_date

    events = []
    remaining = []
    for position in current["positions"]:
        ticker = str(position.get("ticker", "")).upper()
        frame = frames.get(ticker)
        currency = str(position.get("currency", "")).upper()
        fx = rates.get(currency)
        if frame is None or fx is None:
            remaining.append(position)
            continue
        last_processed = pd.to_datetime(position.get("last_processed_date"), errors="coerce", utc=True)
        if pd.isna(last_processed):
            remaining.append(position)
            continue
        later = frame.loc[frame["Date"] > last_processed]
        exited = False
        for _, bar in later.iterrows():
            low, high = float(bar["Low"]), float(bar["High"])
            stop, target = float(position["stop_price"]), float(position["target_price"])
            trailing = _positive(position.get("trailing_stop_price")) or stop
            active_stop = max(stop, trailing)
            exit_price, reason = None, None
            sell_signal_date = exit_signals.get(ticker)
            entry_date = pd.to_datetime(position.get("entry_date"), errors="coerce", utc=True)
            signal_exit_due = (
                sell_signal_date is not None and not pd.isna(entry_date)
                and sell_signal_date > entry_date and bar["Date"] > sell_signal_date
            )
            if low <= active_stop:
                # A gap below the active stop is filled at the worse session Open.
                reason = "TRAILING_STOP" if active_stop > stop else "STOP"
                exit_price = min(active_stop, float(bar["Open"]))
            elif high >= target:
                # Do not assume price improvement on a gap above the target.
                exit_price, reason = target, "TARGET"
            elif signal_exit_due:
                # A close-confirmed sell signal is executed at the next session Open.
                exit_price, reason = float(bar["Open"]), "SIGNAL_EXIT"
            if exit_price is not None:
                qty = float(position["quantity"])
                proceeds = qty * exit_price * fx
                fee = proceeds * FEE_RATE
                entry_cost = float(position["entry_cost_pln"])
                pnl = proceeds - fee - entry_cost
                cash += proceeds - fee
                current["closed_trades"].append({
                    **position, "exit_date": bar["Date"].isoformat(),
                    "exit_price": exit_price, "exit_fx_pln": fx,
                    "exit_fee_pln": round(fee, 4), "pnl_pln": round(pnl, 4),
                    "return_pct": round(pnl / entry_cost * 100, 4),
                    "exit_reason": reason, "status": "CLOSED",
                })
                events.append(f"{ticker}: zamknięcie {reason}, wynik {pnl:.2f} PLN")
                exited = True
                break
            _update_trailing_stop(position, float(bar["Close"]))
            position["last_processed_date"] = bar["Date"].isoformat()
        if not exited:
            last = frame.iloc[-1]
            position["last_processed_date"] = last["Date"].isoformat()
            position["market_value_pln"] = round(
                float(position["quantity"]) * float(last["Close"]) * fx, 4
            )
            remaining.append(position)
    current["positions"] = remaining
    current["cash"] = round(cash, 4)

    # Session loss guard is independent of the longer-horizon 15% drawdown halt.
    session_key = cutoff.date().isoformat()
    guard = update_daily_loss_guard(current, _equity(current, marks), session_key, 0.02)
    if not guard["allowed"]:
        events.append("PORTFEL: blokada nowych wejść — dzienny limit straty 2%.")

    # Entry happens at the first available Open strictly after the signal session.
    for forecast in forecasts:
        if not isinstance(forecast, dict):
            continue
        if forecast.get("source") != "ML Agent" or forecast.get("status", "Oczekuje") != "Oczekuje":
            continue
        ticker = str(forecast.get("ticker", "")).strip().upper()
        forecast_id = str(forecast.get("id") or
                          f"{ticker}:{forecast.get('signal_date', '')}")
        if not ticker or forecast_id in current["processed_forecast_ids"]:
            continue
        if current["halted"] or current.get("daily_halted", False):
            current["processed_forecast_ids"].append(forecast_id)
            events.append(f"{ticker}: sygnał wejścia wygasł — blokada ryzyka portfela")
            continue
        # Entry follows the original close-of-session decision; a later refresh
        # must not rewrite the signal that was scheduled for the next Open.
        if forecast.get("signal") != "KUP":
            continue
        if forecast.get("quality_gate_passed") is not True:
            continue
        probability = _positive(forecast.get("probability_up"))
        if probability is None or probability < 0.62 or probability > 1.0:
            continue
        if any(p.get("ticker") == ticker for p in current["positions"]):
            current["processed_forecast_ids"].append(forecast_id)
            events.append(f"{ticker}: pominięto — pozycja już otwarta")
            continue
        signal_date = pd.to_datetime(forecast.get("signal_date"), errors="coerce", utc=True)
        if pd.isna(signal_date):
            current["processed_forecast_ids"].append(forecast_id)
            events.append(f"{ticker}: sygnał wygasł — nieprawidłowa data sygnału")
            continue
        # A paper entry is valid only for the first following session. If the
        # provider never supplies that bar, do not resurrect a stale signal later.
        age_days = (cutoff - signal_date).total_seconds() / 86400
        frame = frames.get(ticker)
        if frame is None:
            if age_days > 7:
                current["processed_forecast_ids"].append(forecast_id)
                events.append(f"{ticker}: sygnał wygasł — brak danych wejścia przez ponad 7 dni")
            continue
        next_bars = frame.loc[frame["Date"] > signal_date]
        if next_bars.empty:
            if age_days > 7:
                current["processed_forecast_ids"].append(forecast_id)
                events.append(f"{ticker}: sygnał wygasł — brak kolejnej sesji przez ponad 7 dni")
            continue
        entry_bar = next_bars.iloc[0]
        currency = _currency(ticker)
        fx = rates.get(currency)
        if fx is None:
            current["processed_forecast_ids"].append(forecast_id)
            events.append(f"{ticker}: pominięto — brak kursu {currency}/PLN")
            continue
        currency = _currency(ticker)
        liquidity = liquidity_assessment(frame.loc[frame["Date"] <= signal_date], currency or "")
        action_check = corporate_action_gap_check(frame.loc[frame["Date"] <= signal_date])
        if not liquidity.get("passed"):
            current["processed_forecast_ids"].append(forecast_id)
            events.append(f"{ticker}: pominięto — płynność niewystarczająca ({liquidity.get('status')})")
            continue
        if not action_check.get("clear"):
            current["processed_forecast_ids"].append(forecast_id)
            events.append(f"{ticker}: pominięto — możliwy split/zdarzenie korporacyjne ({action_check.get('status')})")
            continue
        atr = _atr_before(frame, signal_date)
        entry = float(entry_bar["Open"])
        if atr is None or entry <= 0:
            current["processed_forecast_ids"].append(forecast_id)
            events.append(f"{ticker}: pominięto — brak wiarygodnego ATR")
            continue
        current["processed_forecast_ids"].append(forecast_id)
        if len(current["positions"]) >= MAX_POSITIONS:
            events.append(f"{ticker}: pominięto — limit pozycji")
            continue
        equity = _equity(current, marks)
        if equity <= 0:
            current["halted"] = True
            continue
        risk_per_share = STOP_ATR * atr * fx
        risk_budget = equity * RISK_PER_TRADE
        max_position_value = equity * MAX_POSITION_EQUITY
        market = str(forecast.get("market", ""))
        market_value = sum(
            float(p.get("market_value_pln", p.get("entry_cost_pln", 0)))
            for p in current["positions"] if p.get("market") == market
        )
        market_room = max(0.0, equity * MAX_MARKET_EQUITY - market_value)
        cash_room = max(0.0, float(current["cash"]))
        allocation = min(max_position_value, market_room, cash_room)
        correlated_exposure, correlated_tickers = _correlated_exposure_pln(
            ticker, frames, current["positions"]
        )
        correlated_room = max(0.0, equity * MAX_CORRELATED_EXPOSURE - correlated_exposure)
        allocation = min(allocation, correlated_room)
        if allocation <= 0:
            events.append(
                f"{ticker}: pominięto — limit ekspozycji na silnie skorelowane pozycje "
                f"({', '.join(correlated_tickers)})"
            )
            continue
        risk_quantity = risk_budget / risk_per_share if risk_per_share > 0 else 0
        qty = min(risk_quantity, allocation / (entry * fx * (1 + FEE_RATE)))
        if not np.isfinite(qty) or qty <= 0:
            events.append(f"{ticker}: pominięto — brak dostępnego kapitału/limitu ryzyka")
            continue
        notional = qty * entry * fx
        fee = notional * FEE_RATE
        total_cost = notional + fee
        stop = max(entry * 0.01, entry - STOP_ATR * atr)
        target = entry + TARGET_ATR * atr
        if stop >= entry or target <= entry or total_cost > current["cash"] + 1e-8:
            events.append(f"{ticker}: pominięto — nieprawidłowe poziomy lub kapitał")
            continue
        current["cash"] = round(float(current["cash"]) - total_cost, 4)
        position = {
            "forecast_id": forecast_id, "ticker": ticker, "market": market,
            "currency": currency, "quantity": round(qty, 8),
            "entry_date": pd.Timestamp(entry_bar["Date"]).isoformat(),
            "entry_price": entry, "entry_fx_pln": fx,
            "entry_cost_pln": round(total_cost, 4), "entry_fee_pln": round(fee, 4),
            "stop_price": stop, "target_price": target, "atr_at_entry": atr,
            "high_water_price": entry, "trailing_stop_price": stop,
            "last_processed_date": pd.Timestamp(entry_bar["Date"]).isoformat(),
            "market_value_pln": round(notional, 4), "status": "OPEN",
        }
        # The entry-day candle occurs after the modeled Open fill and must be checked too.
        entry_low, entry_high = float(entry_bar["Low"]), float(entry_bar["High"])
        immediate_exit = min(stop, float(entry_bar["Open"])) if entry_low <= stop else (target if entry_high >= target else None)
        if immediate_exit is not None:
            reason = "STOP" if entry_low <= stop else "TARGET"
            proceeds = qty * immediate_exit * fx
            exit_fee = proceeds * FEE_RATE
            pnl = proceeds - exit_fee - total_cost
            current["cash"] = round(float(current["cash"]) + proceeds - exit_fee, 4)
            current["closed_trades"].append({
                **position, "exit_date": pd.Timestamp(entry_bar["Date"]).isoformat(),
                "exit_price": immediate_exit, "exit_fx_pln": fx,
                "exit_fee_pln": round(exit_fee, 4), "pnl_pln": round(pnl, 4),
                "return_pct": round(pnl / total_cost * 100, 4),
                "exit_reason": reason, "status": "CLOSED",
            })
            events.append(f"{ticker}: wejście i zamknięcie {reason} na świecy wejścia, wynik {pnl:.2f} PLN")
        else:
            _update_trailing_stop(position, float(entry_bar["Close"]))
            current["positions"].append(position)
            events.append(f"{ticker}: otwarcie paper {qty:.6f} po {entry:.4f} {currency}")
    equity = _equity(current, marks)
    current["peak_equity"] = max(float(current.get("peak_equity", equity)), equity)
    drawdown = (equity / current["peak_equity"] - 1) if current["peak_equity"] > 0 else 0
    current["drawdown_pct"] = round(drawdown * 100, 4)
    if drawdown <= -0.15:
        current["halted"] = True
        events.append("PORTFEL: blokada nowych wejść — obsunięcie osiągnęło 15%.")
    current["equity_pln"] = round(equity, 4)
    review_closed_trades(current)
    current["learning_summary"] = learning_summary(current)
    current["updated_at"] = datetime.now(timezone.utc).isoformat()
    return current, events


# Independent experimental strategy: daily momentum breakout / trend pullback.
EXPERIMENTAL_INITIAL_CASH_PLN = 2000.0
EXPERIMENTAL_PENDING_MAX_AGE_DAYS = 7
EXPERIMENTAL_MAX_POSITIONS = 4
EXPERIMENTAL_MAX_POSITION_EQUITY = 0.15
EXPERIMENTAL_MAX_TOTAL_EXPOSURE = 0.50
EXPERIMENTAL_RISK_PER_TRADE = 0.005
EXPERIMENTAL_STOP_ATR = 2.0
EXPERIMENTAL_TARGET_ATR = 3.0


def empty_experimental_state(starting_cash: float = EXPERIMENTAL_INITIAL_CASH_PLN) -> dict:
    cash = _positive(starting_cash)
    if cash is None:
        raise ValueError("experimental starting_cash must be finite and positive")
    return {
        "version": 1, "strategy": "MOMENTUM_BREAKOUT_PULLBACK_V1",
        "currency": "PLN", "starting_cash": cash, "cash": cash,
        "positions": [], "pending_entries": [], "closed_trades": [],
        "processed_sessions": [], "learning_log": [], "peak_equity": cash, "halted": False,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }


def _experimental_atr(frame: pd.DataFrame, end_index: int) -> float | None:
    sample = frame.iloc[max(0, end_index - 14):end_index + 1]
    if len(sample) < 15:
        return None
    previous = sample["Close"].shift(1)
    true_range = pd.concat([
        sample["High"] - sample["Low"],
        (sample["High"] - previous).abs(),
        (sample["Low"] - previous).abs(),
    ], axis=1).max(axis=1)
    value = float(true_range.iloc[1:].mean())
    return value if np.isfinite(value) and value > 0 else None


def _experimental_market(ticker: str) -> str:
    symbol = str(ticker).upper()
    if symbol.endswith(".WA"):
        return "GPW"
    if symbol.endswith(".T"):
        return "Japonia"
    if symbol.endswith((".DE", ".AS", ".PA", ".BR", ".LS", ".IR", ".MI", ".OL", ".L", ".SW")):
        return "Europa"
    return "USA"


def advance_experimental_portfolio(
    state: dict | None,
    histories: dict[str, pd.DataFrame],
    fx_rates: dict[str, float],
    as_of=None,
    signal_tickers: set[str] | None = None,
) -> tuple[dict, list[str]]:
    """Run an isolated, forward-only experimental portfolio; never accesses a broker.

    Signals are created from a completed daily bar and filled only at a later
    session Open. Entry rules are either a 20-session high breakout with volume
    confirmation, or a controlled pullback in an established 20/50-day uptrend.
    """
    current = empty_experimental_state() if state is None else deepcopy(state)
    if not isinstance(current, dict):
        raise ValueError("experimental paper state must be an object")
    for key, default in (
        ("positions", []), ("pending_entries", []), ("closed_trades", []),
        ("processed_sessions", []), ("learning_log", []), ("cash", EXPERIMENTAL_INITIAL_CASH_PLN),
        ("starting_cash", EXPERIMENTAL_INITIAL_CASH_PLN),
        ("peak_equity", EXPERIMENTAL_INITIAL_CASH_PLN), ("halted", False),
    ):
        current.setdefault(key, default)
    if any(not isinstance(current.get(key), list) for key in
           ("positions", "pending_entries", "closed_trades", "processed_sessions", "learning_log")):
        raise ValueError("experimental state lists are malformed")
    if not isinstance(current["halted"], bool):
        raise ValueError("experimental halted flag is malformed")
    cutoff = pd.Timestamp(as_of or datetime.now(timezone.utc))
    cutoff = cutoff.tz_localize("UTC") if cutoff.tzinfo is None else cutoff.tz_convert("UTC")
    cash = float(current["cash"])
    if not np.isfinite(cash) or cash < 0:
        raise ValueError("experimental cash is invalid")
    rates = {"PLN": 1.0}
    for currency, raw_rate in (fx_rates or {}).items():
        rate = _positive(raw_rate)
        if rate is not None:
            rates[str(currency).upper()] = rate

    frames, marks = {}, {}
    for ticker, raw in (histories or {}).items():
        frame = _history_frame(raw)
        if frame is None:
            continue
        frame = frame.loc[frame["Date"] <= cutoff].copy().reset_index(drop=True)
        if len(frame) < 55:
            continue
        symbol = str(ticker).upper()
        frames[symbol] = frame
        fx = rates.get(_currency(symbol))
        if fx:
            marks[symbol] = (float(frame.iloc[-1]["Close"]), fx)

    def equity_value():
        total = cash
        for position in current["positions"]:
            mark = marks.get(position["ticker"])
            if mark:
                total += float(position["quantity"]) * mark[0] * mark[1]
            else:
                total += float(position.get("market_value_pln", 0))
        return total

    events = []
    remaining = []
    for position in current["positions"]:
        ticker = position["ticker"]
        frame = frames.get(ticker)
        fx = rates.get(position.get("currency", ""))
        if frame is None or fx is None:
            remaining.append(position)
            continue
        last_date = pd.to_datetime(position.get("last_processed_date"), errors="coerce", utc=True)
        if pd.isna(last_date):
            remaining.append(position)
            continue
        exited = False
        for _, bar in frame.loc[frame["Date"] > last_date].iterrows():
            stop, target = float(position["stop_price"]), float(position["target_price"])
            exit_price, reason = None, None
            if float(bar["Low"]) <= stop:
                exit_price, reason = min(stop, float(bar["Open"])), "STOP"
            elif float(bar["High"]) >= target:
                exit_price, reason = target, "TARGET"
            if exit_price is not None:
                qty = float(position["quantity"])
                proceeds = qty * exit_price * fx
                fee = proceeds * FEE_RATE
                pnl = proceeds - fee - float(position["entry_cost_pln"])
                cash += proceeds - fee
                current["closed_trades"].append({
                    **position, "exit_date": bar["Date"].isoformat(),
                    "exit_price": exit_price, "exit_fee_pln": round(fee, 4),
                    "pnl_pln": round(pnl, 4),
                    "return_pct": round(pnl / float(position["entry_cost_pln"]) * 100, 4),
                    "exit_reason": reason, "status": "CLOSED",
                })
                events.append(f"EXP {ticker}: zamknięcie {reason}, wynik {pnl:.2f} PLN")
                exited = True
                break
            position["last_processed_date"] = bar["Date"].isoformat()
        if not exited:
            last = frame.iloc[-1]
            position["last_processed_date"] = last["Date"].isoformat()
            position["market_value_pln"] = round(
                float(position["quantity"]) * float(last["Close"]) * fx, 4
            )
            remaining.append(position)
    current["positions"] = remaining
    current["cash"] = round(cash, 4)

    session_guard = update_daily_loss_guard(current, equity_value(), cutoff.date().isoformat(), 0.02)
    if not session_guard["allowed"]:
        events.append("EXP PORTFEL: blokada nowych wejść — dzienny limit straty 2%.")

    # Fill pending signals only at the first daily Open strictly after the signal bar.
    pending = []
    for signal in current["pending_entries"]:
        if current["halted"] or current.get("daily_halted", False):
            events.append(f"EXP {signal.get('ticker', 'UNKNOWN')}: sygnał wygasł — blokada ryzyka portfela")
            continue
        ticker = str(signal.get("ticker", "")).strip().upper()
        signal_date = pd.to_datetime(signal.get("signal_date"), errors="coerce", utc=True)
        if pd.isna(signal_date):
            events.append(f"EXP {ticker or 'UNKNOWN'}: sygnał odrzucony — nieprawidłowa data sygnału")
            continue
        signal_age_days = (cutoff - signal_date).total_seconds() / 86400
        if signal_age_days > EXPERIMENTAL_PENDING_MAX_AGE_DAYS:
            events.append(
                f"EXP {ticker}: sygnał wygasł — brak realizacji w ciągu "
                f"{EXPERIMENTAL_PENDING_MAX_AGE_DAYS} dni."
            )
            continue
        frame = frames.get(ticker)
        if frame is None:
            pending.append(signal)
            continue
        later = frame.loc[frame["Date"] > signal_date]
        if later.empty:
            pending.append(signal)
            continue
        # The next-session Open is the only permitted fill. If FX is unavailable
        # for that fill, expire the signal instead of entering late at a stale price.
        bar = later.iloc[0]
        fx = rates.get(signal.get("currency", ""))
        if fx is None:
            events.append(f"EXP {ticker}: sygnał wygasł — brak kursu FX na sesję wejścia")
            continue
        if (len(current["positions"]) >= EXPERIMENTAL_MAX_POSITIONS
                or any(p["ticker"] == ticker for p in current["positions"])):
            events.append(f"EXP {ticker}: sygnał wygasł — limit pozycji lub ticker już otwarty")
            continue
        liquidity = liquidity_assessment(frame.loc[frame["Date"] <= signal_date], signal.get("currency", ""))
        action_check = corporate_action_gap_check(frame.loc[frame["Date"] <= signal_date])
        if not liquidity.get("passed") or not action_check.get("clear"):
            events.append(f"EXP {ticker}: sygnał wygasł — kontrola płynności/zdarzeń korporacyjnych nie przeszła.")
            continue
        atr = _positive(signal.get("atr"))
        entry = float(bar["Open"])
        if atr is None or entry <= 0:
            events.append(f"EXP {ticker}: sygnał odrzucony — brak poprawnego ATR/ceny")
            continue
        equity = equity_value()
        exposure = sum(float(p.get("market_value_pln", p.get("entry_cost_pln", 0)))
                       for p in current["positions"])
        allocation = min(
            equity * EXPERIMENTAL_MAX_POSITION_EQUITY,
            max(0.0, equity * EXPERIMENTAL_MAX_TOTAL_EXPOSURE - exposure),
            cash,
        )
        risk_budget = equity * EXPERIMENTAL_RISK_PER_TRADE
        risk_per_share = EXPERIMENTAL_STOP_ATR * atr * fx
        quantity = min(
            risk_budget / risk_per_share if risk_per_share > 0 else 0,
            allocation / (entry * fx * (1 + FEE_RATE)) if entry > 0 else 0,
        )
        if not np.isfinite(quantity) or quantity <= 0:
            events.append(f"EXP {ticker}: brak wolnego kapitału lub limit ryzyka")
            continue
        notional = quantity * entry * fx
        fee = notional * FEE_RATE
        cost = notional + fee
        stop = entry - EXPERIMENTAL_STOP_ATR * atr
        target = entry + EXPERIMENTAL_TARGET_ATR * atr
        if stop <= 0 or cost > cash + 1e-8:
            events.append(f"EXP {ticker}: nieprawidłowe poziomy lub kapitał")
            continue
        position = {
            "ticker": ticker, "market": signal["market"], "currency": signal["currency"],
            "strategy": signal["setup"], "signal_date": signal["signal_date"],
            "entry_date": bar["Date"].isoformat(), "entry_price": entry,
            "entry_fx_pln": fx, "quantity": round(quantity, 8),
            "entry_cost_pln": round(cost, 4), "entry_fee_pln": round(fee, 4),
            "stop_price": stop, "target_price": target, "atr_at_entry": atr,
            "last_processed_date": bar["Date"].isoformat(),
            "market_value_pln": round(notional, 4), "status": "OPEN",
        }
        cash = round(cash - cost, 4)
        entry_low, entry_high = float(bar["Low"]), float(bar["High"])
        immediate_exit = min(stop, float(bar["Open"])) if entry_low <= stop else (target if entry_high >= target else None)
        if immediate_exit is not None:
            reason = "STOP" if entry_low <= stop else "TARGET"
            proceeds = quantity * immediate_exit * fx
            exit_fee = proceeds * FEE_RATE
            pnl = proceeds - exit_fee - cost
            cash = round(cash + proceeds - exit_fee, 4)
            current["closed_trades"].append({
                **position, "exit_date": bar["Date"].isoformat(),
                "exit_price": immediate_exit, "exit_fee_pln": round(exit_fee, 4),
                "pnl_pln": round(pnl, 4),
                "return_pct": round(pnl / cost * 100, 4),
                "exit_reason": reason, "status": "CLOSED",
            })
            events.append(f"EXP {ticker}: wejście i zamknięcie {reason} na świecy wejścia, wynik {pnl:.2f} PLN")
        else:
            current["positions"].append(position)
            events.append(f"EXP {ticker}: OTWARCIE {signal['setup']} po {entry:.4f} {signal['currency']}")
    current["pending_entries"] = pending
    current["cash"] = round(cash, 4)

    # Create one signal per ticker/session; entries are deliberately deferred to next session.
    processed = set(current["processed_sessions"])
    allowed_signal_tickers = (
        {str(ticker).strip().upper() for ticker in signal_tickers}
        if signal_tickers is not None else set(frames)
    )
    for ticker, frame in frames.items():
        if current["halted"]:
            break
        if ticker not in allowed_signal_tickers:
            continue
        if ticker in {p["ticker"] for p in current["positions"]}:
            continue
        if any(p["ticker"] == ticker for p in current["pending_entries"]):
            continue
        index = len(frame) - 1
        bar = frame.iloc[index]
        session = pd.Timestamp(bar["Date"]).isoformat()
        key = f"{ticker}:{session}"
        if key in processed:
            continue
        prior = frame.iloc[max(0, index - 20):index]
        if len(prior) < 20:
            continue
        close = float(bar["Close"])
        sma20 = float(frame["Close"].iloc[index-19:index+1].mean())
        sma50 = float(frame["Close"].iloc[index-49:index+1].mean())
        prior_high = float(prior["High"].max())
        atr = _experimental_atr(frame, index)
        volume = pd.to_numeric(frame["Volume"], errors="coerce") if "Volume" in frame else None
        volume_ok = False
        if volume is not None and len(volume) >= 21:
            baseline = float(volume.iloc[index-20:index].median())
            current_volume = float(volume.iloc[index])
            volume_ok = np.isfinite(baseline) and baseline > 0 and np.isfinite(current_volume) and current_volume >= baseline * 1.20
        breakout = close > prior_high * 1.001 and close > sma20 > sma50 and volume_ok
        pullback = close > sma50 and sma20 > sma50 and 0.985 * sma20 <= close <= 1.02 * sma20
        setup = "BREAKOUT_20D" if breakout else ("TREND_PULLBACK" if pullback else None)
        processed.add(key)
        if setup is None or atr is None:
            continue
        currency = _currency(ticker)
        fx = rates.get(currency or "")
        if fx is None:
            events.append(f"EXP {ticker}: sygnał {setup} pominięty — brak kursu {currency}/PLN")
            continue
        signal = {
            "ticker": ticker, "market": _experimental_market(ticker),
            "currency": currency, "signal_date": session,
            "atr": atr, "setup": setup,
        }
        current["pending_entries"].append(signal)
        events.append(f"EXP {ticker}: SYGNAŁ {setup}; wejście dopiero na następnej sesji")
    current["processed_sessions"] = sorted(processed)[-2000:]
    equity = equity_value()
    current["peak_equity"] = max(float(current["peak_equity"]), equity)
    drawdown = equity / current["peak_equity"] - 1 if current["peak_equity"] > 0 else 0
    current["drawdown_pct"] = round(drawdown * 100, 4)
    if drawdown <= -0.15:
        current["halted"] = True
        events.append("EXP PORTFEL: blokada nowych wejść po obsunięciu 15%.")
    current["equity_pln"] = round(equity, 4)
    current["updated_at"] = datetime.now(timezone.utc).isoformat()
    return current, events
