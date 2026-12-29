"""Intraday paper trader using completed 5-minute OHLCV bars only.

The ledger is isolated from daily ML/experimental portfolios and never connects to a broker.
"""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from market_safety import update_daily_loss_guard, liquidity_assessment

INITIAL_CASH_PLN = 2000.0
FEE_RATE = 0.001
SLIPPAGE_RATE = 0.0005
MAX_POSITIONS = 2
MAX_POSITION_EQUITY = 0.15
MAX_TOTAL_EXPOSURE = 0.50
RISK_PER_TRADE = 0.005
STOP_ATR = 1.5
TARGET_ATR = 2.0
MAX_HOLDING_BARS = 24
MAX_BAR_AGE_MINUTES = 20
MAX_ENTRY_SIGNAL_AGE_MINUTES = 10


def empty_intraday_state() -> dict:
    return {
        "strategy": "INTRADAY_5M_TREND_MOMENTUM_V1",
        "starting_cash": INITIAL_CASH_PLN, "cash": INITIAL_CASH_PLN,
        "equity_pln": INITIAL_CASH_PLN, "peak_equity": INITIAL_CASH_PLN,
        "positions": [], "closed_trades": [], "signals": [],
        "processed_bars": {}, "learning_log": [], "learning_summary": {},
        "halted": False, "updated_at": None,
    }


def _frame(raw: pd.DataFrame) -> pd.DataFrame | None:
    if not isinstance(raw, pd.DataFrame) or raw.empty or not raw.columns.is_unique:
        return None
    required = {"Date", "Open", "High", "Low", "Close", "Volume"}
    if not required.issubset(raw.columns):
        return None
    out = raw.loc[:, list(required)].copy()
    out["Date"] = pd.to_datetime(out["Date"], errors="coerce", utc=True)
    for col in ("Open", "High", "Low", "Close", "Volume"):
        out[col] = pd.to_numeric(out[col], errors="coerce")
    out = out.dropna(subset=list(required)).sort_values("Date")
    out = out.drop_duplicates("Date", keep="last")
    out = out[(out[["Open", "High", "Low", "Close"]] > 0).all(axis=1) & (out["Volume"] >= 0)]
    if len(out) < 35:
        return None
    return out.reset_index(drop=True)


def _score(frame: pd.DataFrame) -> dict | None:
    close = frame["Close"]
    high, low, volume = frame["High"], frame["Low"], frame["Volume"]
    ema9 = close.ewm(span=9, adjust=False).mean()
    ema21 = close.ewm(span=21, adjust=False).mean()
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1/14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1/14, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    rsi = (100 - 100 / (1 + rs)).fillna(50)
    typical = (high + low + close) / 3
    recent = frame.tail(24)
    vwap = float((typical.tail(24) * volume.tail(24)).sum() / max(float(volume.tail(24).sum()), 1.0))
    vol_base = float(volume.iloc[-21:-1].median())
    vol_ratio = float(volume.iloc[-1] / vol_base) if vol_base > 0 else 0.0
    previous_close = close.shift(1)
    true_range = pd.concat([
        high - low, (high - previous_close).abs(),
        (low - previous_close).abs(),
    ], axis=1).max(axis=1)
    atr = float(true_range.rolling(14).mean().iloc[-1])
    if not np.isfinite(atr) or atr <= 0:
        return None
    last = float(close.iloc[-1])
    prior_high = float(high.iloc[-13:-1].max())
    prior_low = float(low.iloc[-13:-1].min())
    trend_15m_up = bool(last > float(close.iloc[-4]))
    trend_60m_up = bool(last > float(close.iloc[-13]))
    bullish = [
        bool(ema9.iloc[-1] > ema21.iloc[-1]),
        bool(last > vwap),
        bool(52 <= rsi.iloc[-1] <= 75),
        bool(vol_ratio >= 1.15),
        bool(last > prior_high),
    ]
    bearish = [
        bool(ema9.iloc[-1] < ema21.iloc[-1]),
        bool(last < vwap),
        bool(25 <= rsi.iloc[-1] <= 48),
        bool(vol_ratio >= 1.15),
        bool(last < prior_low),
    ]
    up, down = sum(bullish), sum(bearish)
    direction = ("LONG" if up >= 4 and trend_15m_up and trend_60m_up else
                 "SHORT" if down >= 4 and not trend_15m_up and not trend_60m_up else "WAIT")
    confidence = (0.50 + 0.10 * max(up, down)) if direction != "WAIT" else 0.50
    return {
        "direction": direction, "confidence": round(min(confidence, 0.95), 3),
        "score_up": up, "score_down": down, "rsi": round(float(rsi.iloc[-1]), 2),
        "vwap": round(vwap, 6), "volume_ratio": round(vol_ratio, 3),
        "atr": atr, "close": last,
        "trend_15m": "UP" if trend_15m_up else "DOWN",
        "trend_60m": "UP" if trend_60m_up else "DOWN",
    }


def find_intraday_candidates(histories: dict[str, pd.DataFrame], as_of=None) -> list[str]:
    """Return fresh 5m symbols with a directional setup; used to limit 1m confirmation downloads."""
    cutoff = pd.Timestamp(as_of or datetime.now(timezone.utc))
    cutoff = cutoff.tz_localize("UTC") if cutoff.tzinfo is None else cutoff.tz_convert("UTC")
    completed_cutoff = cutoff.floor("5min") - pd.Timedelta(minutes=5)
    candidates = []
    for ticker, raw in (histories or {}).items():
        frame = _frame(raw)
        if frame is None:
            continue
        frame = frame.loc[frame["Date"] <= completed_cutoff].reset_index(drop=True)
        if len(frame) < 35:
            continue
        age = (cutoff - frame.iloc[-1]["Date"]).total_seconds() / 60
        scored = _score(frame)
        if 0 <= age <= MAX_BAR_AGE_MINUTES and scored and scored["direction"] in ("LONG", "SHORT"):
            candidates.append(ticker)
    return candidates


def _one_minute_confirms(raw: pd.DataFrame | None, side: str, cutoff: pd.Timestamp) -> bool:
    frame = _frame(raw) if isinstance(raw, pd.DataFrame) else None
    if frame is None:
        return False
    completed_cutoff = cutoff.floor("min") - pd.Timedelta(minutes=1)
    frame = frame.loc[frame["Date"] <= completed_cutoff]
    if len(frame) < 20:
        return False
    last_stamp = frame.iloc[-1]["Date"]
    age = (cutoff - last_stamp).total_seconds() / 60
    if age < 0 or age > 5:
        return False
    close = frame["Close"]
    ema5 = close.ewm(span=5, adjust=False).mean().iloc[-1]
    ema13 = close.ewm(span=13, adjust=False).mean().iloc[-1]
    return bool(ema5 > ema13) if side == "LONG" else bool(ema5 < ema13)


def _equity(state: dict, marks: dict[str, float]) -> float:
    total = float(state["cash"])
    for p in state["positions"]:
        price = marks.get(p["ticker"], float(p["entry_price"]))
        qty = float(p["quantity"])
        entry = float(p["entry_price"])
        fx = float(p["fx_pln"])
        notional = qty * entry * fx
        unrealized = (price - entry) * qty * fx
        if p["side"] == "SHORT":
            unrealized = -unrealized
        total += notional + unrealized
    return total


def update_intraday_learning(state: dict) -> dict:
    """Create idempotent descriptive reviews; never change live strategy parameters."""
    if not isinstance(state, dict):
        raise ValueError("intraday state must be an object")
    log = state.setdefault("learning_log", [])
    closed = state.get("closed_trades", [])
    if not isinstance(log, list) or not isinstance(closed, list):
        raise ValueError("intraday learning data is malformed")
    reviewed = {str(item.get("trade_id")) for item in log if isinstance(item, dict)}
    for trade in closed:
        if not isinstance(trade, dict):
            continue
        trade_id = str(trade.get("trade_id") or "")
        if not trade_id:
            trade_id = "|".join(str(trade.get(key, "")) for key in
                                ("ticker", "side", "entry_date", "exit_date", "exit_reason"))
            trade["trade_id"] = trade_id
        if trade_id in reviewed:
            continue
        try:
            pnl = float(trade.get("pnl_pln", 0))
        except (TypeError, ValueError):
            pnl = 0.0
        outcome = "WIN" if pnl > 0 else ("LOSS" if pnl < 0 else "BREAKEVEN")
        reason = str(trade.get("exit_reason", "UNKNOWN"))
        if outcome == "WIN":
            lesson = "Dodatni wynik netto po kosztach; obserwuj, czy przewaga powtarza się na większej próbie."
        elif reason == "STOP":
            lesson = "Stop-loss został aktywowany; sprawdź jakość wejścia i zgodność trendów, bez automatycznego luzowania stopa."
        elif reason == "TIME_EXIT":
            lesson = "Momentum nie utrzymało się do limitu czasu; oceniaj selekcję wejść i koszty."
        else:
            lesson = "Ujemny wynik netto; traktuj go jako obserwację, nie dowód przyczyny."
        log.append({
            "trade_id": trade_id, "ticker": trade.get("ticker"),
            "side": trade.get("side"), "market": trade.get("market"),
            "outcome": outcome, "exit_reason": reason,
            "pnl_pln": round(pnl, 4), "return_pct": trade.get("return_pct"),
            "lesson": lesson, "parameter_change": False,
        })
        reviewed.add(trade_id)
    pnl_values = [float(t.get("pnl_pln", 0) or 0) for t in closed if isinstance(t, dict)]
    wins = [value for value in pnl_values if value > 0]
    losses = [value for value in pnl_values if value < 0]
    by_side = {}
    for side in ("LONG", "SHORT"):
        values = [float(t.get("pnl_pln", 0) or 0) for t in closed
                  if isinstance(t, dict) and t.get("side") == side]
        if values:
            by_side[side] = {
                "trades": len(values),
                "win_rate_pct": round(sum(v > 0 for v in values) / len(values) * 100, 2),
                "net_pnl_pln": round(sum(values), 4),
            }
    state["learning_summary"] = {
        "reviewed_trades": len(log), "closed_trades": len(pnl_values),
        "wins": len(wins), "losses": len(losses),
        "win_rate_pct": round(len(wins) / len(pnl_values) * 100, 2) if pnl_values else None,
        "net_pnl_pln": round(sum(pnl_values), 4),
        "average_win_pln": round(float(np.mean(wins)), 4) if wins else None,
        "average_loss_pln": round(float(np.mean(losses)), 4) if losses else None,
        "by_side": by_side,
        "assessment": "DESCRIPTIVE_ONLY" if len(pnl_values) < 20 else "ELIGIBLE_FOR_SHADOW_REVIEW",
        "parameter_change": False,
    }
    return state


def advance_intraday_portfolio(
    state: dict | None, histories: dict[str, pd.DataFrame],
    fx_rates: dict[str, float], markets_open: set[str] | None = None,
    ticker_markets: dict[str, str] | None = None, as_of=None,
    one_minute_histories: dict[str, pd.DataFrame] | None = None,
    open_tickers: set[str] | None = None,
) -> tuple[dict, list[str]]:
    """Process newly completed 5m bars; simulate long and short entries/exits."""
    current = empty_intraday_state() if state is None else deepcopy(state)
    if not isinstance(current, dict):
        raise ValueError("intraday state must be an object")
    base = empty_intraday_state()
    for key, value in base.items():
        current.setdefault(key, value)
    for key in ("positions", "closed_trades", "signals"):
        if not isinstance(current.get(key), list):
            raise ValueError(f"intraday {key} must be a list")
    if not isinstance(current.get("processed_bars"), dict):
        current["processed_bars"] = {}
    if not isinstance(current.get("halted"), bool):
        raise ValueError("intraday halted flag must be boolean")
    cutoff = pd.Timestamp(as_of or datetime.now(timezone.utc))
    cutoff = cutoff.tz_localize("UTC") if cutoff.tzinfo is None else cutoff.tz_convert("UTC")
    rates = {"PLN": 1.0}
    for currency, rate in (fx_rates or {}).items():
        try:
            val = float(rate)
            if np.isfinite(val) and val > 0:
                rates[str(currency).upper()] = val
        except (TypeError, ValueError):
            continue
    market_map = ticker_markets or {}
    open_markets = set(markets_open or set())
    open_symbols = {str(symbol).strip().upper() for symbol in open_tickers} if open_tickers is not None else None
    frames, marks, events = {}, {}, []
    for ticker, raw in (histories or {}).items():
        frame = _frame(raw)
        if frame is None:
            continue
        # Yahoo 5m timestamps label bar starts; never trade on a still-forming candle.
        completed_cutoff = cutoff.floor("5min") - pd.Timedelta(minutes=5)
        frame = frame.loc[frame["Date"] <= completed_cutoff].reset_index(drop=True)
        if len(frame) < 35:
            continue
        frames[ticker] = frame
        marks[ticker] = float(frame.iloc[-1]["Close"])

    cash = float(current["cash"])
    if not np.isfinite(cash) or cash < 0:
        raise ValueError("intraday cash is invalid")

    # Manage positions from bars strictly newer than the last processed timestamp.
    retained = []
    closed_tickers = set()
    for pos in current["positions"]:
        ticker = pos["ticker"]
        frame = frames.get(ticker)
        if frame is None:
            retained.append(pos)
            continue
        last_ts = pd.to_datetime(pos.get("last_processed_bar"), errors="coerce", utc=True)
        if pd.isna(last_ts):
            retained.append(pos)
            continue
        closed = False
        for _, bar in frame.loc[frame["Date"] > last_ts].iterrows():
            side = pos["side"]
            stop, target = float(pos["stop_price"]), float(pos["target_price"])
            px = None
            reason = None
            if side == "LONG":
                if float(bar["Low"]) <= stop:
                    px, reason = min(stop, float(bar["Open"])), "STOP"
                elif float(bar["High"]) >= target:
                    px, reason = target, "TARGET"
            else:
                if float(bar["High"]) >= stop:
                    px, reason = max(stop, float(bar["Open"])), "STOP"
                elif float(bar["Low"]) <= target:
                    px, reason = target, "TARGET"
            held = int(pos.get("bars_held", 0)) + 1
            if px is None and held >= MAX_HOLDING_BARS:
                px, reason = float(bar["Close"]), "TIME_EXIT"
            if px is None:
                pos["bars_held"] = held
                pos["last_processed_bar"] = bar["Date"].isoformat()
                continue
            fx, qty = float(pos["fx_pln"]), float(pos["quantity"])
            exit_px = px * (1 - SLIPPAGE_RATE if side == "LONG" else 1 + SLIPPAGE_RATE)
            entry_px = float(pos["entry_price"])
            gross = (exit_px - entry_px) * qty * fx
            if side == "SHORT":
                gross = -gross
            exit_notional = exit_px * qty * fx
            exit_fee = exit_notional * FEE_RATE
            entry_fee = float(pos["entry_fee_pln"])
            pnl = gross - entry_fee - exit_fee
            if side == "LONG":
                cash += qty * exit_px * fx - exit_fee
            else:
                cash += qty * entry_px * fx + gross - exit_fee
            current["closed_trades"].append({
                **pos, "trade_id": f"{ticker}|{side}|{pos.get('entry_date')}|{bar['Date'].isoformat()}",
                "exit_date": bar["Date"].isoformat(), "exit_price": exit_px,
                "exit_fee_pln": round(exit_fee, 4), "pnl_pln": round(pnl, 4),
                "return_pct": round(pnl / max(float(pos["allocated_pln"]), 1e-9) * 100, 4),
                "exit_reason": reason, "status": "CLOSED",
            })
            events.append(f"INTRADAY {ticker}: {side} zamknięta {reason}, wynik {pnl:+.2f} PLN")
            closed = True
            closed_tickers.add(ticker)
            break
        if not closed:
            pos["last_processed_bar"] = frame.iloc[-1]["Date"].isoformat()
            retained.append(pos)
    current["positions"] = retained
    current["cash"] = round(cash, 4)

    intraday_guard = update_daily_loss_guard(current, _equity(current, marks), cutoff.date().isoformat(), 0.015)
    if not intraday_guard["allowed"]:
        events.append("INTRADAY: blokada nowych wejść — dzienny limit straty 1,5%.")

    # Evaluate every newly completed 5m bar since the previous scan. The first
    # run starts at the latest bar only; backfilled stale bars never create entries.
    for ticker, frame in frames.items():
        market = market_map.get(ticker, "USA")
        previous_stamp = pd.to_datetime(
            current["processed_bars"].get(ticker), errors="coerce", utc=True
        )
        if pd.isna(previous_stamp):
            candidate_indices = [len(frame) - 1]
        else:
            candidate_indices = [
                idx for idx, value in enumerate(frame["Date"])
                if value > previous_stamp
            ]
        for bar_index in candidate_indices:
            stamp = pd.Timestamp(frame.iloc[bar_index]["Date"])
            age = (cutoff - stamp).total_seconds() / 60
            if age < 0:
                continue
            current["processed_bars"][ticker] = stamp.isoformat()
            prefix = frame.iloc[:bar_index + 1]
            if len(prefix) < 35:
                continue
            scored = _score(prefix)
            if scored is None:
                continue
            signal = {
                "ticker": ticker, "market": market, "bar_time": stamp.isoformat(),
                **scored,
                "confidence_note": "heurystyczna zgodność reguł, nie skalibrowane prawdopodobieństwo",
            }
            current["signals"].append(signal)
            current["signals"] = current["signals"][-500:]
            ticker_is_open = (ticker.upper() in open_symbols) if open_symbols is not None else market in open_markets
            if (age > MAX_ENTRY_SIGNAL_AGE_MINUTES or not ticker_is_open
                    or current["halted"] or current.get("daily_halted", False)):
                continue
            if ticker in closed_tickers or scored["direction"] == "WAIT":
                continue
            if not _one_minute_confirms((one_minute_histories or {}).get(ticker), scored["direction"], cutoff):
                events.append(f"INTRADAY {ticker}: sygnał bez wejścia — brak potwierdzenia 1m")
                continue
            if any(p["ticker"] == ticker for p in current["positions"]):
                continue
            if len(current["positions"]) >= MAX_POSITIONS:
                continue
            symbol = str(ticker).upper()
            currency = ("PLN" if symbol.endswith(".WA") else
                        "JPY" if symbol.endswith(".T") else
                        "EUR" if symbol.endswith((".DE", ".AS", ".PA", ".BR", ".LS", ".IR", ".MI")) else
                        "NOK" if symbol.endswith(".OL") else
                        "GBP" if symbol.endswith(".L") else
                        "CHF" if symbol.endswith(".SW") else
                        "USD" if "." not in symbol else None)
            fx = rates.get(currency)
            liquidity = liquidity_assessment(frame.loc[:bar_index], currency, intraday=True)
            if not liquidity.get("passed"):
                events.append(f"INTRADAY {ticker}: bez wejścia — płynność {liquidity.get('status')}")
                continue
            if fx is None:
                events.append(f"INTRADAY {ticker}: sygnał bez wejścia — brak świeżego FX")
                continue
            equity = _equity(current, marks)
            exposure = sum(float(p["allocated_pln"]) for p in current["positions"])
            allocation = min(equity * MAX_POSITION_EQUITY,
                             max(0.0, equity * MAX_TOTAL_EXPOSURE - exposure),
                             float(current["cash"]))
            stop_distance = float(scored["atr"]) * STOP_ATR
            risk_budget = equity * RISK_PER_TRADE
            qty_by_risk = risk_budget / max(stop_distance * fx, 1e-9)
            qty_by_alloc = allocation / max(float(scored["close"]) * fx, 1e-9)
            qty = min(qty_by_risk, qty_by_alloc)
            if qty <= 0 or not np.isfinite(qty):
                continue
            side = scored["direction"]
            raw_entry = float(scored["close"])
            entry = raw_entry * (1 + SLIPPAGE_RATE if side == "LONG" else 1 - SLIPPAGE_RATE)
            notional = qty * entry * fx
            fee = notional * FEE_RATE
            cost = notional + fee
            if cost > float(current["cash"]) + 1e-8:
                continue
            stop = entry - stop_distance if side == "LONG" else entry + stop_distance
            target_distance = float(scored["atr"]) * TARGET_ATR
            target = entry + target_distance if side == "LONG" else entry - target_distance
            if stop <= 0 or target <= 0:
                continue
            position = {
                "ticker": ticker, "market": market, "side": side,
                "entry_date": stamp.isoformat(), "entry_price": entry, "quantity": round(qty, 8),
                "fx_pln": fx, "allocated_pln": round(notional, 4),
                "entry_fee_pln": round(fee, 4), "stop_price": stop, "target_price": target,
                "atr_at_entry": scored["atr"], "bars_held": 0,
                "last_processed_bar": stamp.isoformat(), "confidence": scored["confidence"],
                "status": "OPEN",
            }
            current["positions"].append(position)
            current["cash"] = round(float(current["cash"]) - cost, 4)
            events.append(f"INTRADAY {ticker}: OTWARCIE {side} po {entry:.4f}; score={scored['confidence']:.0%}")
    equity = _equity(current, marks)
    current["equity_pln"] = round(equity, 4)
    current["peak_equity"] = max(float(current.get("peak_equity", INITIAL_CASH_PLN)), equity)
    drawdown = equity / current["peak_equity"] - 1 if current["peak_equity"] > 0 else 0
    current["drawdown_pct"] = round(drawdown * 100, 4)
    if drawdown <= -0.10:
        current["halted"] = True
        events.append("INTRADAY: blokada nowych wejść po obsunięciu 10%.")
    current["cash"] = round(float(current["cash"]), 4)
    update_intraday_learning(current)
    current["updated_at"] = cutoff.isoformat()
    return current, events
