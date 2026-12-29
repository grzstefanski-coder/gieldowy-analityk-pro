"""Shared, conservative market and paper-portfolio safety controls.

All functions are deterministic and broker-free. Missing data fails closed for
new entries; existing positions continue to be managed by their ledgers.
"""
from __future__ import annotations

import math
import pandas as pd

# Median daily traded value in local currency; deliberately conservative floors.
DAILY_TURNOVER_FLOORS = {"PLN": 50000.0, "USD": 50000.0, "EUR": 50000.0,
                         "JPY": 5000000.0, "GBP": 40000.0, "CHF": 40000.0}
INTRADAY_TURNOVER_FLOORS = {"PLN": 2500.0, "USD": 2500.0, "EUR": 2500.0,
                            "JPY": 250000.0, "GBP": 2000.0, "CHF": 2000.0}


def liquidity_assessment(frame: pd.DataFrame, currency: str, *, intraday: bool = False,
                         window: int = 20) -> dict:
    """Assess median traded value; a missing volume series is not considered liquid."""
    if not isinstance(frame, pd.DataFrame) or frame.empty or not {"Close", "Volume"}.issubset(frame.columns):
        return {"passed": False, "status": "missing_volume", "median_turnover": None}
    close = pd.to_numeric(frame["Close"], errors="coerce")
    volume = pd.to_numeric(frame["Volume"], errors="coerce")
    traded = (close * volume).replace([math.inf, -math.inf], float("nan")).dropna().tail(window)
    if len(traded) < min(10, window) or (traded < 0).any():
        return {"passed": False, "status": "insufficient_history", "median_turnover": None}
    median = float(traded.median())
    floors = INTRADAY_TURNOVER_FLOORS if intraday else DAILY_TURNOVER_FLOORS
    floor = floors.get(str(currency).upper())
    if floor is None or not math.isfinite(median):
        return {"passed": False, "status": "unknown_currency", "median_turnover": median}
    return {"passed": median >= floor, "status": "pass" if median >= floor else "below_minimum",
            "median_turnover": round(median, 2), "minimum_turnover": floor,
            "currency": str(currency).upper()}


def update_daily_loss_guard(state: dict, equity: float, session_key: str,
                            max_loss_pct: float = 0.02) -> dict:
    """Track a per-session equity loss and latch a new-entry halt until next session."""
    try:
        value, limit = float(equity), float(max_loss_pct)
    except (TypeError, ValueError, OverflowError):
        value, limit = float("nan"), float("nan")
    if not math.isfinite(value) or value <= 0 or not math.isfinite(limit) or not 0 < limit < 1:
        state["daily_halted"] = True
        state["daily_loss_pct"] = None
        return {"allowed": False, "reason": "invalid_equity_or_limit"}
    key = str(session_key)
    if state.get("daily_session_key") != key:
        state["daily_session_key"] = key
        state["daily_session_start_equity"] = value
        state["daily_halted"] = False
    start = state.get("daily_session_start_equity")
    try:
        start = float(start)
    except (TypeError, ValueError, OverflowError):
        start = float("nan")
    if not math.isfinite(start) or start <= 0:
        state["daily_halted"] = True
        state["daily_loss_pct"] = None
        return {"allowed": False, "reason": "invalid_session_baseline"}
    loss = value / start - 1.0
    state["daily_loss_pct"] = round(loss * 100, 4)
    if loss <= -limit:
        state["daily_halted"] = True
    return {"allowed": not bool(state.get("daily_halted")),
            "reason": "daily_loss_limit" if state.get("daily_halted") else "within_limit",
            "daily_loss_pct": state["daily_loss_pct"]}


EUROPE_VENUES = {
    ".DE": ("XETR", "Europe/Berlin"), ".AS": ("XAMS", "Europe/Amsterdam"),
    ".PA": ("XPAR", "Europe/Paris"), ".BR": ("XBRU", "Europe/Brussels"),
    ".LS": ("XLIS", "Europe/Lisbon"), ".IR": ("XDUB", "Europe/Dublin"),
    ".MI": ("XMIL", "Europe/Rome"), ".OL": ("XOSL", "Europe/Oslo"),
    ".L": ("XLON", "Europe/London"), ".SW": ("XSWX", "Europe/Zurich"),
}


def exchange_calendar_for_ticker(market: str, ticker: str | None = None) -> str | None:
    """Resolve a venue-specific calendar; unknown European suffixes fall back to Xetra."""
    if market == "Europa" and ticker:
        symbol = str(ticker).strip().upper()
        for suffix, (calendar, _timezone) in EUROPE_VENUES.items():
            if symbol.endswith(suffix):
                return calendar
    return {"USA": "XNYS", "Japonia": "XTKS", "GPW": "XWAR", "Europa": "XETR"}.get(str(market))


def exchange_timezone_for_ticker(market: str, ticker: str | None = None) -> str | None:
    """Return local venue timezone for session-date comparisons."""
    if market == "Europa" and ticker:
        symbol = str(ticker).strip().upper()
        for suffix, (_calendar, timezone_name) in EUROPE_VENUES.items():
            if symbol.endswith(suffix):
                return timezone_name
    return {"USA": "America/New_York", "Japonia": "Asia/Tokyo",
            "GPW": "Europe/Warsaw", "Europa": "Europe/Berlin"}.get(str(market))


def exchange_session_open(market: str, instant, ticker: str | None = None) -> bool | None:
    """Return venue-specific exchange-calendars status, or None when unavailable."""
    name = exchange_calendar_for_ticker(market, ticker)
    if not name:
        return None
    try:
        import exchange_calendars as xcals
        ts = pd.Timestamp(instant)
        ts = ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")
        calendar = xcals.get_calendar(name)
        if market == "GPW":
            # Include the closing auction window retained by the worker's 17:05 cutoff.
            session = pd.Timestamp(ts.date())
            if not calendar.is_session(session):
                return False
            local = ts.tz_convert("Europe/Warsaw")
            minute_of_day = local.hour * 60 + local.minute
            return bool(calendar.is_session(session) and 9 * 60 <= minute_of_day < 17 * 60 + 5)
        return bool(calendar.is_open_on_minute(ts))
    except Exception:
        return None


def corporate_action_gap_check(frame: pd.DataFrame, threshold_pct: float = 35.0) -> dict:
    """Flag recent split-like discontinuities; do not infer or auto-correct an action."""
    if not isinstance(frame, pd.DataFrame) or len(frame) < 3 or "Close" not in frame:
        return {"clear": False, "status": "insufficient_history"}
    close = pd.to_numeric(frame["Close"], errors="coerce").dropna()
    if len(close) < 3 or (close <= 0).any():
        return {"clear": False, "status": "invalid_prices"}
    gaps = close.pct_change().dropna().tail(2).abs() * 100
    maximum = float(gaps.max()) if not gaps.empty else 0.0
    return {"clear": maximum < threshold_pct,
            "status": "clear" if maximum < threshold_pct else "possible_corporate_action_or_extreme_gap",
            "max_abs_gap_pct": round(maximum, 3)}
