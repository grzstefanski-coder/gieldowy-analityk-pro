"""Scheduled market scanner for Gieldowy Analityk PRO.

Runs independently of Streamlit. Requires SUPABASE_URL and SUPABASE_SECRET_KEY
in the process environment. It only records paper forecasts; it never places orders.
"""
from __future__ import annotations

import json
import os
import sys
import time as time_module
from datetime import datetime, time, timezone
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests
import yfinance as yf

from signal_engine import TARGET_RETURN_THRESHOLD, train_and_signal, train_horizon_suite, compare_oos_strategy_benchmarks, calibrate_probability, detect_breakout_setup, score_breakout_candidate, analyze_breakout_context, analyze_trend_momentum, assess_breakout_risk_reward, assess_liquidity_quality, validate_market_data, apply_trend_buy_filter, apply_volatility_buy_filter, apply_market_regime_buy_filter
from notifications import (
    email_settings, send_email, reserve_instant_alert, reserve_daily_report,
    format_opportunity_alert, format_daily_report, update_work_activity,
    reserve_work_report, format_work_report,
)
from paper_trading import empty_paper_state, advance_paper_portfolio, empty_experimental_state, advance_experimental_portfolio
from market_intelligence import fetch_symbol_intelligence, merge_intelligence_record, select_due_symbols, format_intelligence_digest
from intraday_trading import empty_intraday_state, advance_intraday_portfolio, find_intraday_candidates
from market_data_sources import cross_check_daily_close
from market_safety import exchange_calendar_for_ticker, exchange_session_open, exchange_timezone_for_ticker

HORIZON = 10
UNIVERSE = {
    "GPW": {
        "benchmark": "WIG20.WA", "tz": "Europe/Warsaw",
        "symbols": ["PKN.WA", "KGH.WA", "ALE.WA", "PKO.WA", "PZU.WA", "CDR.WA", "DNP.WA", "EBP.WA"],
    },
    "USA": {
        "benchmark": "^GSPC", "tz": "America/New_York",
        "symbols": ["AAPL", "MSFT", "NVDA", "AMZN", "META", "TSLA", "GOOGL", "JPM", "AMD"],
    },
    "Europa": {
        "benchmark": "^STOXX50E", "tz": "Europe/Berlin",
        "symbols": ["SAP.DE", "ASML.AS", "SIE.DE", "MC.PA", "OR.PA", "AIR.PA", "SAN.PA", "ALV.DE",
                    "BPOST.BR", "EDP.LS", "RYA.IR", "ENI.MI", "EQNR.OL", "HSBA.L", "NESN.SW"],
    },
    "Japonia": {
        "benchmark": "^N225", "tz": "Asia/Tokyo",
        "symbols": ["8031.T", "8058.T", "7203.T", "6758.T", "8306.T", "9984.T", "6501.T", "9432.T"],
    },
}


def market_is_open(market: str, now_utc: datetime | None = None,
                   ticker: str | None = None) -> bool:
    """Check the instrument's own exchange calendar, with a conservative hours fallback."""
    cfg = UNIVERSE.get(market)
    if cfg is None:
        return False
    instant = now_utc or datetime.now(timezone.utc)
    if instant.tzinfo is None:
        instant = instant.replace(tzinfo=timezone.utc)
    calendar_status = exchange_session_open(market, instant, ticker=ticker)
    if calendar_status is not None:
        return calendar_status
    timezone_name = exchange_timezone_for_ticker(market, ticker) or cfg["tz"]
    local = instant.astimezone(ZoneInfo(timezone_name))
    if local.weekday() >= 5:
        return False
    current = local.time().replace(tzinfo=None)
    if market == "USA":
        return time(9, 30) <= current < time(16, 0)
    if market == "Japonia":
        return time(9, 0) <= current < time(15, 30) and not (time(11, 30) <= current < time(12, 30))
    if market == "GPW":
        return time(9, 0) <= current < time(17, 5)
    return time(9, 0) <= current < time(17, 30)


def has_current_session_bar(hist: pd.DataFrame, market: str,
                           now_utc: datetime | None = None,
                           ticker: str | None = None) -> bool:
    """Require a bar dated today in the exchange's local calendar before creating signals.

    This conservative check also suppresses signal creation on exchange holidays
    without relying on a hand-maintained holiday list.
    """
    cfg = UNIVERSE.get(market)
    if (cfg is None or not isinstance(hist, pd.DataFrame) or hist.empty
            or not hist.columns.is_unique or "Date" not in hist):
        return False
    try:
        instant = now_utc or datetime.now(timezone.utc)
        if instant.tzinfo is None:
            instant = instant.replace(tzinfo=timezone.utc)
        timezone_name = exchange_timezone_for_ticker(market, ticker) or cfg["tz"]
        local_date = instant.astimezone(ZoneInfo(timezone_name)).date()
        parsed = pd.to_datetime(hist["Date"], errors="coerce", utc=True)
        if parsed.empty or parsed.isna().any():
            return False
        return parsed.iloc[-1].date() == local_date
    except (TypeError, ValueError, OverflowError):
        return False


def market_scan_window(market: str, now_utc: datetime | None = None,
                       ticker: str | None = None) -> bool:
    """Allow scans only after a real exchange session, including holidays and early closes.

    Europe is a multi-venue market: without a ticker, a scan window is active when
    at least one configured venue has completed a session. Per-symbol checks use
    that symbol's own exchange calendar before creating a new forecast.
    """
    cfg = UNIVERSE.get(market)
    if cfg is None:
        return False
    instant = now_utc or datetime.now(timezone.utc)
    if instant.tzinfo is None:
        instant = instant.replace(tzinfo=timezone.utc)
    if market == "Europa" and ticker is None:
        return any(
            market_scan_window(market, instant, ticker=symbol)
            for symbol in cfg.get("symbols", [])
        )

    timezone_name = exchange_timezone_for_ticker(market, ticker) or cfg["tz"]
    local = instant.astimezone(ZoneInfo(timezone_name))
    if local.weekday() >= 5:
        return False

    calendar_name = exchange_calendar_for_ticker(market, ticker)
    if calendar_name:
        try:
            import exchange_calendars as xcals

            calendar = xcals.get_calendar(calendar_name)
            session = pd.Timestamp(local.date())
            if not calendar.is_session(session):
                return False
            close_utc = pd.Timestamp(calendar.session_close(session))
            close_utc = (
                close_utc.tz_localize("UTC")
                if close_utc.tzinfo is None else close_utc.tz_convert("UTC")
            )
            # Wait five minutes after the official close for the daily bar to settle.
            return pd.Timestamp(instant) >= close_utc + pd.Timedelta(minutes=5)
        except Exception:
            # Keep a bounded-hours fallback if the calendar package lacks a venue
            # or its local calendar data cannot be loaded. Never treat a known
            # non-session as a session: that case returned False above.
            pass

    fallback_close_times = {
        "XNYS": time(16, 0), "XTKS": time(15, 30), "XWAR": time(17, 5),
        "XETR": time(17, 30), "XAMS": time(17, 30), "XPAR": time(17, 30),
        "XBRU": time(17, 30), "XLIS": time(16, 30), "XDUB": time(16, 30),
        "XMIL": time(17, 30), "XOSL": time(16, 20), "XLON": time(16, 30),
        "XSWX": time(17, 30),
    }
    close_time = fallback_close_times.get(calendar_name or "")
    if close_time is None:
        close_time = {
            "USA": time(16, 0), "Japonia": time(15, 30),
            "GPW": time(17, 5), "Europa": time(17, 30),
        }.get(market)
    return bool(close_time and local.time().replace(tzinfo=None) >= close_time)


def download_yahoo_history(symbol: str, period: str = "3y", interval: str = "1d",
                           retries: int = 2, timeout: int = 20) -> pd.DataFrame:
    """Download Yahoo history with bounded retries and a finite timeout."""
    ticker = str(symbol).strip()
    period_value, interval_value = str(period).strip(), str(interval).strip()
    try:
        retry_count, timeout_value = int(retries), int(timeout)
        if (not ticker or not period_value or not interval_value
                or isinstance(retries, bool) or float(retries) != retry_count
                or retry_count < 0 or retry_count > 4
                or isinstance(timeout, bool) or float(timeout) != timeout_value
                or timeout_value < 1 or timeout_value > 60):
            raise ValueError
    except (TypeError, ValueError, OverflowError):
        raise ValueError("Nieprawidłowa konfiguracja pobierania danych Yahoo Finance.")
    last_error = None
    for attempt in range(retry_count + 1):
        try:
            raw = yf.download(
                ticker, period=period_value, interval=interval_value,
                auto_adjust=True, progress=False, threads=False,
                timeout=timeout_value,
            )
            if isinstance(raw, pd.DataFrame) and not raw.empty:
                return raw
        except Exception as exc:
            last_error = exc
        if attempt < retry_count:
            time_module.sleep(1.0 * (2 ** attempt))
    if last_error is not None:
        raise RuntimeError(
            f"Yahoo Finance nie zwrócił danych dla {ticker} po {retry_count + 1} próbach: "
            f"{type(last_error).__name__}: {last_error}"
        ) from last_error
    return pd.DataFrame()


def normalize_intraday_history(raw: pd.DataFrame, symbol: str) -> pd.DataFrame:
    """Normalize 5-minute vendor bars while preserving exact timestamps."""
    if raw is None or not isinstance(raw, pd.DataFrame) or raw.empty:
        return pd.DataFrame()
    data = raw
    if isinstance(data.columns, pd.MultiIndex):
        if symbol in data.columns.get_level_values(0):
            data = data[symbol]
        elif symbol in data.columns.get_level_values(-1):
            data = data.xs(symbol, axis=1, level=-1)
        else:
            return pd.DataFrame()
    data = data.copy()
    data.columns = [str(col).title() for col in data.columns]
    if not data.columns.is_unique:
        return pd.DataFrame()
    data = data.rename_axis("Date").reset_index()
    if not {"Date", "Open", "High", "Low", "Close", "Volume"}.issubset(data.columns):
        return pd.DataFrame()
    data["Date"] = pd.to_datetime(data["Date"], errors="coerce", utc=True)
    for column in ("Open", "High", "Low", "Close", "Volume"):
        data[column] = pd.to_numeric(data[column], errors="coerce")
    data = data.dropna(subset=["Date", "Open", "High", "Low", "Close", "Volume"])
    data = data.sort_values("Date").drop_duplicates("Date", keep="last")
    valid_ohlc = (
        (data["Open"] > 0) & (data["High"] > 0) & (data["Low"] > 0)
        & (data["Close"] > 0) & (data["High"] >= data[["Open", "Close", "Low"]].max(axis=1))
        & (data["Low"] <= data[["Open", "Close", "High"]].min(axis=1))
        & (data["Volume"] >= 0)
    )
    return data.loc[valid_ohlc].reset_index(drop=True)


def supabase_config() -> tuple[str, str]:
    url = os.environ.get("SUPABASE_URL", "").strip().rstrip("/")
    key = os.environ.get("SUPABASE_SECRET_KEY", "").strip()
    if not url or not key:
        raise RuntimeError("Brak SUPABASE_URL lub SUPABASE_SECRET_KEY w GitHub Actions Secrets.")
    for suffix in ("/rest/v1/app_state", "/rest/v1"):
        if url.lower().endswith(suffix):
            url = url[:-len(suffix)].rstrip("/")
            break
    return url, key


def supabase_headers(key: str) -> dict:
    headers = {"apikey": key, "Content-Type": "application/json", "Prefer": "return=minimal"}
    # Supabase sb_secret keys are API keys, not JWT bearer tokens.
    if key.startswith("eyJ"):
        headers["Authorization"] = f"Bearer {key}"
    return headers


def load_forecast_state(url: str, key: str) -> dict:
    notification_column_available = True
    params = {"id": "eq.1", "select": "forecasts,updated_at,notification_state"}
    response = requests.get(
        f"{url}/rest/v1/app_state", params=params,
        headers=supabase_headers(key), timeout=25,
    )
    if response.status_code == 400 and "notification_state" in (response.text or ""):
        # Existing Supabase projects can keep scanning without notifications until migration is applied.
        notification_column_available = False
        response = requests.get(
            f"{url}/rest/v1/app_state",
            params={"id": "eq.1", "select": "forecasts,updated_at"},
            headers=supabase_headers(key), timeout=25,
        )
    response.raise_for_status()
    rows = response.json()
    if not isinstance(rows, list):
        raise RuntimeError("Supabase zwrócił nieprawidłowy format rekordu app_state.")
    if not rows:
        bootstrap = requests.post(
            f"{url}/rest/v1/app_state",
            params={"on_conflict": "id"},
            headers={**supabase_headers(key), "Prefer": "resolution=ignore-duplicates,return=minimal"},
            json={"id": 1, "portfolio": {"starting_cash": 2000.0, "cash": 2000.0, "trades": []},
                  "forecasts": [], "updated_at": datetime.now(timezone.utc).isoformat()},
            timeout=25,
        )
        bootstrap.raise_for_status()
        response = requests.get(
            f"{url}/rest/v1/app_state",
            params={"id": "eq.1", "select": "forecasts,updated_at,notification_state"}
            if notification_column_available else
            {"id": "eq.1", "select": "forecasts,updated_at"},
            headers=supabase_headers(key), timeout=25,
        )
        if response.status_code == 400 and "notification_state" in (response.text or ""):
            notification_column_available = False
            response = requests.get(
                f"{url}/rest/v1/app_state",
                params={"id": "eq.1", "select": "forecasts,updated_at"},
                headers=supabase_headers(key), timeout=25,
            )
        response.raise_for_status()
        rows = response.json()
        if not isinstance(rows, list):
            raise RuntimeError("Supabase zwrócił nieprawidłowy format rekordu app_state po inicjalizacji.")
        if not rows:
            raise RuntimeError("Nie udało się utworzyć ani odczytać rekordu app_state w Supabase.")
    forecasts = rows[0].get("forecasts") or []
    if not isinstance(forecasts, list):
        raise RuntimeError("Pole forecasts w Supabase nie jest listą.")
    revision = rows[0].get("updated_at")
    if not isinstance(revision, str) or not revision.strip():
        raise RuntimeError("Rekord app_state nie zawiera wersji updated_at; odmowa niezabezpieczonego zapisu.")
    notification_state = rows[0].get("notification_state") or {
        "alert_date": None, "alerts_sent": 0, "daily_report_date": None
    }
    if not isinstance(notification_state, dict):
        notification_state = {"alert_date": None, "alerts_sent": 0, "daily_report_date": None}
    return {
        "forecasts": forecasts, "updated_at": revision,
        "notification_state": notification_state,
        "notifications_enabled": notification_column_available,
    }


def load_forecasts(url: str, key: str) -> list[dict]:
    return load_forecast_state(url, key)["forecasts"]


def save_forecasts(url: str, key: str, forecasts: list[dict],
                   expected_updated_at: str,
                   notification_state: dict | None = None) -> None:
    # Compare-and-swap prevents a stale scheduled run from overwriting a newer app/scanner write.
    if not isinstance(expected_updated_at, str) or not expected_updated_at.strip():
        raise RuntimeError("Brak wersji updated_at; odmowa niezabezpieczonego zapisu prognoz.")
    params = {"id": "eq.1", "updated_at": f"eq.{expected_updated_at}"}
    payload = {"forecasts": forecasts, "updated_at": datetime.now(timezone.utc).isoformat()}
    if notification_state is not None:
        if not isinstance(notification_state, dict):
            raise RuntimeError("Nieprawidłowy stan powiadomień; odmowa zapisu.")
        payload["notification_state"] = notification_state
    response = requests.patch(
        f"{url}/rest/v1/app_state",
        params=params,
        headers={**supabase_headers(key), "Prefer": "return=representation"},
        json=payload,
        timeout=25,
    )
    response.raise_for_status()
    try:
        rows = response.json()
    except ValueError:
        rows = []
    if not isinstance(rows, list) or not rows:
        raise RuntimeError("Konflikt zapisu prognoz: stan Supabase zmienił się od ostatniego odczytu; bezpiecznie pominięto nadpisanie.")



def load_paper_state(url: str, key: str) -> tuple[dict, str | None, bool]:
    """Load the isolated forward paper ledger; a missing migration disables it safely."""
    response = requests.get(
        f"{url}/rest/v1/paper_portfolio",
        params={"id": "eq.1", "select": "state,updated_at"},
        headers=supabase_headers(key), timeout=25,
    )
    if response.status_code in (400, 404) and "paper_portfolio" in (response.text or ""):
        print("PAPER TRADING WYŁĄCZONY: uruchom supabase_paper_trading_migration.sql.")
        return empty_paper_state(), None, False
    response.raise_for_status()
    rows = response.json()
    if not isinstance(rows, list):
        raise RuntimeError("Supabase zwrócił nieprawidłowy format paper_portfolio.")
    if not rows:
        initial = empty_paper_state()
        created = requests.post(
            f"{url}/rest/v1/paper_portfolio",
            params={"on_conflict": "id"},
            headers={**supabase_headers(key), "Prefer": "resolution=ignore-duplicates,return=minimal"},
            json={"id": 1, "state": initial, "updated_at": datetime.now(timezone.utc).isoformat()},
            timeout=25,
        )
        created.raise_for_status()
        response = requests.get(
            f"{url}/rest/v1/paper_portfolio",
            params={"id": "eq.1", "select": "state,updated_at"},
            headers=supabase_headers(key), timeout=25,
        )
        response.raise_for_status()
        rows = response.json()
        if not isinstance(rows, list) or not rows:
            raise RuntimeError("Nie udało się zainicjalizować paper_portfolio.")
    state = rows[0].get("state")
    revision = rows[0].get("updated_at")
    if not isinstance(state, dict) or not isinstance(revision, str) or not revision.strip():
        raise RuntimeError("Nieprawidłowy stan lub brak wersji paper_portfolio; odmowa zapisu.")
    return state, revision, True


def save_paper_state(url: str, key: str, state: dict, expected_updated_at: str) -> None:
    """Compare-and-swap save: never overwrite a newer paper ledger."""
    if not isinstance(expected_updated_at, str) or not expected_updated_at.strip():
        raise RuntimeError("Brak wersji paper_portfolio; odmowa niezabezpieczonego zapisu.")
    response = requests.patch(
        f"{url}/rest/v1/paper_portfolio",
        params={"id": "eq.1", "updated_at": f"eq.{expected_updated_at}"},
        headers={**supabase_headers(key), "Prefer": "return=representation"},
        json={"state": state, "updated_at": datetime.now(timezone.utc).isoformat()},
        timeout=25,
    )
    response.raise_for_status()
    try:
        rows = response.json()
    except ValueError:
        rows = []
    if not isinstance(rows, list) or not rows:
        raise RuntimeError("Konflikt zapisu paper trading: stan bazy zmienił się od ostatniego odczytu.")


def ticker_currency(symbol: str) -> str | None:
    ticker = str(symbol).strip().upper()
    if ticker.endswith(".WA"):
        return "PLN"
    if ticker.endswith(".T"):
        return "JPY"
    if ticker.endswith((".DE", ".AS", ".PA")):
        return "EUR"
    if ticker.endswith(".L"):
        return "GBP"
    if ticker.endswith(".SW"):
        return "CHF"
    if ticker and "." not in ticker:
        return "USD"
    return None


def latest_fresh_fx_rate(raw: pd.DataFrame, as_of=None, max_age_days: int = 5) -> float | None:
    """Return the latest positive FX close only when its timestamp is recent and verifiable."""
    if not isinstance(raw, pd.DataFrame) or raw.empty or "Close" not in raw:
        return None
    if isinstance(max_age_days, bool) or not isinstance(max_age_days, int) or not 0 <= max_age_days <= 10:
        return None
    try:
        cutoff = pd.Timestamp(as_of or datetime.now(timezone.utc))
        cutoff = cutoff.tz_localize("UTC") if cutoff.tzinfo is None else cutoff.tz_convert("UTC")
        dates = raw["Date"] if "Date" in raw.columns else raw.index
        parsed_dates = pd.to_datetime(dates, errors="coerce", utc=True)
        close = raw["Close"]
        if isinstance(close, pd.DataFrame):
            close = close.iloc[:, 0]
        values = pd.to_numeric(close, errors="coerce")
        valid = pd.DataFrame({"date": list(parsed_dates), "close": list(values)}).dropna()
        valid = valid.loc[(valid["close"] > 0) & (valid["date"] <= cutoff)]
        if valid.empty:
            return None
        latest = valid.iloc[-1]
        age_days = (cutoff.date() - latest["date"].date()).days
        rate = float(latest["close"])
        return rate if 0 <= age_days <= max_age_days and np.isfinite(rate) else None
    except (TypeError, ValueError, OverflowError):
        return None


def load_paper_fx_rates(tickers: set[str]) -> dict[str, float]:
    """Fetch recent PLN conversion rates; stale or unverifiable quotes block foreign entries."""
    currencies = {ticker_currency(ticker) for ticker in tickers}
    rates = {"PLN": 1.0}
    for currency in sorted(c for c in currencies if c and c != "PLN"):
        try:
            raw = download_yahoo_history(f"{currency}PLN=X", period="5d", interval="1d")
            rate = latest_fresh_fx_rate(raw)
            if rate is not None:
                rates[currency] = rate
            else:
                print(f"PAPER FX {currency}/PLN: pominięto brak świeżego, datowanego kursu.")
        except Exception as exc:
            print(f"PAPER FX {currency}/PLN: błąd {type(exc).__name__}: {exc}")
    return rates


def normalize_history(raw: pd.DataFrame, symbol: str) -> pd.DataFrame:
    if raw is None or not isinstance(raw, pd.DataFrame) or raw.empty:
        return pd.DataFrame()
    data = raw
    if isinstance(data.columns, pd.MultiIndex):
        if symbol in data.columns.get_level_values(0):
            data = data[symbol]
        elif symbol in data.columns.get_level_values(-1):
            data = data.xs(symbol, axis=1, level=-1)
        else:
            return pd.DataFrame()
    data = data.copy()
    data.columns = [str(c).title() for c in data.columns]
    if not data.columns.is_unique:
        return pd.DataFrame()
    data = data.rename_axis("Date").reset_index()
    if "Date" not in data or "Close" not in data:
        return pd.DataFrame()
    # Preserve the exchange-local calendar date before normalizing to UTC midnight.
    # Direct utc=True conversion can move Tokyo/European midnight bars to the prior date.
    parsed_dates = pd.to_datetime(data["Date"], errors="coerce")
    if isinstance(parsed_dates.dtype, pd.DatetimeTZDtype):
        data["Date"] = pd.to_datetime(parsed_dates.dt.date, errors="coerce", utc=True)
    else:
        data["Date"] = pd.to_datetime(parsed_dates, errors="coerce", utc=True)
    data["Close"] = pd.to_numeric(data["Close"], errors="coerce")
    data = data.dropna(subset=["Date", "Close"])
    data = data[data["Close"].map(lambda value: pd.notna(value) and value > 0)]
    # Duplicate timestamps and out-of-order vendor rows must not enter indicators
    # or the ML validation split. Keep the last vendor observation per session.
    data = data.sort_values("Date").drop_duplicates(subset=["Date"], keep="last")
    dropped_invalid_ohlc = 0
    ohlc_columns = {"Open", "High", "Low", "Close"}
    if ohlc_columns.issubset(data.columns):
        for column in ohlc_columns:
            data[column] = pd.to_numeric(data[column], errors="coerce")
        finite_positive = pd.Series(True, index=data.index)
        for column in ohlc_columns:
            finite_positive &= np.isfinite(data[column]) & (data[column] > 0)
        coherent = (
            finite_positive
            & (data["High"] >= data[["Open", "Close", "Low"]].max(axis=1))
            & (data["Low"] <= data[["Open", "Close", "High"]].min(axis=1))
        )
        invalid_count = int((~coherent).sum())
        # A tiny number of malformed vendor bars can occur in long adjusted
        # histories. Drop only isolated bad rows; if corruption is widespread,
        # retain the evidence so the strict downstream validator fails closed.
        tolerance = max(3, int(len(data) * 0.01))
        if 0 < invalid_count <= tolerance:
            data = data.loc[coherent].copy()
            dropped_invalid_ohlc = invalid_count
    if "Volume" in data:
        data["Volume"] = pd.to_numeric(data["Volume"], errors="coerce")
        data.loc[data["Volume"] < 0, "Volume"] = float("nan")
    result = data.reset_index(drop=True)
    result.attrs["dropped_invalid_ohlc_rows"] = dropped_invalid_ohlc
    return result


def validate_signal_history(hist: pd.DataFrame) -> dict:
    """Require complete, internally consistent OHLCV bars before scoring a symbol."""
    if (not isinstance(hist, pd.DataFrame) or hist.empty
            or not hist.columns.is_unique):
        return {"valid": False, "issues": ["Brak historii notowań lub nieprawidłowa tabela."]}
    required = {"Open", "High", "Low", "Close", "Volume"}
    missing = sorted(required - set(hist.columns))
    if missing:
        return {"valid": False, "issues": ["Brak wymaganych kolumn OHLCV: " + ", ".join(missing)]}
    result = validate_market_data(hist)
    if not result.get("valid", False):
        return result
    return {"valid": True, "issues": [], "rows": result.get("rows", len(hist))}


def build_oos_strategy_benchmark(symbol: str, hist: pd.DataFrame,
                                 predictions: list[dict],
                                 horizon: int = HORIZON,
                                 round_trip_cost_pct: float = 0.20) -> dict:
    """Create a compact, diagnostic-only benchmark summary for one ticker."""
    try:
        comparison = compare_oos_strategy_benchmarks(
            {str(symbol).upper(): hist},
            {str(symbol).upper(): predictions},
            horizon=horizon,
            round_trip_cost_pct=round_trip_cost_pct,
        )
        return {
            "status": comparison.get("status", "unavailable"),
            "horizon": comparison.get("horizon", horizon),
            "round_trip_cost_pct": comparison.get("round_trip_cost_pct", round_trip_cost_pct),
            "oos_signal_count": comparison.get("oos_signal_count", 0),
            "oos_window_start": comparison.get("oos_window_start"),
            "oos_window_end": comparison.get("oos_window_end"),
            "strategies": comparison.get("strategies", {}),
            "reason": comparison.get("reason"),
            "paper_trading_eligible": False,
        }
    except Exception as exc:
        return {
            "status": "error", "horizon": horizon,
            "round_trip_cost_pct": round_trip_cost_pct,
            "oos_signal_count": 0, "strategies": {},
            "reason": f"Benchmark niedostępny: {type(exc).__name__}.",
            "paper_trading_eligible": False,
        }


def history_is_fresh(hist: pd.DataFrame, now_utc: datetime | None = None,
                     max_age_days: int = 7) -> bool:
    """Reject missing, future-dated, or stale daily bars before generating signals."""
    if (not isinstance(hist, pd.DataFrame) or hist.empty
            or not hist.columns.is_unique or "Date" not in hist):
        return False
    try:
        limit = int(max_age_days)
        if (isinstance(max_age_days, bool) or float(max_age_days) != limit
                or limit < 0):
            return False
        parsed = pd.to_datetime(hist["Date"], errors="coerce", utc=True)
        if parsed.isna().any() or parsed.duplicated().any() or not parsed.is_monotonic_increasing:
            return False
        latest = parsed.max()
        now = pd.Timestamp(now_utc or datetime.now(timezone.utc))
        now = now.tz_localize("UTC") if now.tzinfo is None else now.tz_convert("UTC")
        if pd.isna(latest) or latest > now:
            return False
        return (now - latest).total_seconds() <= limit * 86400
    except (TypeError, ValueError, OverflowError):
        return False


def evaluate_matured(forecasts: list[dict], symbol: str, hist: pd.DataFrame) -> bool:
    """Score only complete, valid forecasts after their exact forward horizon."""
    if (not isinstance(hist, pd.DataFrame) or hist.empty
            or not hist.columns.is_unique
            or not {"Date", "Close"}.issubset(hist.columns)):
        return False
    dates = pd.to_datetime(hist["Date"], errors="coerce", utc=True)
    closes = pd.to_numeric(hist["Close"], errors="coerce")
    if dates.isna().any() or dates.duplicated().any() or not dates.is_monotonic_increasing:
        return False
    if closes.isna().any() or not np.isfinite(closes.to_numpy(dtype=float)).all() or (closes <= 0).any():
        return False

    if not isinstance(forecasts, list):
        return False
    changed = False
    for item in forecasts:
        if not isinstance(item, dict):
            continue
        if (item.get("source") != "ML Agent"
                or str(item.get("ticker", "")).strip().upper() != str(symbol).strip().upper()
                or item.get("status", "Oczekuje") != "Oczekuje"):
            continue
        try:
            created = pd.to_datetime(item.get("created"), errors="coerce", utc=True)
            if pd.isna(created):
                continue
            entry_mode = item.get("entry_mode", "legacy_close")
            if entry_mode not in ("legacy_close", "next_session_open"):
                continue
            entry_raw = item.get("entry_price")
            probability_raw = item.get("probability_up")
            if isinstance(entry_raw, bool) or isinstance(probability_raw, bool):
                continue
            entry = None if entry_raw is None else float(entry_raw)
            probability = float(probability_raw)
            horizon_raw = item.get("horizon", HORIZON)
            horizon = int(horizon_raw)
            if (isinstance(horizon_raw, bool) or float(horizon_raw) != horizon or horizon < 1
                    or (item.get("entry_mode") != "next_session_open"
                        and (entry is None or not np.isfinite(entry) or entry <= 0))
                    or not np.isfinite(probability) or not 0 <= probability <= 1):
                continue
            if entry_mode == "next_session_open":
                signal_date = pd.to_datetime(item.get("signal_date"), errors="coerce", utc=True)
                if pd.isna(signal_date) or signal_date.normalize() > dates.iloc[-1].normalize():
                    continue
                later = hist.loc[dates.dt.normalize() > signal_date.normalize()].copy()
                if len(later) < horizon or not {"Open", "Close"}.issubset(later.columns):
                    continue
                actual_entry = float(pd.to_numeric(later.iloc[0]["Open"], errors="coerce"))
                exit_price = float(pd.to_numeric(later.iloc[horizon - 1]["Close"], errors="coerce"))
                entry_date = pd.to_datetime(later.iloc[0]["Date"], errors="coerce", utc=True)
                exit_date = pd.to_datetime(later.iloc[horizon - 1]["Date"], errors="coerce", utc=True)
                if pd.isna(entry_date) or pd.isna(exit_date):
                    continue
                if (not np.isfinite(actual_entry) or actual_entry <= 0
                        or not np.isfinite(exit_price) or exit_price <= 0):
                    continue
                item["entry_price"] = actual_entry
                item["entry_date"] = entry_date.isoformat()
                item["exit_date"] = exit_date.isoformat()
                item["gross_return_pct"] = round((exit_price / actual_entry - 1) * 100, 4)
                pct = (exit_price / actual_entry - 1) * 100
            else:
                # Preserve the scoring convention of already-recorded legacy forecasts.
                if created.normalize() > dates.iloc[-1].normalize():
                    continue
                later = hist.loc[dates.dt.date > created.date()].copy()
                if len(later) < horizon:
                    continue
                exit_price = float(pd.to_numeric(later.iloc[horizon - 1]["Close"], errors="coerce"))
                if not np.isfinite(exit_price) or exit_price <= 0:
                    continue
                pct = (exit_price / entry - 1) * 100
            target = 1 if pct > TARGET_RETURN_THRESHOLD * 100 else 0
            predicted = 1 if probability >= 0.5 else 0
            item["result_pct"] = round(pct, 3)
            item["exit_price"] = exit_price
            item["ml_target"] = target
            item["status"] = "Trafna" if target == predicted else "Nietrafna"
            item["evaluated"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
            changed = True
        except (KeyError, TypeError, ValueError, OverflowError):
            continue
    return changed



def has_forecast_for_session(forecasts: list[dict], symbol: str,
                             session_date, horizon: int = HORIZON) -> bool:
    """Safely detect an existing ticker/session/horizon forecast in untrusted stored JSON."""
    if not isinstance(forecasts, list):
        return False
    try:
        target_date = pd.Timestamp(session_date).date()
        expected = int(horizon)
        if isinstance(horizon, bool) or float(horizon) != expected or expected < 1:
            return False
    except (TypeError, ValueError, OverflowError):
        return False
    for item in forecasts:
        if not isinstance(item, dict):
            continue
        if item.get("source") != "ML Agent" or str(item.get("ticker", "")).upper() != str(symbol).upper():
            continue
        try:
            # Prefer the market data session date; creation timestamps can cross UTC
            # midnight relative to the exchange's local trading date.
            session_raw = item.get("signal_date") or item.get("created")
            session = pd.to_datetime(session_raw, errors="coerce", utc=True)
            raw_horizon = item.get("horizon", 0)
            stored = int(raw_horizon)
            if (not pd.isna(session) and session.date() == target_date
                    and not isinstance(raw_horizon, bool)
                    and float(raw_horizon) == stored and stored == expected):
                return True
        except (TypeError, ValueError, OverflowError):
            continue
    return False


def scanner_exit_code(errors: int, added: int, evaluated: int,
                      valid_histories: int, quality_skips: int) -> int:
    """Fail on operational errors or when every scanned history fails quality checks."""
    if errors and not (added or evaluated):
        return 1
    if quality_skips and not valid_histories:
        return 1
    return 0


def self_test_ready(notification_schema: bool, paper_enabled: bool,
                    yahoo_successes: int, smtp_configured: bool) -> bool:
    """Require persistent ledgers, working email configuration and broad quote coverage."""
    try:
        count = int(yahoo_successes)
        if isinstance(yahoo_successes, bool) or float(yahoo_successes) != count:
            return False
    except (TypeError, ValueError, OverflowError):
        return False
    return bool(notification_schema and paper_enabled and smtp_configured and 3 <= count <= 4)


def forecast_already_scanned_for_session(forecast: dict | None, session_date) -> bool:
    """Avoid retraining a daily model repeatedly for an already processed session."""
    if not isinstance(forecast, dict):
        return False
    try:
        recorded = pd.to_datetime(forecast.get("last_scanned_session"), errors="coerce")
        target = pd.Timestamp(session_date)
        if pd.isna(recorded) or pd.isna(target):
            return False
        return recorded.date() == target.date()
    except (TypeError, ValueError, OverflowError):
        return False


def model_diagnostics_snapshot(result: dict) -> dict:
    """Keep a compact, consistent snapshot of ML validation diagnostics per forecast."""
    if not isinstance(result, dict):
        return {}
    keys = (
        "quality_tier", "quality_gate_passed",
        "validation_balanced_accuracy", "validation_brier",
        "baseline_balanced_accuracy", "baseline_brier",
        "training_rows", "validation_rows", "validation_folds",
        "model_comparison", "fold_stability", "hyperparameter_shadow",
    )
    return {key: result.get(key) for key in keys if key in result}


def self_test() -> int:
    """Read-only health check for Supabase tables and one Yahoo Finance symbol per market."""
    url, key = supabase_config()
    forecast_state = load_forecast_state(url, key)
    print(
        f"SUPABASE app_state: OK; prognozy={len(forecast_state['forecasts'])}; "
        f"powiadomienia_migracja={'OK' if forecast_state['notifications_enabled'] else 'BRAK'}"
    )
    paper_state, _paper_revision, paper_enabled = load_paper_state(url, key)
    print(
        f"SUPABASE paper_portfolio: {'OK' if paper_enabled else 'BRAK MIGRACJI'}; "
        f"gotówka={float(paper_state.get('cash', 0)):.2f} PLN; "
        f"otwarte={len(paper_state.get('positions', []))}; "
        f"zamknięte={len(paper_state.get('closed_trades', []))}"
    )
    smtp_configured = email_settings() is not None
    print(f"SMTP: {'SKONFIGUROWANY' if smtp_configured else 'BRAK KONFIGURACJI'}")
    probes = {"GPW": "PKN.WA", "USA": "AAPL", "Europa": "SAP.DE", "Japonia": "8031.T"}
    successes = 0
    for market, symbol in probes.items():
        try:
            raw = download_yahoo_history(symbol, period="10d", interval="1d")
            hist = normalize_history(raw, symbol)
            if hist.empty or not history_is_fresh(hist) or not validate_signal_history(hist).get("valid", False):
                print(f"YAHOO {market} {symbol}: BRAK / NIEAKTUALNE / NIEPRAWIDŁOWE DANE")
            else:
                last = hist.iloc[-1]
                print(f"YAHOO {market} {symbol}: OK; świec={len(hist)}; data={last['Date']}")
                successes += 1
        except Exception as exc:
            print(f"YAHOO {market} {symbol}: BŁĄD {type(exc).__name__}: {exc}")
    ok = self_test_ready(
        forecast_state["notifications_enabled"], paper_enabled,
        successes, smtp_configured,
    )
    print(
        f"SELF-TEST: {'PASS' if ok else 'FAIL'}; rynki={successes}/4; "
        "odczyt Supabase bez zapisu i bez transakcji."
    )
    return 0 if ok else 1


def is_work_report_window(now_utc: datetime | None = None) -> bool:
    """Accept the scheduled 15:00 run and same-day delayed GitHub dispatches."""
    instant = now_utc or datetime.now(timezone.utc)
    if instant.tzinfo is None:
        instant = instant.replace(tzinfo=timezone.utc)
    return instant.astimezone(ZoneInfo("Europe/Warsaw")).hour >= 15


def send_work_report() -> int:
    """Send the independent daily work report at 15:00 Europe/Warsaw."""
    local_now = datetime.now(timezone.utc).astimezone(ZoneInfo("Europe/Warsaw"))
    if not is_work_report_window():
        print(f"Raport pracy pominięty: lokalna godzina to {local_now:%H:%M}, wymagane 15:00.")
        return 0
    url, key = supabase_config()
    stored_state = load_forecast_state(url, key)
    if not stored_state.get("notifications_enabled"):
        print("Raport pracy nie został wysłany: brak kolumny notification_state w Supabase.")
        return 1
    if email_settings() is None:
        print("Raport pracy nie został wysłany: brak konfiguracji SMTP.")
        return 1
    paper_state, _, paper_enabled = load_paper_state(url, key)
    if not paper_enabled:
        paper_state = empty_paper_state()
    notification_state = stored_state.get("notification_state", {})
    report_day = local_now.date().isoformat()
    if notification_state.get("work_report_date") == report_day:
        print(f"Raport pracy za {report_day} został już wysłany.")
        return 0
    activity = notification_state.get("work_activity", {})
    subject, body = format_work_report(
        activity, stored_state["forecasts"], paper_state, report_day,
        paper_enabled=paper_enabled,
    )
    sent, reason = False, "Brak próby wysyłki."
    for attempt in range(1, 4):
        sent, reason = send_email(subject, body)
        print(f"Próba wysyłki raportu {attempt}/3: {'SENT' if sent else 'FAILED'} — {reason}")
        if sent:
            break
        if attempt < 3:
            time_module.sleep(20)
    if not sent:
        print("Raport nie został oznaczony jako wysłany; kolejna próba pozostaje możliwa.")
        return 1
    # Mark as sent only after SMTP confirms delivery, so failures never suppress retries.
    if not reserve_work_report(notification_state, report_day):
        print("Nie udało się zarezerwować znacznika wysyłki raportu.")
        return 1
    save_forecasts(
        url, key, stored_state["forecasts"],
        expected_updated_at=stored_state["updated_at"],
        notification_state=notification_state,
    )
    print(f"DAILY WORK REPORT {report_day}: SENT — {reason}")
    return 0


def update_market_intelligence(notification_state: dict, symbols: list[str],
                                 now: datetime | None = None, limit: int = 4,
                                 fetcher=None) -> int:
    """Refresh a rotating subset of fundamentals/headlines; never changes trading signals."""
    if not isinstance(notification_state, dict):
        return 0
    state = notification_state.get("market_intelligence")
    if not isinstance(state, dict):
        state = {}
    cache = state.get("symbols")
    if not isinstance(cache, dict):
        cache = {}
    try:
        cursor = int(state.get("cursor", 0))
    except (TypeError, ValueError, OverflowError):
        cursor = 0
    due, next_cursor = select_due_symbols(
        symbols, cache, now=now, cursor=cursor, limit=limit,
    )
    if not due:
        return 0
    refresh = fetcher or fetch_symbol_intelligence
    updated = 0
    for symbol in due:
        previous = cache.get(symbol, {})
        try:
            result = refresh(symbol, now=now)
            if not isinstance(result, dict):
                raise TypeError("Nieprawidłowy format danych dostawcy.")
        except Exception as exc:
            stamp = (now or datetime.now(timezone.utc))
            if stamp.tzinfo is None:
                stamp = stamp.replace(tzinfo=timezone.utc)
            result = {
                "fundamentals": {}, "news": [],
                "last_attempt_at": stamp.astimezone(timezone.utc).isoformat(timespec="seconds"),
                "status": "BŁĄD", "errors": {"provider": type(exc).__name__},
            }
        cache[symbol] = merge_intelligence_record(previous, result)
        updated += 1
        print(
            f"INTELLIGENCE {symbol}: {cache[symbol].get('status')} | "
            f"fundamenty={len(cache[symbol].get('fundamentals', {}))} | "
            f"nagłówki={len(cache[symbol].get('news', []))}"
        )
    state["symbols"] = cache
    state["cursor"] = next_cursor
    stamp = now or datetime.now(timezone.utc)
    if stamp.tzinfo is None:
        stamp = stamp.replace(tzinfo=timezone.utc)
    state["last_run_at"] = stamp.astimezone(timezone.utc).isoformat(timespec="seconds")
    notification_state["market_intelligence"] = state
    return updated


def load_coverage_candidates(
    snapshot_path: str = "data/market_coverage_latest.json",
    now_utc=None, per_market: int = 4, max_age_hours: float = 72.0,
) -> dict[str, list[str]]:
    """Load a fresh audit snapshot and rotate a small, auditable candidate batch per market.

    The broad audit remains a technical pre-screen, not an order generator. Every
    candidate is rechecked with fresh history, the ML quality gate and portfolio
    risk controls before it can enter paper trading.
    """
    try:
        limit = int(per_market)
        age_limit = float(max_age_hours)
        if isinstance(per_market, bool) or float(per_market) != limit or not 1 <= limit <= 20:
            return {}
        if not np.isfinite(age_limit) or not 0 < age_limit <= 168:
            return {}
        with open(snapshot_path, "r", encoding="utf-8") as handle:
            snapshot = json.load(handle)
        generated = pd.to_datetime(snapshot.get("generated_at"), errors="coerce", utc=True)
        now = pd.Timestamp(now_utc or datetime.now(timezone.utc))
        now = now.tz_localize("UTC") if now.tzinfo is None else now.tz_convert("UTC")
        if pd.isna(generated):
            return {}
        age_seconds = (now - generated).total_seconds()
        if age_seconds < -300 or age_seconds > age_limit * 3600:
            return {}
        market_data = snapshot.get("markets", {})
        if not isinstance(market_data, dict):
            return {}
        slot = int(now.timestamp() // 900)
        selected = {}
        for market in UNIVERSE:
            detail = market_data.get(market, {})
            # Partial venue universes may still provide useful candidates; the
            # report keeps scope_complete=False so they never count as full Europe.
            if (not isinstance(detail, dict)
                    or int(detail.get("fresh_quotes", 0) or 0) <= 0):
                continue
            candidates = []
            seen = set()
            for item in detail.get("top_candidates", []):
                if not isinstance(item, dict):
                    continue
                ticker = str(item.get("ticker", "")).strip().upper()
                direction = str(item.get("direction", "")).upper()
                try:
                    score = float(item.get("score"))
                except (TypeError, ValueError, OverflowError):
                    continue
                if (not ticker or len(ticker) > 32 or ticker in seen
                        or direction not in {"LONG", "SHORT"}
                        or not np.isfinite(score) or score < 4):
                    continue
                seen.add(ticker)
                candidates.append(ticker)
            if not candidates:
                continue
            start = (slot * limit) % len(candidates)
            selected[market] = [
                candidates[(start + offset) % len(candidates)]
                for offset in range(min(limit, len(candidates)))
            ]
        return selected
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return {}


def run() -> int:
    url, key = supabase_config()
    # Verify Supabase connectivity on every scheduled run, including weekends.
    stored_state = load_forecast_state(url, key)
    forecasts = stored_state["forecasts"]
    paper_state, paper_revision, paper_enabled = load_paper_state(url, key)
    expected_updated_at = stored_state.get("updated_at")
    notification_state = stored_state.get("notification_state", {})
    notifications_enabled = bool(stored_state.get("notifications_enabled", False))
    smtp_configured = email_settings() is not None
    alert_emails = []
    daily_report_email = None
    notifications_changed = False
    intelligence_updated = 0
    if notifications_enabled:
        intelligence_symbols = [
            symbol for market_config in UNIVERSE.values()
            for symbol in market_config.get("symbols", [])
        ]
        intelligence_updated = update_market_intelligence(
            notification_state, intelligence_symbols, limit=4,
        )
        notifications_changed = notifications_changed or intelligence_updated > 0
    today_utc = datetime.now(timezone.utc).date().isoformat()
    today_local = datetime.now(timezone.utc).astimezone(ZoneInfo("Europe/Warsaw")).date().isoformat()
    symbols_checked = models_trained = resolved_today = daily_wins = daily_losses = 0
    calibration_applied = calibration_samples = 0
    if notifications_enabled and smtp_configured:
        if notification_state.get("alert_date") != today_utc:
            notification_state["alert_date"] = today_utc
            notification_state["alerts_sent"] = 0
            notifications_changed = True
    active = [market for market in UNIVERSE if market_scan_window(market)]
    active_set = set(active)
    coverage_candidates = load_coverage_candidates()
    if coverage_candidates:
        print("COVERAGE ML QUEUE: " + "; ".join(
            f"{market}={','.join(symbols)}" for market, symbols in coverage_candidates.items()
        ))
    # Evaluate pending forecasts even on weekends, holidays and outside cash sessions.
    # New daily-candle signals may be generated any time after local close;\n    # fresh-session-bar validation and per-session deduplication make retries safe.
    experimental_existing = paper_state.get("experimental_portfolio", {})
    if not isinstance(experimental_existing, dict):
        experimental_existing = {}
    open_position_tickers = {
        str(p.get("ticker", "")).strip().upper()
        for p in paper_state.get("positions", []) if isinstance(p, dict) and p.get("ticker")
    } | {
        str(p.get("ticker", "")).strip().upper()
        for p in experimental_existing.get("positions", [])
        if isinstance(p, dict) and p.get("ticker")
    }
    pending_tickers = {
        str(item.get("ticker", "")).strip().upper()
        for item in forecasts
        if isinstance(item, dict) and item.get("source") == "ML Agent"
        and item.get("status", "Oczekuje") == "Oczekuje"
        and str(item.get("ticker", "")).strip()
    }
    pending_tickers |= open_position_tickers
    pending_tickers |= {
        str(item.get("ticker", "")).strip().upper()
        for item in experimental_existing.get("pending_entries", [])
        if isinstance(item, dict) and item.get("ticker")
    }
    pending_market_symbols = {market: set() for market in UNIVERSE}
    for item in forecasts:
        if (isinstance(item, dict) and item.get("source") == "ML Agent"
                and item.get("status", "Oczekuje") == "Oczekuje"):
            market = item.get("market")
            ticker = str(item.get("ticker", "")).strip().upper()
            if market in pending_market_symbols and ticker:
                pending_market_symbols[market].add(ticker)
    for portfolio_items in (
        paper_state.get("positions", []),
        experimental_existing.get("positions", []),
        experimental_existing.get("pending_entries", []),
    ):
        for item in portfolio_items:
            if not isinstance(item, dict):
                continue
            market = item.get("market")
            ticker = str(item.get("ticker", "")).strip().upper()
            if market in pending_market_symbols and ticker:
                pending_market_symbols[market].add(ticker)
    histories_for_paper = {}
    eligible_experimental_signal_tickers = set()
    added = updated = evaluated = errors = 0
    quality_skips = valid_histories = 0
    for market in UNIVERSE:
        market_active = market in active_set
        if market_active:
            symbols_to_scan = list(dict.fromkeys(
                UNIVERSE[market]["symbols"]
                + coverage_candidates.get(market, [])
                + sorted(pending_market_symbols[market])
            ))
        else:
            symbols_to_scan = sorted(pending_market_symbols[market] | {
                symbol for symbol in UNIVERSE[market]["symbols"]
                if symbol.upper() in pending_tickers
            })
        if not market_active and not symbols_to_scan:
            continue
        benchmark_trend = {}
        benchmark_symbol = UNIVERSE[market].get("benchmark")
        if market_active and benchmark_symbol:
            try:
                benchmark_raw = download_yahoo_history(benchmark_symbol, period="3y", interval="1d")
                benchmark_hist = normalize_history(benchmark_raw, benchmark_symbol)
                if history_is_fresh(benchmark_hist) and has_current_session_bar(benchmark_hist, market, ticker=benchmark_symbol):
                    benchmark_trend = analyze_trend_momentum(benchmark_hist)
                else:
                    benchmark_trend = {"trend_state": "BRAK DANYCH", "reason": "Brak świeżej świecy benchmarku z bieżącej sesji."}
                print(f"{market} benchmark {benchmark_symbol}: {benchmark_trend.get('trend_state', 'BRAK DANYCH')}")
            except Exception as exc:
                print(f"{market} benchmark {benchmark_symbol}: błąd {type(exc).__name__}: {exc}")
        for symbol in symbols_to_scan:
            symbols_checked += 1
            try:
                raw = download_yahoo_history(symbol, period="3y", interval="1d")
                hist = normalize_history(raw, symbol)
                dropped_ohlc = int(hist.attrs.get("dropped_invalid_ohlc_rows", 0) or 0)
                if dropped_ohlc:
                    print(
                        f"{market} {symbol}: odrzucono {dropped_ohlc} "
                        "pojedyncze nieprawidłowe świece OHLC; pozostała historia "
                        "przechodzi pełną walidację bez korekty cen."
                    )
                if hist.empty:
                    print(f"{market} {symbol}: brak danych")
                    errors += 1
                    continue
                if not history_is_fresh(hist):
                    print(f"{market} {symbol}: pominięto — ostatnia świeca jest nieaktualna lub ma datę z przyszłości")
                    errors += 1
                    continue
                histories_for_paper[symbol] = hist.copy()
                before_outcomes = {
                    str(item.get("id")): item.get("status")
                    for item in forecasts
                    if isinstance(item, dict)
                    and str(item.get("ticker", "")).strip().upper() == symbol.upper()
                    and item.get("source") == "ML Agent"
                }
                if evaluate_matured(forecasts, symbol, hist):
                    evaluated += 1
                    for item in forecasts:
                        if not isinstance(item, dict) or str(item.get("ticker", "")).strip().upper() != symbol.upper():
                            continue
                        old_status = before_outcomes.get(str(item.get("id")))
                        new_status = item.get("status")
                        if old_status not in ("Trafna", "Nietrafna") and new_status in ("Trafna", "Nietrafna"):
                            resolved_today += 1
                            daily_wins += int(new_status == "Trafna")
                            daily_losses += int(new_status == "Nietrafna")
                if not market_scan_window(market, ticker=symbol) or not has_current_session_bar(hist, market, ticker=symbol):
                    continue
                quality = validate_signal_history(hist)
                if not quality.get("valid", False):
                    print(f"{market} {symbol}: pominięto — nieprawidłowe OHLCV: {'; '.join(quality.get('issues', []))}")
                    quality_skips += 1
                    continue
                valid_histories += 1
                # Independent provider check: a same-session disagreement above
                # 2% blocks new signals; missing Stooq coverage is reported but
                # does not silently substitute an unverified quote.
                secondary_check = cross_check_daily_close(symbol, hist)
                secondary_status = secondary_check.get("status")
                if secondary_status == "mismatch":
                    print(
                        f"{market} {symbol}: BLOKADA SYGNAŁU — rozbieżność Yahoo/Stooq "
                        f"{secondary_check.get('divergence_pct')}% "
                        f"(Yahoo={secondary_check.get('primary_close')}, "
                        f"Stooq={secondary_check.get('secondary_close')})"
                    )
                    errors += 1
                    continue
                if secondary_status == "verified":
                    print(
                        f"{market} {symbol}: dane potwierdzone Yahoo + Stooq; "
                        f"różnica={secondary_check.get('divergence_pct')}%"
                    )
                elif secondary_status in ("unavailable", "date_mismatch", "requires_api_key"):
                    if secondary_status == "requires_api_key":
                        reason = "brak sekretu STOOQ_API_KEY w GitHub Actions"
                    else:
                        reason = secondary_status
                    print(
                        f"{market} {symbol}: drugi dostawca Stooq nie potwierdził "
                        f"bieżącej sesji ({reason}); sygnał oznaczony jako jednoźródłowy"
                    )
                # Only a market whose local close window is active may create new
                # experimental signals. Pending fills/exits still use all fresh histories.
                eligible_experimental_signal_tickers.add(symbol.upper())
                latest_session = pd.Timestamp(hist.iloc[-1]["Date"]).date()
                existing = next((
                    x for x in reversed(forecasts)
                    if isinstance(x, dict)
                    and has_forecast_for_session([x], symbol, latest_session, HORIZON)
                ), None)
                if forecast_already_scanned_for_session(existing, latest_session):
                    print(f"{market} {symbol}: pominięto ponowne trenowanie — sesja {latest_session} ma już prognozę.")
                    continue
                result = train_and_signal(hist, horizon=HORIZON)
                oos_benchmark = build_oos_strategy_benchmark(
                    symbol, hist, result.get("oos_predictions", []),
                    horizon=HORIZON, round_trip_cost_pct=0.20,
                )
                model_diagnostics = model_diagnostics_snapshot(result)
                horizon_models = train_horizon_suite(hist, primary_result=result)
                breakout = detect_breakout_setup(hist)
                breakout.update(analyze_breakout_context(hist))
                trend = analyze_trend_momentum(hist)
                breakout.update(trend)
                liquidity = assess_liquidity_quality(hist, market=market, ticker=symbol)
                breakout.update(liquidity)
                raw_probability = result.get("probability_up")
                if raw_probability is None:
                    print(f"{market} {symbol}: {result.get('reason', 'brak prognozy')}")
                    continue
                models_trained += 1
                calibration = calibrate_probability(raw_probability, forecasts)
                calibration_applied += int(bool(calibration.get("applied")))
                calibration_samples = max(calibration_samples, int(calibration.get("samples", 0) or 0))
                probability = calibration.get("probability")
                if probability is None:
                    probability = raw_probability
                if not result.get("quality_gate_passed", False):
                    signal = "OMIŃ / NISKA JAKOŚĆ"
                elif probability >= 0.58:
                    signal = "KUP"
                elif probability <= 0.38:
                    signal = "SPRZEDAJ / UNIKAJ"
                else:
                    signal = "TRZYMAJ / CZEKAJ"
                signal = apply_trend_buy_filter(signal, trend)
                signal = apply_volatility_buy_filter(signal, trend)
                signal = apply_market_regime_buy_filter(signal, benchmark_trend)
                breakout_rank = score_breakout_candidate(
                    breakout, probability,
                    bool(result.get("quality_gate_passed", False)),
                    result.get("validation_balanced_accuracy"),
                )
                breakout.update(breakout_rank)
                risk_reward = assess_breakout_risk_reward(breakout)
                breakout.update(risk_reward)
                trend_factor = 1.0 if trend.get('trend_state') == 'TREND WZROSTOWY' else 0.75 if trend.get('trend_state') == 'TREND SPADKOWY' else 0.90
                if trend.get('overextended'):
                    trend_factor *= 0.70
                breakout['breakout_rank_score'] = round(float(breakout.get('breakout_rank_score', 0)) * trend_factor, 1)
                if breakout.get('breakout_rank_score', 0) >= 75:
                    breakout['breakout_rank_label'] = 'A – WYSOKI'
                elif breakout.get('breakout_rank_score', 0) >= 55:
                    breakout['breakout_rank_label'] = 'B – ŚREDNI'
                elif breakout.get('breakout_rank_score', 0) > 0:
                    breakout['breakout_rank_label'] = 'C – NISKI'
                breakout['breakout_rank_score'] = round(float(breakout.get('breakout_rank_score', 0)) * float(liquidity.get('liquidity_factor', 0.80)), 1)
                if breakout.get('failed_breakout'):
                    breakout['breakout_rank_score'] = 0.0
                    breakout['breakout_rank_label'] = 'ZABLOKOWANY – FAŁSZYWE WYBICIE'
                elif breakout.get('breakout_status') in ('WYBICIE POTWIERDZONE', 'PRZED WYBICIEM – OBSERWUJ') and not risk_reward.get('risk_reward_passed'):
                    # Apply this hard block last so trend/liquidity ranking cannot undo it.
                    breakout['breakout_rank_score'] = 0.0
                    breakout['breakout_rank_label'] = 'ZABLOKOWANY – RYZYKO/RR'
                if existing:
                    # Keep the first entry/probability for honest scoring; refresh the live signal separately.
                    existing["latest_probability_up"] = float(probability)
                    existing["latest_raw_probability"] = float(raw_probability)
                    existing["latest_signal"] = signal
                    existing["market_regime"] = benchmark_trend.get("trend_state", "BRAK DANYCH")
                    existing["last_scanned"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
                    existing["latest_quality_gate_passed"] = bool(result.get("quality_gate_passed", False))
                    existing["last_scanned_session"] = latest_session.isoformat()
                    existing["latest_quality_tier"] = result.get("quality_tier", "C_ODRZUCENIE")
                    existing["latest_model_comparison"] = result.get("model_comparison", {})
                    existing["latest_hyperparameter_shadow"] = result.get("hyperparameter_shadow", {})
                    existing["latest_fold_stability"] = result.get("fold_stability", {})
                    existing["latest_model_diagnostics"] = model_diagnostics
                    existing["latest_validation_metrics"] = {
                        "balanced_accuracy": result.get("validation_balanced_accuracy"),
                        "brier": result.get("validation_brier"),
                        "baseline_balanced_accuracy": result.get("baseline_balanced_accuracy"),
                        "baseline_brier": result.get("baseline_brier"),
                        "training_rows": result.get("training_rows"),
                        "validation_rows": result.get("validation_rows"),
                        "validation_folds": result.get("validation_folds"),
                    }
                    existing["horizon_models"] = horizon_models
                    existing["breakout"] = breakout
                    updated += 1
                else:
                    new_forecast = {
                        "id": datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S%f") + symbol,
                        "ticker": symbol, "market": market, "source": "ML Agent",
                        "direction": "Wzrost >0,5%" if probability >= 0.5 else "Nie osiągnie +0,5%",
                        "horizon": HORIZON, "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                        "entry_mode": "next_session_open",
                        "signal_date": pd.Timestamp(hist.iloc[-1]["Date"]).isoformat(),
                        "entry_reference_price": float(hist.iloc[-1]["Close"]),
                        "entry_price": None, "entry_date": None, "exit_date": None,
                        "raw_probability": float(raw_probability), "probability_up": float(probability),
                        "latest_probability_up": float(probability), "latest_raw_probability": float(raw_probability),
                        "latest_signal": signal, "market_regime": benchmark_trend.get("trend_state", "BRAK DANYCH"), "last_scanned": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                        "last_scanned_session": latest_session.isoformat(),
                        "ml_target": None, "signal": signal, "status": "Oczekuje",
                        "validation_balanced_accuracy": result.get("validation_balanced_accuracy"),
                        "validation_brier": result.get("validation_brier"),
                        "quality_gate_passed": bool(result.get("quality_gate_passed", False)),
                        "quality_tier": result.get("quality_tier", "C_ODRZUCENIE"),
                        "model_comparison": result.get("model_comparison", {}),
                        "hyperparameter_shadow": result.get("hyperparameter_shadow", {}),
                        "fold_stability": result.get("fold_stability", {}),
                        "model_diagnostics": model_diagnostics,
                        "validation_metrics": {
                            "balanced_accuracy": result.get("validation_balanced_accuracy"),
                            "brier": result.get("validation_brier"),
                            "baseline_balanced_accuracy": result.get("baseline_balanced_accuracy"),
                            "baseline_brier": result.get("baseline_brier"),
                            "training_rows": result.get("training_rows"),
                            "validation_rows": result.get("validation_rows"),
                            "validation_folds": result.get("validation_folds"),
                        },
                        "horizon_models": horizon_models,
                        "breakout": breakout,
                        "note": "Automatyczna prognoza ML; cel: zwrot >0,5% po 10 sesjach. Detekcja wybicia OHLCV na danych dziennych Yahoo Finance.",
                    }
                    forecasts.append(new_forecast)
                    if (notifications_enabled and smtp_configured
                            and signal == "KUP"
                            and bool(result.get("quality_gate_passed", False))
                            and float(probability) >= 0.70
                            and float(breakout.get("breakout_rank_score", 0) or 0) >= 75
                            and reserve_instant_alert(notification_state, today_utc, limit=2)):
                        new_forecast["alert_attempted"] = True
                        new_forecast["alert_attempted_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
                        alert_emails.append(format_opportunity_alert(new_forecast))
                        notifications_changed = True
                    added += 1
                forecast_record = existing if existing else new_forecast
                forecast_record["oos_strategy_benchmark"] = oos_benchmark
                horizon_summary = ", ".join(
                    f"{h}d={item.get('probability_up'):.0%}" if item.get("probability_up") is not None
                    else f"{h}d=n/d"
                    for h, item in horizon_models.get("models", {}).items()
                )
                print(f"{market} {symbol}: {signal} ({probability:.1%}) | modele: {horizon_summary} | {breakout.get('breakout_status')} | ranking={breakout.get('breakout_rank_score', 0)} | płynność={liquidity.get('liquidity_label')} | obrót_med={liquidity.get('median_turnover')} | opor={breakout.get('resistance')} | wolumen={breakout.get('volume_ratio')}x")
            except Exception as exc:
                errors += 1
                print(f"{market} {symbol}: błąd {type(exc).__name__}: {exc}")

    if paper_enabled:
        needed_fx_tickers = open_position_tickers | {
            str(item.get("ticker", "")).strip().upper()
            for item in forecasts
            if isinstance(item, dict) and item.get("source") == "ML Agent"
            and item.get("status", "Oczekuje") == "Oczekuje"
            and item.get("signal") == "KUP"
            and item.get("quality_gate_passed") is True
        }
        # The independent experimental strategy needs FX for every symbol actually scanned,
        # not only for ML forecasts that happened to pass the strict quality gate.
        needed_fx_tickers |= set(histories_for_paper)
        fx_rates = load_paper_fx_rates(needed_fx_tickers & set(histories_for_paper))
        next_paper_state, paper_events = advance_paper_portfolio(
            paper_state, forecasts, histories_for_paper, fx_rates
        )
        experimental_state = next_paper_state.get("experimental_portfolio")
        if not isinstance(experimental_state, dict):
            experimental_state = empty_experimental_state()
        # Remove signals mistakenly generated from today's still-forming daily
        # candle by the earlier implementation. Preserve prior-session signals.
        retained_pending = []
        for pending_signal in experimental_state.get("pending_entries", []):
            pending_market = pending_signal.get("market")
            market_cfg = UNIVERSE.get(pending_market, {})
            pending_date = pd.to_datetime(pending_signal.get("signal_date"), errors="coerce", utc=True)
            local_today = datetime.now(timezone.utc).astimezone(
                ZoneInfo(market_cfg.get("tz", "UTC"))
            ).date()
            if (pending_market not in active_set and not pd.isna(pending_date)
                    and pending_date.date() == local_today):
                print(
                    f"EXP ODRZUCENIE: {pending_signal.get('ticker')} — sygnał z niezamkniętej sesji "
                    f"{pending_market} ({pending_date.date()})"
                )
                continue
            retained_pending.append(pending_signal)
        experimental_state["pending_entries"] = retained_pending
        experimental_state, experimental_events = advance_experimental_portfolio(
            experimental_state, histories_for_paper, fx_rates,
            signal_tickers=eligible_experimental_signal_tickers,
        )
        next_paper_state["experimental_portfolio"] = experimental_state
        paper_events.extend(experimental_events)
        print(
            f"EXP PORTFEL: equity={experimental_state.get('equity_pln', experimental_state.get('cash', 0)):.2f} PLN; "
            f"gotówka={experimental_state.get('cash', 0):.2f} PLN; "
            f"otwarte={len(experimental_state.get('positions', []))}; "
            f"oczekujące={len(experimental_state.get('pending_entries', []))}; "
            f"zamknięte={len(experimental_state.get('closed_trades', []))}; "
            f"blokada={'TAK' if experimental_state.get('halted') else 'NIE'}"
        )
        for pending in experimental_state.get("pending_entries", []):
            print(
                f"EXP OCZEKUJE: {pending.get('ticker')} {pending.get('setup')} "
                f"sygnał={pending.get('signal_date')} waluta={pending.get('currency')}"
            )
        for position in experimental_state.get("positions", []):
            print(
                f"EXP POZYCJA: {position.get('ticker')} qty={position.get('quantity')} "
                f"wejście={position.get('entry_price')} stop={position.get('stop_price')} "
                f"target={position.get('target_price')}"
            )
        # Independent intraday ledger: 5-minute candles, long/short paper trades only.
        intraday_state = next_paper_state.get("intraday_portfolio")
        if not isinstance(intraday_state, dict):
            intraday_state = empty_intraday_state()
        intraday_histories = {}
        intraday_markets_open = set()
        intraday_ticker_markets = {}
        existing_intraday = {
            str(pos.get("ticker", "")).strip().upper()
            for pos in intraday_state.get("positions", []) if isinstance(pos, dict)
        }
        intraday_open_tickers = set()
        for market, config in UNIVERSE.items():
            if market == "Europa":
                open_symbols = [
                    ticker for ticker in config["symbols"]
                    if market_is_open(market, ticker=ticker)
                ]
                intraday_open_tickers.update(open_symbols)
                if open_symbols:
                    intraday_markets_open.add(market)
                candidates = list(dict.fromkeys(
                    open_symbols + [
                        ticker for ticker in config["symbols"]
                        if ticker.upper() in existing_intraday
                    ]
                ))
            else:
                market_open_now = market_is_open(market)
                if market_open_now:
                    intraday_markets_open.add(market)
                    intraday_open_tickers.update(config["symbols"])
                candidates = config["symbols"] if market_open_now else [
                    ticker for ticker in config["symbols"] if ticker.upper() in existing_intraday
                ]
            for symbol in candidates:
                intraday_ticker_markets[symbol] = market
                try:
                    raw_5m = download_yahoo_history(
                        symbol, period="5d", interval="5m", retries=1, timeout=15
                    )
                    bars = normalize_intraday_history(raw_5m, symbol)
                    if not bars.empty:
                        intraday_histories[symbol] = bars
                except Exception as exc:
                    print(f"INTRADAY {symbol}: brak danych 5m ({type(exc).__name__})")
        # Fetch 1m data only for 5m directional candidates; this limits provider load.
        one_minute_histories = {}
        for candidate in find_intraday_candidates(intraday_histories):
            try:
                raw_1m = download_yahoo_history(
                    candidate, period="1d", interval="1m", retries=1, timeout=15
                )
                bars_1m = normalize_intraday_history(raw_1m, candidate)
                if not bars_1m.empty:
                    one_minute_histories[candidate] = bars_1m
            except Exception as exc:
                print(f"INTRADAY {candidate}: brak potwierdzenia 1m ({type(exc).__name__})")
        intraday_fx = load_paper_fx_rates(set(intraday_histories))
        intraday_state, intraday_events = advance_intraday_portfolio(
            intraday_state, intraday_histories, intraday_fx,
            markets_open=intraday_markets_open,
            ticker_markets=intraday_ticker_markets,
            one_minute_histories=one_minute_histories,
            open_tickers=intraday_open_tickers,
        )
        next_paper_state["intraday_portfolio"] = intraday_state
        paper_events.extend(intraday_events)
        print(
            f"INTRADAY PORTFEL: equity={intraday_state.get('equity_pln', intraday_state.get('cash', 0)):.2f} PLN; "
            f"gotówka={intraday_state.get('cash', 0):.2f} PLN; "
            f"otwarte={len(intraday_state.get('positions', []))}; "
            f"zamknięte={len(intraday_state.get('closed_trades', []))}; "
            f"sygnały={len(intraday_state.get('signals', []))}; "
            f"blokada={'TAK' if intraday_state.get('halted') else 'NIE'}"
        )
        for intraday_event in intraday_events:
            print(f"INTRADAY: {intraday_event}")
        old_compare = {k: v for k, v in paper_state.items() if k != "updated_at"}
        new_compare = {k: v for k, v in next_paper_state.items() if k != "updated_at"}
        if old_compare != new_compare:
            save_paper_state(url, key, next_paper_state, paper_revision)
        paper_state = next_paper_state
        for event in paper_events:
            print(f"PAPER: {event}")
        print(
            f"PAPER PORTFEL: equity={paper_state.get('equity_pln', paper_state.get('cash', 0)):.2f} PLN; "
            f"gotówka={paper_state.get('cash', 0):.2f} PLN; "
            f"otwarte pozycje={len(paper_state.get('positions', []))}; "
            f"zamknięte={len(paper_state.get('closed_trades', []))}; "
            f"blokada={'TAK' if paper_state.get('halted') else 'NIE'}"
        )
    else:
        paper_events = []

    if (notifications_enabled and smtp_configured
            and datetime.now(timezone.utc).hour >= 22
            and reserve_daily_report(notification_state, today_utc)):
        report_subject, report_body = format_daily_report(
            forecasts, today_utc, added=added, evaluated=evaluated, errors=errors
        )
        intelligence_digest = format_intelligence_digest(
            notification_state.get("market_intelligence", {}),
        )
        daily_report_email = (
            report_subject,
            report_body + "\n\n" + intelligence_digest,
        )
        notifications_changed = True
    if notifications_enabled:
        update_work_activity(
            notification_state, today_local, runs=1,
            symbols_checked=symbols_checked, models_trained=models_trained,
            forecasts_added=added, forecasts_updated=updated,
            forecasts_evaluated=resolved_today, wins=daily_wins, losses=daily_losses,
            errors=errors, calibration_applied=calibration_applied,
            calibration_samples=calibration_samples, paper_events=paper_events,
        )
        notifications_changed = True

    if added or updated or evaluated or notifications_changed:
        if not isinstance(forecasts, list) or any(not isinstance(item, dict) for item in forecasts):
            raise RuntimeError("Odmowa zapisu: dziennik prognoz zawiera nieprawidłowe rekordy.")
        save_forecasts(
            url, key, forecasts, expected_updated_at=expected_updated_at,
            notification_state=notification_state if notifications_enabled and notifications_changed else None,
        )
        # Reserve the daily limit in Supabase before sending: retries cannot exceed two attempts.
        for subject, body in alert_emails:
            sent, reason = send_email(subject, body)
            print(f"ALERT EMAIL {subject}: {'SENT' if sent else 'FAILED'} — {reason}")
        if daily_report_email:
            subject, body = daily_report_email
            sent, reason = send_email(subject, body)
            print(f"DAILY REPORT EMAIL: {'SENT' if sent else 'FAILED'} — {reason}")
    elif smtp_configured and not notifications_enabled:
        print("E-mail wyłączony: brak kolumny notification_state w Supabase.")
    print(f"Podsumowanie: nowe prognozy={added}, odświeżone sygnały={updated}, ocenione={evaluated}, dane fundamentalne/news={intelligence_updated}, błędy={errors}, pominięte_jakość={quality_skips}, poprawne_historie={valid_histories}, okna skanowania={','.join(active) or 'brak'}")
    return scanner_exit_code(errors, added, evaluated, valid_histories, quality_skips)


if __name__ == "__main__":
    try:
        if "--daily-work-report" in sys.argv:
            sys.exit(send_work_report())
        sys.exit(self_test() if "--self-test" in sys.argv else run())
    except Exception as exc:
        print(f"FATAL: {type(exc).__name__}: {exc}")
        sys.exit(1)
