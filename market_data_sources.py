"""Independent daily market-data cross-check using Stooq.

Yahoo Finance remains the primary OHLCV source. Where Stooq has a known
symbol mapping, compare the latest completed daily close before creating
new signals. Missing secondary coverage is reported as unavailable; a
material same-session discrepancy blocks new entries rather than guessing.
"""
from __future__ import annotations

from io import StringIO
import math
import os

import pandas as pd
import requests

MAX_CLOSE_DIVERGENCE_PCT = 2.0
STOOQ_SUFFIXES = {
    ".WA": ".pl",  # Warsaw
    ".DE": ".de",  # Xetra
    ".AS": ".nl",  # Amsterdam
    ".PA": ".fr",  # Paris
    ".T": ".jp",   # Tokyo
}


def stooq_symbol(symbol: str) -> str | None:
    ticker = str(symbol or "").strip().upper()
    if not ticker or ticker.startswith("^") or "=" in ticker:
        return None
    for suffix, market_suffix in STOOQ_SUFFIXES.items():
        if ticker.endswith(suffix):
            return ticker[:-len(suffix)].lower() + market_suffix
    if "." not in ticker:
        return ticker.lower() + ".us"
    return None


def cross_check_daily_close(symbol: str, primary: pd.DataFrame,
                            timeout: int = 8) -> dict:
    """Compare Yahoo's latest daily close with Stooq for supported instruments."""
    mapped = stooq_symbol(symbol)
    if mapped is None:
        return {"status": "not_supported", "provider": "Stooq"}
    api_key = os.environ.get("STOOQ_API_KEY", "").strip()
    if not api_key:
        return {"status": "requires_api_key", "provider": "Stooq", "symbol": mapped}
    if not isinstance(primary, pd.DataFrame) or primary.empty or not {"Date", "Close"}.issubset(primary.columns):
        return {"status": "primary_invalid", "provider": "Stooq"}
    try:
        primary_date = pd.to_datetime(primary.iloc[-1]["Date"], utc=True).date()
        primary_close = float(primary.iloc[-1]["Close"])
        if not math.isfinite(primary_close) or primary_close <= 0:
            return {"status": "primary_invalid", "provider": "Stooq"}
        response = requests.get(
            "https://stooq.com/q/d/l/",
            params={"s": mapped, "i": "d", "apikey": api_key},
            headers={"User-Agent": "GieldowyAnalitykPRO/1.0"},
            timeout=timeout,
        )
        response.raise_for_status()
        text = response.text.strip()
        if not text or text.lower().startswith("no data"):
            return {"status": "unavailable", "provider": "Stooq", "symbol": mapped}
        frame = pd.read_csv(StringIO(text))
        if not {"Date", "Close"}.issubset(frame.columns) or frame.empty:
            return {"status": "unavailable", "provider": "Stooq", "symbol": mapped}
        frame["Date"] = pd.to_datetime(frame["Date"], errors="coerce")
        frame["Close"] = pd.to_numeric(frame["Close"], errors="coerce")
        frame = frame.dropna(subset=["Date", "Close"]).sort_values("Date")
        if frame.empty:
            return {"status": "unavailable", "provider": "Stooq", "symbol": mapped}
        secondary = frame.iloc[-1]
        secondary_date = secondary["Date"].date()
        secondary_close = float(secondary["Close"])
        if secondary_date != primary_date or not math.isfinite(secondary_close) or secondary_close <= 0:
            return {
                "status": "date_mismatch", "provider": "Stooq", "symbol": mapped,
                "primary_date": str(primary_date), "secondary_date": str(secondary_date),
            }
        divergence = abs(primary_close - secondary_close) / secondary_close * 100.0
        return {
            "status": "verified" if divergence <= MAX_CLOSE_DIVERGENCE_PCT else "mismatch",
            "provider": "Stooq", "symbol": mapped,
            "primary_close": round(primary_close, 6),
            "secondary_close": round(secondary_close, 6),
            "divergence_pct": round(divergence, 3),
            "date": str(primary_date),
        }
    except (requests.RequestException, ValueError, TypeError, KeyError, pd.errors.ParserError) as exc:
        return {"status": "unavailable", "provider": "Stooq", "symbol": mapped,
                "reason": type(exc).__name__}
