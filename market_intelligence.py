"""Bounded, cache-first company fundamentals and headline intelligence.

This module is deliberately informational: its output is not an input to buy/sell
signal generation or paper-trading eligibility.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import math
from typing import Any
from urllib.parse import urlparse

import yfinance as yf


FUNDAMENTAL_FIELDS = {
    "name": "longName",
    "sector": "sector",
    "industry": "industry",
    "market_cap": "marketCap",
    "trailing_pe": "trailingPE",
    "forward_pe": "forwardPE",
    "price_to_book": "priceToBook",
    "profit_margin": "profitMargins",
    "return_on_equity": "returnOnEquity",
    "debt_to_equity": "debtToEquity",
    "revenue_growth": "revenueGrowth",
    "earnings_growth": "earningsGrowth",
    "operating_cash_flow": "operatingCashflow",
    "free_cash_flow": "freeCashflow",
    "dividend_yield": "dividendYield",
    "beta": "beta",
    "currency": "currency",
}


def _utc_now(now: datetime | None = None) -> datetime:
    value = now or datetime.now(timezone.utc)
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _iso(value: datetime) -> str:
    return value.astimezone(timezone.utc).isoformat(timespec="seconds")


def _safe_scalar(value: Any) -> Any:
    if value is None or isinstance(value, (dict, list, tuple, set)):
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        number = float(value)
        if not math.isfinite(number):
            return None
        return int(value) if isinstance(value, int) else number
    if isinstance(value, str):
        cleaned = value.strip()
        return cleaned[:180] if cleaned else None
    return None


def normalize_fundamentals(info: Any) -> dict:
    if not isinstance(info, dict):
        return {}
    result = {}
    for output_key, source_key in FUNDAMENTAL_FIELDS.items():
        value = _safe_scalar(info.get(source_key))
        if value is not None:
            result[output_key] = value
    return result


def _news_items(payload: Any) -> list:
    if isinstance(payload, dict):
        items = payload.get("news")
        if not isinstance(items, list):
            items = payload.get("results")
    else:
        items = payload
    if not isinstance(items, list):
        return []
    output, seen = [], set()
    for item in items:
        if not isinstance(item, dict):
            continue
        content = item.get("content") if isinstance(item.get("content"), dict) else item
        title = content.get("title") or content.get("headline")
        if not isinstance(title, str) or not title.strip():
            continue
        title = title.strip()[:240]
        provider = content.get("provider")
        if isinstance(provider, dict):
            publisher = provider.get("displayName") or provider.get("name")
        else:
            publisher = provider or content.get("publisher")
        canonical = content.get("canonicalUrl") or content.get("clickThroughUrl")
        if isinstance(canonical, dict):
            url = canonical.get("url")
        else:
            url = canonical or content.get("link") or content.get("url")
        if not isinstance(url, str) or urlparse(url).scheme not in ("http", "https"):
            url = None
        pub = content.get("pubDate") or content.get("published_at")
        if pub is None:
            pub = content.get("providerPublishTime")
        published_at = None
        try:
            if isinstance(pub, (int, float)):
                published_at = _iso(datetime.fromtimestamp(pub, timezone.utc))
            elif isinstance(pub, str):
                parsed = datetime.fromisoformat(pub.replace("Z", "+00:00"))
                published_at = _iso(parsed)
        except (ValueError, TypeError, OverflowError, OSError):
            published_at = None
        identity = (title.casefold(), published_at or "")
        if identity in seen:
            continue
        seen.add(identity)
        output.append({
            "title": title,
            "publisher": str(publisher).strip()[:100] if publisher else None,
            "published_at": published_at,
            "url": url,
        })
        if len(output) >= 5:
            break
    return output


def normalize_news(payload: Any) -> list:
    return _news_items(payload)


def select_due_symbols(symbols: list[str], cache: dict, now: datetime | None = None,
                       cursor: int = 0, limit: int = 4) -> tuple[list[str], int]:
    """Rotate through symbols; successful cache is refreshed daily, failures every 6h."""
    unique = list(dict.fromkeys(str(s).strip().upper() for s in symbols if str(s).strip()))
    if not unique or limit <= 0:
        return [], 0
    current = _utc_now(now)
    start = int(cursor) % len(unique) if isinstance(cursor, int) and not isinstance(cursor, bool) else 0
    ordered = unique[start:] + unique[:start]
    due = []
    for symbol in ordered:
        record = cache.get(symbol, {}) if isinstance(cache, dict) else {}
        if not isinstance(record, dict):
            record = {}
        attempted = record.get("last_attempt_at")
        try:
            stamp = datetime.fromisoformat(str(attempted).replace("Z", "+00:00"))
            if stamp.tzinfo is None:
                stamp = stamp.replace(tzinfo=timezone.utc)
            age = current - stamp.astimezone(timezone.utc)
        except (ValueError, TypeError):
            age = timedelta(days=999)
        if age < timedelta(0):
            age = timedelta(days=999)
        ttl = timedelta(hours=24) if record.get("status") == "OK" else timedelta(hours=6)
        if age >= ttl:
            due.append(symbol)
        if len(due) >= min(int(limit), len(unique)):
            break
    if not due:
        return [], start
    last_index = unique.index(due[-1])
    return due, (last_index + 1) % len(unique)


def merge_intelligence_record(previous: Any, update: dict) -> dict:
    old = previous if isinstance(previous, dict) else {}
    new = dict(old)
    for key in ("fundamentals", "news"):
        value = update.get(key)
        if value:
            new[key] = value
        elif key not in new:
            new[key] = {} if key == "fundamentals" else []
    new["last_attempt_at"] = update.get("last_attempt_at")
    new["source"] = "Yahoo Finance"
    new["status"] = update.get("status", "BRAK DANYCH")
    new["errors"] = update.get("errors", {})
    if update.get("fundamentals"):
        new["fundamentals_as_of"] = update["last_attempt_at"]
    if update.get("news"):
        new["news_as_of"] = update["last_attempt_at"]
    return new


def fetch_symbol_intelligence(symbol: str, now: datetime | None = None,
                              ticker_factory=None) -> dict:
    """Fetch one symbol's facts and recent headlines; failures are explicit and non-fatal."""
    current = _utc_now(now)
    factory = ticker_factory or yf.Ticker
    errors = {}
    facts, headlines = {}, []
    try:
        ticker = factory(str(symbol).strip().upper())
    except Exception as exc:
        return {
            "fundamentals": {}, "news": [], "last_attempt_at": _iso(current),
            "status": "BŁĄD", "errors": {"ticker": type(exc).__name__},
        }
    try:
        getter = getattr(ticker, "get_info", None)
        raw_info = getter() if callable(getter) else (getattr(ticker, "info", {}) or {})
        facts = normalize_fundamentals(raw_info)
        if not facts:
            errors["fundamentals"] = "BRAK DANYCH"
    except Exception as exc:
        errors["fundamentals"] = type(exc).__name__
    try:
        getter = getattr(ticker, "get_news", None)
        raw_news = getter(count=5) if callable(getter) else getattr(ticker, "news", [])
        headlines = normalize_news(raw_news)
        if not headlines:
            errors["news"] = "BRAK DANYCH"
    except Exception as exc:
        errors["news"] = type(exc).__name__
    status = "OK" if facts and headlines else ("CZĘŚCIOWE" if facts or headlines else "BŁĄD")
    return {
        "fundamentals": facts, "news": headlines, "last_attempt_at": _iso(current),
        "status": status, "errors": errors,
    }


def format_intelligence_digest(state: Any, now: datetime | None = None,
                               max_headlines: int = 6) -> str:
    """Create a concise, recent-headline-only digest for the daily email report."""
    if not isinstance(state, dict):
        return ""
    symbols = state.get("symbols", {})
    if not isinstance(symbols, dict) or not symbols:
        return "Automatyczne fundamenty i wiadomości: brak zapisanych danych."
    current = _utc_now(now)
    coverage = sum(
        1 for item in symbols.values()
        if isinstance(item, dict) and item.get("fundamentals")
    )
    headlines = []
    for ticker, record in symbols.items():
        if not isinstance(record, dict):
            continue
        for item in record.get("news", []) if isinstance(record.get("news"), list) else []:
            if not isinstance(item, dict) or not item.get("title"):
                continue
            try:
                published = datetime.fromisoformat(str(item.get("published_at")).replace("Z", "+00:00"))
                if published.tzinfo is None:
                    published = published.replace(tzinfo=timezone.utc)
                published = published.astimezone(timezone.utc)
            except (TypeError, ValueError):
                continue
            age = current - published
            if age < timedelta(0) or age > timedelta(days=7):
                continue
            headlines.append((published, str(ticker), item))
    headlines.sort(key=lambda row: row[0], reverse=True)
    lines = [
        "AUTOMATYCZNE FUNDAMENTY I WIADOMOŚCI (Yahoo Finance)",
        f"Pokrycie fundamentalne: {coverage}/{len(symbols)} instrumentów w pamięci cache.",
        "Nagłówki opublikowane w ostatnich 7 dniach:",
    ]
    if not headlines:
        lines.append("- Brak nagłówków z wiarygodną datą publikacji w ostatnich 7 dniach.")
    else:
        for published, ticker, item in headlines[:max(0, int(max_headlines))]:
            publisher = f" — {item['publisher']}" if item.get("publisher") else ""
            url = f" ({item['url']})" if item.get("url") else ""
            lines.append(f"- {ticker}: {item['title']}{publisher}; {published:%Y-%m-%d %H:%M} UTC{url}")
    lines.append("Dane mają charakter informacyjny i nie zmieniają samodzielnie sygnałów transakcyjnych.")
    return "\n".join(lines)
