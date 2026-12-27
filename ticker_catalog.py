"""Downloadable equity symbol catalog.

US listings are sourced from Nasdaq Trader's public symbol directory.
Other supported markets are searched on demand through Yahoo Finance search.
This is a discovery catalog, not a guarantee of every global instrument.
"""
from __future__ import annotations

from io import StringIO
import re
from typing import Any

import pandas as pd
import requests

NASDAQ_LISTED_URL = "https://www.nasdaqtrader.com/dynamic/SymDir/nasdaqlisted.txt"
OTHER_LISTED_URL = "https://www.nasdaqtrader.com/dynamic/SymDir/otherlisted.txt"
YAHOO_SEARCH_URL = "https://query1.finance.yahoo.com/v1/finance/search"


def _read_pipe_file(text: str) -> pd.DataFrame:
    if not isinstance(text, str) or not text.strip():
        return pd.DataFrame()
    lines = [line for line in text.splitlines()
             if line.strip() and not line.startswith("File Creation Time")]
    if len(lines) < 2:
        return pd.DataFrame()
    return pd.read_csv(StringIO("\\n".join(lines)), sep="|", dtype=str)


def _truthy_flag(value: Any) -> bool:
    return str(value or "").strip().upper() == "Y"


def download_us_catalog(session=requests, timeout: int = 20,
                        include_etfs: bool = True) -> pd.DataFrame:
    """Download Nasdaq + NYSE/NYSE American/NYSE Arca symbol directories."""
    response_nasdaq = session.get(NASDAQ_LISTED_URL, timeout=timeout)
    response_nasdaq.raise_for_status()
    response_other = session.get(OTHER_LISTED_URL, timeout=timeout)
    response_other.raise_for_status()
    nasdaq = _read_pipe_file(response_nasdaq.text)
    other = _read_pipe_file(response_other.text)
    rows: list[dict[str, Any]] = []

    for _, row in nasdaq.iterrows():
        symbol = str(row.get("Symbol", "")).strip()
        if not symbol or _truthy_flag(row.get("Test Issue")):
            continue
        is_etf = _truthy_flag(row.get("ETF"))
        if is_etf and not include_etfs:
            continue
        rows.append({
            "Ticker": symbol.replace(".", "-"),
            "Nazwa": str(row.get("Security Name", "")).strip(),
            "Rynek": "USA",
            "Giełda": "NASDAQ",
            "Typ": "ETF" if is_etf else "Akcja / inny papier",
            "Źródło": "Nasdaq Trader",
        })

    exchange_names = {
        "N": "NYSE", "A": "NYSE American", "P": "NYSE Arca",
        "Z": "Cboe BZX", "V": "IEX",
    }
    for _, row in other.iterrows():
        raw_symbol = str(row.get("CQS Symbol") or row.get("ACT Symbol") or "").strip()
        if not raw_symbol or raw_symbol.lower() == "nan" or _truthy_flag(row.get("Test Issue")):
            continue
        is_etf = _truthy_flag(row.get("ETF"))
        if is_etf and not include_etfs:
            continue
        exchange_code = str(row.get("Exchange", "")).strip().upper()
        rows.append({
            "Ticker": raw_symbol.replace(".", "-"),
            "Nazwa": str(row.get("Security Name", "")).strip(),
            "Rynek": "USA",
            "Giełda": exchange_names.get(exchange_code, f"Inna ({exchange_code})"),
            "Typ": "ETF" if is_etf else "Akcja / inny papier",
            "Źródło": "Nasdaq Trader",
        })
    result = pd.DataFrame(rows)
    if result.empty:
        raise ValueError("Źródło symboli USA zwróciło pusty katalog.")
    result = result.drop_duplicates(subset=["Ticker", "Giełda"]).sort_values(
        ["Giełda", "Ticker"]
    ).reset_index(drop=True)
    return result


def search_yahoo_symbols(query: str, market: str = "Wszystkie",
                         session=requests, timeout: int = 15,
                         count: int = 100) -> pd.DataFrame:
    """Search Yahoo Finance symbols by ticker/company name for global exchanges."""
    query = str(query or "").strip()
    if len(query) < 2:
        return pd.DataFrame(columns=["Ticker", "Nazwa", "Rynek", "Giełda", "Typ", "Źródło"])
    response = session.get(
        YAHOO_SEARCH_URL,
        params={"q": query, "quotesCount": min(max(int(count), 1), 100),
                "newsCount": 0, "listsCount": 0, "quotesQueryId": "tss_match_phrase_query"},
        headers={"User-Agent": "Mozilla/5.0"},
        timeout=timeout,
    )
    response.raise_for_status()
    payload = response.json()
    rows = []
    for item in payload.get("quotes", []):
        quote_type = str(item.get("quoteType", "")).upper()
        if quote_type not in {"EQUITY", "ETF", "MUTUALFUND", "INDEX"}:
            continue
        symbol = str(item.get("symbol", "")).strip()
        if not symbol:
            continue
        exchange = str(item.get("exchDisp") or item.get("exchange") or "")
        region = str(item.get("region") or "")
        market_name = _market_for_symbol(symbol, exchange, region)
        if market != "Wszystkie" and market_name != market:
            continue
        rows.append({
            "Ticker": symbol,
            "Nazwa": str(item.get("longname") or item.get("shortname") or ""),
            "Rynek": market_name,
            "Giełda": exchange,
            "Typ": {"EQUITY": "Akcja", "ETF": "ETF",
                    "MUTUALFUND": "Fundusz", "INDEX": "Indeks"}.get(quote_type, quote_type),
            "Źródło": "Yahoo Finance",
        })
    if not rows:
        return pd.DataFrame(columns=["Ticker", "Nazwa", "Rynek", "Giełda", "Typ", "Źródło"])
    return pd.DataFrame(rows).drop_duplicates("Ticker").sort_values(
        ["Rynek", "Giełda", "Ticker"]
    ).reset_index(drop=True)


def _market_for_symbol(symbol: str, exchange: str, region: str) -> str:
    text = f"{symbol} {exchange} {region}".lower()
    if symbol.endswith(".WA") or "warsaw" in text:
        return "GPW"
    if symbol.endswith(".T") or "tokyo" in text or "japan" in text:
        return "Japonia"
    if any(symbol.endswith(suffix) for suffix in (".DE", ".PA", ".AS", ".MI", ".MC", ".BR", ".SW", ".L")):
        return "Europa"
    if any(name in text for name in ("paris", "frankfurt", "amsterdam", "london", "milan", "xetra", "swiss")):
        return "Europa"
    if any(name in text for name in ("nasdaq", "nyse", "new york", "nyq", "nms", "nys", "amex", "bats")):
        return "USA"
    return "Inny"


def filter_catalog(catalog: pd.DataFrame, query: str) -> pd.DataFrame:
    """Case-insensitive ticker/company-name filter for a downloaded catalog."""
    if catalog is None or catalog.empty:
        return pd.DataFrame() if catalog is None else catalog.copy()
    query = str(query or "").strip()
    if not query:
        return catalog.copy()
    mask = pd.Series(False, index=catalog.index)
    for column in ("Ticker", "Nazwa"):
        if column in catalog.columns:
            mask |= catalog[column].astype(str).str.contains(re.escape(query), case=False, na=False)
    return catalog.loc[mask].reset_index(drop=True)
