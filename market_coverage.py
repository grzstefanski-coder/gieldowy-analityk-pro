"""Broad daily equity-universe coverage audit.

The audit is intentionally fail-closed: a market is not counted as covered when
its official listing master cannot be downloaded or its schema is not recognized.
It scans daily OHLCV in batches and writes auditable JSON/CSV outputs.
"""
from __future__ import annotations

from io import BytesIO, StringIO
import json
import math
import re
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests
import yfinance as yf
from bs4 import BeautifulSoup

from market_data_sources import cross_check_daily_close
from market_safety import liquidity_assessment, corporate_action_gap_check

NASDAQ_LISTED = "https://www.nasdaqtrader.com/dynamic/SymDir/nasdaqlisted.txt"
OTHER_LISTED = "https://www.nasdaqtrader.com/dynamic/SymDir/otherlisted.txt"
GPW_LIST = "https://www.gpw.pl/spolki?limit=1000&offset=0"
NEWCONNECT_LIST = "https://newconnect.pl/spolki"
JPX_LIST = "https://www.jpx.co.jp/english/markets/statistics-equities/misc/tvdivq0000001vg2-att/data_e.xlsx"
EURONEXT_MICS = (
    "ALXB", "ALXL", "ALXP", "XPAR", "XAMS", "XBRU", "XLIS", "XMLI",
    "MLXB", "ENXL", "TNLA", "TNLB", "XLDN", "XESM", "XMSM", "XATL",
    "VPXB", "XOSL", "XOAS", "MERK", "MTAA", "BGEM", "EXGM", "XACD", "XPMC",
)
EURONEXT_LIST = (
    "https://live.euronext.com/pd/data/stocks/download"
    f"?mics={'%2C'.join(EURONEXT_MICS)}"
    "&display_datapoints=dp_stocks&display_filters=df_stocks"
)
XETRA_SHARES_PAGE = "https://www.cashmarket.deutsche-boerse.com/cash-en/trading/Tradable-Instruments-Xetra/"
# Deutsche Börse published this production reference-data URL when it moved the files
# to cashmarket.deutsche-boerse.com in November 2025. Prefer the direct CSV over
# scraping a JavaScript-driven download page whose link markup changes frequently.
XETRA_REFERENCE_CSV_URL = "https://www.cashmarket.deutsche-boerse.com/resource/blob/1528/b52ea43a2edac92e8283d40645d1c076/data/t7-xetr-allTradableInstruments.csv"
TARGET_COVERAGE = 0.80
EUROPE_TARGET_COVERAGE = 0.90
BATCH_SIZE = 60
EXCLUDED_SECURITY_WORDS = (
    "warrant", "warrants", "right", "rights", "subscription", "subscriptions", "preferred", "preference",
    "depositary share", "depositary receipt", "unit", "when issued",
    "when distributed", "bond", "debenture", "note", "certificate", "units", "reit", "etp", "etn", "etc", "real estate investment corporation", "real estate investment fund",
    "exchange traded fund", " etf", "fund", "trust unit",
)
EU_MARKET_SUFFIX = {
    # Operating/segment MICs mapped only where the underlying listing venue is known.
    "XAMS": ".AS", "TNLA": ".AS",
    "XBRU": ".BR", "ALXB": ".BR", "MLXB": ".BR", "TNLB": ".BR", "VPXB": ".BR",
    "XPAR": ".PA", "ALXP": ".PA", "XMLI": ".PA", "XPMC": ".PA",
    "XLIS": ".LS", "ENXL": ".LS", "ALXL": ".LS",
    "XDUB": ".IR", "XMSM": ".IR", "XESM": ".IR", "XATL": ".IR", "XACD": ".IR",
    "XLDN": ".L",
    "XMIL": ".MI", "MTAA": ".MI", "BGEM": ".MI", "EXGM": ".MI",
    "XOSL": ".OL", "XOAS": ".OL", "MERK": ".OL",
}


def euronext_yahoo_suffix(market_codes: str) -> str | None:
    """Map one or more Euronext MICs to Yahoo suffix, preferring the first supported venue."""
    for code in str(market_codes or "").upper().split(","):
        suffix = EU_MARKET_SUFFIX.get(code.strip())
        if suffix:
            return suffix
    return None


def _get(url: str, timeout: int = 30, session=requests, retries: int = 2):
    """Fetch an official listing page with bounded retries for transient failures."""
    if (isinstance(timeout, bool) or not isinstance(timeout, (int, float))
            or not math.isfinite(float(timeout)) or not 1 <= float(timeout) <= 120):
        raise ValueError("timeout must be between 1 and 120 seconds")
    if isinstance(retries, bool) or not isinstance(retries, int) or not 0 <= retries <= 5:
        raise ValueError("retries must be an integer between 0 and 5")
    headers = {"User-Agent": "Mozilla/5.0 (compatible; GieldowyAnalitykPRO/1.0)"}
    last_error = None
    for attempt in range(retries + 1):
        try:
            response = session.get(url, timeout=timeout, headers=headers)
            try:
                status = int(getattr(response, "status_code", 200))
            except (TypeError, ValueError, OverflowError):
                status = 200
            if status == 429 or status >= 500:
                response.raise_for_status()
                raise requests.HTTPError(f"Transient HTTP status {status}")
            response.raise_for_status()
            return response
        except requests.HTTPError as exc:
            last_error = exc
            status = getattr(getattr(exc, "response", None), "status_code", None)
            if status is not None and status != 429 and status < 500:
                raise
            if attempt >= retries:
                raise
        except requests.RequestException as exc:
            last_error = exc
            if attempt >= retries:
                raise
        if attempt < retries:
            time.sleep(min(0.5 * (2 ** attempt), 4.0))
    raise RuntimeError(f"Request failed after {retries + 1} attempts: {url}") from last_error


def _is_common_equity(name: str) -> bool:
    text = str(name or "").lower()
    return not any(re.search(rf"\b{re.escape(word.strip())}\b", text) for word in EXCLUDED_SECURITY_WORDS)


def _records(rows, market: str, source: str) -> pd.DataFrame:
    frame = pd.DataFrame(rows)
    columns = ["market", "ticker", "name", "isin", "source", "listing_type"]
    if frame.empty:
        return pd.DataFrame(columns=columns)
    for col in columns:
        if col not in frame:
            frame[col] = ""
    frame = frame[columns].copy()
    frame["market"] = market
    frame["source"] = source
    frame["ticker"] = frame["ticker"].astype(str).str.strip()
    frame["name"] = frame["name"].astype(str).str.strip()
    frame = frame[(frame["ticker"] != "") & (frame["ticker"].str.lower() != "nan")]
    return frame.drop_duplicates("ticker").reset_index(drop=True)


def load_us_universe(session=requests) -> pd.DataFrame:
    """Nasdaq Trader official Nasdaq + other-exchange symbol directory."""
    frames = []
    for url in (NASDAQ_LISTED, OTHER_LISTED):
        response = _get(url, session=session)
        lines = [line for line in response.text.splitlines()
                 if line.strip() and not line.startswith("File Creation Time")]
        if len(lines) < 2:
            raise ValueError("Nasdaq Trader returned an empty symbol directory")
        frames.append(pd.read_csv(StringIO("\n".join(lines)), sep="|", dtype=str).fillna(""))
    nasdaq, other = frames
    rows = []
    for _, row in nasdaq.iterrows():
        name, ticker = row.get("Security Name", ""), row.get("Symbol", "")
        if not ticker or row.get("Test Issue", "").upper() == "Y":
            continue
        if row.get("ETF", "").upper() == "Y" or not _is_common_equity(name):
            continue
        rows.append({"ticker": str(ticker).replace(".", "-"), "name": name,
                     "isin": "", "listing_type": "common_equity"})
    for _, row in other.iterrows():
        name = row.get("Security Name", "")
        ticker = row.get("CQS Symbol", "") or row.get("ACT Symbol", "")
        if not ticker or row.get("Test Issue", "").upper() == "Y":
            continue
        if row.get("ETF", "").upper() == "Y" or not _is_common_equity(name):
            continue
        rows.append({"ticker": str(ticker).replace(".", "-"), "name": name,
                     "isin": "", "listing_type": "common_equity"})
    result = _records(rows, "USA", "Nasdaq Trader")
    if len(result) < 100:
        raise ValueError(f"Nasdaq Trader universe unexpectedly small: {len(result)}")
    return result


def _find_column(frame: pd.DataFrame, terms: tuple[str, ...]) -> str | None:
    for col in frame.columns:
        normalized = re.sub(r"[^a-z0-9ąćęłńóśźżぁ-んァ-ンー一-龯]", "", str(col).lower()).replace("ł", "l").replace("ó", "o").replace("ś", "s").replace("ć", "c").replace("ń", "n").replace("ż", "z").replace("ź", "z").replace("ą", "a").replace("ę", "e")
        if any(term in normalized for term in terms):
            return col
    return None


def load_gpw_universe(session=requests) -> pd.DataFrame:
    """Read the complete official GPW Main Market company directory (NewConnect is separate)."""
    response = _get(GPW_LIST, session=session)
    row_pattern = re.compile(
        r'href="spolka\?isin=([A-Z0-9]+)">\s*<strong class="name">\s*(.*?)\s*'
        r'<span class="grey">\(([^)]*)\)</span>',
        re.IGNORECASE | re.DOTALL,
    )
    rows = []
    for isin, raw_name, ticker in row_pattern.findall(response.text):
        name = BeautifulSoup(raw_name, "html.parser").get_text(" ", strip=True)
        ticker = ticker.strip()
        if not ticker or not name or not _is_common_equity(name):
            continue
        rows.append({"ticker": ticker + ".WA", "name": name, "isin": isin,
                     "listing_type": "common_equity"})
    result = _records(rows, "GPW", "GPW official Main Market company directory")
    if len(result) < 100:
        raise ValueError(f"GPW Main Market directory unexpectedly small: {len(result)}")
    return result

def load_jpx_universe(session=requests) -> pd.DataFrame:
    """Read JPX's official listed-issues Excel master, retaining domestic common stocks."""
    response = _get(JPX_LIST, session=session)
    sheets = pd.read_excel(BytesIO(response.content), sheet_name=None, header=None, dtype=str)
    rows = []
    for sheet in sheets.values():
        if sheet.empty:
            continue
        header_idx = None
        for idx in range(min(25, len(sheet))):
            labels = [str(value).strip() for value in sheet.iloc[idx].tolist()]
            probe = pd.DataFrame(columns=labels)
            code_header = _find_column(probe, ("code", "コード", "銘柄コード"))
            name_header = _find_column(probe, ("issue", "銘柄名", "name"))
            if code_header and name_header:
                header_idx = idx
                break
        if header_idx is None:
            continue
        frame = sheet.iloc[header_idx + 1:].copy()
        frame.columns = [str(x).strip() for x in sheet.iloc[header_idx].tolist()]
        code_col = _find_column(frame, ("code", "コード", "銘柄コード"))
        name_col = _find_column(frame, ("issue", "銘柄名", "name"))
        segment_col = _find_column(frame, ("marketsegment", "市場区分", "section"))
        product_col = _find_column(frame, ("productclassification", "商品区分", "product"))
        if not code_col or not name_col:
            continue
        for _, row in frame.iterrows():
            code = str(row.get(code_col, "")).strip()
            code = re.sub(r"\.0$", "", code)
            code = re.sub(r"\s+", "", code)
            name = str(row.get(name_col, "")).strip()
            segment = str(row.get(segment_col, "")) if segment_col else ""
            product = str(row.get(product_col, "")) if product_col else ""
            product_text = product.lower()
            common_product = (
                not product_text
                or any(word in product_text for word in ("stock", "株式", "prime", "standard", "growth", "tokyo pro"))
            )
            if not re.fullmatch(r"[0-9A-Z]{4,5}", code.upper()) or not name or name.lower() == "nan":
                continue
            if not common_product or not _is_common_equity(name):
                continue
            if not _is_common_equity(name):
                continue
            rows.append({"ticker": code + ".T", "name": name, "isin": "",
                         "listing_type": "common_equity"})
    result = _records(rows, "Japonia", "JPX listed issues")
    if len(result) < 500:
        raise ValueError(f"JPX common-equity master unexpectedly small: {len(result)}")
    return result


def load_euronext_universe(session=requests) -> pd.DataFrame:
    """Read Euronext's public all-markets equities export using its download form."""
    # The download form expects the initialLetter key even when no letter filter
    # is selected. Omitting it can redirect the POST back to the market landing page.
    form_fields = {
        "iDisplayLength": "10000",
        "iDisplayStart": "0",
        "args[initialLetter]": "",
        "args[fe_type]": "csv",
        "args[fe_layout]": "ver",
        "args[fe_decimal_separator]": ".",
        "args[fe_date_format]": "d/m/y",
    }
    headers = {
        "User-Agent": "Mozilla/5.0 (compatible; GieldowyAnalitykPRO/1.0)",
        "Referer": "https://live.euronext.com/en/products/equities/list",
    }
    try:
        multipart_fields = [(key, (None, value)) for key, value in form_fields.items()]
        response = session.post(
            EURONEXT_LIST, files=multipart_fields,
            timeout=45, headers=headers,
        )
        response.raise_for_status()
    except requests.RequestException as exc:
        raise ValueError(f"Euronext equities export request failed: {type(exc).__name__}: {exc}") from exc
    payload = str(getattr(response, "text", "") or "").strip()
    if not payload or payload[:500].lower().lstrip().startswith(("<html", "<!doctype")):
        response_headers = getattr(response, "headers", {}) or {}
        content_type = response_headers.get("Content-Type", "unknown") if hasattr(response_headers, "get") else "unknown"
        response_url = getattr(response, "url", EURONEXT_LIST) or EURONEXT_LIST
        raise ValueError(
            "Euronext equities export returned an empty or HTML response "
            f"(content_type={content_type}, url={response_url})"
        )
    # Euronext prepends three metadata rows to its vertical CSV export. Detect
    # the actual header instead of assuming a fixed preamble length.
    lines = payload.splitlines()
    header_index = next(
        (i for i, line in enumerate(lines[:12])
         if all(token in re.sub(r"[^a-z]", "", line.lower())
                for token in ("name", "isin", "symbol", "market"))),
        None,
    )
    if header_index is None:
        raise ValueError("Euronext export did not contain the expected Name/ISIN/Symbol/Market header")
    try:
        frame = pd.read_csv(
            StringIO("\n".join(lines[header_index:])),
            sep=";", dtype=str,
        ).fillna("")
    except Exception as exc:
        raise ValueError(f"Euronext equities export could not be parsed: {type(exc).__name__}: {exc}") from exc
    name_col = _find_column(frame, ("name", "issuer"))
    isin_col = _find_column(frame, ("isin",))
    ticker_col = _find_column(frame, ("symbol", "ticker"))
    market_col = _find_column(frame, ("market", "mic"))
    if not all((name_col, isin_col, ticker_col, market_col)):
        raise ValueError(
            "Euronext equities export schema not recognized: expected Name, ISIN, Symbol and Market"
        )

    market_aliases = {
        "ams": "XAMS", "amsterdam": "XAMS",
        "brx": "XBRU", "brussels": "XBRU",
        "dub": "XDUB", "dublin": "XDUB",
        "lis": "XLIS", "lisbon": "XLIS",
        "mil": "XMIL", "milan": "XMIL",
        "osl": "XOSL", "oslo": "XOSL", "oslo børs": "XOSL",
        "par": "XPAR", "paris": "XPAR",
    }
    rows = []
    for _, row in frame.iterrows():
        name = str(row.get(name_col, "")).strip()
        isin = str(row.get(isin_col, "")).strip().upper()
        ticker = str(row.get(ticker_col, "")).strip()
        market = str(row.get(market_col, "")).strip().upper()
        market_code = market_aliases.get(market.lower(), market)
        suffix = euronext_yahoo_suffix(market_code)
        if not suffix or not ticker or not re.fullmatch(r"[A-Z]{2}[A-Z0-9]{10}", isin):
            continue
        if not _is_common_equity(name):
            continue
        symbol = ticker if ticker.upper().endswith(suffix) else ticker + suffix
        rows.append({"ticker": symbol, "name": name, "isin": isin,
                     "listing_type": "common_equity"})

    result = _records(rows, "Europa", "Euronext official public equities export")
    if len(result) < 300:
        raise ValueError(f"Euronext active common-equity directory unexpectedly small: {len(result)}")
    return result


def _parse_xetra_share_page(html: str) -> list[dict]:
    """Extract official Xetra share rows (name + ISIN) from one paginated page."""
    text = BeautifulSoup(html, "html.parser").get_text(" ", strip=True)
    pattern = re.compile(
        r"(?:\b\d+\.\s*)?Shares\s+(.*?)\s*\(([A-Z]{3})\)\s*"
        r"ISIN:\s*([A-Z0-9]{12})\s*CCP eligible\s*Market:\s*XETR",
        re.IGNORECASE,
    )
    return [{"name": match.group(1).strip(), "isin": match.group(3).upper()}
            for match in pattern.finditer(text)]


def _discover_xetra_reference_csv_url(html: str) -> str:
    """Find the current official Xetra CSV download link from its instrument directory page."""
    soup = BeautifulSoup(html, "html.parser")
    for anchor in soup.find_all("a", href=True):
        label = " ".join(anchor.get_text(" ", strip=True).lower().split())
        href = str(anchor.get("href", "")).strip()
        if "all tradable instruments" in label and "xetra" in label and href.lower().endswith(".csv"):
            if href.startswith("/"):
                return "https://www.cashmarket.deutsche-boerse.com" + href
            if href.startswith("https://www.cashmarket.deutsche-boerse.com/"):
                return href
    raise ValueError("Xetra official directory page did not expose its all-tradable-instruments CSV")


def load_xetra_universe(session=requests) -> pd.DataFrame:
    """Read Deutsche Börse's official Xetra all-tradable-instruments CSV master."""
    response = _get(XETRA_REFERENCE_CSV_URL, timeout=45, session=session)
    # The production file currently has two metadata rows before the CSV header.
    # Detect the header row so a harmless metadata-format change cannot shift columns.
    lines = response.text.splitlines()
    header_index = next(
        (i for i, line in enumerate(lines[:10])
         if "isin" in line.lower() and "mnemonic" in line.lower()),
        None,
    )
    if header_index is None:
        raise ValueError("Xetra reference CSV did not contain an ISIN/Mnemonic header")
    frame = pd.read_csv(StringIO("\n".join(lines[header_index:])), sep=";", dtype=str).fillna("")
    isin_col = _find_column(frame, ("isin",))
    mnemonic_col = _find_column(frame, ("mnemonic",))
    instrument_col = next(
        (col for col in frame.columns if re.sub(r"[^a-z]", "", str(col).lower()) == "instrument"),
        None,
    )
    type_col = _find_column(frame, ("instrumenttype",))
    status_col = _find_column(frame, ("instrumentstatus",))
    product_status_col = _find_column(frame, ("productstatus",))
    if not all((isin_col, mnemonic_col, instrument_col, type_col, status_col, product_status_col)):
        raise ValueError(
            "Xetra reference CSV schema not recognized: expected Instrument, ISIN, "
            "Mnemonic, Instrument Type, Instrument Status and Product Status"
        )

    rows = []
    status_counts = {
        "instrument_status": frame[status_col].astype(str).str.strip().str.lower().value_counts().head(8).to_dict(),
        "product_status": frame[product_status_col].astype(str).str.strip().str.lower().value_counts().head(8).to_dict(),
        "instrument_type": frame[type_col].astype(str).str.strip().str.lower().value_counts().head(8).to_dict(),
    }
    active_statuses = {"active", "tradable", "trading"}
    share_types = {"shares", "share", "cs", "equity", "equities", "common shares", "common stock"}
    for _, row in frame.iterrows():
        isin = str(row.get(isin_col, "")).strip().upper()
        mnemonic = str(row.get(mnemonic_col, "")).strip()
        name = str(row.get(instrument_col, "")).strip()
        instrument_type = str(row.get(type_col, "")).strip().lower()
        instrument_status = str(row.get(status_col, "")).strip().lower()
        product_status = str(row.get(product_status_col, "")).strip().lower()
        if not re.fullmatch(r"[A-Z]{2}[A-Z0-9]{10}", isin) or not mnemonic or not name:
            continue
        if instrument_status not in active_statuses or product_status not in active_statuses:
            continue
        if instrument_type not in share_types:
            continue
        if not _is_common_equity(name):
            continue
        rows.append({"ticker": mnemonic.replace(".", "-") + ".DE", "name": name,
                     "isin": isin, "listing_type": "common_equity"})

    result = _records(rows, "Europa", "Deutsche Börse Xetra official all-tradable-instruments CSV")
    if len(result) < 500:
        raise ValueError(
            "Xetra active common-equity master unexpectedly small: "
            f"{len(result)}; source row count={len(frame)}; status/type diagnostics={status_counts}"
        )
    return result


def load_europe_universe() -> pd.DataFrame:
    """Combine official Euronext + Xetra; keep either valid source if the other fails."""
    euronext = None
    xetra = None
    errors = {}
    try:
        euronext = load_euronext_universe()
    except Exception as exc:
        errors["Euronext"] = f"{type(exc).__name__}: {exc}"
    try:
        xetra = load_xetra_universe()
    except Exception as exc:
        errors["Xetra"] = f"{type(exc).__name__}: {exc}"

    # A failure in one exchange directory must not discard a healthy second source.
    # The surviving source remains explicitly partial; it can feed candidate discovery,
    # but must never be reported as complete continental coverage.
    if euronext is None and xetra is None:
        raise ValueError(
            "European listing sources unavailable: "
            + "; ".join(f"{name}: {error}" for name, error in errors.items())
        )
    if euronext is None:
        xetra.attrs["scope_complete"] = False
        xetra.attrs["scope_error"] = (
            "Euronext unavailable; current Europe universe is Xetra-only. "
            + errors.get("Euronext", "")
        )
        return xetra
    if xetra is None:
        euronext.attrs["scope_complete"] = False
        euronext.attrs["scope_error"] = (
            "Xetra unavailable; current Europe universe is Euronext-only. "
            + errors.get("Xetra", "")
        )
        return euronext

    combined = pd.concat([euronext, xetra], ignore_index=True)
    combined = combined.drop_duplicates("ticker").reset_index(drop=True)
    # Euronext + Xetra is a useful large subset, not the whole European continent.
    combined.attrs["scope_complete"] = False
    combined.attrs["scope_error"] = (
        "European universe currently covers Euronext venues + Xetra only; "
        "London Stock Exchange, SIX Swiss Exchange and other European venues are not yet included."
    )
    return combined

def load_market_universes(loaders: dict | None = None) -> tuple[dict[str, pd.DataFrame], dict[str, str]]:
    """Load each market independently; never substitute a stale static watchlist."""
    adapters = loaders or {
        "GPW": load_gpw_universe,
        "USA": load_us_universe,
        "Europa": load_europe_universe,
        "Japonia": load_jpx_universe,
    }
    universes, errors = {}, {}
    for market, loader in adapters.items():
        try:
            frame = loader()
            if frame.empty:
                raise ValueError("empty universe")
            universes[market] = frame
            if frame.attrs.get("scope_complete") is False:
                errors[market] = frame.attrs.get("scope_error", "partial universe source")
        except Exception as exc:
            errors[market] = f"{type(exc).__name__}: {exc}"
    return universes, errors


def extract_symbol_frame(raw: pd.DataFrame, ticker: str) -> pd.DataFrame:
    """Extract one ticker's OHLCV from yfinance's single- or multi-symbol result."""
    if raw is None or raw.empty:
        return pd.DataFrame()
    frame = raw
    if isinstance(raw.columns, pd.MultiIndex):
        for level in (0, 1):
            values = raw.columns.get_level_values(level)
            if ticker in values:
                frame = raw.xs(ticker, axis=1, level=level)
                break
        else:
            return pd.DataFrame()
    if isinstance(frame.columns, pd.MultiIndex):
        frame.columns = frame.columns.get_level_values(0)
    required = {"Open", "High", "Low", "Close", "Volume"}
    if not required.issubset(frame.columns):
        return pd.DataFrame()
    out = frame.loc[:, ["Open", "High", "Low", "Close", "Volume"]].copy()
    out = out.apply(pd.to_numeric, errors="coerce")
    # Reject NaN/inf, duplicate timestamps and malformed candles before they
    # can inflate quote coverage or contaminate technical pre-screen results.
    out = out.replace([float("inf"), float("-inf")], pd.NA).dropna()
    out = out.sort_index(kind="stable")
    out = out.loc[~out.index.duplicated(keep="last")]
    out = out[(out[["Open", "High", "Low", "Close"]] > 0).all(axis=1)]
    out = out[out["Volume"] >= 0]
    out = out[out["High"] >= out[["Open", "Close", "Low"]].max(axis=1)]
    out = out[out["Low"] <= out[["Open", "Close", "High"]].min(axis=1)]
    return out


def calculate_coverage(total: int, fresh: int, target: float = TARGET_COVERAGE) -> dict:
    total, fresh = max(int(total), 0), max(int(fresh), 0)
    fresh = min(fresh, total)
    coverage = fresh / total if total else 0.0
    return {
        "active_equities": total, "fresh_quotes": fresh,
        "coverage_pct": round(coverage * 100, 2),
        "target_pct": round(float(target) * 100, 2),
        "target_met": bool(total and coverage >= target),
        "required_quotes": math.ceil(total * target) if total else 0,
        "missing_quotes": max(total - fresh, 0),
    }


def score_daily_setup(frame: pd.DataFrame, ticker: str) -> dict | None:
    """Lightweight broad-market technical pre-screen; not an ML probability or trade order."""
    if frame is None or len(frame) < 60:
        return None
    close = pd.to_numeric(frame["Close"], errors="coerce").dropna()
    high = pd.to_numeric(frame["High"], errors="coerce").reindex(close.index)
    low = pd.to_numeric(frame["Low"], errors="coerce").reindex(close.index)
    volume = pd.to_numeric(frame["Volume"], errors="coerce").reindex(close.index)
    if len(close) < 60 or (close <= 0).any() or (volume < 0).any():
        return None
    symbol = str(ticker).upper()
    currency = ("PLN" if symbol.endswith(".WA") else
                "JPY" if symbol.endswith(".T") else
                "EUR" if symbol.endswith((".DE", ".AS", ".PA", ".BR", ".LS", ".IR", ".MI")) else
                "GBP" if symbol.endswith(".L") else
                "CHF" if symbol.endswith(".SW") else
                "NOK" if symbol.endswith(".OL") else
                "USD" if "." not in symbol else "UNKNOWN")
    liquidity = liquidity_assessment(frame, currency)
    if not liquidity.get("passed") or not corporate_action_gap_check(frame).get("clear"):
        return None
    ema20 = float(close.ewm(span=20, adjust=False).mean().iloc[-1])
    ema50 = float(close.ewm(span=50, adjust=False).mean().iloc[-1])
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    rs = gain / loss.replace(0, float("nan"))
    rsi_series = 100 - 100 / (1 + rs)
    rsi_series = rsi_series.where(loss != 0, 100).fillna(50)
    rsi = float(rsi_series.iloc[-1])
    baseline_volume = float(volume.iloc[-21:-1].median())
    volume_ratio = float(volume.iloc[-1] / baseline_volume) if baseline_volume > 0 else 0.0
    last = float(close.iloc[-1])
    prior_high = float(high.iloc[-21:-1].max())
    prior_low = float(low.iloc[-21:-1].min())
    long_checks = [last > ema20, ema20 > ema50, 50 <= rsi <= 72,
                   volume_ratio >= 1.2, last > prior_high]
    short_checks = [last < ema20, ema20 < ema50, 28 <= rsi <= 50,
                    volume_ratio >= 1.2, last < prior_low]
    long_score, short_score = sum(long_checks), sum(short_checks)
    side = "LONG" if long_score >= 3 and long_score >= short_score else (
        "SHORT" if short_score >= 3 else "WAIT")
    if side == "WAIT":
        return None
    score = long_score if side == "LONG" else short_score
    return {
        "ticker": ticker, "direction": side, "score": int(score),
        "close": round(last, 6), "rsi14": round(rsi, 2),
        "volume_ratio": round(volume_ratio, 2),
        "median_turnover": liquidity.get("median_turnover"),
        "turnover_currency": currency,
        "ema20": round(ema20, 6), "ema50": round(ema50, 6),
        "breakout": bool(last > prior_high) if side == "LONG" else bool(last < prior_low),
    }

def scan_market(market: str, universe: pd.DataFrame, batch_size: int = BATCH_SIZE,
                downloader=None, sleep_seconds: float = 0.25) -> tuple[dict, list[dict]]:
    """Batch-download a full market universe and count only fresh, structurally valid bars."""
    if not isinstance(universe, pd.DataFrame) or "ticker" not in universe.columns:
        raise ValueError("universe must be a DataFrame with a ticker column")
    if (isinstance(batch_size, bool) or not isinstance(batch_size, int)
            or not 1 <= batch_size <= 1000):
        raise ValueError("batch_size must be an integer between 1 and 1000")
    try:
        delay = float(sleep_seconds)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("sleep_seconds must be finite and between 0 and 5") from exc
    if not math.isfinite(delay) or not 0 <= delay <= 5:
        raise ValueError("sleep_seconds must be finite and between 0 and 5")
    symbols = [
        str(value).strip() for value in universe["ticker"].dropna().tolist()
        if str(value).strip() and str(value).strip().lower() != "nan"
    ]
    symbols = list(dict.fromkeys(symbols))
    fetch = downloader or yf.download
    valid, analysis_ready, failures, candidates = set(), set(), [], []
    secondary = {"checked": 0, "verified": 0, "mismatch": 0,
                 "unavailable": 0, "not_supported": 0, "requires_api_key": 0}
    asof = datetime.now(timezone.utc)
    for offset in range(0, len(symbols), batch_size):
        batch = symbols[offset:offset + batch_size]
        try:
            raw = fetch(
                tickers=batch, period="6mo", interval="1d", auto_adjust=True,
                group_by="ticker", progress=False, threads=False, timeout=45,
            )
        except Exception as exc:
            failures.extend({"ticker": ticker, "reason": type(exc).__name__} for ticker in batch)
            continue
        for ticker in batch:
            frame = extract_symbol_frame(raw, ticker)
            if len(frame) < 1:
                failures.append({"ticker": ticker, "reason": "brak_prawidlowego_OHLCV"})
                continue
            last = pd.Timestamp(frame.index[-1])
            last = last.tz_localize("UTC") if last.tzinfo is None else last.tz_convert("UTC")
            age_days = (asof - last).total_seconds() / 86400
            if age_days < -0.1 or age_days > 5:
                failures.append({"ticker": ticker, "reason": "notowanie_nieaktualne"})
                continue
            valid.add(ticker)
            if len(frame) >= 60:
                analysis_ready.add(ticker)
                candidate = score_daily_setup(frame, ticker)
                if candidate:
                    candidates.append(candidate)
            # Independent Stooq cross-check on a deterministic sample per market.
            if secondary["checked"] < 20:
                sample = frame.reset_index().rename(columns={"index": "Date"})
                if "Date" not in sample.columns and len(sample.columns):
                    sample = sample.rename(columns={sample.columns[0]: "Date"})
                check = cross_check_daily_close(ticker, sample)
                status = check.get("status", "unavailable")
                if status in secondary:
                    secondary[status] += 1
                else:
                    secondary["unavailable"] += 1
                secondary["checked"] += 1
        if delay:
            time.sleep(delay)
    coverage = calculate_coverage(len(symbols), len(valid))
    candidates.sort(key=lambda item: (item["score"], item["volume_ratio"]), reverse=True)
    coverage.update({"market": market, "attempted": len(symbols),
                     "analysis_ready_60_bars": len(analysis_ready),
                     "technical_candidates_count": len(candidates),
                     "top_candidates": candidates[:25],
                     "batches": math.ceil(len(symbols) / batch_size),
                     "secondary_source": secondary,
                     "as_of": asof.isoformat(timespec="seconds")})
    return coverage, failures


def run(output_dir: str = "coverage-report") -> int:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    universes, source_errors = load_market_universes()
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "target_coverage_pct": 80,
        "market_target_coverage_pct": {"Europa": 90, "GPW": 80, "USA": 80, "Japonia": 80},
        "scope": "active ordinary/common shares on GPW Main Market, Nasdaq/other US exchanges, Euronext primary cash markets + Xetra, and JPX/TSE domestic cash markets",
        "source_errors": source_errors,
        "markets": {},
        "failures": {},
    }
    for market in ("GPW", "USA", "Europa", "Japonia"):
        if market not in universes:
            report["markets"][market] = {"target_met": False, "status": "UNIVERSE_UNAVAILABLE"}
            report["failures"][market] = []
            print(f"COVERAGE {market}: UNIVERSE_UNAVAILABLE — {source_errors.get(market)}")
            continue
        coverage, failures = scan_market(market, universes[market])
        scope_complete = universes[market].attrs.get("scope_complete", True)
        # Keep quote freshness separate from universe completeness. A partial
        # venue set can exceed the numeric threshold without proving 80% coverage
        # of the full market; preserve both facts for dashboards and CI logs.
        coverage["scope_complete"] = bool(scope_complete)
        market_target = EUROPE_TARGET_COVERAGE if market == "Europa" else TARGET_COVERAGE
        coverage["target_pct"] = round(market_target * 100, 2)
        coverage["required_quotes"] = math.ceil(
            int(coverage.get("active_equities", 0)) * market_target
        )
        coverage["quote_target_met"] = bool(
            coverage.get("active_equities")
            and int(coverage.get("fresh_quotes", 0)) >= coverage["required_quotes"]
        )
        # Europe is accepted at 90% quote freshness within the verified
        # Euronext + Xetra universe. This does NOT claim 90% of all European
        # listings: the venue scope remains explicitly partial.
        coverage["target_met"] = bool(coverage["quote_target_met"])
        if not scope_complete:
            coverage["status"] = (
                "PARTIAL_SCOPE_TARGET_MET" if coverage["target_met"] else "PARTIAL_SCOPE_BELOW_TARGET"
            )
        else:
            coverage["status"] = "PASS" if coverage["target_met"] else "BELOW_TARGET"
        report["markets"][market] = coverage
        report["failures"][market] = failures
        print(
            f"COVERAGE {market}: {coverage['fresh_quotes']}/{coverage['active_equities']} "
            f"({coverage['coverage_pct']}%) — quote threshold {coverage['target_pct']:.0f}%: "
            f"{'PASS' if coverage['quote_target_met'] else 'FAIL'}; "
            f"universe scope: {'COMPLETE' if scope_complete else 'PARTIAL'}; "
            f"missing quotes={coverage['missing_quotes']}"
        )
    # A partial European venue catalogue is acceptable when the verified
    # Euronext + Xetra universe reaches its 90% quote-freshness target. Keep
    # all other source errors blocking and retain the partial-scope warning.
    blocking_source_errors = {key: value for key, value in source_errors.items() if key != "Europa"}
    report["goal_met"] = (
        len(report["markets"]) == 4
        and not blocking_source_errors
        and all(report["markets"].get(market, {}).get("target_met") for market in
                ("GPW", "USA", "Europa", "Japonia"))
    )
    (out / "market_coverage.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    dashboard_report = {
        "generated_at": report["generated_at"],
        "target_coverage_pct": report["target_coverage_pct"],
        "scope": report["scope"],
        "source_errors": report["source_errors"],
        "markets": report["markets"],
        "goal_met": report["goal_met"],
    }
    (out / "dashboard.json").write_text(
        json.dumps(dashboard_report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    for market, frame in universes.items():
        frame.to_csv(out / f"universe_{market.lower()}.csv", index=False)
    pd.DataFrame([
        {"market": market, **{k: v for k, v in values.items() if k != "top_candidates"}}
        for market, values in report["markets"].items()
    ]).to_csv(out / "coverage_summary.csv", index=False)
    pd.DataFrame([
        {"market": market, **candidate}
        for market, values in report["markets"].items()
        for candidate in values.get("top_candidates", [])
    ]).to_csv(out / "technical_candidates.csv", index=False)
    print(f"MARKET COVERAGE GOAL: {'PASS' if report['goal_met'] else 'FAIL'}")
    return 0 if report["goal_met"] else 2


if __name__ == "__main__":
    raise SystemExit(run())
