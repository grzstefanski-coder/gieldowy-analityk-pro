import hmac
import json
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf
from ticker_catalog import download_us_catalog, search_yahoo_symbols, filter_catalog
from market_worker import evaluate_matured, has_forecast_for_session
from signal_engine import TARGET_RETURN_THRESHOLD, train_and_signal, calibrate_probability, backtest_oos_probabilities, backtest_long_signals, calculate_position_size, simulate_portfolio_backtest, chronological_backtest_split, validate_market_data, benchmark_buy_hold_return, equal_weight_strategy_return, simulate_buy_hold_benchmark, label_trades_by_market_regime, assess_backtest_robustness, compare_backtest_horizons, summarize_forecast_performance, assess_strategy_deterioration

st.set_page_config(page_title="Giełdowy Analityk PRO", page_icon="📈", layout="wide")

# Latest broad-market coverage snapshot (published by the scheduled audit).
COVERAGE_SNAPSHOT_PATH = Path("data/market_coverage_latest.json")
if COVERAGE_SNAPSHOT_PATH.exists():
    try:
        coverage_snapshot = json.loads(COVERAGE_SNAPSHOT_PATH.read_text(encoding="utf-8"))
        st.subheader("Pokrycie szerokiego rynku")
        st.caption(
            f"Aktualizacja: {coverage_snapshot.get('generated_at', 'brak daty')} · "
            f"Cel: minimum {coverage_snapshot.get('target_coverage_pct', 80)}% świeżych notowań"
        )
        coverage_markets = coverage_snapshot.get("markets", {})
        coverage_cols = st.columns(4)
        for col, market_name in zip(coverage_cols, ("GPW", "USA", "Europa", "Japonia")):
            market_data = coverage_markets.get(market_name, {})
            if market_data.get("coverage_pct") is not None:
                col.metric(
                    market_name,
                    f"{market_data.get('coverage_pct', 0):.1f}%",
                    f"{market_data.get('fresh_quotes', 0)}/{market_data.get('active_equities', 0)} spółek",
                )
            else:
                col.metric(market_name, "BRAK DANYCH", "katalog lub notowania niedostępne")
        if coverage_snapshot.get("goal_met"):
            st.success("Cel pokrycia rynku ≥80% osiągnięty na wszystkich czterech rynkach.")
        else:
            st.warning("Cel pokrycia ≥80% nie został jeszcze osiągnięty na wszystkich rynkach.")
        source_errors = coverage_snapshot.get("source_errors", {})
        if source_errors:
            st.caption("Problemy z katalogami: " + " · ".join(
                f"{name}: {reason}" for name, reason in source_errors.items()
            ))
        candidate_rows = []
        for market_name, market_data in coverage_markets.items():
            for candidate in market_data.get("top_candidates", []):
                candidate_rows.append({"Rynek": market_name, **candidate})
        if candidate_rows:
            st.markdown("**Kandydaci z szerokiego skanera technicznego**")
            st.caption("Wstępny filtr techniczny, nie sygnał ML ani automatyczne zlecenie.")
            st.dataframe(
                pd.DataFrame(candidate_rows).head(30),
                width="stretch",
                hide_index=True,
            )
    except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
        st.warning(f"Nie można odczytać raportu pokrycia rynku: {type(exc).__name__}")
else:
    st.info("Raport szerokiego pokrycia rynku pojawi się po pierwszym pełnym audycie.")

DATA_DIR = Path("data")
PORTFOLIO_FILE = DATA_DIR / "paper_portfolio.json"
FORECAST_FILE = DATA_DIR / "forecast_log.json"
STARTING_CASH = 2000.0
WATCHLIST = ["PKN.WA", "KGH.WA", "ALE.WA", "AAPL", "MSFT", "8031.T", "SXR8.DE"]
MARKET_UNIVERSE = {
    "GPW": ["PKN.WA", "KGH.WA", "ALE.WA", "PKO.WA", "PZU.WA"],
    "USA": ["AAPL", "MSFT", "NVDA", "AMZN", "META", "TSLA"],
    "Europa": ["SAP.DE", "ASML.AS", "SIE.DE", "MC.PA"],
    "Japonia": ["8031.T", "8058.T", "7203.T", "6758.T"],
}

@st.cache_data(ttl=300, show_spinner=False)
def load_catalog_quotes(tickers: tuple[str, ...], period_sessions: int = 1) -> pd.DataFrame:
    """Fetch batched daily prices and calculate latest price movement for catalog rows."""
    symbols = [str(t).strip().upper() for t in tickers if str(t).strip()]
    columns = ["Ticker", "Ostatni kurs", "Zmiana %", "Kierunek", "Data notowania"]
    if not symbols:
        return pd.DataFrame(columns=columns)
    raw = yf.download(
        tickers=symbols, period="3mo", interval="1d", auto_adjust=True,
        group_by="ticker", progress=False, threads=True
    )
    rows = []
    for symbol in symbols:
        try:
            if isinstance(raw.columns, pd.MultiIndex):
                if symbol not in raw.columns.get_level_values(0):
                    continue
                prices = raw[symbol]
            else:
                prices = raw
            if "Close" not in prices:
                continue
            close = pd.to_numeric(prices["Close"], errors="coerce").dropna()
            if len(close) < 2:
                continue
            last_price = float(close.iloc[-1])
            base_index = max(0, len(close) - 1 - int(period_sessions))
            base_price = float(close.iloc[base_index])
            if base_price <= 0:
                continue
            change_pct = (last_price / base_price - 1.0) * 100.0
            direction = "🟢 WZROST" if change_pct > 0.0001 else ("🔴 SPADEK" if change_pct < -0.0001 else "⚪ BEZ ZMIAN")
            rows.append({
                "Ticker": symbol,
                "Ostatni kurs": last_price,
                "Zmiana %": change_pct,
                "Kierunek": direction,
                "Data notowania": str(close.index[-1].date()) if hasattr(close.index[-1], "date") else str(close.index[-1]),
            })
        except (KeyError, TypeError, ValueError, IndexError):
            continue
    return pd.DataFrame(rows, columns=columns)


@st.cache_data(ttl=900, show_spinner=False)
def load_history(ticker: str, period: str = "2y") -> pd.DataFrame:
    data = yf.download(ticker, period=period, interval="1d", auto_adjust=True, progress=False)
    if data.empty:
        return pd.DataFrame()
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)
    data = data.rename_axis("Date").reset_index()
    data["SMA20"] = data["Close"].rolling(20).mean()
    data["SMA50"] = data["Close"].rolling(50).mean()
    delta = data["Close"].diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = -delta.clip(upper=0).rolling(14).mean()
    # RSI: obsłuż również serie bez spadkowych sesji (RSI = 100),
    # zamiast pozostawiać w takim przypadku pustą wartość.
    rs = gain / loss.replace(0, float("nan"))
    rsi = 100 - (100 / (1 + rs))
    rsi = rsi.mask((loss == 0) & (gain > 0), 100)
    rsi = rsi.mask((gain == 0) & (loss > 0), 0)
    rsi = rsi.mask((gain == 0) & (loss == 0), 50)
    data["RSI14"] = rsi
    data["Return"] = data["Close"].pct_change()
    data["Volatility20"] = data["Return"].rolling(20).std() * (252 ** 0.5) * 100
    return data.dropna(subset=["Close"])

@st.cache_data(ttl=900, show_spinner=False)
def load_fx_to_pln(currency: str) -> float | None:
    """Return PLN per one unit of foreign currency using Yahoo Finance FX quotes."""
    currency = str(currency).upper().strip()
    if currency == "PLN":
        return 1.0
    if currency not in {"USD", "EUR", "JPY", "GBP", "CHF"}:
        return None
    try:
        fx = yf.download(f"{currency}PLN=X", period="5d", interval="1d",
                         auto_adjust=True, progress=False)
        if fx.empty or "Close" not in fx:
            return None
        values = pd.to_numeric(fx["Close"].iloc[:, 0] if isinstance(fx["Close"], pd.DataFrame)
                               else fx["Close"], errors="coerce").dropna()
        rate = float(values.iloc[-1]) if not values.empty else None
        return rate if rate is not None and np.isfinite(rate) and rate > 0 else None
    except Exception:
        return None


def quote_currency_for_ticker(ticker: str | None) -> str | None:
    """Map every supported project exchange suffix to its quote currency."""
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
    if "." not in symbol:
        return "USD"
    return None


def assess(data):
    if data.empty or len(data) < 55:
        return "Brak danych", 0, "Za mało danych do oceny."
    last = data.iloc[-1]
    score, notes = 0, []
    if last["Close"] > last["SMA20"]:
        score += 1; notes.append("Kurs powyżej SMA20")
    else: notes.append("Kurs poniżej SMA20")
    if last["SMA20"] > last["SMA50"]:
        score += 1; notes.append("SMA20 powyżej SMA50")
    else: notes.append("SMA20 poniżej SMA50")
    if pd.notna(last["RSI14"]) and 50 <= last["RSI14"] <= 70:
        score += 1; notes.append("RSI potwierdza dodatnie momentum")
    elif pd.notna(last["RSI14"]) and last["RSI14"] > 70:
        notes.append("RSI wskazuje możliwe wykupienie")
    else: notes.append("RSI nie potwierdza silnego momentum")
    label = "Pozytywny układ techniczny" if score == 3 else ("Mieszany układ" if score == 2 else "Słaby układ techniczny")
    return label, score, " • ".join(notes)


@st.cache_data(ttl=3600, show_spinner=False)
def load_fundamentals(ticker: str) -> dict:
    """Podstawowe dane spółki z Yahoo Finance; pola mogą być niedostępne."""
    try:
        info = yf.Ticker(ticker).info or {}
        keys = {
            "Nazwa": "longName", "Sektor": "sector", "Branża": "industry",
            "Kapitalizacja": "marketCap", "P/E": "trailingPE",
            "Forward P/E": "forwardPE", "P/B": "priceToBook",
            "Marża netto": "profitMargins", "ROE": "returnOnEquity",
            "Dług / kapitał": "debtToEquity", "Wzrost przychodów": "revenueGrowth",
            "Wzrost zysku": "earningsGrowth", "Przepływy operacyjne": "operatingCashflow",
            "Wolne przepływy": "freeCashflow", "Dywidenda": "dividendYield",
            "Beta": "beta", "Waluta": "currency"
        }
        return {label: info.get(key) for label, key in keys.items() if info.get(key) is not None}
    except Exception:
        return {}

def risk_snapshot(data: pd.DataFrame, entry: float, risk_pct: float = 1.0) -> dict:
    """Szacunkowy ATR i poziomy ryzyka; nie są gwarantowanymi poziomami realizacji."""
    if data.empty or len(data) < 25 or entry <= 0:
        return {}
    d = data.copy()
    # Niektóre źródła lub instrumenty mogą nie zwracać High/Low.
    # W takim przypadku nie wyliczaj ATR z niekompletnych danych.
    if not {"High", "Low", "Close"}.issubset(d.columns):
        return {}
    high = pd.to_numeric(d["High"], errors="coerce")
    low = pd.to_numeric(d["Low"], errors="coerce")
    close = pd.to_numeric(d["Close"], errors="coerce")
    if high.isna().all() or low.isna().all() or close.isna().all():
        return {}
    prev = close.shift(1)
    tr = pd.concat([(high-low), (high-prev).abs(), (low-prev).abs()], axis=1).max(axis=1)
    atr = float(tr.rolling(14).mean().iloc[-1])
    if not pd.notna(atr) or atr <= 0:
        return {}
    stop = entry - 2 * atr
    target = entry + 3 * atr
    return {"ATR": atr, "Stop": max(0.0, stop), "Cel": target,
            "Ryzyko %": max(0.0, (entry-stop)/entry*100),
            "Potencjał %": (target-entry)/entry*100,
            "Wielkość pozycji": (STARTING_CASH * risk_pct/100) / max(entry-stop, 0.000001)}

def wilson_lower_bound(successes: int, total: int, z: float = 1.96) -> float | None:
    """Dolna granica dwustronnego 95% przedziału Wilsona dla trafności (%)."""
    if total <= 0 or successes < 0 or successes > total or z <= 0:
        return None
    proportion = successes / total
    z_squared = z ** 2
    denominator = 1 + z_squared / total
    center = proportion + z_squared / (2 * total)
    margin = z * ((proportion * (1 - proportion) / total
                   + z_squared / (4 * total ** 2)) ** 0.5)
    return max(0.0, (center - margin) / denominator * 100)


def learning_profile(forecasts: list, ticker: str) -> dict:
    """Konserwatywna korekta punktacji na podstawie zamkniętych prognoz."""
    done = [x for x in forecasts if x.get("ticker") == ticker and x.get("status") in ("Trafna", "Nietrafna")]
    count = len(done)
    if count < 3:
        return {"count": count, "accuracy": None, "adjustment": 0}
    successes = sum(x.get("status") == "Trafna" for x in done)
    accuracy = successes / count
    # Przy małej próbie pokazujemy wynik, ale nie pozwalamy mu zmieniać rankingu.
    if count < 20:
        return {"count": count, "accuracy": accuracy * 100, "adjustment": 0}
    lower = wilson_lower_bound(successes, count)
    upper = 100 - wilson_lower_bound(count - successes, count)
    adjustment = 1 if lower > 50 else (-1 if upper < 50 else 0)
    return {"count": count, "accuracy": accuracy * 100, "adjustment": adjustment}

def get_storage_config():
    """Odczytuje konfigurację z Streamlit Secrets; klucze nigdy nie trafiają do repo."""
    try:
        url = str(st.secrets.get("SUPABASE_URL", "")).strip().rstrip("/")
        # Accept either the project root URL or a copied REST endpoint.
        # The app constructs /rest/v1/app_state itself, so remove API suffixes.
        for suffix in ("/rest/v1/app_state", "/rest/v1"):
            if url.lower().endswith(suffix):
                url = url[:-len(suffix)].rstrip("/")
                break
        # Prefer the current Supabase secret key; retain legacy service_role support.
        key = str(st.secrets.get("SUPABASE_SECRET_KEY", "")).strip()
        if not key:
            key = str(st.secrets.get("SUPABASE_SERVICE_ROLE_KEY", "")).strip()
        app_password = str(st.secrets.get("APP_PASSWORD", "")).strip()
    except Exception:
        return {"url": "", "key": "", "app_password": ""}
    if bool(url) != bool(key):
        st.error("Konfiguracja bazy jest niepełna. Ustaw SUPABASE_URL i SUPABASE_SERVICE_ROLE_KEY w Streamlit Secrets.")
        st.stop()
    return {"url": url, "key": key, "app_password": app_password}


STORAGE = get_storage_config()
REMOTE_STORAGE = bool(STORAGE["url"] and STORAGE["key"])


def require_app_access():
    """Przy bazie chmurowej wymagaj hasła, aby nie udostępniać danych publicznie."""
    if not REMOTE_STORAGE:
        return
    if not STORAGE["app_password"]:
        st.error("Baza danych jest skonfigurowana, ale brakuje APP_PASSWORD. Ustaw hasło dostępu w Streamlit Secrets.")
        st.stop()
    if not st.session_state.get("authenticated", False):
        st.title("🔐 Giełdowy Analityk PRO")
        with st.form("app_login"):
            entered = st.text_input("Hasło dostępu", type="password")
            submitted = st.form_submit_button("Zaloguj")
        if submitted:
            if hmac.compare_digest(entered, STORAGE["app_password"]):
                st.session_state["authenticated"] = True
                st.rerun()
            st.error("Nieprawidłowe hasło.")
        st.stop()


def _supabase_headers():
    headers = {
        "apikey": STORAGE["key"],
        "Content-Type": "application/json",
        "Prefer": "return=representation,resolution=merge-duplicates",
    }
    # Legacy service_role keys are JWTs and also work as bearer tokens.
    # New sb_secret keys are API keys, not JWTs: send them only in apikey.
    if STORAGE["key"].startswith("eyJ"):
        headers["Authorization"] = f"Bearer {STORAGE['key']}"
    return headers


def _local_state():
    DATA_DIR.mkdir(exist_ok=True)
    portfolio = {"starting_cash": STARTING_CASH, "cash": STARTING_CASH, "trades": []}
    forecasts = []
    try:
        if PORTFOLIO_FILE.exists():
            loaded = json.loads(PORTFOLIO_FILE.read_text(encoding="utf-8"))
            if isinstance(loaded, dict) and isinstance(loaded.get("trades"), list):
                portfolio = loaded
    except (json.JSONDecodeError, OSError, TypeError):
        st.error("Nie można odczytać lokalnego pliku portfela.")
    try:
        if FORECAST_FILE.exists():
            loaded = json.loads(FORECAST_FILE.read_text(encoding="utf-8"))
            if isinstance(loaded, list):
                forecasts = loaded
    except (json.JSONDecodeError, OSError, TypeError):
        st.error("Nie można odczytać lokalnego dziennika prognoz.")
    return {"portfolio": portfolio, "forecasts": forecasts, "notification_state": {}}


def _write_local_state(state):
    DATA_DIR.mkdir(exist_ok=True)
    PORTFOLIO_FILE.write_text(json.dumps(state["portfolio"], ensure_ascii=False, indent=2), encoding="utf-8")
    FORECAST_FILE.write_text(json.dumps(state["forecasts"], ensure_ascii=False, indent=2), encoding="utf-8")


def load_state():
    """Pobiera stan z Supabase. Przy pierwszym uruchomieniu migruje lokalne JSON-y."""
    if not REMOTE_STORAGE:
        return _local_state()
    endpoint = f"{STORAGE['url']}/rest/v1/app_state"
    try:
        response = requests.get(
            endpoint,
            params={"id": "eq.1", "select": "portfolio,forecasts,notification_state,updated_at"},
            headers=_supabase_headers(),
            timeout=15,
        )
        response.raise_for_status()
        try:
            rows = response.json()
        except ValueError as parse_exc:
            content_type = response.headers.get("Content-Type", "brak")
            body_preview = (response.text or "").strip().replace("\\n", " ")[:300]
            raise RuntimeError(
                f"Supabase zwrócił odpowiedź bez poprawnego JSON (HTTP {response.status_code}, "
                f"Content-Type: {content_type}). Początek odpowiedzi: {body_preview or '[pusta odpowiedź]'}. "
                "Sprawdź Project URL i klucz API w Streamlit Secrets."
            ) from parse_exc
        if not isinstance(rows, list):
            raise RuntimeError("Supabase zwrócił nieoczekiwany format danych zamiast listy rekordów.")
        if rows:
            row = rows[0]
            return {
                "portfolio": row.get("portfolio") or {"starting_cash": STARTING_CASH, "cash": STARTING_CASH, "trades": []},
                "forecasts": row.get("forecasts") or [],
                "notification_state": row.get("notification_state") or {},
                "_updated_at": row.get("updated_at"),
            }
        # Jednorazowe przeniesienie istniejących danych plikowych do bazy.
        state = _local_state()
        save_state(state)
        return state
    except (requests.RequestException, RuntimeError) as exc:
        st.error(f"Nie można połączyć się z trwałą bazą Supabase. Dane nie zostały zapisane lokalnie jako pozorny sukces. Szczegóły: {exc}")
        st.stop()


def save_state(state):
    if not REMOTE_STORAGE:
        _write_local_state(state)
        return
    endpoint = f"{STORAGE['url']}/rest/v1/app_state"
    new_updated_at = pd.Timestamp.now(tz="UTC").isoformat()
    payload = {
        "portfolio": state["portfolio"],
        "forecasts": state["forecasts"],
        "notification_state": state.get("notification_state") or {},
        "updated_at": new_updated_at,
    }
    try:
        expected_updated_at = state.get("_updated_at")
        if expected_updated_at:
            # Optimistic concurrency: never overwrite a newer scanner/UI update
            # with a stale snapshot loaded earlier in this Streamlit session.
            response = requests.patch(
                endpoint,
                params={"id": "eq.1", "updated_at": f"eq.{expected_updated_at}"},
                headers={**_supabase_headers(), "Prefer": "return=representation"},
                json=payload,
                timeout=15,
            )
        else:
            # First-run bootstrap is insert-only; a racing existing row is not overwritten.
            response = requests.post(
                endpoint,
                params={"on_conflict": "id"},
                headers={**_supabase_headers(), "Prefer": "resolution=ignore-duplicates,return=representation"},
                json={"id": 1, **payload},
                timeout=15,
            )
        response.raise_for_status()
        try:
            rows = response.json()
        except ValueError:
            rows = []
        if not isinstance(rows, list) or not rows:
            raise RuntimeError("Konflikt zapisu: stan w bazie zmienił się od ostatniego odczytu. Odśwież aplikację i ponów operację.")
        state["_updated_at"] = rows[0].get("updated_at") or new_updated_at
    except (requests.RequestException, RuntimeError) as exc:
        st.error(f"Nie udało się bezpiecznie zapisać danych w Supabase. Nie nadpisano nowszego stanu. Szczegóły: {exc}")
        st.stop()


APP_STATE = None


def load_portfolio():
    return APP_STATE["portfolio"]


def save_portfolio(portfolio):
    APP_STATE["portfolio"] = portfolio
    save_state(APP_STATE)


def load_forecasts():
    return APP_STATE["forecasts"]


def save_forecasts(forecasts):
    APP_STATE["forecasts"] = forecasts
    save_state(APP_STATE)


def holdings_from_trades(trades):
    holdings = {}
    for trade in trades:
        ticker = trade["ticker"]
        holdings[ticker] = holdings.get(ticker, 0.0) + (1 if trade["side"] == "BUY" else -1) * float(trade["quantity"])
    return {k: v for k, v in holdings.items() if v > 1e-8}

require_app_access()
APP_STATE = load_state()

st.title("📈 Giełdowy Analityk PRO")
storage_label = "Supabase – zapis trwały" if REMOTE_STORAGE else "Tryb lokalny – zapis nietrwały w chmurze"
st.caption(f"Wersja 0.7 • {storage_label} • dziennik prognoz, skaner rynku i test historyczny • portfel wyłącznie symulowany")

if REMOTE_STORAGE:
    st.success("Dane portfela i prognoz są pobierane z trwałej bazy Supabase.")
else:
    st.warning("Baza trwała nie jest jeszcze podłączona. W Streamlit Cloud pliki lokalne mogą zniknąć po restarcie.")

portfolio = load_portfolio()
tab_analysis, tab_portfolio, tab_watchlist, tab_scanner, tab_backtest, tab_forecasts, tab_fundamentals, tab_report, tab_ml, tab_catalog = st.tabs(["Analiza spółki", "Portfel testowy", "Watchlista", "Skaner rynku", "Test historyczny", "Dziennik prognoz", "Fundamenty i ryzyko", "Raport agenta", "Sygnały ML", "Katalog spółek"])

with tab_analysis:
    with st.sidebar:
        st.header("Ustawienia analizy")
        ticker = st.text_input("Ticker", value=st.session_state.get("catalog_selected_ticker", "PKN.WA"), key="analysis_ticker").strip().upper()
        period = st.selectbox("Historia", ["6mo", "1y", "2y", "5y"], index=2)
        st.caption("GPW: PKN.WA, KGH.WA • USA: AAPL, MSFT • Japonia: 8031.T • ETF: SXR8.DE")
        if st.button("Odśwież dane"):
            st.cache_data.clear()
    if ticker:
        with st.spinner(f"Pobieram dane dla {ticker}..."):
            df = load_history(ticker, period)
        if df.empty:
            st.error("Nie udało się pobrać danych. Sprawdź ticker lub spróbuj później.")
        else:
            last = df.iloc[-1]
            previous = df.iloc[-2] if len(df) > 1 else last
            change = (float(last["Close"]) / float(previous["Close"]) - 1) * 100 if float(previous["Close"]) else 0
            label, score, explanation = assess(df)
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Ostatni kurs", f"{last['Close']:.2f}", f"{change:+.2f}%")
            c2.metric("RSI (14)", f"{last['RSI14']:.1f}" if pd.notna(last["RSI14"]) else "n/d")
            c3.metric("SMA 20", f"{last['SMA20']:.2f}" if pd.notna(last["SMA20"]) else "n/d")
            c4.metric("Zmienność roczna", f"{last['Volatility20']:.1f}%" if pd.notna(last["Volatility20"]) else "n/d")
            st.subheader("Wykres i średnie kroczące")
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=df["Date"], y=df["Close"], name="Kurs"))
            fig.add_trace(go.Scatter(x=df["Date"], y=df["SMA20"], name="SMA20"))
            fig.add_trace(go.Scatter(x=df["Date"], y=df["SMA50"], name="SMA50"))
            fig.update_layout(height=460, hovermode="x unified", yaxis_title="Cena")
            st.plotly_chart(fig, width="stretch")
            st.subheader("Ocena techniczna – reguły prototypu")
            st.write(f"**{label}** — {score}/3 punktów")
            st.write(explanation)
            st.caption("Jawna punktacja wskaźników, nie wytrenowany model AI ani sygnał transakcyjny.")
            with st.expander("Dane historyczne"):
                st.dataframe(df.tail(30).sort_values("Date", ascending=False), width="stretch")

with tab_portfolio:
    st.subheader("💼 Portfel testowy")
    st.info("Kapitał początkowy: 2 000,00 PLN. To wyłącznie symulacja – nie łączy się z rachunkiem maklerskim i nie składa zleceń.")
    if not REMOTE_STORAGE:
        st.warning("Bez podłączonego Supabase pliki na Streamlit Cloud mogą zniknąć po restarcie. Pobieraj kopie JSON.")
    st.download_button("Pobierz kopię zapasową portfela", data=json.dumps(portfolio, ensure_ascii=False, indent=2), file_name="portfel_testowy_backup.json", mime="application/json")
    backup_file = st.file_uploader("Przywróć portfel z kopii JSON", type=["json"], key="portfolio_backup_upload")
    if backup_file is not None and st.button("Przywróć kopię portfela"):
        try:
            restored = json.loads(backup_file.getvalue().decode("utf-8"))
            if not isinstance(restored, dict) or not isinstance(restored.get("trades"), list) or "cash" not in restored:
                raise ValueError("Nieprawidłowy format kopii.")
            restored["starting_cash"] = float(restored.get("starting_cash", STARTING_CASH))
            restored["cash"] = float(restored["cash"])
            save_portfolio(restored)
            st.success("Portfel przywrócony.")
            st.rerun()
        except (ValueError, TypeError, UnicodeDecodeError, json.JSONDecodeError):
            st.error("Nie udało się przywrócić kopii. Wybierz prawidłowy plik JSON wyeksportowany z aplikacji.")
    holdings = holdings_from_trades(portfolio["trades"])
    cash = float(portfolio["cash"])
    invested_cost = sum(float(t["quantity"]) * float(t["price_pln"]) * (1 if t["side"] == "BUY" else -1) for t in portfolio["trades"])
    m1, m2, m3 = st.columns(3)
    m1.metric("Gotówka", f"{cash:,.2f} zł")
    m2.metric("Liczba pozycji", str(len(holdings)))
    m3.metric("Transakcje", str(len(portfolio["trades"])))
    st.markdown("#### Kalkulator wielkości pozycji i ryzyka")
    st.caption("Szacuje liczbę jednostek na podstawie ATR(14), budżetu ryzyka i limitu alokacji. Wynik jest orientacyjny; nie wysyła zleceń.")
    rc1, rc2, rc3, rc4 = st.columns(4)
    risk_ticker = rc1.text_input("Ticker do kalkulatora", value="PKN.WA", key="risk_ticker").strip().upper()
    risk_pct = rc2.number_input("Ryzyko kapitału (%)", min_value=0.1, max_value=3.0, value=1.0, step=0.1, key="risk_pct")
    allocation_pct = rc3.number_input("Maks. alokacja (%)", min_value=1.0, max_value=100.0, value=20.0, step=1.0, key="allocation_pct")
    stop_multiple = rc4.number_input("Stop-loss (x ATR)", min_value=0.5, max_value=5.0, value=2.0, step=0.5, key="stop_multiple")
    if st.button("Oblicz bezpieczną wielkość pozycji", key="calc_position_size"):
        try:
            risk_history = load_history(risk_ticker, "1y")
            if risk_history.empty:
                st.warning("Brak danych cenowych dla wybranego tickera.")
            else:
                latest_price = float(risk_history.iloc[-1]["Close"])
                currency = quote_currency_for_ticker(risk_ticker)
                fx_rate = load_fx_to_pln(currency) if currency else None
                risk_data = risk_snapshot(risk_history, latest_price)
                if not risk_data or not risk_data.get("ATR"):
                    st.warning("Za mało danych OHLC do obliczenia ATR.")
                elif fx_rate is None:
                    st.warning("Nie udało się wiarygodnie pobrać kursu walutowego. Kalkulator nie wyliczy pozycji bez przeliczenia na PLN.")
                else:
                    sizing = calculate_position_size(latest_price * fx_rate, risk_data["ATR"] * fx_rate,
                                                     cash, risk_pct, stop_multiple, allocation_pct)
                    q1, q2, q3, q4 = st.columns(4)
                    q1.metric("Cena odniesienia", f"{latest_price:.2f} {currency}")
                    q2.metric("Sugerowana liczba jednostek", f"{sizing['quantity']:.4f}")
                    q3.metric("Wartość pozycji", f"{sizing['position_value']:.2f} zł")
                    q4.metric("Stop-loss orientacyjny", f"{sizing['stop_price'] / fx_rate:.2f} {currency}")
                    st.caption(f"Kurs orientacyjny: 1 {currency} = {fx_rate:.4f} PLN • budżet ryzyka: {sizing['risk_budget']:.2f} zł • ryzyko przy stopie: {sizing['risk_amount']:.2f} zł • alokacja: {sizing.get('allocation_pct', 0):.1f}% gotówki. Kurs walutowy może się zmieniać.")
        except Exception as exc:
            st.error(f"Nie udało się obliczyć wielkości pozycji: {type(exc).__name__}")

    st.markdown("#### Zapisz transakcję testową")
    with st.form("paper_trade_form"):
        side = st.selectbox("Rodzaj", ["BUY", "SELL"], format_func=lambda x: "Kupno" if x == "BUY" else "Sprzedaż")
        trade_ticker = st.text_input("Ticker", value="PKN.WA").strip().upper()
        quantity = st.number_input("Liczba jednostek", min_value=0.0001, value=1.0, step=1.0, format="%.4f")
        price_pln = st.number_input("Cena jednej jednostki w PLN", min_value=0.01, value=100.0, step=1.0)
        submitted = st.form_submit_button("Zapisz transakcję")
    if submitted:
        if not trade_ticker:
            st.error("Wpisz ticker.")
        else:
            value = float(quantity) * float(price_pln)
            current_qty = holdings.get(trade_ticker, 0.0)
            if side == "BUY" and value > cash:
                st.error(f"Za mało gotówki. Dostępne: {cash:.2f} zł.")
            elif side == "SELL" and float(quantity) > current_qty + 1e-8:
                st.error(f"Nie masz tylu jednostek. Dostępne: {current_qty:.4f}.")
            else:
                portfolio["cash"] = cash - value if side == "BUY" else cash + value
                portfolio["trades"].append({"side": side, "ticker": trade_ticker, "quantity": float(quantity), "price_pln": float(price_pln), "date": pd.Timestamp.now().isoformat(timespec="seconds")})
                save_portfolio(portfolio)
                st.success("Transakcja testowa zapisana trwale." if REMOTE_STORAGE else "Transakcja testowa zapisana lokalnie.")
                st.rerun()
    if holdings:
        st.markdown("#### Aktualne pozycje")
        rows = [{"Ticker": k, "Jednostki": round(v, 4)} for k, v in holdings.items()]
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
    else:
        st.write("Portfel jest pusty. Możesz dodać pierwszą symulowaną transakcję.")
    if portfolio["trades"]:
        st.markdown("#### Dziennik transakcji")
        history = pd.DataFrame(portfolio["trades"])
        history = history.rename(columns={"side":"Typ", "ticker":"Ticker", "quantity":"Jednostki", "price_pln":"Cena PLN", "date":"Data"})
        st.dataframe(history.sort_values("Data", ascending=False), width="stretch", hide_index=True)
    if st.button("Resetuj portfel do 2 000 zł", type="secondary"):
        save_portfolio({"starting_cash": STARTING_CASH, "cash": STARTING_CASH, "trades": []})
        st.rerun()


    st.divider()
    st.markdown("### 🤖 Autonomiczny portfel paper trading")
    st.caption("Oddzielny portfel prowadzony przez skaner. Nie jest połączony z ręcznym portfelem powyżej ani z rachunkiem maklerskim.")
    if REMOTE_STORAGE:
        try:
            paper_response = requests.get(
                f"{STORAGE['url']}/rest/v1/paper_portfolio",
                params={"id": "eq.1", "select": "state,updated_at"},
                headers=_supabase_headers(),
                timeout=15,
            )
            paper_response.raise_for_status()
            paper_rows = paper_response.json()
            if isinstance(paper_rows, list) and paper_rows:
                forward_state = paper_rows[0].get("state") or {}
                forward_cash = float(forward_state.get("cash", 0) or 0)
                forward_equity = float(forward_state.get("equity_pln", forward_cash) or 0)
                forward_positions = forward_state.get("positions", [])
                forward_closed = forward_state.get("closed_trades", [])
                f1, f2, f3, f4 = st.columns(4)
                f1.metric("Kapitał netto", f"{forward_equity:,.2f} zł")
                f2.metric("Gotówka", f"{forward_cash:,.2f} zł")
                f3.metric("Otwarte pozycje", str(len(forward_positions)))
                f4.metric("Zamknięte transakcje", str(len(forward_closed)))
                f5, f6 = st.columns(2)
                f5.metric("Wynik od startu", f"{forward_equity - float(forward_state.get('starting_cash', 2000)):+,.2f} zł")
                f6.metric("Obsunięcie od szczytu", f"{float(forward_state.get('drawdown_pct', 0) or 0):.2f}%")
                if forward_state.get("halted"):
                    st.error("Blokada nowych wejść aktywna: osiągnięto limit obsunięcia 15%.")
                if forward_positions:
                    st.markdown("**Otwarte pozycje**")
                    st.dataframe(pd.DataFrame(forward_positions), width="stretch", hide_index=True)
                else:
                    st.info("Brak otwartych pozycji paper trading.")
                if forward_closed:
                    st.markdown("**Ostatnie zamknięte transakcje**")
                    closed_frame = pd.DataFrame(forward_closed)
                    if "exit_date" in closed_frame:
                        closed_frame = closed_frame.sort_values("exit_date", ascending=False)
                    st.dataframe(closed_frame.head(50), width="stretch", hide_index=True)
                st.download_button(
                    "Pobierz kopię autonomicznego portfela JSON",
                    data=json.dumps(forward_state, ensure_ascii=False, indent=2),
                    file_name="autonomiczny_paper_trading_backup.json",
                    mime="application/json",
                )
                st.caption(f"Ostatni zapis: {paper_rows[0].get('updated_at', '—')} • limity: maks. 5 pozycji, 20% na pozycję, 40% na rynek, ryzyko 1% kapitału na transakcję.")
                experimental = forward_state.get("experimental_portfolio") or {}
                if isinstance(experimental, dict) and experimental.get("strategy") == "MOMENTUM_BREAKOUT_PULLBACK_V1":
                    st.divider()
                    st.markdown("### 🧪 Eksperymentalny portfel — momentum / breakout")
                    st.caption("Niezależny ledger 2 000 zł. Nie miesza się z portfelem ML powyżej. Sygnały są wykonywane dopiero na kolejnej sesji.")
                    exp_cash = float(experimental.get("cash", 0) or 0)
                    exp_equity = float(experimental.get("equity_pln", exp_cash) or 0)
                    exp_positions = experimental.get("positions", [])
                    exp_pending = experimental.get("pending_entries", [])
                    exp_closed = experimental.get("closed_trades", [])
                    exp_start = float(experimental.get("starting_cash", 2000) or 2000)
                    e1, e2, e3, e4, e5 = st.columns(5)
                    e1.metric("Kapitał netto", f"{exp_equity:,.2f} zł")
                    e2.metric("Gotówka", f"{exp_cash:,.2f} zł")
                    e3.metric("Otwarte", str(len(exp_positions)))
                    e4.metric("Oczekujące", str(len(exp_pending)))
                    e5.metric("Zamknięte", str(len(exp_closed)))
                    e6, e7 = st.columns(2)
                    e6.metric("Wynik od startu", f"{exp_equity - exp_start:+,.2f} zł")
                    e7.metric("Obsunięcie od szczytu", f"{float(experimental.get('drawdown_pct', 0) or 0):.2f}%")
                    if experimental.get("halted"):
                        st.error("Eksperymentalna strategia zatrzymała nowe wejścia po obsunięciu 15%.")
                    if exp_pending:
                        st.markdown("**Sygnały oczekujące na następną sesję**")
                        st.dataframe(pd.DataFrame(exp_pending), width="stretch", hide_index=True)
                    if exp_positions:
                        st.markdown("**Otwarte pozycje eksperymentalne**")
                        st.dataframe(pd.DataFrame(exp_positions), width="stretch", hide_index=True)
                    if exp_closed:
                        st.markdown("**Zamknięte transakcje eksperymentalne**")
                        exp_closed_frame = pd.DataFrame(exp_closed)
                        if "exit_date" in exp_closed_frame:
                            exp_closed_frame = exp_closed_frame.sort_values("exit_date", ascending=False)
                        st.dataframe(exp_closed_frame.head(50), width="stretch", hide_index=True)
                    learning = experimental.get("learning_summary") or {}
                    with st.expander("🧠 Dziennik nauki na błędach i wyniki strategii", expanded=True):
                        st.caption("Wnioski są opisowe. Parametry strategii nie zmieniają się automatycznie; najpierw wymagany jest test w trybie shadow.")
                        st.write(f"Przejrzane transakcje: {learning.get('reviewed_trades', 0)} • wynik zamkniętych: {learning.get('net_pnl_pln', 0):+.2f} zł")
                        setup_rows = []
                        for setup_name, metrics in (learning.get("by_setup") or {}).items():
                            setup_rows.append({
                                "Strategia": setup_name, "Transakcje": metrics.get("trades"),
                                "Skuteczność %": metrics.get("win_rate_pct"),
                                "Wynik netto zł": metrics.get("net_pnl_pln"),
                                "Śr. zysk zł": metrics.get("average_win_pln"),
                                "Śr. strata zł": metrics.get("average_loss_pln"),
                                "Ocena": metrics.get("assessment"),
                            })
                        if setup_rows:
                            st.dataframe(pd.DataFrame(setup_rows), width="stretch", hide_index=True)
                        learning_rows = experimental.get("learning_log", [])
                        if learning_rows:
                            st.dataframe(pd.DataFrame(learning_rows).sort_values("reviewed_at", ascending=False).head(30),
                                         width="stretch", hide_index=True)
                        else:
                            st.info("Brak zamkniętych transakcji do analizy. Agent zacznie wyciągać wnioski po pierwszych zamknięciach.")
                    st.caption(
                        f"Strategia: {experimental.get('strategy')} • "
                        f"aktualizacja: {experimental.get('updated_at', '—')} • "
                        "limity: 4 pozycje, 15% kapitału na pozycję, 50% ekspozycji łącznie, "
                        "ryzyko 0,5% kapitału na transakcję."
                    )

                intraday = forward_state.get("intraday_portfolio") or {}
                st.divider()
                st.markdown("### ⚡ Autonomiczny portfel INTRADAY — świece 5-minutowe")
                st.caption(
                    "Oddzielny portfel symulowany 2 000 zł. Analiza 1m (potwierdzenie), 5m (sygnał), "
                    "15m i 60m (zgodność trendu); EMA 9/21, VWAP, RSI, wolumen i wybicia. "
                    "Uwzględnia prowizję i poślizg; dane Yahoo Finance "
                    "mogą być opóźnione. Decyzje tylko na zamkniętych świecach."
                )
                intra_cash = float(intraday.get("cash", 2000) or 0)
                intra_equity = float(intraday.get("equity_pln", intra_cash) or 0)
                intra_positions = intraday.get("positions", [])
                intra_closed = intraday.get("closed_trades", [])
                intra_signals = intraday.get("signals", [])
                q1, q2, q3, q4, q5 = st.columns(5)
                q1.metric("Kapitał netto", f"{intra_equity:,.2f} zł")
                q2.metric("Gotówka", f"{intra_cash:,.2f} zł")
                q3.metric("Otwarte", str(len(intra_positions)))
                q4.metric("Zamknięte", str(len(intra_closed)))
                q5.metric("Sygnały", str(len(intra_signals)))
                q6, q7 = st.columns(2)
                q6.metric("Wynik od startu", f"{intra_equity - float(intraday.get('starting_cash', 2000) or 2000):+,.2f} zł")
                q7.metric("Obsunięcie", f"{float(intraday.get('drawdown_pct', 0) or 0):.2f}%")
                if intraday.get("halted"):
                    st.error("Portfel intraday zablokował nowe wejścia po obsunięciu 10%.")
                if intra_positions:
                    st.markdown("**Otwarte pozycje intraday**")
                    st.dataframe(pd.DataFrame(intra_positions), width="stretch", hide_index=True)
                if intra_signals:
                    st.markdown("**Ostatnie prognozy kierunku (5m)**")
                    st.dataframe(pd.DataFrame(intra_signals).tail(30).iloc[::-1], width="stretch", hide_index=True)
                learning_intra = intraday.get("learning_summary") or {}
                st.markdown("**🧠 Nauka na wynikach intraday**")
                st.write(
                    f"Przeanalizowane transakcje: {learning_intra.get('reviewed_trades', 0)} • "
                    f"skuteczność: {learning_intra.get('win_rate_pct', 'n/d')}% • "
                    f"wynik netto: {learning_intra.get('net_pnl_pln', 0):+.2f} zł • "
                    f"próba: {learning_intra.get('assessment', 'DESCRIPTIVE_ONLY')}"
                )
                side_rows = [
                    {"Kierunek": side, **metrics}
                    for side, metrics in (learning_intra.get("by_side") or {}).items()
                ]
                if side_rows:
                    st.dataframe(pd.DataFrame(side_rows), width="stretch", hide_index=True)
                st.caption("Wnioski są opisowe. Parametry strategii nie zmieniają się automatycznie; najpierw wymagany jest test shadow.")
                if intra_closed:
                    st.markdown("**Ostatnie zamknięte transakcje intraday**")
                    intra_closed_frame = pd.DataFrame(intra_closed)
                    if "exit_date" in intra_closed_frame:
                        intra_closed_frame = intra_closed_frame.sort_values("exit_date", ascending=False)
                    st.dataframe(intra_closed_frame.head(30), width="stretch", hide_index=True)
                st.caption(
                    "Limity intraday: maks. 2 pozycje, 15% kapitału na pozycję, 50% ekspozycji, "
                    "ryzyko 0,5% na transakcję, stop 1,5 ATR, cel 2 ATR, maks. 24 świece (ok. 2 godz.). "
                    "Po obsunięciu 10% nowe wejścia są blokowane."
                )
            else:
                st.info("Portfel autonomiczny zostanie utworzony przez skaner po wykonaniu migracji Supabase.")
        except (requests.RequestException, ValueError, TypeError) as exc:
            st.warning("Autonomiczny portfel nie jest jeszcze dostępny. Wykonaj w Supabase plik supabase_paper_trading_migration.sql. Szczegóły: " + type(exc).__name__)
    else:
        st.info("Autonomiczny portfel wymaga trwałego połączenia Supabase i migracji supabase_paper_trading_migration.sql.")

with tab_watchlist:
    st.subheader("Watchlista – szybki podgląd")
    st.caption("Lista obserwacyjna. Dane pobierane są po wybraniu symbolu w zakładce Analiza spółki.")
    st.dataframe(pd.DataFrame({"Ticker": WATCHLIST}), width="stretch", hide_index=True)


with tab_scanner:
    st.subheader("🔎 Skaner rynku – ranking TOP 10")
    st.write("Skaner sprawdza listę spółek z GPW, USA, Europy i Japonii. Ranking bazuje na trzech jawnych kryteriach: kurs powyżej SMA20, SMA20 powyżej SMA50 oraz RSI(14) w przedziale 50–70.")
    selected_markets = st.multiselect("Rynki do przeskanowania", list(MARKET_UNIVERSE.keys()), default=list(MARKET_UNIVERSE.keys()))
    scan_tickers = [(market, ticker) for market in selected_markets for ticker in MARKET_UNIVERSE[market]]
    st.caption(f"Do sprawdzenia: {len(scan_tickers)} instrumentów. Dane Yahoo Finance mogą być opóźnione.")
    if st.button("Uruchom skanowanie rynku", type="primary", disabled=not scan_tickers):
        results = []
        progress = st.progress(0, text="Rozpoczynam skanowanie...")
        for index, (market, symbol) in enumerate(scan_tickers):
            try:
                hist = load_history(symbol, "1y")
                if hist.empty or len(hist) < 55:
                    results.append({"Rynek": market, "Ticker": symbol, "Punkty": 0, "Punkty adaptacyjne": 0, "Trafność historyczna (%)": None, "Liczba prognoz": 0, "RSI(14)": None, "Zmiana 20 sesji": None, "Ocena": "Brak wystarczających danych"})
                else:
                    label, score, explanation = assess(hist)
                    profile = learning_profile(load_forecasts(), symbol)
                    adjusted_score = max(0, min(4, score + profile["adjustment"]))
                    last = hist.iloc[-1]
                    momentum = (float(last["Close"]) / float(hist.iloc[-21]["Close"]) - 1) * 100
                    results.append({"Rynek": market, "Ticker": symbol, "Punkty": score, "Punkty adaptacyjne": adjusted_score, "Trafność historyczna (%)": round(profile["accuracy"], 1) if profile["accuracy"] is not None else None, "Liczba prognoz": profile["count"], "RSI(14)": round(float(last["RSI14"]), 1) if pd.notna(last["RSI14"]) else None, "Zmiana 20 sesji": round(momentum, 2), "Ocena": label})
            except Exception:
                results.append({"Rynek": market, "Ticker": symbol, "Punkty": 0, "Punkty adaptacyjne": 0, "Trafność historyczna (%)": None, "Liczba prognoz": 0, "RSI(14)": None, "Zmiana 20 sesji": None, "Ocena": "Błąd pobierania danych"})
            progress.progress((index + 1) / len(scan_tickers), text=f"Sprawdzam {symbol} ({index + 1}/{len(scan_tickers)})")
        progress.empty()
        ranking = pd.DataFrame(results).sort_values(["Punkty adaptacyjne", "Punkty", "Zmiana 20 sesji"], ascending=[False, False, False], na_position="last").reset_index(drop=True)
        st.session_state["market_scan_results"] = ranking
        st.session_state["market_scan_time"] = pd.Timestamp.now().strftime("%Y-%m-%d %H:%M")
    if "market_scan_results" in st.session_state:
        st.caption(f"Ostatnie skanowanie: {st.session_state.get('market_scan_time', '—')}")
        ranking = st.session_state["market_scan_results"]
        st.markdown("#### TOP 10 według punktacji")
        top10 = ranking.head(10).copy()
        top10.insert(0, "Miejsce", range(1, len(top10) + 1))
        st.dataframe(top10, width="stretch", hide_index=True)
        st.download_button(
            "Pobierz pełny ranking skanera CSV",
            data=ranking.to_csv(index=False).encode("utf-8-sig"),
            file_name=f"ranking_gieldowy_{pd.Timestamp.now().strftime('%Y%m%d_%H%M')}.csv",
            mime="text/csv"
        )
        with st.expander("Pokaż wszystkie przeskanowane instrumenty"):
            st.dataframe(ranking, width="stretch", hide_index=True)
        st.caption("Ranking porządkuje sygnały techniczne, a nie przewiduje zysków. 3/3 oznacza zgodność trzech reguł, nie rekomendację kupna.")
        st.markdown("#### Automatyczne przekazanie TOP 10 do dziennika")
        st.write("Możesz zapisać najlepsze wyniki jako prognozy wzrostowe na 10 sesji. Agent pobierze cenę referencyjną, dopisze punktację i pominie aktywne duplikaty.")
        if st.button("Zapisz TOP 10 jako prognozy 10-sesyjne", key="save_scan_forecasts", type="secondary"):
            forecasts = load_forecasts()
            today = pd.Timestamp.now().date().isoformat()
            added, skipped, errors = 0, 0, 0
            # Nie zapisuj prognoz wzrostowych dla słabych lub neutralnych układów.
            candidates = ranking[ranking["Punkty"] >= 2].head(10)
            weak_count = min(10, len(ranking)) - len(candidates)
            progress = st.progress(0, text="Tworzę prognozy na podstawie skanera...")
            for index, row in enumerate(candidates.itertuples(index=False)):
                symbol = str(getattr(row, "Ticker", ""))
                duplicate = any(
                    x.get("ticker") == symbol
                    and int(x.get("horizon", 0)) == 10
                    and x.get("status", "Oczekuje") == "Oczekuje"
                    and str(x.get("created", ""))[:10] == today
                    and x.get("source") == "Skaner TOP 10"
                    for x in forecasts
                )
                if duplicate:
                    skipped += 1
                else:
                    try:
                        price_data = load_history(symbol, "6mo")
                        if price_data.empty:
                            errors += 1
                        else:
                            entry = float(price_data.iloc[-1]["Close"])
                            score = int(getattr(row, "Punkty", 0))
                            market = str(getattr(row, "Rynek", ""))
                            forecasts.append({
                                "id": pd.Timestamp.now().strftime("%Y%m%d%H%M%S%f") + str(index),
                                "ticker": symbol,
                                "direction": "Wzrost",
                                "horizon": 10,
                                "note": f"Automatyczny sygnał skanera: {market}, {score}/3 pkt.",
                                "created": pd.Timestamp.now().isoformat(timespec="seconds"),
                                "entry_price": entry,
                                "status": "Oczekuje",
                                "source": "Skaner TOP 10",
                                "market": market,
                                "score": score
                            })
                            added += 1
                    except Exception:
                        errors += 1
                progress.progress((index + 1) / max(len(candidates), 1), text=f"Przetwarzam {symbol} ({index + 1}/{len(candidates)})")
            progress.empty()
            if added:
                save_forecasts(forecasts)
            st.success(f"Dodano: {added} • pominięto duplikaty: {skipped} • odrzucono słabe sygnały: {weak_count} • błędy danych: {errors}.")
            if len(candidates) == 0:
                st.info("W TOP 10 nie ma obecnie sygnałów z oceną co najmniej 2/3. Nie utworzono prognoz.")
            st.rerun()
    else:
        st.info("Kliknij „Uruchom skanowanie rynku”, aby utworzyć pierwszy ranking.")


with tab_backtest:
    st.subheader("🧪 Test historyczny strategii")
    st.write("Testuje sygnały techniczne bez podglądania przyszłości: sygnał po zamknięciu sesji, wejście na otwarciu następnej sesji, wyjście po wybranym horyzoncie. Transakcje na jednym instrumencie nie nakładają się.")
    bt_markets = st.multiselect("Rynki do testu", list(MARKET_UNIVERSE.keys()), default=list(MARKET_UNIVERSE.keys()), key="bt_markets")
    bt_tickers = [(market, ticker) for market in bt_markets for ticker in MARKET_UNIVERSE[market]]
    horizon = st.selectbox("Okres utrzymania pozycji", [5, 10, 20], index=1, format_func=lambda x: f"{x} sesji", key="bt_horizon")
    round_trip_cost = st.number_input("Szacowany łączny koszt wejścia i wyjścia (%)", min_value=0.0, max_value=3.0, value=0.20, step=0.05, help="Uwzględnij tu prowizje, spread i poślizg. To założenie testu, nie rzeczywista taryfa brokera.")
    st.caption(f"Instrumenty: {len(bt_tickers)} • historia: do 5 lat • wejście: następna sesja • koszt rundy: {round_trip_cost:.2f}%.")
    if st.button("Uruchom test strategii", type="primary", disabled=not bt_tickers):
        all_returns = []
        backtest_market_data = {}
        horizon_comparison_data = {}
        ml_oos_returns = []
        data_quality_issues = []
        rejected_data = 0
        progress = st.progress(0, text="Przygotowuję test...")
        for index, (market, symbol) in enumerate(bt_tickers):
            try:
                hist = load_history(symbol, "5y").copy()
                quality = validate_market_data(hist)
                if not quality["valid"]:
                    rejected_data += 1
                    data_quality_issues.append({"Ticker": symbol, "Problemy": " ".join(quality["issues"])})
                    progress.progress((index + 1) / len(bt_tickers), text=f"Odrzucam błędne dane {symbol} ({index + 1}/{len(bt_tickers)})")
                    continue
                horizon_comparison_data[symbol] = hist.copy()
                backtest_market_data[symbol] = hist[["Date", "Close"]].copy() if "Date" in hist.columns else hist.reset_index()[["Date", "Close"]].copy()
                ml_result = train_and_signal(hist, horizon=int(horizon))
                ml_trades = backtest_oos_probabilities(
                    hist, ml_result.get("oos_predictions", []), horizon=int(horizon),
                    entry_threshold=0.58, round_trip_cost_pct=float(round_trip_cost)
                )
                if not ml_trades.empty:
                    ml_trades["quality_gate_passed"] = bool(ml_result.get("quality_gate_passed", False))
                    ml_trades["Rynek"] = market
                    ml_trades["Ticker"] = symbol
                    ml_oos_returns.append(ml_trades)
                trades = backtest_long_signals(hist, horizon=int(horizon), round_trip_cost_pct=float(round_trip_cost))
                if not trades.empty:
                    trades["Rynek"] = market
                    trades["Ticker"] = symbol
                    all_returns.append(trades)
            except Exception as exc:
                rejected_data += 1
                data_quality_issues.append({
                    "Ticker": symbol,
                    "Problemy": f"Błąd pobierania lub obliczeń: {type(exc).__name__}: {str(exc)[:180]}"
                })
            progress.progress((index + 1) / len(bt_tickers), text=f"Testuję {symbol} ({index + 1}/{len(bt_tickers)})")
        progress.empty()
        st.session_state["backtest_data_quality"] = data_quality_issues
        st.session_state["backtest_rejected_data"] = rejected_data
        if all_returns or ml_oos_returns:
            bt = (pd.concat(all_returns, ignore_index=True) if all_returns else
                  pd.DataFrame(columns=["signal_date", "entry_date", "exit_date", "entry_price",
                                        "exit_price", "gross_return_pct", "net_return_pct",
                                        "Rynek", "Ticker"]))
            st.session_state["backtest_results"] = bt
            st.session_state["backtest_ml_oos_results"] = (
                pd.concat(ml_oos_returns, ignore_index=True) if ml_oos_returns else pd.DataFrame()
            )
            st.session_state["backtest_market_data"] = backtest_market_data
            st.session_state["backtest_time"] = pd.Timestamp.now().strftime("%Y-%m-%d %H:%M")
            st.session_state["backtest_horizon"] = int(horizon)
            st.session_state["backtest_cost"] = float(round_trip_cost)
            comparison = compare_backtest_horizons(horizon_comparison_data, (5, 10, 20), float(round_trip_cost))
            st.session_state["backtest_horizon_comparison"] = comparison["summary"]
        else:
            st.warning("Nie znaleziono wystarczających danych lub transakcji dla wybranych instrumentów.")
            if data_quality_issues:
                st.dataframe(pd.DataFrame(data_quality_issues), width="stretch", hide_index=True)
    if "backtest_results" in st.session_state:
        bt = st.session_state["backtest_results"]
        h = st.session_state.get("backtest_horizon", horizon)
        comparison_table = st.session_state.get("backtest_horizon_comparison", pd.DataFrame())
        st.markdown("#### Odrębny backtest modelu ML — predykcje OOS")
        ml_oos = st.session_state.get("backtest_ml_oos_results", pd.DataFrame())
        if not ml_oos.empty:
            ml_mean = float(ml_oos["net_return_pct"].mean())
            ml_win = float((ml_oos["net_return_pct"] > 0).mean() * 100)
            ml_losses = abs(float(ml_oos.loc[ml_oos["net_return_pct"] < 0, "net_return_pct"].sum()))
            ml_gains = float(ml_oos.loc[ml_oos["net_return_pct"] > 0, "net_return_pct"].sum())
            ml_pf = ml_gains / ml_losses if ml_losses > 0 else None
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Transakcje ML OOS", len(ml_oos))
            m2.metric("Średni zwrot netto", f"{ml_mean:+.2f}%")
            m3.metric("Zyskowne transakcje", f"{ml_win:.1f}%")
            m4.metric("Profit factor", f"{ml_pf:.2f}" if ml_pf is not None else "n/d")
            st.dataframe(ml_oos.round(3), width="stretch", hide_index=True)
            st.caption("Model OOS: predykcje z purged expanding-window, wejście na następnym Open, wyjście po wybranym horyzoncie. Kolumna quality_gate_passed pokazuje, czy model spełnił bramkę jakości; przy wartości False agent nie powinien używać tych sygnałów na żywo. To test diagnostyczny, oddzielny od reguły SMA/RSI.")
            ml_portfolio = simulate_portfolio_backtest(
                ml_oos, starting_cash=2000.0, max_positions=5,
                max_allocation_pct=20.0,
                market_data=st.session_state.get("backtest_market_data", {}),
                max_market_exposure_pct=40.0, max_drawdown_stop_pct=15.0,
            )
            st.markdown("##### Symulacja kapitału dla sygnałów ML OOS")
            q1, q2, q3, q4 = st.columns(4)
            q1.metric("Kapitał końcowy", f"{ml_portfolio['ending_equity']:.2f} zł")
            q2.metric("Zwrot portfela", f"{ml_portfolio['total_return_pct']:+.2f}%")
            q3.metric("Maks. obsunięcie", f"{ml_portfolio['max_drawdown_pct']:.2f}%")
            q4.metric("Wykonane / odrzucone", f"{ml_portfolio['executed']} / {ml_portfolio['rejected']}")
            st.caption("Modelowy kapitał 2 000 zł, maks. 5 pozycji po 20%, limit 40% na rynek i blokada nowych wejść po obsunięciu 15%. To symulacja historyczna, nie rachunek maklerski.")
        else:
            st.info("Brak sygnałów ML OOS spełniających próg 58% w dostępnej próbie.")
        st.markdown("#### Porównanie horyzontów: 5 / 10 / 20 sesji")
        if not comparison_table.empty:
            st.dataframe(comparison_table.round(2), width="stretch", hide_index=True)
            st.caption("Wszystkie horyzonty używają tych samych historii tickerów i kosztu transakcji. To porównanie wyników pojedynczych, niepokrywających się transakcji — nie ranking portfeli ani dowód przewagi. Różne horyzonty tworzą różną liczbę i strukturę obserwacji.")
        else:
            st.info("Brak transakcji do porównania horyzontów.")
        st.caption(f"Ostatni test: {st.session_state.get('backtest_time', '—')} • horyzont: {h} sesji • koszt rundy: {st.session_state.get('backtest_cost', round_trip_cost):.2f}%")
        rejected_quality = st.session_state.get("backtest_rejected_data", 0)
        if rejected_quality:
            st.warning(f"Pominięto {rejected_quality} instrumentów z powodu błędów jakości danych lub pobierania. Szczegóły poniżej.")
            quality_rows = st.session_state.get("backtest_data_quality", [])
            if quality_rows:
                st.dataframe(pd.DataFrame(quality_rows), width="stretch", hide_index=True)
        else:
            st.success("Kontrola danych: brak wykrytych błędów krytycznych i błędów pobierania dla analizowanych instrumentów.")
        net = pd.to_numeric(bt["net_return_pct"], errors="coerce")
        gross = pd.to_numeric(bt["gross_return_pct"], errors="coerce")
        count = len(bt)
        win_rate = (net > 0).mean() * 100
        avg_return = net.mean()
        median_return = net.median()
        positive_sum = float(net[net > 0].sum())
        negative_sum = float(-net[net < 0].sum())
        profit_factor = positive_sum / negative_sum if negative_sum > 0 else (float("inf") if positive_sum > 0 else 0.0)
        ordered = bt.sort_values("exit_date")
        trade_curve = (1 + pd.to_numeric(ordered["net_return_pct"], errors="coerce").fillna(0) / 100).cumprod()
        running_peak = trade_curve.cummax()
        max_drawdown = float(((trade_curve / running_peak) - 1).min() * 100) if len(trade_curve) else 0.0
        expectancy = float(net.mean()) if count else 0.0
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Liczba transakcji", f"{count}")
        m2.metric("Zyskowne netto", f"{win_rate:.1f}%")
        m3.metric("Średni zwrot netto", f"{avg_return:+.2f}%")
        m4.metric("Mediana netto", f"{median_return:+.2f}%")
        m5, m6, m7 = st.columns(3)
        m5.metric("Profit Factor", f"{profit_factor:.2f}" if np.isfinite(profit_factor) else "∞")
        m6.metric("Średnia na transakcję", f"{expectancy:+.2f}%")
        m7.metric("Obsunięcie indeksu transakcji", f"{max_drawdown:.2f}%")
        st.caption(f"Średni zwrot brutto: {gross.mean():+.2f}% • suma kosztów modelowych: {st.session_state.get('backtest_cost', round_trip_cost):.2f}% na transakcję.")
        st.markdown("#### Kontrola poza próbą (out-of-sample)")
        split_fraction = st.slider("Część wcześniejszej historii (%)", min_value=50, max_value=90, value=70, step=5, key="bt_split_fraction")
        split_result = chronological_backtest_split(bt, split_fraction / 100)
        if not split_result["out_of_sample"].empty:
            oos = pd.to_numeric(split_result["out_of_sample"]["net_return_pct"], errors="coerce").dropna()
            o1, o2, o3 = st.columns(3)
            o1.metric("Transakcje poza próbą", str(len(oos)))
            o2.metric("Średni zwrot netto OOS", f"{oos.mean():+.2f}%")
            o3.metric("Zyskowne transakcje OOS", f"{(oos > 0).mean() * 100:.1f}%")
            st.caption(f"Granica podziału: {split_result['cutoff'].date()}. To chronologiczny podział wyników, nie dowód przewagi; reguły strategii są stałe i nie były tu optymalizowane.")
        else:
            st.info(split_result["reason"])
        st.caption("Powyższe wskaźniki opisują pojedyncze transakcje. Poniżej znajduje się osobna symulacja portfela z jednoczesnymi pozycjami i ograniczeniem gotówki.")
        st.markdown("#### Symulacja portfela z pozycjami równoległymi")
        pc1, pc2, pc3 = st.columns(3)
        portfolio_start = pc1.number_input("Kapitał startowy (PLN)", min_value=100.0, max_value=1000000.0, value=2000.0, step=100.0, key="bt_portfolio_cash")
        portfolio_slots = pc2.number_input("Maks. jednoczesnych pozycji", min_value=1, max_value=20, value=5, step=1, key="bt_portfolio_slots")
        portfolio_allocation = pc3.number_input("Maks. alokacja na pozycję (%)", min_value=1.0, max_value=100.0, value=20.0, step=1.0, key="bt_portfolio_allocation")
        portfolio_market_cap = st.slider("Maks. ekspozycja na jeden rynek (%)", min_value=10, max_value=100, value=40, step=5, key="bt_portfolio_market_cap")
        portfolio_drawdown_stop = st.slider("Zatrzymaj nowe pozycje po obsunięciu (%)", min_value=5, max_value=40, value=15, step=1, key="bt_portfolio_drawdown_stop")
        portfolio_result = simulate_portfolio_backtest(
            bt, portfolio_start, int(portfolio_slots), portfolio_allocation,
            st.session_state.get("backtest_market_data", {}), float(portfolio_market_cap),
            float(portfolio_drawdown_stop)
        )
        p1, p2, p3, p4 = st.columns(4)
        p1.metric("Kapitał końcowy", f"{portfolio_result['ending_equity']:.2f} zł")
        p2.metric("Łączna stopa zwrotu", f"{portfolio_result['total_return_pct']:+.2f}%")
        p3.metric("Maks. obsunięcie", f"{portfolio_result['max_drawdown_pct']:.2f}%")
        p4.metric("Wykonane / pominięte", f"{portfolio_result['executed']} / {portfolio_result['rejected']}")
        if portfolio_result.get("entries_halted"):
            st.warning(f"Blokada nowych pozycji: próg obsunięcia {portfolio_drawdown_stop}% został osiągnięty {portfolio_result.get('halt_date')}. Pominięte nowe wejścia: {portfolio_result.get('stopped_entries', 0)}.")
        else:
            st.caption(f"Wyłącznik obsunięcia: {portfolio_drawdown_stop}% — próg nie został osiągnięty.")
        st.caption(("Kapitał portfela jest wyceniany codziennie po kursach zamknięcia; obsunięcie obejmuje także niezrealizowane straty. Nowe pozycje podlegają limitowi ekspozycji na pojedynczy rynek." if portfolio_result.get("mark_to_market") else "Brak kompletnych notowań dziennych dla wyceny; obsunięcie może obejmować tylko zrealizowane wyniki.") + " Symulacja nie uwzględnia przewalutowania, podatków ani rzeczywistych zleceń; wynik pozostaje przybliżeniem.")
        if not portfolio_result["trades"].empty:
            st.dataframe(portfolio_result["trades"].round(3), width="stretch", hide_index=True)

        # Osobna symulacja kapitału wyłącznie na późniejszym, niewidzianym fragmencie transakcji.
        oos_trades = split_result["out_of_sample"]
        st.markdown("#### Portfel poza próbą — test na późniejszym okresie")
        if not oos_trades.empty:
            oos_portfolio = simulate_portfolio_backtest(
                oos_trades, float(portfolio_start), int(portfolio_slots),
                float(portfolio_allocation), st.session_state.get("backtest_market_data", {}),
                float(portfolio_market_cap), float(portfolio_drawdown_stop)
            )
            q1, q2, q3, q4 = st.columns(4)
            q1.metric("Kapitał końcowy OOS", f"{oos_portfolio['ending_equity']:.2f} zł")
            q2.metric("Zwrot portfela OOS", f"{oos_portfolio['total_return_pct']:+.2f}%")
            q3.metric("Obsunięcie OOS", f"{oos_portfolio['max_drawdown_pct']:.2f}%")
            q4.metric("Wykonane / pominięte OOS", f"{oos_portfolio['executed']} / {oos_portfolio['rejected']}")
            st.caption(
                "To osobna symulacja z kapitałem startowym odtworzonym od początku okresu OOS, "
                "z tymi samymi limitami pozycji, alokacji, ekspozycji rynkowej i wyłącznikiem obsunięcia. "
                "Nie jest to wynik live ani dowód przewagi; walidacja nadal korzysta ze stałych reguł strategii."
            )
        else:
            st.info("Za mało późniejszych transakcji, aby przeprowadzić osobną symulację portfela OOS.")

        st.markdown("#### Porównanie OOS: strategia kontra indeks przy tym samym kapitale")
        oos_benchmark_rows = []
        benchmark_map_oos = {
            "GPW": ("WIG20.WA", "WIG20", "PLN"),
            "USA": ("^GSPC", "S&P 500", "USD"),
            "Europa": ("^STOXX50E", "EURO STOXX 50", "EUR"),
            "Japonia": ("^N225", "Nikkei 225", "JPY"),
        }
        for market, (benchmark_ticker, benchmark_name, currency) in benchmark_map_oos.items():
            market_oos = oos_trades[oos_trades["Rynek"] == market] if "Rynek" in oos_trades else pd.DataFrame()
            if market_oos.empty:
                continue
            start_oos = pd.to_datetime(market_oos["entry_date"], errors="coerce").min()
            end_oos = pd.to_datetime(market_oos["exit_date"], errors="coerce").max()
            try:
                market_strategy = simulate_portfolio_backtest(
                    market_oos, float(portfolio_start), int(portfolio_slots),
                    float(portfolio_allocation), st.session_state.get("backtest_market_data", {}),
                    float(portfolio_market_cap), float(portfolio_drawdown_stop)
                )
                index_history = load_history(benchmark_ticker, "5y")
                benchmark_oos = simulate_buy_hold_benchmark(
                    index_history, start_oos, end_oos, float(portfolio_start),
                    float(portfolio_allocation), float(st.session_state.get("backtest_cost", round_trip_cost))
                )
                oos_benchmark_rows.append({
                    "Rynek": market, "Benchmark": benchmark_name, "Waluta notowań": currency,
                    "Kapitał startowy (jednostki)": float(portfolio_start),
                    "Strategia — kapitał końcowy": market_strategy["ending_equity"],
                    "Strategia — zwrot (%)": market_strategy["total_return_pct"],
                    "Strategia — max DD (%)": market_strategy["max_drawdown_pct"],
                    "Indeks — kapitał końcowy": benchmark_oos["ending_equity"],
                    "Indeks — zwrot (%)": benchmark_oos["return_pct"],
                    "Indeks — max DD (%)": benchmark_oos["max_drawdown_pct"],
                    "Okres": (f"{pd.Timestamp(benchmark_oos['start_date']).date()} – {pd.Timestamp(benchmark_oos['end_date']).date()}"
                              if benchmark_oos["return_pct"] is not None else benchmark_oos["reason"]),
                })
            except Exception as exc:
                oos_benchmark_rows.append({"Rynek": market, "Benchmark": benchmark_name,
                                           "Waluta notowań": currency,
                                           "Błąd": f"{type(exc).__name__}: {str(exc)[:150]}"})
        if oos_benchmark_rows:
            st.dataframe(pd.DataFrame(oos_benchmark_rows).round(2), width="stretch", hide_index=True)
            st.caption("Każdy rynek liczony osobno w jednostkach kapitału startowego; strategia i indeks mają ten sam kapitał, okno dat, początkową alokację i modelowy koszt rundy. Pozostały kapitał benchmarku pozostaje w gotówce. Wyniki różnych rynków nie są sumowane, a waluty lokalne nie są przeliczane na PLN.")
        else:
            st.info("Brak wystarczających transakcji OOS do porównania z benchmarkiem.")

        summary = bt.groupby(["Rynek", "Ticker"])["net_return_pct"].agg(["count", "mean", "median", lambda x: (x > 0).mean() * 100]).reset_index()
        summary.columns = ["Rynek", "Ticker", "Transakcje", "Średni zwrot netto (%)", "Mediana netto (%)", "Zyskowne netto (%)"]
        summary = summary.sort_values(["Średni zwrot netto (%)", "Zyskowne netto (%)"], ascending=False)
        st.markdown("#### Wyniki według instrumentu")
        st.dataframe(summary.round(2), width="stretch", hide_index=True)
        st.markdown("#### Porównanie z indeksami rynkowymi")
        st.caption("Porównanie diagnostyczne: średni zwrot netto pojedynczej transakcji strategii zestawiamy ze skumulowanym zwrotem indeksu w tym samym oknie dat. To nie jest porównanie identycznych portfeli ani kapitału; bez przeliczenia FX, podatków i dywidend.")
        benchmark_map = {
            "GPW": ("WIG20.WA", "WIG20", "PLN"),
            "USA": ("^GSPC", "S&P 500", "USD"),
            "Europa": ("^STOXX50E", "EURO STOXX 50", "EUR"),
            "Japonia": ("^N225", "Nikkei 225", "JPY"),
        }
        benchmark_rows = []
        for market, (benchmark_ticker, benchmark_name, currency) in benchmark_map.items():
            market_trades = bt[bt["Rynek"] == market]
            if market_trades.empty:
                continue
            start_date = pd.to_datetime(market_trades["entry_date"], errors="coerce").min()
            end_date = pd.to_datetime(market_trades["exit_date"], errors="coerce").max()
            try:
                benchmark_history = load_history(benchmark_ticker, "5y")
                benchmark = benchmark_buy_hold_return(benchmark_history, start_date, end_date)
                strategy_result = equal_weight_strategy_return(market_trades)
                strategy_return = strategy_result["return_pct"]
                benchmark_rows.append({
                    "Rynek": market, "Indeks": benchmark_name,
                    "Waluta indeksu": currency,
                    "Zwrot strategii (równo ważone tickery, %)": strategy_return,
                    "Zwrot indeksu w oknie (%)": benchmark["return_pct"],
                    "Okres indeksu": (f"{pd.Timestamp(benchmark['start_date']).date()} – {pd.Timestamp(benchmark['end_date']).date()}"
                                      if benchmark["return_pct"] is not None else benchmark["reason"]),
                })
            except Exception as exc:
                benchmark_rows.append({
                    "Rynek": market, "Indeks": benchmark_name, "Waluta indeksu": currency,
                    "Zwrot strategii (równo ważone tickery, %)": equal_weight_strategy_return(market_trades)["return_pct"],
                    "Zwrot indeksu w oknie (%)": None, "Okres indeksu": f"Błąd pobrania: {type(exc).__name__}",
                })
        if benchmark_rows:
            st.dataframe(pd.DataFrame(benchmark_rows).round(2), width="stretch", hide_index=True)
        else:
            st.info("Brak transakcji dla rynków z przypisanymi benchmarkami.")
        st.markdown("#### Odporność strategii: hossa, bessa i rynek boczny")
        st.caption("Reżim jest przypisywany według benchmarku danego rynku na dzień sygnału, bez używania przyszłych notowań. Hossa: kurs powyżej SMA200 i momentum 63 sesji co najmniej +5%; bessa: poniżej SMA200 i momentum najwyżej −5%; pozostałe obserwacje to rynek boczny. Pierwsze 200 sesji może pozostać bez klasyfikacji.")
        regime_benchmarks = {
            "GPW": "WIG20.WA", "USA": "^GSPC",
            "Europa": "^STOXX50E", "Japonia": "^N225",
        }
        regime_frames = []
        for market, benchmark_ticker in regime_benchmarks.items():
            market_trades = bt[bt["Rynek"] == market].copy() if "Rynek" in bt else pd.DataFrame()
            if market_trades.empty:
                continue
            try:
                regime_history = load_history(benchmark_ticker, "5y")
                labelled = label_trades_by_market_regime(market_trades, regime_history)
                regime_frames.append(labelled)
            except Exception as exc:
                st.warning(f"Nie udało się sklasyfikować reżimów dla {market}: {type(exc).__name__}.")
        if regime_frames:
            regime_all = pd.concat(regime_frames, ignore_index=True)
            def regime_summary(frame):
                if frame.empty:
                    return pd.DataFrame()
                frame = frame[frame["Reżim rynku"] != "Brak klasyfikacji"].copy()
                if frame.empty:
                    return pd.DataFrame()
                frame["net_return_pct"] = pd.to_numeric(frame["net_return_pct"], errors="coerce")
                rows = []
                for regime, group in frame.groupby("Reżim rynku"):
                    returns = group["net_return_pct"].dropna()
                    gains = float(returns[returns > 0].sum())
                    losses = float(-returns[returns < 0].sum())
                    rows.append({
                        "Reżim": regime, "Transakcje": len(returns),
                        "Zyskowne (%)": (returns > 0).mean() * 100 if len(returns) else None,
                        "Średni zwrot netto (%)": returns.mean() if len(returns) else None,
                        "Mediana netto (%)": returns.median() if len(returns) else None,
                        "Profit Factor": gains / losses if losses > 0 else (float("inf") if gains > 0 else 0.0),
                    })
                order_regime = {"Hossa": 0, "Boczny": 1, "Bessa": 2}
                return pd.DataFrame(rows).sort_values("Reżim", key=lambda s: s.map(order_regime))
            st.markdown("**Cała historia**")
            regime_all_summary = regime_summary(regime_all)
            if not regime_all_summary.empty:
                st.dataframe(regime_all_summary.round(2), width="stretch", hide_index=True)
            else:
                st.info("Brak wystarczającej historii benchmarków do klasyfikacji reżimów.")
            oos_regime_frames = []
            for market, benchmark_ticker in regime_benchmarks.items():
                market_oos = oos_trades[oos_trades["Rynek"] == market].copy() if "Rynek" in oos_trades else pd.DataFrame()
                if market_oos.empty:
                    continue
                try:
                    regime_history = load_history(benchmark_ticker, "5y")
                    oos_regime_frames.append(label_trades_by_market_regime(market_oos, regime_history))
                except Exception:
                    continue
            if oos_regime_frames:
                st.markdown("**Późniejszy okres poza próbą (OOS)**")
                regime_oos_summary = regime_summary(pd.concat(oos_regime_frames, ignore_index=True))
                if not regime_oos_summary.empty:
                    st.dataframe(regime_oos_summary.round(2), width="stretch", hide_index=True)
                else:
                    st.info("Za mało transakcji OOS z dostępną klasyfikacją reżimu.")
            st.caption("Zestawienia łączą transakcje z różnych rynków i walut, więc służą do porównania zachowania strategii w reżimach, a nie do wyliczenia jednego portfela PLN. Małe próby transakcji mogą dawać niestabilne wyniki.")
        else:
            st.info("Brak danych benchmarków do analizy reżimów.")

        st.markdown("#### Kontrola odporności strategii")
        st.caption("Diagnostyka sprawdza wielkość próby, liczbę tickerów, koncentrację transakcji i zysków oraz zmianę średniego zwrotu między pierwszą i drugą połową chronologicznej próby. To ostrzeżenia, nie dowód przewagi statystycznej.")
        robustness = assess_backtest_robustness(bt)
        q1, q2, q3, q4 = st.columns(4)
        q1.metric("Transakcje", robustness["trade_count"], "OK" if robustness["sample_ok"] else "Za mało")
        q2.metric("Liczba tickerów", robustness["ticker_count"], "OK" if robustness["breadth_ok"] else "Za mało")
        q3.metric("Udział lidera w transakcjach",
                  f'{robustness["top_ticker_trade_share_pct"]:.1f}%' if robustness["top_ticker_trade_share_pct"] is not None else "n/d")
        q4.metric("Udział lidera w zyskach",
                  f'{robustness["top_ticker_profit_share_pct"]:.1f}%' if robustness["top_ticker_profit_share_pct"] is not None else "n/d")
        for warning in robustness["warnings"]:
            if warning.startswith("Nie wykryto"):
                st.success(warning)
            else:
                st.warning(warning)
        r5, r6, r7 = st.columns(3)
        r5.metric("Mediana transakcji", f'{robustness["return_median_pct"]:+.2f}%' if robustness["return_median_pct"] is not None else "n/d")
        r6.metric("Rozrzut wyników (IQR)", f'{robustness["return_q25_pct"]:+.2f}% do {robustness["return_q75_pct"]:+.2f}%' if robustness["return_q25_pct"] is not None else "n/d")
        r7.metric("Tickery ze średnią na plusie", f'{robustness["positive_ticker_count"]}/{robustness["ticker_count"]}' if robustness["ticker_count"] else "n/d")
        if robustness["mean_change_pp"] is not None:
            st.write(
                f'Średni zwrot: pierwsza połowa **{robustness["first_half_mean_pct"]:+.2f}%**, '
                f'druga połowa **{robustness["second_half_mean_pct"]:+.2f}%** '
                f'({robustness["mean_change_pp"]:+.2f} p.p.).'
            )
        if not robustness["by_ticker"].empty:
            st.markdown("**Wyniki według instrumentu**")
            st.dataframe(robustness["by_ticker"].round(2), width="stretch", hide_index=True)

        oos_robustness = assess_backtest_robustness(oos_trades)
        st.markdown("**Kontrola późniejszego okresu OOS**")
        o1, o2, o3 = st.columns(3)
        o1.metric("Transakcje OOS", oos_robustness["trade_count"],
                  "OK" if oos_robustness["sample_ok"] else "Za mało")
        o2.metric("Tickery OOS", oos_robustness["ticker_count"],
                  "OK" if oos_robustness["breadth_ok"] else "Za mało")
        o3.metric("Koncentracja OOS",
                  f'{oos_robustness["top_ticker_trade_share_pct"]:.1f}%' if oos_robustness["top_ticker_trade_share_pct"] is not None else "n/d")
        for warning in oos_robustness["warnings"]:
            st.warning("OOS: " + warning)

        st.markdown("#### Dziennik transakcji testowych")
        st.dataframe(bt[["Rynek", "Ticker", "signal_date", "entry_date", "exit_date", "entry_price", "exit_price", "gross_return_pct", "net_return_pct"]].round(3), width="stretch", hide_index=True)
        st.download_button("Pobierz wyniki testu CSV", data=bt.to_csv(index=False).encode("utf-8-sig"), file_name="giełdowy_analityk_test_strategii.csv", mime="text/csv")
        st.caption("Ograniczenia: test jest long-only, nie modeluje dywidend, podatków, przewalutowania ani częściowych realizacji. Wynik zależy od przyjętego kosztu transakcyjnego; wyniki historyczne nie gwarantują przyszłych rezultatów.")
    else:
        st.info("Uruchom test, aby sprawdzić historyczne zachowanie strategii.")

with tab_forecasts:
    st.subheader("🧠 Dziennik prognoz agenta")
    st.write("Tutaj zapisujemy prognozy z ceną wejścia i horyzontem. Po upływie wybranego czasu możesz sprawdzić wynik na podstawie dostępnych notowań.")
    forecasts = load_forecasts()
    with st.form("new_forecast_form"):
        fc_ticker = st.text_input("Ticker do obserwacji", value="PKN.WA").strip().upper()
        fc_direction = st.selectbox("Prognozowany kierunek", ["Wzrost", "Spadek"])
        fc_horizon = st.selectbox("Horyzont", [5, 10, 20], index=1, format_func=lambda x: f"{x} sesji")
        fc_note = st.text_input("Uzasadnienie / sygnał", value="Sygnał techniczny – do weryfikacji")
        fc_submit = st.form_submit_button("Zapisz prognozę")
    if fc_submit:
        price_data = load_history(fc_ticker, "6mo")
        if price_data.empty:
            st.error("Nie udało się pobrać ceny. Sprawdź ticker.")
        else:
            entry = float(price_data.iloc[-1]["Close"])
            forecasts.append({"id": pd.Timestamp.now().strftime("%Y%m%d%H%M%S%f"), "ticker": fc_ticker, "direction": fc_direction, "horizon": int(fc_horizon), "note": fc_note, "created": pd.Timestamp.now().isoformat(timespec="seconds"), "entry_price": entry, "status": "Oczekuje"})
            save_forecasts(forecasts)
            st.success(f"Zapisano prognozę {fc_ticker} po cenie {entry:.2f}.")
            st.rerun()
    if forecasts:
        st.markdown("#### Zapisane prognozy")
        rows = []
        for item in forecasts:
            rows.append({"Data": item.get("created", ""), "Ticker": item.get("ticker", ""), "Rynek": item.get("market", "Ręczna / nieoznaczona"), "Źródło": item.get("source", "Ręczna"), "Punkty": item.get("score", None), "Kierunek": item.get("direction", ""), "Horyzont": item.get("horizon", ""), "Cena startowa": item.get("entry_price", None), "Status": item.get("status", "Oczekuje"), "Wynik (%)": item.get("result_pct", None), "Uzasadnienie": item.get("note", "")})
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
        breakout_rows = []
        for item in forecasts:
            breakout = item.get("breakout") or {}
            if breakout.get("breakout_status") not in ("WYBICIE POTWIERDZONE", "PRZED WYBICIEM – OBSERWUJ"):
                continue
            breakout_rows.append({
                "Ranking": breakout.get("breakout_rank_score", 0),
                "Klasa": breakout.get("breakout_rank_label", ""),
                "Ticker": item.get("ticker", ""),
                "Rynek": item.get("market", ""),
                "Setup": breakout.get("breakout_status", ""),
                "Kontekst": breakout.get("breakout_context", ""),
                "Trend": breakout.get("trend_state", ""),
                "Siła trendu": breakout.get("trend_strength", 0),
                "Momentum 20 sesji (%)": breakout.get("momentum_20_pct"),
                "RSI": breakout.get("rsi14"),
                "Rozciągnięty kurs": bool(breakout.get("overextended", False)),
                "Fałszywe wybicie": bool(breakout.get("failed_breakout", False)),
                "Retest utrzymany": bool(breakout.get("retest_holding", False)),
                "Akumulacja": bool(breakout.get("volume_accumulation", False)),
                "Opór": breakout.get("resistance"),
                "Odległość od oporu (%)": breakout.get("distance_to_resistance_pct"),
                "Wolumen / średnia": breakout.get("volume_ratio"),
                "Prawdopodobieństwo ML (%)": round(float(item.get("latest_probability_up", item.get("probability_up", 0))) * 100, 1),
                "Wejście ref.": breakout.get("entry_reference"),
                "Stop ref.": breakout.get("stop_reference"),
                "Cel ref.": breakout.get("target_reference"),
                "R/R": breakout.get("reward_risk_ratio"),
                "Odległość stop (%)": breakout.get("stop_distance_pct"),
                "Filtr R/R": breakout.get("risk_reward_label", ""),
                "Płynność": breakout.get("liquidity_label", ""),
                "Mediana obrotu": breakout.get("median_turnover"),
                "Dni bez wolumenu (%)": breakout.get("zero_volume_days_pct"),
                "Zakres High-Low (%)": breakout.get("median_intraday_range_pct"),
                "Ostatni skan": item.get("last_scanned", item.get("created", "")),
            })
        if breakout_rows:
            st.markdown("#### Ranking wykrytych wybić")
            st.caption("Ranking 0-100 uwzględnia siłę setupu, wolumen, bliskość oporu, ocenę ML, trend, R/R i płynność. Obrót podawany jest w walucie notowania. Zakres High-Low jest tylko przybliżeniem zmienności, nie rzeczywistym spreadem. To filtr obserwacyjny, nie rekomendacja kupna.")
            breakout_df = pd.DataFrame(breakout_rows).sort_values("Ranking", ascending=False)
            st.dataframe(breakout_df, width="stretch", hide_index=True)
            st.download_button("Pobierz ranking wybić CSV", data=breakout_df.to_csv(index=False).encode("utf-8-sig"),
                               file_name="ranking_wybic.csv", mime="text/csv")
        else:
            st.info("Agent nie zapisał obecnie żadnego setupu przed wybiciem ani potwierdzonego wybicia.")
        if st.button("Sprawdź dojrzałe prognozy"):
            changed = 0
            evaluated_tickers = set()
            for item in forecasts:
                if not isinstance(item, dict) or item.get("status") != "Oczekuje":
                    continue
                try:
                    ticker_value = str(item.get("ticker", "")).strip().upper()
                    if not ticker_value:
                        continue
                    hist = load_history(ticker_value, "1y")
                    if hist.empty:
                        continue
                    if item.get("source") == "ML Agent":
                        if ticker_value not in evaluated_tickers:
                            changed += int(evaluate_matured(forecasts, ticker_value, hist))
                            evaluated_tickers.add(ticker_value)
                        continue
                    # Legacy/manual forecasts retain their explicitly entered reference price.
                    start = pd.to_datetime(item["created"], utc=True).tz_convert(None)
                    hist_dates = pd.to_datetime(hist["Date"], errors="coerce", utc=True).dt.tz_convert(None)
                    eligible = hist.loc[hist_dates.dt.normalize() > start.normalize()].copy()
                    horizon = int(item["horizon"])
                    if horizon < 1 or len(eligible) < horizon:
                        continue
                    entry = float(item["entry_price"])
                    exit_price = float(eligible.iloc[horizon - 1]["Close"])
                    if not np.isfinite(entry) or entry <= 0 or not np.isfinite(exit_price) or exit_price <= 0:
                        continue
                    pct = (exit_price / entry - 1) * 100
                    direction = item.get("direction")
                    correct = ((pct > 0 and direction == "Wzrost")
                               or (pct < 0 and direction == "Spadek"))
                    item["status"] = "Trafna" if correct else "Nietrafna"
                    item["result_pct"] = round(pct, 2)
                    item["exit_price"] = exit_price
                    item["evaluated"] = pd.Timestamp.now().isoformat(timespec="seconds")
                    changed += 1
                except (KeyError, TypeError, ValueError, OverflowError):
                    continue
            save_forecasts(forecasts)
            st.success(f"Sprawdzono {changed} prognoz. Pozostałe nie mają jeszcze pełnej liczby sesji.")
            st.rerun()
        done = [x for x in forecasts if x.get("status") in ["Trafna", "Nietrafna"]]
        if done:
            accuracy = sum(1 for x in done if x["status"] == "Trafna") / len(done) * 100
            returns = [float(x.get("result_pct", 0) or 0) for x in done]
            gains = sum(x for x in returns if x > 0)
            losses = abs(sum(x for x in returns if x < 0))
            profit_factor = gains / losses if losses > 0 else None
            a, b, d, e = st.columns(4)
            a.metric("Ocenione prognozy", len(done))
            b.metric("Trafność kierunku", f"{accuracy:.1f}%")
            d.metric("Średni zwrot kursu", f"{sum(returns)/len(returns):+.2f}%")
            e.metric("Profit factor", f"{profit_factor:.2f}" if profit_factor is not None else "n/d")
            st.caption("Profit factor = suma dodatnich zmian kursu / bezwzględna suma ujemnych zmian. To statystyka obserwacji, nie wynik portfela po kosztach.")
            lower_bound = wilson_lower_bound(sum(x.get("status") == "Trafna" for x in done), len(done))
            st.metric("Dolna granica 95% przedziału trafności", f"{lower_bound:.1f}%" if lower_bound is not None else "n/d")
            if len(done) < 20:
                st.warning(f"Mała próba: {len(done)} ocenionych prognoz. Traktuj trafność jako wstępną obserwację, nie potwierdzoną przewagę.")
            else:
                st.caption("Przedział Wilsona pokazuje niepewność oszacowania trafności; nawet duża próba nie gwarantuje powtarzalności wyników.")
            st.caption("Uwaga statystyczna: prognozy tych samych spółek i zbliżonych dat mogą być ze sobą skorelowane. Przedział Wilsona traktuj orientacyjnie, a nie jako formalny dowód przewagi.")
            done_df = pd.DataFrame(done)
            st.markdown("#### Skuteczność według rynku, instrumentu i horyzontu")
            for dimension, title in [("market", "Rynek"), ("ticker", "Ticker"), ("horizon", "Horyzont sesji"), ("source", "Źródło prognozy")]:
                if dimension not in done_df.columns:
                    continue
                grouped = done_df.groupby(dimension).agg(
                    Prognozy=("status", "size"),
                    Trafność=("status", lambda values: (values == "Trafna").mean() * 100),
                    Średni_zwrot=("result_pct", "mean")
                ).reset_index()
                grouped = grouped.rename(columns={dimension: title, "Średni_zwrot": "Średni zwrot (%)"})
                grouped["Dolna granica 95% (%)"] = grouped.apply(
                    lambda row: wilson_lower_bound(
                        int((done_df.loc[done_df[dimension] == row[title], "status"] == "Trafna").sum()),
                        int(row["Prognozy"]),
                    ), axis=1
                ).round(1)
                grouped["Ocena próby"] = grouped["Prognozy"].map(
                    lambda count: "Mała próba" if count < 20 else "Wstępna"
                )
                grouped["Trafność"] = grouped["Trafność"].round(1)
                grouped["Średni zwrot (%)"] = grouped["Średni zwrot (%)"].round(2)
                st.markdown(f"**{title}**")
                st.dataframe(grouped.sort_values("Trafność", ascending=False), width="stretch", hide_index=True)
        st.download_button("Pobierz dziennik prognoz CSV", data=pd.DataFrame(rows).to_csv(index=False).encode("utf-8-sig"), file_name="dziennik_prognoz.csv", mime="text/csv")
        st.download_button("Pobierz kopię dziennika JSON", data=json.dumps(forecasts, ensure_ascii=False, indent=2), file_name="dziennik_prognoz_backup.json", mime="application/json")
    else:
        st.info("Nie ma jeszcze prognoz. Zapisz pierwszą, aby rozpocząć mierzenie trafności.")
    if not REMOTE_STORAGE:
        st.warning("Podłącz Supabase, aby dziennik prognoz i portfel przetrwały restarty aplikacji. Kopie JSON nadal warto pobierać okresowo.")


with tab_fundamentals:
    st.subheader("📚 Fundamenty spółki i kontrola ryzyka")
    fticker = st.text_input("Ticker do analizy fundamentalnej", value="AAPL", key="fund_ticker").strip().upper()
    if st.button("Pobierz fundamenty i ryzyko", key="load_fundamentals"):
        st.session_state["fundamental_result"] = load_fundamentals(fticker)
        st.session_state["fundamental_ticker"] = fticker
        st.session_state["risk_history"] = load_history(fticker, "2y")
    if st.session_state.get("fundamental_ticker") == fticker:
        facts = st.session_state.get("fundamental_result", {})
        if facts:
            st.dataframe(pd.DataFrame([{"Wskaźnik": k, "Wartość": (f"{v*100:.1f}%" if k in ("Marża netto", "ROE", "Wzrost przychodów", "Wzrost zysku", "Dywidenda") and isinstance(v, (int,float)) and abs(v) < 2 else (f"{v:,.2f}" if isinstance(v,(int,float)) else str(v)))} for k,v in facts.items()]), width="stretch", hide_index=True)
        else:
            st.warning("Dostawca nie zwrócił danych fundamentalnych dla tego instrumentu.")
        hist = st.session_state.get("risk_history", pd.DataFrame())
        if not hist.empty:
            entry = float(hist.iloc[-1]["Close"])
            risk = risk_snapshot(hist, entry)
            if risk:
                st.markdown("#### Model ryzyka na bazie ATR(14)")
                a,b,d,e = st.columns(4)
                a.metric("Cena odniesienia", f"{entry:.2f}")
                b.metric("Poziom ochronny (2×ATR)", f"{risk['Stop']:.2f}", f"-{risk['Ryzyko %']:.1f}%")
                d.metric("Cel orientacyjny (3×ATR)", f"{risk['Cel']:.2f}", f"+{risk['Potencjał %']:.1f}%")
                e.metric("Jednostki przy ryzyku 1% kapitału", f"{risk['Wielkość pozycji']:.3f}")
                st.caption("Model poglądowy: wielkość pozycji zakłada ryzyko 1% z 2 000 zł i przeliczenie w walucie notowania jest pominięte. ATR nie gwarantuje wykonania stop-loss.")
    auto_state = APP_STATE.get("notification_state", {}) if isinstance(APP_STATE, dict) else {}
    intelligence_state = auto_state.get("market_intelligence", {}) if isinstance(auto_state, dict) else {}
    intelligence_symbols = intelligence_state.get("symbols", {}) if isinstance(intelligence_state, dict) else {}
    automatic = intelligence_symbols.get(fticker, {}) if isinstance(intelligence_symbols, dict) else {}
    st.markdown("#### Automatyczny monitoring fundamentów i wiadomości")
    if automatic:
        status = automatic.get("status", "BRAK DANYCH")
        last_attempt = automatic.get("last_attempt_at", "brak")
        st.caption(f"Źródło: Yahoo Finance • Status: {status} • Ostatnia próba: {last_attempt}")
        auto_facts = automatic.get("fundamentals", {})
        if auto_facts:
            st.dataframe(
                pd.DataFrame([{"Wskaźnik": key, "Wartość": value} for key, value in auto_facts.items()]),
                width="stretch", hide_index=True,
            )
        else:
            st.warning("Dostawca nie zwrócił aktualnych danych fundamentalnych. Poprzednie poprawne dane są zachowywane, jeśli istnieją.")
        headlines = automatic.get("news", [])
        if headlines:
            st.markdown("**Najnowsze nagłówki**")
            for item in headlines[:5]:
                if not isinstance(item, dict):
                    continue
                st.write(item.get("title", "Bez tytułu"))
                meta = " • ".join(str(x) for x in (item.get("publisher"), item.get("published_at")) if x)
                if meta:
                    st.caption(meta)
                url = item.get("url")
                if isinstance(url, str) and url.startswith(("https://", "http://")):
                    st.link_button("Otwórz źródło", url)
        else:
            st.info("Brak dostępnych nagłówków dla tego instrumentu.")
        errors = automatic.get("errors", {})
        if errors:
            st.caption("Problemy źródła: " + ", ".join(f"{key}: {value}" for key, value in errors.items()))
    else:
        st.info("Automatyczny monitoring zbiera dane rotacyjnie. Pełne odświeżenie watchlisty może wymagać kilku kolejnych uruchomień skanera.")
    st.caption("Automatyczne fundamenty i wiadomości są materiałem informacyjnym. Nie zmieniają samodzielnie sygnałów kupna/sprzedaży ani kwalifikacji do portfela testowego.")
    st.info("Wskaźniki fundamentalne zależą od dostępności danych Yahoo Finance; porównuj spółki z tego samego sektora i rynku.")

with tab_report:
    st.subheader("🗞️ Raport Giełdowego Analityka PRO")
    now = pd.Timestamp.now().strftime("%Y-%m-%d %H:%M")
    st.caption(f"Raport generowany na żądanie • {now}")
    forecasts_now = load_forecasts()
    completed = [x for x in forecasts_now if x.get("status") in ("Trafna", "Nietrafna")]
    pending = [x for x in forecasts_now if x.get("status") == "Oczekuje"]
    st.write(f"Prognozy ocenione: **{len(completed)}** • oczekujące: **{len(pending)}**")
    deterioration = assess_strategy_deterioration(forecasts_now)
    st.markdown("#### Wczesne ostrzeganie o pogorszeniu strategii")
    if not deterioration.empty:
        st.dataframe(deterioration.round(3), width="stretch", hide_index=True)
        st.caption("Porównanie 10 najnowszych rozliczonych prognoz ML z poprzednimi 20 na każdym rynku. Alarm wymaga jednocześnie wzrostu Brier o co najmniej 0,05 i spadku trafności o co najmniej 10 p.p. To diagnostyka, nie automatyczna zmiana sygnałów; mała próba nie wywołuje alarmu.")
    else:
        st.info("Brak wystarczających danych do oceny pogorszenia strategii.")
    market_performance = summarize_forecast_performance(forecasts_now, min_samples=10)
    st.markdown("#### Skuteczność według rynku")
    if not market_performance.empty:
        st.dataframe(market_performance.round(3), width="stretch", hide_index=True)
        st.caption("Brier bliżej 0 oznacza lepszą kalibrację prawdopodobieństw. „Wstępnie użyteczna” oznacza co najmniej 10 zamkniętych prognoz, a nie potwierdzoną przewagę. Wyniki dotyczą zapisanych prognoz ML i nie są porównaniem po uwzględnieniu kosztów transakcyjnych.")
    else:
        st.info("Brak poprawnych, zamkniętych prognoz ML do porównania rynków.")
    if completed:
        accuracy = sum(x.get("status") == "Trafna" for x in completed)/len(completed)*100
        st.metric("Historyczna trafność kierunku", f"{accuracy:.1f}%")
        by_ticker = pd.DataFrame(completed).groupby("ticker").agg(
            Prognozy=("status","size"),
            Trafność=("status",lambda s:(s=="Trafna").mean()*100),
            Średni_zwrot=("result_pct","mean")
        ).reset_index().sort_values("Trafność",ascending=False)
        st.dataframe(by_ticker.round(2), width="stretch", hide_index=True)
    else:
        st.info("Brak ocenionych prognoz. Raport skuteczności pojawi się po zamknięciu pierwszych obserwacji.")
    if "market_scan_results" in st.session_state:
        st.markdown("#### Ostatni ranking skanera")
        st.dataframe(st.session_state["market_scan_results"].head(10), width="stretch", hide_index=True)
    else:
        st.info("Uruchom skaner rynku, aby dołączyć ranking okazji do raportu.")
    report_text = [
        "# Raport Giełdowego Analityka PRO",
        f"Data: {now}",
        f"Prognozy ocenione: {len(completed)}; oczekujące: {len(pending)}",
        (f"Trafność kierunku: {accuracy:.1f}%" if completed else "Brak ocenionych prognoz."),
        "Raport informacyjny; nie stanowi rekomendacji inwestycyjnej."
    ]
    if "market_scan_results" in st.session_state:
        report_text += ["", "## Ranking skanera", st.session_state["market_scan_results"].head(10).to_csv(index=False)]
    st.download_button("Pobierz raport dzienny Markdown", data="\\n".join(report_text), file_name=f"raport_gieldowy_{pd.Timestamp.now().strftime('%Y%m%d')}.md", mime="text/markdown")


with tab_ml:
    st.subheader("🤖 Model uczący się na historii notowań")
    st.write("Model Random Forest jest trenowany ponownie na historycznych danych każdego instrumentu. Agent zapisuje własne prognozy, rozlicza je od otwarcia następnej sesji po pełnych 10 sesjach i kalibruje prawdopodobieństwa na własnych zamkniętych prognozach, gdy zbierze wystarczająco dużo danych. Jakość sprawdzana jest w trzech chronologicznych foldach expanding-window; pomiędzy treningiem i walidacją pomijamy liczbę sesji równą horyzontowi prognozy, aby etykiety nie przeciekały do walidacji. Na końcu model jest trenowany na całej dostępnej historii.")
    st.warning("Sygnały są eksperymentalne. Prawdopodobieństwo nie jest gwarancją, a test historyczny może nie odzwierciedlać przyszłości. Najpierw używaj portfela symulowanego.")
    ml_markets = st.multiselect("Rynki modelu ML", list(MARKET_UNIVERSE.keys()), default=list(MARKET_UNIVERSE.keys()), key="ml_markets")
    ml_tickers = [(market, symbol) for market in ml_markets for symbol in MARKET_UNIVERSE[market]]
    st.caption(f"Instrumenty do analizy: {len(ml_tickers)} • cel modelu: zwrot powyżej {TARGET_RETURN_THRESHOLD * 100:.1f}% po 10 sesjach • próg KUP: 58%")

    # Widoczny postęp samouczenia i gotowość kalibracji.
    learning_log = [x for x in load_forecasts() if x.get("source") == "ML Agent"]
    learning_done = [x for x in learning_log if x.get("status") in ("Trafna", "Nietrafna") and x.get("ml_target") in (0, 1) and x.get("raw_probability") is not None]
    learning_pending = [x for x in learning_log if x.get("status") == "Oczekuje"]
    learning_up = sum(x.get("ml_target") == 1 for x in learning_done)
    learning_down = sum(x.get("ml_target") == 0 for x in learning_done)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Prognozy ML zapisane", len(learning_log))
    m2.metric("Rozliczone", len(learning_done))
    m3.metric("Oczekujące", len(learning_pending))
    m4.metric("Próbki do kalibracji", f"{len(learning_done)}/40")
    st.progress(min(len(learning_done) / 40, 1.0), text=f"Postęp do minimalnej liczby próbek: {len(learning_done)}/40")
    if len(learning_done) >= 40 and min(learning_up, learning_down) >= 10:
        st.success(f"Zebrano próbki obu klas: wzrostowe {learning_up}, spadkowe {learning_down}. Kalibracja może zostać przetestowana przy kolejnym skanie.")
    elif len(learning_done) >= 40:
        st.info(f"Jest 40 zamkniętych prognoz, ale potrzeba przykładów obu klas (wzrostowe: {learning_up}/10, spadkowe: {learning_down}/10).")
    else:
        st.info(f"Kalibracja jeszcze nieaktywna. Brakuje {40 - len(learning_done)} zamkniętych prognoz ML; wyniki dopisują się po 10 sesjach i kolejnym skanie.")

    if st.button("Trenuj modele i skanuj sygnały", type="primary", disabled=not ml_tickers):
        ml_rows = []
        forecasts = load_forecasts()
        forecasts_changed = False
        progress = st.progress(0, text="Trenuję modele i oceniam wcześniejsze prognozy...")
        for idx, (market, symbol) in enumerate(ml_tickers):
            try:
                hist = load_history(symbol, "5y")
                if hist.empty:
                    raise ValueError("Brak historii notowań")

                # Shared scoring convention: enter at the next session Open.
                if evaluate_matured(forecasts, symbol, hist):
                    forecasts_changed = True

                result = train_and_signal(hist, horizon=10)
                raw_probability = result["probability_up"]
                calibration = calibrate_probability(raw_probability, forecasts) if raw_probability is not None else {
                    "probability": None, "applied": False, "samples": 0, "reason": "Brak prognozy modelu."
                }
                probability = calibration["probability"]
                signal = result["signal"]
                if probability is not None:
                    if not result.get("quality_gate_passed", False):
                        signal = "OMIŃ / NISKA JAKOŚĆ"
                    elif probability >= 0.58:
                        signal = "KUP"
                    elif probability <= 0.38:
                        signal = "SPRZEDAJ / UNIKAJ"
                    else:
                        signal = "TRZYMAJ / CZEKAJ"

                    # Każda predykcja modelu trafia do trwałego dziennika; bez duplikatów dziennych.
                    latest_session = pd.Timestamp(hist.iloc[-1]["Date"]).date()
                    duplicate = has_forecast_for_session(
                        forecasts, symbol, latest_session, 10
                    )
                    if not duplicate:
                        forecasts.append({
                            "id": pd.Timestamp.now().strftime("%Y%m%d%H%M%S%f") + symbol,
                            "ticker": symbol, "market": market, "source": "ML Agent",
                            "direction": "Wzrost >0,5%" if probability >= 0.5 else "Nie osiągnie +0,5%",
                            "horizon": 10, "created": pd.Timestamp.now().isoformat(timespec="seconds"),
                            "entry_mode": "next_session_open",
                            "signal_date": pd.Timestamp(hist.iloc[-1]["Date"]).isoformat(),
                            "entry_reference_price": float(hist.iloc[-1]["Close"]),
                            "entry_price": None, "entry_date": None, "exit_date": None,
                            "raw_probability": float(raw_probability),
                            "probability_up": float(probability),
                            "ml_target": None, "signal": signal, "status": "Oczekuje",
                            "note": "Automatyczna prognoza ML; cel: zwrot >0,5% po 10 sesjach."
                        })
                        forecasts_changed = True

                ml_rows.append({
                    "Rynek": market, "Ticker": symbol, "Sygnał": signal,
                    "Prawdopodobieństwo wzrostu (%)": round(probability * 100, 1) if probability is not None else None,
                    "Surowe prawdopodobieństwo (%)": round(raw_probability * 100, 1) if raw_probability is not None else None,
                    "Kalibracja aktywna": "Tak" if calibration.get("applied") else "Nie",
                    "Próbki uczenia": calibration.get("samples", 0),
                    "Brier score": round(result["validation_brier"], 3) if result["validation_brier"] is not None else None,
                    "Poziom jakości": result.get("quality_tier", "C_ODRZUCENIE"),
                    "RF balanced accuracy (%)": round(result["model_comparison"]["production_balanced_accuracy"] * 100, 1) if result.get("model_comparison", {}).get("production_balanced_accuracy") is not None else None,
                    "LogReg balanced accuracy (%)": round(result["model_comparison"]["challenger_balanced_accuracy"] * 100, 1) if result.get("model_comparison", {}).get("challenger_balanced_accuracy") is not None else None,
                    "RF Brier": round(result["model_comparison"]["production_brier"], 3) if result.get("model_comparison", {}).get("production_brier") is not None else None,
                    "LogReg Brier": round(result["model_comparison"]["challenger_brier"], 3) if result.get("model_comparison", {}).get("challenger_brier") is not None else None,
                    "Porównanie modeli": result.get("model_comparison", {}).get("status", "n/d"),
                    "RF D3/L5 BA (%)": round(result["hyperparameter_shadow"]["candidates"]["depth3_leaf5"]["balanced_accuracy_mean"] * 100, 1) if result.get("hyperparameter_shadow", {}).get("candidates", {}).get("depth3_leaf5", {}).get("balanced_accuracy_mean") is not None else None,
                    "RF D5/L12 BA (%)": round(result["hyperparameter_shadow"]["candidates"]["depth5_leaf12"]["balanced_accuracy_mean"] * 100, 1) if result.get("hyperparameter_shadow", {}).get("candidates", {}).get("depth5_leaf12", {}).get("balanced_accuracy_mean") is not None else None,
                    "RF D7/L8 BA (%)": round(result["hyperparameter_shadow"]["candidates"]["depth7_leaf8"]["balanced_accuracy_mean"] * 100, 1) if result.get("hyperparameter_shadow", {}).get("candidates", {}).get("depth7_leaf8", {}).get("balanced_accuracy_mean") is not None else None,
                    "Bramka jakości": "ZALICZONA" if result.get("quality_gate_passed") else "ODRZUCONA",
                    "Balanced accuracy (%)": round(result["validation_balanced_accuracy"] * 100, 1) if result["validation_balanced_accuracy"] is not None else None,
                    "Baseline balanced accuracy (%)": round(result["baseline_balanced_accuracy"] * 100, 1) if result["baseline_balanced_accuracy"] is not None else None,
                    "Przewaga nad baseline (p.p.)": round((result["validation_balanced_accuracy"] - result["baseline_balanced_accuracy"]) * 100, 1) if result["validation_balanced_accuracy"] is not None and result["baseline_balanced_accuracy"] is not None else None,
                    "Baseline Brier": round(result["baseline_brier"], 3) if result["baseline_brier"] is not None else None,
                    "Foldy walidacji": result["validation_folds"],
                    "Próba treningowa": result["training_rows"], "Próba testowa": result["validation_rows"],
                    "Uzasadnienie": result["reason"] + " " + calibration.get("reason", ""),
                })
            except Exception as exc:
                ml_rows.append({"Rynek": market, "Ticker": symbol, "Sygnał": "BRAK DANYCH", "Uzasadnienie": f"Błąd analizy: {type(exc).__name__}"})
            progress.progress((idx + 1) / len(ml_tickers), text=f"Analizuję {symbol} ({idx + 1}/{len(ml_tickers)})")
        progress.empty()
        if forecasts_changed:
            save_forecasts(forecasts)
        ml_result = pd.DataFrame(ml_rows)
        # Ranking łączy siłę sygnału z jakością walidacji poza próbą.
        ml_result["Jakość modelu (0-100)"] = (
            100 * (
                0.60 * pd.to_numeric(ml_result["Balanced accuracy (%)"], errors="coerce").div(100)
                + 0.40 * (1 - pd.to_numeric(ml_result["Brier score"], errors="coerce"))
            )
        ).round(1)
        signal_order = {
            "KUP": 0, "TRZYMAJ / CZEKAJ": 1,
            "SPRZEDAJ / UNIKAJ": 2, "OMIŃ / NISKA JAKOŚĆ": 3,
            "BRAK DANYCH": 4,
        }
        ml_result["_sort"] = ml_result["Sygnał"].map(signal_order).fillna(5)
        ml_result = ml_result.sort_values(
            ["_sort", "Jakość modelu (0-100)", "Prawdopodobieństwo wzrostu (%)"],
            ascending=[True, False, False], na_position="last"
        ).drop(columns="_sort")
        ml_result.insert(0, "Ranking", range(1, len(ml_result) + 1))
        st.session_state["ml_signal_results"] = ml_result
        st.session_state["ml_signal_time"] = pd.Timestamp.now().strftime("%Y-%m-%d %H:%M")
    if "ml_signal_results" in st.session_state:
        ml_result = st.session_state["ml_signal_results"]
        st.caption(f"Ostatni trening i skan: {st.session_state.get('ml_signal_time', '—')}")
        st.dataframe(ml_result, width="stretch", hide_index=True)
        st.download_button("Pobierz sygnały ML CSV", data=ml_result.to_csv(index=False).encode("utf-8-sig"), file_name="sygnaly_ml_gieldowy_analityk.csv", mime="text/csv")
        st.markdown("#### Ranking okazji")
        st.caption("Najpierw prezentowane są sygnały KUP, następnie TRZYMAJ, SPRZEDAJ, OMIŃ i BRAK DANYCH. Kolumna „Przewaga nad baseline” porównuje balanced accuracy modelu z prostym przewidywaniem klasy większościowej na tych samych foldach; wynik ujemny oznacza, że model przegrał z baseline. Bramka jakości wymaga też, by Brier score modelu był lepszy niż baseline oparty na częstości klasy w treningu. W obrębie grupy ranking nadal ma charakter diagnostyczny, nie prognozy zysku.")
        st.markdown("#### Jak czytać sygnały")
        st.write("- **KUP**: prawdopodobieństwo dodatniego ruchu przekracza 58%.")
        st.write("- **TRZYMAJ / CZEKAJ**: model nie wykrywa wystarczającej przewagi.")
        st.write("- **SPRZEDAJ / UNIKAJ**: prawdopodobieństwo dodatniego ruchu wynosi 38% lub mniej.")
        st.write("- **OMIŃ / NISKA JAKOŚĆ**: walidacja poza próbą nie spełnia minimalnych progów jakości.")
        st.write("- **BRAK DANYCH**: za mało historii albo model nie może się wiarygodnie wytrenować.")
        st.caption("Agent prowadzi dziennik własnych prognoz. Po wejściu na otwarciu następnej sesji i upływie 10 sesji automatycznie ocenia wynik; po zebraniu co najmniej 40 zamkniętych prognoz (min. 10 wzrostowych i 10 spadkowych) próbuje kalibracji Platta. Kalibrację wdraża tylko wtedy, gdy poprawia Brier score na chronologicznym holdoucie. Trening i ocena odbywają się przy uruchomieniu skanera ML, nie w tle 24/7.")
    else:
        st.info("Uruchom trening, aby wygenerować sygnały dla wybranych rynków.")

st.divider()
st.caption("Uwaga: narzędzie edukacyjne. Ceny transakcji portfela testowego wpisuje użytkownik w PLN; bieżąca wycena i przeliczenia walutowe nie są jeszcze wdrożone. Dane rynkowe mogą być opóźnione lub niedostępne. Wyniki historyczne nie gwarantują przyszłych wyników.")


@st.cache_data(ttl=86400, show_spinner=False)
def load_us_symbol_catalog(include_etfs: bool = True):
    return download_us_catalog(include_etfs=include_etfs)


with tab_catalog:
    st.subheader("🏢 Katalog spółek i instrumentów")
    st.write("Wyszukuj spółki po nazwie albo tickerze. Dla USA pobieramy pełny katalog symboli Nasdaq Trader (NASDAQ, NYSE, NYSE American i NYSE Arca). Dla GPW, Europy i Japonii wyszukujemy instrumenty na żądanie w globalnej wyszukiwarce Yahoo Finance.")
    st.info("Nie istnieje jeden kompletny, darmowy i jednolity katalog wszystkich giełd świata. Dlatego katalog USA jest pobierany z katalogu giełdowego, a pozostałe rynki są przeszukiwane dynamicznie. Wyniki mogą obejmować ETF-y i inne papiery, nie tylko akcje zwykłe.")
    catalog_market = st.selectbox("Rynek", ["USA – pełny katalog", "GPW", "Europa", "Japonia", "Wszystkie rynki"])
    include_etfs = st.checkbox("Uwzględnij ETF-y i fundusze", value=True)
    catalog_query = st.text_input("Nazwa spółki lub ticker", placeholder="Np. Orlen, Apple, Microsoft, 8031, PKN.WA")
    search_clicked = st.button("Pobierz / wyszukaj spółki", type="primary")
    if search_clicked:
        try:
            if catalog_market == "USA – pełny katalog":
                with st.spinner("Pobieram aktualny katalog Nasdaq Trader..."):
                    us_catalog = load_us_symbol_catalog(include_etfs)
                matches = filter_catalog(us_catalog, catalog_query)
                st.session_state["catalog_results"] = matches
                st.session_state["catalog_source_note"] = f"Katalog USA: {len(us_catalog):,} instrumentów pobranych z Nasdaq Trader."
            else:
                market_key = {"GPW": "GPW", "Europa": "Europa", "Japonia": "Japonia",
                              "Wszystkie rynki": "Wszystkie"}[catalog_market]
                with st.spinner("Wyszukuję instrumenty w Yahoo Finance..."):
                    matches = search_yahoo_symbols(catalog_query, market=market_key, count=100)
                if not include_etfs and not matches.empty:
                    matches = matches[~matches["Typ"].isin(["ETF", "Fundusz"])].reset_index(drop=True)
                st.session_state["catalog_results"] = matches
                st.session_state["catalog_source_note"] = "Wyniki wyszukiwarki Yahoo Finance; zakres zależy od indeksowania dostawcy."
        except Exception as exc:
            st.session_state["catalog_results"] = pd.DataFrame()
            st.error(f"Nie udało się pobrać katalogu: {type(exc).__name__}. Spróbuj ponownie później.")
    if "catalog_results" in st.session_state:
        results = st.session_state["catalog_results"]
        st.caption(st.session_state.get("catalog_source_note", ""))
        st.caption(f"Znaleziono: {len(results)}")
        if results.empty:
            st.warning("Brak wyników. Spróbuj krótszej nazwy, innej pisowni albo symbolu giełdowego.")
        else:
            period_label = st.selectbox(
                "Pokaż zmianę kursu",
                ["Dzisiaj / ostatnia sesja", "Ostatnie 5 sesji", "Ostatni miesiąc"],
                key="catalog_change_period",
            )
            period_sessions = {
                "Dzisiaj / ostatnia sesja": 1,
                "Ostatnie 5 sesji": 5,
                "Ostatni miesiąc": 21,
            }[period_label]
            if st.button("Odśwież notowania", key="refresh_catalog_quotes"):
                load_catalog_quotes.clear()
            tickers = tuple(results["Ticker"].astype(str).tolist())
            with st.spinner("Pobieram najnowsze dostępne notowania..."):
                quote_table = load_catalog_quotes(tickers, period_sessions)
            if quote_table.empty:
                st.warning("Nie udało się pobrać notowań dla znalezionych instrumentów. Spróbuj odświeżyć później.")
            else:
                display = results.merge(quote_table, on="Ticker", how="left")
                display["Zmiana %"] = display["Zmiana %"].map(
                    lambda value: f"{value:+.2f}%" if pd.notna(value) else "n/d"
                )
                market_sections = [
                    ("🇵🇱 GPW – Polska", "GPW"),
                    ("🇺🇸 USA", "USA"),
                    ("🇪🇺 Europa", "Europa"),
                    ("🇯🇵 Japonia", "Japonia"),
                    ("🌐 Pozostałe rynki", "Inny"),
                ]
                known_markets = {market for _, market in market_sections}
                for section_title, market_name in market_sections:
                    market_rows = display[display["Rynek"].fillna("Inny") == market_name]
                    if not market_rows.empty:
                        st.markdown(f"#### {section_title} · {len(market_rows)}")
                        st.dataframe(market_rows, width="stretch", hide_index=True)
                other_rows = display[~display["Rynek"].fillna("Inny").isin(known_markets)]
                if not other_rows.empty:
                    st.markdown(f"#### 🌐 Inne / nierozpoznane rynki · {len(other_rows)}")
                    st.dataframe(other_rows, width="stretch", hide_index=True)
                st.caption("Zielony/czerwony kierunek pokazuje zmianę względem poprzedniej sesji, 5 sesji lub ok. 21 sesji. Dane zależą od dostępności Yahoo Finance; nie są notowaniem giełdowym tick-by-tick.")
            selected_symbol = st.selectbox("Wybierz instrument", results["Ticker"].astype(str).tolist())
            left, right = st.columns(2)
            if left.button("Otwórz w analizie spółki"):
                st.session_state["catalog_selected_ticker"] = selected_symbol
                st.session_state["analysis_ticker"] = selected_symbol
                st.rerun()
            if right.button("Dodaj do watchlisty"):
                current = st.session_state["custom_watchlist"]
                if selected_symbol not in current:
                    current.append(selected_symbol)
                    st.session_state["custom_watchlist"] = current
                    st.success(f"Dodano {selected_symbol} do watchlisty.")
                else:
                    st.info("Ten ticker jest już na watchliście.")
    else:
        st.caption("Wpisz co najmniej dwa znaki nazwy lub symbolu i uruchom wyszukiwanie.")
