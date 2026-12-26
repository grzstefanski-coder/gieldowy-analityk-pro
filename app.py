import streamlit as st
import yfinance as yf
import pandas as pd
import plotly.graph_objects as go
from datetime import date

st.set_page_config(page_title="Giełdowy Analityk PRO", page_icon="📈", layout="wide")

DEFAULT_TICKERS = ["PKN.WA", "AAPL", "MSFT", "8031.T", "SXR8.DE", "EXSA.DE"]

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
    rs = gain / loss.replace(0, pd.NA)
    data["RSI14"] = 100 - (100 / (1 + rs))
    data["Return"] = data["Close"].pct_change()
    data["Volatility20"] = data["Return"].rolling(20).std() * (252 ** 0.5) * 100
    data["High52w"] = data["Close"].rolling(252, min_periods=30).max()
    return data.dropna(subset=["Close"])

def assess(data: pd.DataFrame):
    if data.empty or len(data) < 55:
        return "Brak danych", 0, "Za mało danych do oceny."
    last = data.iloc[-1]
    score = 0
    notes = []
    if last["Close"] > last["SMA20"]:
        score += 1; notes.append("Kurs powyżej SMA20")
    else:
        notes.append("Kurs poniżej SMA20")
    if last["SMA20"] > last["SMA50"]:
        score += 1; notes.append("SMA20 powyżej SMA50")
    else:
        notes.append("SMA20 poniżej SMA50")
    if pd.notna(last["RSI14"]) and 50 <= last["RSI14"] <= 70:
        score += 1; notes.append("RSI wskazuje dodatnie momentum bez skrajnego wykupienia")
    elif pd.notna(last["RSI14"]) and last["RSI14"] > 70:
        notes.append("RSI wskazuje możliwe wykupienie")
    else:
        notes.append("RSI nie potwierdza silnego momentum")
    label = "Pozytywny układ techniczny" if score == 3 else ("Mieszany układ" if score == 2 else "Słaby układ techniczny")
    return label, score, " • ".join(notes)

st.title("📈 Giełdowy Analityk PRO")
st.caption("Wersja 0.1 • bezpłatny prototyp analityczny • dane rynkowe przez Yahoo Finance")

with st.sidebar:
    st.header("Ustawienia analizy")
    ticker = st.text_input("Ticker", value="PKN.WA").strip().upper()
    period = st.selectbox("Historia", ["6mo", "1y", "2y", "5y"], index=2)
    st.caption("Przykłady: PKN.WA (GPW), AAPL (USA), 8031.T (Japonia), SXR8.DE (ETF).")
    if st.button("Odśwież dane"):
        st.cache_data.clear()

if not ticker:
    st.info("Wpisz ticker w panelu po lewej.")
    st.stop()

with st.spinner(f"Pobieram dane dla {ticker}..."):
    df = load_history(ticker, period)

if df.empty:
    st.error("Nie udało się pobrać danych. Sprawdź ticker lub spróbuj później.")
    st.stop()

last = df.iloc[-1]
previous = df.iloc[-2] if len(df) > 1 else last
change = (float(last["Close"]) / float(previous["Close"]) - 1) * 100 if float(previous["Close"]) else 0
label, score, explanation = assess(df)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Ostatni kurs", f"{last['Close']:.2f}", f"{change:+.2f}%")
c2.metric("RSI (14)", f"{last['RSI14']:.1f}" if pd.notna(last["RSI14"]) else "n/d")
c3.metric("SMA 20", f"{last['SMA20']:.2f}" if pd.notna(last["SMA20"]) else "n/d")
c4.metric("Zmienność roczna (20 sesji)", f"{last['Volatility20']:.1f}%" if pd.notna(last["Volatility20"]) else "n/d")

st.subheader("Wykres i średnie kroczące")
fig = go.Figure()
fig.add_trace(go.Scatter(x=df["Date"], y=df["Close"], name="Kurs", line=dict(width=2)))
fig.add_trace(go.Scatter(x=df["Date"], y=df["SMA20"], name="SMA20", line=dict(width=1)))
fig.add_trace(go.Scatter(x=df["Date"], y=df["SMA50"], name="SMA50", line=dict(width=1)))
fig.update_layout(height=480, hovermode="x unified", margin=dict(l=10, r=10, t=25, b=10), yaxis_title="Cena")
st.plotly_chart(fig, use_container_width=True)

st.subheader("Ocena techniczna – reguły prototypu")
st.write(f"**{label}** — {score}/3 punktów")
st.write(explanation)
st.caption("To prosta, jawna punktacja wskaźników, a nie wytrenowany model AI ani sygnał transakcyjny.")

with st.expander("Dane historyczne"):
    st.dataframe(df.tail(30).sort_values("Date", ascending=False), use_container_width=True)

st.divider()
st.caption("Uwaga: narzędzie edukacyjne. Dane Yahoo Finance mogą być opóźnione, niepełne lub niedostępne. Nie składa zleceń i nie zarządza prawdziwym portfelem. Wyniki historyczne nie gwarantują przyszłych wyników.")
