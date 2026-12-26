# Giełdowy Analityk PRO

Bezpłatny prototyp lokalnego dashboardu do analizy technicznej akcji i ETF-ów.

## Funkcje wersji 0.1
- pobieranie dziennych notowań historycznych przez Yahoo Finance,
- wykres kursu i średnich SMA20/SMA50,
- RSI(14) i szacowana zmienność,
- jawna, prosta punktacja techniczna (0–3),
- skaner rynku GPW, USA, Europy i Japonii z rankingiem TOP 10,
- test historyczny zachowania kursów po sygnale technicznym (5/10/20 sesji),
- dziennik prognoz z zapisem ceny startowej, kierunku i horyzontu oraz późniejszą oceną trafności,
- eksport i przywracanie kopii zapasowej portfela testowego,
- brak składania zleceń i brak połączenia z rachunkiem maklerskim.

## Uruchomienie w Windows
1. Zainstaluj Python 3.11 lub nowszy z https://www.python.org/downloads/ (zaznacz „Add Python to PATH”).
2. Otwórz folder projektu w terminalu.
3. Utwórz środowisko: `py -m venv .venv`
4. Aktywuj: `.venv\\Scripts\\activate`
5. Zainstaluj biblioteki: `py -m pip install -r requirements.txt`
6. Uruchom: `py -m streamlit run app.py`
7. Otwórz adres wyświetlony w terminalu (zwykle http://localhost:8501).

## Przykładowe tickery
- GPW: `PKN.WA`
- USA: `AAPL`, `MSFT`
- Japonia: `8031.T`
- ETF: `SXR8.DE`, `EXSA.DE`

## Plan rozwoju
1. Stabilne pobieranie i walidacja danych.
2. Watchlista rynków USA, Europy, Japonii i GPW.
3. Portfel testowy (paper trading) i dziennik decyzji.
4. Testy historyczne strategii z uwzględnieniem kosztów i ryzyka.
5. Dopiero później moduł uczenia na wynikach oraz ewentualne integracje.

> To narzędzie edukacyjne, nie porada inwestycyjna. Dane mogą być opóźnione lub niedostępne. Punktacja nie jest rekomendacją kupna ani sprzedaży.


## Wdrożenie i ograniczenia
- Aplikacja jest wdrożona w Streamlit Community Cloud z repozytorium GitHub.
- Zmiany w `main` są wdrażane automatycznie przez Streamlit Cloud.
- Plikowy zapis portfela w środowisku chmurowym nie jest trwałą bazą danych. Regularnie pobieraj kopię JSON z zakładki „Portfel testowy”.
- Skaner i test historyczny korzystają z Yahoo Finance; dostępność i opóźnienie danych zależą od dostawcy.
- Ranking i test historyczny są narzędziami edukacyjnymi, nie rekomendacjami ani gwarancją przyszłych wyników.
