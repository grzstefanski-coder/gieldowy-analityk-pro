# Giełdowy Analityk PRO

Bezpłatny dashboard do analizy technicznej i fundamentalnej akcji oraz ETF-ów. Aktualna aplikacja jest prototypem badawczym z symulowanym portfelem; nie wykonuje transakcji.

## Funkcje aktualnej wersji
- pobieranie dziennych notowań historycznych przez Yahoo Finance,
- wykres kursu i średnich SMA20/SMA50,
- RSI(14) i szacowana zmienność,
- jawna, prosta punktacja techniczna (0–3),
- skaner rynku GPW, USA, Europy i Japonii z rankingiem TOP 10,
- watchlista 33 spółek z GPW, USA, Europy i Japonii (z benchmarkiem dla każdego rynku); sygnały nadal podlegają kontroli jakości i płynności,
- test historyczny strategii long-only (5/10/20 sesji): sygnał po zamknięciu, wejście na następnym otwarciu, transakcje bez nakładania i konfigurowalny koszt rundy,
- dziennik prognoz z zapisem ceny startowej, kierunku i horyzontu oraz późniejszą oceną trafności,
- eksport i przywracanie kopii zapasowej portfela testowego,
- analiza podstawowych danych fundamentalnych z Yahoo Finance (jeśli są dostępne),
- autonomiczny, rotacyjny monitoring fundamentów i nagłówków Yahoo Finance dla całej watchlisty; cache i status dostawcy są przechowywane w `notification_state`, a dzienny e-mail zawiera wyłącznie nagłówki z datą publikacji z ostatnich 7 dni;
- orientacyjna ocena ryzyka na podstawie ATR(14) oraz kalkulator wielkości pozycji ograniczający ryzyko na transakcję i maksymalną alokację gotówki,
- ostrożna adaptacyjna korekta punktacji: wynik widoczny od 3 prognoz, ale zmiana rankingu dopiero od 20 prognoz i po spełnieniu kryterium przedziału Wilsona,
- model ML Random Forest trenowany na cechach technicznych i celu: zwrot powyżej 0,5% po 10 sesjach, z chronologiczną walidacją poza próbą i przerwą purging równą horyzontowi,
- sygnały modelu: KUP / TRZYMAJ-CZEKAJ / SPRZEDAJ-UNIKAJ / OMIŃ / BRAK DANYCH, wraz z prawdopodobieństwem, balanced accuracy, Brier score i porównaniem z baseline,
- raport agenta z podsumowaniem prognoz i ostatniego skanowania,
- trwały zapis portfela i prognoz w Supabase (po konfiguracji sekretów),
- brak składania zleceń i brak połączenia z rachunkiem maklerskim.
- osobny backtest ML OOS z wejściem na następnym otwarciu, kosztami i symulacją kapitału;
- porównanie pięciu strategii na wspólnych datach OOS: ML, momentum, wybicie z potwierdzeniem wolumenu, mean reversion RSI oraz buy-and-hold; reguły techniczne są oceniane wyłącznie na datach sygnałów OOS, z wejściem na następnym otwarciu, horyzontem i tym samym kosztem round-trip; wyniki są diagnostyczne i nie zmieniają kwalifikacji do paper tradingu;
- opcjonalne alerty SMTP (maks. 2 próby dziennie) i raport dzienny po konfiguracji migracji Supabase oraz sekretów GitHub.
- niezależny raport pracy agenta codziennie o 15:00 czasu Europe/Warsaw: liczba uruchomień, sprawdzone instrumenty, treningi modeli, nowe/odświeżone prognozy, błędy, zdarzenia portfela testowego oraz rzeczywiste nowe wyniki prognoz i status kalibracji;
- raport pracy ma osobny workflow GitHub Actions i własną blokadę wysłania raz na lokalny dzień; harmonogram uwzględnia CET/CEST;
- dzienne liczniki pracy są agregowane w `notification_state` w Supabase. Raport nie nazywa braku nowych rozliczeń „nauką” i jawnie odróżnia trening historyczny od samodzielnej zmiany kodu lub progów.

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
4. Rozszerzenie backtestu o pełną alokację portfela, limity ryzyka łącznego, benchmark i obsługę walut.
5. Dalsza walidacja kalibracji oraz monitoring jakości prognoz po zebraniu rzeczywistych wyników.

> To narzędzie edukacyjne, nie porada inwestycyjna. Dane mogą być opóźnione lub niedostępne. Punktacja nie jest rekomendacją kupna ani sprzedaży.


## Diagnostyka jakości modeli ML (eksperymentalna)

- Produkcyjna bramka jakości pozostaje bez zmian: balanced accuracy co najmniej 0,52 oraz Brier poniżej 0,25 i lepszy od baseline.
- Poziom `B_OBSERWACJA` jest wyłącznie diagnostyczny i nie dopuszcza prognoz do portfela testowego.
- Random Forest jest porównywany z Logistic Regression na tych samych chronologicznych foldach z przerwą purging równą horyzontowi.
- Raportowane są metryki każdego foldu, odchylenie i najgorszy wynik, aby średnia nie ukrywała niestabilności.
- Trzy konfiguracje Random Forest są oceniane w trybie shadow; nie są automatycznie wybierane ani promowane na podstawie tych samych foldów.
- Backtest OOS przypisuje wyniki do faz BULL/BEAR/SIDEWAYS na podstawie benchmarku znanego w dniu sygnału; klasyfikacja nie korzysta z przyszłych notowań i nie zmienia decyzji portfela.
- Eksperymentalne wyniki nie zmieniają sygnału produkcyjnego ani zasad paper tradingu. Zmiana modelu wymaga osobnego, nietkniętego okresu OOS i oceny rentowności po kosztach.
- Każda nowa i odświeżana prognoza zachowuje spójny snapshot metryk walidacji, porównania modeli, stabilności foldów i parametrów eksperymentalnych; pełne tablice predykcji OOS nie są kopiowane do dziennika.
- Pobieranie danych Yahoo Finance ma ograniczone ponowienia przy błędach przejściowych i pustych odpowiedziach, z limitami prób oraz timeoutu.
- Skaner nie trenuje ponownie modeli dla tego samego tickera i już przetworzonej dziennej sesji.
- Polecenie `python market_worker.py --self-test` sprawdza Supabase, migrację portfela testowego, konfigurację SMTP i notowania co najmniej trzech z czterech rynków.

## Wdrożenie i ograniczenia
- Aplikacja jest wdrożona w Streamlit Community Cloud z repozytorium GitHub.
- Zmiany w `main` są wdrażane automatycznie przez Streamlit Cloud.
- Plikowy zapis portfela w środowisku chmurowym nie jest trwałą bazą danych. Regularnie pobieraj kopię JSON z zakładki „Portfel testowy”.
- Skaner i test historyczny korzystają z Yahoo Finance; dostępność i opóźnienie danych zależą od dostawcy.
- Ranking i test historyczny są narzędziami edukacyjnymi, nie rekomendacjami ani gwarancją przyszłych wyników.


## Trwały zapis danych w Streamlit Cloud (Supabase)

Aplikacja obsługuje trwały zapis portfela testowego i dziennika prognoz w Supabase. Bez konfiguracji Supabase działa w trybie lokalnym, którego pliki w Streamlit Community Cloud mogą zostać utracone po restarcie.

### Jednorazowa konfiguracja

1. Załóż bezpłatny projekt w [Supabase](https://supabase.com/).
2. W projekcie otwórz **SQL Editor**, wklej całą zawartość pliku `supabase_setup.sql` z tego repozytorium i uruchom zapytanie.
3. W Supabase otwórz **Project Settings → API Keys** (lub okno **Connect**) i skopiuj:
   - **Project URL**,
   - **Secret key** zaczynający się od `sb_secret_` (zalecany); starszy `service_role` JWT też jest obsługiwany. Nie używaj klucza `anon` / publishable do tego połączenia.
4. W Streamlit Community Cloud otwórz aplikację → **Settings → Secrets** i wklej, uzupełniając własne wartości:

```toml
SUPABASE_URL = "https://TWOJ-PROJEKT.supabase.co"
SUPABASE_SECRET_KEY = "TU_TAJNY_KLUCZ_SB_SECRET"
APP_PASSWORD = "USTAW_TUTAJ_WLASNE_DLUGIE_HASLO"
```

5. Zapisz Secrets i zrestartuj aplikację. Od tej chwili aplikacja poprosi o hasło, a portfel i prognozy będzie odczytywać oraz zapisywać w Supabase.

Jeśli korzystasz również z harmonogramu skanera GitHub Actions, dodaj `SUPABASE_URL` i `SUPABASE_SECRET_KEY` także w **GitHub → Settings → Secrets and variables → Actions**. Są to sekrety repozytorium używane wyłącznie przez zaufany workflow skanera na `main`; walidacja pull requestów nie otrzymuje tych wartości. Dla niezależnej kontroli notowań dodaj opcjonalnie `STOOQ_API_KEY` zgodnie z sekcją „Niezależna weryfikacja notowań Stooq”.


### Forward paper trading (portfel testowy prowadzony przez skaner)

Aby uruchomić osobny, trwały portfel testowy, wykonaj jednorazowo w Supabase SQL Editor plik `supabase_paper_trading_migration.sql`. Nie zmienia on tabeli `app_state` ani istniejącego portfela ręcznego. Skaner sam utworzy początkowy rachunek testowy o wartości 2 000 PLN.

- Tylko sygnały ML `KUP` z zaliczoną bramką jakości i prawdopodobieństwem co najmniej 58%.
- Wejście jest księgowane po pierwszym dziennym Open ściśle po dacie sygnału; nigdy po cenie z sesji, która wygenerowała sygnał.
- Wielkość pozycji wynika z budżetu ryzyka 1% kapitału, początkowego stopu 2 ATR, limitu 20% kapitału na pozycję i 40% na rynek.
- Maksymalnie 5 równoczesnych pozycji; bez dźwigni i bez krótkiej sprzedaży.
- Dodatkowo łączna ekspozycja na pozycje o 60-sesyjnej korelacji co najmniej 0,85 jest ograniczona do 30% equity; korelacja wymaga co najmniej 30 wspólnych obserwacji i jest liczona wyłącznie z danych dostępnych do dnia decyzji.
- Cel modelowy wynosi 3 ATR. Po zamknięciu sesji z zyskiem co najmniej 1 ATR uruchamia się kroczący stop: najwyższe potwierdzone zamknięcie minus 2 ATR. Stop może się tylko podnosić, nigdy luzować. Przy luce przez stop przyjmowana jest gorsza cena otwarcia. Gdy dzienna świeca dotknie jednocześnie aktywnego stopu i celu, przyjmowane jest konserwatywnie, że stop zadziałał pierwszy.
- Jeżeli najnowsza prognoza ML dla otwartej pozycji zmieni się na `SPRZEDAJ...`, pozycja jest zamykana na otwarciu następnej sesji po dacie sygnału; sygnał nie powoduje sprzedaży po cenie z tej samej świecy.
- Prowizja modelowa wynosi 0,1% przy wejściu i 0,1% przy wyjściu. Waluty obce są przeliczane na PLN po kursie Yahoo Finance z weryfikowalną datą, nie starszym niż 5 dni kalendarzowych; przy braku świeżego kursu nowe wejście jest pomijane.
- Blokada nowych wejść następuje po obsunięciu kapitału o 15% od szczytu.
- Portfel zapisuje otwarte pozycje, zamknięte transakcje, koszty, wynik, kurs wejścia/wyjścia i powód zamknięcia w osobnej tabeli Supabase z kontrolą wersji zapisu.
- Jest to symulacja na dziennych świecach. Nie modeluje dokładnie spreadu, poślizgu, luk cenowych, podatków, dywidend ani rzeczywistych godzin realizacji. Wynik może różnić się od możliwej realizacji u brokera.
- Moduł nie łączy się z XTB ani innym rachunkiem i nie składa prawdziwych zleceń.

### Fundamenty i wiadomości — monitoring autonomiczny

- Niezależny skaner odświeża maksymalnie 4 instrumenty na jedno uruchomienie, rotując po watchliście 33 tickerów. Przy harmonogramie co 15 minut watchlista jest uzupełniana stopniowo bez jednoczesnego odpytania całego uniwersum.
- Udane rekordy są odświeżane co 24 godziny; częściowe/błędne odpowiedzi ponownie po 6 godzinach. Brak danych nie usuwa ostatniego poprawnego zestawu fundamentów ani nagłówków.
- Zapisywane pola obejmują m.in. sektor, branżę, kapitalizację, P/E, P/B, marże, ROE, zadłużenie, wzrost przychodów/zysku, przepływy pieniężne, dywidendę, betę i walutę.
- Nagłówki są ograniczone do pięciu na instrument; zapisujemy tytuł, wydawcę, datę publikacji i bezpieczny link HTTP(S), bez pobierania pełnych artykułów.
- Zakładka „Fundamenty i ryzyko” pokazuje automatycznie zapisany cache oraz status i datę ostatniej próby. Raport e-mail dołącza maksymalnie sześć najnowszych nagłówków z wiarygodną datą z ostatnich 7 dni.
- Źródłem jest Yahoo Finance; pokrycie, opóźnienie i dostępność danych różnią się między rynkami i tickerami. Brak wiadomości nie oznacza, że nie wydarzyło się nic istotnego.
- Fundamenty i wiadomości są wyłącznie kontekstem informacyjnym. Nie zmieniają prawdopodobieństwa ML, sygnału KUP/SPRZEDAJ, bramki jakości ani kwalifikacji do paper tradingu.

### Raporty e-mail i alerty

Skaner obsługuje opcjonalne powiadomienia SMTP. Aby je włączyć:

1. W Supabase uruchom również plik `supabase_notifications_migration.sql` (dodaje bezpieczny stan limitów alertów).
2. W GitHub → Settings → Secrets and variables → Actions dodaj:
   - `SMTP_HOST`, `SMTP_PORT`, `SMTP_USERNAME`, `SMTP_PASSWORD`,
   - `SMTP_FROM` (opcjonalnie; domyślnie nazwa użytkownika SMTP),
   - `REPORT_EMAIL` (adres odbiorcy).
3. Skaner wysyła alerty tylko dla mocnych sygnałów ML: bramka jakości zaliczona, prawdopodobieństwo co najmniej 70% i ranking wybicia co najmniej 75. Limit to maksymalnie **2 próby alertów na dzień UTC**. Raport dzienny jest planowany po zakończeniu głównych sesji rynków.
4. Jeżeli SMTP lub migracja Supabase nie są skonfigurowane, powiadomienia pozostają wyłączone; skaner i zapisy prognoz działają dalej.

Hasło SMTP przechowuj wyłącznie w GitHub Secrets. W przypadku Gmail użyj hasła aplikacji, nie zwykłego hasła do konta.

**Bezpieczeństwo:** repozytorium nie zawiera kluczy ani haseł. Klucz `sb_secret_` (lub starszy `service_role`) ma szerokie uprawnienia i omija RLS. Dla aplikacji Streamlit przechowuj go w Streamlit Secrets; dla zaufanego skanera CI przechowuj go jako GitHub Actions Secret `SUPABASE_SECRET_KEY`. Nigdy nie zapisuj go w kodzie, commitach, zwykłych zmiennych repozytorium ani czacie. Workflow walidujący pull requesty nie otrzymuje sekretów produkcyjnych. Dostęp do aplikacji chroni ustawione przez Ciebie `APP_PASSWORD`, które pozostaje wyłącznie w Streamlit Secrets.

### Migracja i kopie

Przy pierwszym połączeniu aplikacja automatycznie przenosi dostępne lokalne pliki JSON do pustego rekordu w Supabase. Jeżeli dane nie są już dostępne w środowisku Streamlit, przywróć wcześniej pobrane kopie JSON. Eksporty JSON nadal warto przechowywać jako dodatkową kopię bezpieczeństwa.

Aplikacja zapisuje wspólny rekord stanu (portfel + prognozy). Jest to wariant dla jednego właściciela aplikacji, zabezpieczony hasłem, a nie wieloużytkownikowy system kont.


## Automatyczne testy

Przed backtestem aplikacja sprawdza spójność cen OHLC, dat i ujemnego wolumenu; instrumenty z krytycznymi błędami OHLC są pomijane, a przyczyny wyświetlane w raporcie jakości danych. Błędy pobierania lub obliczeń nie są ukrywane — pojawiają się przy tickerze jako powód pominięcia.

Każdy push do gałęzi `main` oraz każdy pull request uruchamia GitHub Actions:

- instalacja zależności z `requirements.txt`,
- kontrola składni pliku aplikacji i testów,
- testy jednostkowe obliczeń technicznych, ATR, portfela, cech ML i walidacji walk-forward z purgingiem,
- test uruchomienia interfejsu Streamlit z wyłączonym pobieraniem danych rynkowych i bez sekretów.

Wyniki są dostępne w zakładce **Actions** repozytorium: https://github.com/grzstefanski-coder/gieldowy-analityk-pro/actions

Test uruchomieniowy korzysta z pustej odpowiedzi Yahoo Finance, więc sprawdza poprawne wyświetlenie aplikacji, a nie bieżącą dostępność notowań. Testy CI nie mają dostępu do sekretów produkcyjnych Supabase i nie potwierdzają zapisu w Twojej bazie.

## Ograniczenia analizy

- Skaner forward prowadzi odrębny, trwały portfel paper trading w Supabase po uruchomieniu migracji `supabase_paper_trading_migration.sql`. Pozycje są otwierane na pierwszym dostępnym dziennym Open po sesji sygnałowej, mają stop ATR i cel 3 ATR, a wyjścia są sprawdzane na kolejnych świecach. Portfel jest rozliczany w PLN z użyciem bieżących kursów FX; brak kursu blokuje nowe wejście. To model edukacyjny, a nie symulacja dokładnego wykonania zleceń u brokera.
- Model Random Forest jest ponownie trenowany na historycznych danych cenowych przy uruchomieniu skanera ML. To automatyczne dopasowywanie do danych historycznych, nie ciągłe uczenie w tle ani samodzielna optymalizacja strategii na rzeczywistych transakcjach.
- Walidacja ML wykorzystuje trzy chronologiczne foldy expanding-window z przerwą (purge) równą horyzontowi prognozy. Raportuje accuracy, balanced accuracy, precision, Brier score oraz baseline oparty na klasie większościowej i częstości klasy w danych treningowych. Sygnał przechodzi bramkę jakości tylko wtedy, gdy balanced accuracy wynosi co najmniej 0,52, Brier score jest niższy niż 0,25 i jednocześnie pokonuje baseline Brier. Nie jest to dowód przewagi strategii.
- Agent automatycznie zapisuje własne prognozy ML, ocenia je po 10 sesjach przy kolejnym skanowaniu ML i wykorzystuje wyłącznie zamknięte prognozy ML do kalibracji prawdopodobieństw. Kalibracja wymaga minimum 40 obserwacji (co najmniej 10 na klasę) i jest wdrażana tylko wtedy, gdy poprawia Brier score na chronologicznym holdoucie. To adaptacja kalibracji, a nie ciągłe trenowanie Random Forest na danych online.
- Fundamenty zależą od zakresu i jakości danych udostępnianych przez Yahoo Finance.
- Model ATR jest orientacyjny; kalkulator wielkości pozycji przelicza obsługiwane waluty notowań (USD, EUR, JPY, GBP, CHF) na PLN na podstawie kursu Yahoo Finance. Gdy kurs walutowy jest niedostępny, kalkulator nie wylicza pozycji. Nadal nie modeluje poślizgu ani gwarancji realizacji zlecenia stop.
- Test historyczny porównuje diagnostycznie równo ważony, skumulowany zwrot tickerów strategii z buy-and-hold indeksu WIG20, S&P 500, EURO STOXX 50 lub Nikkei 225 w tym samym oknie dat. To nie jest porównanie identycznych portfeli: zwrot strategii jest średnią na transakcję, indeksu skumulowanym zwrotem, a wyniki nie uwzględniają przewalutowania, podatków ani różnic w dywidendach.
- Test historyczny zawiera uproszczoną symulację portfela z równoległymi pozycjami, limitem liczby pozycji, limitem alokacji na pozycję i kontrolą dostępnej gotówki. Zawiera też chronologiczny podział wcześniejszych transakcji i późniejszego fragmentu out-of-sample z usuwaniem transakcji z części wcześniejszej, których okres utrzymania nachodzi na początek OOS; jest to diagnostyka poza próbą, a nie gwarancja przewagi ani automatyczna optymalizacja. Pozycje są rozliczane po cenach testowych, ale otwarte pozycje nie są wyceniane codziennie; nie ma pełnego modelu zleceń, przewalutowania, podatków, dywidend ani egzekucji rynkowej. Wyniki pozostają przybliżeniem, nie pełnym backtestem brokera.
- Rozliczanie prognoz i kalibracja wykonują się przy kolejnym ręcznym uruchomieniu skanera ML. Aplikacja Streamlit nie skanuje rynku w tle 24/7. Raport jest generowany na żądanie; osobna automatyzacja ChatGPT nie uruchamia aplikacji Streamlit.


Symulacja portfela wycenia otwarte pozycje codziennie po kursach zamknięcia, jeśli dostępne są notowania dzienne. Obsunięcie obejmuje wówczas również niezrealizowane straty. Bez kompletnych notowań używana jest metryka zrealizowana, oznaczona w interfejsie.


Symulacja portfela pozwala także ustawić maksymalną ekspozycję na pojedynczy rynek (domyślnie 40% kapitału), aby ograniczać koncentrację geograficzną. Limit działa, gdy transakcje mają przypisaną etykietę rynku.


Wyłącznik obsunięcia portfela pozwala ustawić próg 5–40% (domyślnie 15%). Po osiągnięciu maksymalnego obsunięcia mierzonego od szczytu kapitału symulacja blokuje nowe wejścia do końca testu i raportuje datę blokady oraz liczbę pominiętych sygnałów. Nie zamyka automatycznie już otwartych pozycji.


Sygnały ML przechodzą bramkę jakości na podstawie purged expanding-window OOS: balanced accuracy musi wynosić co najmniej 0,52, Brier score musi być niższy niż 0,25 oraz musi być lepszy od Brier score prostego baseline opartego na częstości klasy w treningu. Jeśli którykolwiek warunek nie jest spełniony, agent pokazuje „OMIŃ / NISKA JAKOŚĆ” zamiast KUP/SPRZEDAJ. Prognoza nadal trafia do dziennika do późniejszej oceny, ale nie jest traktowana jako sygnał transakcyjny. Progi są konserwatywnym filtrem operacyjnym, nie gwarancją przewagi ani zysku.


Skaner ML szereguje wyniki według grupy sygnału (KUP, TRZYMAJ, SPRZEDAJ, OMIŃ, BRAK DANYCH), a następnie według diagnostycznego wyniku jakości modelu: 60% balanced accuracy i 40% (1 − Brier score). Dodatnia/ujemna różnica balanced accuracy względem baseline jest pokazywana osobno; kalibracja nie jest automatycznie uznawana za przewagę. Ranking nie jest prognozą stopy zwrotu i nie zastępuje oceny ryzyka ani płynności.


Test historyczny pokazuje teraz również oddzielną symulację portfela dla późniejszego fragmentu OOS. Symulacja zaczyna ten fragment od nowego kapitału początkowego i ponownie stosuje limity liczby pozycji, alokacji, ekspozycji rynkowej oraz wyłącznik obsunięcia. Pozwala to odróżnić wynik całej historii od wyniku na późniejszych danych, których nie użyto w części wcześniejszej. Nadal jest to test historyczny stałych reguł, a nie gwarancja skuteczności w przyszłości.


Porównanie OOS z benchmarkiem liczy każdy rynek oddzielnie. Strategia i indeks startują z identycznym kapitałem, tym samym oknem dat, tą samą początkową alokacją oraz tym samym modelowym kosztem rundy; niewykorzystana część kapitału benchmarku pozostaje w gotówce. Pokazywane są kapitał końcowy, zwrot i maksymalne obsunięcie. Wyniki pozostają w walutach lokalnych i nie są sumowane między rynkami; brak przewalutowania oznacza, że nie wolno interpretować ich jako jednego portfela PLN.


Analiza odporności reżimowej przypisuje transakcjom stan rynku na dzień sygnału, używając wyłącznie danych benchmarku dostępnych do tej daty. Hossa oznacza kurs powyżej SMA200 oraz momentum 63 sesji co najmniej +5%; bessa oznacza kurs poniżej SMA200 i momentum najwyżej −5%; pozostałe obserwacje to rynek boczny. Okres bez pełnej historii wskaźników pozostaje nieklasyfikowany. Raport pokazuje wyniki całej historii i osobno OOS, w tym liczbę transakcji, odsetek zyskownych, średni i medianowy zwrot netto oraz Profit Factor. Zestawienia łączą rynki i waluty, więc nie są jednym wynikiem portfela PLN.


Kontrola odporności backtestu raportuje liczbę transakcji i tickerów, udział największego tickera w liczbie transakcji i dodatnich zwrotach, a także porównuje średni zwrot pierwszej i drugiej połowy chronologicznej próby (według daty wyjścia). Domyślne progi ostrzegawcze to co najmniej 30 transakcji, 5 tickerów, maksymalnie 40% udziału jednego tickera w liczbie transakcji i 60% udziału w sumie dodatnich zwrotów. Pogorszenie średniego zwrotu o ponad 1 p.p. w drugiej połowie jest oznaczane jako ostrzeżenie. To heurystyki diagnostyczne, nie formalny test statystyczny ani gwarancja przewagi; małe próby i zmiana składu instrumentów mogą wpływać na wynik.


Warstwa bezpieczeństwa symulacji została rozszerzona: odrzuca ułamkowe horyzonty i limity pozycji, niefinitywne lub niedodatnie ceny, błędne chronologie, nieprawidłowe koszty, zwroty poniżej -100% oraz nakładające się pozycje tego samego tickera. Wskaźniki nie wykorzystują ujemnego wolumenu ani nieprawidłowego zakresu High/Low. Daty benchmarków są normalizowane do dni UTC, a duplikaty i nieprawidłowe ceny są odfiltrowywane. To zabezpieczenia jakości symulacji, nie potwierdzenie skuteczności strategii.


Dodatkowe kontrole danych i portfela: cechy ATR/volume maskują niefinitywne wartości i błędne zakresy High/Low; symulacja normalizuje tickery (wielkość liter i spacje), odrzuca puste tickery oraz nie przyjmuje nieskończonych kursów do wyceny. Kalkulator wielkości pozycji ogranicza parametr ryzyka pojedynczej transakcji do maksymalnie 5% kapitału. Benchmarki i klasyfikacja reżimu odrzucają niefinitywne ceny, a nieprawidłowe parametry okien reżimu skutkują brakiem klasyfikacji. Zabezpieczenia nie są dowodem skuteczności strategii.


## Katalog spółek i instrumentów

Zakładka „Katalog spółek” umożliwia wyszukiwanie po tickerze lub nazwie. Dla USA aplikacja pobiera publiczne katalogi Nasdaq Trader (`nasdaqlisted.txt` i `otherlisted.txt`), obejmujące notowania Nasdaq, NYSE, NYSE American i NYSE Arca; katalog jest buforowany przez 24 godziny. Można uwzględnić lub wykluczyć ETF-y. Dla GPW, Europy, Japonii i wyszukiwania globalnego aplikacja korzysta z wyszukiwarki Yahoo Finance na żądanie. Wyniki można przekazać do zakładki analizy spółki lub dodać do watchlisty. Zakres poza USA zależy od pokrycia wyszukiwarki Yahoo Finance; nie jest to gwarantowana kompletna lista wszystkich giełd świata ani wyłącznie akcji zwykłych.


## Automatyczne wykrywanie wybić

Niezależny skaner `market_worker.py` uruchamia `detect_breakout_setup` na dziennych danych OHLCV. Opór jest wyznaczany jako najwyższy High z poprzednich 20 sesji (bez bieżącej świecy). „WYBICIE POTWIERDZONE” wymaga zamknięcia co najmniej 0,5% ponad oporem oraz wolumenu co najmniej 1,5× średniej z poprzednich 20 sesji. „PRZED WYBICIEM – OBSERWUJ” oznacza kurs maksymalnie 2% od oporu i wolumen co najmniej 1,2× średniej. Dla obu stanów zapisywane są poziomy referencyjne wejścia, stopu (ATR) i celu (modelowo 2R). Są to filtry do dalszej oceny, nie gwarancja wybicia ani automatyczna rekomendacja zakupu. Sygnały bazują na świecach dziennych Yahoo Finance, więc nie są alertami intraday w czasie rzeczywistym.

Ranking setupów wybicia ma skalę 0–100 i łączy siłę techniczną setupu (35%), relację wolumenu do średniej (25%), bliskość oporu (20%) oraz prawdopodobieństwo ML i balanced accuracy (20%). Potwierdzone wybicie otrzymuje dodatkowe 10 punktów, a niezaliczona bramka jakości ML obniża wynik mnożnikiem 0,75. Klasy A/B/C są etykietami porządkowymi, nie prognozą stopy zwrotu. W dzienniku prognoz aplikacja pokazuje ranking i umożliwia eksport CSV.


## Filtry jakości wybicia: fałszywe wybicie, retest i akumulacja

Skaner analizuje także kontekst ostatnich sesji. Jeśli po wybiciu z wolumenem kurs zamknie się poniżej przełamanego oporu o co najmniej 0,5%, setup otrzymuje ostrzeżenie „FAŁSZYWE WYBICIE” i ranking jest blokowany do zera. Jeśli cena wróci w okolice poziomu (minimum/low do 1% ponad poziomem) i zamknie się nie niżej niż 0,5% pod nim, oznaczany jest „RETEST OPORU – UTRZYMANIE”. Akumulacja jest jedynie proxy: wolumen co najmniej 1,2× średniej, zamknięcie w górnych 30% świecy oraz dodatnia zmiana OBV w pięciu sesjach. Nie jest to pomiar przepływów instytucjonalnych. Klasyfikacja używa danych dziennych i ma charakter heurystyczny; nie zastępuje potwierdzenia intraday.


## Trend i momentum w rankingu wybić

Skaner ocenia trend na podstawie relacji kursu do SMA200, układu SMA20/SMA50/SMA200 oraz nachylenia SMA50 w 20 sesjach. Momentum to zmiana kursu w 20 sesjach; RSI14 pomaga wykrywać krótkoterminowe przegrzanie. Kurs uznawany jest za rozciągnięty, gdy znajduje się ponad SMA20 o więcej niż 2,5 ATR lub RSI14 wynosi co najmniej 78. Ranking setupu jest mnożony przez 1,00 dla trendu wzrostowego, 0,90 dla mieszanego/bocznego i 0,75 dla spadkowego; rozciągnięcie dodatkowo mnoży wynik przez 0,70. To obniża priorytet, ale nie jest automatycznym zakazem ani prognozą zwrotu.


## Filtr relacji zysku do ryzyka (R/R)

Dla setupów z kompletnymi poziomami wejścia, stop loss i celu skaner oblicza R/R oraz odległość stop loss w procentach. Domyślne kryteria: R/R co najmniej 1,5 oraz stop nie dalej niż 8% od wejścia. Setup niespełniający kryteriów otrzymuje 50% redukcję punktacji i etykietę „ODRZUĆ – RYZYKO”; brak poprawnych poziomów nie jest uznawany za akceptowalny. Wartości są poziomami referencyjnymi w walucie notowania i nie uwzględniają automatycznie luk cenowych, poślizgu ani prowizji. Nie są zleceniami.


## Ocena płynności spółek

Skaner ocenia medianę dziennego obrotu (Close × Volume) z 20 sesji, udział sesji bez wolumenu oraz medianę zakresu High-Low. Progi obrotu są zależne od rynku i wyrażone w walucie notowania: GPW 1 mln / 250 tys. PLN, USA 5 mln / 1 mln USD, Europa 2 mln / 500 tys. EUR, Japonia 300 mln / 75 mln JPY (próg wysoki / akceptowalny). Niska płynność lub co najmniej 10% sesji bez wolumenu obniża punktację do 50%; średnia płynność do 80%. Brak danych otrzymuje konserwatywny mnożnik 80%. Zakres High-Low nie jest rzeczywistym spreadem bid-ask; dane dzienne nie pokazują głębokości arkusza ani poślizgu.

## Niezależna weryfikacja notowań Stooq

Yahoo Finance pozostaje głównym dostawcą OHLCV, a Stooq jest drugim źródłem do kontroli dziennych kursów zamknięcia dla obsługiwanych tickerów. Stooq wymaga obecnie klucza API przy automatycznym pobieraniu CSV; bez niego agent jawnie raportuje `requires_api_key` i oznacza sygnał jako jednoźródłowy.

1. Otwórz w przeglądarce stronę Stooq: https://stooq.com/q/d/?s=aapl.us&get_apikey i wykonaj wymagane potwierdzenie.
2. Skopiuj otrzymany klucz API.
3. W repozytorium GitHub otwórz **Settings → Secrets and variables → Actions → New repository secret**.
4. Nazwa sekretu: `STOOQ_API_KEY`; wartość: klucz ze Stooq.
5. Nie zapisuj klucza w plikach repozytorium, kodzie ani logach.

Po dodaniu sekretu kolejne skany i audyty pokrycia będą używać Stooq jako niezależnego źródła kontrolnego. Rozbieżność kursów powyżej 2% blokuje tworzenie nowego sygnału; brak danych lub niezgodna data nie są przedstawiane jako potwierdzenie.
