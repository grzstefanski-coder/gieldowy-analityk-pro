"""Optional SMTP notifications for the Gieldowy Analityk PRO paper scanner.

Notifications are disabled unless all SMTP credentials and REPORT_EMAIL are
configured as environment variables. This module never places market orders.
"""
from __future__ import annotations

import math
import os
import smtplib
import ssl
from email.message import EmailMessage


def email_settings(env=None):
    source = os.environ if env is None else env
    host = str(source.get("SMTP_HOST", "")).strip()
    username = str(source.get("SMTP_USERNAME", "")).strip()
    password = str(source.get("SMTP_PASSWORD", "")).strip()
    recipient = str(source.get("REPORT_EMAIL", "")).strip()
    sender = str(source.get("SMTP_FROM", "")).strip() or username
    try:
        port = int(source.get("SMTP_PORT") or "587")
    except (TypeError, ValueError, OverflowError):
        return None
    if not host or not username or not password or not recipient or not sender:
        return None
    if not 1 <= port <= 65535:
        return None
    return {"host": host, "port": port, "username": username,
            "password": password, "recipient": recipient, "sender": sender}


def send_email(subject: str, body: str, env=None) -> tuple[bool, str]:
    """Send one email over authenticated SMTP with TLS; return explicit status."""
    settings = email_settings(env)
    if settings is None:
        return False, "Powiadomienia e-mail wyłączone: brakuje konfiguracji SMTP."
    message = EmailMessage()
    message["Subject"] = str(subject)[:180]
    message["From"] = settings["sender"]
    message["To"] = settings["recipient"]
    message.set_content(str(body))
    try:
        if settings["port"] == 465:
            with smtplib.SMTP_SSL(
                settings["host"], settings["port"], timeout=20,
                context=ssl.create_default_context(),
            ) as server:
                server.login(settings["username"], settings["password"])
                server.send_message(message)
        else:
            with smtplib.SMTP(settings["host"], settings["port"], timeout=20) as server:
                server.ehlo()
                server.starttls(context=ssl.create_default_context())
                server.ehlo()
                server.login(settings["username"], settings["password"])
                server.send_message(message)
    except (OSError, smtplib.SMTPException, ValueError) as exc:
        return False, f"Błąd SMTP: {type(exc).__name__}: {exc}"
    return True, "Wiadomość wysłana."


def reserve_instant_alert(notification_state: dict, day: str, limit: int = 2) -> bool:
    """Reserve one of at most two daily instant-alert slots before sending."""
    if not isinstance(notification_state, dict):
        return False
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
        return False
    if notification_state.get("alert_date") != day:
        notification_state["alert_date"] = day
        notification_state["alerts_sent"] = 0
    try:
        count = int(notification_state.get("alerts_sent", 0))
    except (TypeError, ValueError, OverflowError):
        count = limit
    if isinstance(notification_state.get("alerts_sent", 0), bool) or count < 0:
        return False
    if count >= limit:
        return False
    notification_state["alerts_sent"] = count + 1
    return True


def reserve_daily_report(notification_state: dict, day: str) -> bool:
    """Reserve at most one daily report for a UTC calendar day."""
    if not isinstance(notification_state, dict) or not day:
        return False
    if notification_state.get("daily_report_date") == day:
        return False
    notification_state["daily_report_date"] = day
    return True


def update_work_activity(notification_state: dict, day: str, *,
                         runs: int = 0, symbols_checked: int = 0,
                         models_trained: int = 0, forecasts_added: int = 0,
                         forecasts_updated: int = 0, forecasts_evaluated: int = 0,
                         wins: int = 0, losses: int = 0, errors: int = 0,
                         calibration_applied: int = 0, calibration_samples: int = 0,
                         paper_events=None) -> dict:
    """Accumulate auditable daily work counters in the existing Supabase JSON state."""
    if not isinstance(notification_state, dict) or not isinstance(day, str) or not day:
        raise ValueError("Nieprawidłowy stan lub dzień raportu pracy.")
    keys = (
        "runs", "symbols_checked", "models_trained", "forecasts_added",
        "forecasts_updated", "forecasts_evaluated", "wins", "losses",
        "errors", "calibration_applied", "calibration_samples",
    )
    increments = {}
    values = {
        "runs": runs, "symbols_checked": symbols_checked, "models_trained": models_trained,
        "forecasts_added": forecasts_added, "forecasts_updated": forecasts_updated,
        "forecasts_evaluated": forecasts_evaluated, "wins": wins, "losses": losses,
        "errors": errors, "calibration_applied": calibration_applied,
        "calibration_samples": calibration_samples,
    }
    for key in keys:
        value = values[key]
        if isinstance(value, bool):
            raise ValueError(f"Nieprawidłowy licznik: {key}")
        try:
            number = int(value)
            if float(value) != number or number < 0:
                raise ValueError
        except (TypeError, ValueError, OverflowError):
            raise ValueError(f"Nieprawidłowy licznik: {key}")
        increments[key] = number
    activity = notification_state.get("work_activity")
    if not isinstance(activity, dict) or activity.get("date") != day:
        activity = {"date": day, **{key: 0 for key in keys}, "paper_events": []}
    for key, value in increments.items():
        if key == "calibration_samples":
            activity[key] = max(int(activity.get(key, 0)), value)
        else:
            activity[key] = int(activity.get(key, 0)) + value
    events = paper_events if isinstance(paper_events, list) else []
    saved_events = activity.get("paper_events")
    if not isinstance(saved_events, list):
        saved_events = []
    saved_events.extend(str(event)[:300] for event in events[:20])
    activity["paper_events"] = saved_events[-20:]
    notification_state["work_activity"] = activity
    return activity


def reserve_work_report(notification_state: dict, day: str) -> bool:
    """Reserve one 15:00 Europe/Warsaw work report per local calendar day."""
    if not isinstance(notification_state, dict) or not isinstance(day, str) or not day:
        return False
    if notification_state.get("work_report_date") == day:
        return False
    notification_state["work_report_date"] = day
    return True


def format_work_report(activity: dict, forecasts: list, paper_state: dict,
                       report_day: str, paper_enabled: bool = True) -> tuple[str, str]:
    """Build the 15:00 operational and learning report from persisted daily counters."""
    stats = activity if isinstance(activity, dict) and activity.get("date") == report_day else {}
    completed = [
        item for item in (forecasts if isinstance(forecasts, list) else [])
        if isinstance(item, dict) and item.get("source") == "ML Agent"
        and item.get("status") in ("Trafna", "Nietrafna")
    ]
    hits = sum(item.get("status") == "Trafna" for item in completed)
    total = len(completed)
    hit_rate = hits / total if total else None
    newly_evaluated = int(stats.get("forecasts_evaluated", 0) or 0)
    new_wins = int(stats.get("wins", 0) or 0)
    new_losses = int(stats.get("losses", 0) or 0)
    state = paper_state if isinstance(paper_state, dict) else {}
    positions = state.get("positions") if isinstance(state.get("positions"), list) else []
    closed_trades = state.get("closed_trades") if isinstance(state.get("closed_trades"), list) else []
    if paper_enabled:
        try:
            equity_text = f"{float(state.get('equity_pln', state.get('cash', 0))):,.2f} PLN"
            cash_text = f"{float(state.get('cash', 0)):,.2f} PLN"
        except (TypeError, ValueError, OverflowError):
            equity_text, cash_text = "n/d", "n/d"
    else:
        equity_text, cash_text = "wyłączony", "wyłączony"
    events = stats.get("paper_events") if isinstance(stats.get("paper_events"), list) else []
    lines = [
        f"Raport pracy agenta — {report_day} (Europe/Warsaw, godz. 15:00)",
        "", "WYKONANA PRACA",
        f"- Uruchomienia skanera: {int(stats.get('runs', 0) or 0)}",
        f"- Sprawdzone instrumenty: {int(stats.get('symbols_checked', 0) or 0)}",
        f"- Treningi modeli: {int(stats.get('models_trained', 0) or 0)}",
        f"- Nowe prognozy: {int(stats.get('forecasts_added', 0) or 0)}",
        f"- Odświeżone prognozy: {int(stats.get('forecasts_updated', 0) or 0)}",
        f"- Nowo rozliczone prognozy: {newly_evaluated}",
        f"- Błędy: {int(stats.get('errors', 0) or 0)}",
        "", "CZEGO AGENT SIĘ NAUCZYŁ",
    ]
    if newly_evaluated:
        lines.append(
            f"- Dziś poznał wynik {newly_evaluated} nowych prognoz: "
            f"{new_wins} trafnych i {new_losses} nietrafnych."
        )
        lines.append(f"- Trafność nowych rozliczeń: {(new_wins / newly_evaluated):.1%}.")
    else:
        lines.append("- Dziś nie dojrzała żadna nowa prognoza, więc nie ma nowej etykiety do uczenia.")
    lines.append(
        f"- Kalibracja Platt: zastosowana w {int(stats.get('calibration_applied', 0) or 0)} "
        f"analizach; maksymalnie {int(stats.get('calibration_samples', 0) or 0)} "
        "zamkniętych przykładów w próbie."
    )
    lines.append(
        "- Modele są trenowane na danych historycznych, a kalibracja korzysta z rozliczonych prognoz. "
        "Agent nie zmienia samodzielnie kodu ani produkcyjnych progów."
    )
    lines.extend([
        "", "PORTFEL TESTOWY",
        f"- Status: {'AKTYWNY' if paper_enabled else 'WYŁĄCZONY — brak migracji paper_portfolio'}",
        f"- Wartość portfela: {equity_text}",
        f"- Gotówka: {cash_text}",
        f"- Otwarte pozycje: {len(positions)}",
        f"- Zamknięte transakcje: {len(closed_trades)}",
        f"- Blokada bezpieczeństwa: {'TAK' if state.get('halted') else 'NIE'}",
        "", "ZDARZENIA PORTFELA",
    ])
    if events:
        lines.extend(f"- {event}" for event in events[-10:])
    else:
        lines.append("- Brak nowych zdarzeń portfela testowego.")
    lines.extend([
        "", "WYNIK HISTORYCZNY",
        f"- Zamknięte prognozy ML: {total}",
        f"- Trafność łączna: {hit_rate:.1%}" if hit_rate is not None
        else "- Trafność łączna: za mało zamkniętych prognoz.",
        "", "Raport opisuje analizę i symulację. Nie wykonano zleceń na rachunku rzeczywistym.",
    ])
    return f"Giełdowy Analityk PRO — raport pracy {report_day}", "\n".join(lines)


def format_opportunity_alert(forecast: dict) -> tuple[str, str]:
    ticker = str(forecast.get("ticker") or "—")
    market = str(forecast.get("market") or "—")
    try:
        probability = float(forecast.get("probability_up"))
        probability_text = f"{probability:.1%}" if math.isfinite(probability) and 0 <= probability <= 1 else "n/d"
    except (TypeError, ValueError, OverflowError):
        probability_text = "n/d"
    breakout = forecast.get("breakout") if isinstance(forecast.get("breakout"), dict) else {}
    rank = breakout.get("breakout_rank_score", "n/d")
    if rank is None or (isinstance(rank, float) and not math.isfinite(rank)):
        rank = "n/d"
    subject = f"Giełdowy Analityk PRO: mocny sygnał {ticker}"
    body = (
        f"Rynek: {market}\nTicker: {ticker}\n"
        f"Prawdopodobieństwo wzrostu: {probability_text}\n"
        f"Sygnał: {forecast.get('signal') or forecast.get('latest_signal') or '—'}\n"
        f"Ranking wybicia: {rank}\n"
        f"Data sygnału: {forecast.get('signal_date') or '—'}\n"
        "To alert z systemu paper trading. Nie złożono żadnego zlecenia."
    )
    return subject, body


def format_daily_report(forecasts: list, day: str, added: int = 0,
                        evaluated: int = 0, errors: int = 0) -> tuple[str, str]:
    rows = [item for item in forecasts if isinstance(item, dict)]
    todays = [
        item for item in rows
        if item.get("source") == "ML Agent"
        and str(item.get("created", ""))[:10] == day
    ]
    completed = [
        item for item in rows
        if item.get("source") == "ML Agent"
        and item.get("status") in ("Trafna", "Nietrafna")
    ]
    hit_rate = (
        sum(item.get("status") == "Trafna" for item in completed) / len(completed)
        if completed else None
    )
    lines = [
        f"Data raportu UTC: {day}",
        f"Nowe prognozy w dzienniku: {added}",
        f"Rozliczone prognozy w tym skanie: {evaluated}",
        f"Błędy pobierania/analizy: {errors}",
        f"Łącznie zamkniętych prognoz ML: {len(completed)}",
        f"Historyczna trafność zamkniętych prognoz: {hit_rate:.1%}" if hit_rate is not None
        else "Historyczna trafność: za mało zamkniętych prognoz.",
        "",
        "Nowe sygnały:",
    ]
    if todays:
        for item in todays:
            try:
                probability = float(item.get("probability_up"))
                probability_text = f"{probability:.1%}"
            except (TypeError, ValueError, OverflowError):
                probability_text = "n/d"
            lines.append(
                f"- {item.get('market', '—')} {item.get('ticker', '—')}: "
                f"{item.get('signal', '—')} (P↑ {probability_text})"
            )
    else:
        lines.append("- Brak nowych prognoz.")
    lines.append("")
    lines.append("Raport dotyczy wyłącznie analizy i symulacji. System nie składa zleceń.")
    return f"Giełdowy Analityk PRO — raport {day}", "\n".join(lines)
