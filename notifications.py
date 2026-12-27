"""Optional SMTP notifications for the Gieldowy Analityk PRO paper scanner.

Notifications are disabled unless all SMTP credentials and REPORT_EMAIL are
configured as environment variables. This module never places market orders.
"""
from __future__ import annotations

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


def format_opportunity_alert(forecast: dict) -> tuple[str, str]:
    ticker = str(forecast.get("ticker", "—"))
    market = str(forecast.get("market", "—"))
    probability = float(forecast.get("probability_up", 0.0))
    breakout = forecast.get("breakout") if isinstance(forecast.get("breakout"), dict) else {}
    rank = breakout.get("breakout_rank_score", "n/d")
    subject = f"Giełdowy Analityk PRO: mocny sygnał {ticker}"
    body = (
        f"Rynek: {market}\nTicker: {ticker}\n"
        f"Prawdopodobieństwo wzrostu: {probability:.1%}\n"
        f"Sygnał: {forecast.get('signal', forecast.get('latest_signal', '—'))}\n"
        f"Ranking wybicia: {rank}\n"
        f"Data sygnału: {forecast.get('signal_date', '—')}\n"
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
