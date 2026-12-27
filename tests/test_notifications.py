import unittest
from unittest.mock import MagicMock, Mock, patch

from notifications import (
    email_settings, send_email, reserve_instant_alert, reserve_daily_report,
    format_opportunity_alert, format_daily_report,
)


class NotificationConfigurationTests(unittest.TestCase):
    def test_email_is_disabled_without_all_required_secrets(self):
        self.assertIsNone(email_settings({}))
        self.assertIsNone(email_settings({
            "SMTP_HOST": "smtp.example.com", "SMTP_PORT": "587",
            "SMTP_USERNAME": "agent@example.com", "SMTP_PASSWORD": "secret",
        }))

    def test_email_settings_validate_port_and_sender(self):
        env = {
            "SMTP_HOST": "smtp.example.com", "SMTP_PORT": "587",
            "SMTP_USERNAME": "agent@example.com", "SMTP_PASSWORD": "secret",
            "REPORT_EMAIL": "owner@example.com",
        }
        settings = email_settings(env)
        self.assertEqual(settings["sender"], "agent@example.com")
        self.assertEqual(settings["recipient"], "owner@example.com")
        env["SMTP_PORT"] = ""
        self.assertEqual(email_settings(env)["port"], 587)
        env["SMTP_PORT"] = "99999"
        self.assertIsNone(email_settings(env))

    def test_send_email_uses_starttls_and_authentication(self):
        env = {
            "SMTP_HOST": "smtp.example.com", "SMTP_PORT": "587",
            "SMTP_USERNAME": "agent@example.com", "SMTP_PASSWORD": "secret",
            "REPORT_EMAIL": "owner@example.com",
        }
        manager = MagicMock()
        server = manager.__enter__.return_value
        ok, reason = send_email("Subject", "Body", {})
        self.assertFalse(ok)
        self.assertIn("wyłączone", reason.lower())
        with patch("notifications.smtplib.SMTP", return_value=manager):
            ok, reason = send_email("Subject", "Body", env)
        self.assertTrue(ok)
        server.starttls.assert_called_once()
        server.login.assert_called_once_with("agent@example.com", "secret")
        server.send_message.assert_called_once()

    def test_send_email_reports_smtp_failure(self):
        env = {
            "SMTP_HOST": "smtp.example.com", "SMTP_PORT": "587",
            "SMTP_USERNAME": "agent@example.com", "SMTP_PASSWORD": "secret",
            "REPORT_EMAIL": "owner@example.com",
        }
        manager = MagicMock()
        manager.__enter__.side_effect = OSError("network down")
        with patch("notifications.smtplib.SMTP", return_value=manager):
            ok, reason = send_email("Subject", "Body", env)
        self.assertFalse(ok)
        self.assertIn("Błąd SMTP", reason)


class NotificationRateLimitTests(unittest.TestCase):
    def test_instant_alerts_are_limited_to_two_per_utc_day(self):
        state = {}
        self.assertTrue(reserve_instant_alert(state, "2026-12-28"))
        self.assertTrue(reserve_instant_alert(state, "2026-12-28"))
        self.assertFalse(reserve_instant_alert(state, "2026-12-28"))
        self.assertEqual(state["alerts_sent"], 2)

    def test_alert_limit_resets_on_new_day(self):
        state = {"alert_date": "2026-12-27", "alerts_sent": 2}
        self.assertTrue(reserve_instant_alert(state, "2026-12-28"))
        self.assertEqual(state["alerts_sent"], 1)

    def test_invalid_rate_limit_state_fails_closed(self):
        self.assertFalse(reserve_instant_alert(None, "2026-12-28"))
        self.assertFalse(reserve_instant_alert({"alert_date": "2026-12-28", "alerts_sent": True},
                                               "2026-12-28"))

    def test_daily_report_is_reserved_only_once(self):
        state = {}
        self.assertTrue(reserve_daily_report(state, "2026-12-28"))
        self.assertFalse(reserve_daily_report(state, "2026-12-28"))
        self.assertTrue(reserve_daily_report(state, "2026-12-29"))


class NotificationContentTests(unittest.TestCase):
    def test_opportunity_alert_includes_ticker_probability_and_paper_disclaimer(self):
        subject, body = format_opportunity_alert({
            "ticker": "AAPL", "market": "USA", "probability_up": 0.81,
            "signal": "KUP", "signal_date": "2026-12-28",
            "breakout": {"breakout_rank_score": 82},
        })
        self.assertIn("AAPL", subject)
        self.assertIn("81.0%", body)
        self.assertIn("paper trading", body.lower())
        self.assertIn("nie złożono", body.lower())

    def test_daily_report_handles_empty_and_completed_forecasts(self):
        subject, body = format_daily_report([], "2026-12-28", added=0, evaluated=0, errors=1)
        self.assertIn("2026-12-28", subject)
        self.assertIn("Brak nowych prognoz", body)
        forecasts = [
            {"source": "ML Agent", "status": "Trafna", "created": "2026-12-27T18:00:00Z"},
            {"source": "ML Agent", "status": "Nietrafna", "created": "2026-12-28T18:00:00Z",
             "market": "USA", "ticker": "MSFT", "signal": "KUP", "probability_up": 0.7},
        ]
        _, body = format_daily_report(forecasts, "2026-12-28", added=1, evaluated=1, errors=0)
        self.assertIn("50.0%", body)
        self.assertIn("MSFT", body)


if __name__ == "__main__":
    unittest.main(verbosity=2)
