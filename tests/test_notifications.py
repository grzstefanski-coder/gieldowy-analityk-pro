import unittest
from unittest.mock import MagicMock, Mock, patch

from notifications import (
    email_settings, send_email, reserve_instant_alert, reserve_daily_report,
    format_opportunity_alert, format_daily_report,
)


class DailyWorkReportTests(unittest.TestCase):
    def test_activity_accumulates_and_resets_by_polish_local_day(self):
        from notifications import update_work_activity
        state = {}
        first = update_work_activity(
            state, "2026-12-28", runs=2, symbols_checked=8,
            models_trained=4, forecasts_added=1, forecasts_evaluated=2,
            wins=1, losses=1, paper_events=["OPEN AAPL"],
        )
        self.assertEqual(first["runs"], 2)
        second = update_work_activity(
            state, "2026-12-28", runs=1, symbols_checked=3,
            calibration_applied=1, calibration_samples=45,
        )
        self.assertEqual(second["runs"], 3)
        self.assertEqual(second["symbols_checked"], 11)
        self.assertEqual(second["calibration_samples"], 45)
        next_day = update_work_activity(state, "2026-12-29", runs=1)
        self.assertEqual(next_day["runs"], 1)
        self.assertEqual(next_day["symbols_checked"], 0)

    def test_calibration_sample_count_tracks_maximum_not_sum(self):
        from notifications import update_work_activity
        state = {}
        update_work_activity(state, "2026-12-28", calibration_samples=45)
        result = update_work_activity(state, "2026-12-28", calibration_samples=45)
        self.assertEqual(result["calibration_samples"], 45)
        result = update_work_activity(state, "2026-12-28", calibration_samples=52)
        self.assertEqual(result["calibration_samples"], 52)

    def test_report_marks_missing_paper_ledger_as_disabled(self):
        from notifications import format_work_report
        _, body = format_work_report(
            {}, [], {}, "2026-12-28", paper_enabled=False
        )
        self.assertIn("WYŁĄCZONY — brak migracji paper_portfolio", body)
        self.assertIn("Wartość portfela: wyłączony", body)

    def test_activity_rejects_negative_or_boolean_counters(self):
        from notifications import update_work_activity
        for kwargs in ({"runs": -1}, {"models_trained": True}, {"errors": 1.5}):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    update_work_activity({}, "2026-12-28", **kwargs)

    def test_work_report_is_idempotently_reserved_once_per_day(self):
        from notifications import reserve_work_report
        state = {}
        self.assertTrue(reserve_work_report(state, "2026-12-28"))
        self.assertFalse(reserve_work_report(state, "2026-12-28"))
        self.assertTrue(reserve_work_report(state, "2026-12-29"))

    def test_work_report_explains_actual_learning_and_portfolio_state(self):
        from notifications import format_work_report
        activity = {
            "date": "2026-12-28", "runs": 12, "symbols_checked": 18,
            "models_trained": 4, "forecasts_added": 2, "forecasts_updated": 1,
            "forecasts_evaluated": 2, "wins": 1, "losses": 1, "errors": 0,
            "calibration_applied": 1, "calibration_samples": 45,
            "paper_events": ["OPEN AAPL"],
        }
        forecasts = [
            {"source": "ML Agent", "status": "Trafna"},
            {"source": "ML Agent", "status": "Nietrafna"},
        ]
        paper = {
            "equity_pln": 2050, "cash": 1500, "positions": [{"ticker": "AAPL"}],
            "closed_trades": [], "halted": False,
        }
        subject, body = format_work_report(activity, forecasts, paper, "2026-12-28")
        self.assertIn("raport pracy", subject.lower())
        self.assertIn("Uruchomienia skanera: 12", body)
        self.assertIn("1 trafnych i 1 nietrafnych", body)
        self.assertIn("Kalibracja Platt: zastosowana w 1", body)
        self.assertIn("Wartość portfela: 2,050.00 PLN", body)
        self.assertIn("OPEN AAPL", body)
        self.assertIn("Agent nie zmienia samodzielnie kodu", body)

    def test_work_report_does_not_claim_learning_without_new_outcomes(self):
        from notifications import format_work_report
        _, body = format_work_report(
            {"date": "2026-12-28", "runs": 1, "forecasts_evaluated": 0},
            [], {"cash": 2000, "positions": [], "closed_trades": []},
            "2026-12-28",
        )
        self.assertIn("nie dojrzała żadna nowa prognoza", body)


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

    def test_opportunity_alert_handles_missing_and_invalid_probability(self):
        for value in (None, "bad", float("nan"), float("inf"), -0.1, 1.1):
            with self.subTest(probability=value):
                _subject, body = format_opportunity_alert({
                    "ticker": "TEST", "probability_up": value,
                    "breakout": {"breakout_rank_score": float("nan")},
                })
                self.assertIn("Prawdopodobieństwo wzrostu: n/d", body)
                self.assertIn("Ranking wybicia: n/d", body)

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
