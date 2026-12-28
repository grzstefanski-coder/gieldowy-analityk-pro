import unittest
from datetime import datetime, timezone

from market_intelligence import (
    fetch_symbol_intelligence, merge_intelligence_record, normalize_fundamentals,
    normalize_news, select_due_symbols,
)


class MarketIntelligenceTests(unittest.TestCase):
    def test_normalize_fundamentals_filters_nested_and_non_finite_values(self):
        facts = normalize_fundamentals({
            "longName": "Example Corp",
            "marketCap": 123456,
            "profitMargins": 0.12,
            "beta": float("nan"),
            "currency": "USD",
            "nested": {"unsafe": True},
        })
        self.assertEqual(facts["name"], "Example Corp")
        self.assertEqual(facts["market_cap"], 123456)
        self.assertEqual(facts["profit_margin"], 0.12)
        self.assertNotIn("beta", facts)

    def test_news_normalization_accepts_yahoo_nested_payload_and_deduplicates(self):
        payload = {"news": [
            {"content": {
                "title": "Quarterly results published",
                "provider": {"displayName": "Example News"},
                "pubDate": "2026-12-28T10:00:00Z",
                "canonicalUrl": {"url": "https://example.com/story"},
            }},
            {"content": {"title": "Quarterly results published",
                         "pubDate": "2026-12-28T10:00:00Z"}},
            {"content": {"title": "Invalid link", "canonicalUrl": {"url": "javascript:alert(1)"}}},
        ]}
        items = normalize_news(payload)
        self.assertEqual(len(items), 2)
        self.assertEqual(items[0]["publisher"], "Example News")
        self.assertEqual(items[0]["url"], "https://example.com/story")
        self.assertIsNone(items[1]["url"])

    def test_scheduler_rotates_and_respects_success_and_failure_ttls(self):
        now = datetime(2026, 12, 28, 12, tzinfo=timezone.utc)
        cache = {
            "A": {"status": "OK", "last_attempt_at": "2026-12-28T08:00:00+00:00"},
            "B": {"status": "BŁĄD", "last_attempt_at": "2026-12-28T11:00:00+00:00"},
            "C": {"status": "OK", "last_attempt_at": "2026-12-27T08:00:00+00:00"},
        }
        due, cursor = select_due_symbols(["A", "B", "C", "D"], cache, now, cursor=0, limit=2)
        self.assertEqual(due, ["C", "D"])
        self.assertEqual(cursor, 0)
        due2, _ = select_due_symbols(["A", "B", "C", "D"], cache, now, cursor=cursor, limit=4)
        self.assertEqual(due2, ["C", "D"])

    def test_failed_refresh_does_not_erase_previous_good_data(self):
        old = {
            "fundamentals": {"sector": "Technology"},
            "news": [{"title": "Old headline"}],
            "status": "OK",
        }
        updated = merge_intelligence_record(old, {
            "fundamentals": {}, "news": [],
            "last_attempt_at": "2026-12-28T12:00:00+00:00",
            "status": "BŁĄD", "errors": {"news": "Timeout"},
        })
        self.assertEqual(updated["fundamentals"], old["fundamentals"])
        self.assertEqual(updated["news"], old["news"])
        self.assertEqual(updated["status"], "BŁĄD")

    def test_fetcher_isolates_fundamentals_and_news_errors(self):
        class FakeTicker:
            def get_info(self):
                return {"longName": "Example Corp", "sector": "Technology"}
            def get_news(self, count=5):
                raise TimeoutError("news unavailable")
        result = fetch_symbol_intelligence(
            "EXM", now=datetime(2026, 12, 28, 12, tzinfo=timezone.utc),
            ticker_factory=lambda symbol: FakeTicker(),
        )
        self.assertEqual(result["status"], "CZĘŚCIOWE")
        self.assertEqual(result["fundamentals"]["name"], "Example Corp")
        self.assertEqual(result["errors"]["news"], "TimeoutError")


    def test_digest_includes_only_recent_dated_headlines(self):
        from market_intelligence import format_intelligence_digest
        now = datetime(2026, 12, 28, 12, tzinfo=timezone.utc)
        digest = format_intelligence_digest({
            "symbols": {
                "AAPL": {
                    "fundamentals": {"sector": "Technology"},
                    "news": [
                        {"title": "Fresh headline", "published_at": "2026-12-27T12:00:00+00:00"},
                        {"title": "Old headline", "published_at": "2026-12-10T12:00:00+00:00"},
                        {"title": "Undated headline", "published_at": None},
                    ],
                },
            },
        }, now=now)
        self.assertIn("Fresh headline", digest)
        self.assertNotIn("Old headline", digest)
        self.assertNotIn("Undated headline", digest)
        self.assertIn("1/1", digest)


if __name__ == "__main__":
    unittest.main()
