import unittest
from unittest.mock import Mock, patch
import pandas as pd

from market_coverage import (
    _is_common_equity, calculate_coverage, extract_symbol_frame, _find_column,
    load_us_universe, scan_market, _parse_xetra_share_page, score_daily_setup,
)


class UniverseFilterTests(unittest.TestCase):
    def test_excludes_non_common_instruments(self):
        for name in ("ABC Warrant", "ABC Preferred Stock", "ABC ETF", "ABC Bond"):
            self.assertFalse(_is_common_equity(name))
        self.assertTrue(_is_common_equity("Example Corp Class A Common Stock"))
        self.assertTrue(_is_common_equity("United Parcel Service Inc."))

    def test_jpx_japanese_column_labels_are_recognized(self):
        frame = pd.DataFrame(columns=["コード", "銘柄名", "市場区分"])
        self.assertEqual(_find_column(frame, ("コード",)), "コード")
        self.assertEqual(_find_column(frame, ("銘柄名",)), "銘柄名")
        self.assertEqual(_find_column(frame, ("市場区分",)), "市場区分")

    def test_coverage_threshold_uses_active_listing_denominator(self):
        result = calculate_coverage(1000, 800)
        self.assertEqual(result["required_quotes"], 800)
        self.assertTrue(result["target_met"])
        self.assertFalse(calculate_coverage(1000, 799)["target_met"])
        self.assertFalse(calculate_coverage(0, 0)["target_met"])


class QuoteExtractionTests(unittest.TestCase):
    def test_extracts_one_ticker_from_multiindex(self):
        columns = pd.MultiIndex.from_product(
            [["AAA", "BBB"], ["Open", "High", "Low", "Close", "Volume"]]
        )
        raw = pd.DataFrame([[10, 11, 9, 10.5, 100, 20, 21, 19, 20.5, 200]] * 25,
                           index=pd.date_range("2026-01-01", periods=25, tz="UTC"),
                           columns=columns)
        result = extract_symbol_frame(raw, "AAA")
        self.assertEqual(len(result), 25)
        self.assertEqual(float(result["Close"].iloc[-1]), 10.5)

    def test_extracts_single_ticker_frame(self):
        raw = pd.DataFrame(
            {"Open": [10] * 25, "High": [11] * 25, "Low": [9] * 25,
             "Close": [10.5] * 25, "Volume": [100] * 25},
            index=pd.date_range("2026-01-01", periods=25, tz="UTC"))
        self.assertEqual(len(extract_symbol_frame(raw, "AAA")), 25)


class BatchScanTests(unittest.TestCase):
    @patch("market_coverage.cross_check_daily_close", return_value={"status": "verified"})
    def test_batch_scan_reports_actual_fresh_quotes(self, _cross_check):
        idx = pd.date_range(end=pd.Timestamp.now(tz="UTC"), periods=25, freq="B")
        columns = pd.MultiIndex.from_product(
            [["AAA", "BBB"], ["Open", "High", "Low", "Close", "Volume"]]
        )
        raw = pd.DataFrame([[10, 11, 9, 10.5, 100, 20, 21, 19, 20.5, 200]] * 25,
                           index=idx, columns=columns)
        downloader = Mock(return_value=raw)
        universe = pd.DataFrame({"ticker": ["AAA", "BBB"]})
        result, failures = scan_market("USA", universe, batch_size=10,
                                       downloader=downloader, sleep_seconds=0)
        self.assertEqual(result["fresh_quotes"], 2)
        self.assertEqual(result["coverage_pct"], 100.0)
        self.assertTrue(result["target_met"])
        self.assertEqual(failures, [])
        self.assertEqual(result["secondary_source"]["checked"], 2)

    @patch("market_coverage.cross_check_daily_close", return_value={"status": "verified"})
    def test_recent_listing_with_one_valid_bar_counts_as_quote_coverage(self, _cross_check):
        idx = pd.DatetimeIndex([pd.Timestamp.now(tz="UTC")])
        columns = pd.MultiIndex.from_product(
            [["NEW"], ["Open", "High", "Low", "Close", "Volume"]]
        )
        raw = pd.DataFrame([[10, 11, 9, 10.5, 100]], index=idx, columns=columns)
        result, failures = scan_market(
            "USA", pd.DataFrame({"ticker": ["NEW"]}), downloader=Mock(return_value=raw),
            sleep_seconds=0,
        )
        self.assertEqual(result["fresh_quotes"], 1)
        self.assertEqual(result["analysis_ready_60_bars"], 0)
        self.assertEqual(failures, [])

    def test_daily_pre_screen_identifies_confirmed_breakout_candidate(self):
        close = list(pd.Series(range(100, 170), dtype=float))
        close[-1] = 180.0
        frame = pd.DataFrame({
            "Open": [value - 0.1 for value in close],
            "High": [value + 0.2 for value in close],
            "Low": [value - 0.2 for value in close],
            "Close": close,
            "Volume": [1000] * 69 + [2500],
        }, index=pd.date_range("2026-01-01", periods=70, tz="UTC"))
        result = score_daily_setup(frame, "TEST")
        self.assertIsNotNone(result)
        self.assertEqual(result["ticker"], "TEST")
        self.assertEqual(result["direction"], "LONG")
        self.assertGreaterEqual(result["score"], 3)


class XetraParserTests(unittest.TestCase):
    def test_extracts_share_name_and_isin(self):
        html = """
        <div>1. Shares</div>
        <h3>Example AG INH O.N. (EUR)</h3>
        <div>ISIN: DE0001234567</div>
        <div>CCP eligible</div>
        <div>Market: XETR</div>
        """
        rows = _parse_xetra_share_page(html)
        self.assertEqual(rows, [{"name": "Example AG INH O.N.", "isin": "DE0001234567"}])


if __name__ == "__main__":
    unittest.main()
