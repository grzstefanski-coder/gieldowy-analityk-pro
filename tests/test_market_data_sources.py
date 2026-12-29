import unittest
from unittest.mock import patch, Mock

import pandas as pd

from market_data_sources import stooq_symbol, cross_check_daily_close


class StooqMappingTests(unittest.TestCase):
    def test_known_markets_map_to_stooq_symbols(self):
        self.assertEqual(stooq_symbol("AAPL"), "aapl.us")
        self.assertEqual(stooq_symbol("PKN.WA"), "pkn.pl")
        self.assertEqual(stooq_symbol("SAP.DE"), "sap.de")
        self.assertEqual(stooq_symbol("ASML.AS"), "asml.nl")
        self.assertEqual(stooq_symbol("AIR.PA"), "air.fr")
        self.assertEqual(stooq_symbol("8031.T"), "8031.jp")

    def test_unsupported_instruments_are_not_guessed(self):
        self.assertIsNone(stooq_symbol("^GSPC"))
        self.assertIsNone(stooq_symbol("EURPLN=X"))


class StooqCrossCheckTests(unittest.TestCase):
    def setUp(self):
        self.env_patcher = patch.dict("os.environ", {"STOOQ_API_KEY": "test-key"})
        self.env_patcher.start()
        self.addCleanup(self.env_patcher.stop)
        self.primary = pd.DataFrame({
            "Date": [pd.Timestamp("2026-12-28T00:00:00Z")],
            "Close": [100.0],
        })

    @patch("market_data_sources.requests.get")
    def test_matching_same_day_close_is_verified(self, get):
        response = Mock()
        response.text = "Date,Open,High,Low,Close,Volume\n2026-12-28,99,101,98,100.5,1000"
        response.raise_for_status.return_value = None
        get.return_value = response
        result = cross_check_daily_close("AAPL", self.primary)
        self.assertEqual(get.call_args.kwargs["params"]["apikey"], "test-key")
        self.assertEqual(result["status"], "verified")
        self.assertAlmostEqual(result["divergence_pct"], 0.498, places=2)

    @patch("market_data_sources.requests.get")
    def test_large_price_disagreement_blocks_signal(self, get):
        response = Mock()
        response.text = "Date,Open,High,Low,Close,Volume\n2026-12-28,99,101,98,90,1000"
        response.raise_for_status.return_value = None
        get.return_value = response
        self.assertEqual(cross_check_daily_close("AAPL", self.primary)["status"], "mismatch")

    @patch("market_data_sources.requests.get")
    def test_different_session_date_is_not_treated_as_verified(self, get):
        response = Mock()
        response.text = "Date,Open,High,Low,Close,Volume\n2026-12-27,99,101,98,100,1000"
        response.raise_for_status.return_value = None
        get.return_value = response
        self.assertEqual(cross_check_daily_close("AAPL", self.primary)["status"], "date_mismatch")

    @patch.dict("os.environ", {}, clear=True)
    @patch("market_data_sources.requests.get")
    def test_missing_api_key_is_reported_without_request(self, get):
        result = cross_check_daily_close("AAPL", self.primary)
        self.assertEqual(result["status"], "requires_api_key")
        get.assert_not_called()

    @patch("market_data_sources.requests.get")
    def test_missing_secondary_data_is_reported(self, get):
        response = Mock()
        response.text = "No data"
        response.raise_for_status.return_value = None
        get.return_value = response
        self.assertEqual(cross_check_daily_close("AAPL", self.primary)["status"], "unavailable")


if __name__ == "__main__":
    unittest.main()
