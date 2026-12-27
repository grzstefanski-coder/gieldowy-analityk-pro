import unittest
from unittest.mock import Mock

import pandas as pd

from ticker_catalog import download_us_catalog, filter_catalog, search_yahoo_symbols


class FakeResponse:
    def __init__(self, text=None, payload=None):
        self.text = text or ""
        self.payload = payload or {}

    def raise_for_status(self):
        return None

    def json(self):
        return self.payload


class FakeSession:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def get(self, url, **kwargs):
        self.calls.append((url, kwargs))
        return self.responses.pop(0)


class TickerCatalogTests(unittest.TestCase):
    def test_downloads_nasdaq_and_other_us_listings(self):
        nasdaq = (
            "Symbol|Security Name|Market Category|Test Issue|Financial Status|Round Lot Size|ETF|NextShares\n"
            "AAPL|Apple Inc. - Common Stock|Q|N|N|100|N|N\n"
            "QQQ|Invesco QQQ Trust - ETF|G|N|N|100|Y|N\n"
            "TEST|Test Security - Common Stock|G|Y|N|100|N|N\n"
            "File Creation Time: 010120260000|||||||\n"
        )
        other = (
            "ACT Symbol|Security Name|Exchange|CQS Symbol|ETF|Round Lot Size|Test Issue\n"
            "IBM|International Business Machines - Common Stock|N|IBM|N|100|N\n"
            "SPY|SPDR S&P 500 ETF Trust|P|SPY|Y|100|N\n"
        )
        session = FakeSession([FakeResponse(nasdaq), FakeResponse(other)])
        result = download_us_catalog(session=session)
        self.assertIn("AAPL", result["Ticker"].tolist())
        self.assertIn("IBM", result["Ticker"].tolist())
        self.assertIn("QQQ", result["Ticker"].tolist())
        self.assertNotIn("TEST", result["Ticker"].tolist())
        self.assertEqual(len(session.calls), 2)

    def test_excludes_etfs_when_requested(self):
        nasdaq = (
            "Symbol|Security Name|Market Category|Test Issue|Financial Status|Round Lot Size|ETF|NextShares\n"
            "AAPL|Apple Inc. - Common Stock|Q|N|N|100|N|N\n"
            "QQQ|Invesco QQQ Trust - ETF|G|N|N|100|Y|N\n"
        )
        other = (
            "ACT Symbol|Security Name|Exchange|CQS Symbol|ETF|Round Lot Size|Test Issue\n"
            "IBM|IBM Common Stock|N|IBM|N|100|N\n"
        )
        result = download_us_catalog(session=FakeSession([
            FakeResponse(nasdaq), FakeResponse(other)
        ]), include_etfs=False)
        self.assertEqual(set(result["Ticker"]), {"AAPL", "IBM"})

    def test_search_filters_to_requested_market(self):
        session = FakeSession([FakeResponse(payload={
            "quotes": [
                {"symbol": "PKN.WA", "shortname": "ORLEN", "quoteType": "EQUITY", "exchDisp": "Warsaw"},
                {"symbol": "AAPL", "shortname": "Apple Inc.", "quoteType": "EQUITY", "exchDisp": "NasdaqGS"},
                {"symbol": "SPY", "shortname": "SPDR ETF", "quoteType": "ETF", "exchDisp": "NYSEArca"},
                {"symbol": "BTC-USD", "shortname": "Bitcoin", "quoteType": "CRYPTOCURRENCY", "exchDisp": "CCC"},
            ]
        })])
        result = search_yahoo_symbols("orlen", market="GPW", session=session)
        self.assertEqual(result["Ticker"].tolist(), ["PKN.WA"])
        self.assertEqual(result.iloc[0]["Rynek"], "GPW")

    def test_filter_catalog_matches_ticker_and_company_name(self):
        catalog = pd.DataFrame({
            "Ticker": ["AAPL", "MSFT"],
            "Nazwa": ["Apple Inc.", "Microsoft Corporation"],
        })
        self.assertEqual(filter_catalog(catalog, "micro")["Ticker"].tolist(), ["MSFT"])
        self.assertEqual(filter_catalog(catalog, "aap")["Ticker"].tolist(), ["AAPL"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
