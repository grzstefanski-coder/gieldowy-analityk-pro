import unittest
from unittest.mock import Mock, patch
import pandas as pd

from market_coverage import (
    _is_common_equity, calculate_coverage, extract_symbol_frame, _find_column, _get,
    load_gpw_universe, load_jpx_universe, load_europe_universe, load_market_universes,
    JPX_LIST, euronext_yahoo_suffix,
    load_us_universe, scan_market, _parse_xetra_share_page, score_daily_setup,
)


class ListingRequestRetryTests(unittest.TestCase):
    def test_retries_transient_connection_error_then_succeeds(self):
        import requests
        response = Mock(status_code=200)
        response.raise_for_status.return_value = None
        session = Mock()
        session.get.side_effect = [requests.ConnectionError("temporary"), response]
        with patch("market_coverage.time.sleep"):
            result = _get("https://example.test/list", session=session)
        self.assertIs(result, response)
        self.assertEqual(session.get.call_count, 2)

    def test_does_not_retry_permanent_http_error(self):
        import requests
        response = Mock(status_code=404)
        response.raise_for_status.side_effect = requests.HTTPError(
            "not found", response=Mock(status_code=404)
        )
        session = Mock()
        session.get.return_value = response
        with self.assertRaises(requests.HTTPError):
            _get("https://example.test/missing", session=session)
        self.assertEqual(session.get.call_count, 1)

    def test_retries_rate_limit_and_server_errors_with_bounded_attempts(self):
        import requests
        response = Mock(status_code=503)
        response.raise_for_status.side_effect = requests.HTTPError(
            "unavailable", response=Mock(status_code=503)
        )
        session = Mock()
        session.get.return_value = response
        with patch("market_coverage.time.sleep"):
            with self.assertRaises(requests.HTTPError):
                _get("https://example.test/list", session=session, retries=2)
        self.assertEqual(session.get.call_count, 3)

    def test_rejects_unbounded_request_settings(self):
        for kwargs in ({"timeout": 0}, {"timeout": float("inf")},
                       {"retries": -1}, {"retries": 6}, {"retries": True}):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    _get("https://example.test/list", session=Mock(), **kwargs)


class UniverseFilterTests(unittest.TestCase):
    def test_excludes_non_common_instruments(self):
        for name in ("ABC Warrant", "ABC Preferred Stock", "ABC ETF", "ABC Bond"):
            self.assertFalse(_is_common_equity(name))
        self.assertTrue(_is_common_equity("Example Corp Class A Common Stock"))
        self.assertTrue(_is_common_equity("United Parcel Service Inc."))

    def test_euronext_primary_and_growth_mics_map_to_yahoo(self):
        self.assertEqual(euronext_yahoo_suffix("XPAR"), ".PA")
        self.assertEqual(euronext_yahoo_suffix("MTAA"), ".MI")
        self.assertEqual(euronext_yahoo_suffix("XBRU, XAMS"), ".BR")
        self.assertEqual(euronext_yahoo_suffix("BGEM"), ".MI")
        self.assertEqual(euronext_yahoo_suffix("XMSM"), ".IR")
        self.assertEqual(euronext_yahoo_suffix("XDUB"), ".IR")
        self.assertEqual(euronext_yahoo_suffix("XMIL"), ".MI")
        self.assertEqual(euronext_yahoo_suffix("XLDN"), ".L")
        self.assertEqual(euronext_yahoo_suffix("XMLI"), ".PA")

    def test_jpx_japanese_column_labels_are_recognized(self):
        frame = pd.DataFrame(columns=["コード", "銘柄名", "市場区分"])
        self.assertEqual(_find_column(frame, ("コード",)), "コード")
        self.assertEqual(_find_column(frame, ("銘柄名",)), "銘柄名")
        self.assertEqual(_find_column(frame, ("市場区分",)), "市場区分")

    def test_gpw_loader_parses_official_company_rows(self):
        rows = []
        for i in range(100):
            rows.append(
                f'<a href="spolka?isin=PL{i:010d}"><strong class="name">'
                f'Company {i}<span class="grey">(CMP{i})</span></strong></a>'
            )
        response = Mock()
        response.text = "\n".join(rows)
        response.raise_for_status.return_value = None
        session = Mock()
        session.get.return_value = response
        result = load_gpw_universe(session=session)
        self.assertEqual(len(result), 100)
        self.assertEqual(result.iloc[0]["ticker"], "CMP0.WA")
        self.assertEqual(result.iloc[0]["isin"], "PL0000000000")

    @patch("market_coverage.pd.read_excel")
    def test_jpx_loader_reads_current_xlsx_and_keeps_domestic_stocks(self, read_excel):
        rows = [["Effective Date", "Local Code", "Name (English)", "Section/Products"]]
        rows.extend([["20261130", str(1000 + i), f"Company {i}", "Prime Market (Domestic Stocks)"] for i in range(500)])
        read_excel.return_value = {"Issues": pd.DataFrame(rows)}
        response = Mock()
        response.content = b"fake-xlsx"
        response.raise_for_status.return_value = None
        session = Mock()
        session.get.return_value = response
        result = load_jpx_universe(session=session)
        self.assertTrue(JPX_LIST.endswith("data_e.xlsx"))
        self.assertEqual(len(result), 500)
        self.assertEqual(result.iloc[0]["ticker"], "1000.T")
        read_excel.assert_called_once()

    @patch("market_coverage.pd.read_excel")
    def test_jpx_loader_accepts_numeric_codes_and_segment_product_labels(self, read_excel):
        rows = [
            ["List of TSE-listed Issues"],
            ["Code"],
            ["Effective Date", "Local Code", "Name (English)", "Section/Products"],
        ]
        rows.extend([
            ["20261130", "13010.0" if i == 0 else str(13010 + i),
             "KYOKUYO CO.,LTD." if i == 0 else f"Company {i}", "Prime Market"]
            for i in range(500)
        ])
        rows.append(["20261130", "99990", "Example ETF", "ETFs"])
        read_excel.return_value = {"Issues": pd.DataFrame(rows)}
        response = Mock()
        response.content = b"fake-xlsx"
        response.raise_for_status.return_value = None
        session = Mock()
        session.get.return_value = response
        result = load_jpx_universe(session=session)
        self.assertEqual(len(result), 500)
        self.assertEqual(result.iloc[0]["ticker"], "13010.T")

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

    def test_deduplicates_timestamps_and_keeps_latest_valid_bar(self):
        index = pd.DatetimeIndex([
            pd.Timestamp("2026-01-01", tz="UTC"),
            pd.Timestamp("2026-01-02", tz="UTC"),
            pd.Timestamp("2026-01-02", tz="UTC"),
        ])
        raw = pd.DataFrame(
            {"Open": [10, 11, 12], "High": [11, 12, 13], "Low": [9, 10, 11],
             "Close": [10.5, 11.5, 12.5], "Volume": [100, 100, 200]},
            index=index,
        )
        result = extract_symbol_frame(raw, "AAA")
        self.assertEqual(len(result), 2)
        self.assertEqual(float(result["Close"].iloc[-1]), 12.5)

    def test_rejects_nonfinite_prices_and_negative_volume(self):
        raw = pd.DataFrame(
            {"Open": [10, float("inf"), 10], "High": [11, 12, 11],
             "Low": [9, 9, 9], "Close": [10.5, 11, 10.5],
             "Volume": [100, 100, -1]},
            index=pd.date_range("2026-01-01", periods=3, tz="UTC"),
        )
        result = extract_symbol_frame(raw, "AAA")
        self.assertEqual(len(result), 1)
        self.assertEqual(float(result["Close"].iloc[0]), 10.5)

    def test_extracts_single_ticker_frame(self):
        raw = pd.DataFrame(
            {"Open": [10] * 25, "High": [11] * 25, "Low": [9] * 25,
             "Close": [10.5] * 25, "Volume": [100] * 25},
            index=pd.date_range("2026-01-01", periods=25, tz="UTC"))
        self.assertEqual(len(extract_symbol_frame(raw, "AAA")), 25)


class BatchScanTests(unittest.TestCase):
    def test_scan_rejects_invalid_batch_size_and_delay(self):
        universe = pd.DataFrame({"ticker": ["AAA"]})
        for kwargs in ({"batch_size": 0}, {"batch_size": True},
                       {"batch_size": 1001}, {"sleep_seconds": -0.1},
                       {"sleep_seconds": float("inf")}):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    scan_market("USA", universe, downloader=Mock(), **kwargs)

    def test_scan_rejects_universe_without_ticker_column(self):
        with self.assertRaisesRegex(ValueError, "ticker column"):
            scan_market("USA", pd.DataFrame({"symbol": ["AAA"]}), downloader=Mock())

    @patch("market_coverage.cross_check_daily_close", return_value={"status": "verified"})
    def test_scan_ignores_blank_and_duplicate_tickers(self, _cross_check):
        idx = pd.DatetimeIndex([pd.Timestamp.now(tz="UTC")])
        columns = pd.MultiIndex.from_product(
            [["AAA"], ["Open", "High", "Low", "Close", "Volume"]]
        )
        raw = pd.DataFrame([[10, 11, 9, 10.5, 100]], index=idx, columns=columns)
        downloader = Mock(return_value=raw)
        universe = pd.DataFrame({"ticker": ["AAA", "", None, "AAA", "   "]})
        result, _failures = scan_market(
            "USA", universe, downloader=downloader, sleep_seconds=0,
        )
        self.assertEqual(result["attempted"], 1)
        self.assertEqual(result["fresh_quotes"], 1)
        self.assertEqual(downloader.call_count, 1)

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

    @patch("market_coverage.cross_check_daily_close", return_value={"status": "requires_api_key"})
    def test_missing_stooq_key_is_counted_separately(self, _cross_check):
        idx = pd.DatetimeIndex([pd.Timestamp.now(tz="UTC")])
        columns = pd.MultiIndex.from_product(
            [["NEW"], ["Open", "High", "Low", "Close", "Volume"]]
        )
        raw = pd.DataFrame([[10, 11, 9, 10.5, 100]], index=idx, columns=columns)
        result, _failures = scan_market(
            "USA", pd.DataFrame({"ticker": ["NEW"]}), downloader=Mock(return_value=raw),
            sleep_seconds=0,
        )
        self.assertEqual(result["secondary_source"]["requires_api_key"], 1)
        self.assertEqual(result["secondary_source"]["unavailable"], 0)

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



class CoverageStatusReportingTests(unittest.TestCase):
    def test_partial_market_scope_is_explicit_in_dashboard_snapshot(self):
        import json
        import tempfile
        from market_coverage import run

        europe = pd.DataFrame({"ticker": ["SAP.DE"]})
        europe.attrs["scope_complete"] = False
        europe.attrs["scope_error"] = "LSE and SIX not included in current venue scope"
        coverage = {
            "active_equities": 10, "fresh_quotes": 9, "coverage_pct": 90.0,
            "target_pct": 80.0, "target_met": True, "missing_quotes": 1,
            "top_candidates": [],
        }
        with tempfile.TemporaryDirectory() as directory:
            with patch("market_coverage.load_market_universes",
                       return_value=({"Europa": europe}, {"Europa": "partial"})):
                with patch("market_coverage.scan_market", return_value=(coverage, [])):
                    result = run(directory)
            with open(f"{directory}/dashboard.json", encoding="utf-8") as handle:
                dashboard = json.load(handle)
        # Europe reaches its 90% quote threshold in the verified partial
        # universe, but the overall audit must still fail when other required
        # market universes are unavailable.
        self.assertEqual(result, 2)
        self.assertFalse(dashboard["goal_met"])
        self.assertEqual(dashboard["markets"]["Europa"]["status"], "PARTIAL_SCOPE_TARGET_MET")
        self.assertEqual(dashboard["markets"]["Europa"]["target_pct"], 90.0)
        self.assertTrue(dashboard["markets"]["Europa"]["quote_target_met"])
        self.assertTrue(dashboard["markets"]["Europa"]["target_met"])
        self.assertFalse(dashboard["markets"]["Europa"]["scope_complete"])

class EuropeUniverseFallbackTests(unittest.TestCase):
    @patch("market_coverage.load_euronext_universe", side_effect=ValueError("directory unavailable"))
    @patch("market_coverage.load_xetra_universe")
    def test_xetra_fallback_is_marked_partial(self, load_xetra, _load_euronext):
        load_xetra.return_value = pd.DataFrame({"ticker": ["SAP.DE"]})
        result = load_europe_universe()
        self.assertEqual(result["ticker"].tolist(), ["SAP.DE"])
        self.assertFalse(result.attrs["scope_complete"])
        self.assertIn("Xetra-only", result.attrs["scope_error"])

    @patch("market_coverage.load_xetra_universe")
    @patch("market_coverage.load_euronext_universe")
    def test_euronext_plus_xetra_is_not_mislabeled_as_all_europe(self, load_xetra, load_euronext):
        load_euronext.return_value = pd.DataFrame({"ticker": ["ASML.AS"]})
        load_xetra.return_value = pd.DataFrame({"ticker": ["SAP.DE"]})
        result = load_europe_universe()
        self.assertEqual(set(result["ticker"]), {"ASML.AS", "SAP.DE"})
        self.assertFalse(result.attrs["scope_complete"])
        self.assertIn("not yet included", result.attrs["scope_error"])

    @patch("market_coverage.load_xetra_universe", side_effect=ValueError("Xetra source unavailable"))
    @patch("market_coverage.load_euronext_universe")
    def test_euronext_fallback_survives_xetra_outage(self, load_euronext, _load_xetra):
        load_euronext.return_value = pd.DataFrame({"ticker": ["ASML.AS"]})
        result = load_europe_universe()
        self.assertEqual(result["ticker"].tolist(), ["ASML.AS"])
        self.assertFalse(result.attrs["scope_complete"])
        self.assertIn("Euronext-only", result.attrs["scope_error"])
        self.assertIn("Xetra source unavailable", result.attrs["scope_error"])

    @patch("market_coverage.load_xetra_universe", side_effect=ValueError("Xetra source unavailable"))
    @patch("market_coverage.load_euronext_universe", side_effect=ValueError("Euronext source unavailable"))
    def test_both_european_sources_fail_with_combined_diagnostic(self, _load_euronext, _load_xetra):
        with self.assertRaisesRegex(ValueError, "Euronext.*Xetra"):
            load_europe_universe()

    def test_market_loader_surfaces_partial_scope_warning(self):
        frame = pd.DataFrame({"ticker": ["SAP.DE"]})
        frame.attrs["scope_complete"] = False
        frame.attrs["scope_error"] = "Xetra-only partial universe"
        universes, errors = load_market_universes({"Europa": lambda: frame})
        self.assertIn("Europa", universes)
        self.assertIn("Xetra-only", errors["Europa"])

class XetraParserTests(unittest.TestCase):
    def test_extracts_current_unumbered_share_row_format(self):
        html = """
        <div>Shares</div>
        <h3>029 GROUP SE INH O.N. (EUR)</h3>
        <div>ISIN: DE000A2LQ2D0</div>
        <div>CCP eligible</div>
        <div>Market: XETR</div>
        """
        rows = _parse_xetra_share_page(html)
        self.assertEqual(rows, [{"name": "029 GROUP SE INH O.N.", "isin": "DE000A2LQ2D0"}])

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


class XetraReferenceCsvTests(unittest.TestCase):
    def test_xetra_loader_uses_current_official_csv_and_filters_non_equities(self):
        from market_coverage import load_xetra_universe, XETRA_REFERENCE_CSV_URL

        headers = (
            "Product Status;Instrument Status;Instrument;ISIN;Mnemonic;"
            "MIC Code;Primary Market MIC Code;Reporting Market;Settlement Currency;Instrument Type"
        )
        records = [
            f"Active;Active;Example Company {i};DE{i:010d};EX{i};XETR;XETR;XETR;EUR;Shares"
            for i in range(500)
        ]
        records.extend([
            "Active;Active;Additional CS Company;DE0000000503;CSCO;XETR;XETR;XETR;EUR;CS",
            "Active;Active;Example ETF;IE0000000001;ETF1;XETR;XETR;XETR;EUR;ETFs",
            "Published;Active;Pending Company;DE0000000501;PEND;XETR;XETR;XETR;EUR;Shares",
            "Active;Pending deletion;Old Company;DE0000000502;OLD;XETR;XETR;XETR;EUR;Shares",
        ])
        csv_response = Mock(text=chr(10).join(["Market: XETR", "Date Last Update: 29.12.2026", headers] + records))
        csv_response.raise_for_status.return_value = None
        session = Mock()
        session.get.return_value = csv_response

        result = load_xetra_universe(session=session)

        self.assertIn("resource/blob/1528/", XETRA_REFERENCE_CSV_URL)
        self.assertEqual(len(result), 501)
        self.assertEqual(result.iloc[0]["ticker"], "EX0.DE")
        self.assertEqual(result.iloc[0]["isin"], "DE0000000000")
        self.assertFalse(result["ticker"].str.contains("ETF1|PEND|OLD").any())

    def test_xetra_loader_fails_closed_when_reference_schema_changes(self):
        from market_coverage import load_xetra_universe

        csv_response = Mock(text=chr(10).join(["Market: XETR", "Date Last Update: 29.12.2026", "Name;Code", "A;B"]))
        csv_response.raise_for_status.return_value = None
        session = Mock()
        session.get.return_value = csv_response

        with self.assertRaisesRegex(ValueError, "ISIN/Mnemonic header"):
            load_xetra_universe(session=session)


if __name__ == "__main__":
    unittest.main()


class EuronextExportTests(unittest.TestCase):
    def test_euronext_loader_parses_public_export_and_maps_market_suffixes(self):
        from market_coverage import load_euronext_universe, EURONEXT_LIST, EURONEXT_MICS

        records = ["Name,ISIN,Symbol,Market"]
        records.extend(
            f"Example Company {i},NL000000{i:04d},EX{i},Ams"
            for i in range(300)
        )
        records.append("Example ETF,IE0000000001,ETF1,Amsterdam")
        response = Mock(text=chr(10).join(["Export generated;29/12/2026", "Vertical layout", "Name;ISIN;Symbol;Market"] + [row.replace(",", ";") for row in records[1:]]))
        response.raise_for_status.return_value = None
        session = Mock()
        session.post.return_value = response

        result = load_euronext_universe(session=session)

        self.assertIn("/pd/data/stocks/download", EURONEXT_LIST)
        self.assertIn("mics=ALXB%2CALXL", EURONEXT_LIST)
        self.assertIn("display_filters=df_stocks", EURONEXT_LIST)
        self.assertIn("XMSM", EURONEXT_MICS)
        self.assertIn("MTAA", EURONEXT_MICS)
        self.assertNotIn("XDUB", EURONEXT_MICS)
        self.assertNotIn("XMIL", EURONEXT_MICS)
        self.assertNotIn("ENXB", EURONEXT_MICS)  # expired MIC
        self.assertEqual(len(result), 300)
        self.assertEqual(session.post.call_count, 1)
        multipart_data = session.post.call_args.kwargs["files"]
        request_data = {key: value[1] for key, value in multipart_data}
        self.assertEqual(len(multipart_data), len(request_data))
        self.assertIn("args[fe_type]", request_data)
        self.assertIn("args[initialLetter]", request_data)
        self.assertEqual(request_data["args[initialLetter]"], "")
        self.assertEqual(request_data["iDisplayLength"], "10000")
        self.assertEqual(result.iloc[0]["ticker"], "EX0.AS")
        self.assertEqual(result.iloc[0]["isin"], "NL0000000000")

    def test_euronext_loader_fails_closed_on_empty_or_html_export(self):
        from market_coverage import load_euronext_universe

        for payload in ("", "<html><body>blocked</body></html>"):
            with self.subTest(payload=payload):
                response = Mock(text=payload)
                response.raise_for_status.return_value = None
                session = Mock()
                session.post.return_value = response
                with self.assertRaisesRegex(ValueError, "empty or HTML"):
                    load_euronext_universe(session=session)
