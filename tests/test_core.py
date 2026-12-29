"""Testy logiki Giełdowego Analityka PRO bez uruchamiania interfejsu Streamlit."""
import ast
import unittest
from pathlib import Path

import pandas as pd

APP_SOURCE = Path(__file__).resolve().parents[1] / "app.py"
TREE = ast.parse(APP_SOURCE.read_text(encoding="utf-8"))


def load_pure_function(name):
    """Ładuje wyłącznie wskazaną funkcję z app.py, bez efektów ubocznych UI."""
    node = next(
        (item for item in TREE.body if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and item.name == name),
        None,
    )
    if node is None:
        raise AssertionError(f"Nie znaleziono funkcji {name} w app.py")
    namespace = {"pd": pd, "STARTING_CASH": 2000.0}
    # learning_profile calls wilson_lower_bound; load that pure helper into
    # the isolated namespace as well, without importing/running Streamlit UI.
    nodes = [node]
    if name == "learning_profile":
        dependency = next(
            (item for item in TREE.body
             if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))
             and item.name == "wilson_lower_bound"),
            None,
        )
        if dependency is None:
            raise AssertionError("Nie znaleziono funkcji wilson_lower_bound w app.py")
        nodes.insert(0, dependency)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(APP_SOURCE), "exec"), namespace)
    return namespace[name]


assess = load_pure_function("assess")
risk_snapshot = load_pure_function("risk_snapshot")
learning_profile = load_pure_function("learning_profile")
wilson_lower_bound = load_pure_function("wilson_lower_bound")
holdings_from_trades = load_pure_function("holdings_from_trades")
quote_currency_for_ticker = load_pure_function("quote_currency_for_ticker")


class TechnicalAnalysisTests(unittest.TestCase):
    def test_assess_returns_neutral_for_insufficient_history(self):
        label, score, explanation = assess(pd.DataFrame())
        self.assertEqual(label, "Brak danych")
        self.assertEqual(score, 0)
        self.assertTrue(explanation)

    def test_assess_scores_positive_trend(self):
        data = pd.DataFrame([{
            "Close": 110.0, "SMA20": 105.0, "SMA50": 100.0, "RSI14": 60.0
        }] * 55)
        label, score, _ = assess(data)
        self.assertEqual(score, 3)
        self.assertEqual(label, "Pozytywny układ techniczny")


class RiskTests(unittest.TestCase):
    def test_risk_snapshot_handles_missing_high_low(self):
        data = pd.DataFrame({"Close": range(100, 130)})
        self.assertEqual(risk_snapshot(data, 129.0), {})

    def test_risk_snapshot_returns_positive_atr_and_position(self):
        close = list(range(100, 130))
        data = pd.DataFrame({
            "Close": close,
            "High": [value + 2 for value in close],
            "Low": [value - 2 for value in close],
        })
        result = risk_snapshot(data, 129.0)
        self.assertGreater(result["ATR"], 0)
        self.assertGreater(result["Wielkość pozycji"], 0)
        self.assertGreater(result["Cel"], 129.0)
        self.assertLess(result["Stop"], 129.0)


class ForecastStatisticsTests(unittest.TestCase):
    def test_wilson_lower_bound_is_conservative_for_small_perfect_sample(self):
        lower = wilson_lower_bound(3, 3)
        self.assertIsNotNone(lower)
        self.assertGreater(lower, 0)
        self.assertLess(lower, 100)
        self.assertAlmostEqual(lower, 43.85, places=1)

    def test_wilson_lower_bound_increases_with_sample_at_same_accuracy(self):
        self.assertGreater(wilson_lower_bound(30, 40), wilson_lower_bound(3, 4))

    def test_wilson_lower_bound_rejects_invalid_counts(self):
        self.assertIsNone(wilson_lower_bound(0, 0))
        self.assertIsNone(wilson_lower_bound(4, 3))
        self.assertIsNone(wilson_lower_bound(-1, 3))


class PortfolioAndLearningTests(unittest.TestCase):
    def test_holdings_net_buy_and_sell(self):
        trades = [
            {"ticker": "PKN.WA", "side": "BUY", "quantity": 5},
            {"ticker": "PKN.WA", "side": "SELL", "quantity": 2},
            {"ticker": "AAPL", "side": "BUY", "quantity": 1},
        ]
        self.assertEqual(holdings_from_trades(trades), {"PKN.WA": 3.0, "AAPL": 1.0})

    def test_learning_profile_waits_for_three_closed_forecasts(self):
        forecasts = [
            {"ticker": "PKN.WA", "status": "Trafna"},
            {"ticker": "PKN.WA", "status": "Nietrafna"},
        ]
        profile = learning_profile(forecasts, "PKN.WA")
        self.assertEqual(profile["count"], 2)
        self.assertIsNone(profile["accuracy"])
        self.assertEqual(profile["adjustment"], 0)

    def test_learning_profile_does_not_adjust_after_three_forecasts(self):
        forecasts = [{"ticker": "PKN.WA", "status": "Trafna"}] * 3
        profile = learning_profile(forecasts, "PKN.WA")
        self.assertEqual(profile["count"], 3)
        self.assertEqual(profile["accuracy"], 100.0)
        self.assertEqual(profile["adjustment"], 0)

    def test_learning_profile_requires_statistical_evidence_for_adjustment(self):
        successful = [{"ticker": "PKN.WA", "status": "Trafna"}] * 20
        unsuccessful = [{"ticker": "PKN.WA", "status": "Nietrafna"}] * 20
        self.assertEqual(learning_profile(successful, "PKN.WA")["adjustment"], 1)
        self.assertEqual(learning_profile(unsuccessful, "PKN.WA")["adjustment"], -1)

    def test_learning_profile_keeps_adjustment_neutral_for_uncertain_sample(self):
        forecasts = (
            [{"ticker": "PKN.WA", "status": "Trafna"}] * 12
            + [{"ticker": "PKN.WA", "status": "Nietrafna"}] * 8
        )
        self.assertEqual(learning_profile(forecasts, "PKN.WA")["adjustment"], 0)


class ApplicationStructureTests(unittest.TestCase):
    def test_numpy_alias_is_imported_when_used(self):
        imported_aliases = {
            alias.asname or alias.name.split(".")[0]
            for node in TREE.body if isinstance(node, ast.Import)
            for alias in node.names
        }
        used_names = {node.id for node in ast.walk(TREE) if isinstance(node, ast.Name)}
        self.assertTrue("np" not in used_names or "np" in imported_aliases)

    def test_default_paper_capital_matches_project_plan(self):
        source = APP_SOURCE.read_text(encoding="utf-8")
        self.assertIn("STARTING_CASH = 2000.0", source)
        self.assertIn("Kapitał początkowy: 2 000,00 PLN.", source)
        self.assertNotIn("Kapitał początkowy: 2 200,00 PLN.", source)
        self.assertNotIn("ryzyko 1% z 2 200 zł", source)
        self.assertNotIn("value=2200.0, step=100.0, key=\"bt_portfolio_cash\"", source)

    def test_persistent_storage_functions_exist(self):
        names = {
            item.name for item in TREE.body
            if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))
        }
        self.assertTrue({"load_state", "save_state", "load_portfolio", "save_portfolio",
                         "load_forecasts", "save_forecasts"}.issubset(names))

    def test_secrets_are_read_from_streamlit_configuration(self):
        source = APP_SOURCE.read_text(encoding="utf-8")
        self.assertIn('st.secrets.get("SUPABASE_URL"', source)
        self.assertIn('st.secrets.get("SUPABASE_SECRET_KEY"', source)
        self.assertNotIn("sb_secret_", source)


if __name__ == "__main__":
    unittest.main(verbosity=2)

class CurrencyMappingTests(unittest.TestCase):
    def test_all_supported_project_suffixes_map_to_quote_currency(self):
        cases = {
            "PKN.WA": "PLN", "AAPL": "USD", "8031.T": "JPY",
            "SAP.DE": "EUR", "ASML.AS": "EUR", "MC.PA": "EUR",
            "BPOST.BR": "EUR", "EDP.LS": "EUR", "RYA.IR": "EUR",
            "ENI.MI": "EUR", "EQNR.OL": "NOK", "HSBA.L": "GBP",
            "NESN.SW": "CHF",
        }
        for ticker, expected in cases.items():
            with self.subTest(ticker=ticker):
                self.assertEqual(quote_currency_for_ticker(ticker), expected)

    def test_missing_or_unknown_ticker_does_not_guess_usd(self):
        for ticker in (None, "", "   ", "UNKNOWN.XY"):
            with self.subTest(ticker=ticker):
                self.assertIsNone(quote_currency_for_ticker(ticker))

