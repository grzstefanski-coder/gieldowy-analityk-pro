"""Smoke test interfejsu Streamlit z wyłączonym pobieraniem danych z internetu."""
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd
from streamlit.testing.v1 import AppTest


class StreamlitSmokeTests(unittest.TestCase):
    def test_application_renders_without_secrets_or_market_data(self):
        # CI sprawdza sam interfejs i przepływ startowy; nie używa prawdziwego API.
        with patch("yfinance.download", return_value=pd.DataFrame()):
            app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=30).run()
        self.assertEqual(len(app.exception), 0, [str(item.value) for item in app.exception])
        self.assertTrue(any("Giełdowy Analityk PRO" in item.value for item in app.title))
        tab_labels = [item.label for item in app.tabs]
        self.assertIn("Analiza spółki", tab_labels)
        self.assertIn("Portfel testowy", tab_labels)
        self.assertIn("Skaner rynku", tab_labels)
        self.assertIn("Dziennik prognoz", tab_labels)
        self.assertIn("Sygnały ML", tab_labels)


if __name__ == "__main__":
    unittest.main(verbosity=2)
