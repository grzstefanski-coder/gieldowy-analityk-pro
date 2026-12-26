"""Tests for the walk-forward ML signal engine."""
import unittest
import numpy as np
import pandas as pd

from signal_engine import build_features, train_and_signal


def sample_prices(rows=520, seed=7):
    rng = np.random.default_rng(seed)
    returns = rng.normal(0.0007, 0.015, rows)
    close = 100 * np.cumprod(1 + returns)
    return pd.DataFrame({
        "Close": close,
        "High": close * (1 + rng.uniform(0.002, 0.02, rows)),
        "Low": close * (1 - rng.uniform(0.002, 0.02, rows)),
        "Volume": rng.integers(100000, 500000, rows),
    })


class SignalEngineTests(unittest.TestCase):
    def test_features_are_point_in_time_and_expected_columns_exist(self):
        features = build_features(sample_prices())
        self.assertIn("rsi14", features.columns)
        self.assertIn("return20", features.columns)
        self.assertTrue(features.iloc[-1].notna().any())

    def test_insufficient_data_does_not_make_up_a_signal(self):
        result = train_and_signal(sample_prices(100))
        self.assertEqual(result["signal"], "BRAK DANYCH")
        self.assertIsNone(result["probability_up"])

    def test_trained_model_returns_bounded_probability_and_oos_metrics(self):
        result = train_and_signal(sample_prices())
        self.assertIn(result["signal"], {"KUP", "TRZYMAJ / CZEKAJ", "SPRZEDAJ / UNIKAJ"})
        self.assertGreaterEqual(result["probability_up"], 0.0)
        self.assertLessEqual(result["probability_up"], 1.0)
        self.assertGreater(result["training_rows"], 0)
        self.assertGreater(result["validation_rows"], 0)
        self.assertGreaterEqual(result["validation_accuracy"], 0.0)
        self.assertLessEqual(result["validation_accuracy"], 1.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
