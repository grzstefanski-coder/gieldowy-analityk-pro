import unittest

from trade_learning import learning_summary, review_closed_trades


class TradeLearningTests(unittest.TestCase):
    def _state(self):
        return {
            "closed_trades": [
                {"ticker": "AAPL", "market": "USA", "strategy": "BREAKOUT_20D",
                 "entry_date": "2026-01-01", "exit_date": "2026-01-03",
                 "exit_reason": "STOP", "pnl_pln": -12.5, "return_pct": -2.0},
                {"ticker": "MSFT", "market": "USA", "strategy": "BREAKOUT_20D",
                 "entry_date": "2026-01-04", "exit_date": "2026-01-08",
                 "exit_reason": "TARGET", "pnl_pln": 20.0, "return_pct": 3.0},
            ],
            "learning_log": [],
        }

    def test_reviews_winning_and_losing_trades(self):
        state = review_closed_trades(self._state())
        self.assertEqual(len(state["learning_log"]), 2)
        self.assertEqual(state["closed_trades"][0]["post_trade_review"]["outcome"], "LOSS")
        self.assertEqual(state["closed_trades"][1]["post_trade_review"]["outcome"], "WIN")
        self.assertFalse(state["learning_log"][0]["parameter_change"])

    def test_review_is_idempotent(self):
        state = review_closed_trades(self._state())
        state = review_closed_trades(state)
        self.assertEqual(len(state["learning_log"]), 2)

    def test_summary_does_not_claim_edge_from_small_sample(self):
        summary = learning_summary(review_closed_trades(self._state()))
        setup = summary["by_setup"]["BREAKOUT_20D"]
        self.assertEqual(setup["trades"], 2)
        self.assertEqual(setup["assessment"], "DESCRIPTIVE_ONLY")
        self.assertFalse(summary["automatic_parameter_changes"])

    def test_summary_marks_sufficient_sample_for_shadow_review(self):
        state = self._state()
        state["closed_trades"] = state["closed_trades"] * 3
        summary = learning_summary(review_closed_trades(state))
        self.assertEqual(summary["by_setup"]["BREAKOUT_20D"]["trades"], 6)
        self.assertEqual(summary["by_setup"]["BREAKOUT_20D"]["assessment"],
                         "ELIGIBLE_FOR_SHADOW_REVIEW")


if __name__ == "__main__":
    unittest.main(verbosity=2)
