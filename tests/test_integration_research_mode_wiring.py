from unittest.mock import patch

from tests.testutil import IsolatedCwdTestCase


class RunResearchModeCycleTests(IsolatedCwdTestCase):
    def test_calls_observe_cycle_when_enabled(self):
        import main

        coins = [{"symbol": "BTC-USDT", "price": 100.0, "signal": "LONG", "reason": "EMA Trend"}]
        with patch.object(main, "RESEARCH_MODE_ENABLED", True), \
             patch.object(main.research_mode, "observe_cycle", return_value={"resolved": 0}) as mock_observe:
            result = main._run_research_mode_cycle(coins, 85.0, 65.0, 55.0)

        mock_observe.assert_called_once_with(coins, 85.0, 65.0, 55.0)
        self.assertEqual(result, {"resolved": 0})

    def test_does_nothing_when_disabled(self):
        import main

        with patch.object(main, "RESEARCH_MODE_ENABLED", False), \
             patch.object(main.research_mode, "observe_cycle") as mock_observe:
            result = main._run_research_mode_cycle([])

        mock_observe.assert_not_called()
        self.assertIsNone(result)

    def test_exception_inside_research_mode_never_propagates(self):
        """Research Mode is additive-only - a bug in it must never take down the
        live scan/trade-decision loop it's bolted onto."""
        import main

        with patch.object(main, "RESEARCH_MODE_ENABLED", True), \
             patch.object(main.research_mode, "observe_cycle", side_effect=RuntimeError("boom")):
            result = main._run_research_mode_cycle([{"symbol": "X-USDT"}])

        self.assertIsNone(result)

    def test_real_observe_cycle_runs_end_to_end_through_main(self):
        """No mocking of research_mode itself - exercises the real snapshot/event/
        knowledge-base path through main.py's own entry point."""
        import main

        coins = [{
            "symbol": "BTC-USDT", "price": 65000.0, "signal": "LONG",
            "reason": "EMA Trend, RSI", "market_regime": "TREND_UP",
        }]
        with patch.object(main, "RESEARCH_MODE_ENABLED", True):
            result = main._run_research_mode_cycle(coins)

        self.assertEqual(result["observed_this_cycle"], 1)
        import research_mode
        self.assertEqual(len(research_mode._load_pending()), 1)


if __name__ == "__main__":
    import unittest
    unittest.main()
