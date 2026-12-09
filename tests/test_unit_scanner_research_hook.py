from unittest.mock import patch

from tests.testutil import IsolatedCwdTestCase


def _make_candles(n=250):
    candles = []
    base = 100.0
    for i in range(n):
        close = base + i * 0.05
        candles.append({
            "open": close - 0.02,
            "high": close + 0.5,
            "low": close - 0.5,
            "close": close,
            "volume": 1000.0 + i,
        })
    return candles


class FakeClient:
    def get_klines(self, symbol, timeframe, limit):
        return _make_candles()


class TooShortClient:
    def get_klines(self, symbol, timeframe, limit):
        return _make_candles(n=5)  # below MIN_CANDLES


class FakeStrategyResult:
    def __init__(self):
        self.strategy_id = "fake_strategy"
        self.signal = "LONG"
        self.trend = "BULL"
        self.strength = "STRONG"
        self.confidence = 90
        self.probability = 95
        self.rr = 3.0
        self.eta = 10
        self.reason = "Fake proposal for regression testing"


class ScanSymbolResearchHookTests(IsolatedCwdTestCase):
    def test_hook_called_with_signal_status_when_strategy_produces_a_signal(self):
        import scanner
        from strategies import trend_following

        scanner.client = FakeClient()
        calls = []
        with patch.object(trend_following, "analyze", return_value=FakeStrategyResult()):
            scanner.scan_symbol("HOOK1-USDT", trust_score=50, research_hook=lambda *a: calls.append(a))

        self.assertEqual(len(calls), 1)
        symbol, status, analysis, coin = calls[0]
        self.assertEqual(symbol, "HOOK1-USDT")
        self.assertEqual(status, "signal")
        self.assertIsNotNone(analysis)
        self.assertEqual(coin["signal"], "LONG")

    def test_hook_called_with_no_signal_status_and_a_real_wait_descriptor(self):
        """The whole point of this hook: analyze() returning None (WAIT) must not
        mean research gets nothing - it should still see what calculate_score
        actually computed (real confidence/reason/trend), not a blank."""
        import scanner
        from strategies import trend_following

        scanner.client = FakeClient()
        calls = []
        with patch.object(trend_following, "analyze", return_value=None):
            result = scanner.scan_symbol("HOOK2-USDT", trust_score=50, research_hook=lambda *a: calls.append(a))

        self.assertIsNone(result)  # real scan_symbol contract unchanged
        self.assertEqual(len(calls), 1)
        symbol, status, analysis, wait_coin = calls[0]
        self.assertEqual(status, "no_signal")
        self.assertIsNotNone(analysis)
        self.assertIn(wait_coin["signal"], ("WAIT", "LONG", "SHORT"))  # real calculate_score output
        self.assertIn("confidence", wait_coin)
        self.assertIn("reason", wait_coin)

    def test_hook_called_with_insufficient_data_status_when_history_too_short(self):
        import scanner

        scanner.client = TooShortClient()
        calls = []
        result = scanner.scan_symbol("HOOK3-USDT", trust_score=50, research_hook=lambda *a: calls.append(a))

        self.assertIsNone(result)
        self.assertEqual(len(calls), 1)
        symbol, status, analysis, coin = calls[0]
        self.assertEqual(status, "insufficient_data")
        self.assertIsNone(analysis)
        self.assertIsNone(coin)

    def test_omitting_hook_changes_nothing(self):
        import scanner
        from strategies import trend_following

        scanner.client = FakeClient()
        with patch.object(trend_following, "analyze", return_value=FakeStrategyResult()):
            result = scanner.scan_symbol("HOOK4-USDT", trust_score=50)

        self.assertIsNotNone(result)
        self.assertEqual(result["signal"], "LONG")

    def test_hook_exception_does_not_propagate_or_change_return_value(self):
        import scanner
        from strategies import trend_following

        scanner.client = FakeClient()

        def bad_hook(*args):
            raise RuntimeError("boom")

        with patch.object(trend_following, "analyze", return_value=FakeStrategyResult()):
            result = scanner.scan_symbol("HOOK5-USDT", trust_score=50, research_hook=bad_hook)

        self.assertIsNotNone(result)
        self.assertEqual(result["signal"], "LONG")

    def test_scan_still_returns_only_signal_coins_when_hook_passed(self):
        """scan()'s own external contract (only LONG/SHORT results) must be
        unaffected by the hook firing for WAIT/insufficient-data symbols too."""
        import scanner
        from strategies import trend_following

        scanner.client = FakeClient()
        scanner.get_tradeable_symbols = lambda exchange_client=None: ["HOOK6-USDT"]
        seen_statuses = []

        with patch.object(trend_following, "analyze", return_value=FakeStrategyResult()):
            results = scanner.scan(research_hook=lambda symbol, status, analysis, coin: seen_statuses.append(status))

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["signal"], "LONG")
        self.assertEqual(seen_statuses, ["signal"])


if __name__ == "__main__":
    import unittest
    unittest.main()
