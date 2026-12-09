from unittest.mock import patch

from tests.testutil import IsolatedCwdTestCase

# The exact key set main.py/ai.py/telegram_bot.py/demo_engine.py/signal_manager.py
# depend on directly (see the 2026-08-06 multi-strategy refactor plan) - this is the
# compatibility contract scan_symbol's output must never silently drop a key from.
EXPECTED_KEYS = {
    "symbol", "signal", "trend", "strength", "confidence", "probability",
    "trust_score", "trust_adjustment", "price", "entry", "entry_min", "entry_max",
    "sl", "tp1", "tp2", "tp3", "tp4", "rr", "eta", "rsi", "atr", "volume",
    "vol_ma20", "volume_ratio", "volatility", "open_interest", "manipulation_risk",
    "body_to_range", "wick_to_range", "jump_percent", "reason",
}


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


class ScanSymbolOutputContractTests(IsolatedCwdTestCase):
    def test_output_dict_has_every_key_downstream_code_depends_on(self):
        import scanner
        from strategies import trend_following

        scanner.client = FakeClient()
        with patch.object(trend_following, "analyze", return_value=FakeStrategyResult()):
            result = scanner.scan_symbol("REG-USDT", trust_score=50)

        self.assertIsNotNone(result)
        missing = EXPECTED_KEYS - set(result.keys())
        self.assertEqual(missing, set(), f"scan_symbol dropped keys downstream code depends on: {missing}")

        self.assertEqual(result["signal"], "LONG")
        self.assertIsInstance(result["confidence"], int)
        self.assertIsInstance(result["rr"], float)
        self.assertIsInstance(result["reason"], str)

    def test_output_additively_carries_strategy_id_and_market_regime(self):
        import scanner
        from strategies import trend_following

        scanner.client = FakeClient()
        with patch.object(trend_following, "analyze", return_value=FakeStrategyResult()):
            result = scanner.scan_symbol("REG2-USDT", trust_score=50)

        self.assertEqual(result["strategy_id"], "fake_strategy")
        self.assertIn(result["market_regime"], (
            "TREND_UP", "TREND_DOWN", "RANGE", "BREAKOUT", "HIGH_VOLATILITY", "LOW_VOLATILITY",
        ))
        # 2026-08-08 entry-quality Phase 1: ema_trend was computed in
        # gather_coin_analysis but dropped before scan_symbol's return dict - now
        # threaded through so it can be captured in the open-time entry_snapshot.
        self.assertIn(result["ema_trend"], ("BULL", "BEAR", "SIDE"))
        # 2026-08-08 Positive Pattern Learning slice - cheap derived fields for
        # the widened entry_snapshot.
        self.assertIsInstance(result["distance_to_ema20_pct"], float)
        self.assertTrue(
            result["range_position_pct"] is None or isinstance(result["range_position_pct"], float)
        )
        if result["range_position_pct"] is not None:
            self.assertGreaterEqual(result["range_position_pct"], 0.0)
            self.assertLessEqual(result["range_position_pct"], 100.0)

    def test_no_strategy_proposal_returns_none(self):
        import scanner
        from strategies import trend_following

        scanner.client = FakeClient()
        with patch.object(trend_following, "analyze", return_value=None):
            result = scanner.scan_symbol("REG3-USDT", trust_score=50)

        self.assertIsNone(result)


if __name__ == "__main__":
    import unittest
    unittest.main()
