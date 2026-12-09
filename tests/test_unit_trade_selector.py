from unittest.mock import patch

import pandas as pd

from tests.testutil import IsolatedCwdTestCase


def _df():
    return pd.DataFrame({
        "high": [101 + i * 0.1 for i in range(30)],
        "low": [99 + i * 0.1 for i in range(30)],
    })


def _analysis(**overrides):
    base = {
        "symbol": "SEL-USDT",
        "price": 100.0,
        "atr_raw": 2.0,
        "atr_percent": 1.5,
        "volume_ratio": 1.0,
        "manipulation_risk": 0,
        "trust_score": 50,
        "market_regime": "TREND_UP",
    }
    base.update(overrides)
    return base


class _FakeResult:
    def __init__(self, strategy_id, signal="LONG", confidence=60, rr=2.5, reason="Fake reason"):
        self.strategy_id = strategy_id
        self.signal = signal
        self.trend = "BULL"
        self.strength = "MEDIUM"
        self.confidence = confidence
        self.probability = confidence + 5
        self.rr = rr
        self.eta = 5
        self.reason = reason


class SelectTests(IsolatedCwdTestCase):
    def test_no_proposals_returns_none(self):
        import trade_selector
        from strategies import trend_following

        with patch.object(trend_following, "analyze", return_value=None):
            winner = trade_selector.select(_df(), _analysis())

        self.assertIsNone(winner)

    def test_manipulation_risk_no_longer_vetoes_or_touches_confidence(self):
        """2026-08-07: manipulation_risk already has its own dedicated FinalScore
        component (main._manipulation_penalty) - the old hard veto here bypassed
        FinalScore entirely, and the old confidence penalty double-counted the same
        factor. Neither happens anymore; a critical case is caught downstream by
        consult_final_score's critical_veto instead."""
        import trade_selector
        from strategies import trend_following

        with patch.object(trend_following, "analyze", return_value=_FakeResult("trend_following", confidence=90)):
            winner = trade_selector.select(_df(), _analysis(manipulation_risk=95))

        self.assertIsNotNone(winner)
        self.assertEqual(winner["confidence"], 90)

    def test_trust_score_no_longer_touches_confidence(self):
        """2026-08-07: trust_score already has its own dedicated FinalScore
        component (main._trust_score_component) - applying it to confidence here
        too double-counted the same factor. trust_adjustment is still computed and
        returned (informational only) but no longer changes confidence."""
        import trade_selector
        from strategies import trend_following

        with patch.object(trend_following, "analyze", return_value=_FakeResult("trend_following", confidence=60)):
            high_trust = trade_selector.select(_df(), _analysis(trust_score=90))
            low_trust = trade_selector.select(_df(), _analysis(trust_score=30))

        self.assertEqual(high_trust["trust_adjustment"], 5)
        self.assertEqual(low_trust["trust_adjustment"], -10)
        self.assertEqual(high_trust["confidence"], 60)
        self.assertEqual(low_trust["confidence"], 60)
        self.assertNotIn("Trust adj", high_trust["reason"])

    def test_ai_strategic_adjustment_is_labeled_on_the_result(self):
        """2026-08-07: the AI strategic-review confidence nudge used to be invisible
        to FinalScore's diagnostic logging - now it's a labeled field on its own."""
        import trade_selector
        from strategies import trend_following

        with patch.object(trend_following, "analyze", return_value=_FakeResult("trend_following", confidence=60, reason="EMA Trend")), \
             patch.object(trade_selector, "get_ai_recommendations", return_value={
                 "indicator_weight_adjustments": {"EMA Trend": 7},
             }):
            winner = trade_selector.select(_df(), _analysis())

        self.assertEqual(winner["ai_strategic_adjustment"], 7.0)
        self.assertEqual(winner["confidence"], 67)

    def test_ai_indicator_weight_adjustment_applied(self):
        import trade_selector
        from strategies import trend_following

        fake_result = _FakeResult("trend_following", confidence=60, reason="EMA Trend, Breakout")
        with patch.object(trend_following, "analyze", return_value=fake_result), \
             patch.object(trade_selector, "get_ai_recommendations", return_value={
                 "indicator_weight_adjustments": {"EMA Trend": 7},
             }):
            winner = trade_selector.select(_df(), _analysis())

        self.assertIn("AI review adj", winner["reason"])

    def test_risky_symbol_penalty_applied(self):
        import trade_selector
        from strategies import trend_following

        with patch.object(trend_following, "analyze", return_value=_FakeResult("trend_following", confidence=80)), \
             patch.object(trade_selector, "get_ai_recommendations", return_value={
                 "risky_symbols": ["SEL-USDT"],
             }):
            winner = trade_selector.select(_df(), _analysis())

        self.assertIn("AI review adj", winner["reason"])
        self.assertLess(winner["confidence"], 80)

    def test_strategy_weight_adjustment_applies_to_the_only_strategy(self):
        """strategy_weight_adjustments is generic (keyed by whatever strategy_id
        appears) and stays wired up even with a single strategy - the periodic AI
        review can still nudge Trend Following's own confidence based on its
        recent profit_factor/expectancy trend."""
        import trade_selector
        from strategies import trend_following

        with patch.object(trend_following, "analyze", return_value=_FakeResult("trend_following", confidence=70)), \
             patch.object(trade_selector, "get_ai_recommendations", return_value={
                 "strategy_weight_adjustments": {"trend_following": -10},
             }):
            winner = trade_selector.select(_df(), _analysis())

        self.assertEqual(winner["confidence"], 60)

    def test_final_result_carries_strategy_id_and_market_regime(self):
        import trade_selector
        from strategies import trend_following

        with patch.object(trend_following, "analyze", return_value=_FakeResult("trend_following", confidence=70)):
            winner = trade_selector.select(_df(), _analysis(market_regime="BREAKOUT"))

        self.assertEqual(winner["strategy_id"], "trend_following")
        self.assertEqual(winner["market_regime"], "BREAKOUT")


if __name__ == "__main__":
    import unittest
    unittest.main()
