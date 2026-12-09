from unittest.mock import patch

from tests.testutil import IsolatedCwdTestCase


class MemoryScoreTests(IsolatedCwdTestCase):
    """main._memory_score - ported from ai.py's old _experience_score (2026-08-07
    single-source-of-truth rewrite: CoinMemory only feeds the one Final Score now,
    it no longer makes its own independent approve/reject call)."""

    def test_low_sample_gives_neutral_no_contribution(self):
        import main

        score = main._memory_score({
            "symbol": "NEW-USDT", "trust_score": 50,
            "memory_insights": {"known": False, "summary": "no history"},
        })
        self.assertEqual(score, 0.0)

    def test_poor_historical_expectancy_is_a_strong_penalty_not_a_veto(self):
        # The old _experience_score hard-rejected this case outright - now it's just a
        # large negative contribution, same as every other module (no independent veto).
        import main

        score = main._memory_score({
            "symbol": "BAD-USDT", "trust_score": 25, "manipulation_risk": 10,
            "memory_insights": {
                "known": True, "realized_events": 15, "win_rate": 20.0,
                "sl_hit_rate_pct": 65.0, "tp2_hit_rate_pct": 0.0, "behavior_tags": [],
            },
        })
        self.assertLess(score, -10.0)

    def test_strong_history_gives_positive_contribution(self):
        import main

        score = main._memory_score({
            "symbol": "GOOD-USDT", "trust_score": 80, "manipulation_risk": 5,
            "memory_insights": {
                "known": True, "realized_events": 20, "win_rate": 65.0,
                "sl_hit_rate_pct": 20.0, "tp2_hit_rate_pct": 45.0, "behavior_tags": [],
            },
        })
        self.assertGreater(score, 0.0)

    def test_manipulative_tag_with_high_current_risk_is_penalized(self):
        import main

        score = main._memory_score({
            "symbol": "MANIP-USDT", "trust_score": 60, "manipulation_risk": 70,
            "memory_insights": {
                "known": True, "realized_events": 10, "win_rate": 50.0,
                "sl_hit_rate_pct": 40.0, "tp2_hit_rate_pct": 20.0,
                "behavior_tags": ["маніпулятивна"],
            },
        })
        self.assertLess(score, 0.0)


class ConsultFinalScoreTests(IsolatedCwdTestCase):
    """ai.consult_final_score - the AI consultant that replaced evaluate_signal_with_ai.
    Never re-derives its own score; only reviews the already-formed Final Score and
    returns a small deterministic delta, with a hard veto reserved for genuinely
    critical problems."""

    def _coin(self, **overrides):
        coin = {"symbol": "BTC-USDT", "signal": "LONG", "reason": "EMA Trend, RSI"}
        coin.update(overrides)
        return coin

    def _final_score_result(self):
        return {"score": 82.0, "components": {"confidence": 21.0, "rr": 7.0}}

    def test_provider_disabled_returns_neutral_delta_not_a_block(self):
        import ai

        with patch.object(ai, "_get_active_settings", return_value={"enabled": False, "api_key": "", "provider": "openrouter", "model": "-"}):
            result = ai.consult_final_score(self._coin(), self._final_score_result())

        self.assertEqual(result["delta"], 0.0)
        self.assertFalse(result["critical_veto"])

    def test_provider_error_fails_open_with_neutral_delta(self):
        import ai

        with patch.object(ai, "_get_active_settings", return_value={"enabled": True, "api_key": "k", "provider": "openrouter", "model": "m"}), \
             patch.object(ai, "_provider_json_response", side_effect=RuntimeError("boom")):
            result = ai.consult_final_score(self._coin(), self._final_score_result())

        self.assertEqual(result["delta"], 0.0)
        self.assertFalse(result["critical_veto"])

    def test_verdict_maps_to_deterministic_delta(self):
        import ai

        with patch.object(ai, "_get_active_settings", return_value={"enabled": True, "api_key": "k", "provider": "openrouter", "model": "m"}), \
             patch.object(ai, "_provider_json_response", return_value={"verdict": "strong_approval", "explanation": "clean structure", "critical_veto": False}):
            result = ai.consult_final_score(self._coin(), self._final_score_result())

        self.assertEqual(result["delta"], 8.0)
        self.assertEqual(result["verdict"], "strong_approval")
        self.assertFalse(result["critical_veto"])

    def test_dangerous_verdict_is_a_negative_delta_not_a_veto(self):
        import ai

        with patch.object(ai, "_get_active_settings", return_value={"enabled": True, "api_key": "k", "provider": "openrouter", "model": "m"}), \
             patch.object(ai, "_provider_json_response", return_value={"verdict": "dangerous", "explanation": "weak structure", "critical_veto": False}):
            result = ai.consult_final_score(self._coin(), self._final_score_result())

        self.assertEqual(result["delta"], -10.0)
        self.assertFalse(result["critical_veto"])

    def test_critical_veto_is_independent_of_verdict(self):
        import ai

        with patch.object(ai, "_get_active_settings", return_value={"enabled": True, "api_key": "k", "provider": "openrouter", "model": "m"}), \
             patch.object(ai, "_provider_json_response", return_value={"verdict": "good", "explanation": "but data looks stale", "critical_veto": True}):
            result = ai.consult_final_score(self._coin(), self._final_score_result())

        self.assertTrue(result["critical_veto"])

    def test_unknown_verdict_defaults_to_neutral(self):
        import ai

        with patch.object(ai, "_get_active_settings", return_value={"enabled": True, "api_key": "k", "provider": "openrouter", "model": "m"}), \
             patch.object(ai, "_provider_json_response", return_value={"verdict": "not_a_real_verdict", "explanation": "", "critical_veto": False}):
            result = ai.consult_final_score(self._coin(), self._final_score_result())

        self.assertEqual(result["delta"], 0.0)


class SelectSignalsWithAiFinalScoreTests(IsolatedCwdTestCase):
    """select_signals_with_ai (the AI_PORTFOLIO_GATE) - 2026-08-07: this sibling of
    consult_final_score never got the same FinalScore treatment in the two previous
    single-source-of-truth rewrites. Its prompt still said "confidence>=58" and its
    payload sent raw confidence/rr/volume_ratio instead of final_score/score_components
    - the confirmed, literal source of the "AI still rejects citing low Confidence"
    complaint, since main.py now computes FinalScore for every coin before this is
    called (2026-08-07 reorder)."""

    def _candidate(self, **overrides):
        coin = {
            "symbol": "BTC-USDT", "signal": "LONG", "reason": "EMA Trend",
            "final_score": 62.5, "score_components": {"confidence": 20.0, "rr": 7.0},
            "market_regime": "TREND_UP", "trust_score": 55,
        }
        coin.update(overrides)
        return coin

    def test_payload_carries_final_score_not_raw_confidence(self):
        import ai

        captured = {}

        def _capture(payload, **kwargs):
            captured.update(payload)
            return {"selected": [], "global_reason": "none good enough"}

        with patch.object(ai, "_get_active_settings", return_value={"enabled": True, "api_key": "k", "provider": "openrouter", "model": "m"}), \
             patch.object(ai, "_provider_json_response", side_effect=_capture):
            ai.select_signals_with_ai([self._candidate()], max_to_pick=2)

        candidate_payload = captured["candidates"][0]
        self.assertEqual(candidate_payload["final_score"], 62.5)
        self.assertIn("score_components", candidate_payload)
        self.assertNotIn("confidence", candidate_payload)
        self.assertNotIn("rr", candidate_payload)

    def test_prompt_no_longer_has_a_confidence_floor(self):
        import ai

        captured = {}

        def _capture(payload, **kwargs):
            captured.update(payload)
            return {"selected": [], "global_reason": "none good enough"}

        with patch.object(ai, "_get_active_settings", return_value={"enabled": True, "api_key": "k", "provider": "openrouter", "model": "m"}), \
             patch.object(ai, "_provider_json_response", side_effect=_capture):
            ai.select_signals_with_ai([self._candidate()], max_to_pick=2)

        full_text = str(captured.get("task", "")) + " ".join(captured.get("requirements") or [])
        self.assertNotIn("confidence>=", full_text)


if __name__ == "__main__":
    import unittest
    unittest.main()
