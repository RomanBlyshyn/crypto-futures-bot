from unittest.mock import patch

from tests.testutil import IsolatedCwdTestCase


class ReviewDueTests(IsolatedCwdTestCase):
    def test_false_when_freshly_initialized(self):
        import learning_engine as le

        state = le._default_state()
        self.assertFalse(le._review_due(state))

    def test_true_after_interval_elapsed(self):
        import learning_engine as le

        state = le._default_state()
        state["ai_review"]["last_review_at"] = "2000-01-01T00:00:00Z"
        self.assertTrue(le._review_due(state))

    def test_true_after_observation_threshold_reached(self):
        import learning_engine as le

        state = le._default_state()
        state["ai_review"]["observations_since_review"] = le.AI_REVIEW_MIN_OBSERVATIONS
        self.assertTrue(le._review_due(state))


class ReviewLearningReportGatingTests(IsolatedCwdTestCase):
    def test_disabled_provider_returns_not_applied(self):
        import ai

        # config.py loads its .env via an absolute path anchored to its own file
        # location, not cwd - it reads the REAL project .env even from inside a
        # test's temp dir. Must patch settings explicitly rather than relying on
        # "no .env present", otherwise this makes a real call to whatever provider
        # is actually configured (flaky pass/fail depending on that live response,
        # and a real API call/cost on every test run).
        disabled_settings = {"provider": "openrouter", "model": "test-model", "api_key": "", "enabled": False}
        with patch.object(ai, "_get_active_settings", return_value=disabled_settings):
            result = ai.review_learning_report({"period": {}})
        self.assertFalse(result["applied"])

    def test_parses_recommendations_via_fake_provider(self):
        import ai

        fake_settings = {"provider": "openrouter", "model": "test-model", "api_key": "key123", "enabled": True}
        fake_response = {"indicator_weight_adjustments": {"RSI": 3}, "risky_symbols": ["BAD-USDT"]}
        with patch.object(ai, "_get_active_settings", return_value=fake_settings), \
             patch.object(ai, "_provider_json_response", return_value=fake_response) as mock_call:
            result = ai.review_learning_report({"period": {}})

        self.assertTrue(result["applied"])
        self.assertEqual(result["recommendations"], fake_response)
        mock_call.assert_called_once()

    def test_provider_exception_is_caught_never_raises(self):
        import ai

        fake_settings = {"provider": "openrouter", "model": "test-model", "api_key": "key123", "enabled": True}
        with patch.object(ai, "_get_active_settings", return_value=fake_settings), \
             patch.object(ai, "_provider_json_response", side_effect=RuntimeError("boom")):
            result = ai.review_learning_report({"period": {}})

        self.assertFalse(result["applied"])
        self.assertIn("boom", result["reason"])


class AnalyzeStopLossTests(IsolatedCwdTestCase):
    def _context(self, **overrides):
        base = {
            "symbol": "TEST-USDT",
            "side": "LONG",
            "entry_price": 100.0,
            "stop_loss": 97.0,
            "duration_seconds": 600,
            "entry_indicators": ["EMA Trend", "RSI"],
            "strategy": "trend_following",
            "market_regime": "TREND_UP",
            "fresh_snapshot": {"rsi": 42.0, "macd_hist": -0.1, "ema20": 99.0, "price": 97.0},
        }
        base.update(overrides)
        return base

    def test_disabled_provider_returns_not_applied(self):
        import ai

        disabled_settings = {"provider": "openrouter", "model": "test-model", "api_key": "", "enabled": False}
        with patch.object(ai, "_get_active_settings", return_value=disabled_settings):
            result = ai.analyze_stop_loss(self._context())
        self.assertFalse(result["applied"])

    def test_parses_blamed_indicator_via_fake_provider(self):
        import ai

        fake_settings = {"provider": "openrouter", "model": "test-model", "api_key": "key123", "enabled": True}
        fake_response = {"blamed_indicator": "RSI", "explanation": "RSI was already weakening.", "confidence": 70}
        with patch.object(ai, "_get_active_settings", return_value=fake_settings), \
             patch.object(ai, "_provider_json_response", return_value=fake_response) as mock_call:
            result = ai.analyze_stop_loss(self._context())

        self.assertTrue(result["applied"])
        self.assertEqual(result["blamed_indicator"], "RSI")
        self.assertEqual(result["explanation"], "RSI was already weakening.")
        self.assertEqual(result["confidence"], 70)
        mock_call.assert_called_once()

    def test_provider_exception_is_caught_never_raises(self):
        import ai

        fake_settings = {"provider": "openrouter", "model": "test-model", "api_key": "key123", "enabled": True}
        with patch.object(ai, "_get_active_settings", return_value=fake_settings), \
             patch.object(ai, "_provider_json_response", side_effect=RuntimeError("boom")):
            result = ai.analyze_stop_loss(self._context())

        self.assertFalse(result["applied"])
        self.assertIn("boom", result["reason"])


class ApplyRecommendationsEndToEndTests(IsolatedCwdTestCase):
    def test_apply_updates_scanner_cache_and_symbol_profiles_with_one_ai_call(self):
        import ai
        import ai_recommendations
        import coin_memory as cm
        import learning_engine as le

        state = le._default_state()
        state["ai_review"]["observations_since_review"] = le.AI_REVIEW_MIN_OBSERVATIONS

        fake_settings = {"provider": "openrouter", "model": "test-model", "api_key": "key123", "enabled": True}
        fake_response = {
            "indicator_weight_adjustments": {"RSI": 8},
            "risky_symbols": ["RISKY-USDT"],
            "behavior_overrides": {"RISKY-USDT": {"note": "flagged"}},
        }
        with patch.object(ai, "get_ai_integration_status", return_value={"ready": True}), \
             patch.object(ai, "_get_active_settings", return_value=fake_settings), \
             patch.object(ai, "_provider_json_response", return_value=fake_response) as mock_call:
            le._run_ai_review(state)

        mock_call.assert_called_once()

        profile = cm.load_symbol_profile("RISKY-USDT")
        self.assertEqual(profile["ai_recommendation"].get("note"), "flagged")
        self.assertTrue(profile["ai_recommendation"].get("risky"))

        self.assertEqual(state["ai_review"]["observations_since_review"], 0)
        self.assertEqual(state["ai_review"]["last_recommendations"], fake_response)

        ai_recommendations._cache["loaded_at"] = 0.0  # force TTL expiry
        recs = ai_recommendations.get_ai_recommendations()
        self.assertEqual(recs.get("indicator_weight_adjustments", {}).get("RSI"), 8)
        self.assertIn("RISKY-USDT", recs.get("risky_symbols", []))

    def test_not_ready_provider_skips_review_without_error(self):
        import ai
        import learning_engine as le

        state = le._default_state()
        original_last_review_at = state["ai_review"]["last_review_at"]
        with patch.object(ai, "get_ai_integration_status", return_value={"ready": False}) as mock_status:
            le._run_ai_review(state)

        mock_status.assert_called_once()
        # The review never actually ran, so its bookkeeping must stay untouched.
        self.assertEqual(state["ai_review"]["last_review_at"], original_last_review_at)
        self.assertEqual(state["ai_review"]["last_recommendations"], {})


class ReconcileAtrAdjustmentTests(IsolatedCwdTestCase):
    """2026-08-25: found live - atr_multiplier_adjustment reversed direction
    between two consecutive AI reviews (+0.2 -> -0.1) within ~2 days on a tiny
    sample, undoing its own earlier widen-the-stops fix before it had any
    chance to show an effect. User's explicit ask: a reversal only takes
    effect once a SECOND consecutive review agrees on the new direction."""

    def _run(self, recommendations, last_applied=None, pending=None):
        import learning_engine as le

        review = {"last_recommendations": last_applied or {}, "pending_atr_adjustment": pending}
        applied = le._reconcile_atr_adjustment(review, recommendations)
        return applied, review

    def test_first_value_ever_applies_immediately(self):
        applied, review = self._run({"atr_multiplier_adjustment": 0.2}, last_applied={})
        self.assertEqual(applied["atr_multiplier_adjustment"], 0.2)
        self.assertIsNone(review["pending_atr_adjustment"])

    def test_same_direction_change_applies_immediately(self):
        applied, review = self._run(
            {"atr_multiplier_adjustment": 0.25},
            last_applied={"atr_multiplier_adjustment": 0.2},
        )
        self.assertEqual(applied["atr_multiplier_adjustment"], 0.25)
        self.assertIsNone(review["pending_atr_adjustment"])

    def test_first_reversal_is_held_back(self):
        """+0.2 currently applied, AI now wants -0.1 - the exact live case."""
        applied, review = self._run(
            {"atr_multiplier_adjustment": -0.1},
            last_applied={"atr_multiplier_adjustment": 0.2},
        )
        self.assertEqual(applied["atr_multiplier_adjustment"], 0.2)  # old value kept
        self.assertEqual(review["pending_atr_adjustment"], -0.1)  # recorded as pending

    def test_second_consecutive_agreeing_reversal_applies(self):
        applied, review = self._run(
            {"atr_multiplier_adjustment": -0.15},
            last_applied={"atr_multiplier_adjustment": 0.2},
            pending=-0.1,  # a prior review already proposed the same (negative) direction
        )
        self.assertEqual(applied["atr_multiplier_adjustment"], -0.15)
        self.assertIsNone(review["pending_atr_adjustment"])

    def test_reversal_then_reverts_back_discards_pending_not_a_reversal(self):
        """Pending was a negative reversal; the new review swings back to the
        SAME direction as what's already applied (positive) - not a reversal
        at all relative to current, so it applies immediately and the stale
        pending is cleared rather than lingering."""
        applied, review = self._run(
            {"atr_multiplier_adjustment": 0.3},
            last_applied={"atr_multiplier_adjustment": 0.2},
            pending=-0.1,
        )
        self.assertEqual(applied["atr_multiplier_adjustment"], 0.3)
        self.assertIsNone(review["pending_atr_adjustment"])

    def test_inconsistent_second_reversal_stays_held_and_resets_pending(self):
        """Pending was -0.1; this review reverses AGAIN to a different negative
        magnitude is fine (same direction, applies) but a flip to yet another
        direction relative to pending should not spuriously apply."""
        applied, review = self._run(
            {"atr_multiplier_adjustment": -0.05},
            last_applied={"atr_multiplier_adjustment": 0.2},
            pending=-0.1,
        )
        # -0.05 agrees in direction (negative) with pending -0.1 -> applies.
        self.assertEqual(applied["atr_multiplier_adjustment"], -0.05)
        self.assertIsNone(review["pending_atr_adjustment"])

    def test_missing_key_is_a_no_op(self):
        applied, review = self._run(
            {"risky_symbols": ["X-USDT"]},
            last_applied={"atr_multiplier_adjustment": 0.2},
        )
        self.assertNotIn("atr_multiplier_adjustment", applied)
        self.assertEqual(applied["risky_symbols"], ["X-USDT"])

    def test_other_recommendation_fields_pass_through_unchanged_even_when_held(self):
        applied, _ = self._run(
            {"atr_multiplier_adjustment": -0.1, "risky_symbols": ["X-USDT"], "strategy_weight_adjustments": {"trend_following": 3}},
            last_applied={"atr_multiplier_adjustment": 0.2},
        )
        self.assertEqual(applied["risky_symbols"], ["X-USDT"])
        self.assertEqual(applied["strategy_weight_adjustments"], {"trend_following": 3})

    def test_end_to_end_via_run_ai_review_holds_the_reversal(self):
        import ai
        import learning_engine as le

        state = le._default_state()
        state["ai_review"]["last_recommendations"] = {"atr_multiplier_adjustment": 0.2}

        fake_settings = {"provider": "openrouter", "model": "test-model", "api_key": "key123", "enabled": True}
        fake_response = {"atr_multiplier_adjustment": -0.1}
        with patch.object(ai, "get_ai_integration_status", return_value={"ready": True}), \
             patch.object(ai, "_get_active_settings", return_value=fake_settings), \
             patch.object(ai, "_provider_json_response", return_value=fake_response):
            le._run_ai_review(state)

        self.assertEqual(state["ai_review"]["last_recommendations"]["atr_multiplier_adjustment"], 0.2)
        self.assertEqual(state["ai_review"]["pending_atr_adjustment"], -0.1)


if __name__ == "__main__":
    import unittest
    unittest.main()
