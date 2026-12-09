from tests.testutil import IsolatedCwdTestCase


class EstimateNetProfitAtTargetTests(IsolatedCwdTestCase):
    """2026-08-08 cost-awareness gate: gross profit at the target minus open fee,
    close fee, and one assumed 8h funding period."""

    def test_comfortable_target_clears_costs(self):
        import main

        # entry 100, target 106.5 (TP1_RR=1.3-ish shape), qty=12.5 -> gross ~81.25,
        # fees/funding are tiny fractions of a percent of ~$1250 notional.
        net = main.estimate_net_profit_at_target(100.0, 106.5, 12.5)
        self.assertGreater(net, main.MIN_EXPECTED_NET_PROFIT_USDT)

    def test_razor_thin_target_does_not_clear_costs(self):
        import main

        # entry 100, target 100.01, tiny qty -> gross profit is a few cents,
        # smaller than the round-trip fee on the same notional.
        net = main.estimate_net_profit_at_target(100.0, 100.01, 0.05)
        self.assertLess(net, main.MIN_EXPECTED_NET_PROFIT_USDT)

    def test_zero_or_negative_inputs_return_zero(self):
        import main

        self.assertEqual(main.estimate_net_profit_at_target(0.0, 106.5, 12.5), 0.0)
        self.assertEqual(main.estimate_net_profit_at_target(100.0, 0.0, 12.5), 0.0)
        self.assertEqual(main.estimate_net_profit_at_target(100.0, 106.5, 0.0), 0.0)

    def test_short_direction_uses_absolute_distance(self):
        import main

        # SHORT-shaped target (below entry) - abs(target-entry) still gives a
        # positive gross profit, not a negative one.
        net = main.estimate_net_profit_at_target(100.0, 93.5, 12.5)
        self.assertGreater(net, main.MIN_EXPECTED_NET_PROFIT_USDT)


class BuildTpQuantitiesTests(IsolatedCwdTestCase):
    def test_two_tp_split_matches_config(self):
        import main

        q = main.build_tp_quantities("BTC-USDT", 100.0, {})
        self.assertAlmostEqual(q["tp1"], 75.0, places=4)
        self.assertAlmostEqual(q["tp2"], 25.0, places=4)
        self.assertAlmostEqual(q["tp3"], 0.0, places=4)
        self.assertAlmostEqual(q["tp4"], 0.0, places=4)

    def test_quantities_sum_to_total(self):
        import main

        q = main.build_tp_quantities("BTC-USDT", 100.0, {})
        self.assertAlmostEqual(sum(q.values()), 100.0, places=2)


class SanitizeSlPriceTests(IsolatedCwdTestCase):
    def test_long_sl_below_anchor(self):
        import main

        sl = main._sanitize_sl_price("LONG", 100.0, 97.0, market_price=100.0)
        self.assertLess(sl, 100.0)

    def test_short_sl_above_anchor(self):
        import main

        sl = main._sanitize_sl_price("SHORT", 100.0, 103.0, market_price=100.0)
        self.assertGreater(sl, 100.0)

    def test_zero_anchor_returns_none(self):
        import main

        self.assertIsNone(main._sanitize_sl_price("LONG", 0.0, 97.0, market_price=None))


class ComputeBeStopPriceTests(IsolatedCwdTestCase):
    """2026-08-27: user-reported "стоп ло ставиться з розбрососм" (SL lands with
    scatter instead of exactly at breakeven) - the old fallback reused the same
    0.995/1.005 (0.5%) buffer as _sanitize_sl_price's entry-time SL, which kicks in
    on this path whenever market_price has already retraced back to/through entry
    by the time manage_auto_breakeven runs (common - it polls, it doesn't react to
    TP1 instantly). That gave back a real extra 0.5% before the stop would fire,
    instead of landing at entry. BE_STOP_MARKET_BUFFER_PCT=0.05% keeps it just far
    enough from market_price to satisfy BingX's stop-side validation (error 110411)
    without meaningfully missing breakeven."""

    def test_favorable_market_lands_exactly_at_entry_long(self):
        import main

        # Market still above entry (the normal case right after TP1 fills) - no
        # buffer needed at all, should be the exact entry price.
        be = main._compute_be_stop_price("LONG", entry_price=100.0, market_price=105.0)
        self.assertEqual(be, 100.0)

    def test_favorable_market_lands_exactly_at_entry_short(self):
        import main

        be = main._compute_be_stop_price("SHORT", entry_price=100.0, market_price=95.0)
        self.assertEqual(be, 100.0)

    def test_retraced_market_stays_tight_to_entry_long(self):
        import main

        # Price already fell back to entry by the time this runs - old behavior
        # gave back a full 0.5% (99.5); it must now stay within BE_STOP_MARKET_BUFFER_PCT.
        be = main._compute_be_stop_price("LONG", entry_price=100.0, market_price=100.0)
        self.assertAlmostEqual(be, 100.0, delta=100.0 * main.BE_STOP_MARKET_BUFFER_PCT / 100.0 + 1e-9)
        self.assertLess(be, 100.0)

    def test_retraced_market_stays_tight_to_entry_short(self):
        import main

        be = main._compute_be_stop_price("SHORT", entry_price=100.0, market_price=100.0)
        self.assertAlmostEqual(be, 100.0, delta=100.0 * main.BE_STOP_MARKET_BUFFER_PCT / 100.0 + 1e-9)
        self.assertGreater(be, 100.0)

    def test_no_market_price_falls_back_to_exact_entry(self):
        import main

        self.assertEqual(main._compute_be_stop_price("LONG", entry_price=100.0, market_price=None), 100.0)

    def test_zero_entry_returns_none(self):
        import main

        self.assertIsNone(main._compute_be_stop_price("LONG", entry_price=0.0, market_price=100.0))


class ComputeTrailingStopPriceTests(IsolatedCwdTestCase):
    """2026-08-28 family-tiered exits: trail_multiplier is optional so every
    existing caller that doesn't pass it stays byte-identical to before."""

    def test_default_multiplier_matches_flat_trail_atr_multiplier(self):
        import main

        default_call = main._compute_trailing_stop_price("LONG", extreme_price=100.0, atr=2.0)
        explicit_call = main._compute_trailing_stop_price(
            "LONG", extreme_price=100.0, atr=2.0, trail_multiplier=main.TRAIL_ATR_MULTIPLIER,
        )
        self.assertEqual(default_call, explicit_call)
        self.assertEqual(default_call, round(100.0 - main.TRAIL_ATR_MULTIPLIER * 2.0, 6))

    def test_custom_multiplier_changes_distance_long(self):
        import main

        candidate = main._compute_trailing_stop_price("LONG", extreme_price=100.0, atr=2.0, trail_multiplier=3.0)
        self.assertEqual(candidate, round(100.0 - 3.0 * 2.0, 6))

    def test_custom_multiplier_changes_distance_short(self):
        import main

        candidate = main._compute_trailing_stop_price("SHORT", extreme_price=100.0, atr=2.0, trail_multiplier=0.5)
        self.assertEqual(candidate, round(100.0 + 0.5 * 2.0, 6))

    def test_invalid_inputs_still_return_none(self):
        import main

        self.assertIsNone(main._compute_trailing_stop_price("LONG", extreme_price=0.0, atr=2.0, trail_multiplier=1.3))
        self.assertIsNone(main._compute_trailing_stop_price("LONG", extreme_price=100.0, atr=0.0, trail_multiplier=1.3))


class FamilyTrailAtrMultiplierFactorConfigTests(IsolatedCwdTestCase):
    """2026-08-28: typo protection - every key in FAMILY_TRAIL_ATR_MULTIPLIER_FACTOR
    must be a real setup_engine.py family name, or family-tiered exits would
    silently fall back to factor 1.0 for a mistyped entry and nobody would notice."""

    def test_keys_are_a_subset_of_real_setup_families(self):
        import config

        # setup_engine.py's 6 families are literal strings passed to _finalize()
        # in each detect_* function, not exported constants - hardcoded here
        # deliberately as the independent source of truth this test protects
        # against typo drift in FAMILY_TRAIL_ATR_MULTIPLIER_FACTOR's keys.
        real_families = {
            "LEVEL_REJECTION", "BREAKOUT_RETEST", "FALSE_BREAKOUT",
            "TREND_PULLBACK", "RANGE_BOUNCE", "COMPRESSION_BREAKOUT",
        }
        self.assertTrue(set(config.FAMILY_TRAIL_ATR_MULTIPLIER_FACTOR.keys()).issubset(real_families))
        # every value must be a usable positive multiplier factor
        for factor in config.FAMILY_TRAIL_ATR_MULTIPLIER_FACTOR.values():
            self.assertGreater(factor, 0.0)


class BuildRrTpPricesTests(IsolatedCwdTestCase):
    def test_long_tp_prices_increase_with_rr(self):
        import main

        prices = main._build_rr_tp_prices("LONG", 100.0, 95.0)
        self.assertTrue(prices["tp1"] < prices["tp2"])
        self.assertIsNone(prices["tp3"])
        self.assertIsNone(prices["tp4"])
        # TP1_RR=1.5 -> tp1 should land near entry + risk*1.5 (100 + 5*1.5 = 107.5)
        self.assertAlmostEqual(prices["tp1"], 107.5, delta=0.5)

    def test_invalid_inputs_return_all_none(self):
        import main

        prices = main._build_rr_tp_prices("LONG", 0.0, 0.0)
        self.assertTrue(all(v is None for v in prices.values()))


class SymbolInSlCooldownTests(IsolatedCwdTestCase):
    """2026-08-13: found via a live user report - ACU-USDT got reopened 3x in a
    row (787s/1088s apart) after back-to-back sl_hit closes, each with fresh
    margin and no memory of the just-proven-wrong setup. See
    config.SYMBOL_SL_COOLDOWN_SECONDS."""

    def _close_event(self, symbol, reason, timestamp):
        return {"event": "close", "symbol": symbol, "reason": reason, "timestamp": timestamp}

    def test_recent_sl_close_blocks_reentry(self):
        import main
        from datetime import UTC, datetime

        log = [self._close_event("ACU-USDT", "sl_hit", "2026-08-13T06:08:55Z")]
        now = datetime(2026, 8, 13, 6, 20, 0, tzinfo=UTC)  # ~11 minutes later
        self.assertTrue(main.symbol_in_sl_cooldown("ACU-USDT", log, now=now))

    def test_cooldown_expires_after_configured_window(self):
        import main
        from datetime import UTC, datetime

        log = [self._close_event("ACU-USDT", "sl_hit", "2026-08-13T06:08:55Z")]
        now = datetime(2026, 8, 13, 11, 0, 0, tzinfo=UTC)  # ~5 hours later
        self.assertFalse(main.symbol_in_sl_cooldown("ACU-USDT", log, now=now))

    def test_tp_close_does_not_trigger_cooldown(self):
        import main
        from datetime import UTC, datetime

        log = [self._close_event("ACU-USDT", "trailing_stop_hit", "2026-08-13T06:08:55Z")]
        now = datetime(2026, 8, 13, 6, 20, 0, tzinfo=UTC)
        self.assertFalse(main.symbol_in_sl_cooldown("ACU-USDT", log, now=now))

    def test_other_symbols_unaffected(self):
        import main
        from datetime import UTC, datetime

        log = [self._close_event("ACU-USDT", "sl_hit", "2026-08-13T06:08:55Z")]
        now = datetime(2026, 8, 13, 6, 20, 0, tzinfo=UTC)
        self.assertFalse(main.symbol_in_sl_cooldown("OTHER-USDT", log, now=now))

    def test_no_history_is_not_in_cooldown(self):
        import main

        self.assertFalse(main.symbol_in_sl_cooldown("ACU-USDT", []))


class EntryZoneDriftRatioTests(IsolatedCwdTestCase):
    def test_no_drift_when_within_zone(self):
        import main

        coin = {"confidence": 55, "entry_min": 99.0, "entry_max": 101.0}
        self.assertEqual(main._entry_zone_drift_ratio(coin, 100.0), 0.0)

    def test_drift_when_price_outside_zone(self):
        import main

        coin = {"confidence": 55, "entry_min": 99.0, "entry_max": 101.0}
        ratio = main._entry_zone_drift_ratio(coin, 105.0)
        self.assertGreater(ratio, 0.0)

    def test_high_final_score_bypasses_drift_check(self):
        """2026-08-07: confidence stays strategy-internal now - only a standout
        FinalScore bypasses this check. A high raw confidence alone (no FinalScore)
        must NOT bypass it anymore."""
        import main

        coin = {"confidence": 95, "entry_min": 99.0, "entry_max": 101.0}
        self.assertGreater(main._entry_zone_drift_ratio(coin, 500.0), 0.0)

        coin_high_score = {"confidence": 10, "final_score": 95, "entry_min": 99.0, "entry_max": 101.0}
        self.assertEqual(main._entry_zone_drift_ratio(coin_high_score, 500.0), 0.0)


class FinalScoreTests(IsolatedCwdTestCase):
    NEUTRAL_PERF = {"bot_win_rate": 50.0, "bot_realized_profit_usdt": 0.0, "bot_realized_events": 0}

    def _coin(self, **overrides):
        coin = {
            "signal": "LONG",
            "confidence": 60,
            "rr": 2.0,
            "volume_ratio": 1.2,
            "manipulation_risk": 10,
            "trust_score": 60,
            "market_regime": "TREND_UP",
            "rsi": 60,
            "macd_hist": 0.5,
            "vol_ma20": 1000,
            "price": 100.0,
        }
        coin.update(overrides)
        return coin

    def test_no_single_weak_metric_zeroes_the_score(self):
        import main

        # Old hard filters would have rejected this outright on manipulation_risk alone
        # (>50) - the whole point of the rewrite is that it now only costs points.
        result = main._compute_final_score(self._coin(manipulation_risk=90), self.NEUTRAL_PERF)
        self.assertGreater(result["score"], 0.0)

    def test_stronger_signal_scores_higher(self):
        import main

        weak = main._compute_final_score(
            self._coin(confidence=40, rr=0.8, volume_ratio=0.5, manipulation_risk=70, trust_score=15),
            self.NEUTRAL_PERF,
        )
        strong = main._compute_final_score(
            self._coin(confidence=90, rr=4.0, volume_ratio=2.0, manipulation_risk=0, trust_score=90),
            self.NEUTRAL_PERF,
        )
        self.assertGreater(strong["score"], weak["score"])

    def test_components_breakdown_present_and_sums_to_score(self):
        import main

        result = main._compute_final_score(self._coin(), self.NEUTRAL_PERF)
        self.assertAlmostEqual(sum(result["components"].values()), result["score"], places=2)

    def test_single_failed_old_hard_filter_still_reaches_tier2(self):
        # The concrete regression this rewrite is for: under the old pipeline, failing
        # ANY one of RR/volume/volatility/manipulation/trust hard-rejected the signal
        # outright, no matter how strong everything else was. Here manipulation_risk=55
        # alone would have failed the old MAX_MANIPULATION_RISK_TO_SEND=50 cap - the
        # signal must still clear at least Tier 2 on an otherwise strong setup.
        import main
        from config import FINAL_SCORE_TIER2

        coin = self._coin(
            confidence=95, rr=3.5, volume_ratio=2.0, manipulation_risk=55, trust_score=90,
        )
        result = main._compute_final_score(coin, self.NEUTRAL_PERF)
        self.assertGreaterEqual(result["score"], FINAL_SCORE_TIER2)

    def test_ai_component_only_included_when_ai_review_passed(self):
        import main

        without_ai = main._compute_final_score(self._coin(), self.NEUTRAL_PERF)
        self.assertNotIn("ai", without_ai["components"])

        # consult_final_score's verdict is already mapped to a deterministic delta before
        # it reaches here - _compute_final_score just adds it, it never re-buckets a score.
        with_ai = main._compute_final_score(self._coin(), self.NEUTRAL_PERF, ai_review={"delta": 8.0})
        self.assertIn("ai", with_ai["components"])
        self.assertEqual(with_ai["score"], without_ai["score"] + 8.0)


class ScoreComponentHelperTests(IsolatedCwdTestCase):
    def test_rr_score_brackets(self):
        """Brackets recalibrated 2026-08-07: rr is mathematically bounded to ~[1.7, 2.4]
        by the TP-anchor construction (TP2_RR * tp_boost, tp_boost clamped [0.85,1.20]),
        so the old rr>3.0 bracket was dead code - confirmed live, max rr observed across
        116 real signals was exactly 2.4. rr>=2.0 keeps its old value 7.0 (the single
        most common real case - no regression); resolution above 2.0 is new."""
        import main

        self.assertEqual(main._rr_score(2.4), 10.0)
        self.assertEqual(main._rr_score(2.0), 7.0)
        self.assertEqual(main._rr_score(1.7), 4.0)
        self.assertEqual(main._rr_score(1.3), 1.0)
        self.assertEqual(main._rr_score(0.5), -10.0)

    def test_volume_score_brackets(self):
        import main

        self.assertEqual(main._volume_score(2.0), 8.0)
        self.assertEqual(main._volume_score(1.2), 3.0)
        self.assertEqual(main._volume_score(0.5), -5.0)

    def test_trust_score_component_brackets(self):
        import main

        self.assertEqual(main._trust_score_component(85), 5.0)
        self.assertEqual(main._trust_score_component(65), 2.0)
        self.assertEqual(main._trust_score_component(50), 0.0)
        self.assertEqual(main._trust_score_component(25), -4.0)
        self.assertEqual(main._trust_score_component(10), -8.0)

    def test_manipulation_penalty_brackets(self):
        import main

        self.assertEqual(main._manipulation_penalty(10), 0.0)
        self.assertEqual(main._manipulation_penalty(30), -2.0)
        self.assertEqual(main._manipulation_penalty(50), -5.0)
        self.assertEqual(main._manipulation_penalty(90), -10.0)

    def test_memory_score_neutral_on_low_sample(self):
        import main

        self.assertEqual(main._memory_score({"memory_insights": {"known": False}}), 0.0)

    def test_regime_alignment_rewards_trend_matching_signal(self):
        import main

        self.assertEqual(main._regime_alignment_score("TREND_UP", "LONG"), 20.0)
        self.assertEqual(main._regime_alignment_score("TREND_UP", "SHORT"), 4.0)
        self.assertEqual(main._regime_alignment_score("TREND_DOWN", "SHORT"), 20.0)

    def test_momentum_score_scales_with_agreement(self):
        import main

        full_agree = main._momentum_score({"signal": "LONG", "rsi": 60, "macd_hist": 0.5, "volume_ratio": 1.5})
        none_agree = main._momentum_score({"signal": "LONG", "rsi": 40, "macd_hist": -0.5, "volume_ratio": 0.5})
        self.assertEqual(full_agree, 15.0)
        self.assertEqual(none_agree, -5.0)


class DynamicTierOffsetTests(IsolatedCwdTestCase):
    def test_low_sample_stays_at_zero_offset(self):
        import main

        offset = main._dynamic_tier_offset({"bot_realized_events": 5, "bot_win_rate": 20.0, "bot_realized_profit_usdt": -50.0})
        self.assertEqual(offset, 0.0)

    def test_poor_recent_performance_raises_offset(self):
        import main

        offset = main._dynamic_tier_offset(
            {"bot_realized_events": 20, "bot_win_rate": 30.0, "bot_realized_profit_usdt": -10.0}
        )
        self.assertGreater(offset, 0.0)

    def test_strong_recent_performance_lowers_offset(self):
        import main

        offset = main._dynamic_tier_offset(
            {"bot_realized_events": 20, "bot_win_rate": 65.0, "bot_realized_profit_usdt": 10.0}
        )
        self.assertLess(offset, 0.0)


class DemoDispatchIndependentOfAiRegressionTests(IsolatedCwdTestCase):
    def test_demo_open_dispatch_happens_before_any_ai_consult_call(self):
        """ТЗ §6 (2026-08-07): demo/training must never depend on AI's opinion - a
        critical_veto or a low consultant verdict must never undo/block a demo open.
        Structural guard (same source-slicing idiom as the on_scan_progress/
        manage_runner_exits regression test): within main.main's source, every
        open_demo_trade call in the core-score dispatch pass must appear before the
        first consult_final_score call, so a demo open can never be gated on it."""
        import inspect
        import main

        source = inspect.getsource(main.main)
        first_ai_consult_idx = source.index("consult_final_score(")
        demo_open_indices = [
            i for i in range(len(source))
            if source.startswith("open_demo_trade(", i)
        ]
        self.assertTrue(demo_open_indices, "expected at least one open_demo_trade call in main()")
        self.assertLess(
            min(demo_open_indices), first_ai_consult_idx,
            "a demo open must happen before any AI consultant call, never gated on it",
        )


class EvaluateFundingTimingTests(IsolatedCwdTestCase):
    """2026-08-30 funding-aware timeout (FUNDING_AWARE_TIMEOUT_ENABLED) - pure
    decision function, see its own docstring and config.py's comment for the
    correction vs. a naive "8h since position open" assumption (BingX funding is
    a fixed exchange-wide clock instant, interval varies per symbol 4h/8h)."""

    def test_too_early_returns_none_regardless_of_rate(self):
        import main

        # held_hours well under FUNDING_AWARE_TIMEOUT_HOURS - FUNDING_AWARE_CHECK_LEAD_MINUTES/60
        reason = main._evaluate_funding_timing(
            "LONG", last_funding_rate=0.001, next_funding_time_ms=1_000_000.0,
            held_hours=1.0, now_ms=0.0,
        )
        self.assertIsNone(reason)

    def test_long_unfavorable_positive_raw_rate_dodges_immediately(self):
        """Positive raw rate = longs pay shorts (standard perp convention) - bad for a LONG."""
        import main

        reason = main._evaluate_funding_timing(
            "LONG", last_funding_rate=0.001, next_funding_time_ms=10_000_000.0,
            held_hours=8.0, now_ms=0.0,
        )
        self.assertEqual(reason, "funding_dodge")

    def test_short_unfavorable_negative_raw_rate_dodges_immediately(self):
        """Negative raw rate = shorts pay longs - bad for a SHORT."""
        import main

        reason = main._evaluate_funding_timing(
            "SHORT", last_funding_rate=-0.001, next_funding_time_ms=10_000_000.0,
            held_hours=8.0, now_ms=0.0,
        )
        self.assertEqual(reason, "funding_dodge")

    def test_long_favorable_imminent_crossing_waits(self):
        """Negative raw rate is good for a LONG (would receive) - if the crossing is
        a couple minutes away, hold for it rather than closing early."""
        import main
        from config import FUNDING_AWARE_CLOSE_BUFFER_MINUTES

        now_ms = 0.0
        next_funding_ms = now_ms + (FUNDING_AWARE_CLOSE_BUFFER_MINUTES - 1.0) * 60000.0
        reason = main._evaluate_funding_timing(
            "LONG", last_funding_rate=-0.001, next_funding_time_ms=next_funding_ms,
            held_hours=8.0, now_ms=now_ms,
        )
        self.assertIsNone(reason)

    def test_long_favorable_just_crossed_collects(self):
        import main
        from config import FUNDING_AWARE_CLOSE_BUFFER_MINUTES

        now_ms = 10_000_000.0
        next_funding_ms = now_ms - (FUNDING_AWARE_CLOSE_BUFFER_MINUTES - 1.0) * 60000.0
        reason = main._evaluate_funding_timing(
            "LONG", last_funding_rate=-0.001, next_funding_time_ms=next_funding_ms,
            held_hours=8.0, now_ms=now_ms,
        )
        self.assertEqual(reason, "funding_collected")

    def test_favorable_far_from_any_crossing_closes_on_flat_schedule(self):
        """Favorable rate but the next crossing is hours away either side - not
        worth waiting further once past the target hold time."""
        import main

        reason = main._evaluate_funding_timing(
            "SHORT", last_funding_rate=0.001, next_funding_time_ms=99_999_999.0,
            held_hours=8.0, now_ms=0.0,
        )
        self.assertEqual(reason, "funding_favorable_timeout")

    def test_favorable_far_from_crossing_but_under_target_hours_keeps_holding(self):
        import main

        reason = main._evaluate_funding_timing(
            "SHORT", last_funding_rate=0.001, next_funding_time_ms=99_999_999.0,
            held_hours=7.6, now_ms=0.0,
        )
        self.assertIsNone(reason)

    def test_negligible_rate_waits_until_target_hours(self):
        import main
        from config import FUNDING_AWARE_NEGLIGIBLE_RATE

        tiny_rate = FUNDING_AWARE_NEGLIGIBLE_RATE / 10.0
        reason = main._evaluate_funding_timing(
            "LONG", last_funding_rate=tiny_rate, next_funding_time_ms=1.0,
            held_hours=7.6, now_ms=0.0,
        )
        self.assertIsNone(reason)

    def test_negligible_rate_closes_once_target_hours_reached(self):
        import main
        from config import FUNDING_AWARE_NEGLIGIBLE_RATE

        tiny_rate = FUNDING_AWARE_NEGLIGIBLE_RATE / 10.0
        reason = main._evaluate_funding_timing(
            "LONG", last_funding_rate=tiny_rate, next_funding_time_ms=1.0,
            held_hours=8.0, now_ms=0.0,
        )
        self.assertEqual(reason, "funding_neutral_timeout")


if __name__ == "__main__":
    import unittest
    unittest.main()
