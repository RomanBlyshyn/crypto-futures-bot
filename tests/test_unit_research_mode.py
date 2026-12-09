from datetime import datetime, timedelta

from tests.testutil import IsolatedCwdTestCase


def _iso(dt):
    return dt.replace(microsecond=0).isoformat() + "Z"


class SignalReasonTagsTests(IsolatedCwdTestCase):
    def test_keeps_only_known_indicators(self):
        import research_mode as rm

        tags = rm._signal_reason_tags("EMA Trend, RSI, AI review adj -1, Breakout")
        self.assertEqual(tags, ["Breakout", "EMA Trend", "RSI"])

    def test_empty_reason_yields_no_tags(self):
        import research_mode as rm

        self.assertEqual(rm._signal_reason_tags(None), [])
        self.assertEqual(rm._signal_reason_tags(""), [])


class BuildPatternTagsTests(IsolatedCwdTestCase):
    def test_combines_events_signal_tags_and_regime(self):
        import research_mode as rm

        coin = {"reason": "EMA Trend, Breakout", "market_regime": "BREAKOUT"}
        tags = rm.build_pattern_tags(coin, ["volume_spike"])
        self.assertIn("volume_spike", tags)
        self.assertIn("EMA Trend", tags)
        self.assertIn("Breakout", tags)
        self.assertIn("regime_breakout", tags)


class ObserveSnapshotTests(IsolatedCwdTestCase):
    def test_enqueues_pending_observation_for_directional_signal(self):
        import research_mode as rm

        coin = {
            "symbol": "BTC-USDT", "price": 65000.0, "signal": "LONG",
            "reason": "EMA Trend, RSI", "market_regime": "TREND_UP",
        }
        rm.observe_snapshot(coin)
        pending = rm._load_pending()
        self.assertEqual(len(pending), 1)
        self.assertEqual(pending[0]["symbol"], "BTC-USDT")
        self.assertEqual(pending[0]["direction"], "LONG")
        self.assertEqual(pending[0]["reference_price"], 65000.0)

    def test_no_enqueue_when_signal_missing_entirely(self):
        import research_mode as rm

        coin = {"symbol": "BTC-USDT", "price": 65000.0, "reason": "EMA Trend"}
        rm.observe_snapshot(coin)
        self.assertEqual(rm._load_pending(), [])

    def test_wait_signal_enqueues_both_hypothetical_directions_as_missed_opportunity(self):
        """2026-08-10 user review point #6: a WAIT coin (scanner.py's
        research_hook now keeps these instead of discarding them) must still be
        watched - as a REJECTED_BY_SCANNER candidate testing both directions,
        since there's no real direction to commit to."""
        import research_mode as rm

        coin = {"symbol": "BTC-USDT", "price": 65000.0, "signal": "WAIT", "reason": "EMA Trend"}
        rm.observe_snapshot(coin)
        pending = rm._load_pending()
        self.assertEqual(len(pending), 2)
        directions = {p["direction"] for p in pending}
        self.assertEqual(directions, {"LONG", "SHORT"})
        for p in pending:
            self.assertEqual(p["rejection_category"], "REJECTED_BY_SCANNER")

    def test_records_snapshot_history_regardless_of_direction(self):
        import research_mode as rm
        import research_snapshot as rs

        coin = {"symbol": "BTC-USDT", "price": 65000.0, "signal": "WAIT", "reason": ""}
        rm.observe_snapshot(coin)
        self.assertEqual(len(rs.load_history("BTC-USDT")), 1)


class ResolveDueObservationsTests(IsolatedCwdTestCase):
    def _enqueue_backdated(self, rm, symbol, tags, direction, reference_price, minutes_ago):
        rm._enqueue_observation(symbol, tags, direction, reference_price)
        pending = rm._load_pending()
        pending[-1]["created_at"] = _iso(datetime.utcnow() - timedelta(minutes=minutes_ago))
        rm._save_pending(pending)

    def test_not_due_yet_stays_pending(self):
        import research_mode as rm

        self._enqueue_backdated(rm, "BTC-USDT", ["Breakout"], "LONG", 100.0, minutes_ago=2)
        result = rm.resolve_due_observations({"BTC-USDT": 101.0})
        self.assertEqual(result["resolved"], 0)
        self.assertEqual(len(rm._load_pending()), 1)

    def test_due_and_priced_resolves_as_win_for_long_on_upmove(self):
        import research_mode as rm
        import research_knowledge as rk

        self._enqueue_backdated(rm, "BTC-USDT", ["Breakout"], "LONG", 100.0, minutes_ago=10)
        result = rm.resolve_due_observations({"BTC-USDT": 105.0})
        self.assertEqual(result["resolved"], 1)

        entry = rk.get_pattern(rk.build_pattern_key(["Breakout"], "LONG"))
        self.assertEqual(entry["wins"], 1)
        self.assertEqual(entry["losses"], 0)

    def test_due_and_priced_resolves_as_loss_for_long_on_downmove(self):
        import research_mode as rm
        import research_knowledge as rk

        self._enqueue_backdated(rm, "ETH-USDT", ["Breakdown"], "LONG", 100.0, minutes_ago=10)
        rm.resolve_due_observations({"ETH-USDT": 95.0})

        entry = rk.get_pattern(rk.build_pattern_key(["Breakdown"], "LONG"))
        self.assertEqual(entry["losses"], 1)

    def test_short_direction_wins_on_downmove(self):
        import research_mode as rm
        import research_knowledge as rk

        self._enqueue_backdated(rm, "SOL-USDT", ["Breakdown"], "SHORT", 100.0, minutes_ago=10)
        rm.resolve_due_observations({"SOL-USDT": 90.0})

        entry = rk.get_pattern(rk.build_pattern_key(["Breakdown"], "SHORT"))
        self.assertEqual(entry["wins"], 1)

    def test_tiny_move_counts_as_breakeven(self):
        import research_mode as rm
        import research_knowledge as rk

        self._enqueue_backdated(rm, "BTC-USDT", ["Breakout"], "LONG", 100.0, minutes_ago=10)
        rm.resolve_due_observations({"BTC-USDT": 100.001})

        entry = rk.get_pattern(rk.build_pattern_key(["Breakout"], "LONG"))
        self.assertEqual(entry["breakeven"], 1)
        self.assertEqual(entry["wins"], 0)
        self.assertEqual(entry["losses"], 0)

    def test_missing_price_keeps_horizon_pending_within_grace(self):
        import research_mode as rm

        self._enqueue_backdated(rm, "BTC-USDT", ["Breakout"], "LONG", 100.0, minutes_ago=10)
        result = rm.resolve_due_observations({})
        self.assertEqual(result["resolved"], 0)
        self.assertEqual(result["expired"], 0)
        self.assertEqual(len(rm._load_pending()), 1)

    def test_missing_price_past_grace_expires_without_recording(self):
        import research_mode as rm
        import research_knowledge as rk

        # horizon=5 (smallest default) + grace 120 + margin
        self._enqueue_backdated(rm, "BTC-USDT", ["Breakout"], "LONG", 100.0, minutes_ago=200)
        result = rm.resolve_due_observations({})
        self.assertEqual(result["resolved"], 0)
        self.assertGreaterEqual(result["expired"], 1)
        self.assertIsNone(rk.get_pattern(rk.build_pattern_key(["Breakout"], "LONG")))

    def test_multiple_horizons_resolve_independently_over_time(self):
        import research_mode as rm

        self._enqueue_backdated(rm, "BTC-USDT", ["Breakout"], "LONG", 100.0, minutes_ago=6)
        result = rm.resolve_due_observations({"BTC-USDT": 110.0})
        # only the 5-minute horizon is due at +6min; 15/30/60 still pending
        self.assertEqual(result["resolved"], 1)
        pending = rm._load_pending()
        self.assertEqual(pending[0]["pending_horizons"], [15, 30, 60])


class ObserveCycleTests(IsolatedCwdTestCase):
    def test_full_cycle_enqueues_and_later_resolves(self):
        import research_mode as rm

        coins = [{"symbol": "BTC-USDT", "price": 100.0, "signal": "LONG",
                   "reason": "EMA Trend, Breakout", "market_regime": "TREND_UP"}]
        summary = rm.observe_cycle(coins)
        self.assertEqual(summary["observed_this_cycle"], 1)
        self.assertEqual(summary["still_pending"], 1)

        pending = rm._load_pending()
        pending[0]["created_at"] = _iso(datetime.utcnow() - timedelta(minutes=10))
        rm._save_pending(pending)

        summary2 = rm.observe_cycle([{"symbol": "BTC-USDT", "price": 108.0, "signal": "WAIT", "reason": ""}])
        self.assertEqual(summary2["resolved"], 1)


class FinalScoreDecisionTests(IsolatedCwdTestCase):
    def test_labels_each_tier_correctly(self):
        import research_mode as rm

        self.assertEqual(rm.final_score_decision(90.0, 85.0, 65.0, 55.0), "tier1")
        self.assertEqual(rm.final_score_decision(70.0, 85.0, 65.0, 55.0), "tier2")
        self.assertEqual(rm.final_score_decision(60.0, 85.0, 65.0, 55.0), "tier3")
        self.assertEqual(rm.final_score_decision(40.0, 85.0, 65.0, 55.0), "none")

    def test_unknown_when_thresholds_missing(self):
        import research_mode as rm

        self.assertEqual(rm.final_score_decision(90.0, None, None, None), "unknown")


class ShadowDecisionLogTests(IsolatedCwdTestCase):
    def _enqueue_backdated(self, rm, symbol, tags, direction, reference_price, minutes_ago, **extra):
        rm._enqueue_observation(symbol, tags, direction, reference_price, **extra)
        pending = rm._load_pending()
        pending[-1]["created_at"] = _iso(datetime.utcnow() - timedelta(minutes=minutes_ago))
        rm._save_pending(pending)

    def test_observe_snapshot_records_tier_decision_and_research_eval_on_pending_item(self):
        import research_mode as rm

        coin = {"symbol": "BTC-USDT", "price": 100.0, "signal": "LONG",
                "reason": "EMA Trend", "market_regime": "TREND_UP", "final_score": 90.0}
        rm.observe_snapshot(coin, tier1_threshold=85.0, tier2_threshold=65.0, tier3_threshold=55.0)

        pending = rm._load_pending()
        self.assertEqual(pending[0]["final_score_decision"], "tier1")
        self.assertIn("research_allow", pending[0])
        self.assertFalse(pending[0]["research_allow"])  # brand-new pattern, no history yet

    def test_resolving_a_horizon_appends_a_shadow_record(self):
        import research_mode as rm

        self._enqueue_backdated(
            rm, "BTC-USDT", ["Breakout"], "LONG", 100.0, minutes_ago=10,
            final_score_decision_label="tier1",
        )
        rm.resolve_due_observations({"BTC-USDT": 105.0})

        shadow = rm._load_shadow()
        self.assertEqual(len(shadow), 1)
        self.assertEqual(shadow[0]["final_score_decision"], "tier1")
        self.assertEqual(shadow[0]["outcome"], "win")
        self.assertEqual(shadow[0]["symbol"], "BTC-USDT")

    def test_shadow_log_bounded_at_max(self):
        """Pre-seeds the log with a single bulk write (SHADOW_MAX-3 rows) rather
        than SHADOW_MAX+ individual _append_shadow_record calls - the latter
        would re-serialize the whole growing list to disk thousands of times,
        which is correct but needlessly slow for a bound-check test."""
        import research_mode as rm

        seed = [
            {"symbol": f"SEED{i}-USDT", "tags": [], "direction": "LONG",
             "final_score_decision": "none", "research_allow": False,
             "research_matched_pattern": None, "outcome": "win", "profit_pct": 1.0}
            for i in range(rm.SHADOW_MAX - 3)
        ]
        rm._save_shadow(seed)

        for i in range(5):
            rm._append_shadow_record(
                {"symbol": f"NEW{i}-USDT", "tags": ["A"], "direction": "LONG",
                 "final_score_decision": "none", "research_allow": False, "research_matched_pattern": None},
                5, "win", 1.0,
            )

        shadow = rm._load_shadow()
        self.assertEqual(len(shadow), rm.SHADOW_MAX)
        self.assertEqual(shadow[-1]["symbol"], "NEW4-USDT")


class SummarizeShadowLogTests(IsolatedCwdTestCase):
    def test_groups_by_final_score_and_research_decision_combo(self):
        import research_mode as rm

        rm._append_shadow_record(
            {"symbol": "A-USDT", "tags": [], "direction": "LONG",
             "final_score_decision": "tier1", "research_allow": True, "research_matched_pattern": "p1"},
            5, "win", 3.0,
        )
        rm._append_shadow_record(
            {"symbol": "B-USDT", "tags": [], "direction": "LONG",
             "final_score_decision": "none", "research_allow": True, "research_matched_pattern": "p1"},
            5, "win", 4.0,
        )
        rm._append_shadow_record(
            {"symbol": "C-USDT", "tags": [], "direction": "LONG",
             "final_score_decision": "tier1", "research_allow": False, "research_matched_pattern": None},
            5, "loss", -2.0,
        )

        summary = rm.summarize_shadow_log()
        self.assertEqual(summary["total"], 3)
        self.assertIn("FinalScore=OPEN / Research=OPEN", summary["groups"])
        self.assertIn("FinalScore=NO / Research=OPEN", summary["groups"])
        self.assertIn("FinalScore=OPEN / Research=NO", summary["groups"])
        self.assertEqual(summary["groups"]["FinalScore=NO / Research=OPEN"]["win_rate"], 100.0)

    def test_reliable_flag_reflects_min_n(self):
        import research_mode as rm

        rm._append_shadow_record(
            {"symbol": "A-USDT", "tags": [], "direction": "LONG",
             "final_score_decision": "tier1", "research_allow": True, "research_matched_pattern": None},
            5, "win", 1.0,
        )
        summary = rm.summarize_shadow_log(min_n=8)
        group = summary["groups"]["FinalScore=OPEN / Research=OPEN"]
        self.assertEqual(group["n"], 1)
        self.assertFalse(group["reliable"])


class SummarizeMissedOpportunitiesTests(IsolatedCwdTestCase):
    def _row(self, rm, rejection_category, research_allow, outcome, final_score_decision="none"):
        rm._append_shadow_record(
            {"symbol": "X-USDT", "tags": [], "direction": "LONG",
             "final_score_decision": final_score_decision, "research_allow": research_allow,
             "research_matched_pattern": None, "rejection_category": rejection_category},
            5, outcome, 3.0 if outcome == "win" else -2.0,
        )

    def test_missed_by_scanner_counts_wins_the_old_pipeline_never_signaled(self):
        import research_mode as rm

        self._row(rm, "REJECTED_BY_SCANNER", False, "win")
        self._row(rm, "REJECTED_BY_SCANNER", False, "loss")  # not missed - it lost anyway
        summary = rm.summarize_missed_opportunities()
        self.assertEqual(summary["missed_by_scanner"], 1)

    def test_missed_by_tier_counts_wins_the_tier_gate_blocked(self):
        import research_mode as rm

        self._row(rm, "REJECTED_BY_TIER", False, "win", final_score_decision="tier3")
        summary = rm.summarize_missed_opportunities()
        self.assertEqual(summary["missed_by_tier"], 1)
        self.assertEqual(summary["missed_opportunities"], 1)

    def test_missed_by_research_counts_wins_research_would_have_blocked(self):
        """The old system WOULD have opened (tier1/tier2) but Research said no,
        and it would have won anyway - a false negative for Research, distinct
        from anything the old scanner/tier missed."""
        import research_mode as rm

        self._row(rm, None, False, "win", final_score_decision="tier1")
        summary = rm.summarize_missed_opportunities()
        self.assertEqual(summary["missed_by_research"], 1)
        # Not counted as a "missed opportunity" - the OLD system did not miss this one.
        self.assertEqual(summary["missed_opportunities"], 0)

    def test_research_open_wait_win_loss_breakdown(self):
        import research_mode as rm

        self._row(rm, None, True, "win")
        self._row(rm, None, True, "loss")
        self._row(rm, None, False, "win")
        self._row(rm, None, False, "loss")
        summary = rm.summarize_missed_opportunities()
        self.assertEqual(summary["research_would_open_actual_win"], 1)
        self.assertEqual(summary["research_would_open_actual_loss"], 1)
        self.assertEqual(summary["research_would_wait_actual_win"], 1)
        self.assertEqual(summary["research_would_wait_actual_loss"], 1)

    def test_reliable_flag_reflects_min_n(self):
        import research_mode as rm

        self._row(rm, "REJECTED_BY_SCANNER", False, "win")
        summary = rm.summarize_missed_opportunities(min_n=8)
        self.assertFalse(summary["reliable"])


if __name__ == "__main__":
    import unittest
    unittest.main()
