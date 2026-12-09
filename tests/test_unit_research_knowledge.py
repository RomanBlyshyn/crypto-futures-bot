from tests.testutil import IsolatedCwdTestCase


class BuildPatternKeyTests(IsolatedCwdTestCase):
    def test_normalizes_case_and_order(self):
        import research_knowledge as rk

        key_a = rk.build_pattern_key(["Breakout", "EMA Trend"], "long")
        key_b = rk.build_pattern_key(["EMA Trend", "Breakout"], "LONG")
        self.assertEqual(key_a, key_b)
        self.assertTrue(key_a.startswith("LONG|"))

    def test_direction_changes_key(self):
        import research_knowledge as rk

        long_key = rk.build_pattern_key(["Breakout"], "LONG")
        short_key = rk.build_pattern_key(["Breakout"], "SHORT")
        self.assertNotEqual(long_key, short_key)


class RecordObservationTests(IsolatedCwdTestCase):
    def test_new_pattern_starts_as_hypothesis(self):
        import research_knowledge as rk

        entry = rk.record_observation(["Breakout", "RSI"], "LONG", "win", profit_pct=2.0)
        self.assertEqual(entry["status"], "hypothesis")
        self.assertEqual(entry["occurrences"], 1)
        self.assertEqual(entry["wins"], 1)

    def test_pending_outcome_does_not_count_toward_occurrences(self):
        import research_knowledge as rk

        entry = rk.record_observation(["Breakout"], "LONG", "pending")
        self.assertEqual(entry["occurrences"], 0)
        self.assertEqual(len(entry["observations"]), 1)

    def test_profit_factor_and_win_rate_computed_from_history(self):
        import research_knowledge as rk

        tags = ["Breakout", "RSI"]
        for _ in range(3):
            rk.record_observation(tags, "LONG", "win", profit_pct=4.0)
        entry = rk.record_observation(tags, "LONG", "loss", profit_pct=-2.0)

        self.assertEqual(entry["wins"], 3)
        self.assertEqual(entry["losses"], 1)
        self.assertEqual(entry["win_rate"], 75.0)
        self.assertAlmostEqual(entry["profit_factor"], 12.0 / 2.0, places=2)

    def test_persists_across_process_reloads(self):
        import research_knowledge as rk

        rk.record_observation(["Breakout"], "LONG", "win", profit_pct=1.0)
        kb = rk._load_kb()
        self.assertEqual(len(kb), 1)


class MaturityLadderTests(IsolatedCwdTestCase):
    """2026-08-10 revision (user review point #1): a graduated ladder replaces
    the old flat 100-occurrence gate, so a pattern that only fires occasionally
    still climbs through visible stages instead of being stuck at "hypothesis"
    forever."""

    def _feed(self, rk, tags, direction, n_wins, n_losses, win_profit=3.0, loss_profit=-2.0):
        """Interleaves wins/losses (round-robin) rather than batching all wins
        then all losses - a batched tail of losses could accidentally trip
        RESEARCH_FAST_KILL_STREAK regardless of overall PF, which is a separate
        mechanism under test elsewhere (FastKillStreakTests)."""
        total = max(n_wins, n_losses)
        wins_left, losses_left = n_wins, n_losses
        for _ in range(total):
            if wins_left > 0:
                rk.record_observation(tags, direction, "win", profit_pct=win_profit)
                wins_left -= 1
            if losses_left > 0:
                rk.record_observation(tags, direction, "loss", profit_pct=loss_profit)
                losses_left -= 1

    def test_below_10_occurrences_is_hypothesis(self):
        import research_knowledge as rk

        self._feed(rk, ["Breakout"], "LONG", n_wins=5, n_losses=0)
        entry = rk.get_pattern(rk.build_pattern_key(["Breakout"], "LONG"))
        self.assertEqual(entry["status"], "hypothesis")

    def test_below_30_occurrences_is_still_hypothesis_and_never_eligible(self):
        import research_knowledge as rk

        # High win rate on purpose - maturity alone must block eligibility here,
        # not PF/winrate. Per config.py's RESEARCH_MATURITY_LADDER, the first
        # named rung above the floor is "candidate" at 30, so 15 stays "hypothesis".
        self._feed(rk, ["Breakout"], "LONG", n_wins=15, n_losses=0)
        entry = rk.get_pattern(rk.build_pattern_key(["Breakout"], "LONG"))
        self.assertEqual(entry["status"], "hypothesis")
        self.assertNotIn(entry["status"], rk.ELIGIBLE_STATUSES)

    def test_30_to_59_occurrences_is_candidate_and_never_eligible(self):
        import research_knowledge as rk

        self._feed(rk, ["Breakout", "RSI"], "LONG", n_wins=40, n_losses=0)
        entry = rk.get_pattern(rk.build_pattern_key(["Breakout", "RSI"], "LONG"))
        self.assertEqual(entry["status"], "candidate")
        self.assertNotIn(entry["status"], rk.ELIGIBLE_STATUSES)

    def test_60_occurrences_with_good_pf_reaches_trusted(self):
        import research_knowledge as rk

        self._feed(rk, ["Breakout", "EMA Trend"], "LONG", n_wins=45, n_losses=15)
        entry = rk.get_pattern(rk.build_pattern_key(["Breakout", "EMA Trend"], "LONG"))
        self.assertGreaterEqual(entry["occurrences"], 60)
        self.assertEqual(entry["status"], "trusted")
        self.assertIn(entry["status"], rk.ELIGIBLE_STATUSES)

    def test_150_occurrences_with_good_pf_reaches_core(self):
        import research_knowledge as rk

        self._feed(rk, ["Breakdown", "RSI"], "SHORT", n_wins=112, n_losses=38)
        entry = rk.get_pattern(rk.build_pattern_key(["Breakdown", "RSI"], "SHORT"))
        self.assertGreaterEqual(entry["occurrences"], 150)
        self.assertEqual(entry["status"], "core")


class StatusTransitionTests(IsolatedCwdTestCase):
    def _feed(self, rk, tags, direction, n_wins, n_losses, win_profit=3.0, loss_profit=-2.0):
        total = max(n_wins, n_losses)
        wins_left, losses_left = n_wins, n_losses
        for _ in range(total):
            if wins_left > 0:
                rk.record_observation(tags, direction, "win", profit_pct=win_profit)
                wins_left -= 1
            if losses_left > 0:
                rk.record_observation(tags, direction, "loss", profit_pct=loss_profit)
                losses_left -= 1

    def test_demotes_from_trusted_when_profit_factor_collapses(self):
        import research_knowledge as rk

        tags = ["Breakout", "MACD Bull"]
        self._feed(rk, tags, "LONG", n_wins=45, n_losses=15, win_profit=3.0, loss_profit=-2.0)
        entry = rk.get_pattern(rk.build_pattern_key(tags, "LONG"))
        self.assertEqual(entry["status"], "trusted")

        # A run of new losses should pull PF down and demote automatically -
        # no manual "disable pattern" call anywhere in this module. Interleaved
        # with occasional wins so this exercises the PF-collapse path, not the
        # separate consecutive-loss fast-kill (FastKillStreakTests).
        for _ in range(3):
            self._feed(rk, tags, "LONG", n_wins=1, n_losses=10, loss_profit=-5.0)
        entry = rk.get_pattern(rk.build_pattern_key(tags, "LONG"))
        self.assertIn(entry["status"], ("watch", "disabled"))
        self.assertTrue(len(entry["self_critique"]) >= 1)

    def test_recovers_to_trusted_after_demotion(self):
        import research_knowledge as rk

        tags = ["Breakdown", "RSI"]
        self._feed(rk, tags, "SHORT", n_wins=45, n_losses=15, win_profit=3.0, loss_profit=-2.0)
        for _ in range(3):
            self._feed(rk, tags, "SHORT", n_wins=1, n_losses=10, loss_profit=-5.0)
        entry = rk.get_pattern(rk.build_pattern_key(tags, "SHORT"))
        self.assertNotEqual(entry["status"], "trusted")

        self._feed(rk, tags, "SHORT", n_wins=200, n_losses=10, win_profit=4.0, loss_profit=-1.0)
        entry = rk.get_pattern(rk.build_pattern_key(tags, "SHORT"))
        self.assertEqual(entry["status"], "core")


class FastKillStreakTests(IsolatedCwdTestCase):
    """2026-08-10 revision (user review point #5): "15 разів підряд LOSS -> Stop"
    - a long losing streak force-disables immediately, without waiting for the
    maturity ladder at all."""

    def test_streak_of_losses_force_disables_even_below_maturity(self):
        import research_knowledge as rk
        from config import RESEARCH_FAST_KILL_STREAK

        tags = ["Fake Breakout"]
        for _ in range(RESEARCH_FAST_KILL_STREAK):
            rk.record_observation(tags, "LONG", "loss", profit_pct=-2.0)
        entry = rk.get_pattern(rk.build_pattern_key(tags, "LONG"))
        self.assertEqual(entry["occurrences"], RESEARCH_FAST_KILL_STREAK)
        self.assertLess(entry["occurrences"], 30)  # still "candidate" territory by count alone
        self.assertEqual(entry["status"], "disabled")

    def test_one_short_of_streak_does_not_force_disable(self):
        import research_knowledge as rk
        from config import RESEARCH_FAST_KILL_STREAK

        tags = ["Fake Breakdown"]
        for _ in range(RESEARCH_FAST_KILL_STREAK - 1):
            rk.record_observation(tags, "LONG", "loss", profit_pct=-2.0)
        entry = rk.get_pattern(rk.build_pattern_key(tags, "LONG"))
        # 14 occurrences is below the "candidate" rung (30) on the maturity
        # ladder alone - the point here is just that fast-kill did NOT fire at
        # 14 losses, not what maturity label it happens to carry.
        self.assertEqual(entry["status"], "hypothesis")

    def test_a_win_resets_the_streak(self):
        import research_knowledge as rk
        from config import RESEARCH_FAST_KILL_STREAK

        tags = ["Volume Spike"]
        for _ in range(RESEARCH_FAST_KILL_STREAK - 1):
            rk.record_observation(tags, "LONG", "loss", profit_pct=-2.0)
        rk.record_observation(tags, "LONG", "win", profit_pct=3.0)
        entry = rk.get_pattern(rk.build_pattern_key(tags, "LONG"))
        self.assertEqual(entry["consecutive_losses"], 0)
        self.assertNotEqual(entry["status"], "disabled")


class SimilarityAndMatchingTests(IsolatedCwdTestCase):
    def test_identical_tag_sets_are_100_percent_similar(self):
        import research_knowledge as rk

        self.assertEqual(rk.similarity(["A", "B"], ["B", "A"]), 100.0)

    def test_disjoint_tag_sets_are_zero_percent_similar(self):
        import research_knowledge as rk

        self.assertEqual(rk.similarity(["A", "B"], ["C", "D"]), 0.0)

    def test_find_matches_ranks_by_similarity_then_occurrences(self):
        import research_knowledge as rk

        rk.record_observation(["A", "B", "C"], "LONG", "win", profit_pct=1.0)
        for _ in range(5):
            rk.record_observation(["A", "B"], "LONG", "win", profit_pct=1.0)

        matches = rk.find_matches(["A", "B"], direction="LONG")
        self.assertEqual(matches[0]["pattern_key"], rk.build_pattern_key(["A", "B"], "LONG"))
        self.assertEqual(matches[0]["similarity_pct"], 100.0)

    def test_direction_filter_excludes_opposite_side(self):
        import research_knowledge as rk

        rk.record_observation(["A", "B"], "SHORT", "win", profit_pct=1.0)
        matches = rk.find_matches(["A", "B"], direction="LONG")
        self.assertEqual(matches, [])


class EvaluateCandidateTests(IsolatedCwdTestCase):
    def _make_eligible(self, rk, tags, direction, n_wins=45, n_losses=15, win_profit=3.0, loss_profit=-2.0):
        # Interleaved (not batched) so a losing tail can't accidentally trip
        # RESEARCH_FAST_KILL_STREAK - that's a separate mechanism, tested in
        # FastKillStreakTests, not something this helper should trigger.
        total = max(n_wins, n_losses)
        wins_left, losses_left = n_wins, n_losses
        for _ in range(total):
            if wins_left > 0:
                rk.record_observation(tags, direction, "win", profit_pct=win_profit)
                wins_left -= 1
            if losses_left > 0:
                rk.record_observation(tags, direction, "loss", profit_pct=loss_profit)
                losses_left -= 1

    def test_no_match_never_allows(self):
        import research_knowledge as rk

        result = rk.evaluate_candidate(["Unseen Tag"], "LONG")
        self.assertFalse(result["allow"])
        self.assertIsNone(result["best_match"])

    def test_hypothesis_pattern_never_allows_even_with_high_similarity(self):
        import research_knowledge as rk

        tags = ["Breakout", "RSI"]
        rk.record_observation(tags, "LONG", "win", profit_pct=5.0)
        result = rk.evaluate_candidate(tags, "LONG")
        self.assertFalse(result["allow"])
        self.assertEqual(result["best_match"]["status"], "hypothesis")

    def test_trusted_pattern_that_clears_every_gate_allows(self):
        import research_knowledge as rk

        tags = ["Breakout", "RSI", "MACD Bull"]
        self._make_eligible(rk, tags, "LONG")

        entry = rk.get_pattern(rk.build_pattern_key(tags, "LONG"))
        self.assertEqual(entry["status"], "trusted")

        result = rk.evaluate_candidate(tags, "LONG")
        self.assertTrue(result["allow"])
        self.assertEqual(result["explanation"]["matched_pattern"], rk.build_pattern_key(tags, "LONG"))
        self.assertEqual(result["explanation"]["risk_factors"], ["none_identified"])

    def test_extra_tags_not_in_matched_pattern_surface_as_risk_factors(self):
        import research_knowledge as rk

        # 9 base tags so adding 1 unseen tag keeps Jaccard similarity at exactly
        # 90% (9/10) - still clears RESEARCH_MIN_SIMILARITY_PCT, unlike the 2-tag
        # case where one extra tag would drop similarity well below the gate.
        tags = [f"T{i}" for i in range(9)]
        self._make_eligible(rk, tags, "LONG")

        result = rk.evaluate_candidate(tags + ["High Volatility"], "LONG")
        self.assertIn("High Volatility", result["explanation"]["risk_factors"])

    def test_picks_highest_expected_value_over_highest_similarity(self):
        """2026-08-10 revision (user review point #4): a slightly-less-similar
        match with a much bigger proven edge should win over the closest textual
        match when both are already eligible."""
        import research_knowledge as rk

        # 9-tag base so pattern B (one extra tag) stays at exactly 90% similarity
        # to the candidate - still clears the floor, unlike a 2-tag base would.
        tags_a = [f"A{i}" for i in range(9)]
        tags_b = tags_a + ["Extra"]

        # Pattern A: 100% similar to the candidate, but thin edge (small avg move).
        self._make_eligible(rk, tags_a, "LONG", n_wins=45, n_losses=15, win_profit=1.0, loss_profit=-0.8)
        for _ in range(60):
            rk.record_observation(tags_a, "LONG", "win", profit_pct=0.001, move_pct=0.001)

        # Pattern B: 90% similar (one extra tag), but a much bigger proven move.
        self._make_eligible(rk, tags_b, "LONG", n_wins=45, n_losses=15, win_profit=3.0, loss_profit=-2.0)
        for _ in range(60):
            rk.record_observation(tags_b, "LONG", "win", profit_pct=15.0, move_pct=15.0)

        result = rk.evaluate_candidate(tags_a, "LONG")
        self.assertTrue(result["allow"])
        self.assertEqual(result["explanation"]["matched_pattern"], rk.build_pattern_key(tags_b, "LONG"))


class ListPatternsTests(IsolatedCwdTestCase):
    def test_filters_by_status(self):
        import research_knowledge as rk

        rk.record_observation(["A"], "LONG", "win", profit_pct=1.0)
        patterns = rk.list_patterns(status="hypothesis")
        self.assertEqual(len(patterns), 1)
        self.assertEqual(rk.list_patterns(status="trusted"), [])


if __name__ == "__main__":
    import unittest
    unittest.main()
